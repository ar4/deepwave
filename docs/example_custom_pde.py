"""Build a custom damped wave propagator using ``deepwave.ops``.

Shows how researchers compose Deepwave's native C/CUDA spatial operators
(``laplacian_cpml``), PML profile builder (``cpml_profiles``), sparse
survey primitives (``scatter_add``, ``gather``), and Revolve
binomial checkpointing (``revolve_time_loop``) to implement a new PDE —
here a spatially varying damped scalar wave equation — and invert for
the damping field with PyTorch autograd.
"""

import os

import matplotlib.pyplot as plt
import torch

import deepwave
from deepwave import ops

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
smoke = os.environ.get("DEEPWAVE_SMOKE") == "1"

ny, nx = (48, 48) if smoke else (80, 80)
dx = 5.0
dt = 0.001
nt = 100 if smoke else 260
freq = 25.0
accuracy = 4
pml_width = [8, 8, 8, 8] if smoke else [16, 16, 16, 16]

# Constant wave speed c and a localised damping anomaly gamma(y, x).
c = torch.full((ny, nx), 1500.0, dtype=torch.float32, device=device)
yy, xx = torch.meshgrid(
    torch.arange(ny, device=device),
    torch.arange(nx, device=device),
    indexing="ij",
)
gamma_true = 45.0 * torch.exp(
    -(
        ((yy - ny // 2) / (ny / 9.0)) ** 2
        + ((xx - nx // 2) / (nx / 9.0)) ** 2
    )
)

# Precompute C-PML profiles once for the grid.
pml_profiles = ops.cpml_profiles(
    (ny, nx),
    (dx, dx),
    dt,
    max_vel=1500.0,
    pml_width=pml_width,
    accuracy=accuracy,
    pml_freq=freq,
    dtype=c.dtype,
    device=device,
)

# Perimeter acquisition (sources on top & left, dense ring of receivers) for
# full tomographic illumination of the central damping anomaly.
margin = pml_width[0] + 4
hi_y, hi_x = ny - margin - 1, nx - margin - 1
n_side = 1 if smoke else 4
xs = torch.linspace(margin, hi_x, n_side, device=device).long()
ys = torch.linspace(margin, hi_y, n_side, device=device).long()
src_coords = torch.cat(
    [
        torch.stack([torch.full_like(xs, margin), xs], dim=-1),
        torch.stack([ys, torch.full_like(ys, margin)], dim=-1),
    ],
    dim=0,
)
n_shots = int(src_coords.shape[0])
src_loc = src_coords.unsqueeze(1)  # [n_shots, 1, 2]

n_rec_side = 6 if smoke else 16
rx = torch.linspace(margin, hi_x, n_rec_side, device=device).long()
ry = torch.linspace(margin, hi_y, n_rec_side, device=device).long()
rec_ring = torch.cat(
    [
        torch.stack([torch.full_like(rx, hi_y), rx], dim=-1),
        torch.stack([ry, torch.full_like(ry, hi_x)], dim=-1),
    ],
    dim=0,
)
rec_loc = rec_ring.unsqueeze(0).expand(n_shots, -1, -1).contiguous()

wavelet = (
    deepwave.wavelets.ricker(freq, nt, dt, 1.0 / freq)
    .to(device)
    .reshape(1, nt, 1)
    .expand(n_shots, nt, 1)
    .contiguous()
)


def damped_wave_forward(c_field, gamma_field, src_amp, n_checkpoints=16):
    """Custom damped scalar wave propagator built from deepwave.ops."""

    def step_fn(t, state, inputs):
        c_t, g_t, s_t = inputs
        u, u_prev, psi_y, psi_x, zeta_y, zeta_x = state
        lap, (psi_y, psi_x), (zeta_y, zeta_x) = ops.laplacian_cpml(
            u,
            (dx, dx),
            accuracy=accuracy,
            pml_profiles=pml_profiles,
            pml_width=pml_width,
            psi=(psi_y, psi_x),
            zeta=(zeta_y, zeta_x),
        )
        # Discretisation of u_tt + gamma * u_t = c^2 * laplacian(u) + f
        u_next = (
            2.0 * u - u_prev + (c_t * dt) ** 2 * lap + g_t * dt * u_prev
        ) / (1.0 + g_t * dt)
        u_next = ops.scatter_add(u_next, s_t[:, t, :], src_loc, scale=1.0)
        rec_t = ops.gather(u_next, rec_loc)
        return (u_next, u, psi_y, psi_x, zeta_y, zeta_x), rec_t

    z = torch.zeros(n_shots, ny, nx, dtype=c_field.dtype, device=device)
    init = (z, z.clone(), z.clone(), z.clone(), z.clone(), z.clone())
    final_state, rec_list = ops.revolve_time_loop(
        step_fn,
        init,
        (c_field, gamma_field, src_amp),
        nt,
        n_checkpoints=n_checkpoints,
    )
    return final_state[0], torch.stack(rec_list, dim=1)


# Mask updates to the interior (outside the PML border).
interior = torch.zeros_like(gamma_true)
interior[margin : hi_y + 1, margin : hi_x + 1] = 1.0

# Generate observed data with the true damping anomaly and a baseline.
with torch.no_grad():
    _, rec_obs = damped_wave_forward(c, gamma_true, wavelet)
    _, rec_zero = damped_wave_forward(
        c, torch.zeros_like(gamma_true), wavelet
    )

# Invert for gamma starting from zero damping using projected Adam.
gamma_est = torch.zeros_like(gamma_true, requires_grad=True)
optimiser = torch.optim.Adam([gamma_est], lr=2.5)
n_iters = 2 if smoke else 35
losses = []
for _ in range(n_iters):
    optimiser.zero_grad()
    gamma_cur = gamma_est * interior
    _, rec_pred = damped_wave_forward(c, gamma_cur, wavelet)
    loss = (rec_pred - rec_obs).pow(2).sum()
    loss.backward()
    optimiser.step()
    with torch.no_grad():
        gamma_est.clamp_(min=0.0)
    losses.append(float(loss.item()))

assert all(torch.isfinite(torch.tensor(losses)))
assert losses[-1] < losses[0], (
    f"loss did not decrease: {losses[0]} -> {losses[-1]}"
)

if not smoke:
    t = torch.arange(nt).numpy() * dt
    rec_idx = n_rec_side // 2  # bottom-centre receiver across the anomaly
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    im0 = axes[0].imshow(gamma_true.cpu(), cmap="inferno", aspect="auto")
    axes[0].set_title(r"True damping $\gamma(y, x)$")
    axes[0].set_xlabel("x (cells)")
    axes[0].set_ylabel("y (cells)")
    fig.colorbar(im0, ax=axes[0], shrink=0.8)

    axes[1].plot(t, rec_zero[1, :, rec_idx].cpu(), label="Undamped", lw=1.4)
    axes[1].plot(
        t,
        rec_obs[1, :, rec_idx].cpu(),
        label="Damped (observed)",
        lw=1.4,
        ls="--",
    )
    axes[1].set_title("Transmitted trace across anomaly")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Amplitude")
    axes[1].legend(fontsize=8)

    gamma_rec = (gamma_est.detach().clamp_min(0.0) * interior).cpu()
    im2 = axes[2].imshow(
        gamma_rec,
        cmap="inferno",
        vmin=0.0,
        vmax=float(gamma_true.max()),
        aspect="auto",
    )
    axes[2].set_title(f"Recovered $\\gamma$ ({n_iters} Adam steps)")
    axes[2].set_xlabel("x (cells)")
    fig.colorbar(im2, ax=axes[2], shrink=0.8)

    plt.tight_layout()
    plt.savefig("example_custom_pde.jpg", dpi=150)
    plt.close(fig)
