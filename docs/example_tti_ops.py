"""Custom 2-D Tilted Transverse Isotropy (TTI) PDE with ``deepwave.ops``.

Demonstrates how to assemble a self-adjoint 2-D acoustic TTI propagator
(tilted symmetry axis with spatially varying dip angle ``theta(y, x)``)
from Deepwave's native C/CUDA primitives (``staggered_grad_cpml``,
``staggered_div_cpml``, ``cpml_profiles``, ``scatter_add``,
``gather``), fuse the rotated stiffness arithmetic with
``torch.compile(fullgraph=True)``, bound memory via ``revolve_time_loop``,
and invert for the spatially varying tilt angle ``theta(y, x)``.
"""

import math
import os

import matplotlib.pyplot as plt
import torch

import deepwave
from deepwave import ops

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
smoke = os.environ.get("DEEPWAVE_SMOKE") == "1"

ny, nx = (48, 48) if smoke else (96, 96)
dx = 5.0
dt = 0.0008
nt = 90 if smoke else 220
freq = 20.0
accuracy = 4
pml_width = [8, 8, 8, 8] if smoke else [16, 16, 16, 16]

# Anisotropic background: vp0 = 1500 m/s, strong Thomsen epsilon = 0.35
# (horizontal speed vp0 * sqrt(1 + 2 * epsilon) ~= 1954 m/s).
vp0 = 1500.0
eps_val = 0.35
max_vel = vp0 * math.sqrt(1.0 + 2.0 * eps_val)
v_perp_sq = torch.full((ny, nx), vp0**2, dtype=torch.float32, device=device)
v_para_sq = torch.full(
    (ny, nx),
    vp0**2 * (1.0 + 2.0 * eps_val),
    dtype=torch.float32,
    device=device,
)

# Precompute staggered C-PML profiles once.
pml_half = ops.cpml_profiles(
    (ny, nx),
    (dx, dx),
    dt,
    max_vel=max_vel,
    pml_width=pml_width,
    accuracy=accuracy,
    pml_freq=freq,
    grid="staggered_half",
    dtype=torch.float32,
    device=device,
)
pml_int = ops.cpml_profiles(
    (ny, nx),
    (dx, dx),
    dt,
    max_vel=max_vel,
    pml_width=pml_width,
    accuracy=accuracy,
    pml_freq=freq,
    grid="staggered_int",
    dtype=torch.float32,
    device=device,
)


def _rotate_stiffness(
    gy: torch.Tensor,
    gx: torch.Tensor,
    m_yy_f: torch.Tensor,
    m_xx_f: torch.Tensor,
    m_yx_c: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Self-adjoint rotated stiffness operator without checkerboard modes.

    Diagonal terms act directly on the native staggered faces (``m_yy_f``,
    ``m_xx_f`` are the transpose averages of the cell-centre SPD tensor
    ``M_c(theta)``), while the off-diagonal cross-term ``m_yx_c`` acts on
    cell-centre averages ``(gy_c, gx_c)`` and maps back via ``A^T``.
    Because ``(a + b)^2 / 4 <= (a^2 + b^2) / 2``, the operator is provably
    symmetric positive definite for any heterogeneous ``theta(y, x)`` and
    free of staggered-grid checkerboard null modes.
    """
    gy_c = 0.5 * (gy + torch.roll(gy, -1, dims=-1))
    gx_c = 0.5 * (gx + torch.roll(gx, -1, dims=-2))
    cross_y = m_yx_c * gx_c
    cross_x = m_yx_c * gy_c
    wy = m_yy_f * gy + 0.5 * (cross_y + torch.roll(cross_y, 1, dims=-1))
    wx = m_xx_f * gx + 0.5 * (cross_x + torch.roll(cross_x, 1, dims=-2))
    return wy, wx


def _tti_step_core(
    u: torch.Tensor,
    u_prev: torch.Tensor,
    psi_y: torch.Tensor,
    psi_x: torch.Tensor,
    phi_y: torch.Tensor,
    phi_x: torch.Tensor,
    m_yy_f: torch.Tensor,
    m_xx_f: torch.Tensor,
    m_yx_c: torch.Tensor,
    src_t: torch.Tensor,
    src_loc: torch.Tensor,
    rec_loc: torch.Tensor,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """One TTI leapfrog step fused via ``torch.compile(fullgraph=True)``."""
    (gy, gx), (psi_y_n, psi_x_n) = ops.staggered_grad_cpml(
        u,
        (dx, dx),
        accuracy=accuracy,
        pml_profiles=pml_half,
        pml_width=pml_width,
        psi=(psi_y, psi_x),
    )
    wy, wx = _rotate_stiffness(gy, gx, m_yy_f, m_xx_f, m_yx_c)
    div_w, (phi_y_n, phi_x_n) = ops.staggered_div_cpml(
        (wy, wx),
        (dx, dx),
        accuracy=accuracy,
        pml_profiles=pml_int,
        pml_width=pml_width,
        phi=(phi_y, phi_x),
    )
    u_next = 2.0 * u - u_prev + (dt**2) * div_w
    u_next = ops.scatter_add(u_next, src_t, src_loc, scale=1.0)
    rec_t = ops.gather(u_next, rec_loc)
    return u_next, u, psi_y_n, psi_x_n, phi_y_n, phi_x_n, rec_t


compiled_tti_step = torch.compile(_tti_step_core, fullgraph=True)


def tti_forward(
    theta: torch.Tensor,
    src_amp: torch.Tensor,
    src_loc: torch.Tensor,
    rec_loc: torch.Tensor,
    *,
    n_checkpoints: int = 16,
    snapshot_step: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Propagate 2-D acoustic TTI waves with Revolve checkpointing."""
    c_t = torch.cos(theta)
    s_t = torch.sin(theta)
    m_yy_c = v_perp_sq * c_t * c_t + v_para_sq * s_t * s_t
    m_xx_c = v_perp_sq * s_t * s_t + v_para_sq * c_t * c_t
    m_yx_c = (v_perp_sq - v_para_sq) * s_t * c_t
    m_yy_f = 0.5 * (m_yy_c + torch.roll(m_yy_c, 1, dims=-1))
    m_xx_f = 0.5 * (m_xx_c + torch.roll(m_xx_c, 1, dims=-2))

    n_shots = int(src_amp.shape[0])
    n_steps = int(src_amp.shape[1])
    snap_holder: list[torch.Tensor | None] = [None]

    def step_fn(
        t: int,
        state: tuple[torch.Tensor, ...],
        inputs: tuple[torch.Tensor, ...],
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        myy_f, mxx_f, myx_c, s_all = inputs
        u, u_prev, psi_y, psi_x, phi_y, phi_x = state
        u_next, u_cur, py, px, fy, fx, rec_t = compiled_tti_step(
            u,
            u_prev,
            psi_y,
            psi_x,
            phi_y,
            phi_x,
            myy_f,
            mxx_f,
            myx_c,
            s_all[:, t, :],
            src_loc,
            rec_loc,
        )
        if snapshot_step is not None and t == snapshot_step:
            snap_holder[0] = u_next.detach()
        return (u_next, u_cur, py, px, fy, fx), rec_t

    z = torch.zeros(n_shots, ny, nx, dtype=theta.dtype, device=device)
    init = (z, z.clone(), z.clone(), z.clone(), z.clone(), z.clone())
    _, rec_list = ops.revolve_time_loop(
        step_fn,
        init,
        (m_yy_f, m_xx_f, m_yx_c, src_amp),
        n_steps,
        n_checkpoints=n_checkpoints,
    )
    return torch.stack(rec_list, dim=-1), snap_holder[0]


# 1. Visualise a tilted elliptical wavefront in a 35-degree TTI medium.
theta_uniform = torch.full(
    (ny, nx), math.radians(35.0), dtype=torch.float32, device=device
)
wav_1 = (
    deepwave.wavelets.ricker(freq, nt, dt, 1.0 / freq)
    .to(device)
    .reshape(1, nt, 1)
)
center_loc = torch.tensor(
    [[[ny // 2, nx // 2]]], dtype=torch.long, device=device
)
with torch.no_grad():
    _, wavefront_snap = tti_forward(
        theta_uniform,
        wav_1,
        center_loc,
        center_loc,
        n_checkpoints=0,
        snapshot_step=min(nt - 1, int(0.55 * nt)),
    )

# 2. Invert for a localised dip anomaly theta(y, x) from VTI (0 deg).
yy, xx = torch.meshgrid(
    torch.arange(ny, device=device),
    torch.arange(nx, device=device),
    indexing="ij",
)
theta_true = math.radians(38.0) * torch.exp(
    -(
        ((yy - ny // 2) / (ny / 8.0)) ** 2
        + ((xx - nx // 2) / (nx / 8.0)) ** 2
    )
)

margin = pml_width[0] + 4
hi_y, hi_x = ny - margin - 1, nx - margin - 1
n_side = 1 if smoke else 3
xs = torch.linspace(margin + 4, hi_x - 4, n_side, device=device).long()
ys = torch.linspace(margin + 4, hi_y - 4, n_side, device=device).long()
src_coords = torch.cat(
    [
        torch.stack([torch.full_like(xs, margin), xs], dim=-1),
        torch.stack([torch.full_like(xs, hi_y), xs], dim=-1),
        torch.stack([ys, torch.full_like(ys, margin)], dim=-1),
        torch.stack([ys, torch.full_like(ys, hi_x)], dim=-1),
    ],
    dim=0,
)
n_shots = int(src_coords.shape[0])
src_loc = src_coords.unsqueeze(1)

n_rec_side = 6 if smoke else 16
rx = torch.linspace(margin, hi_x, n_rec_side, device=device).long()
ry = torch.linspace(margin, hi_y, n_rec_side, device=device).long()
rec_ring = torch.cat(
    [
        torch.stack([torch.full_like(rx, margin), rx], dim=-1),
        torch.stack([torch.full_like(rx, hi_y), rx], dim=-1),
        torch.stack([ry, torch.full_like(ry, margin)], dim=-1),
        torch.stack([ry, torch.full_like(ry, hi_x)], dim=-1),
    ],
    dim=0,
)
rec_ring = torch.unique(rec_ring, dim=0)
rec_loc = rec_ring.unsqueeze(0).expand(n_shots, -1, -1).contiguous()
wav = (
    deepwave.wavelets.ricker(freq, nt, dt, 1.0 / freq)
    .to(device)
    .reshape(1, nt, 1)
    .expand(n_shots, nt, 1)
    .contiguous()
)

with torch.no_grad():
    observed, _ = tti_forward(
        theta_true, wav, src_loc, rec_loc, n_checkpoints=0
    )

theta_est = torch.zeros_like(theta_true, requires_grad=True)
optimiser = torch.optim.Adam([theta_est], lr=0.05)
loss_fn = torch.nn.MSELoss()

# Keep inversion updates inside the interior well away from source rings.
interior_mask = (
    (yy >= margin + 4)
    & (yy <= hi_y - 4)
    & (xx >= margin + 4)
    & (xx <= hi_x - 4)
).to(theta_true.dtype)

n_epochs = 2 if smoke else 60
for epoch in range(n_epochs):
    optimiser.zero_grad()
    # Smoothly bound tilt angle to (-pi/2, pi/2) inside the target region.
    theta_bounded = (0.45 * math.pi) * torch.tanh(theta_est) * interior_mask
    pred, _ = tti_forward(
        theta_bounded, wav, src_loc, rec_loc, n_checkpoints=16
    )
    smooth = (theta_bounded[1:, :] - theta_bounded[:-1, :]).pow(
        2
    ).mean() + (theta_bounded[:, 1:] - theta_bounded[:, :-1]).pow(2).mean()
    loss = loss_fn(pred, observed) + 3e-5 * smooth
    loss.backward()
    optimiser.step()
    if epoch in (0, n_epochs - 1):
        print(f"epoch {epoch:2d}: loss = {loss.item():.4e}")

if not smoke:
    recovered_deg = (
        torch.rad2deg(
            (0.45 * math.pi)
            * torch.tanh(theta_est.detach())
            * interior_mask
        )
        .cpu()
        .numpy()
    )
    true_deg = torch.rad2deg(theta_true).cpu().numpy()
    assert wavefront_snap is not None
    wf = wavefront_snap[0].cpu().numpy()
    vmax_wf = float(abs(wf).max()) * 0.5
    p = pml_width[0]

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6))
    im0 = axes[0].imshow(
        wf[p:-p, p:-p], cmap="RdBu_r", vmin=-vmax_wf, vmax=vmax_wf
    )
    axes[0].set_title(
        r"TTI wavefront ($\theta = 35^\circ$, $\epsilon = 0.35$)"
    )
    fig.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(
        true_deg[p:-p, p:-p], cmap="viridis", vmin=0.0, vmax=40.0
    )
    axes[1].set_title(r"True dip angle $\theta$ (deg)")
    fig.colorbar(im1, ax=axes[1], fraction=0.046)

    im2 = axes[2].imshow(
        recovered_deg[p:-p, p:-p], cmap="viridis", vmin=0.0, vmax=40.0
    )
    axes[2].set_title(r"Recovered dip angle $\theta$ (deg)")
    fig.colorbar(im2, ax=axes[2], fraction=0.046)

    for ax in axes:
        ax.set_xlabel("x (cells)")
        ax.set_ylabel("y (cells)")
    fig.tight_layout()
    plt.savefig("example_tti_ops.jpg", dpi=150)
