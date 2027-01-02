"""Constant-Q 2-D viscoelastic modelling and Q-gradient sensitivity.

Demonstrates ``deepwave.viscoelastic`` with a three-mechanism Generalised
Standard Linear Solid (GSLS) constant-Q model over a seismic frequency band,
converts ``(Q_P, Q_S)`` to ``(Q_K, Q_S)`` via
``deepwave.attenuation.qpqs_to_qkqs``, compares attenuating and lossless
elastic traces, and computes the exact model gradient w.r.t. ``q_s``.
"""

import os

import matplotlib.pyplot as plt
import torch

import deepwave
from deepwave import elastic, viscoelastic, vpvsrho_to_lambmubuoyancy
from deepwave.attenuation import qpqs_to_qkqs

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
smoke = os.environ.get("DEEPWAVE_SMOKE") == "1"

ny, nx = (48, 64) if smoke else (120, 160)
dx = 5.0
dt = 0.0005
nt = 280 if smoke else 650
freq = 20.0
pml = 12 if smoke else 20

# Layered elastic background with a central low-Q attenuating zone.
vp = torch.full((ny, nx), 2200.0, dtype=torch.float32, device=device)
vs = torch.full((ny, nx), 1200.0, dtype=torch.float32, device=device)
rho = torch.full((ny, nx), 2100.0, dtype=torch.float32, device=device)
vp[2 * ny // 3 :] = 2800.0
vs[2 * ny // 3 :] = 1550.0
rho[2 * ny // 3 :] = 2300.0

lamb, mu, buoyancy = vpvsrho_to_lambmubuoyancy(vp, vs, rho)

qp = torch.full((ny, nx), 120.0, dtype=torch.float32, device=device)
qs = torch.full((ny, nx), 80.0, dtype=torch.float32, device=device)
# Low-Q gas-cloud / fracture zone in the centre
cy, cx = ny // 2, nx // 2
yy, xx = torch.meshgrid(
    torch.arange(ny, device=device),
    torch.arange(nx, device=device),
    indexing="ij",
)
blob = ((yy - cy) ** 2 + (xx - cx) ** 2) < (ny // 6) ** 2
qp[blob] = 18.0
qs[blob] = 10.0

q_k, q_s = qpqs_to_qkqs(vp, vs, qp, qs)
q_s = q_s.detach().requires_grad_(True)

source_amplitudes = (
    deepwave.wavelets.ricker(freq, nt, dt, 1.5 / freq)
    .reshape(1, 1, nt)
    .to(device)
)
source_locations = torch.tensor([[[ny // 5, nx // 2]]], device=device)
rec_x = torch.linspace(nx // 5, 4 * nx // 5, 25, device=device).long()
receiver_locations = torch.stack(
    [torch.full_like(rec_x, 4 * ny // 5), rec_x], dim=-1
).unsqueeze(0)

# 1. Lossless elastic reference
with torch.no_grad():
    out_el = elastic(
        lamb,
        mu,
        buoyancy,
        dx,
        dt,
        source_amplitudes_y=source_amplitudes,
        source_locations_y=source_locations,
        receiver_locations_y=receiver_locations,
        pml_width=pml,
        pml_freq=freq,
    )

# 2. Constant-Q 3-mechanism GSLS viscoelastic run (with exact Q_S gradient)
out_ve = viscoelastic(
    lamb,
    mu,
    buoyancy,
    q_k,
    q_s,
    dx,
    dt,
    q_band=(5.0, 50.0),
    q_n_mechanisms=3,
    source_amplitudes_y=source_amplitudes,
    source_locations_y=source_locations,
    receiver_locations_y=receiver_locations,
    pml_width=pml,
    pml_freq=freq,
)

# Compute gradient of trace mismatch w.r.t. shear quality factor Q_S
loss = (
    (out_ve.receiver_amplitudes_y - out_el.receiver_amplitudes_y)
    .pow(2)
    .sum()
)
loss.backward()

assert torch.isfinite(out_ve.receiver_amplitudes_y).all()
assert q_s.grad is not None
assert torch.isfinite(q_s.grad).all()
assert (
    out_ve.receiver_amplitudes_y.abs().max()
    < out_el.receiver_amplitudes_y.abs().max()
)

if not smoke:
    t = torch.arange(nt).numpy() * dt
    rec_idx = (
        len(rec_x) // 2
    )  # central receiver directly below the low-Q zone
    tr_el = out_el.receiver_amplitudes_y[0, rec_idx].cpu().numpy()
    tr_ve = out_ve.receiver_amplitudes_y[0, rec_idx].detach().cpu().numpy()

    # Slice the interior wavefield (excluding PML borders)
    wf = out_ve.vy_0[0, pml : pml + ny, pml : pml + nx].detach().cpu()
    wf_lim = float(wf.abs().quantile(0.995).item()) or 1.0

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    im0 = axes[0].imshow(
        wf, cmap="seismic", vmin=-wf_lim, vmax=wf_lim, aspect="auto"
    )
    axes[0].set_title(r"Final $v_y$ wavefield (viscoelastic)")
    axes[0].set_xlabel("x (cells)")
    axes[0].set_ylabel("y (cells)")
    fig.colorbar(im0, ax=axes[0], shrink=0.8)

    axes[1].plot(t, tr_el, label="Elastic (lossless)", lw=1.4)
    axes[1].plot(
        t, tr_ve, label="Viscoelastic (3-mech GSLS)", lw=1.4, ls="--"
    )
    axes[1].set_title("Transmitted trace: attenuation & dispersion")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel(r"$v_y$")
    axes[1].legend(fontsize=8)

    grad_img = q_s.grad.detach().cpu()
    vmax = float(grad_img.abs().quantile(0.99).item()) or 1.0
    im2 = axes[2].imshow(
        grad_img, cmap="seismic", vmin=-vmax, vmax=vmax, aspect="auto"
    )
    axes[2].set_title(r"Exact gradient $\partial L / \partial Q_S$")
    axes[2].set_xlabel("x (cells)")
    fig.colorbar(im2, ax=axes[2], shrink=0.8)

    plt.tight_layout()
    plt.savefig("example_viscoelastic.jpg", dpi=150)
    plt.close(fig)
