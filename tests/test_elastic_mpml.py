"""Tests for the opt-in multiaxial-PML (M-PML) elastic stability option.

M-PML (``mpml_fraction > 0``) adds a fraction ``p`` of each axis's PML damping to the
other axes (Meza-Fajardo & Papageorgiou, 2008), curing the late-time C-PML
instability that afflicts high-Poisson elastic media with facing free surfaces.
It is opt-in and elastic-only; ``mpml_fraction = 0`` (the default) is byte-identical to
the standard CFS-C-PML.

These tests cover the validation gates:

1. ``mpml_fraction = 0`` is bit-identical to the standard propagator (forward and
   gradients, C and eager backends).
2. The archived instability reproduction: unstable at ``p = 0``, stable at
   ``p = 0.15`` (marked slow).
3. Interior accuracy is unchanged at ``p = 0.2`` before boundary reflections
   arrive.
4. The absorption cost of ``p = 0.2`` is modest.
5. Cross-backend gradient parity holds at ``p = 0.15`` (the source-amplitude
   half of that gate is the ``mpml0.15`` row of
   ``tests/test_adjoint_dot_product.py``, which checks the exact adjoint
   identity on both backends).
6. The C and eager backends agree at ``p > 0``.
"""

import math
import warnings

import pytest
import torch

from deepwave import elastic, vpvsrho_to_lambmubuoyancy
from deepwave.wavelets import ricker

torch.manual_seed(0)


def _homogeneous(ny, nx, vp, vs, rho, dtype=torch.float64, device="cpu"):
    lamb, mu, buoyancy = vpvsrho_to_lambmubuoyancy(
        torch.tensor(vp), torch.tensor(vs), torch.tensor(rho)
    )
    lamb = torch.full((ny, nx), float(lamb), dtype=dtype, device=device)
    mu = torch.full((ny, nx), float(mu), dtype=dtype, device=device)
    buoyancy = torch.full((ny, nx), float(buoyancy), dtype=dtype, device=device)
    return lamb, mu, buoyancy


# ---------------------------------------------------------------------------
# Gate 1: p = 0 is bit-identical to the standard propagator
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["compiled", "eager"])
def test_p0_bit_identical(backend):
    """mpml_fraction=0 reproduces the standard propagator bit-for-bit (fwd + grad).

    Compares an explicit ``mpml_fraction=0`` call against a call that omits the
    argument entirely; both the forward outputs and all model gradients must be
    exactly equal (the p=0 path is the untouched standard propagator).
    """
    ny, nx = 26, 32
    dtype = torch.float64
    lamb0, mu0, buoyancy0 = _homogeneous(ny, nx, 2000.0, 1200.0, 2200.0, dtype)
    nt = 40
    src = (ricker(15.0, nt, 0.001, 0.015).to(dtype) * 1e6).reshape(1, 1, nt)
    sl = torch.tensor([[[13, 16]]])
    rl = torch.tensor([[[8, 8]]])

    def run(kwargs):
        lamb = lamb0.clone().requires_grad_(True)
        mu = mu0.clone().requires_grad_(True)
        buoyancy = buoyancy0.clone().requires_grad_(True)
        out = elastic(
            lamb,
            mu,
            buoyancy,
            5.0,
            0.001,
            source_amplitudes_y=src,
            source_locations_y=sl,
            receiver_locations_y=rl,
            pml_width=8,
            pml_freq=15.0,
            nt=nt,
            backend=backend,
            **kwargs,
        )
        loss = out.receiver_amplitudes_y.pow(2).sum() + out.vy_0.pow(2).sum()
        grads = torch.autograd.grad(loss, [lamb, mu, buoyancy])
        return out.receiver_amplitudes_y.detach(), out.vy_0.detach(), grads

    r_def, w_def, g_def = run({})
    r_p0, w_p0, g_p0 = run({"mpml_fraction": 0.0})
    assert torch.equal(r_def, r_p0)
    assert torch.equal(w_def, w_p0)
    for a, b in zip(g_def, g_p0, strict=True):
        assert torch.equal(a, b)


def test_p0_matches_default_call():
    """Passing mpml_fraction=0 equals omitting it (default), byte-identical."""
    ny, nx = 24, 28
    dtype = torch.float64
    lamb, mu, buoyancy = _homogeneous(ny, nx, 2000.0, 1100.0, 2200.0, dtype)
    nt = 35
    src = (ricker(15.0, nt, 0.001, 0.015).to(dtype) * 1e6).reshape(1, 1, nt)
    sl = torch.tensor([[[12, 14]]])
    rl = torch.tensor([[[6, 6]]])
    common = {
        "source_amplitudes_y": src,
        "source_locations_y": sl,
        "receiver_locations_y": rl,
        "pml_width": 7,
        "pml_freq": 15.0,
        "nt": nt,
    }
    default = elastic(lamb, mu, buoyancy, 5.0, 0.001, **common)
    explicit = elastic(lamb, mu, buoyancy, 5.0, 0.001, mpml_fraction=0.0, **common)
    assert torch.equal(default.receiver_amplitudes_y, explicit.receiver_amplitudes_y)
    assert torch.equal(default.vy_0, explicit.vy_0)


# ---------------------------------------------------------------------------
# Gate 6: C and eager backends agree at p > 0
# ---------------------------------------------------------------------------


def test_c_eager_parity_mpml():
    """The C and eager backends produce matching output for mpml_fraction > 0."""
    ny, nx = 30, 34
    dtype = torch.float64
    lamb, mu, buoyancy = _homogeneous(ny, nx, 2000.0, 300.0, 2200.0, dtype)
    nt = 60
    src = (ricker(15.0, nt, 0.0008, 0.020).to(dtype) * 1e6).reshape(1, 1, nt)
    sl = torch.tensor([[[15, 17]]])
    rl = torch.tensor([[[10, 10]], [[20, 24]]]).reshape(1, 2, 2)

    def run(backend):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            out = elastic(
                lamb,
                mu,
                buoyancy,
                5.0,
                0.0008,
                source_amplitudes_y=src,
                source_locations_y=sl,
                receiver_locations_y=rl,
                pml_width=10,
                pml_freq=15.0,
                nt=nt,
                mpml_fraction=0.2,
                backend=backend,
            )
        return out.receiver_amplitudes_y, out.vy_0, out.vx_0

    rc, vyc, vxc = run("compiled")
    re, vye, vxe = run("eager")
    assert torch.allclose(rc, re, atol=1e-10, rtol=1e-6)
    assert torch.allclose(vyc, vye, atol=1e-10, rtol=1e-6)
    assert torch.allclose(vxc, vxe, atol=1e-10, rtol=1e-6)


# ---------------------------------------------------------------------------
# Gate 3: interior accuracy unchanged before reflections arrive
# ---------------------------------------------------------------------------


def test_interior_accuracy_unchanged():
    """p=0.2 leaves the interior field unchanged before boundaries matter.

    The cross-damping lives only inside the PML strips, so a wave that has not
    yet reached them must be identical to the p=0 case.
    """
    npml = 20
    ny = nx = 120 + 2 * npml
    dtype = torch.float64
    lamb, mu, buoyancy = _homogeneous(ny, nx, 2000.0, 1200.0, 2200.0, dtype)
    nt = 200  # direct wave still mid-interior; reflections not yet returned
    src = (ricker(15.0, nt, 0.0008, 1.0 / 15.0).to(dtype) * 1e6).reshape(1, 1, nt)
    cy = cx = ny // 2
    sl = torch.tensor([[[cy, cx]]])

    def run(p):
        out = elastic(
            lamb,
            mu,
            buoyancy,
            5.0,
            0.0008,
            source_amplitudes_y=src,
            source_locations_y=sl,
            pml_width=npml,
            pml_freq=15.0,
            nt=nt,
            mpml_fraction=p,
        )
        return out.vy_0[0, npml : npml + 120, npml : npml + 120].clone()

    v0 = run(0.0)
    v2 = run(0.2)
    rel = (v0 - v2).norm() / v0.norm()
    assert rel < 1e-6, f"interior differs by {rel:.2e}"


# ---------------------------------------------------------------------------
# Gate 4: absorption cost of p=0.2 is modest
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_absorption_cost_modest():
    """M-PML's non-matched reflection at p=0.2 stays modest (not a sponge)."""
    ny_int, nx_int = 120, 70
    npml = 20
    ny = ny_int + 2 * npml
    nx = nx_int + 2 * npml
    dtype = torch.float64
    lamb, mu, buoyancy = _homogeneous(ny, nx, 2000.0, 1200.0, 2200.0, dtype)
    seg, nseg = 50, 40  # 2000 steps
    src = (ricker(15.0, seg, 0.0008, 0.020).to(dtype) * 1e6).reshape(1, 1, seg)
    zero = torch.zeros_like(src)
    # Source near a corner to stress grazing incidence (the M-PML cost).
    sl = torch.tensor([[[npml + 8, npml + 8]]])

    def residual_over_peak(p):
        state = None
        energies = []
        for c in range(nseg):
            out = elastic(
                lamb,
                mu,
                buoyancy,
                5.0,
                0.0008,
                source_amplitudes_y=(src if c == 0 else zero),
                source_locations_y=sl,
                pml_width=npml,
                pml_freq=15.0,
                nt=seg,
                mpml_fraction=p,
                initial_state=state,
            )
            state = out
            vy = out.vy_0[0, npml : npml + ny_int, npml : npml + nx_int]
            vx = out.vx_0[0, npml : npml + ny_int, npml : npml + nx_int]
            energies.append(float((vy**2 + vx**2).sum()))
        e = torch.tensor(energies)
        late = e[int(0.75 * nseg) :].mean()
        return float(late / e.max())

    r0 = residual_over_peak(0.0)
    r2 = residual_over_peak(0.2)
    # The key claim: the M-PML absorption cost relative to the standard PML is
    # modest (measured ~1.002x for this configuration, i.e. negligible).
    assert r2 < 2 * r0, f"p=0.2 {r2:.2e} vs p=0 {r0:.2e}"
    # Absolute sanity: the boundary still absorbs well (the late window keeps
    # some decaying reverberation, so this is a loose cap, not a PML spec).
    assert r2 < 2e-2, f"p=0.2 residual/peak too large: {r2:.2e}"


# ---------------------------------------------------------------------------
# Gate 2: the instability reproduction
# ---------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore:At least six grid cells per wavelength:UserWarning")
@pytest.mark.filterwarnings("ignore::deepwave.ZeroWidthFaceWarning")
def test_instability_repro():
    """Reproduce the C-PML blow-up: unstable at p=0, stable at p=0.15.

    Thin high-Poisson slab between two facing vacuum free surfaces with x-only
    PML -- the archived cheap reproduction of the late-time elastic C-PML
    instability. At p=0 the energy grows exponentially; M-PML at p=0.15 keeps it
    bounded.
    """
    ny, nx, n_vac = 12, 70, 2
    nt_seg, n_chunks = 1000, 18  # 18000 steps
    dt, dx = 9e-4, 4.0
    dtype = torch.float64
    vp, vs, rho = 2000.0, 300.0, 2200.0
    mu_val = rho * vs * vs
    lamb_val = rho * (vp * vp - 2 * vs * vs)

    lamb = torch.full((ny, nx), lamb_val, dtype=dtype)
    mu = torch.full((ny, nx), mu_val, dtype=dtype)
    buoyancy = torch.full((ny, nx), 1.0 / rho, dtype=dtype)
    for r in list(range(n_vac)) + list(range(ny - n_vac, ny)):
        lamb[r, :] = 0.0
        mu[r, :] = 0.0
        buoyancy[r, :] = 0.0
    top_solid = n_vac
    pml_width = [0, 0, 30, 30]
    src = ricker(15.0, nt_seg, dt, 1.0 / 15.0).to(dtype).reshape(1, 1, nt_seg)
    zero = torch.zeros_like(src)
    sl = torch.tensor([[[top_solid, nx // 2]]])

    def final_energy(p):
        state = None
        peak = 0.0
        for c in range(n_chunks):
            out = elastic(
                lamb,
                mu,
                buoyancy,
                dx,
                dt,
                source_amplitudes_y=(src if c == 0 else zero),
                source_locations_y=sl,
                accuracy=4,
                pml_width=pml_width,
                pml_freq=15.0,
                nt=nt_seg,
                mpml_fraction=p,
                initial_state=state,
            )
            state = out
            energy = float((out.vy_0**2 + out.vx_0**2).sum())
            peak = max(peak, energy)
            if not math.isfinite(energy) or energy > 1e12:
                return energy, peak
        return energy, peak

    e0, _peak0 = final_energy(0.0)
    e15, _peak15 = final_energy(0.15)

    # p=0: unmistakable exponential blow-up.
    assert (not math.isfinite(e0)) or e0 > 1e6, (
        f"expected C-PML blow-up at p=0, got final energy {e0:.3e}"
    )
    # p=0.15: bounded (the late energy has decayed well below the peak).
    assert math.isfinite(e15)
    assert e15 < 1e-3, f"p=0.15 did not remain bounded: final energy {e15:.3e}"


# ---------------------------------------------------------------------------
# Gate 5: cross-backend gradient parity at p = 0.15
# ---------------------------------------------------------------------------


def _tiny_problem(dtype=torch.float64, device: str = "cpu"):
    # nt=24 at dt=0.0006 (0.0144 s) with peak_time=0.004 ensures the main
    # Ricker pulse propagates from (6, 7) through the M-PML border and back
    # to (4, 4), avoiding truncated-wavelet vacuous gradients (do not shrink nt).
    ny, nx = 12, 14
    lamb, mu, buoyancy = _homogeneous(ny, nx, 1600.0, 900.0, 2000.0, dtype)
    lamb, mu, buoyancy = lamb.to(device), mu.to(device), buoyancy.to(device)
    nt = 24
    src = (ricker(20.0, nt, 0.0006, 0.004).to(dtype) * 1e3).reshape(1, 1, nt).to(device)
    sl = torch.tensor([[[6, 7]]], device=device)
    rl = torch.tensor([[[4, 4]]], device=device)
    return lamb, mu, buoyancy, src, sl, rl, nt


@pytest.mark.parametrize(
    "device",
    ["cpu"]
    + (
        [pytest.param("cuda", marks=pytest.mark.gpu)]
        if torch.cuda.is_available()
        else []
    ),
)
def test_backend_parity_mpml_c_vs_eager(device: str):
    """The compiled and eager backends give matching non-zero gradients at p=0.15."""
    from helpers import assert_strict_parity

    lamb, mu, buoyancy, src, sl, rl, nt = _tiny_problem(device=device)

    def grads(backend):
        lamb_ = lamb.clone().requires_grad_(True)
        mu_ = mu.clone().requires_grad_(True)
        buoyancy_ = buoyancy.clone().requires_grad_(True)
        out = elastic(
            lamb_,
            mu_,
            buoyancy_,
            6.0,
            0.0006,
            source_amplitudes_y=src,
            source_locations_y=sl,
            receiver_locations_y=rl,
            pml_width=3,
            pml_freq=20.0,
            nt=nt,
            mpml_fraction=0.15,
            backend=backend,
        )
        loss = out.receiver_amplitudes_y.pow(2).sum()
        return torch.autograd.grad(loss, [lamb_, mu_, buoyancy_])

    gc = grads("compiled")
    ge = grads("eager")
    for idx, (a, b) in enumerate(zip(gc, ge, strict=True)):
        assert_strict_parity(
            a, b, rtol=1e-10, require_nonzero=True, label=f"mpml/{device}/g[{idx}]"
        )


# ---------------------------------------------------------------------------
# Validation and symbol presence
# ---------------------------------------------------------------------------


def test_mpml_p_validation():
    """mpml_fraction outside [0, 1) is rejected with a clear error."""
    lamb, mu, buoyancy, src, sl, _rl, nt = _tiny_problem()
    for bad in (-0.1, 1.0, 1.5):
        with pytest.raises(ValueError, match="mpml_fraction"):
            elastic(
                lamb,
                mu,
                buoyancy,
                6.0,
                0.0006,
                source_amplitudes_y=src,
                source_locations_y=sl,
                pml_width=3,
                pml_freq=20.0,
                nt=nt,
                mpml_fraction=bad,
            )


def test_mpml_requires_2d():
    """mpml_fraction > 0 is rejected for 1D propagation."""
    nx = 20
    dtype = torch.float64
    lamb = torch.full((nx,), 4e9, dtype=dtype)
    mu = torch.full((nx,), 1e9, dtype=dtype)
    buoyancy = torch.full((nx,), 1 / 2000, dtype=dtype)
    nt = 8
    src = (ricker(20.0, nt, 0.0006, 0.002).to(dtype)).reshape(1, 1, nt)
    sl = torch.tensor([[[10]]])
    with pytest.raises(ValueError, match="requires at least two spatial"):
        elastic(
            lamb,
            mu,
            buoyancy,
            6.0,
            0.0006,
            source_amplitudes_x=src,
            source_locations_x=sl,
            pml_width=3,
            pml_freq=20.0,
            nt=nt,
            mpml_fraction=0.2,
        )


def test_mpml_compiled_elastic_born_matches_eager():
    """Compiled M-PML on elastic_born matches eager forward and gradients."""
    from deepwave import elastic_born

    shape = (14, 14)
    dx, dt, nt = 5.0, 0.0005, 5
    torch.manual_seed(11)
    lamb = torch.full(shape, 4.0e9, dtype=torch.float64) + 1e8 * torch.randn(
        shape, dtype=torch.float64
    )
    mu = torch.full(shape, 2.0e9, dtype=torch.float64) + 5e7 * torch.randn(
        shape, dtype=torch.float64
    )
    buoy = torch.full(shape, 1.0 / 2000.0, dtype=torch.float64)
    dlamb = 1e7 * torch.randn(shape, dtype=torch.float64)
    dmu = 1e7 * torch.randn(shape, dtype=torch.float64)
    dbuoy = 1e-6 * torch.randn(shape, dtype=torch.float64)
    amp = torch.randn(1, 1, nt, dtype=torch.float64)
    src = torch.tensor([[[7, 7]]])
    rec = torch.tensor([[[5, 6], [8, 9]]])

    res = {}
    for backend in ("compiled", "eager"):
        ins = [
            t.clone().requires_grad_(True)
            for t in (lamb, mu, buoy, dlamb, dmu, dbuoy, amp)
        ]
        out = elastic_born(
            ins[0],
            ins[1],
            ins[2],
            dx,
            dt,
            dlamb=ins[3],
            dmu=ins[4],
            dbuoyancy=ins[5],
            source_amplitudes_y=ins[6],
            source_locations_y=src,
            sc_receiver_locations_y=rec,
            bg_receiver_locations_y=rec,
            pml_width=4,
            pml_freq=25.0,
            mpml_fraction=0.15,
            accuracy=4,
            backend=backend,
        )
        loss = (out.sc_receiver_amplitudes_y**2).sum() + (
            out.bg_receiver_amplitudes_y**2
        ).sum()
        grads = torch.autograd.grad(loss, ins)
        res[backend] = (
            out.sc_receiver_amplitudes_y.detach(),
            *(g.detach() for g in grads),
        )

    from helpers import assert_strict_parity

    for idx, (c_val, e_val) in enumerate(
        zip(res["compiled"], res["eager"], strict=True)
    ):
        assert_strict_parity(
            c_val,
            e_val,
            rtol=1e-11,
            require_nonzero=True,
            label=f"elastic_born_mpml[{idx}]",
        )
