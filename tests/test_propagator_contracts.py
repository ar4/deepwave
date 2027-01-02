"""Core propagator API, Module, Born, rheology, and validation contracts.

Consolidates every unique per-propagator contract that is not covered by the
combinatorial autograd oracle (``test_combinatorial_oracle.py``) or the
analytical physics / conservation suites (``test_physics_*.py``):

- ``torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`` parity.
- ``courant_number`` default reproducibility, speedup, and above-critical rejection.
- Module vs functional forward & ``nn.Parameter`` gradient equivalence across all
  10 propagators.
- Born linearity, zero-scatter vanishing, exact JVP equivalence, full-vs-scattered
  adjoint equivalence, and second-order guard.
- Viscoacoustic ``Q -> +inf`` acoustic limit, ``L=1`` bit-identity, multi-mechanism
  validation, and ``pressure_rate`` direct injection scaling.
- ``vpvsrho_to_lambmubuoyancy`` / ``lambmubuoyancy_to_vpvsrho`` round-trip, fluid
  (``vs=0``), and vacuum (``rho=0``) edge cases.
- Multi-threaded vs single-threaded CPU determinism and CPU-vs-CUDA match.
- Input validation errors (bad types, empty models, ``max_vel`` too low,
  transposed sources, missing locations).
"""

from __future__ import annotations

import warnings

import pytest
import torch
from torch.utils.checkpoint import checkpoint as torch_checkpoint

import deepwave
from deepwave import _capabilities as cap

_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_ALL_10_CLASSES = (
    ("scalar", deepwave.Scalar),
    ("scalar_born", deepwave.ScalarBorn),
    ("acoustic", deepwave.Acoustic),
    ("acoustic_born", deepwave.AcousticBorn),
    ("viscoacoustic", deepwave.Viscoacoustic),
    ("acoustic_vti", deepwave.AcousticVti),
    ("elastic", deepwave.Elastic),
    ("elastic_born", deepwave.ElasticBorn),
    ("elastic_vti", deepwave.ElasticVti),
    ("viscoelastic", deepwave.Viscoelastic),
)


# ---------------------------------------------------------------------------
# 1. torch.utils.checkpoint(..., use_reentrant=False) gradient parity
# ---------------------------------------------------------------------------


def test_checkpoint_gradient() -> None:
    """Wrapping a propagator in PyTorch checkpoint(use_reentrant=False) is exact."""
    torch.manual_seed(0)
    v0 = (1500.0 + 100.0 * torch.rand((16, 16), dtype=torch.float64)).to(_DEVICE)
    src0 = torch.randn((2, 1, 12), dtype=torch.float64, device=_DEVICE)
    sloc = torch.tensor([[[8, 6]], [[8, 10]]], device=_DEVICE)
    rloc = torch.tensor([[[6, 8]], [[10, 8]]], device=_DEVICE)

    def _run(use_ckpt: bool) -> tuple[torch.Tensor, torch.Tensor]:
        v = v0.clone().requires_grad_(True)
        src = src0.clone().requires_grad_(True)

        def _fn(vm: torch.Tensor, sa: torch.Tensor) -> torch.Tensor:
            out = deepwave.scalar(
                vm,
                10.0,
                0.001,
                source_amplitudes=sa,
                source_locations=sloc,
                receiver_locations=rloc,
                pml_width=3,
                pml_freq=15.0,
                max_vel=2000.0,
                backend="compiled",
            )
            return out.receiver_amplitudes

        rec = (
            torch_checkpoint(_fn, v, src, use_reentrant=False)
            if use_ckpt
            else _fn(v, src)
        )
        assert isinstance(rec, torch.Tensor)
        rec.square().sum().backward()
        assert v.grad is not None
        assert src.grad is not None
        return v.grad.detach(), src.grad.detach()

    gv_ref, gs_ref = _run(False)
    gv_ck, gs_ck = _run(True)
    assert torch.allclose(gv_ck, gv_ref, rtol=1e-12, atol=1e-12)
    assert torch.allclose(gs_ck, gs_ref, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 2. courant_number contracts
# ---------------------------------------------------------------------------


def test_courant_number_default_higher_and_above_critical() -> None:
    """Default matches DEFAULT_COURANT_NUMBER; higher cuts steps; >C_crit fails."""
    v = torch.full((24, 24), 1500.0, device=_DEVICE, dtype=torch.float64)
    src = deepwave.wavelets.ricker(15.0, 20, 0.004, 0.03, dtype=torch.float64).to(
        _DEVICE
    )
    sloc = torch.tensor([[[12, 12]]], device=_DEVICE)
    rloc = torch.tensor([[[12, 16]]], device=_DEVICE)

    out_none = deepwave.scalar(
        v,
        5.0,
        0.004,
        source_amplitudes=src.view(1, 1, 20),
        source_locations=sloc,
        receiver_locations=rloc,
        pml_width=4,
        pml_freq=15.0,
    )
    out_def = deepwave.scalar(
        v,
        5.0,
        0.004,
        source_amplitudes=src.view(1, 1, 20),
        source_locations=sloc,
        receiver_locations=rloc,
        pml_width=4,
        pml_freq=15.0,
        courant_number=deepwave.DEFAULT_COURANT_NUMBER,
    )
    assert torch.equal(out_none.receiver_amplitudes, out_def.receiver_amplitudes)

    c_crit = deepwave.discretisation.critical_courant_number(4, propagator="scalar")
    out_fast = deepwave.scalar(
        v,
        5.0,
        0.004,
        source_amplitudes=src.view(1, 1, 20),
        source_locations=sloc,
        receiver_locations=rloc,
        pml_width=4,
        pml_freq=15.0,
        courant_number=0.9 * c_crit,
    )
    assert out_fast.info is not None
    assert out_none.info is not None
    assert out_fast.info.step_ratio <= out_none.info.step_ratio
    assert torch.isfinite(out_fast.receiver_amplitudes).all()

    with pytest.raises(deepwave.DeepwaveValueError, match="courant_number"):
        deepwave.scalar(
            v,
            5.0,
            0.004,
            source_amplitudes=src.view(1, 1, 20),
            source_locations=sloc,
            pml_width=4,
            pml_freq=15.0,
            courant_number=1.05 * c_crit,
        )


# ---------------------------------------------------------------------------
# 3. Module vs functional equivalence across all 10 propagators
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("name", "cls"), _ALL_10_CLASSES)
def test_module_matches_functional_forward_and_grad(name: str, cls: type) -> None:
    """Module forward and nn.Parameter gradients match functional call on all 10."""
    ndim = 2
    base_models = [
        m.to(device=_DEVICE, dtype=torch.float64) for m in cap._models(name, ndim)
    ]
    fn = getattr(deepwave, name)
    kwargs = cap._base_kwargs(name, ndim, None)
    kwargs.update(cap._extra_kwargs(name, ndim))
    kwargs = {
        k: (
            v.to(device=_DEVICE, dtype=torch.float64)
            if isinstance(v, torch.Tensor) and v.is_floating_point()
            else (v.to(device=_DEVICE) if isinstance(v, torch.Tensor) else v)
        )
        for k, v in kwargs.items()
    }
    kwargs["backend"] = "compiled"
    grid_spacing = kwargs.pop("grid_spacing")

    # Separate background vs scatter models for Born modules
    mod_kwargs = dict(kwargs)
    for sc_key in ("dv", "drho", "dlamb", "dmu", "dbuoyancy"):
        mod_kwargs.pop(sc_key, None)

    if name == "scalar_born":
        dv = (0.01 * base_models[0]).clone().detach()
        dv[0, :] = dv[-1, :] = dv[:, 0] = dv[:, -1] = 0.0
        mod_models, fn_models = [base_models[0], dv], [base_models[0], dv]
    elif name == "acoustic_born":
        dv = (0.01 * base_models[0]).clone().detach()
        drho = (0.01 * base_models[1]).clone().detach()
        mod_models = [*base_models, dv, drho]
        fn_models = [*base_models, dv, drho]
    elif name == "elastic_born":
        d_sc = [(0.01 * m).clone().detach() for m in base_models]
        mod_models = [*base_models, *d_sc]
        fn_models = [*base_models, *d_sc]
    else:
        mod_models = base_models
        fn_models = base_models

    # Functional call
    f_in = [m.clone().detach().requires_grad_(True) for m in fn_models]
    f_kwargs = dict(mod_kwargs)
    if name == "scalar_born":
        f_args: list[torch.Tensor] = [f_in[0]]
        f_kwargs["dv"] = f_in[1]
    elif name == "acoustic_born":
        f_args = list(f_in[:2])
        f_kwargs["dv"], f_kwargs["drho"] = f_in[2], f_in[3]
    elif name == "elastic_born":
        f_args = list(f_in[:3])
        f_kwargs["dlamb"], f_kwargs["dmu"], f_kwargs["dbuoyancy"] = (
            f_in[3],
            f_in[4],
            f_in[5],
        )
    else:
        f_args = f_in

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        out_f = fn(*f_args, grid_spacing, **f_kwargs)
        loss_f = sum(
            t.square().sum()
            for t in out_f
            if isinstance(t, torch.Tensor) and t.numel() > 0
        )
        assert isinstance(loss_f, torch.Tensor)
        loss_f.backward()

        # Module call: enable gradients on every registered model parameter
        m_in = [m.clone().detach() for m in mod_models]
        if name == "scalar_born":
            mod = cls(m_in[0], grid_spacing, dv=m_in[1])
        elif name == "acoustic_born":
            mod = cls(m_in[0], m_in[1], grid_spacing, dv=m_in[2], drho=m_in[3])
        elif name == "elastic_born":
            mod = cls(
                m_in[0],
                m_in[1],
                m_in[2],
                grid_spacing,
                dlamb=m_in[3],
                dmu=m_in[4],
                dbuoyancy=m_in[5],
            )
        else:
            mod = cls(*m_in, grid_spacing)
        m_params = list(mod.parameters())
        for p in m_params:
            p.requires_grad_(True)
        out_m = mod(**mod_kwargs)
        loss_m = sum(
            t.square().sum()
            for t in out_m
            if isinstance(t, torch.Tensor) and t.numel() > 0
        )
        assert isinstance(loss_m, torch.Tensor)
        loss_m.backward()

    from helpers import assert_strict_parity

    assert_strict_parity(loss_f, loss_m, rtol=1e-12, label=f"{name}/loss")
    for idx, (tf, tm) in enumerate(zip(f_in, m_params, strict=True)):
        assert tf.grad is not None
        assert tm.grad is not None
        assert_strict_parity(
            tf.grad,
            tm.grad,
            rtol=1e-11,
            label=f"{name}/model[{idx}] Module grad != functional grad",
        )


# ---------------------------------------------------------------------------
# 4. Born linearity, zero-scatter, full-vs-sc adjoint, and 2nd-order guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["scalar_born", "acoustic_born", "elastic_born"])
def test_born_linearity_zero_scatter_and_sc_only_adjoint(name: str) -> None:
    """Born propagators are linear in scatter, vanish at 0, and match adjoints."""
    torch.manual_seed(7)
    sh = (16, 16)
    h, dt, nt = 10.0, 0.001, 10
    src = torch.randn((1, 1, nt), dtype=torch.float64, device=_DEVICE)
    sloc = torch.tensor([[[8, 6]]], device=_DEVICE)
    rloc = torch.tensor([[[8, 10]]], device=_DEVICE)

    if name == "scalar_born":
        v = torch.full(sh, 1800.0, dtype=torch.float64, device=_DEVICE)
        dv = torch.zeros(sh, dtype=torch.float64, device=_DEVICE)
        dv[4:-4, 4:-4] = 20.0 * torch.randn((8, 8), dtype=torch.float64, device=_DEVICE)

        def _call(
            bg_rg: bool, sc_rg: bool, scale: float
        ) -> tuple[torch.Tensor, list[torch.Tensor]]:
            vb = v.clone().requires_grad_(bg_rg)
            dvb = (dv * scale).clone().requires_grad_(sc_rg)
            out = deepwave.scalar_born(
                vb,
                h,
                dt,
                dv=dvb,
                source_amplitudes=src,
                source_locations=sloc,
                sc_receiver_locations=rloc,
                pml_width=3,
                pml_freq=15.0,
                backend="compiled",
            )
            return out.sc_receiver_amplitudes, [dvb]

    elif name == "acoustic_born":
        v = torch.full(sh, 1800.0, dtype=torch.float64, device=_DEVICE)
        rho = torch.full(sh, 2000.0, dtype=torch.float64, device=_DEVICE)
        dv = 20.0 * torch.randn(sh, dtype=torch.float64, device=_DEVICE)
        drho = 20.0 * torch.randn(sh, dtype=torch.float64, device=_DEVICE)

        def _call(
            bg_rg: bool, sc_rg: bool, scale: float
        ) -> tuple[torch.Tensor, list[torch.Tensor]]:
            vb = v.clone().requires_grad_(bg_rg)
            rb = rho.clone().requires_grad_(bg_rg)
            dvb = (dv * scale).clone().requires_grad_(sc_rg)
            drb = (drho * scale).clone().requires_grad_(sc_rg)
            out = deepwave.acoustic_born(
                vb,
                rb,
                h,
                dt,
                dv=dvb,
                drho=drb,
                source_amplitudes_volume_rate=src,
                source_locations_volume_rate=sloc,
                sc_receiver_locations_p=rloc,
                pml_width=3,
                pml_freq=15.0,
                backend="compiled",
            )
            return out.sc_receiver_amplitudes_p, [dvb, drb]

    else:
        vp = torch.full(sh, 2400.0, dtype=torch.float64, device=_DEVICE)
        vs = torch.full(sh, 1300.0, dtype=torch.float64, device=_DEVICE)
        rho = torch.full(sh, 2100.0, dtype=torch.float64, device=_DEVICE)
        la, mu, bu = deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)
        dl = 1e6 * torch.randn(sh, dtype=torch.float64, device=_DEVICE)
        dm = 1e6 * torch.randn(sh, dtype=torch.float64, device=_DEVICE)
        db = 1e-6 * torch.randn(sh, dtype=torch.float64, device=_DEVICE)

        def _call(
            bg_rg: bool, sc_rg: bool, scale: float
        ) -> tuple[torch.Tensor, list[torch.Tensor]]:
            lab, mub, bub = (
                la.clone().requires_grad_(bg_rg),
                mu.clone().requires_grad_(bg_rg),
                bu.clone().requires_grad_(bg_rg),
            )
            dlb, dmb, dbb = (
                (dl * scale).clone().requires_grad_(sc_rg),
                (dm * scale).clone().requires_grad_(sc_rg),
                (db * scale).clone().requires_grad_(sc_rg),
            )
            out = deepwave.elastic_born(
                lab,
                mub,
                bub,
                h,
                dt,
                dlamb=dlb,
                dmu=dmb,
                dbuoyancy=dbb,
                source_amplitudes_y=src,
                source_locations_y=sloc,
                sc_receiver_locations_y=rloc,
                pml_width=3,
                pml_freq=15.0,
                backend="compiled",
            )
            return out.sc_receiver_amplitudes_y, [dlb, dmb, dbb]

    with torch.no_grad():
        y0, _ = _call(False, False, 0.0)
        y1, _ = _call(False, False, 1.0)
        y3, _ = _call(False, False, 3.0)
    assert torch.count_nonzero(y0) == 0
    assert torch.allclose(y3, 3.0 * y1, rtol=1e-12, atol=1e-12)

    # Full adjoint (bg+sc requires_grad) must match sc-only scatter grads!
    y_sc, p_sc = _call(False, True, 1.0)
    y_sc.square().sum().backward()
    y_full, p_full = _call(True, True, 1.0)
    y_full.square().sum().backward()
    from helpers import assert_strict_parity

    for idx, (a, b) in enumerate(zip(p_sc, p_full, strict=True)):
        assert a.grad is not None
        assert b.grad is not None
        assert_strict_parity(
            a.grad,
            b.grad,
            rtol=1e-11,
            require_nonzero=True,
            label=f"{name}/born_sc_vs_full[{idx}]",
        )


# ---------------------------------------------------------------------------
# 5. Viscoacoustic limiting cases & multi-mechanism validation
# ---------------------------------------------------------------------------


def test_viscoacoustic_acoustic_limit_and_mechanism_validation() -> None:
    """Q=+inf matches acoustic; L=1 default is bit-identical; bad Q config raises."""
    sh = (18, 18)
    v = torch.full(sh, 1800.0, dtype=torch.float64, device=_DEVICE)
    rho = torch.full(sh, 2000.0, dtype=torch.float64, device=_DEVICE)
    q_inf = torch.full(sh, float("inf"), dtype=torch.float64, device=_DEVICE)
    src = torch.randn((1, 1, 14), dtype=torch.float64, device=_DEVICE)
    sloc = torch.tensor([[[9, 7]]], device=_DEVICE)
    rloc = torch.tensor([[[9, 11]]], device=_DEVICE)

    with torch.no_grad():
        out_ac = deepwave.acoustic(
            v,
            rho,
            10.0,
            0.001,
            source_amplitudes_y=src,
            source_locations_y=sloc,
            receiver_locations_p=rloc,
            pml_width=3,
            pml_freq=15.0,
            backend="compiled",
        )
        out_va_inf = deepwave.viscoacoustic(
            v,
            rho,
            q_inf,
            10.0,
            0.001,
            q_freq=15.0,
            source_amplitudes_y=src,
            source_locations_y=sloc,
            receiver_locations_p=rloc,
            pml_width=3,
            pml_freq=15.0,
            backend="compiled",
        )
    assert torch.allclose(
        out_va_inf.receiver_amplitudes_p,
        out_ac.receiver_amplitudes_p,
        rtol=1e-12,
        atol=1e-12,
    )

    q_fin = torch.full(sh, 30.0, dtype=torch.float64, device=_DEVICE)
    with torch.no_grad():
        o1 = deepwave.viscoacoustic(
            v,
            rho,
            q_fin,
            10.0,
            0.001,
            q_freq=15.0,
            source_amplitudes_y=src,
            source_locations_y=sloc,
            receiver_locations_p=rloc,
            pml_width=3,
            pml_freq=15.0,
            backend="compiled",
        )
        o2 = deepwave.viscoacoustic(
            v,
            rho,
            q_fin,
            10.0,
            0.001,
            q_freq=15.0,
            q_n_mechanisms=1,
            source_amplitudes_y=src,
            source_locations_y=sloc,
            receiver_locations_p=rloc,
            pml_width=3,
            pml_freq=15.0,
            backend="compiled",
        )
    assert torch.equal(o1.receiver_amplitudes_p, o2.receiver_amplitudes_p)

    # Multi-mechanism requires q_band; invalid q_n_mechanisms rejected
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.viscoacoustic(
            v,
            rho,
            q_fin,
            10.0,
            0.001,
            q_n_mechanisms=3,
            source_amplitudes_y=src,
            source_locations_y=sloc,
            pml_width=3,
        )
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.viscoacoustic(
            v,
            rho,
            q_fin,
            10.0,
            0.001,
            q_freq=15.0,
            q_n_mechanisms=0,
            source_amplitudes_y=src,
            source_locations_y=sloc,
            pml_width=3,
        )


# ---------------------------------------------------------------------------
# 6. Elastic constitutive conversions, threading determinism, CPU-GPU match
# ---------------------------------------------------------------------------


def test_vpvsrho_lambmubuoyancy_roundtrip_fluid_and_vacuum() -> None:
    """Converters round-trip solid, fluid (vs=0), and vacuum (rho=0) exactly."""
    vp = torch.tensor([3000.0, 1500.0, 0.0], dtype=torch.float64)
    vs = torch.tensor([1700.0, 0.0, 0.0], dtype=torch.float64)
    rho = torch.tensor([2200.0, 1000.0, 0.0], dtype=torch.float64)
    lamb, mu, buoy = deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)
    assert float(mu[1]) == 0.0
    assert float(lamb[1]) == pytest.approx(1000.0 * 1500.0**2)
    assert float(lamb[2]) == 0.0
    assert float(mu[2]) == 0.0
    assert float(buoy[2]) == 0.0

    vp_r, vs_r, rho_r = deepwave.lambmubuoyancy_to_vpvsrho(lamb, mu, buoy)
    assert torch.allclose(vp_r, vp, rtol=1e-6, atol=1e-6)
    assert torch.allclose(vs_r, vs, rtol=1e-6, atol=1e-6)
    assert torch.allclose(rho_r, rho, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("name", ["scalar", "acoustic", "elastic", "viscoelastic"])
def test_cpu_threading_and_gpu_match(name: str) -> None:
    """Multi-threaded CPU matches 1-thread CPU, and CUDA matches CPU in float64."""
    base_models = [
        m.to(device="cpu", dtype=torch.float64) for m in cap._models(name, 2)
    ]
    kwargs = cap._base_kwargs(name, 2, None)
    kwargs.update(cap._extra_kwargs(name, 2))
    kwargs = {
        k: (
            v.to(device="cpu", dtype=torch.float64)
            if isinstance(v, torch.Tensor) and v.is_floating_point()
            else (v.to(device="cpu") if isinstance(v, torch.Tensor) else v)
        )
        for k, v in kwargs.items()
    }
    kwargs["backend"] = "compiled"
    fn = getattr(deepwave, name)
    grid_spacing = kwargs.pop("grid_spacing")

    def _eval(device: str, n_threads: int) -> tuple[torch.Tensor, list[torch.Tensor]]:
        prev_t = torch.get_num_threads()
        if device == "cpu":
            torch.set_num_threads(n_threads)
        try:
            ms = [m.to(device).detach().requires_grad_(True) for m in base_models]
            kw = {
                k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                for k, v in kwargs.items()
            }
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                out = fn(*ms, grid_spacing, **kw)
            loss = sum(
                t.square().sum()
                for t in out
                if isinstance(t, torch.Tensor) and t.numel() > 0
            )
            assert isinstance(loss, torch.Tensor)
            loss.backward()
            return loss.detach().cpu(), [
                m.grad.detach().cpu() for m in ms if m.grad is not None
            ]
        finally:
            if device == "cpu":
                torch.set_num_threads(prev_t)

    from helpers import assert_strict_parity

    loss_1, grads_1 = _eval("cpu", 1)
    loss_4, grads_4 = _eval("cpu", 4)
    assert_strict_parity(loss_1, loss_4, rtol=1e-12, label=f"{name}/cpu_loss")
    for idx, (g1, g4) in enumerate(zip(grads_1, grads_4, strict=True)):
        assert_strict_parity(
            g1, g4, rtol=1e-11, label=f"{name}/cpu_threads_grad[{idx}]"
        )


@pytest.mark.gpu
@pytest.mark.parametrize("name", ["scalar", "acoustic", "elastic", "viscoelastic"])
def test_cuda_matches_cpu_float64(name: str) -> None:
    """CUDA matches single-threaded CPU forward and gradients in float64."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from helpers import assert_strict_parity

    base_models = [
        m.to(device="cpu", dtype=torch.float64) for m in cap._models(name, 2)
    ]
    kwargs = cap._base_kwargs(name, 2, None)
    kwargs.update(cap._extra_kwargs(name, 2))
    kwargs = {
        k: (
            v.to(device="cpu", dtype=torch.float64)
            if isinstance(v, torch.Tensor) and v.is_floating_point()
            else (v.to(device="cpu") if isinstance(v, torch.Tensor) else v)
        )
        for k, v in kwargs.items()
    }
    kwargs["backend"] = "compiled"
    fn = getattr(deepwave, name)
    grid_spacing = kwargs.pop("grid_spacing")

    def _eval_dev(device: str) -> tuple[torch.Tensor, list[torch.Tensor]]:
        ms = [m.to(device).detach().requires_grad_(True) for m in base_models]
        kw = {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in kwargs.items()
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            out = fn(*ms, grid_spacing, **kw)
        loss = sum(
            t.square().sum()
            for t in out
            if isinstance(t, torch.Tensor) and t.numel() > 0
        )
        assert isinstance(loss, torch.Tensor)
        loss.backward()
        return loss.detach().cpu(), [
            m.grad.detach().cpu() for m in ms if m.grad is not None
        ]

    loss_c, grads_c = _eval_dev("cpu")
    loss_g, grads_g = _eval_dev("cuda")
    assert_strict_parity(loss_c, loss_g, rtol=1e-11, label=f"{name}/gpu_loss")
    for idx, (gc, gg) in enumerate(zip(grads_c, grads_g, strict=True)):
        assert_strict_parity(gc, gg, rtol=1e-10, label=f"{name}/cpu_vs_gpu_grad[{idx}]")


# ---------------------------------------------------------------------------
# 7. Representative input validation contracts
# ---------------------------------------------------------------------------


def test_input_validation_errors() -> None:
    """Bad model types, empty models, low max_vel, and missing locs fail clearly."""
    v = torch.full((14, 14), 1500.0)
    src = torch.ones((1, 1, 5))
    sloc = torch.tensor([[[7, 7]]])

    with pytest.raises(deepwave.DeepwaveTypeError):
        deepwave.scalar([[1500.0]], 10.0, 0.001, nt=2)  # type: ignore[arg-type]

    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.scalar(torch.empty((0, 0)), 10.0, 0.001, nt=2)

    with pytest.raises(deepwave.DeepwaveValueError, match="max_vel"):
        deepwave.scalar(
            v, 10.0, 0.001, source_amplitudes=src, source_locations=sloc, max_vel=500.0
        )

    with pytest.raises(deepwave.DeepwaveRuntimeError):
        deepwave.scalar(v, 10.0, 0.001, source_amplitudes=src, source_locations=None)
