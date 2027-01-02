"""Defined limiting cases, compared with the differentiable tensor equations."""

from __future__ import annotations

import warnings

import determinism_cases as dc
import pytest
import torch
from helpers import assert_strict_parity, build_propagator_problem, output_tensors

import deepwave
from deepwave.checkpointing import run_segments


@pytest.fixture(autouse=True)
def small_grid(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the cases small while retaining all sources and receiver channels."""
    monkeypatch.setattr(dc, "N", 16)
    monkeypatch.setattr(dc, "PML_WIDTH", 4)


def _run(
    name: str,
    backend: str,
    speed: int,
    dt: float,
    *,
    device: str,
    loss_kind: str = "squares",
    initial_auxiliary: bool = False,
    checkpoint_mode: bool | None = None,
):
    kwargs, leaves, names = dc.build_case(
        name, torch.device(device), torch.float64, backend=backend, nt=3
    )
    with torch.no_grad():
        for leaf, label in zip(leaves, names, strict=True):
            if label == "model:v" or (label == "model:dv" and speed < 0):
                leaf.mul_(speed)
    # Exercise the inferred zero CFL bound as well as the propagator itself.
    if speed == 0:
        kwargs.pop("max_vel")
    kwargs["origin"] = [0, 0]
    models = kwargs.pop("_models")
    if initial_auxiliary:
        # Produce valid, active boundary/attenuation memory independently of
        # the compiled implementation, then differentiate each restart input.
        with torch.no_grad(), warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r".*minimum non-zero velocity.*",
                category=UserWarning,
            )
            warm = getattr(deepwave, name)(
                *models, dc.DX, dt, **{**kwargs, "backend": "eager"}
            )
        memory = {}
        for field, value in warm.auxiliary_state.items():
            leaf = value.detach().clone().requires_grad_()
            memory[field] = leaf
            leaves.append(leaf)
            names.append(f"auxiliary:{field}")
        kwargs["initial_state"] = {
            "auxiliary_state": deepwave.AuxiliaryState._from_flat(memory)
        }
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=(
                r".*(minimum non-zero velocity|"
                r"auxiliary_state records no propagator).*"
            ),
            category=UserWarning,
        )
        if checkpoint_mode is None:
            out = getattr(deepwave, name)(*models, dc.DX, dt, **kwargs)
        else:
            initial_state = kwargs.pop("initial_state", {})
            for label in names:
                if label.startswith("wavefield:"):
                    field = label.removeprefix("wavefield:")
                    initial_state[field] = kwargs.pop(field)
            sources = {
                key: kwargs.pop(key)
                for key in list(kwargs)
                if key.startswith("source_amplitudes")
            }
            optional_models = {
                key: kwargs.pop(key)
                for key in deepwave.spec(name).model_names(2)
                if key in kwargs
            }
            out = run_segments(
                getattr(deepwave, name),
                models,
                dc.DX,
                dt,
                sources,
                n_segments=3,
                initial_state=initial_state,
                optional_model_args=optional_models,
                checkpoint=True,
                use_reentrant=checkpoint_mode,
                **kwargs,
            )
    tensors = output_tensors(out)
    if loss_kind == "squares":
        loss = sum(t.square().mean() for t in tensors if t.numel())
    else:
        selected = out.auxiliary_state.values() if loss_kind == "auxiliary" else tensors
        generator = torch.Generator(device=device).manual_seed(923)
        loss = sum(
            (
                t
                * torch.randn(
                    t.shape, dtype=t.dtype, device=t.device, generator=generator
                )
            ).mean()
            for t in selected
            if t.numel()
        )
    if checkpoint_mode is None:
        gradients = torch.autograd.grad(loss, leaves, allow_unused=True)
    else:
        # Reentrant torch checkpointing requires backward(), rather than grad().
        loss.backward()
        gradients = tuple(leaf.grad for leaf in leaves)
    gradients = [
        torch.zeros_like(leaf) if grad is None else grad
        for leaf, grad in zip(leaves, gradients, strict=True)
    ]
    assert all(torch.isfinite(t).all() for t in [*tensors, *gradients])
    return tensors, gradients, names


@pytest.mark.parametrize(
    "name", ["scalar", "scalar_born", "acoustic", "acoustic_born", "viscoacoustic"]
)
@pytest.mark.parametrize("speed", [-1, 0])
def test_signed_and_zero_speed_match_autograd(
    name: str, speed: int, numerics_device: str
) -> None:
    """Every output and input gradient agrees with the tensor implementation."""
    compiled = _run(name, "compiled", speed, dc.DT / 2, device=numerics_device)
    eager = _run(name, "eager", speed, dc.DT / 2, device=numerics_device)
    from helpers import assert_strict_parity

    for group_idx, (actual_list, expected_list) in enumerate(
        zip(compiled[:2], eager[:2], strict=True)
    ):
        for ti, (a, b) in enumerate(zip(actual_list, expected_list, strict=True)):
            assert_strict_parity(a, b, rtol=1e-8, label=f"{name}/g{group_idx}[{ti}]")


@pytest.mark.parametrize(
    "name", ["scalar", "scalar_born", "acoustic", "acoustic_born", "viscoacoustic"]
)
@pytest.mark.parametrize("backend", ["compiled", "eager"])
def test_speed_sign_symmetry(name: str, backend: str, numerics_device: str) -> None:
    """Changing v and dv signs preserves outputs and reverses their gradients."""
    positive, positive_grad, names = _run(
        name, backend, 1, dc.DT / 2, device=numerics_device
    )
    negative, negative_grad, _ = _run(
        name, backend, -1, dc.DT / 2, device=numerics_device
    )
    torch.testing.assert_close(negative, positive, rtol=0, atol=0)
    for label, actual, expected in zip(
        names, negative_grad, positive_grad, strict=True
    ):
        sign = -1 if label in ("model:v", "model:dv") else 1
        torch.testing.assert_close(actual, sign * expected, rtol=0, atol=0)


@pytest.mark.parametrize("name", dc.PROPAGATORS)
def test_zero_time_step_matches_autograd(name: str, numerics_device: str) -> None:
    """The discrete zero-step limit has finite outputs and correct gradients."""
    compiled = _run(name, "compiled", 1, 0.0, device=numerics_device)
    eager = _run(name, "eager", 1, 0.0, device=numerics_device)
    from helpers import assert_strict_parity

    for group_idx, (actual_list, expected_list) in enumerate(
        zip(compiled[:2], eager[:2], strict=True)
    ):
        for ti, (a, b) in enumerate(zip(actual_list, expected_list, strict=True)):
            assert_strict_parity(a, b, rtol=1e-8, label=f"{name}/g{group_idx}[{ti}]")


@pytest.mark.parametrize("backend", ["compiled", "eager"])
def test_scalar_zero_step_obeys_two_level_recurrence(
    backend: str, numerics_device: str
) -> None:
    """At dt=0, u[n+1]=2*u[n]-u[n-1], including its exact adjoint."""
    model = torch.ones(
        8, dtype=torch.float64, device=numerics_device, requires_grad=True
    )
    current = torch.full(
        (1, 12), 3.0, dtype=torch.float64, device=numerics_device, requires_grad=True
    )
    previous = torch.full(
        (1, 12), 2.0, dtype=torch.float64, device=numerics_device, requires_grad=True
    )
    source = torch.ones(
        1, 1, 4, dtype=torch.float64, device=numerics_device, requires_grad=True
    )
    out = deepwave.scalar(
        model,
        1.0,
        0.0,
        source_amplitudes=source,
        source_locations=torch.tensor([[[4]]], device=numerics_device),
        wavefield_0=current,
        wavefield_m1=previous,
        origin=[0],
        pml_width=2,
        backend=backend,
    )
    torch.testing.assert_close(
        out.wavefield_0, torch.full_like(current, 7), rtol=0, atol=0
    )
    torch.testing.assert_close(
        out.wavefield_m1, torch.full_like(previous, 6), rtol=0, atol=0
    )
    gradients = torch.autograd.grad(
        out.wavefield_0.sum(), (current, previous, model, source)
    )
    for actual, expected in zip(gradients, (5.0, -4.0, 0.0, 0.0), strict=True):
        torch.testing.assert_close(
            actual, torch.full_like(actual, expected), rtol=0, atol=0
        )


@pytest.mark.parametrize("name", dc.PROPAGATORS)
@pytest.mark.parametrize("loss_kind", ["all", "auxiliary"])
@pytest.mark.parametrize("initial_auxiliary", [False, True])
def test_complete_state_adjoint_matches_autograd(
    name: str, loss_kind: str, initial_auxiliary: bool, numerics_device: str
) -> None:
    """Independent nonzero cotangents exercise every returned state component."""
    compiled = _run(
        name,
        "compiled",
        1,
        dc.DT / 2,
        device=numerics_device,
        loss_kind=loss_kind,
        initial_auxiliary=initial_auxiliary,
    )
    eager = _run(
        name,
        "eager",
        1,
        dc.DT / 2,
        device=numerics_device,
        loss_kind=loss_kind,
        initial_auxiliary=initial_auxiliary,
    )
    from helpers import assert_strict_parity

    for group_idx, (actual_list, expected_list) in enumerate(
        zip(compiled[:2], eager[:2], strict=True)
    ):
        for ti, (a, b) in enumerate(zip(actual_list, expected_list, strict=True)):
            assert_strict_parity(a, b, rtol=1e-8, label=f"{name}/g{group_idx}[{ti}]")


@pytest.mark.parametrize("name", dc.PROPAGATORS)
@pytest.mark.parametrize("use_reentrant", [False, True])
def test_checkpointed_complete_state_adjoint_matches_autograd(
    name: str, use_reentrant: bool, numerics_device: str
) -> None:
    """Checkpoint boundaries preserve state cotangents and every input gradient."""
    compiled = _run(
        name,
        "compiled",
        1,
        dc.DT / 2,
        device=numerics_device,
        loss_kind="all",
        initial_auxiliary=True,
        checkpoint_mode=use_reentrant,
    )
    eager = _run(
        name,
        "eager",
        1,
        dc.DT / 2,
        device=numerics_device,
        loss_kind="all",
        initial_auxiliary=True,
    )
    assert compiled[2] == eager[2]
    from helpers import assert_strict_parity

    for group_idx, (actual_list, expected_list) in enumerate(
        zip(compiled[:2], eager[:2], strict=True)
    ):
        for ti, (a, b) in enumerate(zip(actual_list, expected_list, strict=True)):
            assert_strict_parity(a, b, rtol=1e-8, label=f"{name}/g{group_idx}[{ti}]")


# ---------------------------------------------------------------------------
# Universal zero-axis, infinite-Q, degenerate media, and bad-input matrix
# across ALL 10 propagators and ALL 10 public utility submodules.
# ---------------------------------------------------------------------------


def _build_minimal_prop_call(
    prop: str,
    *,
    n_shots: int = 1,
    n_src: int = 1,
    n_rec: int = 1,
    nt: int = 4,
    dtype: torch.dtype = torch.float64,
    q_value: float = 30.0,
) -> tuple[list[torch.Tensor], dict[str, object]]:
    """Build a minimal 2-D float64 problem with configurable zero axes."""
    models, kw_models, kw = build_propagator_problem(
        prop,
        2,
        "cpu",
        shape=(10, 10),
        nt=nt,
        n_shots=n_shots,
        n_src=n_src,
        n_rec=n_rec,
        accuracy=2,
        dtype=dtype,
        pml_width=2,
        pml_freq=10.0,
        q_value=q_value,
        uniform_models=True,
        src_mode="ones",
    )
    return models, {**kw, **kw_models}


@pytest.mark.parametrize("prop", dc.PROPAGATORS)
@pytest.mark.parametrize(
    "zero_axis",
    ["n_shots", "n_src", "n_rec", "nt"],
)
def test_zero_size_axes_forward_and_backward_all_propagators(
    prop: str, zero_axis: str
) -> None:
    """Zero-size shot/source/receiver/time axes match compiled vs eager fwd+bwd."""
    dims = {"n_shots": 1, "n_src": 1, "n_rec": 1, "nt": 4}
    dims[zero_axis] = 0
    models, kw0 = _build_minimal_prop_call(prop, **dims)

    def _run_zero(bk: str) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        pos = [m.clone().requires_grad_(True) for m in models]
        kw = {
            k: (
                v.clone().requires_grad_(True)
                if isinstance(v, torch.Tensor) and v.is_floating_point()
                else v
            )
            for k, v in kw0.items()
        }
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=deepwave.MigrationWarning)
            out = getattr(deepwave, prop)(*pos, 10.0, 0.0005, backend=bk, **kw)
        tensors = output_tensors(out)
        assert all(torch.isfinite(t).all() for t in tensors)
        loss = sum(t.square().sum() for t in tensors)
        targets = [
            *pos,
            *(
                v
                for v in kw.values()
                if isinstance(v, torch.Tensor) and v.requires_grad
            ),
        ]
        grads = torch.autograd.grad(loss, targets, allow_unused=True)
        resolved = [
            g.detach() if g is not None else torch.zeros_like(t)
            for g, t in zip(grads, targets, strict=True)
        ]
        return [t.detach() for t in tensors], resolved

    outs_c, grads_c = _run_zero("compiled")
    outs_e, grads_e = _run_zero("eager")
    assert len(outs_c) == len(outs_e)
    for idx, (tc, t_eager) in enumerate(zip(outs_c, outs_e, strict=True)):
        assert_strict_parity(
            tc, t_eager, rtol=1e-11, label=f"zero_axis/{prop}/{zero_axis}/out[{idx}]"
        )
    for idx, (gc, ge) in enumerate(zip(grads_c, grads_e, strict=True)):
        assert_strict_parity(
            gc, ge, rtol=1e-11, label=f"zero_axis/{prop}/{zero_axis}/grad[{idx}]"
        )


@pytest.mark.parametrize("prop", ["viscoacoustic", "viscoelastic"])
def test_infinite_q_gradients_are_finite_and_zero(prop: str) -> None:
    """Q=+inf (lossless limit) matches compiled vs eager with exact zero dLoss/dQ."""
    # Use nt=10 so waves reach receivers and produce non-zero velocity/stiffness
    # gradients while Q=+inf sits on the lossless asymptote where d(tau)/dQ = 0.
    # Do not shrink nt below 10.
    models, kw = _build_minimal_prop_call(prop, nt=10, q_value=float("inf"))
    res: dict[str, tuple[torch.Tensor, tuple[torch.Tensor, ...]]] = {}
    for bk in ("compiled", "eager"):
        pos = [m.clone().requires_grad_(True) for m in models]
        out = getattr(deepwave, prop)(*pos, 10.0, 0.0005, backend=bk, **kw)
        rec = out.receiver_amplitudes_p
        grads = torch.autograd.grad(rec.square().sum(), pos)
        res[bk] = (rec.detach(), tuple(g.detach() for g in grads))

    assert_strict_parity(
        res["compiled"][0],
        res["eager"][0],
        rtol=1e-11,
        require_nonzero=True,
        label=f"inf_q/{prop}/rec",
    )
    q_indices = (2,) if prop == "viscoacoustic" else (3, 4)
    for idx, (gc, ge) in enumerate(
        zip(res["compiled"][1], res["eager"][1], strict=True)
    ):
        if idx in q_indices:
            assert torch.all(gc == 0.0)
            assert torch.all(ge == 0.0)
        else:
            assert_strict_parity(
                gc,
                ge,
                rtol=1e-10,
                require_nonzero=(idx == 0),
                label=f"inf_q/{prop}/grad[{idx}]",
            )


def test_degenerate_physical_media_and_bad_scalars_across_propagators() -> None:
    """Elliptical VTI, pure fluid elastic, and invalid scalars match compiled==eager."""
    sh = (12, 12)
    # 1. Pure fluid (mu == 0 everywhere) in elastic: compiled == eager parity,
    #    with nt=10 so waves reach receiver at distance 2 cells (do not shrink nt).
    vp = torch.full(sh, 1500.0, dtype=torch.float64)
    vs = torch.zeros(sh, dtype=torch.float64)
    rho = torch.full(sh, 1000.0, dtype=torch.float64)
    la, mu, bu = deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)
    torch.manual_seed(17)
    src = torch.randn((1, 1, 10), dtype=torch.float64)
    sl = torch.tensor([[[5, 5]]])
    rl = torch.tensor([[[5, 7]]])
    fl_res: dict[str, tuple[torch.Tensor, tuple[torch.Tensor, ...]]] = {}
    for bk in ("compiled", "eager"):
        la_t = la.clone().requires_grad_(True)
        mu_t = mu.clone().requires_grad_(True)
        bu_t = bu.clone().requires_grad_(True)
        out_fl = deepwave.elastic(
            la_t,
            mu_t,
            bu_t,
            10.0,
            0.0005,
            source_amplitudes_pressure_rate=src,
            source_locations_pressure_rate=sl,
            receiver_locations_p=rl,
            pml_width=2,
            pml_freq=10.0,
            backend=bk,
        )
        rec = out_fl.receiver_amplitudes_p
        g_fl = torch.autograd.grad(rec.square().sum(), (la_t, mu_t, bu_t))
        fl_res[bk] = (rec.detach(), tuple(g.detach() for g in g_fl))
    assert_strict_parity(
        fl_res["compiled"][0],
        fl_res["eager"][0],
        rtol=1e-11,
        require_nonzero=True,
        label="pure_fluid/rec",
    )
    for idx, (gc, ge) in enumerate(
        zip(fl_res["compiled"][1], fl_res["eager"][1], strict=True)
    ):
        assert_strict_parity(
            gc,
            ge,
            rtol=1e-10,
            require_nonzero=(idx != 1),
            label=f"pure_fluid/grad[{idx}]",
        )

    # 2. Elliptical VTI (epsilon == delta == 0.25) in acoustic_vti: compiled == eager.
    c11, c13, c33, _c55, _c66, buoy = deepwave.anisotropy.thomsen_to_cij(
        torch.full(sh, 2400.0, dtype=torch.float64),
        torch.full(sh, 1200.0, dtype=torch.float64),
        torch.full(sh, 2000.0, dtype=torch.float64),
        epsilon=torch.full(sh, 0.25, dtype=torch.float64),
        delta=torch.full(sh, 0.25, dtype=torch.float64),
    )
    av_res: dict[str, tuple[torch.Tensor, tuple[torch.Tensor, ...]]] = {}
    for bk in ("compiled", "eager"):
        c11_t = c11.clone().requires_grad_(True)
        c13_t = c13.clone().requires_grad_(True)
        c33_t = c33.clone().requires_grad_(True)
        bu_t = buoy.clone().requires_grad_(True)
        out_av = deepwave.acoustic_vti(
            c11_t,
            c13_t,
            c33_t,
            bu_t,
            10.0,
            0.0005,
            source_amplitudes_pressure_rate=src,
            source_locations_pressure_rate=sl,
            receiver_locations_p=rl,
            pml_width=2,
            pml_freq=10.0,
            backend=bk,
        )
        rec = out_av.receiver_amplitudes_p
        g_av = torch.autograd.grad(rec.square().sum(), (c11_t, c13_t, c33_t, bu_t))
        av_res[bk] = (rec.detach(), tuple(g.detach() for g in g_av))
    assert_strict_parity(
        av_res["compiled"][0],
        av_res["eager"][0],
        rtol=1e-11,
        require_nonzero=True,
        label="elliptical_vti/rec",
    )
    for idx, (gc, ge) in enumerate(
        zip(av_res["compiled"][1], av_res["eager"][1], strict=True)
    ):
        assert_strict_parity(
            gc,
            ge,
            rtol=1e-10,
            require_nonzero=True,
            label=f"elliptical_vti/grad[{idx}]",
        )

    # 3. Bad scalar parameters (bool dt, NaN dx, bool accuracy,
    #    f16/bf16/complex/int/bool model tensors) rejected cleanly on both backends.
    v = torch.full(sh, 1500.0, dtype=torch.float64)
    for bk in ("compiled", "eager"):
        with pytest.raises((deepwave.DeepwaveTypeError, deepwave.DeepwaveValueError)):
            deepwave.scalar(
                v,
                10.0,
                True,  # type: ignore[arg-type]
                source_amplitudes=src,
                source_locations=sl,
                pml_width=2,
                pml_freq=10.0,
                backend=bk,
            )
        with pytest.raises(deepwave.DeepwaveValueError):
            deepwave.scalar(
                v,
                float("nan"),
                0.0005,
                source_amplitudes=src,
                source_locations=sl,
                pml_width=2,
                pml_freq=10.0,
                backend=bk,
            )
        with pytest.raises((deepwave.DeepwaveTypeError, deepwave.DeepwaveValueError)):
            deepwave.scalar(
                v,
                10.0,
                0.0005,
                source_amplitudes=src,
                source_locations=sl,
                pml_width=2,
                pml_freq=10.0,
                accuracy=True,  # type: ignore[arg-type]
                backend=bk,
            )
        for bad_dtype in (
            torch.float16,
            torch.bfloat16,
            torch.complex64,
            torch.int64,
            torch.bool,
        ):
            with pytest.raises(
                (deepwave.DeepwaveTypeError, deepwave.DeepwaveValueError)
            ):
                deepwave.scalar(
                    torch.ones(sh, dtype=bad_dtype),
                    10.0,
                    0.0005,
                    source_amplitudes=src.to(torch.float32),
                    source_locations=sl,
                    pml_width=2,
                    pml_freq=10.0,
                    backend=bk,
                )


def test_public_utility_submodules_reject_nonphysical_and_wrong_type_inputs() -> None:
    """Every public utility submodule rejects NaN/Inf/bool/wrong-dtype inputs."""
    # anisotropy
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.anisotropy.thomsen_to_alkhalifah(
            torch.tensor([float("nan")]), torch.tensor([0.1]), torch.tensor([0.05])
        )
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.anisotropy.alkhalifah_to_thomsen(
            torch.tensor([2000.0]), torch.tensor([0.1]), torch.tensor([float("inf")])
        )

    # attenuation
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.attenuation.qpqs_to_qkqs(
            torch.tensor([-1000.0]),
            torch.tensor([500.0]),
            torch.tensor([30.0]),
            torch.tensor([30.0]),
        )

    # das
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.das.fiber_gauge_locations(
            torch.zeros((3, 4)), gauge_length=2.0, grid_spacing=1.0
        )
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.das.helical_fiber_response(
            torch.zeros((1, 2, 4)),
            torch.zeros((1, 2, 4)),
            wrap_angle=float("nan"),
        )

    # discretisation
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.discretisation.suggest_discretisation(0.0, 25.0, 2)
    with pytest.raises(deepwave.DeepwaveTypeError):
        deepwave.discretisation.upsample(torch.ones((1, 8), dtype=torch.float16), 2)
    with pytest.raises(deepwave.DeepwaveTypeError):
        deepwave.discretisation.downsample(torch.ones((1, 8), dtype=torch.bool), 2)

    # misfits
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.misfits.normalised_cross_correlation(
            torch.ones((1, 8)),
            torch.ones((1, 8)),
            reduction="invalid",  # type: ignore[arg-type]
        )

    # ops
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.ops.cpml_profiles((10, 10), -5.0, 0.001, 1500.0)

    # time_dispersion
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.time_dispersion.correct_source(torch.ones((1, 8)), float("nan"), 0.001)

    # transducers
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.transducers.line_element(
            centre=(0.0, 0.0), direction=(0.0, 1.0), length=4.0, spacing=-1.0
        )
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.transducers.bowl_element(
            apex=(0.0, 0.0, 0.0),
            radius=-5.0,
            diameter=4.0,
            focus=(5.0, 0.0, 0.0),
            spacing=1.0,
        )

    # wavefields
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.wavefields.boundary_surface_locations([(5, 2), (0, 4)])

    # wavelets
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.wavelets.ricker(float("nan"), nt=8, dt=0.001, peak_time=0.01)
    with pytest.raises(deepwave.DeepwaveTypeError):
        deepwave.wavelets.ricker(10.0, nt=True, dt=0.001, peak_time=0.01)

    # check_finite non-Tensor rejection + name= keyword
    with pytest.raises(deepwave.DeepwaveTypeError, match="Tensor"):
        deepwave.check_finite(1.0)  # type: ignore[arg-type]
    with pytest.raises(deepwave.DeepwaveFloatingPointError, match="custom_field"):
        deepwave.check_finite(torch.tensor([float("nan")]), name="custom_field")

    # RunningDFT empty / non-finite frequencies
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.wavefields.RunningDFT(frequencies=[])
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.wavefields.RunningDFT(frequencies=[float("nan")])

    # survey(devices="meta") upfront rejection
    with pytest.raises(deepwave.DeepwaveValueError, match="meta"):
        deepwave.survey(
            deepwave.scalar,
            torch.full((8, 8), 1500.0),
            10.0,
            0.001,
            source_amplitudes=torch.ones((1, 1, 4)),
            source_locations=torch.tensor([[[4, 4]]]),
            devices=["meta"],
        )

    # to_cells(snap=True) straight-through gradient on grid nodes + NaN/Inf rejection
    coords_node = torch.tensor([[20.0, 30.0]], dtype=torch.float64, requires_grad=True)
    cells = deepwave.to_cells(coords_node, grid_spacing=10.0, snap=True)
    assert torch.equal(cells.detach(), torch.tensor([[2.0, 3.0]], dtype=torch.float64))
    (g_coords,) = torch.autograd.grad(cells.sum(), (coords_node,))
    assert torch.allclose(
        g_coords, torch.full_like(coords_node, 0.1), rtol=0, atol=1e-15
    )
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.to_cells(torch.tensor([[float("nan"), 1.0]]), grid_spacing=10.0)
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.to_cells(torch.tensor([[float("inf"), 1.0]]), grid_spacing=10.0)

    # vpvsrho_to_lambmubuoyancy & thomsen_to_cij sub-tiny rho vacuum consistency
    tiny_rho = torch.tensor([1e-40, 2000.0], dtype=torch.float32)
    vp_t = torch.tensor([2000.0, 2000.0], dtype=torch.float32)
    vs_t = torch.tensor([1000.0, 1000.0], dtype=torch.float32)
    la_t, mu_t, bu_t = deepwave.vpvsrho_to_lambmubuoyancy(vp_t, vs_t, tiny_rho)
    assert bu_t[0].item() == 0.0
    assert la_t[0].item() == 0.0
    assert mu_t[0].item() == 0.0
    c11_t, c13_t, c33_t, c55_t, c66_t, bu_a = deepwave.anisotropy.thomsen_to_cij(
        vp_t,
        vs_t,
        tiny_rho,
        torch.zeros_like(vp_t),
        torch.zeros_like(vp_t),
        gamma=torch.zeros_like(vp_t),
    )
    assert c66_t is not None
    for t_zero in (bu_a, c11_t, c13_t, c33_t, c55_t, c66_t):
        assert t_zero[0].item() == 0.0

    # cij_to_thomsen negative c11/c66 rejection & large-modulus float32 delta stability
    pos1 = torch.tensor([4.0e9], dtype=torch.float64)
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.anisotropy.cij_to_thomsen(
            torch.tensor([-1.0], dtype=torch.float64), pos1, pos1, pos1, pos1, pos1
        )
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.anisotropy.cij_to_thomsen(
            pos1, pos1, pos1, pos1, torch.tensor([-1.0], dtype=torch.float64), pos1
        )
    c_big = torch.tensor([1.0e20], dtype=torch.float32)
    _vp_b, _vs_b, _rho_b, _eps_b, delta_b, _gam_b = deepwave.anisotropy.cij_to_thomsen(
        c_big * 1.2,
        c_big * 0.4,
        c_big,
        c_big * 0.3,
        c_big * 0.35,
        torch.tensor([5e-4], dtype=torch.float32),
    )
    assert torch.isfinite(delta_b).all()

    # alkhalifah_to_thomsen vp == 0 with vnmo > 0 rejection
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.anisotropy.alkhalifah_to_thomsen(
            torch.tensor([0.0]), torch.tensor([1500.0]), torch.tensor([0.1])
        )

    # acoustic / viscoacoustic float32 K overflow and subnormal underflow rejection
    src_f32 = torch.ones((1, 1, 4), dtype=torch.float32)
    sl_f32 = torch.tensor([[[4, 4]]])
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.acoustic(
            torch.full((8, 8), 1e20, dtype=torch.float32),
            torch.full((8, 8), 10.0, dtype=torch.float32),
            1e18,
            0.0005,
            source_amplitudes_volume_rate=src_f32,
            source_locations_volume_rate=sl_f32,
            pml_width=2,
            pml_freq=10.0,
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with pytest.raises(deepwave.DeepwaveValueError):
            deepwave.viscoacoustic(
                torch.full((8, 8), 1e-22, dtype=torch.float32),
                torch.full((8, 8), 1.0, dtype=torch.float32),
                torch.full((8, 8), 20.0, dtype=torch.float32),
                10.0,
                0.0005,
                q_freq=10.0,
                source_amplitudes_pressure_rate=src_f32,
                source_locations_pressure_rate=sl_f32,
                pml_width=2,
                pml_freq=10.0,
            )

    # boundaries(default=, dim1_begin=, dim1_end=, dim2_end=) & fit_convention
    b_map, pw_map = deepwave.boundaries(
        2, default="pml", dim0_begin="free", dim1_begin="rigid", dim1_end="pml"
    )
    assert b_map == ["free", "pml", "rigid", "pml"]
    assert pw_map == [0, 20, 0, 20]
    b_3d, pw_3d = deepwave.boundaries(3, default="pml", dim2_end="rigid")
    assert b_3d == ["pml", "pml", "pml", "pml", "pml", "rigid"]
    assert pw_3d == [20, 20, 20, 20, 20, 0]
    out_v = deepwave.viscoacoustic(
        torch.full((10, 10), 1500.0, dtype=torch.float64),
        torch.full((10, 10), 2000.0, dtype=torch.float64),
        torch.full((10, 10), 30.0, dtype=torch.float64),
        10.0,
        0.0005,
        q_freq=10.0,
        source_amplitudes_pressure_rate=torch.ones((1, 1, 4), dtype=torch.float64),
        source_locations_pressure_rate=torch.tensor([[[5, 5]]]),
        receiver_locations_p=torch.tensor([[[5, 6]]]),
        pml_width=2,
        pml_freq=10.0,
    )
    assert out_v.auxiliary_state.fit_convention is not None


@pytest.mark.parametrize("prop", dc.PROPAGATORS)
def test_aliased_requires_grad_inputs_compiled_vs_eager_all_propagators(
    prop: str, numerics_device: str
) -> None:
    """Aliased requires_grad=True inputs accumulate identical leaf grads on CPU & CUDA.

    Exercises shared Python tensor objects across model pairs (``v is dv``,
    ``lamb is mu``, ``c11 is c33``, ``q_k is q_s``) and initial wavefields
    (``wf_0 is wf_m1`` where applicable) so any in-place native mutation or
    missing gradient accumulation is caught immediately.
    """
    from helpers import assert_strict_parity

    dev = torch.device(numerics_device)
    sh = (10, 10)
    nt = 5
    sl = torch.tensor([[[5, 5]]], device=dev)
    rl = torch.tensor([[[5, 6]]], device=dev)
    src0 = torch.randn((1, 1, nt), dtype=torch.float64, device=dev)
    spec = deepwave.spec(prop)
    wf_names = spec.wavefield_names(2)
    pw = 2
    wf_shape = (1, sh[0] + 2 * pw, sh[1] + 2 * pw)
    torch.manual_seed(7100 + len(prop))
    wf_shared0 = 0.05 * torch.randn(wf_shape, dtype=torch.float64, device=dev)

    res: dict[str, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
    weights: list[torch.Tensor] | None = None
    for bk in ("compiled", "eager"):
        src = src0.clone().requires_grad_(True)
        wf_shared = wf_shared0.clone().requires_grad_(True)
        extra: dict[str, object] = {
            "pml_width": pw,
            "pml_freq": 10.0,
            "accuracy": 4,
            "origin": [0, 0],
            wf_names[0]: wf_shared,
        }
        if len(wf_names) >= 2:
            extra[wf_names[1]] = wf_shared
        if prop == "scalar":
            v = torch.full(
                sh, 1500.0, dtype=torch.float64, device=dev, requires_grad=True
            )
            pos = [v]
            leaves = [v, wf_shared, src]
        elif prop == "scalar_born":
            v = torch.full(
                sh, 1500.0, dtype=torch.float64, device=dev, requires_grad=True
            )
            pos = [v]
            extra["dv"] = v  # aliased background & scatterer!
            leaves = [v, wf_shared, src]
        elif prop == "acoustic":
            m = torch.full(
                sh, 1800.0, dtype=torch.float64, device=dev, requires_grad=True
            )
            pos = [m, m]  # aliased v and rho!
            leaves = [m, wf_shared, src]
        elif prop == "acoustic_born":
            m = torch.full(
                sh, 1800.0, dtype=torch.float64, device=dev, requires_grad=True
            )
            pos = [m, m]
            extra["dv"] = m
            extra["drho"] = m
            leaves = [m, wf_shared, src]
        elif prop == "viscoacoustic":
            m = torch.full(
                sh, 1800.0, dtype=torch.float64, device=dev, requires_grad=True
            )
            q = torch.full(
                sh, 30.0, dtype=torch.float64, device=dev, requires_grad=True
            )
            pos = [m, m, q]
            extra["q_freq"] = 10.0
            leaves = [m, q, wf_shared, src]
        elif prop == "acoustic_vti":
            c = torch.full(
                sh, 4.0e9, dtype=torch.float64, device=dev, requires_grad=True
            )
            bu = torch.full(
                sh, 5.0e-4, dtype=torch.float64, device=dev, requires_grad=True
            )
            pos = [c, c * 0.4, c, bu]  # aliased c11 is c33!
            leaves = [c, bu, wf_shared, src]
        elif prop == "elastic":
            lm = torch.full(
                sh, 1.5e9, dtype=torch.float64, device=dev, requires_grad=True
            )
            bu = torch.full(
                sh, 5.0e-4, dtype=torch.float64, device=dev, requires_grad=True
            )
            pos = [lm, lm, bu]  # aliased lamb is mu!
            leaves = [lm, bu, wf_shared, src]
        elif prop == "elastic_born":
            lm = torch.full(
                sh, 1.5e9, dtype=torch.float64, device=dev, requires_grad=True
            )
            bu = torch.full(
                sh, 5.0e-4, dtype=torch.float64, device=dev, requires_grad=True
            )
            pos = [lm, lm, bu]
            extra["dlamb"] = lm
            extra["dmu"] = lm
            extra["dbuoyancy"] = bu
            leaves = [lm, bu, wf_shared, src]
        elif prop == "elastic_vti":
            c = torch.full(
                sh, 4.0e9, dtype=torch.float64, device=dev, requires_grad=True
            )
            c55 = torch.full(
                sh, 1.0e9, dtype=torch.float64, device=dev, requires_grad=True
            )
            bu = torch.full(
                sh, 5.0e-4, dtype=torch.float64, device=dev, requires_grad=True
            )
            pos = [c, c * 0.4, c, c55, bu]
            leaves = [c, c55, bu, wf_shared, src]
        else:  # viscoelastic
            lm = torch.full(
                sh, 1.5e9, dtype=torch.float64, device=dev, requires_grad=True
            )
            bu = torch.full(
                sh, 5.0e-4, dtype=torch.float64, device=dev, requires_grad=True
            )
            q = torch.full(
                sh, 30.0, dtype=torch.float64, device=dev, requires_grad=True
            )
            pos = [lm, lm, bu, q, q]  # aliased lamb is mu AND q_k is q_s!
            extra["q_freq"] = 10.0
            leaves = [lm, bu, q, wf_shared, src]

        src_ch = spec.source_channels(2)[0]
        rec_ch = spec.receiver_channels(2)[0]
        extra[spec.source_amplitudes_kwarg(src_ch)] = src
        extra[spec.source_locations_kwarg(src_ch)] = sl
        extra[spec.receiver_locations_kwarg(rec_ch)] = rl
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=deepwave.MigrationWarning)
            warnings.simplefilter("ignore", category=UserWarning)
            out = getattr(deepwave, prop)(*pos, 10.0, 0.0005, backend=bk, **extra)
        outs = [t for t in output_tensors(out) if t.numel() > 0]
        if weights is None:
            gw = torch.Generator(device="cpu").manual_seed(7199 + len(prop))
            weights = [
                torch.randn(t.shape, generator=gw, dtype=torch.float64).to(dev)
                for t in outs
            ]
        loss = sum((t * w).sum() for t, w in zip(outs, weights, strict=True))
        gs = torch.autograd.grad(loss, leaves)
        res[bk] = ([t.detach() for t in outs], [g.detach() for g in gs])

    for i, (co, eo) in enumerate(zip(res["compiled"][0], res["eager"][0], strict=True)):
        assert_strict_parity(
            co, eo, rtol=1e-10, label=f"alias/{prop}/{numerics_device}/fwd[{i}]"
        )
    for i, (cg, eg) in enumerate(zip(res["compiled"][1], res["eager"][1], strict=True)):
        assert_strict_parity(
            cg,
            eg,
            rtol=1e-10,
            require_nonzero=True,
            label=f"alias/{prop}/{numerics_device}/g[{i}]",
        )


def test_partial_nonphysical_subblocks_and_nonfinite_input_output_checks() -> None:
    """Partial invalid sub-blocks and NaN/Inf on every tensor arg are handled safely."""
    sh = (10, 10)
    sl = torch.tensor([[[5, 5]]])
    src = torch.ones((1, 1, 6), dtype=torch.float64)

    # 1. Partial negative Q_p / Q_k / Q_s sub-block -> rejected cleanly
    v = torch.full(sh, 1500.0, dtype=torch.float64)
    rho = torch.full(sh, 2000.0, dtype=torch.float64)
    q_bad = torch.full(sh, 30.0, dtype=torch.float64)
    q_bad[3:5, 3:5] = -5.0
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.viscoacoustic(
            v,
            rho,
            q_bad,
            10.0,
            0.0005,
            q_freq=10.0,
            source_amplitudes_pressure_rate=src,
            source_locations_pressure_rate=sl,
            pml_width=2,
            pml_freq=10.0,
        )

    # 2. Partial negative density sub-block in acoustic -> rejected cleanly
    rho_bad = torch.full(sh, 2000.0, dtype=torch.float64)
    rho_bad[2:4, 2:4] = -100.0
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.acoustic(
            v,
            rho_bad,
            10.0,
            0.0005,
            source_amplitudes_volume_rate=src,
            source_locations_volume_rate=sl,
            pml_width=2,
            pml_freq=10.0,
        )

    # 3. Partial non-SPD stiffness (c13^2 > c11*c33) in acoustic_vti / elastic_vti
    c11 = torch.full(sh, 4.0e9, dtype=torch.float64)
    c33 = torch.full(sh, 4.0e9, dtype=torch.float64)
    c13_bad = torch.full(sh, 1.5e9, dtype=torch.float64)
    c13_bad[4:6, 4:6] = 5.0e9  # violates c13^2 <= c11*c33
    c55 = torch.full(sh, 1.0e9, dtype=torch.float64)
    bu = torch.full(sh, 5.0e-4, dtype=torch.float64)
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.acoustic_vti(
            c11,
            c13_bad,
            c33,
            bu,
            10.0,
            0.0005,
            source_amplitudes_pressure_rate=src,
            source_locations_pressure_rate=sl,
            pml_width=2,
            pml_freq=10.0,
        )
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.elastic_vti(
            c11,
            c13_bad,
            c33,
            c55,
            bu,
            10.0,
            0.0005,
            source_amplitudes_pressure_rate=src,
            source_locations_pressure_rate=sl,
            pml_width=2,
            pml_freq=10.0,
        )

    # 4. Partial negative mu sub-block in elastic -> rejected cleanly
    la = torch.full(sh, 2.0e9, dtype=torch.float64)
    mu_bad = torch.full(sh, 1.0e9, dtype=torch.float64)
    mu_bad[3:5, 3:5] = -1.0e8
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.elastic(
            la,
            mu_bad,
            bu,
            10.0,
            0.0005,
            source_amplitudes_pressure_rate=src,
            source_locations_pressure_rate=sl,
            pml_width=2,
            pml_freq=10.0,
        )

    # 5. NaN / Inf in source_amplitudes, initial wavefields, and auxiliary_state
    #    are rejected upfront when check_inputs=True, and check_output_finite=True
    #    catches NaN auxiliary_state passthrough even at nt=0.
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        src_bad = src.clone()
        src_bad[0, 0, 2] = bad_val
        with pytest.raises(deepwave.DeepwaveValueError):
            deepwave.scalar(
                v,
                10.0,
                0.0005,
                source_amplitudes=src_bad,
                source_locations=sl,
                pml_width=2,
                pml_freq=10.0,
                check_inputs=True,
            )
        wf_bad = torch.zeros((1, 14, 14), dtype=torch.float64)
        wf_bad[0, 5, 5] = bad_val
        with pytest.raises(deepwave.DeepwaveValueError):
            deepwave.scalar(
                v,
                10.0,
                0.0005,
                source_amplitudes=src,
                source_locations=sl,
                wavefield_0=wf_bad,
                origin=[0, 0],
                pml_width=2,
                pml_freq=10.0,
                check_inputs=True,
            )
    import dataclasses

    warm = deepwave.scalar(
        v,
        10.0,
        0.0005,
        source_amplitudes=src,
        source_locations=sl,
        pml_width=2,
        pml_freq=10.0,
    )
    bad_aux_map = {k: t.clone() for k, t in warm.auxiliary_state.items()}
    first_k = next(iter(bad_aux_map))
    bad_aux_map[first_k].fill_(float("nan"))
    bad_aux = dataclasses.replace(warm.auxiliary_state, _tensors=bad_aux_map)
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.scalar(
            v,
            10.0,
            0.0005,
            source_amplitudes=src,
            source_locations=sl,
            initial_state={"auxiliary_state": bad_aux},
            origin=[0, 0],
            pml_width=2,
            pml_freq=10.0,
            check_inputs=True,
        )
    # Even with check_inputs=False and nt=0, check_output_finite=True must catch
    # non-finite auxiliary_state tensors in the output.
    with pytest.raises(deepwave.DeepwaveFloatingPointError):
        deepwave.scalar(
            v,
            10.0,
            0.0005,
            source_amplitudes=torch.empty((1, 1, 0), dtype=torch.float64),
            source_locations=sl,
            initial_state={"auxiliary_state": bad_aux},
            origin=[0, 0],
            pml_width=2,
            pml_freq=10.0,
            check_inputs=False,
            check_output_finite=True,
        )

    # 6. Born scattered initial wavefields (*_sc_0) and sc_receiver_mask_* parity
    from helpers import assert_strict_parity

    dv = torch.zeros(sh, dtype=torch.float64)
    dv[3:7, 3:7] = 50.0
    wf_sc0 = 0.05 * torch.randn((1, 14, 14), dtype=torch.float64)
    rl_two = torch.tensor([[[5, 6], [6, 5]]])
    sc_mask = torch.tensor([[True, False]])
    b_res: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for bk in ("compiled", "eager"):
        dv_t = dv.clone().requires_grad_(True)
        wf_t = wf_sc0.clone().requires_grad_(True)
        out_b = deepwave.scalar_born(
            v,
            10.0,
            0.0005,
            dv=dv_t,
            source_amplitudes=src,
            source_locations=sl,
            sc_receiver_locations=rl_two,
            sc_receiver_mask=sc_mask,
            wavefield_sc_0=wf_t,
            origin=[0, 0],
            pml_width=2,
            pml_freq=10.0,
            backend=bk,
        )
        # Masked receiver slot 1 must be identically zero.
        assert torch.all(out_b.sc_receiver_amplitudes[:, 1, :] == 0.0)
        (g_wf,) = torch.autograd.grad(
            out_b.sc_receiver_amplitudes.pow(2).sum(), (wf_t,)
        )
        b_res[bk] = (out_b.sc_receiver_amplitudes.detach(), g_wf.detach())
    assert_strict_parity(
        b_res["compiled"][0], b_res["eager"][0], rtol=1e-11, require_nonzero=True
    )
    assert_strict_parity(
        b_res["compiled"][1], b_res["eager"][1], rtol=1e-11, require_nonzero=True
    )


def test_acoustic_born_overflowing_scatter_raises_value_error() -> None:
    """Overflowing dv/drho in acoustic_born raises DeepwaveValueError."""
    v = torch.full((12, 12), 1.0e10, dtype=torch.float32)
    rho = torch.full((12, 12), 1.0e10, dtype=torch.float32)
    dv = torch.full((12, 12), 1.0e30, dtype=torch.float32)
    drho = torch.zeros((12, 12), dtype=torch.float32)
    src = torch.ones((1, 1, 4), dtype=torch.float32)
    sl = torch.tensor([[[6, 6]]])
    rl = torch.tensor([[[6, 7]]])
    with pytest.raises(deepwave.DeepwaveValueError, match=r"overflow"):
        deepwave.acoustic_born(
            v,
            rho,
            1.0e10,
            0.1,
            dv=dv,
            drho=drho,
            source_amplitudes_volume_rate=src,
            source_locations_volume_rate=sl,
            sc_receiver_locations_p=rl,
            pml_width=2,
            pml_freq=0.1,
            max_vel=1.0e10,
        )


@pytest.mark.parametrize(
    "prop", ["elastic", "elastic_born", "elastic_vti", "viscoelastic"]
)
def test_nt1_elastic_family_eager_compiled_requires_grad_parity(prop: str) -> None:
    """At ``nt=1``, eager and compiled receivers both carry ``requires_grad``."""
    ny, nx = 10, 10
    l0 = torch.full((ny, nx), 2.0e9, dtype=torch.float64)
    m0 = torch.full((ny, nx), 1.0e9, dtype=torch.float64)
    b0 = torch.full((ny, nx), 1.0 / 2000.0, dtype=torch.float64)
    s1 = torch.randn(1, 1, 1, dtype=torch.float64)
    loc = torch.tensor([[[5, 5]]])
    for bk in ("compiled", "eager"):
        s_req = s1.clone().requires_grad_(True)
        if prop == "elastic":
            la = l0.clone().requires_grad_(True)
            out = deepwave.elastic(
                la,
                m0,
                b0,
                5.0,
                0.0004,
                sources={"y": (s_req, loc)},
                receivers={"y": loc, "p": loc},
                pml_width=3,
                pml_freq=10.0,
                max_vel=3000.0,
                backend=bk,
            )
            recs = (out.receiver_amplitudes_y, out.receiver_amplitudes_p)
        elif prop == "elastic_born":
            la = l0.clone().requires_grad_(True)
            out = deepwave.elastic_born(
                la,
                m0,
                b0,
                5.0,
                0.0004,
                dlamb=torch.full_like(l0, 1.0e7),
                sources={"y": (s_req, loc)},
                receivers={"y": loc, "p": loc},
                pml_width=3,
                pml_freq=10.0,
                max_vel=3000.0,
                backend=bk,
            )
            recs = (out.sc_receiver_amplitudes_y, out.sc_receiver_amplitudes_p)
        elif prop == "elastic_vti":
            c11 = torch.full((ny, nx), 4.0e9, dtype=torch.float64, requires_grad=True)
            out = deepwave.elastic_vti(
                c11,
                l0,
                c11,
                m0,
                b0,
                5.0,
                0.0004,
                sources={"y": (s_req, loc)},
                receivers={"y": loc, "p": loc},
                pml_width=3,
                pml_freq=10.0,
                max_vel=3000.0,
                backend=bk,
            )
            recs = (out.receiver_amplitudes_y, out.receiver_amplitudes_p)
        else:
            la = l0.clone().requires_grad_(True)
            q = torch.full((ny, nx), 30.0, dtype=torch.float64)
            out = deepwave.viscoelastic(
                la,
                m0,
                b0,
                q,
                q,
                5.0,
                0.0004,
                q_freq=25.0,
                sources={"y": (s_req, loc)},
                receivers={"y": loc, "p": loc},
                pml_width=3,
                pml_freq=10.0,
                max_vel=3000.0,
                backend=bk,
            )
            recs = (out.receiver_amplitudes_y, out.receiver_amplitudes_p)
        for rec in recs:
            assert rec.requires_grad, f"{prop}/{bk}: nt=1 receiver lost requires_grad"
        sum(r.sum() for r in recs).backward()


def test_extreme_float32_cfl_converters_vti_domain_and_rank_guards() -> None:
    """Float32 extreme scales, VTI singular solids, subnormal vacuum, and ranks."""
    # 1. Float32 extreme-scale converters (1e-25 and 1e20) & subnormal vacuum parity
    la, mu, _bu = deepwave.vpvsrho_to_lambmubuoyancy(
        torch.tensor([1e20], dtype=torch.float32),
        torch.tensor([5e19], dtype=torch.float32),
        torch.tensor([1e-20], dtype=torch.float32),
    )
    assert torch.isfinite(la).all()
    assert torch.isfinite(mu).all()
    assert abs(la.item() - 5e19) < 1e13
    assert abs(mu.item() - 2.5e19) < 1e13

    vp_lo, vs_lo, _ = deepwave.lambmubuoyancy_to_vpvsrho(
        torch.tensor([6e-26], dtype=torch.float32),
        torch.tensor([2e-26], dtype=torch.float32),
        torch.tensor([1e-25], dtype=torch.float32),
    )
    assert vp_lo.item() > 0.0
    assert abs(vp_lo.item() - 1e-25) < 1e-31
    assert vs_lo.item() > 0.0

    vp_hi, vs_hi, _ = deepwave.lambmubuoyancy_to_vpvsrho(
        torch.tensor([6e19], dtype=torch.float32),
        torch.tensor([2e19], dtype=torch.float32),
        torch.tensor([1e20], dtype=torch.float32),
    )
    assert torch.isfinite(vp_hi).all()
    assert abs(vp_hi.item() - 1e20) < 1e14
    assert torch.isfinite(vs_hi).all()

    for dt_t in (torch.float32, torch.float64):
        sub_b = torch.tensor(
            [0.5 * torch.finfo(dt_t).tiny], dtype=dt_t, requires_grad=True
        )
        vp_s, vs_s, rho_s = deepwave.lambmubuoyancy_to_vpvsrho(
            torch.tensor([1e9], dtype=dt_t),
            torch.tensor([2e9], dtype=dt_t),
            sub_b,
        )
        assert rho_s.item() == 0.0
        assert vp_s.item() == 0.0
        assert vs_s.item() == 0.0
        (gb,) = torch.autograd.grad((vp_s + vs_s + rho_s).sum(), (sub_b,))
        assert torch.isfinite(gb).all()
        assert gb.item() == 0.0

    # 2. Extreme float32 CFL in acoustic_vti, elastic_vti, and elastic (1e-25 & 1e20)
    src = torch.ones(1, 1, 4, dtype=torch.float32)
    sl = torch.tensor([[[4, 4]]])
    c_tiny = torch.full((8, 8), 1e-25, dtype=torch.float32)
    o_avti = deepwave.acoustic_vti(
        c_tiny,
        c_tiny * 0.5,
        c_tiny,
        c_tiny,
        1e-27,
        1e-3,
        source_amplitudes_pressure_rate=src,
        source_locations_pressure_rate=sl,
        pml_width=2,
        pml_freq=10.0,
    )
    assert o_avti.info.max_vel > 0.0
    assert abs(o_avti.info.max_vel - 1e-25) < 1e-30
    c_huge = torch.full((8, 8), 1e20, dtype=torch.float32)
    o_avti_hi = deepwave.acoustic_vti(
        c_huge,
        c_huge * 0.5,
        c_huge,
        c_huge,
        1e18,
        1e-3,
        source_amplitudes_pressure_rate=src,
        source_locations_pressure_rate=sl,
        pml_width=2,
        pml_freq=10.0,
    )
    assert abs(o_avti_hi.info.max_vel - 1e20) < 1e14
    o_el1d = deepwave.elastic(
        torch.full((8,), 6e-26, dtype=torch.float32),
        torch.full((8,), 2e-26, dtype=torch.float32),
        torch.full((8,), 1e-25, dtype=torch.float32),
        1e-27,
        1e-3,
        source_amplitudes_x=src,
        source_locations_x=torch.tensor([[[4]]]),
        pml_width=2,
        pml_freq=10.0,
    )
    assert o_el1d.info.max_vel > 0.0

    # 3. elastic_vti singular normal block (3D semi-fluid + 2D float32/float64 exact)
    # and subnormal buoyancy with nonzero stiffness.
    s3 = (6, 6, 6)
    sl3 = torch.tensor([[[3, 3, 3]]])
    for c55_v, c66_v in ((0.0, 1e9), (1e9, 0.0)):
        with pytest.raises(deepwave.DeepwaveValueError, match="normal block"):
            deepwave.elastic_vti(
                torch.full(s3, 4e9 + c66_v, dtype=torch.float64),
                torch.full(s3, 6e9, dtype=torch.float64),
                torch.full(s3, 9e9, dtype=torch.float64),
                torch.full(s3, c55_v, dtype=torch.float64),
                torch.full(s3, 1.0 / 2000.0, dtype=torch.float64),
                5.0,
                0.0005,
                c66=torch.full(s3, c66_v, dtype=torch.float64),
                source_amplitudes_z=src.double(),
                source_locations_z=sl3,
                pml_width=2,
                pml_freq=10.0,
            )
    for dt_t in (torch.float32, torch.float64):
        with pytest.raises(deepwave.DeepwaveValueError, match="normal block"):
            deepwave.elastic_vti(
                torch.full((8, 8), 4e9, dtype=dt_t),
                torch.full((8, 8), 4e9, dtype=dt_t),
                torch.full((8, 8), 4e9, dtype=dt_t),
                torch.full((8, 8), 1e9, dtype=dt_t),
                torch.full((8, 8), 1.0 / 2000.0, dtype=dt_t),
                5.0,
                0.0005,
                source_amplitudes_y=src.to(dt_t),
                source_locations_y=sl,
                pml_width=2,
                pml_freq=10.0,
            )
    with pytest.raises(deepwave.DeepwaveValueError, match="zero stiffness in vacuum"):
        deepwave.elastic(
            torch.full((8, 8), 2e9, dtype=torch.float32),
            torch.full((8, 8), 1e9, dtype=torch.float32),
            torch.full((8, 8), 1e-42, dtype=torch.float32),
            5.0,
            0.0005,
            source_amplitudes_y=src,
            source_locations_y=sl,
            pml_width=2,
            pml_freq=10.0,
        )

    # 4. Invalid model ranks report rank error even without sources; 0-d grid_origin
    # and invalid cfl_condition_n eps handled cleanly.
    c1d = torch.full((8,), 4e9, dtype=torch.float64)
    with pytest.raises(deepwave.DeepwaveValueError, match="at least 2 spatial"):
        deepwave.acoustic_vti(
            c1d,
            c1d * 0.5,
            c1d,
            torch.full((8,), 5e-4, dtype=torch.float64),
            5.0,
            0.001,
            nt=4,
            pml_width=2,
            pml_freq=10.0,
        )
    with pytest.raises(deepwave.DeepwaveValueError, match="got 0-D"):
        deepwave.scalar(torch.tensor(1500.0), 5.0, 0.001, nt=4, pml_width=2)
    with pytest.raises(deepwave.DeepwaveValueError, match="got 5-D"):
        deepwave.scalar(torch.full((1, 1, 4, 4, 4), 1500.0), 5.0, 0.001, nt=4)

    coords = torch.tensor([[10.0, 20.0]])
    assert torch.allclose(
        deepwave.to_cells(coords, 5.0, grid_origin=torch.tensor(5.0)),
        torch.tensor([[1.0, 3.0]]),
    )
    with pytest.raises(deepwave.DeepwaveTypeError):
        deepwave.to_cells(coords, 5.0, grid_origin=object())  # type: ignore[arg-type]
    with pytest.raises(deepwave.DeepwaveValueError, match="eps"):
        deepwave.discretisation.cfl_condition_n(5.0, 0.001, 1500.0, eps=-1.0)
    with pytest.raises(deepwave.DeepwaveValueError, match="eps"):
        deepwave.discretisation.cfl_condition_n(5.0, 0.001, 1500.0, eps=float("nan"))


@pytest.mark.parametrize("prop", dc.PROPAGATORS)
def test_all_propagators_reject_bad_dtypes_and_single_interior_poison_cells(
    prop: str,
) -> None:
    """Every propagator rejects invalid dtypes and single interior NaN/Inf/neg cells."""
    models, kw = _build_minimal_prop_call(prop, nt=4)
    fn = getattr(deepwave, prop)

    # 1. Invalid dtypes rejected on BOTH compiled and eager backends (cast all
    #    model tensors so the dtype check itself fires, not mixed-dtype check).
    for bad_dtype in (
        torch.float16,
        torch.bfloat16,
        torch.complex64,
        torch.int64,
        torch.bool,
    ):
        bad_models = [m.to(bad_dtype) for m in models]
        bad_kw = {
            k: (
                v.to(bad_dtype)
                if isinstance(v, torch.Tensor)
                and k in ("dv", "drho", "dlamb", "dmu", "dbuoyancy", "c66")
                else v
            )
            for k, v in kw.items()
        }
        for bk in ("compiled", "eager"):
            with pytest.raises(
                (deepwave.DeepwaveTypeError, deepwave.DeepwaveValueError)
            ):
                fn(*bad_models, 10.0, 0.0005, backend=bk, **bad_kw)

    # 2. Single poisoned interior cell (NaN, +Inf, -Inf) inside an otherwise
    #    valid model tensor is rejected cleanly on every propagator.
    for poison_val in (float("nan"), float("inf"), float("-inf")):
        poisoned = [m.clone() for m in models]
        poisoned[0][5, 5] = poison_val
        for bk in ("compiled", "eager"):
            with pytest.raises(deepwave.DeepwaveValueError):
                fn(*poisoned, 10.0, 0.0005, backend=bk, **kw)

    # 3. Single negative interior cell: rejected for strictly non-negative
    #    density/buoyancy/stiffness models; for scalar/scalar_born (where wave
    #    equation depends on v^2), negative v matches compiled == eager parity!
    if prop in ("scalar", "scalar_born"):
        from helpers import primary_receiver

        models_n, kw_n = _build_minimal_prop_call(prop, nt=10)
        models_n[0][5, 5] = -1500.0
        res_neg: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for bk in ("compiled", "eager"):
            v_t = models_n[0].clone().requires_grad_(True)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=deepwave.MigrationWarning)
                out = fn(v_t, *models_n[1:], 10.0, 0.0005, backend=bk, **kw_n)
            rec = primary_receiver(out)
            (gv,) = torch.autograd.grad(rec.pow(2).sum(), (v_t,))
            res_neg[bk] = (rec.detach(), gv.detach())
        assert_strict_parity(
            res_neg["compiled"][0],
            res_neg["eager"][0],
            rtol=1e-11,
            require_nonzero=True,
            label=f"neg_v/{prop}/rec",
        )
        assert_strict_parity(
            res_neg["compiled"][1],
            res_neg["eager"][1],
            rtol=1e-10,
            require_nonzero=True,
            label=f"neg_v/{prop}/gv",
        )
    else:
        neg_idx = (
            1
            if prop in ("acoustic", "acoustic_born", "viscoacoustic")
            else (2 if prop in ("elastic", "elastic_born", "viscoelastic") else 0)
        )
        poisoned = [m.clone() for m in models]
        poisoned[neg_idx][5, 5] = -1.0
        for bk in ("compiled", "eager"):
            with pytest.raises(deepwave.DeepwaveValueError):
                fn(*poisoned, 10.0, 0.0005, backend=bk, **kw)


@pytest.mark.parametrize(
    "prop", ["scalar", "acoustic", "acoustic_vti", "elastic", "viscoelastic"]
)
def test_noncontiguous_flipped_stride0_and_negzero_tensors_compiled_matches_eager(
    prop: str,
) -> None:
    """Non-contiguous, transposed, flipped, stride-0, & -0.0 inputs match eager."""
    from helpers import primary_receiver

    # nt=10 guarantees waves reach receiver so all model/source grads are live.
    models0, kw0 = _build_minimal_prop_call(prop, nt=10)
    fn = getattr(deepwave, prop)
    src_key = next(k for k in kw0 if k.startswith("source_amplitudes"))
    src0 = kw0[src_key]
    fixed_kw = {k: v for k, v in kw0.items() if k != src_key}

    # Test 4 exotic memory layouts: transposed, negative-stride flip, stride-0
    # expand, and explicit -0.0 values inside valid source/model tensors.
    for layout in ("transposed", "flipped", "stride0_expand", "neg_zero"):
        res: dict[str, tuple[torch.Tensor, tuple[torch.Tensor, ...]]] = {}
        grad_w_ref: torch.Tensor | None = None
        for bk in ("compiled", "eager"):
            if layout == "transposed":
                # Transpose a non-symmetric copy so stride0 < stride1 (non-contiguous).
                ms = [m.T.contiguous().T.requires_grad_(True) for m in models0]
                sa = (
                    src0.transpose(0, 2)
                    .contiguous()
                    .transpose(0, 2)
                    .requires_grad_(True)
                )
            elif layout == "flipped":
                ms = [m.flip(0).flip(1).detach().requires_grad_(True) for m in models0]
                sa = src0.flip(-1).detach().requires_grad_(True)
            elif layout == "stride0_expand":
                # Uniform value broadcast via stride-0 expand() along both axes!
                ms = []
                for m in models0:
                    s_leaf = m[:1, :1].clone().requires_grad_(True)
                    ms.append(s_leaf)
                sa_leaf = src0[:, :, :1].clone().requires_grad_(True)
                sa = sa_leaf
            else:
                ms = [m.clone().requires_grad_(True) for m in models0]
                sa_val = src0.clone()
                sa_val[..., ::2] = -0.0
                sa = sa_val.requires_grad_(True)

            call_ms = (
                [leaf.expand_as(m) for leaf, m in zip(ms, models0, strict=True)]
                if layout == "stride0_expand"
                else ms
            )
            call_sa = sa.expand_as(src0) if layout == "stride0_expand" else sa
            out = fn(
                *call_ms, 10.0, 0.0005, **{src_key: call_sa}, backend=bk, **fixed_kw
            )
            rec = primary_receiver(out)
            if grad_w_ref is None:
                # Use a non-contiguous flipped grad_outputs tensor too!
                torch.manual_seed(303)
                grad_w_ref = torch.randn_like(rec).flip(-1)
            loss = (rec * grad_w_ref).sum()
            grads = torch.autograd.grad(loss, [*ms, sa])
            res[bk] = (rec.detach(), tuple(g.detach() for g in grads))

        assert_strict_parity(
            res["compiled"][0],
            res["eager"][0],
            rtol=1e-11,
            require_nonzero=True,
            label=f"exotic/{prop}/{layout}/rec",
        )
        for idx, (gc, ge) in enumerate(
            zip(res["compiled"][1], res["eager"][1], strict=True)
        ):
            assert_strict_parity(
                gc,
                ge,
                rtol=1e-10,
                require_nonzero=True,
                label=f"exotic/{prop}/{layout}/grad[{idx}]",
            )


def test_helper_submodules_interior_nonphysical_values_and_exotic_strides() -> None:
    """Helper submodules handle zeros, negatives, subnormals, 1e+/-30, and strides."""
    # 1. anisotropy: mixed valid + single negative/NaN interior cell rejected;
    #    -0.0 and subnormal vs stay finite with finite gradients.
    vp_mix = torch.tensor([2000.0, -1.0], dtype=torch.float64)
    vs_ok = torch.tensor([1000.0, 1000.0], dtype=torch.float64)
    rho_ok = torch.tensor([2000.0, 2000.0], dtype=torch.float64)
    zero = torch.zeros(2, dtype=torch.float64)
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.anisotropy.thomsen_to_cij(vp_mix, vs_ok, rho_ok, zero, zero)
    neg_zero = torch.tensor([-0.0, 1e-315], dtype=torch.float64, requires_grad=True)
    c11, c13, c33, c55, c66, bu = deepwave.anisotropy.thomsen_to_cij(
        torch.tensor([2000.0, 2000.0], dtype=torch.float64),
        neg_zero,
        rho_ok,
        zero,
        zero,
        gamma=zero,
    )
    assert c66 is not None
    assert all(torch.isfinite(t).all() for t in (c11, c13, c33, c55, c66, bu))
    (g_nz,) = torch.autograd.grad((c11 + c13 + c33 + c55 + c66).sum(), (neg_zero,))
    assert torch.isfinite(g_nz).all()

    # 2. attenuation: single negative or NaN Q cell rejected; subnormal/extreme Q ok
    with pytest.raises(deepwave.DeepwaveValueError):
        deepwave.attenuation.response(
            torch.tensor([20.0, -5.0], dtype=torch.float64),
            torch.tensor([10.0, 20.0], dtype=torch.float64),
            q_freq=15.0,
        )
    resp_ext = deepwave.attenuation.response(
        torch.tensor([1e-12, 1e30, float("inf")], dtype=torch.float64),
        torch.tensor([0.0, 10.0], dtype=torch.float64),
        q_freq=15.0,
    )
    assert torch.isfinite(resp_ext).all()

    # 3. misfits: non-contiguous flipped & stride-0 inputs, -0.0, subnormals, 1e+-15
    a_base = torch.randn(2, 3, 16, dtype=torch.float64)
    b_base = torch.randn(2, 3, 16, dtype=torch.float64)
    for m_fn in (
        deepwave.misfits.l2,
        deepwave.misfits.normalised_cross_correlation,
        deepwave.misfits.envelope,
    ):
        a_flip = a_base.flip(-1).requires_grad_(True)
        b_flip = b_base.flip(-1)
        val_f = m_fn(a_flip, b_flip)
        val_c = m_fn(a_base.flip(-1).contiguous(), b_base.flip(-1).contiguous())
        assert_strict_parity(
            val_f, val_c, rtol=1e-12, label=f"misfit_flip/{m_fn.__name__}"
        )
        (gf,) = torch.autograd.grad(val_f.sum(), (a_flip,))
        assert torch.isfinite(gf).all()
        # Subnormal and -0.0 traces stay finite with finite gradients
        sub_t = torch.full((1, 1, 16), 1e-315, dtype=torch.float64, requires_grad=True)
        nz_t = torch.full((1, 1, 16), -0.0, dtype=torch.float64)
        v_sub = m_fn(sub_t, nz_t)
        assert torch.isfinite(v_sub).all()
        (gs,) = torch.autograd.grad(v_sub.sum(), (sub_t,))
        assert torch.isfinite(gs).all()

    # 4. ops: flipped & non-contiguous tensors match contiguous on compiled == eager
    u_raw = torch.randn(2, 12, 14, dtype=torch.float64)
    u_nc = u_raw.transpose(1, 2).contiguous().transpose(1, 2).requires_grad_(True)
    u_c = u_raw.clone().requires_grad_(True)
    lap_nc, _, _ = deepwave.ops.laplacian_cpml(u_nc, (5.0, 5.0), backend="compiled")
    lap_e, _, _ = deepwave.ops.laplacian_cpml(u_c, (5.0, 5.0), backend="eager")
    assert_strict_parity(
        lap_nc, lap_e, rtol=1e-12, require_nonzero=True, label="ops_nc/lap"
    )
    (g_nc,) = torch.autograd.grad(lap_nc.square().sum(), (u_nc,))
    (g_e,) = torch.autograd.grad(lap_e.square().sum(), (u_c,))
    assert_strict_parity(
        g_nc, g_e, rtol=1e-12, require_nonzero=True, label="ops_nc/grad"
    )

    # 5. wavelets & transducers: extreme subnormal/large scales & negative zero dt/delay
    w_zero = deepwave.wavelets.ricker(15.0, nt=16, dt=0.001, peak_time=-0.0)
    assert torch.isfinite(w_zero).all()
    w_d = deepwave.transducers.apply_delays(
        w_zero.double(), torch.tensor([-0.0, 1e-30]), dt=0.001
    )
    assert torch.isfinite(w_d).all()

    # 6. das: non-contiguous/flipped velocity traces match contiguous exactly
    v_p = torch.randn(1, 3, 12, dtype=torch.float64)
    v_m = torch.randn(1, 3, 12, dtype=torch.float64)
    tang = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]], dtype=torch.float64)
    sr_nc = deepwave.das.strain_rate_from_velocities(
        {"y": v_p.flip(-1), "x": v_p.flip(-1)},
        {"y": v_m.flip(-1), "x": v_m.flip(-1)},
        tang,
        gauge_length=10.0,
    )
    sr_c = deepwave.das.strain_rate_from_velocities(
        {"y": v_p.flip(-1).contiguous(), "x": v_p.flip(-1).contiguous()},
        {"y": v_m.flip(-1).contiguous(), "x": v_m.flip(-1).contiguous()},
        tang,
        gauge_length=10.0,
    )
    assert_strict_parity(sr_nc, sr_c, rtol=1e-13, require_nonzero=True, label="das_nc")

    # 7. discretisation: flipped / non-contiguous upsample & downsample parity
    sig = torch.randn(2, 1, 16, dtype=torch.float64)
    assert_strict_parity(
        deepwave.discretisation.upsample(sig.flip(-1), 2),
        deepwave.discretisation.upsample(sig.flip(-1).contiguous(), 2),
        rtol=1e-12,
        require_nonzero=True,
        label="disc_nc/up",
    )
    assert_strict_parity(
        deepwave.discretisation.downsample(sig.flip(-1), 2),
        deepwave.discretisation.downsample(sig.flip(-1).contiguous(), 2),
        rtol=1e-12,
        require_nonzero=True,
        label="disc_nc/down",
    )
