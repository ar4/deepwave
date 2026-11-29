"""Native initial-wavefield gradients must transpose boundary fills."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
import torch

import deepwave


def _run_2d_initial_loss(
    propagator: str,
    model: torch.Tensor,
    initial: torch.Tensor,
    locations: torch.Tensor,
    boundary: list[str],
    accuracy: int,
    backend: str,
    *,
    field_role: str = "normal",
    extra_kwargs: dict[str, Any] | None = None,
) -> torch.Tensor:
    """Run a 2-D propagation and return the summed receiver loss."""
    common: dict[str, Any] = {
        "grid_spacing": 1.0,
        "dt": 0.05,
        "nt": 4,
        "accuracy": accuracy,
        "pml_width": 0,
        "boundary": boundary,
        "pml_freq": 2.0,
        "origin": [0, 0],
        "backend": backend,
    }
    if extra_kwargs:
        common.update(extra_kwargs)

    if field_role == "scattered_normal":
        if propagator == "acoustic_born":
            out = deepwave.acoustic_born(
                model,
                model,
                dv=torch.zeros_like(model),
                pressure_sc_0=initial,
                sc_receiver_locations_p=locations,
                **common,
            )
            return out.sc_receiver_amplitudes_p.sum()
        if propagator == "elastic_born":
            out = deepwave.elastic_born(
                3 * model,
                model,
                model,
                dlamb=torch.zeros_like(model),
                sigmayy_sc_0=initial,
                sc_receiver_locations_y=locations,
                **common,
            )
            return out.sc_receiver_amplitudes_y.sum()
        raise ValueError(f"Unsupported propagator for {field_role}: {propagator}")

    if field_role == "shear":
        if propagator == "elastic":
            out = deepwave.elastic(
                2 * model,
                model,
                model,
                sigmaxy_0=initial,
                receiver_locations_y=locations,
                **common,
            )
            return out.receiver_amplitudes_y.sum()
        if propagator == "elastic_vti":
            out = deepwave.elastic_vti(
                3 * model,
                model,
                3 * model,
                model,
                model,
                sigmaxy_0=initial,
                receiver_locations_y=locations,
                **common,
            )
            return out.receiver_amplitudes_y.sum()
        if propagator == "elastic_born":
            out = deepwave.elastic_born(
                3 * model,
                model,
                model,
                dlamb=torch.zeros_like(model),
                sigmaxy_0=initial,
                bg_receiver_locations_y=locations,
                **common,
            )
            return out.bg_receiver_amplitudes_y.sum()
        raise ValueError(f"Unsupported propagator for {field_role}: {propagator}")

    if field_role == "scattered_shear":
        if propagator == "elastic_born":
            out = deepwave.elastic_born(
                3 * model,
                model,
                model,
                dlamb=torch.zeros_like(model),
                sigmaxy_sc_0=initial,
                sc_receiver_locations_y=locations,
                **common,
            )
            return out.sc_receiver_amplitudes_y.sum()
        raise ValueError(f"Unsupported propagator for {field_role}: {propagator}")

    if propagator == "acoustic":
        out = deepwave.acoustic(
            model,
            model,
            pressure_0=initial,
            receiver_locations_p=locations,
            **common,
        )
        return out.receiver_amplitudes_p.sum()
    if propagator == "viscoacoustic":
        out = deepwave.viscoacoustic(
            model,
            model,
            torch.full_like(model, 100.0),
            pressure_0=initial,
            receiver_locations_p=locations,
            q_freq=25.0,
            **common,
        )
        return out.receiver_amplitudes_p.sum()
    if propagator == "acoustic_vti":
        out = deepwave.acoustic_vti(
            3 * model,
            model,
            3 * model,
            model,
            sigma_v_0=initial,
            receiver_locations_sigma_v=locations,
            **common,
        )
        return out.receiver_amplitudes_sigma_v.sum()
    if propagator == "elastic":
        out = deepwave.elastic(
            2 * model,
            model,
            model,
            sigmayy_0=initial,
            receiver_locations_y=locations,
            **common,
        )
        return out.receiver_amplitudes_y.sum()
    if propagator == "acoustic_born":
        out = deepwave.acoustic_born(
            model,
            model,
            dv=torch.zeros_like(model),
            pressure_0=initial,
            bg_receiver_locations_p=locations,
            **common,
        )
        return out.bg_receiver_amplitudes_p.sum()
    if propagator == "elastic_born":
        out = deepwave.elastic_born(
            3 * model,
            model,
            model,
            dlamb=torch.zeros_like(model),
            sigmayy_0=initial,
            bg_receiver_locations_y=locations,
            **common,
        )
        return out.bg_receiver_amplitudes_y.sum()
    if propagator == "scalar_born":
        out = deepwave.scalar_born(
            model,
            dv=torch.zeros_like(model),
            wavefield_0=initial,
            bg_receiver_locations=locations,
            **common,
        )
        return out.bg_receiver_amplitudes.sum()
    if propagator == "scalar":
        out = deepwave.scalar(
            model,
            wavefield_0=initial,
            receiver_locations=locations,
            **common,
        )
        return out.receiver_amplitudes.sum()
    out = deepwave.elastic_vti(
        3 * model,
        model,
        3 * model,
        model,
        model,
        sigmayy_0=initial,
        receiver_locations_y=locations,
        **common,
    )
    return out.receiver_amplitudes_y.sum()


def _assert_initial_grad_matches_eager(
    propagator: str,
    boundary: list[str],
    accuracy: int,
    device: torch.device,
    *,
    field_role: str = "normal",
    high_face: bool = False,
    periodic: bool = False,
    free_surface_zero: bool = False,
) -> None:
    """Assert compiled initial-field gradients match eager autograd."""
    dtype = torch.double
    model = torch.ones(24, 24, dtype=dtype, device=device)
    initial = torch.zeros(1, 24, 24, dtype=dtype, device=device)
    if periodic:
        initial[0, 0, 12], initial[0, 1, 12] = 0.3, 0.1
        initial[0, -1, 12], initial[0, -2, 12] = -0.2, 0.15
        coords = [[1, 12], [2, 12], [21, 12], [22, 12]]
    elif high_face:
        initial[0, -1, 12], initial[0, -2, 12] = 0.3, 0.1
        coords = [[20, 11], [20, 12], [21, 12], [22, 12]]
    else:
        initial[0, 0, 12], initial[0, 1, 12] = 0.3, 0.1
        coords = [[1, 11], [1, 12], [2, 12], [3, 12]]
    initial.requires_grad_()
    locations = torch.tensor([coords], device=device)

    (compiled_grad,) = torch.autograd.grad(
        _run_2d_initial_loss(
            propagator,
            model,
            initial,
            locations,
            boundary,
            accuracy,
            "compiled",
            field_role=field_role,
        ),
        initial,
    )
    (eager_grad,) = torch.autograd.grad(
        _run_2d_initial_loss(
            propagator,
            model,
            initial,
            locations,
            boundary,
            accuracy,
            "eager",
            field_role=field_role,
        ),
        initial,
    )
    assert torch.isfinite(compiled_grad).all()
    assert torch.isfinite(eager_grad).all()
    assert eager_grad.abs().max() > 0
    if free_surface_zero:
        assert torch.all(eager_grad[0, 0, :] == 0)
        assert torch.all(compiled_grad[0, 0, :] == 0)
    torch.testing.assert_close(compiled_grad, eager_grad, rtol=1e-7, atol=1e-12)


@pytest.mark.parametrize(
    "propagator",
    [
        "acoustic",
        "viscoacoustic",
        "acoustic_vti",
        "elastic_vti",
        "acoustic_born",
        "elastic_born",
        "scalar_born",
        "scalar",
    ],
)
@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
def test_compiled_initial_normal_field_gradient_matches_eager(
    propagator: str, accuracy: int, numerics_device: str
) -> None:
    """Boundary-adjoint contributions reach initial fields on the low face.

    The radius-one stencil is a control; wider stencils exercise the guard
    cells whose adjoints must be folded after the final reverse iteration.
    Eager PyTorch autograd supplies an independent reference for the compiled
    hand-written adjoint.
    """
    _assert_initial_grad_matches_eager(
        propagator,
        ["rigid", "pml", "pml", "pml"],
        accuracy,
        torch.device(numerics_device),
    )


@pytest.mark.parametrize("propagator", ["acoustic_born", "elastic_born"])
@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
def test_compiled_born_scattered_only_initial_gradient_matches_eager(
    propagator: str, accuracy: int, numerics_device: str
) -> None:
    """Scattered-only backward folds reach initial scattered fields."""
    _assert_initial_grad_matches_eager(
        propagator,
        ["rigid", "pml", "pml", "pml"],
        accuracy,
        torch.device(numerics_device),
        field_role="scattered_normal",
    )


@pytest.mark.parametrize(
    ("propagator", "field_role", "staggered_free"),
    [
        ("acoustic", "normal", True),
        ("viscoacoustic", "normal", True),
        ("acoustic_born", "normal", True),
        ("acoustic_born", "scattered_normal", True),
        ("scalar", "normal", False),
        ("scalar_born", "normal", False),
    ],
)
@pytest.mark.parametrize(
    "boundary",
    [
        ["free", "rigid", "pml", "pml"],
        ["free", "pml", "pml", "pml"],
    ],
)
@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
def test_compiled_initial_free_surface_gradient_matches_eager(
    propagator: str,
    field_role: str,
    staggered_free: bool,
    boundary: list[str],
    accuracy: int,
    numerics_device: str,
) -> None:
    """Free-surface initial-field adjoints match eager, including free-rigid pairs.

    In the staggered acoustic family, ``["free", "rigid", ...]`` uses the
    refill path (``has_fr``) rather than ``has_frx``. After the final reverse
    step, the free-surface node must still be zeroed so initial-field gradients
    match forward's leading boundary fill.
    """
    _assert_initial_grad_matches_eager(
        propagator,
        boundary,
        accuracy,
        torch.device(numerics_device),
        field_role=field_role,
        free_surface_zero=staggered_free,
    )


@pytest.mark.parametrize(
    ("propagator", "accuracy"),
    [
        ("acoustic", 8),
        ("viscoacoustic", 8),
        ("acoustic_vti", 8),
        ("acoustic_born", 8),
        ("elastic", 2),
        ("elastic_vti", 2),
        ("elastic_born", 2),
        ("scalar", 8),
        ("scalar_born", 8),
    ],
)
def test_compiled_initial_high_rigid_gradient_matches_eager(
    propagator: str, accuracy: int, numerics_device: str
) -> None:
    """High-index rigid faces fold final adjoint guard cells into initial fields."""
    _assert_initial_grad_matches_eager(
        propagator,
        ["pml", "rigid", "pml", "pml"],
        accuracy,
        torch.device(numerics_device),
        high_face=True,
    )


@pytest.mark.parametrize("propagator", ["scalar", "scalar_born"])
@pytest.mark.parametrize("accuracy", [2, 8])
def test_compiled_initial_periodic_gradient_matches_eager(
    propagator: str, accuracy: int, numerics_device: str
) -> None:
    """Periodic boundaries match eager for initial fields near both seams."""
    _assert_initial_grad_matches_eager(
        propagator,
        ["periodic", "periodic", "pml", "pml"],
        accuracy,
        torch.device(numerics_device),
        periodic=True,
    )


@pytest.mark.parametrize(
    ("propagator", "field_role", "boundary", "accuracy", "high_face"),
    [
        ("elastic", "shear", ["rigid", "pml", "pml", "pml"], 8, False),
        ("elastic_vti", "shear", ["rigid", "pml", "pml", "pml"], 8, False),
        ("elastic_born", "shear", ["rigid", "pml", "pml", "pml"], 8, False),
        ("elastic_born", "scattered_shear", ["rigid", "pml", "pml", "pml"], 8, False),
        ("elastic", "shear", ["pml", "rigid", "pml", "pml"], 2, True),
        ("elastic_vti", "shear", ["pml", "rigid", "pml", "pml"], 2, True),
        ("elastic_born", "shear", ["pml", "rigid", "pml", "pml"], 2, True),
        ("elastic_born", "scattered_shear", ["pml", "rigid", "pml", "pml"], 2, True),
    ],
)
def test_compiled_elastic_shear_stress_initial_gradient_matches_eager(
    propagator: str,
    field_role: str,
    boundary: list[str],
    accuracy: int,
    high_face: bool,
    numerics_device: str,
) -> None:
    """Elastic shear-stress initial fields receive the final adjoint boundary fold."""
    _assert_initial_grad_matches_eager(
        propagator,
        boundary,
        accuracy,
        torch.device(numerics_device),
        field_role=field_role,
        high_face=high_face,
    )


@pytest.mark.parametrize(
    "boundary",
    [
        ["rigid", "pml", "pml", "pml"],
        ["free", "rigid", "pml", "pml"],
        ["free", "pml", "pml", "pml"],
    ],
)
def test_compiled_gsls_initial_memory_gradients_match_eager(
    boundary: list[str], numerics_device: str
) -> None:
    """Every GSLS memory field gets the final boundary adjoint fold/zeroing."""
    device = torch.device(numerics_device)
    dtype = torch.double
    model = torch.ones(24, 24, dtype=dtype, device=device)
    q = torch.full_like(model, 100.0)
    locations = torch.tensor([[[1, 12], [2, 12], [3, 12]]], device=device)
    common = {
        "grid_spacing": 1.0,
        "dt": 0.05,
        "nt": 4,
        "accuracy": 8,
        "pml_width": 0,
        "boundary": boundary,
        "pml_freq": 2.0,
        "q_n_mechanisms": 2,
        "q_band": (5.0, 50.0),
        # The API requires a wavefield or source even when the initial
        # auxiliary state contains the quantity under test.
        "pressure_0": torch.zeros((1, 24, 24), dtype=dtype, device=device),
        "receiver_locations_p": locations,
    }
    template = deepwave.viscoacoustic(model, model, q, backend="eager", **common)

    def gradients(backend: str) -> tuple[torch.Tensor, ...]:
        memory_inputs: dict[str, torch.Tensor] = {}
        state_tensors = {
            name: value.detach().clone()
            for name, value in template.auxiliary_state.items()
        }
        for name, current in state_tensors.items():
            if name.startswith("r_mech"):
                value = torch.zeros_like(current)
                value[0, 0, 12], value[0, 1, 12] = 0.3, 0.1
                value.requires_grad_()
                memory_inputs[name] = value
                state_tensors[name] = value
        initial_state = {
            "auxiliary_state": replace(template.auxiliary_state, _tensors=state_tensors)
        }
        out = deepwave.viscoacoustic(
            model,
            model,
            q,
            initial_state=initial_state,
            backend=backend,
            **common,
        )
        loss = out.receiver_amplitudes_p.sum()
        return torch.autograd.grad(loss, tuple(memory_inputs.values()))

    compiled_gradients = gradients("compiled")
    eager_gradients = gradients("eager")
    assert len(compiled_gradients) == 2
    for compiled_grad, eager_grad in zip(compiled_gradients, eager_gradients):
        assert torch.isfinite(compiled_grad).all()
        assert torch.isfinite(eager_grad).all()
        assert eager_grad.abs().max() > 0
        if boundary[0] == "free":
            assert torch.all(eager_grad[0, 0, :] == 0)
            assert torch.all(compiled_grad[0, 0, :] == 0)
        torch.testing.assert_close(compiled_grad, eager_grad, rtol=1e-7, atol=1e-12)


@pytest.mark.parametrize(
    ("propagator", "field_role", "boundary"),
    [
        ("acoustic", "normal", ["free", "rigid", "pml", "pml"]),
        ("viscoacoustic", "normal", ["free", "rigid", "pml", "pml"]),
        ("acoustic_born", "scattered_normal", ["free", "rigid", "pml", "pml"]),
        ("elastic", "normal", ["rigid", "pml", "pml", "pml"]),
        ("elastic_vti", "normal", ["rigid", "pml", "pml", "pml"]),
        ("elastic_born", "scattered_normal", ["rigid", "pml", "pml", "pml"]),
    ],
)
def test_compiled_chunked_boundary_initial_gradient_matches_eager(
    propagator: str,
    field_role: str,
    boundary: list[str],
    numerics_device: str,
) -> None:
    """Chunked backward calls keep post-loop boundary folds/zeroing idempotent."""
    device = torch.device(numerics_device)
    dtype = torch.double
    model = torch.ones(24, 24, dtype=dtype, device=device)
    initial = torch.zeros(1, 24, 24, dtype=dtype, device=device)
    initial[0, 0, 12], initial[0, 1, 12] = 0.3, 0.1
    initial.requires_grad_()
    locations = torch.tensor([[[1, 12], [2, 12], [3, 12]]], device=device)

    (chunked_grad,) = torch.autograd.grad(
        _run_2d_initial_loss(
            propagator,
            model,
            initial,
            locations,
            boundary,
            8,
            "compiled",
            field_role=field_role,
            extra_kwargs={
                "backward_callback": lambda _state: None,
                "callback_frequency": 2,
            },
        ),
        initial,
    )
    (eager_grad,) = torch.autograd.grad(
        _run_2d_initial_loss(
            propagator,
            model,
            initial,
            locations,
            boundary,
            8,
            "eager",
            field_role=field_role,
        ),
        initial,
    )
    assert torch.isfinite(chunked_grad).all()
    assert eager_grad.abs().max() > 0
    torch.testing.assert_close(chunked_grad, eager_grad, rtol=1e-7, atol=1e-12)
