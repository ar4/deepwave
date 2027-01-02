"""Native initial-wavefield gradients must transpose boundary fills."""

from __future__ import annotations

import warnings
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
        "pml_freq": 0.1,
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

    if field_role == "velocity":
        if propagator == "acoustic":
            out = deepwave.acoustic(
                model,
                model,
                vy_0=initial,
                receiver_locations_p=locations,
                **common,
            )
            return out.receiver_amplitudes_p.sum()
        if propagator == "viscoacoustic":
            out = deepwave.viscoacoustic(
                model,
                model,
                torch.full_like(model, 100.0),
                vy_0=initial,
                receiver_locations_p=locations,
                q_freq=25.0,
                **common,
            )
            return out.receiver_amplitudes_p.sum()
        if propagator == "elastic":
            out = deepwave.elastic(
                2 * model,
                model,
                model,
                vy_0=initial,
                receiver_locations_p=locations,
                **common,
            )
            return out.receiver_amplitudes_p.sum()
        if propagator == "viscoelastic":
            q = torch.full_like(model, 100.0)
            out = deepwave.viscoelastic(
                2 * model,
                model,
                model,
                q,
                q,
                vy_0=initial,
                receiver_locations_p=locations,
                q_freq=25.0,
                **common,
            )
            return out.receiver_amplitudes_p.sum()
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
        if propagator == "viscoelastic":
            q = torch.full_like(model, 100.0)
            out = deepwave.viscoelastic(
                2 * model,
                model,
                model,
                q,
                q,
                sigmaxy_0=initial,
                receiver_locations_y=locations,
                q_freq=25.0,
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
    if propagator == "viscoelastic":
        q = torch.full_like(model, 100.0)
        out = deepwave.viscoelastic(
            2 * model,
            model,
            model,
            q,
            q,
            sigmayy_0=initial,
            receiver_locations_y=locations,
            q_freq=25.0,
            **common,
        )
        return out.receiver_amplitudes_y.sum()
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
    corner: bool = False,
    free_surface_zero: bool = False,
) -> None:
    """Assert compiled initial-field gradients match eager autograd."""
    dtype = torch.double
    model = torch.ones(24, 24, dtype=dtype, device=device)
    initial = torch.zeros(1, 24, 24, dtype=dtype, device=device)
    if corner:
        # Seed and record directly adjacent to the (0, 0) / (-1, -1) multi-axis
        # corner so both axes' boundary guard rings interact simultaneously.
        if high_face:
            initial[0, -1, -1], initial[0, -1, -2] = 0.3, 0.1
            initial[0, -2, -1], initial[0, -2, -2] = -0.2, 0.15
            coords = [[22, 22], [22, 21], [21, 22], [21, 21]]
        else:
            initial[0, 0, 0], initial[0, 0, 1] = 0.3, 0.1
            initial[0, 1, 0], initial[0, 1, 1] = -0.2, 0.15
            coords = [[1, 1], [1, 2], [2, 1], [2, 2]]
    elif periodic:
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

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=deepwave.ZeroWidthFaceWarning)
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
    if corner:
        # Verify the actual corner neighborhood (2x2 corner block) carries
        # non-zero gradients, not only interior cells.
        block = eager_grad[0, -2:, -2:] if high_face else eager_grad[0, :2, :2]
        assert block.abs().max().item() > 0.0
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
        corner=True,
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
        "origin": [0, 0],
        "pml_freq": 0.1,
        "q_n_mechanisms": 2,
        "q_band": (5.0, 50.0),
        # The API requires a wavefield or source even when the initial
        # auxiliary state contains the quantity under test.
        "pressure_0": torch.zeros((1, 24, 24), dtype=dtype, device=device),
        "receiver_locations_p": locations,
    }
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=deepwave.ZeroWidthFaceWarning)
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
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=deepwave.ZeroWidthFaceWarning)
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
    for compiled_grad, eager_grad in zip(
        compiled_gradients, eager_gradients, strict=True
    ):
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
        ("viscoelastic", "normal", ["rigid", "pml", "pml", "pml"]),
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

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=deepwave.ZeroWidthFaceWarning)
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


@pytest.mark.parametrize(
    ("propagator", "field_role", "boundary", "accuracy", "high_face"),
    [
        ("acoustic", "velocity", ["free", "rigid", "free", "rigid"], 8, False),
        ("acoustic", "velocity", ["free", "rigid", "free", "rigid"], 8, True),
        ("viscoacoustic", "velocity", ["free", "rigid", "free", "rigid"], 4, False),
        ("elastic", "velocity", ["rigid", "pml", "rigid", "pml"], 8, False),
        ("viscoelastic", "velocity", ["rigid", "pml", "rigid", "pml"], 4, False),
        ("viscoelastic", "normal", ["rigid", "pml", "rigid", "pml"], 8, False),
        ("viscoelastic", "shear", ["rigid", "pml", "rigid", "pml"], 8, False),
        ("viscoelastic", "normal", ["pml", "rigid", "pml", "rigid"], 2, True),
    ],
)
def test_compiled_initial_velocity_and_viscoelastic_multi_axis_corners(
    propagator: str,
    field_role: str,
    boundary: list[str],
    accuracy: int,
    high_face: bool,
    numerics_device: str,
) -> None:
    """Initial velocity fields and viscoelastic multi-axis corners match eager."""
    _assert_initial_grad_matches_eager(
        propagator,
        boundary,
        accuracy,
        torch.device(numerics_device),
        field_role=field_role,
        high_face=high_face,
        corner=True,
    )


@pytest.mark.parametrize(
    ("propagator", "ndim", "boundary", "accuracy"),
    [
        # 1-D across all 7 1-D-capable propagators
        ("scalar", 1, ["free", "rigid"], 8),
        ("scalar_born", 1, ["free", "rigid"], 8),
        ("acoustic", 1, ["free", "rigid"], 8),
        ("acoustic_born", 1, ["free", "rigid"], 8),
        ("viscoacoustic", 1, ["free", "rigid"], 8),
        ("elastic", 1, ["rigid", "pml"], 8),
        ("elastic_born", 1, ["rigid", "pml"], 8),
        # 3-D across core families (nodal, acoustic, VTI, elastic, visco)
        ("scalar", 3, ["free", "rigid", "pml", "pml", "periodic", "periodic"], 4),
        ("acoustic", 3, ["free", "rigid", "pml", "pml", "free", "pml"], 4),
        ("viscoacoustic", 3, ["free", "pml", "rigid", "pml", "pml", "pml"], 4),
        ("acoustic_vti", 3, ["rigid", "pml", "pml", "pml", "pml", "pml"], 4),
        ("elastic", 3, ["rigid", "pml", "rigid", "pml", "pml", "pml"], 4),
        ("elastic_vti", 3, ["rigid", "pml", "pml", "pml", "pml", "pml"], 4),
        ("viscoelastic", 3, ["rigid", "pml", "pml", "pml", "pml", "pml"], 4),
    ],
)
def test_compiled_initial_gradients_1d_and_3d_match_eager(
    propagator: str,
    ndim: int,
    boundary: list[str],
    accuracy: int,
    numerics_device: str,
) -> None:
    """Initial-field boundary adjoints match eager in 1-D and 3-D (strict parity).

    Uses ``nt=6`` so waves propagate from the seeded boundary cells (indices 0
    and 1) across the wide guard-ring stencil to the nearby receivers in both
    1-D and 3-D without vanishing gradients.
    """
    from helpers import assert_strict_parity

    dev = torch.device(numerics_device)
    dtype = torch.float64
    shape = (24,) if ndim == 1 else (12, 12, 12)
    model = torch.ones(shape, dtype=dtype, device=dev)
    initial = torch.zeros((1, *shape), dtype=dtype, device=dev)
    if ndim == 1:
        initial[0, 0] = 0.3
        initial[0, 1] = 0.1
        coords = [[1], [2], [3]]
    else:
        initial[0, 0, 6, 6] = 0.3
        initial[0, 1, 6, 6] = 0.1
        coords = [[1, 6, 6], [2, 6, 6], [1, 5, 6]]
    locations = torch.tensor([coords], dtype=torch.long, device=dev)

    common: dict[str, Any] = {
        "grid_spacing": 1.0,
        "dt": 0.05,
        "nt": 6,
        "accuracy": accuracy,
        "pml_width": 0,
        "boundary": boundary,
        "pml_freq": 0.1,
        "origin": [0] * ndim,
    }

    def _grad(bk: str) -> torch.Tensor:
        init_t = initial.clone().requires_grad_(True)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=deepwave.ZeroWidthFaceWarning)
            if propagator == "scalar":
                out = deepwave.scalar(
                    model,
                    wavefield_0=init_t,
                    receiver_locations=locations,
                    backend=bk,
                    **common,
                )
                loss = out.receiver_amplitudes.sum()
            elif propagator == "scalar_born":
                out = deepwave.scalar_born(
                    model,
                    dv=torch.zeros_like(model),
                    wavefield_0=init_t,
                    bg_receiver_locations=locations,
                    backend=bk,
                    **common,
                )
                loss = out.bg_receiver_amplitudes.sum()
            elif propagator == "acoustic":
                out = deepwave.acoustic(
                    model,
                    model,
                    pressure_0=init_t,
                    receiver_locations_p=locations,
                    backend=bk,
                    **common,
                )
                loss = out.receiver_amplitudes_p.sum()
            elif propagator == "acoustic_born":
                out = deepwave.acoustic_born(
                    model,
                    model,
                    dv=torch.zeros_like(model),
                    pressure_0=init_t,
                    bg_receiver_locations_p=locations,
                    backend=bk,
                    **common,
                )
                loss = out.bg_receiver_amplitudes_p.sum()
            elif propagator == "viscoacoustic":
                out = deepwave.viscoacoustic(
                    model,
                    model,
                    torch.full_like(model, 50.0),
                    pressure_0=init_t,
                    receiver_locations_p=locations,
                    q_freq=25.0,
                    backend=bk,
                    **common,
                )
                loss = out.receiver_amplitudes_p.sum()
            elif propagator == "acoustic_vti":
                out = deepwave.acoustic_vti(
                    3 * model,
                    model,
                    3 * model,
                    model,
                    sigma_v_0=init_t,
                    receiver_locations_sigma_v=locations,
                    backend=bk,
                    **common,
                )
                loss = out.receiver_amplitudes_sigma_v.sum()
            elif propagator == "elastic":
                wf_kw = {"sigmaxx_0": init_t} if ndim == 1 else {"sigmazz_0": init_t}
                rec_kw = (
                    {"receiver_locations_x": locations}
                    if ndim == 1
                    else {"receiver_locations_z": locations}
                )
                out = deepwave.elastic(
                    2 * model,
                    model,
                    model,
                    **wf_kw,
                    **rec_kw,
                    backend=bk,
                    **common,
                )
                loss = (
                    out.receiver_amplitudes_x
                    if ndim == 1
                    else out.receiver_amplitudes_z
                ).sum()
            elif propagator == "elastic_born":
                out = deepwave.elastic_born(
                    3 * model,
                    model,
                    model,
                    dlamb=torch.zeros_like(model),
                    sigmaxx_0=init_t,
                    bg_receiver_locations_x=locations,
                    backend=bk,
                    **common,
                )
                loss = out.bg_receiver_amplitudes_x.sum()
            elif propagator == "elastic_vti":
                out = deepwave.elastic_vti(
                    3 * model,
                    model,
                    3 * model,
                    model,
                    model,
                    c66=model,
                    sigmazz_0=init_t,
                    receiver_locations_z=locations,
                    backend=bk,
                    **common,
                )
                loss = out.receiver_amplitudes_z.sum()
            else:
                q = torch.full_like(model, 50.0)
                out = deepwave.viscoelastic(
                    2 * model,
                    model,
                    model,
                    q,
                    q,
                    sigmazz_0=init_t,
                    receiver_locations_z=locations,
                    q_freq=25.0,
                    backend=bk,
                    **common,
                )
                loss = out.receiver_amplitudes_z.sum()
        (g_t,) = torch.autograd.grad(loss, (init_t,))
        return g_t.detach()

    assert_strict_parity(
        _grad("compiled"),
        _grad("eager"),
        rtol=1e-11,
        require_nonzero=True,
        label=f"init_bc/{propagator}/{ndim}D/{numerics_device}",
    )


def test_compiled_viscoelastic_gsls_initial_memory_gradients_match_eager(
    numerics_device: str,
) -> None:
    """Every viscoelastic GSLS initial memory field gets exact boundary adjoints."""
    from helpers import assert_strict_parity

    dev = torch.device(numerics_device)
    dtype = torch.float64
    model = torch.ones((20, 20), dtype=dtype, device=dev)
    q = torch.full_like(model, 40.0)
    locations = torch.tensor(
        [[[1, 1], [1, 2], [2, 1], [2, 2], [1, 10], [2, 10]]], device=dev
    )
    boundary = ["rigid", "pml", "rigid", "pml"]
    common: dict[str, Any] = {
        "grid_spacing": 1.0,
        "dt": 0.05,
        "nt": 6,
        "accuracy": 8,
        "pml_width": 0,
        "boundary": boundary,
        "origin": [0, 0],
        "pml_freq": 0.1,
        "q_n_mechanisms": 2,
        "q_band": (5.0, 50.0),
        "sigmayy_0": torch.zeros((1, 20, 20), dtype=dtype, device=dev),
        "receiver_locations_y": locations,
        "receiver_locations_x": locations,
    }
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=deepwave.ZeroWidthFaceWarning)
        template = deepwave.viscoelastic(
            2 * model, model, model, q, q, backend="eager", **common
        )

    def _grads(bk: str) -> tuple[torch.Tensor, ...]:
        mem_inputs: dict[str, torch.Tensor] = {}
        state_tensors = {
            k: v.detach().clone() for k, v in template.auxiliary_state.items()
        }
        for name, cur in state_tensors.items():
            if name.startswith("r_"):
                val = torch.zeros_like(cur)
                val[0, 0, 0] = 0.25
                val[0, 0, 1] = -0.15
                val[0, 1, 0] = 0.15
                val[0, 0, 10] = 0.3
                val[0, 1, 10] = 0.1
                val[0, 10, 0] = -0.2
                val.requires_grad_()
                mem_inputs[name] = val
                state_tensors[name] = val
        init_state = {
            "auxiliary_state": replace(template.auxiliary_state, _tensors=state_tensors)
        }
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=deepwave.ZeroWidthFaceWarning)
            out = deepwave.viscoelastic(
                2 * model,
                model,
                model,
                q,
                q,
                initial_state=init_state,
                backend=bk,
                **common,
            )
        loss = out.receiver_amplitudes_y.sum() + out.receiver_amplitudes_x.sum()
        return torch.autograd.grad(loss, tuple(mem_inputs.values()))

    gc_all = _grads("compiled")
    ge_all = _grads("eager")
    assert len(gc_all) >= 6  # 2 mechanisms x (yy, xx, xy) memory tensors in 2-D
    for idx, (gc, ge) in enumerate(zip(gc_all, ge_all, strict=True)):
        assert_strict_parity(
            gc,
            ge,
            rtol=1e-11,
            require_nonzero=True,
            label=f"ve_gsls_init_mem/{numerics_device}[{idx}]",
        )
        # Verify the (0, 0) multi-axis corner block itself gets non-zero grads.
        assert ge[0, :2, :2].abs().max().item() > 0.0
