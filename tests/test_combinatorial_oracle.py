"""Systematic combinatorial float64 compiled-vs-eager gradient oracle.

Tests every structural axis across all ten propagators using PyTorch eager
autograd as the exact discrete gradient oracle (no finite-difference
gradchecks, zero warnings under ``-W error``):

1. All 10 propagators x all supported dims (1D/2D/3D) x CPU/CUDA x odd/even nt.
2. All 10 propagators x all accuracies {2, 4, 6, 8} (including 3-D split slabs).
3. All 10 propagators x boundary conditions (free, rigid, periodic, mixed).
4. All 8 staggered propagators x M-PML + asymmetric PML widths (2D & 3D).
5. All 10 propagators x storage_mode (device/cpu/disk), 8-bit compression,
   step_ratio > 1, and model_gradient_sampling_interval > 1.
6. All 10 propagators x checkpoint_segments, state continuation, survey_pad,
   and batched / mixed-batched models.
7. Forward-mode AD (torch.func.jvp) & 2nd-order HVP across scalar/acoustic/elastic
   with boundaries and M-PML.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

import pytest
import torch
from helpers import (
    all_zones_shape,
    assert_strict_parity,
    build_propagator_problem,
    output_tensors,
    primary_receiver,
    receiver_tensors,
)

import deepwave
from deepwave._engine.spec import CoreFamily, get_propagator_spec
from deepwave._engine.storage_plan import plan_pml_slabs

_DEVICES = ["cpu"] + (
    [pytest.param("cuda", marks=pytest.mark.gpu)] if torch.cuda.is_available() else []
)

_ALL_PROPS = (
    "scalar",
    "scalar_born",
    "acoustic",
    "acoustic_born",
    "viscoacoustic",
    "acoustic_vti",
    "elastic",
    "elastic_born",
    "elastic_vti",
    "viscoelastic",
)

_MPML_PROPS = (
    "acoustic_vti",
    "elastic",
    "elastic_born",
    "elastic_vti",
    "viscoelastic",
)


def _supported_mixed_bc(prop: str, ndim: int) -> tuple[list[str], list[int]]:
    """Return a rich mixed boundary/pml_width pair valid for ``prop``."""
    if prop in ("scalar", "scalar_born"):
        if ndim == 1:
            return ["free", "rigid"], [0, 0]
        if ndim == 2:
            return ["free", "rigid", "periodic", "periodic"], [0, 0, 0, 0]
        return ["free", "pml", "rigid", "pml", "periodic", "periodic"], [
            0,
            2,
            0,
            2,
            0,
            0,
        ]
    if prop in ("acoustic", "acoustic_born", "viscoacoustic"):
        if ndim == 1:
            return ["free", "rigid"], [0, 0]
        if ndim == 2:
            return ["free", "rigid", "free", "pml"], [0, 0, 0, 2]
        return ["free", "pml", "rigid", "pml", "free", "rigid"], [0, 2, 0, 2, 0, 0]
    # Elastic & VTI families offer rigid on low faces at acc>=4 (all at acc=2).
    if ndim == 1:
        return ["rigid", "pml"], [0, 2]
    if ndim == 2:
        return ["rigid", "pml", "rigid", "pml"], [0, 2, 0, 2]
    return ["rigid", "pml", "rigid", "pml", "rigid", "pml"], [0, 2, 0, 2, 0, 2]


def _rand_field(
    shape: tuple[int, ...],
    base: float,
    spread: float,
    device: str,
    seed: int,
) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (base + spread * torch.rand(shape, generator=g, dtype=torch.float64)).to(
        device
    )


def _shape_for(
    ndim: int, accuracy: int = 4, *, core: str | CoreFamily = "any"
) -> tuple[int, ...]:
    return all_zones_shape(ndim, accuracy, core=core)


def _build_problem(
    prop: str,
    ndim: int,
    device: str,
    *,
    nt: int = 4,
    n_shots: int = 2,
    accuracy: int = 4,
    pml_width: int | list[int] = 2,
    boundary: str | list[str] | None = None,
    mpml_fraction: float | None = None,
    batched_mask: tuple[bool, ...] | None = None,
    dt: float = 0.0005,
    grid_spacing: float = 10.0,
    seed: int = 1000,
) -> tuple[list[torch.Tensor], dict[str, Any], list[torch.Tensor]]:
    """Build random float64 models, sources, and kwargs for any propagator."""
    pos_models, kw_models, kw = build_propagator_problem(
        prop,
        ndim,
        device,
        nt=nt,
        n_shots=n_shots,
        accuracy=accuracy,
        pml_width=pml_width,
        boundary=boundary,
        mpml_fraction=mpml_fraction,
        batched_mask=batched_mask,
        seed=seed,
    )
    src_key = next(k for k in kw if k.startswith("source_amplitudes"))
    src = kw[src_key]
    kw["_kw_models"] = kw_models
    kw["_grid_spacing"] = grid_spacing
    kw["_dt"] = dt
    kw["_src"] = src
    return pos_models, kw, [*pos_models, *kw_models.values(), src]


def _run_compiled_vs_eager(
    prop: str,
    ndim: int,
    device: str,
    *,
    nt: int = 4,
    accuracy: int = 4,
    pml_width: int | list[int] = 2,
    boundary: str | list[str] | None = None,
    mpml_fraction: float | None = None,
    batched_mask: tuple[bool, ...] | None = None,
    compiled_extra: dict[str, Any] | None = None,
    both_extra: dict[str, Any] | None = None,
    dt: float = 0.0005,
    tol: float = 1e-11,
    check_model_grads: bool = True,
    check_compression_accuracy: bool = False,
    seed_initial_wavefield: bool = True,
    use_backward: bool = False,
    seed: int = 1000,
    label: str = "",
) -> None:
    """Assert compiled forward + all input gradients match eager float64 oracle.

    ``seed_initial_wavefield=True`` (the default for short ``nt=3, 4`` sweeps)
    populates the primary initial wavefield across the entire padded domain so
    that every interior cell, PML slab, M-PML corner, and boundary guard-ring
    carries O(1) wavefields and gradients even within 3-4 time steps; do not
    flip it to ``False`` without increasing ``nt`` enough to reach every corner.
    """
    pos0, raw_kw, _ = _build_problem(
        prop,
        ndim,
        device,
        nt=nt,
        accuracy=accuracy,
        pml_width=pml_width,
        boundary=boundary,
        mpml_fraction=mpml_fraction,
        batched_mask=batched_mask,
        dt=dt,
        seed=seed,
    )
    kw_models0: dict[str, torch.Tensor] = raw_kw.pop("_kw_models")
    gs = raw_kw.pop("_grid_spacing")
    dt_val = raw_kw.pop("_dt")
    src0: torch.Tensor = raw_kw.pop("_src")
    src_key = next(k for k in raw_kw if k.startswith("source_amplitudes"))

    init_wf_name: str | None = None
    init_wf0: torch.Tensor | None = None
    if seed_initial_wavefield:
        spec = get_propagator_spec(prop)
        wf_names = spec.wavefield_names(ndim)
        init_wf_name = wf_names[0]
        pw_list = (
            [pml_width] * (2 * ndim) if isinstance(pml_width, int) else list(pml_width)
        )
        m_spatial = pos0[0].shape[-ndim:]
        padded_shape = tuple(
            s + pw_list[2 * d] + pw_list[2 * d + 1] for d, s in enumerate(m_spatial)
        )
        g_wf = torch.Generator(device="cpu").manual_seed(seed + 333)
        init_wf0 = (
            0.1
            * torch.randn(
                (src0.shape[0], *padded_shape), generator=g_wf, dtype=torch.float64
            )
        ).to(device)

    fn = getattr(deepwave, prop)
    results: dict[str, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
    weights: list[torch.Tensor] | None = None

    for bk in ("compiled", "eager"):
        pos = [m.clone().requires_grad_(True) for m in pos0]
        kwm = {k: v.clone().requires_grad_(True) for k, v in kw_models0.items()}
        src = src0.clone().requires_grad_(True)
        call_kw = dict(raw_kw)
        call_kw.update(kwm)
        call_kw[src_key] = src
        if init_wf_name is not None and init_wf0 is not None:
            call_kw[init_wf_name] = init_wf0.clone()
            call_kw["origin"] = [0] * ndim
        if both_extra:
            call_kw.update(both_extra)
        if bk == "compiled" and compiled_extra:
            call_kw.update(compiled_extra)
        call_kw["backend"] = bk

        out = fn(*pos, gs, dt_val, **call_kw)
        out_tensors = [t for t in output_tensors(out) if t.numel() > 0]
        if weights is None:
            gw = torch.Generator(device="cpu").manual_seed(seed + 777)
            weights = [
                torch.randn(t.shape, generator=gw, dtype=torch.float64).to(device)
                for t in out_tensors
            ]
        loss = sum((t * w).sum() for t, w in zip(out_tensors, weights, strict=True))
        targets = [*pos, *kwm.values(), src]
        if use_backward:
            loss.backward()
            grad_list = [
                t.grad.detach().clone() if t.grad is not None else torch.zeros_like(t)
                for t in targets
            ]
        else:
            grads = torch.autograd.grad(loss, targets, allow_unused=True)
            grad_list = [
                g.detach() if g is not None else torch.zeros_like(t)
                for g, t in zip(grads, targets, strict=True)
            ]
        results[bk] = ([t.detach() for t in out_tensors], grad_list)

    c_outs, c_grads = results["compiled"]
    e_outs, e_grads = results["eager"]
    for i, (co, eo) in enumerate(zip(c_outs, e_outs, strict=True)):
        assert_strict_parity(co, eo, rtol=tol, label=f"{label} fwd[{i}]")
    if check_model_grads:
        for i, (cg, eg) in enumerate(zip(c_grads, e_grads, strict=True)):
            assert_strict_parity(cg, eg, rtol=tol, label=f"{label} grad[{i}]")
    else:
        # Always verify exact source gradient even when step_ratio > 1 or compression.
        assert_strict_parity(
            c_grads[-1], e_grads[-1], rtol=tol, label=f"{label} grad_src"
        )
        for idx, (cg, eg) in enumerate(zip(c_grads[:-1], e_grads[:-1], strict=True)):
            assert torch.isfinite(cg).all()
            if check_compression_accuracy and float(eg.abs().max().item()) > 0.0:
                cos = float(
                    torch.nn.functional.cosine_similarity(
                        cg.reshape(-1), eg.reshape(-1), dim=0
                    ).item()
                )
                rel = float((cg - eg).norm().item() / eg.norm().item())
                assert cos > 0.99, (
                    f"{label} compressed grad[{idx}]: cos={cos:.5f}, rel={rel:.3e}"
                )
                assert rel < 0.05, (
                    f"{label} compressed grad[{idx}]: cos={cos:.5f}, rel={rel:.3e}"
                )


# ---------------------------------------------------------------------------
# 1. All 10 propagators x all supported dims (1D/2D/3D) x CPU/CUDA x odd/even nt
# ---------------------------------------------------------------------------


_PROP_DIM_CASES = [
    (prop, ndim) for prop in _ALL_PROPS for ndim in deepwave.spec(prop).ndims
]


@pytest.mark.parametrize(("prop", "ndim"), _PROP_DIM_CASES)
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("nt", [3, 4])
def test_all_propagators_all_dims_parity(
    prop: str, ndim: int, device: str, nt: int
) -> None:
    """Every propagator x supported dim x odd/even nt matches eager to 1e-11."""
    _run_compiled_vs_eager(
        prop,
        ndim,
        device,
        nt=nt,
        accuracy=4,
        label=f"{prop}/{ndim}D/{device}/nt={nt}",
    )


# ---------------------------------------------------------------------------
# 2. All 10 propagators x all accuracies {2, 4, 6, 8} (+ 3-D acc=2,6,8)
# ---------------------------------------------------------------------------


def _assert_compact_slabs_active(
    prop: str, ndim: int, accuracy: int, pml_width: int = 2
) -> None:
    spec = get_propagator_spec(prop)
    shape = _shape_for(ndim, accuracy, core=spec.core)
    pad = accuracy // 2
    fd_sum = (2 * pad - 1) if spec.staggered else (2 * pad)
    full_shape = tuple(s + 2 * pml_width + fd_sum for s in shape)
    layout = plan_pml_slabs(spec, ndim, full_shape, accuracy, [pml_width] * (2 * ndim))
    assert layout is not None, f"{prop}/{ndim}D/acc={accuracy}: compact slabs inactive"
    assert all(s > 0 for s in layout.shift[3 - ndim :]), (
        f"{prop}/{ndim}D/acc={accuracy}: zero slab shift {layout.shift}"
    )


@pytest.mark.parametrize("prop", _ALL_PROPS)
@pytest.mark.parametrize("accuracy", [2, 6, 8])
@pytest.mark.parametrize("device", _DEVICES)
def test_all_propagators_all_accuracies_2d(
    prop: str, accuracy: int, device: str
) -> None:
    """Every propagator matches eager at accuracies 2, 6, and 8 on CPU & CUDA.

    Uses ``pml_width = 2 * (accuracy // 2) + 1`` (3/7/9 for acc=2/6/8) so that
    true pure PML-interior cells (outside both outer boundary halos and the
    inner PML/interior stencil-overlap strip) coexist with compact PML slabs.
    Do not shrink ``pml_width`` below ``2 * (accuracy // 2) + 1``.
    """
    pw = 2 * (accuracy // 2) + 1
    _assert_compact_slabs_active(prop, 2, accuracy, pml_width=pw)
    _run_compiled_vs_eager(
        prop,
        2,
        device,
        nt=3,
        accuracy=accuracy,
        pml_width=pw,
        label=f"{prop}/2D/{device}/acc={accuracy}",
    )


@pytest.mark.parametrize("prop", ["scalar", "acoustic", "elastic", "viscoelastic"])
@pytest.mark.parametrize("accuracy", [2, 6, 8])
@pytest.mark.parametrize("device", _DEVICES)
def test_3d_all_accuracies_all_cores(prop: str, accuracy: int, device: str) -> None:
    """3-D accuracies 2, 6, 8 (including 6-slab split double kernels) match eager.

    Uses ``pml_width = 2 * (accuracy // 2) + 1`` so pure PML-interior cells and
    compact 6-slab PML kernels are exercised simultaneously (do not shrink).
    """
    pw = 2 * (accuracy // 2) + 1
    _assert_compact_slabs_active(prop, 3, accuracy, pml_width=pw)
    _run_compiled_vs_eager(
        prop,
        3,
        device,
        nt=3,
        accuracy=accuracy,
        pml_width=pw,
        label=f"{prop}/3D/{device}/acc={accuracy}",
    )


# ---------------------------------------------------------------------------
# 3. All 10 propagators x boundary conditions (free, rigid, periodic, mixed)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prop", _ALL_PROPS)
@pytest.mark.parametrize("device", _DEVICES)
def test_all_propagators_boundary_conditions(
    prop: str,
    device: str,
) -> None:
    """Every propagator matches eager under all supported non-PML & mixed BCs."""
    bc, pw = _supported_mixed_bc(prop, 2)
    _run_compiled_vs_eager(
        prop,
        2,
        device,
        nt=4,
        accuracy=4,
        boundary=bc,
        pml_width=pw,
        label=f"{prop}/2D/{device}/bc={bc}",
    )
    # Also test all-rigid (0 PML on every face) at accuracy=2 across every propagator!
    _run_compiled_vs_eager(
        prop,
        2,
        device,
        nt=3,
        accuracy=2,
        boundary=["rigid", "rigid", "rigid", "rigid"],
        pml_width=[0, 0, 0, 0],
        label=f"{prop}/2D/{device}/bc=all_rigid_acc2",
    )


@pytest.mark.parametrize("prop", ["scalar", "acoustic", "elastic"])
@pytest.mark.parametrize("ndim", [1, 3])
@pytest.mark.parametrize("device", _DEVICES)
def test_all_cores_1d_and_3d_mixed_boundaries(
    prop: str, ndim: int, device: str
) -> None:
    """All three kinematic cores match eager on 1-D & 3-D mixed boundaries."""
    bc, pw = _supported_mixed_bc(prop, ndim)
    _run_compiled_vs_eager(
        prop,
        ndim,
        device,
        nt=3,
        accuracy=4,
        boundary=bc,
        pml_width=pw,
        label=f"{prop}/{ndim}D/{device}/bc={bc}",
    )


# ---------------------------------------------------------------------------
# 4. All 5 M-PML propagators x M-PML + asymmetric PML widths (2D & 3D)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prop", _MPML_PROPS)
@pytest.mark.parametrize("device", _DEVICES)
def test_all_mpml_propagators_asymmetric(prop: str, device: str) -> None:
    """All 5 M-PML propagators match eager with M-PML + asymmetric widths."""
    _run_compiled_vs_eager(
        prop,
        2,
        device,
        nt=4,
        accuracy=4,
        boundary=["rigid", "pml", "pml", "pml"],
        pml_width=[0, 3, 2, 1],
        mpml_fraction=0.15,
        label=f"{prop}/2D/{device}/mpml",
    )


@pytest.mark.parametrize(
    "prop", ["acoustic_vti", "elastic", "elastic_vti", "viscoelastic"]
)
@pytest.mark.parametrize("device", _DEVICES)
def test_3d_mpml_asymmetric(prop: str, device: str) -> None:
    """3-D M-PML with asymmetric widths matches eager on CPU & CUDA."""
    _run_compiled_vs_eager(
        prop,
        3,
        device,
        nt=3,
        accuracy=4,
        boundary=["rigid", "pml", "pml", "pml", "rigid", "pml"],
        pml_width=[0, 2, 2, 1, 0, 2],
        mpml_fraction=0.15,
        label=f"{prop}/3D/{device}/mpml",
    )


# ---------------------------------------------------------------------------
# 5. All 10 propagators x storage modes, compression, step_ratio & mgsi
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prop", _ALL_PROPS)
@pytest.mark.parametrize("storage_mode", ["cpu", "disk"])
@pytest.mark.parametrize("device", _DEVICES)
def test_all_propagators_cpu_and_disk_storage(
    prop: str, storage_mode: str, device: str, tmp_path: Path
) -> None:
    """All 10 propagators match eager exactly under CPU and disk storage."""
    extra: dict[str, Any] = {"storage_mode": storage_mode}
    if storage_mode == "disk":
        extra["storage_path"] = str(tmp_path)
    _run_compiled_vs_eager(
        prop,
        2,
        device,
        nt=4,
        accuracy=4,
        compiled_extra=extra,
        label=f"{prop}/2D/{device}/storage={storage_mode}",
    )


@pytest.mark.parametrize("prop", _ALL_PROPS)
@pytest.mark.parametrize("storage_mode", ["device", "cpu"])
@pytest.mark.parametrize("device", _DEVICES)
def test_all_propagators_storage_compression(
    prop: str, storage_mode: str, device: str
) -> None:
    """All 10 propagators match forward/src-grad & compressed grads >0.99 cos."""
    _run_compiled_vs_eager(
        prop,
        2,
        device,
        nt=4,
        accuracy=4,
        compiled_extra={"storage_mode": storage_mode, "storage_compression": True},
        check_model_grads=False,
        check_compression_accuracy=True,
        label=f"{prop}/2D/{device}/comp={storage_mode}",
    )


@pytest.mark.parametrize("prop", _ALL_PROPS)
@pytest.mark.parametrize("device", _DEVICES)
def test_all_propagators_step_ratio_and_mgsi(prop: str, device: str) -> None:
    """All 10 propagators match eager forward & source grad at step_ratio>1, mgsi=2."""
    # Large dt forces CFL step_ratio >= 2 across every propagator.
    _run_compiled_vs_eager(
        prop,
        2,
        device,
        nt=4,
        accuracy=4,
        dt=0.004,
        compiled_extra={"model_gradient_sampling_interval": 2},
        check_model_grads=False,
        label=f"{prop}/2D/{device}/sr>1,mgsi=2",
    )


# ---------------------------------------------------------------------------
# 6. All 10 propagators x checkpoint_segments, continuation, mixed batching
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prop", _ALL_PROPS)
@pytest.mark.parametrize("device", _DEVICES)
def test_all_propagators_checkpoint_segments_and_mixed_batching(
    prop: str, device: str
) -> None:
    """All 10 propagators match eager with checkpoint_segments=2 & mixed batching.

    Uses ``nt=12`` (split at step 6) so waves launched from zero initial
    wavefields reach the PML strips and populate non-zero ``auxiliary_state``
    across the checkpoint boundary (do not shrink ``nt`` below 12).
    """
    _run_compiled_vs_eager(
        prop,
        2,
        device,
        nt=12,
        accuracy=4,
        batched_mask=(True, False, True, False, True, False),
        both_extra={"checkpoint_segments": 2},
        seed_initial_wavefield=False,
        use_backward=True,
        label=f"{prop}/2D/{device}/ckpt=2+mixed_batch",
    )


@pytest.mark.parametrize("prop", _ALL_PROPS)
@pytest.mark.parametrize("device", _DEVICES)
def test_all_propagators_state_continuation_matches_monolithic(
    prop: str, device: str
) -> None:
    """Two-stage initial_state continuation matches monolithic fwd + grads.

    Uses ``nt=12`` split as ``6 + 6`` so that waves from the interior source
    reach the PML strips before the continuation boundary and ``out1`` carries
    strictly non-zero ``auxiliary_state`` tensors into stage 2 (do not shrink).
    """
    pos0, raw_kw, _ = _build_problem(prop, 2, device, nt=12, accuracy=4, seed=2020)
    kw_models0: dict[str, torch.Tensor] = raw_kw.pop("_kw_models")
    gs = raw_kw.pop("_grid_spacing")
    dt_val = raw_kw.pop("_dt")
    src0: torch.Tensor = raw_kw.pop("_src")
    src_key = next(k for k in raw_kw if k.startswith("source_amplitudes"))
    raw_kw.pop(src_key)
    rec_keys = [k for k in raw_kw if "receiver_locations" in k]
    fn = getattr(deepwave, prop)

    # Monolithic run (nt=12)
    pos_m = [m.clone().requires_grad_(True) for m in pos0]
    kwm_m = {k: v.clone().requires_grad_(True) for k, v in kw_models0.items()}
    src_m = src0.clone().requires_grad_(True)
    out_m = fn(*pos_m, gs, dt_val, **raw_kw, **kwm_m, **{src_key: src_m})
    rec_m = [getattr(out_m, k.replace("locations", "amplitudes")) for k in rec_keys]
    gw = torch.Generator(device="cpu").manual_seed(2025)
    ws = [
        torch.randn(r.shape, generator=gw, dtype=torch.float64).to(device)
        for r in rec_m
    ]
    loss_m = sum((r * w).sum() for r, w in zip(rec_m, ws, strict=True))
    grads_m = torch.autograd.grad(loss_m, [*pos_m, *kwm_m.values(), src_m])

    # Split run (nt=6 then nt=6 via initial_state=out1)
    pos_s = [m.clone().requires_grad_(True) for m in pos0]
    kwm_s = {k: v.clone().requires_grad_(True) for k, v in kw_models0.items()}
    src_s = src0.clone().requires_grad_(True)
    out1 = fn(*pos_s, gs, dt_val, **raw_kw, **kwm_s, **{src_key: src_s[..., :6]})
    # Non-vacuity guard: auxiliary_state at the split boundary must be active.
    assert any(
        t.abs().max().item() > 0.0
        for t in out1.auxiliary_state.values()
        if t.numel() > 0
    ), f"{prop}/{device}: vacuous all-zero auxiliary_state at split boundary"
    out2 = fn(
        *pos_s,
        gs,
        dt_val,
        **raw_kw,
        **kwm_s,
        **{src_key: src_s[..., 6:]},
        initial_state=out1,
    )
    rec_s = [
        torch.cat(
            [
                getattr(out1, k.replace("locations", "amplitudes")),
                getattr(out2, k.replace("locations", "amplitudes")),
            ],
            dim=-1,
        )
        for k in rec_keys
    ]
    loss_s = sum((r * w).sum() for r, w in zip(rec_s, ws, strict=True))
    grads_s = torch.autograd.grad(loss_s, [*pos_s, *kwm_s.values(), src_s])

    for i, (a, b) in enumerate(zip(rec_s, rec_m, strict=True)):
        assert_strict_parity(a, b, label=f"{prop}/{device} cont rec[{i}]")
    for i, (a, b) in enumerate(zip(grads_s, grads_m, strict=True)):
        assert_strict_parity(a, b, label=f"{prop}/{device} cont grad[{i}]")


# ---------------------------------------------------------------------------
# 7. Forward-mode AD (torch.func.jvp) & 2nd-order HVP with BCs and M-PML
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prop", ["scalar", "acoustic", "elastic"])
@pytest.mark.parametrize("device", _DEVICES)
def test_jvp_and_hvp_with_boundaries_and_mpml(prop: str, device: str) -> None:
    """Compiled JVP and create_graph=True HVP match eager with BCs (and M-PML).

    Seeds a non-zero initial wavefield across the entire padded domain, places
    the source and receiver adjacent to the non-PML reflecting boundary, runs
    ``nt=8``, keeps boundary-ring model tangents non-zero (safe because
    ``max_vel`` is pinned), and explicitly verifies that the boundary/M-PML
    response differs from an all-PML reference so this check can never pass
    vacuously. Do not shrink ``nt`` or remove the initial wavefield.
    """
    mpml = 0.15 if prop == "elastic" else None
    bc, pw = _supported_mixed_bc(prop, 2)
    pos0, raw_kw, _ = _build_problem(
        prop,
        2,
        device,
        nt=8,
        accuracy=4,
        boundary=bc,
        pml_width=pw,
        mpml_fraction=mpml,
        seed=3030,
    )
    raw_kw.pop("_kw_models")
    gs = raw_kw.pop("_grid_spacing")
    dt_val = raw_kw.pop("_dt")
    src0: torch.Tensor = raw_kw.pop("_src")
    src_key = next(k for k in raw_kw if k.startswith("source_amplitudes"))
    sl_key = next(k for k in raw_kw if k.startswith("source_locations"))
    rl_key = next(k for k in raw_kw if k.startswith("receiver_locations"))
    raw_kw.pop(src_key)
    rec_attr = "receiver_amplitudes" if prop == "scalar" else "receiver_amplitudes_p"
    fn = getattr(deepwave, prop)

    # Place source and receiver 1 cell from the reflecting top boundary so
    # direct reflections and M-PML coupling strongly affect receivers + tangents.
    n_shots = src0.shape[0]
    raw_kw[sl_key] = torch.tensor(
        [[[1, 2]] for _ in range(n_shots)], dtype=torch.long, device=device
    )
    raw_kw[rl_key] = torch.tensor(
        [[[1, 3]] for _ in range(n_shots)], dtype=torch.long, device=device
    )

    # Seed the primary initial wavefield across the entire padded domain so
    # every boundary guard ring and M-PML strip carries O(1) wavefields from t=0.
    spec = get_propagator_spec(prop)
    wf_name = spec.wavefield_names(2)[0]
    m_spatial = pos0[0].shape[-2:]
    padded_shape = (
        m_spatial[0] + pw[0] + pw[1],
        m_spatial[1] + pw[2] + pw[3],
    )
    g_wf = torch.Generator(device="cpu").manual_seed(3035)
    init_wf0 = (
        0.1 * torch.randn((n_shots, *padded_shape), generator=g_wf, dtype=torch.float64)
    ).to(device)
    raw_kw[wf_name] = init_wf0
    raw_kw["origin"] = [0, 0]

    # Pin max_vel so PML profiles do not depend on model values (exact JVP contract).
    raw_kw["max_vel"] = 3500.0

    # Non-vacuity check: verify BOTH the reflecting boundaries AND M-PML
    # actually change the output relative to controlled baselines with the
    # exact same initial wavefield, origin, and pml_width.
    bc_ctrl_kw = {**raw_kw, "boundary": ["pml", "pml", "pml", "pml"]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        bc_ctrl_rec = getattr(
            fn(*pos0, gs, dt_val, **bc_ctrl_kw, **{src_key: src0}, backend="eager"),
            rec_attr,
        )
    mpml_ctrl_out = (
        fn(
            *pos0,
            gs,
            dt_val,
            **{**raw_kw, "mpml_fraction": 0.0},
            **{src_key: src0},
            backend="eager",
        )
        if prop == "elastic"
        else None
    )

    # 1) torch.func.jvp parity (keep full non-zero tangents on boundary ring too!)
    g_tan = torch.Generator(device="cpu").manual_seed(3031)
    tangents = tuple(
        (
            torch.randn(t.shape, generator=g_tan, dtype=torch.float64)
            * 1e-3
            * t.cpu().abs().mean()
        ).to(device)
        for t in (*pos0, src0)
    )

    jvp_res: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for bk in ("compiled", "eager"):

        def _f(*xs: torch.Tensor, _bk: str = bk) -> torch.Tensor:
            out = fn(*xs[:-1], gs, dt_val, **raw_kw, **{src_key: xs[-1]}, backend=_bk)
            return getattr(out, rec_attr)

        prim, tang = torch.func.jvp(_f, (*pos0, src0), tangents)
        jvp_res[bk] = (prim.detach(), tang.detach())

    assert float((jvp_res["eager"][0] - bc_ctrl_rec).abs().max().item()) > 0.0, (
        f"{prop}/{device}: vacuous boundary test (identical to flipped BC)"
    )
    if mpml_ctrl_out is not None:
        eager_full = fn(*pos0, gs, dt_val, **raw_kw, **{src_key: src0}, backend="eager")
        mpml_diff = max(
            float(
                (getattr(eager_full, rec_attr) - getattr(mpml_ctrl_out, rec_attr))
                .abs()
                .max()
                .item()
            ),
            float(
                (getattr(eager_full, wf_name) - getattr(mpml_ctrl_out, wf_name))
                .abs()
                .max()
                .item()
            ),
        )
        assert mpml_diff > 0.0, (
            f"{prop}/{device}: vacuous M-PML test (identical to mpml_fraction=0.0)"
        )
    assert_strict_parity(
        jvp_res["compiled"][0], jvp_res["eager"][0], label=f"{prop}/{device} jvp primal"
    )
    assert_strict_parity(
        jvp_res["compiled"][1],
        jvp_res["eager"][1],
        rtol=1e-10,
        label=f"{prop}/{device} jvp tangent",
    )

    # 2) create_graph=True HVP parity (include both receiver and final wavefield)
    g_w = torch.Generator(device="cpu").manual_seed(3032)
    wr = torch.randn(jvp_res["eager"][0].shape, generator=g_w, dtype=torch.float64).to(
        device
    )
    hvp_res: dict[str, list[torch.Tensor]] = {}
    for bk in ("compiled", "eager"):
        xs = [t.clone().requires_grad_(True) for t in (*pos0, src0)]
        out = fn(*xs[:-1], gs, dt_val, **raw_kw, **{src_key: xs[-1]}, backend=bk)
        loss = (getattr(out, rec_attr).pow(2) * wr).sum() + getattr(out, wf_name).pow(
            2
        ).sum() * 1e-4
        g1 = torch.autograd.grad(loss, xs, create_graph=True)
        g_v = torch.Generator(device="cpu").manual_seed(3033)
        s = sum(
            (
                gi
                * torch.randn(gi.shape, generator=g_v, dtype=torch.float64).to(device)
            ).sum()
            for gi in g1
        )
        g2 = torch.autograd.grad(s, xs)
        hvp_res[bk] = [t.detach() for t in g2]

    for i, (a, b) in enumerate(zip(hvp_res["compiled"], hvp_res["eager"], strict=True)):
        assert_strict_parity(a, b, rtol=1e-10, label=f"{prop}/{device} HVP[{i}]")


# ---------------------------------------------------------------------------
# 8. Native compiled vmap, torch.func.grad, vmap(grad), grad(vmap), vjp, jacrev
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prop", _ALL_PROPS)
@pytest.mark.parametrize("device", _DEVICES)
def test_native_vmap_and_vmap_grad_parity(prop: str, device: str) -> None:
    """All 10 propagators match eager under compiled vmap, grad, and vmap(grad)."""
    pos0, raw_kw, _ = _build_problem(
        prop, 2, device, nt=4, accuracy=4, n_shots=2, seed=4040
    )
    kw_models0: dict[str, torch.Tensor] = raw_kw.pop("_kw_models")
    gs = raw_kw.pop("_grid_spacing")
    dt_val = raw_kw.pop("_dt")
    src0: torch.Tensor = raw_kw.pop("_src")
    src_key = next(k for k in raw_kw if k.startswith("source_amplitudes"))
    raw_kw.pop(src_key)
    rec_keys = [k for k in raw_kw if "receiver_locations" in k]
    rec_attr = rec_keys[-1].replace("locations", "amplitudes")
    raw_kw["max_vel"] = 3500.0
    fn = getattr(deepwave, prop)

    b_size = 3
    m0_batch = torch.stack([pos0[0] * (1.0 + 0.01 * b) for b in range(b_size)])
    src_batch = torch.stack([src0 * (1.0 + 0.25 * b) for b in range(b_size)])

    def run(m0: torch.Tensor, sa: torch.Tensor, bk: str) -> torch.Tensor:
        out = fn(
            m0,
            *pos0[1:],
            gs,
            dt_val,
            **raw_kw,
            **kw_models0,
            **{src_key: sa},
            backend=bk,
        )
        return getattr(out, rec_attr)

    # 1. Multi-shot (n_shots=2) vmap over batched model + batched source
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=r".*minimum non-zero velocity.*", category=UserWarning
        )
        out_vc = torch.func.vmap(lambda m, s: run(m, s, "compiled"))(
            m0_batch, src_batch
        )
        out_ref = torch.stack(
            [run(m0_batch[b], src_batch[b], "eager") for b in range(b_size)]
        )
        assert_strict_parity(out_vc, out_ref, label=f"{prop}/{device} vmap(S=2)")

        # 2. vmap(grad) over batched model + batched source (multi-shot!)
        gm_c, gs_c = torch.func.vmap(
            torch.func.grad(
                lambda m, s: run(m, s, "compiled").pow(2).sum(), argnums=(0, 1)
            )
        )(m0_batch, src_batch)
        gm_ref = torch.stack(
            [
                torch.func.grad(
                    lambda m, _s=src_batch[b]: run(m, _s, "eager").pow(2).sum()
                )(m0_batch[b])
                for b in range(b_size)
            ]
        )
        gs_ref = torch.stack(
            [
                torch.func.grad(
                    lambda s, _m=m0_batch[b]: run(_m, s, "eager").pow(2).sum()
                )(src_batch[b])
                for b in range(b_size)
            ]
        )
        assert_strict_parity(
            gm_c, gm_ref, rtol=1e-10, label=f"{prop}/{device} vmap(grad) m0"
        )
        assert_strict_parity(
            gs_c, gs_ref, rtol=1e-10, label=f"{prop}/{device} vmap(grad) src"
        )

        # 3. vmap(grad) with SHARED model + batched source (per-vmap-element grad!)
        sm_c, ss_c = torch.func.vmap(
            torch.func.grad(
                lambda m, s: run(m, s, "compiled").pow(2).sum(), argnums=(0, 1)
            ),
            in_dims=(None, 0),
        )(pos0[0], src_batch)
        sm_ref = torch.stack(
            [
                torch.func.grad(
                    lambda m, _s=src_batch[b]: run(m, _s, "eager").pow(2).sum()
                )(pos0[0])
                for b in range(b_size)
            ]
        )
        assert_strict_parity(
            sm_c, sm_ref, rtol=1e-10, label=f"{prop}/{device} shared-m vmap(grad)"
        )
        assert_strict_parity(
            ss_c,
            torch.stack(
                [
                    torch.func.grad(lambda s: run(pos0[0], s, "eager").pow(2).sum())(
                        src_batch[b]
                    )
                    for b in range(b_size)
                ]
            ),
            rtol=1e-10,
            label=f"{prop}/{device} shared-m vmap(grad) src",
        )


@pytest.mark.parametrize("device", _DEVICES)
def test_native_vmap_edge_cases_multimech_wavefields_empty_and_2nd_order_guard(
    device: str,
) -> None:
    """Test GSLS L=2 vmap(grad), vmapped wavefields, B=0, vjp, and 2nd-order guard."""
    # 1. Multi-mechanism (q_n_mechanisms=2) viscoacoustic & viscoelastic vmap(grad)
    for prop in ("viscoacoustic", "viscoelastic"):
        pos0, raw_kw, _ = _build_problem(
            prop, 2, device, nt=4, accuracy=4, n_shots=2, seed=4100
        )
        raw_kw.pop("_kw_models")
        gs = raw_kw.pop("_grid_spacing")
        dt_val = raw_kw.pop("_dt")
        raw_kw.pop("_src")
        raw_kw["max_vel"] = 3500.0
        raw_kw["q_freq"] = None
        raw_kw["q_n_mechanisms"] = 2
        raw_kw["q_band"] = (5.0, 25.0)
        fn = getattr(deepwave, prop)
        # vmap over Q parameter (index 2 for viscoacoustic, index 3 for viscoelastic)
        q_idx = 2 if prop == "viscoacoustic" else 3
        q_batch = torch.stack([pos0[q_idx] * (1.0 + 0.1 * b) for b in range(2)])

        def _run_q(
            q_t: torch.Tensor,
            bk: str,
            _fn: Any = fn,
            _pos: list[torch.Tensor] = pos0,
            _gs: Any = gs,
            _dt: float = dt_val,
            _kw: dict[str, Any] = raw_kw,
            _qi: int = q_idx,
        ) -> torch.Tensor:
            ms = list(_pos)
            ms[_qi] = q_t
            res = _fn(*ms, _gs, _dt, **_kw, backend=bk)
            return primary_receiver(res)

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r".*minimum non-zero velocity.*",
                category=UserWarning,
            )
            gq_c = torch.func.vmap(
                torch.func.grad(lambda q_t: _run_q(q_t, "compiled").pow(2).sum())
            )(q_batch)
        gq_e = torch.stack(
            [
                torch.func.grad(lambda q_t: _run_q(q_t, "eager").pow(2).sum())(
                    q_batch[b]
                )
                for b in range(2)
            ]
        )
        assert gq_e.abs().max().item() > 0.0, f"{prop}: vacuous L=2 Q gradient"
        assert_strict_parity(
            gq_c, gq_e, rtol=1e-10, label=f"{prop}/L=2/{device} vmap(grad) Q"
        )

    # 2. Vmapped initial wavefield + B=0 empty batch + vjp + jacrev on scalar
    pos0, raw_kw, _ = _build_problem("scalar", 2, device, nt=4, accuracy=4, seed=4101)
    raw_kw.pop("_kw_models")
    gs = raw_kw.pop("_grid_spacing")
    dt_val = raw_kw.pop("_dt")
    raw_kw.pop("_src")
    raw_kw["max_vel"] = 3500.0
    v0 = pos0[0]
    n_shots_wf = raw_kw["source_amplitudes"].shape[0]
    pw_raw = raw_kw["pml_width"]
    pw = [pw_raw] * 4 if isinstance(pw_raw, int) else list(pw_raw)
    wf_shape = (n_shots_wf, v0.shape[0] + pw[0] + pw[1], v0.shape[1] + pw[2] + pw[3])
    g_wf = torch.Generator(device="cpu").manual_seed(4102)
    wf_batch = (
        torch.randn((3, *wf_shape), generator=g_wf, dtype=torch.float64) * 1e-2
    ).to(device)

    def _run_wf(wf: torch.Tensor, bk: str) -> torch.Tensor:
        return deepwave.scalar(
            v0, gs, dt_val, **raw_kw, wavefield_0=wf, origin=[0, 0], backend=bk
        ).receiver_amplitudes

    gw_c = torch.func.vmap(
        torch.func.grad(lambda wf: _run_wf(wf, "compiled").pow(2).sum())
    )(wf_batch)
    gw_e = torch.stack(
        [
            torch.func.grad(lambda wf: _run_wf(wf, "eager").pow(2).sum())(wf_batch[b])
            for b in range(3)
        ]
    )
    assert_strict_parity(
        gw_c, gw_e, rtol=1e-10, label=f"scalar/{device} vmap(grad) wf0"
    )

    # B=0 empty batch
    empty_v = v0.unsqueeze(0)[:0]

    def _scalar_rec(v_i: torch.Tensor, bk: str) -> torch.Tensor:
        return deepwave.scalar(
            v_i, gs, dt_val, **raw_kw, backend=bk
        ).receiver_amplitudes

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=r".*minimum non-zero velocity.*", category=UserWarning
        )
        out_empty = torch.func.vmap(lambda v_i: _scalar_rec(v_i, "compiled"))(empty_v)
    assert out_empty.shape[0] == 0

    # torch.func.vjp on compiled backend
    prim, vjp_fn = torch.func.vjp(lambda v_i: _scalar_rec(v_i, "compiled"), v0)
    prim_e, vjp_e = torch.func.vjp(lambda v_i: _scalar_rec(v_i, "eager"), v0)
    cotan = torch.ones_like(prim)
    assert_strict_parity(prim, prim_e, label=f"scalar/{device} vjp primal")
    assert_strict_parity(
        vjp_fn(cotan)[0], vjp_e(cotan)[0], rtol=1e-10, label=f"scalar/{device} vjp"
    )

    # 3. Genuine 2nd-order grad(grad) on non-HVP propagator still raises cleanly
    pos_b, kw_b, _ = _build_problem(
        "scalar_born", 2, device, nt=3, accuracy=2, seed=4103
    )
    kw_m_b = kw_b.pop("_kw_models")
    gs_b = kw_b.pop("_grid_spacing")
    dt_b = kw_b.pop("_dt")
    kw_b.pop("_src")
    with pytest.raises(deepwave.DeepwaveRuntimeError, match="Second-order"):
        torch.func.grad(
            lambda v_i: torch.func.grad(
                lambda w_i: (
                    deepwave.scalar_born(
                        w_i, gs_b, dt_b, **kw_b, **kw_m_b, backend="compiled"
                    )
                    .sc_receiver_amplitudes.pow(2)
                    .sum()
                )
            )(v_i).sum()
        )(pos_b[0])


# ---------------------------------------------------------------------------
# 9. torch.compile(fullgraph=True) oracle (all 10 propagators + ops + guards)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prop", _ALL_PROPS)
@pytest.mark.parametrize("device", _DEVICES)
def test_torch_compile_fullgraph_all_propagators(prop: str, device: str) -> None:
    """Every compiled propagator runs under ``torch.compile(fullgraph=True)``.

    Verifies exact forward and reverse-mode gradient parity against eager
    autograd in float64 with zero graph breaks.
    """
    pos0, raw_kw, _ = _build_problem(
        prop, 2, device, nt=4, accuracy=4, n_shots=2, seed=5000
    )
    kw_models = raw_kw.pop("_kw_models")
    gs = raw_kw.pop("_grid_spacing")
    dt_val = raw_kw.pop("_dt")
    raw_kw.pop("_src")
    raw_kw["max_vel"] = 3500.0
    fn = getattr(deepwave, prop)

    kw_keys = list(kw_models.keys())
    src_keys = [k for k in raw_kw if k.startswith("source_amplitudes")]
    fixed_kw = {k: v for k, v in raw_kw.items() if k not in src_keys}
    base_inputs = (
        list(pos0) + [kw_models[k] for k in kw_keys] + [raw_kw[k] for k in src_keys]
    )
    n_pos = len(pos0)
    n_kwm = len(kw_keys)

    def _run_all(backend: str, *tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
        p_args = tensors[:n_pos]
        km_args = dict(zip(kw_keys, tensors[n_pos : n_pos + n_kwm], strict=True))
        s_args = dict(zip(src_keys, tensors[n_pos + n_kwm :], strict=True))
        out = fn(*p_args, gs, dt_val, **fixed_kw, **km_args, **s_args, backend=backend)
        return tuple(
            out[i] for i in range(len(out)) if isinstance(out[i], torch.Tensor)
        )

    # Run full TorchInductor codegen on one representative of each core family
    # (3 inductor compilations per device) and use aot_eager on the remaining
    # propagators. Both enforce Dynamo fullgraph=True (zero graph breaks) and
    # AOTAutograd custom_op forward/backward tracing with exact float64 parity
    # while trimming redundant C++/Triton compiler overhead.
    inductor_props = {"scalar", "acoustic", "elastic"}
    compile_backend = "inductor" if prop in inductor_props else "aot_eager"
    compiled_fn = torch.compile(
        lambda *ts: _run_all("compiled", *ts),
        fullgraph=True,
        backend=compile_backend,
    )

    in_c = [t.detach().clone().requires_grad_(True) for t in base_inputs]
    in_e = [t.detach().clone().requires_grad_(True) for t in base_inputs]
    out_c = compiled_fn(*in_c)
    out_e = _run_all("eager", *in_e)

    assert len(out_c) == len(out_e)
    weights = [torch.randn(t.shape, dtype=t.dtype, device=t.device) for t in out_e]
    for idx, (t_comp, t_eager) in enumerate(zip(out_c, out_e, strict=True)):
        assert_strict_parity(
            t_comp, t_eager, rtol=1e-10, label=f"{prop}/{device} compile fwd[{idx}]"
        )

    loss_c = sum((t * w).sum() for t, w in zip(out_c, weights, strict=True))
    loss_e = sum((t * w).sum() for t, w in zip(out_e, weights, strict=True))
    assert isinstance(loss_c, torch.Tensor)
    assert isinstance(loss_e, torch.Tensor)
    loss_c.backward()
    loss_e.backward()
    for idx, (t_comp, t_eager) in enumerate(zip(in_c, in_e, strict=True)):
        assert t_comp.grad is not None
        assert t_eager.grad is not None
        assert_strict_parity(
            t_comp.grad,
            t_eager.grad,
            rtol=1e-10,
            label=f"{prop}/{device} compile bwd[{idx}]",
        )


@pytest.mark.parametrize("device", _DEVICES)
def test_torch_compile_fullgraph_ops_and_hvp(device: str) -> None:
    """All 8 differentiable deepwave.ops primitives compile fullgraph & match HVP."""
    g = torch.Generator(device="cpu").manual_seed(5100)
    sh = (2, 12, 14)
    u0 = torch.randn(sh, generator=g, dtype=torch.float64).to(device)
    vy0 = torch.randn(sh, generator=g, dtype=torch.float64).to(device)
    vx0 = torch.randn(sh, generator=g, dtype=torch.float64).to(device)
    syy0 = torch.randn(sh, generator=g, dtype=torch.float64).to(device)
    sxx0 = torch.randn(sh, generator=g, dtype=torch.float64).to(device)
    syx0 = torch.randn(sh, generator=g, dtype=torch.float64).to(device)
    amp0 = torch.randn((2, 3), generator=g, dtype=torch.float64).to(device)
    locs = torch.tensor(
        [[[5, 5], [6, 7], [7, 9]], [[5, 6], [6, 8], [7, 10]]],
        dtype=torch.long,
        device=device,
    )
    pml_s = deepwave.ops.cpml_profiles(
        (12, 14),
        (5.0, 5.0),
        0.0005,
        1500.0,
        pml_width=2,
        accuracy=4,
        pml_freq=25.0,
        grid="scalar",
        dtype=torch.float64,
        device=device,
    )
    pml_h = deepwave.ops.cpml_profiles(
        (12, 14),
        (5.0, 5.0),
        0.0005,
        1500.0,
        pml_width=2,
        accuracy=4,
        pml_freq=25.0,
        grid="staggered_half",
        dtype=torch.float64,
        device=device,
    )
    pml_i = deepwave.ops.cpml_profiles(
        (12, 14),
        (5.0, 5.0),
        0.0005,
        1500.0,
        pml_width=2,
        accuracy=4,
        pml_freq=25.0,
        grid="staggered_int",
        dtype=torch.float64,
        device=device,
    )
    pml_e = deepwave.ops.cpml_profiles(
        (12, 14),
        (5.0, 5.0),
        0.0005,
        1500.0,
        pml_width=2,
        accuracy=4,
        pml_freq=25.0,
        grid="elastic",
        dtype=torch.float64,
        device=device,
    )
    z2 = (
        torch.zeros(sh, dtype=torch.float64, device=device),
        torch.zeros(sh, dtype=torch.float64, device=device),
    )
    z4 = (
        torch.zeros(sh, dtype=torch.float64, device=device),
        torch.zeros(sh, dtype=torch.float64, device=device),
        torch.zeros(sh, dtype=torch.float64, device=device),
        torch.zeros(sh, dtype=torch.float64, device=device),
    )

    def _ops_pipeline(
        u: torch.Tensor,
        vy: torch.Tensor,
        vx: torch.Tensor,
        syy: torch.Tensor,
        sxx: torch.Tensor,
        syx: torch.Tensor,
        amp: torch.Tensor,
        bk: str,
    ) -> torch.Tensor:
        u_bc = deepwave.ops.apply_boundary(
            u, ["free", "pml", "rigid", "pml"], accuracy=4, grid="scalar", backend=bk
        )
        lap, psi_n, zeta_n = deepwave.ops.laplacian_cpml(
            u_bc,
            (5.0, 5.0),
            accuracy=4,
            pml_profiles=pml_s,
            pml_width=2,
            psi=z2,
            zeta=z2,
            backend=bk,
        )
        (gy, gx), psi_g = deepwave.ops.staggered_grad_cpml(
            u_bc,
            (5.0, 5.0),
            accuracy=4,
            pml_profiles=pml_h,
            pml_width=2,
            psi=z2,
            backend=bk,
        )
        div_v, phi_d = deepwave.ops.staggered_div_cpml(
            (vy, vx),
            (5.0, 5.0),
            accuracy=4,
            pml_profiles=pml_i,
            pml_width=2,
            phi=z2,
            backend=bk,
        )
        (dsy, dsx), mem_s = deepwave.ops.stress_divergence_cpml(
            (syy, sxx),
            (syx,),
            (5.0, 5.0),
            accuracy=4,
            pml_profiles=pml_e,
            pml_width=2,
            mem=z4,
            backend=bk,
        )
        (eyy, exx), (eyx,), mem_e = deepwave.ops.symmetric_strain_rate_cpml(
            (vy, vx),
            (5.0, 5.0),
            accuracy=4,
            pml_profiles=pml_e,
            pml_width=2,
            mem=z4,
            backend=bk,
        )
        comb = (
            lap
            + psi_n[0]
            + zeta_n[1]
            + gy
            + gx
            + psi_g[0]
            + div_v
            + phi_d[1]
            + dsy
            + dsx
            + mem_s[0]
            + eyy
            + exx
            + eyx
            + mem_e[1]
        )
        sc = deepwave.ops.scatter_add(comb, amp, locs, scale=0.5, backend=bk)
        return deepwave.ops.gather(sc, locs, scale=1.5, backend=bk)

    compiled_ops = torch.compile(
        lambda *ts: _ops_pipeline(*ts, "compiled"),
        fullgraph=True,
    )
    base_ops = (u0, vy0, vx0, syy0, sxx0, syx0, amp0)
    ins_c = [t.clone().requires_grad_(True) for t in base_ops]
    ins_e = [t.clone().requires_grad_(True) for t in base_ops]

    y_c = compiled_ops(*ins_c)
    y_e = _ops_pipeline(*ins_e, "eager")
    assert_strict_parity(y_c, y_e, rtol=1e-10, label=f"ops/{device} compile fwd")
    loss_ops_c = (y_c**2).sum()
    loss_ops_e = (y_e**2).sum()
    g1_c = torch.autograd.grad(loss_ops_c, tuple(ins_c))
    g1_e = torch.autograd.grad(loss_ops_e, tuple(ins_e))
    for idx, (gc, ge) in enumerate(zip(g1_c, g1_e, strict=True)):
        assert_strict_parity(
            gc, ge, rtol=1e-10, label=f"ops/{device} compile grad1[{idx}]"
        )
    # 2nd-order HVP through compiled custom ops (verifies ops_spatial_bwd autograd)
    # Note: torch.compile(aot_autograd) itself forbids create_graph=True on a
    # compiled forward, so compile the HVP graph via ops directly.
    ins_h_c = [t.clone().requires_grad_(True) for t in base_ops]
    ins_h_e = [t.clone().requires_grad_(True) for t in base_ops]
    tangents_ops = tuple(
        torch.randn(t.shape, generator=g, dtype=torch.float64).to(device)
        for t in base_ops
    )
    g1_h_c = torch.autograd.grad(
        (_ops_pipeline(*ins_h_c, "compiled") ** 2).sum(),
        tuple(ins_h_c),
        create_graph=True,
    )
    g1_h_e = torch.autograd.grad(
        (_ops_pipeline(*ins_h_e, "eager") ** 2).sum(),
        tuple(ins_h_e),
        create_graph=True,
    )
    hvp_c = torch.autograd.grad(
        sum((gc * tv).sum() for gc, tv in zip(g1_h_c, tangents_ops, strict=True)),
        tuple(ins_h_c),
    )
    hvp_e = torch.autograd.grad(
        sum((ge * tv).sum() for ge, tv in zip(g1_h_e, tangents_ops, strict=True)),
        tuple(ins_h_e),
    )
    for idx, (hc, he) in enumerate(zip(hvp_c, hvp_e, strict=True)):
        assert_strict_parity(hc, he, rtol=1e-9, label=f"ops/{device} hvp[{idx}]")


@pytest.mark.parametrize("device", _DEVICES)
def test_torch_compile_fullgraph_nn_scalar_fusion(device: str) -> None:
    """End-to-end neural network + scalar propagator + loss compiles fullgraph."""
    g = torch.Generator(device="cpu").manual_seed(5110)
    net = torch.nn.Sequential(
        torch.nn.Conv2d(1, 4, kernel_size=3, padding=1, dtype=torch.float64),
        torch.nn.Tanh(),
        torch.nn.Conv2d(4, 1, kernel_size=3, padding=1, dtype=torch.float64),
    ).to(device)
    x_feat = torch.randn((1, 1, 14, 16), generator=g, dtype=torch.float64).to(device)
    src = torch.randn((2, 1, 5), generator=g, dtype=torch.float64).to(device)
    sloc = torch.tensor([[[5, 5]], [[5, 9]]], device=device)
    rloc = torch.tensor([[[8, 6], [8, 10]], [[8, 6], [8, 10]]], device=device)

    def _nn_step(x: torch.Tensor, bk: str) -> torch.Tensor:
        v = 1500.0 + 150.0 * torch.sigmoid(net(x)[0, 0])
        out = deepwave.scalar(
            v,
            5.0,
            0.0005,
            source_amplitudes=src,
            source_locations=sloc,
            receiver_locations=rloc,
            pml_width=3,
            pml_freq=25.0,
            max_vel=2000.0,
            backend=bk,
        )
        return out.receiver_amplitudes.pow(2).sum()

    compiled_nn = torch.compile(lambda x: _nn_step(x, "compiled"), fullgraph=True)
    net.zero_grad()
    loss_ref = _nn_step(x_feat, "eager")
    loss_ref.backward()
    grads_ref = [p.grad.clone() for p in net.parameters() if p.grad is not None]
    net.zero_grad()
    loss_cmp = compiled_nn(x_feat)
    loss_cmp.backward()
    grads_cmp = [p.grad.clone() for p in net.parameters() if p.grad is not None]
    assert_strict_parity(
        loss_cmp, loss_ref, rtol=1e-10, label=f"nn+scalar/{device} loss"
    )
    for idx, (gc, ge) in enumerate(zip(grads_cmp, grads_ref, strict=True)):
        assert_strict_parity(
            gc, ge, rtol=1e-10, label=f"nn+scalar/{device} param[{idx}]"
        )


@pytest.mark.parametrize("device", _DEVICES)
def test_torch_compile_fullgraph_location_guards(device: str) -> None:
    """Runtime OOB, duplicate, and staggered location guards fire under fullgraph."""
    g = torch.Generator(device="cpu").manual_seed(5120)
    v_ok = torch.full((12, 14), 1500.0, dtype=torch.float64, device=device)
    rho_ok = torch.full((12, 14), 1000.0, dtype=torch.float64, device=device)
    src_g = torch.randn((1, 2, 4), generator=g, dtype=torch.float64).to(device)

    compiled_guard = torch.compile(
        lambda sl, rl: (
            deepwave.scalar(
                v_ok,
                5.0,
                0.0005,
                source_amplitudes=src_g,
                source_locations=sl,
                receiver_locations=rl,
                pml_width=2,
                pml_freq=25.0,
                max_vel=2000.0,
                backend="compiled",
            ).receiver_amplitudes
        ),
        fullgraph=True,
    )
    sl_valid = torch.tensor([[[4, 4], [4, 6]]], device=device)
    rl_valid = torch.tensor([[[7, 5], [7, 8]]], device=device)
    assert compiled_guard(sl_valid, rl_valid).shape == (1, 2, 4)
    with pytest.raises(deepwave.DeepwaveRuntimeError):
        compiled_guard(torch.tensor([[[4, 4], [12, 6]]], device=device), rl_valid)
    with pytest.raises(deepwave.DeepwaveRuntimeError):
        compiled_guard(torch.tensor([[[4, 4], [4, 4]]], device=device), rl_valid)

    # Staggered velocity location on final axis cell (y = 11 for ny = 12)
    compiled_stagger = torch.compile(
        lambda sl_y: (
            deepwave.acoustic(
                v_ok,
                rho_ok,
                5.0,
                0.0005,
                source_amplitudes_y=src_g[:, :1, :],
                source_locations_y=sl_y,
                receiver_locations_p=rl_valid,
                pml_width=2,
                pml_freq=25.0,
                max_vel=2000.0,
                backend="compiled",
            ).receiver_amplitudes_p
        ),
        fullgraph=True,
    )
    assert compiled_stagger(torch.tensor([[[5, 5]]], device=device)).shape == (1, 2, 4)
    with pytest.raises(deepwave.DeepwaveRuntimeError):
        compiled_stagger(torch.tensor([[[11, 5]]], device=device))


@pytest.mark.parametrize("device", _DEVICES)
def test_torch_compile_fullgraph_storage_modes(device: str) -> None:
    """storage_compression=True and storage_mode='none' compile fullgraph."""
    g = torch.Generator(device="cpu").manual_seed(5130)
    v_ok = torch.full((12, 14), 1500.0, dtype=torch.float64, device=device)
    src_g = torch.randn((1, 2, 4), generator=g, dtype=torch.float64).to(device)
    sl_valid = torch.tensor([[[4, 4], [4, 6]]], device=device)
    rl_valid = torch.tensor([[[7, 5], [7, 8]]], device=device)

    v_comp = v_ok.clone().requires_grad_(True)
    compiled_comp = torch.compile(
        lambda v_t: (
            deepwave.scalar(
                v_t,
                5.0,
                0.0005,
                source_amplitudes=src_g,
                source_locations=sl_valid,
                receiver_locations=rl_valid,
                pml_width=2,
                pml_freq=25.0,
                max_vel=2000.0,
                storage_compression=True,
                backend="compiled",
            ).receiver_amplitudes
        ),
        fullgraph=True,
    )
    out_comp = compiled_comp(v_comp)
    out_comp.pow(2).sum().backward()
    assert v_comp.grad is not None
    assert torch.isfinite(v_comp.grad).all()

    compiled_none = torch.compile(
        lambda v_t: (
            deepwave.scalar(
                v_t,
                5.0,
                0.0005,
                source_amplitudes=src_g,
                source_locations=sl_valid,
                receiver_locations=rl_valid,
                pml_width=2,
                pml_freq=25.0,
                max_vel=2000.0,
                storage_mode="none",
                backend="compiled",
            ).receiver_amplitudes
        ),
        fullgraph=True,
    )
    with torch.no_grad():
        out_none = compiled_none(v_comp)
        assert torch.isfinite(out_none).all()


# ---------------------------------------------------------------------------
# 10. Production fast-path & native branch coverage closure
#     (float32, inference no_grad, Born LSRTM dv-only, M-PML x=0 interior,
#      multi-mechanism/batched GSLS, and 1D/2D/3D float32+float64 ops)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prop", _ALL_PROPS)
@pytest.mark.parametrize("device", _DEVICES)
def test_float32_forward_backward_and_compression_parity(
    prop: str, device: str
) -> None:
    """Every propagator in float32 (2D + 3D + 8-bit compression) matches eager.

    Uses ``nt=8`` in 3-D (do not shrink below 8) so Born scattered receivers
    (which require source -> scatterer -> receiver propagation) are strictly
    non-zero before loss computation.
    """
    for ndim in (2, 3):
        if ndim not in deepwave.spec(prop).ndims:
            continue
        nt_val = 8 if ndim == 3 else 4
        pos0, raw_kw, _ = _build_problem(
            prop, ndim, device, nt=nt_val, accuracy=4, seed=6000 + ndim
        )
        kw_models0: dict[str, torch.Tensor] = raw_kw.pop("_kw_models")
        gs = raw_kw.pop("_grid_spacing")
        dt_val = raw_kw.pop("_dt")
        src0: torch.Tensor = raw_kw.pop("_src")
        src_key = next(k for k in raw_kw if k.startswith("source_amplitudes"))
        fn = getattr(deepwave, prop)

        pos_f32 = [m.to(torch.float32) for m in pos0]
        kwm_f32 = {k: v.to(torch.float32) for k, v in kw_models0.items()}
        src_f32 = src0.to(torch.float32)

        res: dict[str, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
        weights: list[torch.Tensor] | None = None
        for bk in ("compiled", "eager"):
            pos = [m.clone().requires_grad_(True) for m in pos_f32]
            kwm = {k: v.clone().requires_grad_(True) for k, v in kwm_f32.items()}
            src = src_f32.clone().requires_grad_(True)
            call_kw = dict(raw_kw)
            call_kw.update(kwm)
            call_kw[src_key] = src
            call_kw["backend"] = bk
            out = fn(*pos, gs, dt_val, **call_kw)
            assert float(primary_receiver(out).abs().max().item()) > 0.0, (
                f"{prop}/{ndim}D/{device} f32 ({bk}): vacuous zero primary receiver"
            )
            outs = [t for t in out if isinstance(t, torch.Tensor) and t.numel() > 0]
            if weights is None:
                gw = torch.Generator(device="cpu").manual_seed(6099 + ndim)
                weights = [
                    torch.randn(t.shape, generator=gw, dtype=torch.float32).to(device)
                    for t in outs
                ]
            loss = sum((t * w).sum() for t, w in zip(outs, weights, strict=True))
            targets = [*pos, *kwm.values(), src]
            grads = torch.autograd.grad(loss, targets, allow_unused=True)
            glist = [
                g.detach() if g is not None else torch.zeros_like(t)
                for g, t in zip(grads, targets, strict=True)
            ]
            res[bk] = ([t.detach() for t in outs], glist)

        for i, (co, eo) in enumerate(
            zip(res["compiled"][0], res["eager"][0], strict=True)
        ):
            assert_strict_parity(
                co, eo, rtol=1e-4, label=f"{prop}/{ndim}D/{device} f32 fwd[{i}]"
            )
        for i, (cg, eg) in enumerate(
            zip(res["compiled"][1], res["eager"][1], strict=True)
        ):
            assert_strict_parity(
                cg, eg, rtol=5e-4, label=f"{prop}/{ndim}D/{device} f32 bwd[{i}]"
            )

        # Also exercise float32 8-bit storage compression on 2-D
        if ndim == 2:
            pos = [m.clone().requires_grad_(True) for m in pos_f32]
            kwm = {k: v.clone().requires_grad_(True) for k, v in kwm_f32.items()}
            src = src_f32.clone().requires_grad_(True)
            call_kw = dict(raw_kw)
            call_kw.update(kwm)
            call_kw[src_key] = src
            call_kw["storage_compression"] = True
            call_kw["backend"] = "compiled"
            out = fn(*pos, gs, dt_val, **call_kw)
            outs = [t for t in out if isinstance(t, torch.Tensor) and t.numel() > 0]
            assert weights is not None
            loss = sum((t * w).sum() for t, w in zip(outs, weights, strict=True))
            grads = torch.autograd.grad(
                loss, [*pos, *kwm.values(), src], allow_unused=True
            )
            for g in grads:
                if g is not None:
                    assert torch.isfinite(g).all()


@pytest.mark.parametrize(("prop", "ndim"), _PROP_DIM_CASES)
@pytest.mark.parametrize("device", _DEVICES)
def test_forward_only_no_grad_fast_path_parity(
    prop: str, ndim: int, device: str
) -> None:
    """Forward-only inference (no_grad / w_store=null) matches eager to 1e-11."""
    pos0, raw_kw, _ = _build_problem(prop, ndim, device, nt=4, accuracy=4, seed=6100)
    kw_models0: dict[str, torch.Tensor] = raw_kw.pop("_kw_models")
    gs = raw_kw.pop("_grid_spacing")
    dt_val = raw_kw.pop("_dt")
    raw_kw.pop("_src")
    fn = getattr(deepwave, prop)

    with torch.no_grad():
        out_c = fn(*pos0, gs, dt_val, **raw_kw, **kw_models0, backend="compiled")
        out_e = fn(*pos0, gs, dt_val, **raw_kw, **kw_models0, backend="eager")
    tensors_c = [t for t in out_c if isinstance(t, torch.Tensor) and t.numel() > 0]
    tensors_e = [t for t in out_e if isinstance(t, torch.Tensor) and t.numel() > 0]
    for i, (co, eo) in enumerate(zip(tensors_c, tensors_e, strict=True)):
        assert_strict_parity(
            co, eo, rtol=1e-11, label=f"{prop}/{ndim}D/{device} nograd[{i}]"
        )


@pytest.mark.parametrize("prop", ["scalar_born", "acoustic_born", "elastic_born"])
@pytest.mark.parametrize("device", _DEVICES)
def test_born_lsrtm_perturbation_only_grad_parity(prop: str, device: str) -> None:
    """LSRTM mode (background frozen, only perturbation requires_grad) matches eager.

    Uses ``nt=8`` in 3-D (do not shrink) so scattered receivers are strictly
    non-zero and every perturbation gradient is non-vacuous.
    """
    for ndim in (2, 3):
        nt_val = 8 if ndim == 3 else 4
        pos0, raw_kw, _ = _build_problem(
            prop, ndim, device, nt=nt_val, accuracy=4, seed=6200 + ndim
        )
        kw_models0: dict[str, torch.Tensor] = raw_kw.pop("_kw_models")
        gs = raw_kw.pop("_grid_spacing")
        dt_val = raw_kw.pop("_dt")
        raw_kw.pop("_src")
        fn = getattr(deepwave, prop)

        res: dict[str, list[torch.Tensor]] = {}
        weights: list[torch.Tensor] | None = None
        for bk in ("compiled", "eager"):
            pos = [m.detach().clone() for m in pos0]  # requires_grad=False!
            kwm = {
                k: v.detach().clone().requires_grad_(True)
                for k, v in kw_models0.items()
            }
            out = fn(*pos, gs, dt_val, **raw_kw, **kwm, backend=bk)
            assert float(primary_receiver(out).abs().max().item()) > 0.0, (
                f"{prop}/{ndim}D/{device} lsrtm ({bk}): vacuous zero scattered rec"
            )
            outs = [t for t in out if isinstance(t, torch.Tensor) and t.numel() > 0]
            if weights is None:
                gw = torch.Generator(device="cpu").manual_seed(6299 + ndim)
                weights = [
                    torch.randn(t.shape, generator=gw, dtype=torch.float64).to(device)
                    for t in outs
                ]
            loss = sum((t * w).sum() for t, w in zip(outs, weights, strict=True))
            grads = torch.autograd.grad(loss, list(kwm.values()))
            res[bk] = [g.detach() for g in grads]

        for i, (cg, eg) in enumerate(zip(res["compiled"], res["eager"], strict=True)):
            assert_strict_parity(
                cg,
                eg,
                rtol=1e-11,
                require_nonzero=True,
                label=f"{prop}/{ndim}D/{device} lsrtm[{i}]",
            )


@pytest.mark.parametrize("prop", _MPML_PROPS)
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("device", _DEVICES)
def test_mpml_x_zero_interior_fast_path_parity(
    prop: str, ndim: int, device: str
) -> None:
    """M-PML with pml_width=0 on x-axis exercises interior non-PML M-PML tiles."""
    pw = [2, 2, 0, 0] if ndim == 2 else [2, 2, 2, 2, 0, 0]
    bc = (
        ["pml", "pml", "rigid", "rigid"]
        if ndim == 2
        else ["pml", "pml", "pml", "pml", "rigid", "rigid"]
    )
    _run_compiled_vs_eager(
        prop,
        ndim,
        device,
        nt=4,
        accuracy=2,
        pml_width=pw,
        boundary=bc,
        mpml_fraction=0.15,
        seed=6300 + ndim,
        label=f"{prop}/{ndim}D/{device}/mpml_x0",
    )


@pytest.mark.parametrize("prop", ["viscoacoustic", "viscoelastic"])
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("device", _DEVICES)
def test_visco_multimechanism_and_batched_q_parity(
    prop: str, ndim: int, device: str
) -> None:
    """Multi-mechanism (L=2) GSLS with batched Q models hits ar_1d & m1_batched."""
    n_pos = 3 if prop == "viscoacoustic" else 5
    batched_mask = tuple(
        i >= (2 if prop == "viscoacoustic" else 3) for i in range(n_pos)
    )
    _run_compiled_vs_eager(
        prop,
        ndim,
        device,
        nt=4,
        accuracy=4,
        batched_mask=batched_mask,
        both_extra={"q_freq": None, "q_n_mechanisms": 2, "q_band": (5.0, 25.0)},
        seed=6400 + ndim,
        label=f"{prop}/{ndim}D/{device}/L2_batched_q",
    )


@pytest.mark.parametrize("ndim", [1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("device", _DEVICES)
def test_ops_all_dims_and_dtypes_parity(
    ndim: int, dtype: torch.dtype, device: str
) -> None:
    """All differentiable ops primitives match eager across 1D/2D/3D and f32/f64."""
    g = torch.Generator(device="cpu").manual_seed(6500 + ndim)
    spatial = (14,) if ndim == 1 else ((12, 14) if ndim == 2 else (9, 10, 11))
    gs = (5.0,) * ndim
    sh = (2, *spatial)
    u0 = torch.randn(sh, generator=g, dtype=dtype).to(device)
    vs0 = tuple(
        torch.randn(sh, generator=g, dtype=dtype).to(device) for _ in range(ndim)
    )
    n_sh = 0 if ndim == 1 else (1 if ndim == 2 else 3)
    sn0 = tuple(
        torch.randn(sh, generator=g, dtype=dtype).to(device) for _ in range(ndim)
    )
    ss0 = tuple(
        torch.randn(sh, generator=g, dtype=dtype).to(device) for _ in range(n_sh)
    )
    amp0 = torch.randn((2, 2), generator=g, dtype=dtype).to(device)
    c = [s // 2 for s in spatial]
    c2 = [min(s - 2, x + 1) for s, x in zip(spatial, c, strict=True)]
    locs = torch.tensor([[c, c2], [c2, c]], dtype=torch.long, device=device)

    pml_s = deepwave.ops.cpml_profiles(
        spatial,
        gs,
        0.0005,
        1500.0,
        pml_width=2,
        accuracy=4,
        pml_freq=25.0,
        grid="scalar",
        dtype=dtype,
        device=device,
    )
    pml_h = deepwave.ops.cpml_profiles(
        spatial,
        gs,
        0.0005,
        1500.0,
        pml_width=2,
        accuracy=4,
        pml_freq=25.0,
        grid="staggered_half",
        dtype=dtype,
        device=device,
    )
    pml_i = deepwave.ops.cpml_profiles(
        spatial,
        gs,
        0.0005,
        1500.0,
        pml_width=2,
        accuracy=4,
        pml_freq=25.0,
        grid="staggered_int",
        dtype=dtype,
        device=device,
    )
    pml_e = deepwave.ops.cpml_profiles(
        spatial,
        gs,
        0.0005,
        1500.0,
        pml_width=2,
        accuracy=4,
        pml_freq=25.0,
        grid="elastic",
        dtype=dtype,
        device=device,
    )
    z_d = tuple(torch.zeros(sh, dtype=dtype, device=device) for _ in range(ndim))
    z_e = tuple(torch.zeros(sh, dtype=dtype, device=device) for _ in range(ndim * ndim))
    bc = ["free", "pml"] * ndim

    def _run(bk: str) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        u = u0.clone().requires_grad_(True)
        vs = tuple(t.clone().requires_grad_(True) for t in vs0)
        sn = tuple(t.clone().requires_grad_(True) for t in sn0)
        ss = tuple(t.clone().requires_grad_(True) for t in ss0)
        amp = amp0.clone().requires_grad_(True)

        u_bc = deepwave.ops.apply_boundary(u, bc, accuracy=4, grid="scalar", backend=bk)
        lap, psi_n, zeta_n = deepwave.ops.laplacian_cpml(
            u_bc,
            gs,
            accuracy=4,
            pml_profiles=pml_s,
            pml_width=2,
            psi=z_d,
            zeta=z_d,
            backend=bk,
        )
        grads_u, psi_g = deepwave.ops.staggered_grad_cpml(
            u_bc,
            gs,
            accuracy=4,
            pml_profiles=pml_h,
            pml_width=2,
            psi=z_d,
            backend=bk,
        )
        div_v, phi_d = deepwave.ops.staggered_div_cpml(
            vs,
            gs,
            accuracy=4,
            pml_profiles=pml_i,
            pml_width=2,
            phi=z_d,
            backend=bk,
        )
        comb = lap + psi_n[0] + zeta_n[-1] + sum(grads_u) + psi_g[0] + div_v + phi_d[-1]
        if ndim >= 2:
            ds, mem_s = deepwave.ops.stress_divergence_cpml(
                sn,
                ss,
                gs,
                accuracy=4,
                pml_profiles=pml_e,
                pml_width=2,
                mem=z_e,
                backend=bk,
            )
            en, es, mem_e = deepwave.ops.symmetric_strain_rate_cpml(
                vs,
                gs,
                accuracy=4,
                pml_profiles=pml_e,
                pml_width=2,
                mem=z_e,
                backend=bk,
            )
            comb = comb + sum(ds) + mem_s[0] + sum(en) + sum(es) + mem_e[-1]
        sc = deepwave.ops.scatter_add(comb, amp, locs, scale=0.5, backend=bk)
        out = deepwave.ops.gather(sc, locs, scale=1.5, backend=bk)
        targets = (u, *vs, *sn, *ss, amp) if ndim >= 2 else (u, *vs, amp)
        gs_out = torch.autograd.grad((out**2).sum(), targets)
        return out.detach(), tuple(x.detach() for x in gs_out)

    oc, gc = _run("compiled")
    oe, ge = _run("eager")
    tol = 1e-4 if dtype == torch.float32 else 1e-10
    assert_strict_parity(oc, oe, rtol=tol, label=f"ops/{ndim}D/{dtype}/{device} fwd")
    for idx, (a, b) in enumerate(zip(gc, ge, strict=True)):
        assert_strict_parity(
            a, b, rtol=tol * 5, label=f"ops/{ndim}D/{dtype}/{device} grad[{idx}]"
        )


@pytest.mark.parametrize("prop", _ALL_PROPS)
@pytest.mark.parametrize("device", _DEVICES)
def test_functorch_jacrev_all_propagators(prop: str, device: str) -> None:
    """Jacrev matches eager float64 on all 10 compiled propagators (no OOB read)."""
    pos0, raw_kw, _ = _build_problem(
        prop, 2, device, nt=5, accuracy=2, n_shots=1, seed=6100
    )
    kw_models: dict[str, torch.Tensor] = raw_kw.pop("_kw_models")
    gs = raw_kw.pop("_grid_spacing")
    dt_val = raw_kw.pop("_dt")
    raw_kw.pop("_src")
    raw_kw["max_vel"] = 3500.0
    fn = getattr(deepwave, prop)

    def _run_m0(m0: torch.Tensor, bk: str) -> torch.Tensor:
        ms = [m0, *pos0[1:]]
        out = fn(*ms, gs, dt_val, **raw_kw, **kw_models, backend=bk)
        return torch.cat([t.reshape(-1) for t in receiver_tensors(out)])

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=r".*minimum non-zero velocity.*", category=UserWarning
        )
        j_c = torch.func.jacrev(lambda m: _run_m0(m, "compiled"))(pos0[0])
        j_e = torch.func.jacrev(lambda m: _run_m0(m, "eager"))(pos0[0])
    assert j_c.numel() > 0, f"{prop}/{device}: vacuous empty jacrev"
    assert j_e.abs().max().item() > 0.0, f"{prop}/{device}: vacuous zero jacrev"
    assert torch.isfinite(j_c).all(), f"{prop}/{device}: non-finite jacrev"
    assert_strict_parity(j_c, j_e, rtol=1e-10, label=f"{prop}/{device} jacrev")


@pytest.mark.parametrize("device", _DEVICES)
def test_functorch_nested_jacrev_vmap_vjp_empty_batch_and_callbacks(
    device: str, tmp_path: Any
) -> None:
    """Verify vmap(jacrev), vmap(vjp(vmap)), disk/compressed jacrev, B=0, guards."""
    v = torch.full((10, 10), 1500.0, dtype=torch.float64, device=device)
    sa = torch.randn(2, 1, 4, dtype=torch.float64, device=device)
    sl = torch.tensor([[[5, 5]], [[5, 6]]], device=device)
    rl = torch.tensor([[[3, 4], [7, 6]], [[3, 5], [7, 7]]], device=device)

    def _scalar_fn(vel: torch.Tensor, bk: str, **extra: Any) -> torch.Tensor:
        return deepwave.scalar(
            vel,
            10.0,
            0.0005,
            source_amplitudes=sa,
            source_locations=sl,
            receiver_locations=rl,
            pml_width=2,
            max_vel=2000.0,
            pml_freq=25.0,
            backend=bk,
            **extra,
        ).receiver_amplitudes.reshape(-1)

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=r".*minimum non-zero velocity.*", category=UserWarning
        )
        # 1. vmap(jacrev)
        v_batch = torch.stack([v, v + 80.0])
        vj_c = torch.func.vmap(torch.func.jacrev(lambda x: _scalar_fn(x, "compiled")))(
            v_batch
        )
        vj_e = torch.func.vmap(torch.func.jacrev(lambda x: _scalar_fn(x, "eager")))(
            v_batch
        )
        assert_strict_parity(vj_c, vj_e, rtol=1e-10, label=f"vmap(jacrev)/{device}")

        # 2. vmap(vjp(vmap)) and vmap(vjp, in_dims=1)
        out_c, vjp_c = torch.func.vjp(
            torch.func.vmap(lambda x: _scalar_fn(x, "compiled")), v_batch
        )
        _out_e, vjp_e = torch.func.vjp(
            torch.func.vmap(lambda x: _scalar_fn(x, "eager")), v_batch
        )
        cot = torch.randn((3, *out_c.shape), dtype=torch.float64, device=device)
        (g_c,) = torch.func.vmap(vjp_c)(cot)
        (g_e,) = torch.func.vmap(vjp_e)(cot)
        assert_strict_parity(g_c, g_e, rtol=1e-10, label=f"vmap(vjp(vmap))/{device}")

        _, vjp1_c = torch.func.vjp(lambda x: _scalar_fn(x, "compiled"), v)
        _, vjp1_e = torch.func.vjp(lambda x: _scalar_fn(x, "eager"), v)
        cot1 = torch.randn((out_c.shape[-1], 3), dtype=torch.float64, device=device)
        (g1_c,) = torch.func.vmap(vjp1_c, in_dims=1)(cot1)
        (g1_e,) = torch.func.vmap(vjp1_e, in_dims=1)(cot1)
        assert_strict_parity(
            g1_c, g1_e, rtol=1e-10, label=f"vmap(vjp,in_dims=1)/{device}"
        )

        # 3. jacrev under storage_mode="disk" (verifies no c_char_p OOB) and 8-bit.
        # Use non-zero initial wavefields for the 8-bit compression check so the
        # wavefield inside each 8x8 quantisation block has bounded dynamic range
        # (a 4-step delta spike spans >1e4:1 across one 8x8 block, which rounds
        # distant cells to 0 under 8-bit block quantisation).
        j_disk = torch.func.jacrev(
            lambda x: _scalar_fn(
                x, "compiled", storage_mode="disk", storage_path=str(tmp_path)
            )
        )(v)
        j_ref = torch.func.jacrev(lambda x: _scalar_fn(x, "eager"))(v)
        assert_strict_parity(j_disk, j_ref, rtol=1e-10, label=f"jacrev_disk/{device}")
        g_c8 = torch.Generator(device="cpu").manual_seed(6199)
        w0 = torch.randn((2, 14, 14), generator=g_c8, dtype=torch.float64).to(device)
        wm1 = torch.randn((2, 14, 14), generator=g_c8, dtype=torch.float64).to(device)
        j_ref_w = torch.func.jacrev(
            lambda x: _scalar_fn(
                x, "eager", wavefield_0=w0, wavefield_m1=wm1, origin=[0, 0]
            )
        )(v)
        j_comp8 = torch.func.jacrev(
            lambda x: _scalar_fn(
                x,
                "compiled",
                storage_compression=True,
                wavefield_0=w0,
                wavefield_m1=wm1,
                origin=[0, 0],
            )
        )(v)
        assert torch.isfinite(j_comp8).all()
        assert_strict_parity(
            j_comp8, j_ref_w, rtol=5e-2, label=f"jacrev_comp8/{device}"
        )

        # 4. vmap(grad) with empty batch B=0 across scalar
        empty_v = torch.empty((0, 10, 10), dtype=torch.float64, device=device)
        g_empty = torch.func.vmap(
            torch.func.grad(lambda x: _scalar_fn(x, "compiled").pow(2).sum())
        )(empty_v)
        assert g_empty.shape == (0, 10, 10)

        # 5. backward_callback inside vmap(vjp) raises DeepwaveNotImplementedError
        _, vjp_cb = torch.func.vjp(
            lambda x: _scalar_fn(x, "compiled", backward_callback=lambda _s: None), v
        )
        with pytest.raises(
            deepwave.DeepwaveNotImplementedError, match="backward_callback"
        ):
            torch.func.vmap(vjp_cb)(cot1.T)


@pytest.mark.parametrize("device", _DEVICES)
def test_compiled_jvp_grad_primals_double_grad_hvp_and_callback_guards(
    device: str,
) -> None:
    """Verify jvp on requires_grad primals, grad(grad) HVP, and callback safety."""
    sa = torch.randn(1, 1, 5, dtype=torch.float64, device=device)
    sl = torch.tensor([[[5, 5]]], device=device)
    rl = torch.tensor([[[3, 7]]], device=device)
    v0 = torch.full((10, 10), 1500.0, dtype=torch.float64, device=device)
    rho0 = torch.full((10, 10), 1200.0, dtype=torch.float64, device=device)
    vs0 = torch.full((10, 10), 800.0, dtype=torch.float64, device=device)
    lamb0, mu0, buoy0 = deepwave.vpvsrho_to_lambmubuoyancy(v0, vs0, rho0)
    hv = torch.randn_like(v0)
    hv_el = torch.randn_like(lamb0) * 1e6

    def _make_prop_fn(name: str, bk: str):
        def _fn(x: torch.Tensor) -> torch.Tensor:
            if name == "scalar":
                return deepwave.scalar(
                    x,
                    10.0,
                    0.0005,
                    source_amplitudes=sa,
                    source_locations=sl,
                    receiver_locations=rl,
                    pml_width=2,
                    max_vel=2000.0,
                    pml_freq=25.0,
                    backend=bk,
                ).receiver_amplitudes
            if name == "acoustic":
                return deepwave.acoustic(
                    x,
                    rho0,
                    10.0,
                    0.0005,
                    source_amplitudes_volume_rate=sa,
                    source_locations_volume_rate=sl,
                    receiver_locations_p=rl,
                    pml_width=2,
                    max_vel=2000.0,
                    pml_freq=25.0,
                    backend=bk,
                ).receiver_amplitudes_p
            return deepwave.elastic(
                x,
                mu0,
                buoy0,
                10.0,
                0.0005,
                source_amplitudes_y=sa,
                source_locations_y=sl,
                receiver_locations_y=rl,
                pml_width=2,
                max_vel=2500.0,
                pml_freq=10.0,
                backend=bk,
            ).receiver_amplitudes_y

        return _fn

    def _check_jvp_and_hvp(
        name: str, primal0: torch.Tensor, vec: torch.Tensor, hvp_tol: float
    ) -> None:
        fn_c = _make_prop_fn(name, "compiled")
        fn_e = _make_prop_fn(name, "eager")
        p_rg = primal0.clone().requires_grad_(True)
        _, dy_c = torch.func.jvp(fn_c, (p_rg,), (vec,))
        _, dy_e = torch.func.jvp(fn_e, (p_rg,), (vec,))
        assert_strict_parity(dy_c, dy_e, rtol=1e-10, label=f"jvp_rg/{name}/{device}")

        def _loss_c(x: torch.Tensor) -> torch.Tensor:
            return fn_c(x).pow(2).sum()

        def _loss_e(x: torch.Tensor) -> torch.Tensor:
            return fn_e(x).pow(2).sum()

        h_c = torch.func.grad(lambda x: (torch.func.grad(_loss_c)(x) * vec).sum())(
            primal0
        )
        h_e = torch.func.grad(lambda x: (torch.func.grad(_loss_e)(x) * vec).sum())(
            primal0
        )
        assert_strict_parity(h_c, h_e, rtol=hvp_tol, label=f"grad_grad/{name}/{device}")

    _check_jvp_and_hvp("scalar", v0, hv, 1e-10)
    _check_jvp_and_hvp("acoustic", v0, hv, 1e-10)
    _check_jvp_and_hvp("elastic", lamb0, hv_el, 1e-9)

    # 3. 3rd-order grad(grad(grad)) raises DeepwaveRuntimeError on compiled scalar
    def _loss_sc(x: torch.Tensor) -> torch.Tensor:
        return (
            deepwave.scalar(
                x,
                10.0,
                0.0005,
                source_amplitudes=sa,
                source_locations=sl,
                receiver_locations=rl,
                pml_width=2,
                max_vel=2000.0,
                pml_freq=25.0,
                backend="compiled",
            )
            .receiver_amplitudes.pow(2)
            .sum()
        )

    with pytest.raises(deepwave.DeepwaveRuntimeError, match="double-backward"):
        torch.func.grad(
            lambda x: (
                torch.func.grad(lambda y: (torch.func.grad(_loss_sc)(y) * hv).sum())(x)
                * hv
            ).sum()
        )(v0)

    # 4. Nested reference call inside forward_callback under torch.func.grad
    v_ref_plain = v0.detach().clone()

    def _nested_obs_cb(state: Any) -> None:
        if state.step == 0:
            deepwave.scalar(
                v_ref_plain,
                10.0,
                0.0005,
                source_amplitudes=sa,
                source_locations=sl,
                receiver_locations=rl,
                pml_width=2,
                max_vel=2000.0,
                pml_freq=25.0,
                storage_mode="none",
                backend="compiled",
            )

    g_nested = torch.func.grad(
        lambda x: (
            deepwave.scalar(
                x,
                10.0,
                0.0005,
                source_amplitudes=sa,
                source_locations=sl,
                receiver_locations=rl,
                pml_width=2,
                max_vel=2000.0,
                pml_freq=25.0,
                forward_callback=_nested_obs_cb,
                backend="compiled",
            )
            .receiver_amplitudes.pow(2)
            .sum()
        )
    )(v0)
    g_plain = torch.func.grad(_loss_sc)(v0)
    assert_strict_parity(g_nested, g_plain, rtol=1e-12, label=f"nested_cb/{device}")

    # 5. Mutating forward_callback under torch.func.grad on plain tensor raises
    def _mut_cb(state: Any) -> None:
        state.get_wavefield("wavefield_0", view="inner").mul_(0.5)

    with pytest.raises(deepwave.DeepwaveRuntimeError, match="forward_callback"):
        torch.func.grad(
            lambda x: deepwave.scalar(
                x,
                10.0,
                0.0005,
                source_amplitudes=sa,
                source_locations=sl,
                receiver_locations=rl,
                pml_width=2,
                max_vel=2000.0,
                pml_freq=25.0,
                forward_callback=_mut_cb,
                backend="compiled",
            ).receiver_amplitudes.sum()
        )(v0)


def _primary_rec_field(prop: str, ndim: int) -> str:
    if prop == "scalar":
        return "receiver_amplitudes"
    if prop == "scalar_born":
        return "sc_receiver_amplitudes"
    spec = deepwave.spec(prop)
    rec_ch = spec.receiver_channels(ndim)[0]
    prefix = (
        "sc_receiver_amplitudes"
        if spec.bg_receiver_channels(ndim)
        else "receiver_amplitudes"
    )
    return f"{prefix}_{rec_ch}"


def _make_aniso_problem(
    prop: str,
    ndim: int,
    *,
    shape: tuple[int, ...],
    nt: int,
    dt: float,
    grid_spacing: list[float],
    device: str,
    pml_width: int | list[int] = 2,
    accuracy: int = 2,
    n_shots: int = 2,
    max_vel: float = 4500.0,
    seed: int = 42,
) -> tuple[list[torch.Tensor], dict[str, Any]]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    dev = torch.device(device)

    def rand(lo: float, hi: float) -> torch.Tensor:
        return (
            (lo + (hi - lo) * torch.rand(shape, generator=g, dtype=torch.float64))
            .to(dev)
            .requires_grad_(True)
        )

    models: list[torch.Tensor]
    extra: dict[str, Any] = {}
    if prop == "scalar":
        models = [rand(1400.0, 1900.0)]
    elif prop == "scalar_born":
        models = [rand(1400.0, 1900.0)]
        dv = rand(-80.0, 80.0).detach().clone()
        for ax in range(ndim):
            s0 = [slice(None)] * ndim
            s1 = [slice(None)] * ndim
            s0[ax] = 0
            s1[ax] = -1
            dv[tuple(s0)] = 0.0
            dv[tuple(s1)] = 0.0
        extra["dv"] = dv.requires_grad_(True)
    elif prop == "acoustic":
        models = [rand(1400.0, 1900.0), rand(900.0, 1300.0)]
    elif prop == "acoustic_born":
        models = [rand(1400.0, 1900.0), rand(900.0, 1300.0)]
        extra["dv"] = rand(-80.0, 80.0)
        extra["drho"] = rand(-50.0, 50.0)
    elif prop == "viscoacoustic":
        models = [rand(1400.0, 1900.0), rand(900.0, 1300.0), rand(20.0, 60.0)]
        extra["q_freq"] = 15.0
    elif prop == "acoustic_vti":
        c33 = rand(7.0e9, 9.0e9)
        c11 = (c33.detach() * rand(1.05, 1.25).detach()).clone().requires_grad_(True)
        c13 = (c33.detach() * 0.4).clone().requires_grad_(True)
        models = [c11, c13, c33, rand(0.0008, 0.0012)]
    elif prop == "elastic":
        models = [rand(3.0e9, 4.5e9), rand(1.5e9, 2.5e9), rand(0.0008, 0.0012)]
    elif prop == "elastic_born":
        models = [rand(3.0e9, 4.5e9), rand(1.5e9, 2.5e9), rand(0.0008, 0.0012)]
        extra["dlamb"] = rand(-2.0e8, 2.0e8)
        extra["dmu"] = rand(-1.0e8, 1.0e8)
        extra["dbuoyancy"] = rand(-5.0e-5, 5.0e-5)
    elif prop == "elastic_vti":
        c33 = rand(7.0e9, 9.0e9)
        c11 = (c33.detach() * 1.15).clone().requires_grad_(True)
        c13 = (c33.detach() * 0.35).clone().requires_grad_(True)
        c55 = rand(1.5e9, 2.2e9)
        buoy = rand(0.0008, 0.0012)
        models = [c11, c13, c33, c55, buoy]
        if ndim == 3:
            extra["c66"] = rand(1.6e9, 2.4e9)
    elif prop == "viscoelastic":
        models = [
            rand(3.0e9, 4.5e9),
            rand(1.5e9, 2.5e9),
            rand(0.0008, 0.0012),
            rand(20.0, 55.0),
            rand(18.0, 50.0),
        ]
        extra["q_freq"] = 15.0
    else:
        raise ValueError(prop)

    sa = torch.randn((n_shots, 1, nt), generator=g, dtype=torch.float64).to(dev)
    sa.requires_grad_(True)
    sl = torch.tensor(
        [[[s // 2 for s in shape]] for _ in range(n_shots)],
        dtype=torch.long,
        device=dev,
    )
    rl = torch.tensor(
        [[[min(s // 2 + 1 + (sh % 2), s - 1) for s in shape]] for sh in range(n_shots)],
        dtype=torch.long,
        device=dev,
    )
    spec = deepwave.spec(prop)
    src_ch = spec.source_channels(ndim)[0]
    rec_ch = spec.receiver_channels(ndim)[0]
    kwargs: dict[str, Any] = {
        "grid_spacing": grid_spacing,
        "dt": dt,
        "pml_width": pml_width,
        "pml_freq": 15.0,
        "accuracy": accuracy,
        "max_vel": max_vel,
        spec.source_amplitudes_kwarg(src_ch): sa,
        spec.source_locations_kwarg(src_ch): sl,
        spec.receiver_locations_kwarg(rec_ch): rl,
        **extra,
    }
    if spec.bg_receiver_channels(ndim):
        kwargs[spec.bg_receiver_locations_kwarg(rec_ch)] = rl
    return models, kwargs


def _clone_leaves(
    models: list[torch.Tensor], kwargs: dict[str, Any]
) -> tuple[list[torch.Tensor], dict[str, Any], list[torch.Tensor]]:
    leaves: list[torch.Tensor] = []
    m_out = [m.detach().clone().requires_grad_(m.requires_grad) for m in models]
    leaves.extend(m for m in m_out if m.requires_grad)
    kw_out: dict[str, Any] = {}
    for k, v in kwargs.items():
        if isinstance(v, torch.Tensor) and v.requires_grad:
            c = v.detach().clone().requires_grad_(True)
            kw_out[k] = c
            leaves.append(c)
        else:
            kw_out[k] = v
    return m_out, kw_out, leaves


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("prop", _ALL_PROPS)
@pytest.mark.parametrize("nt", [3, 4])
def test_anisotropic_spacing_3d_fwd_bwd_parity(prop: str, device: str, nt: int) -> None:
    """All 10 propagators match eager to <= 1e-11 in 3D with dz != dy != dx."""
    models, kwargs = _make_aniso_problem(
        prop,
        ndim=3,
        shape=(7, 8, 9),
        nt=nt,
        dt=4e-4,
        grid_spacing=[4.5, 6.25, 8.0],
        device=device,
        pml_width=[2, 1, 1, 2, 2, 1],
        accuracy=2,
        n_shots=2,
        seed=42 + nt,
    )
    fn = getattr(deepwave, prop)
    mc, kwc, lc = _clone_leaves(models, kwargs)
    me, kwe, le = _clone_leaves(models, kwargs)
    oc = fn(*mc, backend="compiled", **kwc)
    oe = fn(*me, backend="eager", **kwe)

    g = torch.Generator(device="cpu").manual_seed(999)
    loss_c = torch.zeros((), dtype=torch.float64, device=device)
    loss_e = torch.zeros((), dtype=torch.float64, device=device)
    for t_comp, t_eager in zip(oc, oe, strict=True):
        if not isinstance(t_comp, torch.Tensor) or t_eager.numel() == 0:
            continue
        assert_strict_parity(
            t_comp, t_eager, rtol=1e-11, label=f"aniso3d/{prop}/{device}/fwd"
        )
        w = torch.randn(t_comp.shape, generator=g, dtype=t_comp.dtype).to(t_comp.device)
        loss_c = loss_c + (t_comp * w).sum()
        loss_e = loss_e + (t_eager * w).sum()

    gc = torch.autograd.grad(loss_c, lc, allow_unused=True)
    ge = torch.autograd.grad(loss_e, le, allow_unused=True)
    for idx, (a, b) in enumerate(zip(gc, ge, strict=True)):
        assert (a is None) == (b is None)
        if a is not None and b is not None:
            assert_strict_parity(
                a, b, rtol=1e-11, label=f"aniso3d/{prop}/{device}/g{idx}"
            )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("prop", _ALL_PROPS)
@pytest.mark.parametrize("mgsi", [1, 2])
def test_step_ratio_gt1_model_gradients_parity(
    prop: str, device: str, mgsi: int
) -> None:
    """Sub-stepping (step_ratio > 1) matches eager fwd/src to 1e-11 and model grads."""
    is_acoustic_like = prop in (
        "scalar",
        "scalar_born",
        "acoustic",
        "acoustic_born",
        "viscoacoustic",
    )
    dt = 0.0009 if is_acoustic_like else 0.0006
    nt = 40
    models, kwargs = _make_aniso_problem(
        prop,
        ndim=2,
        shape=(14, 14),
        nt=nt,
        dt=dt,
        grid_spacing=[5.0, 5.5],
        device=device,
        pml_width=3,
        accuracy=4,
        n_shots=1,
        max_vel=2600.0 if is_acoustic_like else 4500.0,
        seed=77 + mgsi,
    )
    spec = deepwave.spec(prop)
    src_kw = spec.source_amplitudes_kwarg(spec.source_channels(2)[0])
    sa = (
        deepwave.wavelets.ricker(12.0, nt, dt, 0.015, dtype=torch.float64)
        .reshape(1, 1, -1)
        .to(device)
        .requires_grad_(True)
    )
    kwargs[src_kw] = sa
    kwargs["pml_freq"] = 12.0
    if "q_freq" in kwargs:
        kwargs["q_freq"] = 12.0
    kwargs["model_gradient_sampling_interval"] = mgsi
    fn = getattr(deepwave, prop)
    plan = deepwave.plan(fn, *models, **kwargs)
    assert plan.info.step_ratio > 1, f"{prop} did not trigger step_ratio > 1"

    mc, kwc, lc = _clone_leaves(models, kwargs)
    me, kwe, le = _clone_leaves(models, kwargs)
    src_leaf_idx = next(i for i, t in enumerate(lc) if t is kwc[src_kw])
    oc = fn(*mc, backend="compiled", **kwc)
    oe = fn(*me, backend="eager", **kwe)

    rec_field = _primary_rec_field(prop, 2)
    rc_t, re_t = getattr(oc, rec_field), getattr(oe, rec_field)
    assert_strict_parity(rc_t, re_t, rtol=1e-11, label=f"sr/{prop}/{device}/rec")

    gc = torch.autograd.grad((rc_t**2).sum(), lc, allow_unused=True)
    ge = torch.autograd.grad((re_t**2).sum(), le, allow_unused=True)
    assert gc[src_leaf_idx] is not None
    assert ge[src_leaf_idx] is not None
    assert_strict_parity(
        gc[src_leaf_idx],
        ge[src_leaf_idx],
        rtol=1e-11,
        label=f"sr/{prop}/{device}/src_grad",
    )
    tol = 0.15 if mgsi == 1 else 0.30
    # Never skip small-norm gradients (e.g. O(1e-14..1e-22) elastic/VTI
    # stiffness gradients): verify every model parameter has a non-zero
    # gradient that agrees with eager in relative L2 norm.
    checked_models = 0
    for idx, (a, b) in enumerate(zip(gc, ge, strict=True)):
        if idx == src_leaf_idx or a is None or b is None:
            continue
        checked_models += 1
        norm_b = float(b.norm())
        assert norm_b > 0.0, f"{prop} mgsi={mgsi} grad[{idx}] is identically zero"
        rel = float((a - b).norm()) / norm_b
        assert rel < tol, (
            f"{prop} mgsi={mgsi} grad[{idx}] rel err {rel:.4f} >= {tol} "
            f"(norm_b={norm_b:.3e})"
        )
    assert checked_models == len(models) + sum(
        1 for k in ("dv", "drho", "dlamb", "dmu", "dbuoyancy", "c66") if k in kwc
    )


@pytest.mark.parametrize(
    ("base_name", "born_name", "pert_keys"),
    [
        ("scalar", "scalar_born", ("dv",)),
        ("acoustic", "acoustic_born", ("dv", "drho")),
        ("elastic", "elastic_born", ("dlamb", "dmu", "dbuoyancy")),
    ],
)
@pytest.mark.parametrize("ndim", [2, 3])
def test_born_compiled_matches_eager_jvp_exact(
    base_name: str, born_name: str, pert_keys: tuple[str, ...], ndim: int
) -> None:
    """Compiled Born outputs match eager torch.func.jvp in 2D and 3D."""
    shape = (9, 10) if ndim == 2 else (7, 8, 9)
    spacing = [5.0, 6.0] if ndim == 2 else [5.0, 6.0, 7.0]
    models, kwargs = _make_aniso_problem(
        born_name,
        ndim=ndim,
        shape=shape,
        nt=4,
        dt=4e-4,
        grid_spacing=spacing,
        device="cpu",
        pml_width=2,
        accuracy=2,
        n_shots=1,
        seed=303 + ndim,
    )
    perts = [kwargs.pop(k) for k in pert_keys]
    spec_born = deepwave.spec(born_name)
    spec_base = deepwave.spec(base_name)
    rec_ch = spec_base.receiver_channels(ndim)[0]
    sc_rec_kw = spec_born.receiver_locations_kwarg(rec_ch)
    bg_rec_kw = spec_born.bg_receiver_locations_kwarg(rec_ch)
    rec_locs = kwargs.pop(sc_rec_kw)
    kwargs.pop(bg_rec_kw)

    base_fn = getattr(deepwave, base_name)
    born_fn = getattr(deepwave, born_name)
    base_rec_kw = spec_base.receiver_locations_kwarg(rec_ch)
    base_kw = {**kwargs, base_rec_kw: rec_locs, "backend": "eager"}
    born_kw = {
        **kwargs,
        **dict(zip(pert_keys, perts, strict=True)),
        sc_rec_kw: rec_locs,
        bg_rec_kw: rec_locs,
        "backend": "compiled",
    }
    rec_field_base = (
        "receiver_amplitudes"
        if base_name == "scalar"
        else f"receiver_amplitudes_{rec_ch}"
    )
    bg_field = (
        "bg_receiver_amplitudes"
        if born_name == "scalar_born"
        else f"bg_receiver_amplitudes_{rec_ch}"
    )
    sc_field = (
        "sc_receiver_amplitudes"
        if born_name == "scalar_born"
        else f"sc_receiver_amplitudes_{rec_ch}"
    )
    primals = tuple(m.detach() for m in models)
    tangents = tuple(p.detach() for p in perts)
    primal_rec, jvp_rec = torch.func.jvp(
        lambda *ms: getattr(base_fn(*ms, **base_kw), rec_field_base),
        primals,
        tangents,
    )
    born_out = born_fn(*models, **born_kw)
    assert_strict_parity(
        getattr(born_out, bg_field), primal_rec, rtol=1e-11, label="born_bg"
    )
    assert_strict_parity(
        getattr(born_out, sc_field), jvp_rec, rtol=1e-11, label="born_sc"
    )


# ---------------------------------------------------------------------------
# 8. All-cell-type non-zero gradient coverage, all 3-D channels, Born edges, 3-D PM
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prop", _ALL_PROPS)
@pytest.mark.parametrize("device", _DEVICES)
def test_all_cell_types_nonzero_gradient_zero_init_receiver_only(
    prop: str, device: str
) -> None:
    """Zero-init receiver-only loss hits interior, pure PML, faces, and corners.

    ``nt=28`` with ``accuracy=4`` (``fd_pad=2``) and asymmetric
    ``pml_width=[5, 6, 5, 6]`` (``>= 2 * fd_pad + 1 = 5``) on
    ``all_zones_shape`` is chosen deliberately so that compact PML slabs are
    active, true pure PML-interior cells exist on every face, and forward +
    adjoint waves launched from zero initial wavefields with a receiver-only
    loss reach the deep interior, near-PML stencil-overlap ring, all 4 faces,
    and all 4 corners for *every* model parameter. Do not reduce ``nt``,
    ``pml_width``, or the domain size here.
    """
    pw = [5, 6, 5, 6]
    _assert_compact_slabs_active(prop, 2, 4, pml_width=5)
    pos0, raw_kw, _ = _build_problem(
        prop,
        2,
        device,
        nt=28,
        n_shots=1,
        accuracy=4,
        pml_width=pw,
        seed=8100,
    )
    kw_models0: dict[str, torch.Tensor] = raw_kw.pop("_kw_models")
    gs = raw_kw.pop("_grid_spacing")
    dt_val = raw_kw.pop("_dt")
    src0 = raw_kw.pop("_src")
    src_key = next(k for k in raw_kw if k.startswith("source_amplitudes"))
    raw_kw.pop(src_key)
    fn = getattr(deepwave, prop)

    grads: dict[str, list[torch.Tensor]] = {}
    recs: dict[str, torch.Tensor] = {}
    for bk in ("compiled", "eager"):
        pos = [m.clone().requires_grad_(True) for m in pos0]
        kwm = {k: v.clone().requires_grad_(True) for k, v in kw_models0.items()}
        src = src0.clone().requires_grad_(True)
        out = fn(*pos, gs, dt_val, **raw_kw, **kwm, **{src_key: src}, backend=bk)
        rec = torch.cat([t.reshape(-1) for t in receiver_tensors(out)])
        recs[bk] = rec.detach()
        loss = rec.pow(2).sum()
        targets = [*pos, *kwm.values(), src]
        gs_out = torch.autograd.grad(loss, targets)
        grads[bk] = [g.detach() for g in gs_out]

    assert_strict_parity(
        recs["compiled"],
        recs["eager"],
        rtol=1e-11,
        require_nonzero=True,
        label=f"{prop}/{device} long rec",
    )
    n_models = len(pos0) + len(kw_models0)
    for idx, (gc, ge) in enumerate(zip(grads["compiled"], grads["eager"], strict=True)):
        assert_strict_parity(
            gc,
            ge,
            rtol=1e-11,
            require_nonzero=True,
            label=f"{prop}/{device} long grad[{idx}]",
        )
        if idx >= n_models:
            continue
        # Verify EVERY model parameter has non-zero gradients AND local strict
        # parity independently in every geometric zone (deep interior, stencil
        # offsets 1..fd_pad, all 4 boundary faces, and all 4 corners) so large
        # interior gradients can never hide a small corner or face bug.
        ny, nx = ge.shape
        zones_2d: list[tuple[str, torch.Tensor, torch.Tensor]] = [
            (
                "interior",
                gc[3 : ny - 3, 3 : nx - 3],
                ge[3 : ny - 3, 3 : nx - 3],
            ),
            ("offset1_lo_y", gc[1:2, 2 : nx - 2], ge[1:2, 2 : nx - 2]),
            ("offset2_lo_y", gc[2:3, 2 : nx - 2], ge[2:3, 2 : nx - 2]),
            (
                "offset1_hi_y",
                gc[ny - 2 : ny - 1, 2 : nx - 2],
                ge[ny - 2 : ny - 1, 2 : nx - 2],
            ),
            (
                "offset2_hi_y",
                gc[ny - 3 : ny - 2, 2 : nx - 2],
                ge[ny - 3 : ny - 2, 2 : nx - 2],
            ),
            ("face_top", gc[0, 1 : nx - 1], ge[0, 1 : nx - 1]),
            ("face_bot", gc[ny - 1, 1 : nx - 1], ge[ny - 1, 1 : nx - 1]),
            ("face_left", gc[1 : ny - 1, 0], ge[1 : ny - 1, 0]),
            ("face_right", gc[1 : ny - 1, nx - 1], ge[1 : ny - 1, nx - 1]),
            ("corner_tl", gc[0:1, 0:1], ge[0:1, 0:1]),
            ("corner_tr", gc[0:1, nx - 1 : nx], ge[0:1, nx - 1 : nx]),
            ("corner_bl", gc[ny - 1 : ny, 0:1], ge[ny - 1 : ny, 0:1]),
            ("corner_br", gc[ny - 1 : ny, nx - 1 : nx], ge[ny - 1 : ny, nx - 1 : nx]),
        ]
        for zname, zc, ze in zones_2d:
            assert_strict_parity(
                zc,
                ze,
                rtol=1e-10,
                require_nonzero=True,
                label=f"{prop}/{device} grad[{idx}]/{zname}",
            )


@pytest.mark.parametrize("prop", _ALL_PROPS)
@pytest.mark.parametrize("accuracy", [2, 6, 8])
@pytest.mark.parametrize("device", _DEVICES)
def test_2d_all_accuracies_per_zone_zero_init_receiver_only(
    prop: str, accuracy: int, device: str
) -> None:
    """2-D zero-init receiver-only per-zone local parity at accuracy 2, 6, and 8.

    Uses ``pml_width = [2*pad+1, 2*pad+2, 2*pad+1, 2*pad+2]`` (3/4, 7/8, 9/10)
    so pure PML-interior cells and compact slabs coexist with every stencil
    offset ``0..fd_pad`` (up to ``fd_pad=4`` at ``acc=8``), all 4 faces, and
    all 4 corners on ``all_zones_shape`` with enough time steps (``nt=28`` at
    ``acc=2``, ``nt=24`` at ``acc=6, 8``) for forward + adjoint cones to
    populate every corner cell. Do not shrink ``nt`` or ``pml_width``.
    """
    pad = accuracy // 2
    pw_lo = 2 * pad + 1
    pw = [pw_lo, pw_lo + 1, pw_lo, pw_lo + 1]
    _assert_compact_slabs_active(prop, 2, accuracy, pml_width=pw_lo)
    nt = 28 if accuracy == 2 else 24
    pos0, raw_kw, _ = _build_problem(
        prop,
        2,
        device,
        nt=nt,
        n_shots=1,
        accuracy=accuracy,
        pml_width=pw,
        seed=8120 + accuracy,
    )
    kw_models0: dict[str, torch.Tensor] = raw_kw.pop("_kw_models")
    gs = raw_kw.pop("_grid_spacing")
    dt_val = raw_kw.pop("_dt")
    src0 = raw_kw.pop("_src")
    src_key = next(k for k in raw_kw if k.startswith("source_amplitudes"))
    raw_kw.pop(src_key)
    fn = getattr(deepwave, prop)

    grads: dict[str, list[torch.Tensor]] = {}
    for bk in ("compiled", "eager"):
        pos = [m.clone().requires_grad_(True) for m in pos0]
        kwm = {k: v.clone().requires_grad_(True) for k, v in kw_models0.items()}
        src = src0.clone().requires_grad_(True)
        out = fn(*pos, gs, dt_val, **raw_kw, **kwm, **{src_key: src}, backend=bk)
        rec = torch.cat([t.reshape(-1) for t in receiver_tensors(out)])
        grads[bk] = [
            g.detach()
            for g in torch.autograd.grad(rec.pow(2).sum(), [*pos, *kwm.values(), src])
        ]

    pad = accuracy // 2
    n_models = len(pos0) + len(kw_models0)
    for idx, (gc, ge) in enumerate(zip(grads["compiled"], grads["eager"], strict=True)):
        assert_strict_parity(
            gc,
            ge,
            rtol=1e-10,
            require_nonzero=True,
            label=f"acc{accuracy}/{prop}/{device}/g[{idx}]",
        )
        if idx >= n_models:
            continue
        ny, nx = ge.shape
        # Check every stencil offset 0..pad along low & high faces plus all 4 corners.
        for off in range(pad + 1):
            assert_strict_parity(
                gc[off : off + 1, :],
                ge[off : off + 1, :],
                rtol=1e-10,
                require_nonzero=True,
                label=f"acc{accuracy}/{prop}/{device}/g[{idx}]/row_lo_{off}",
            )
            assert_strict_parity(
                gc[ny - 1 - off : ny - off, :],
                ge[ny - 1 - off : ny - off, :],
                rtol=1e-10,
                require_nonzero=True,
                label=f"acc{accuracy}/{prop}/{device}/g[{idx}]/row_hi_{off}",
            )
        for r, c in ((0, 0), (0, nx - 1), (ny - 1, 0), (ny - 1, nx - 1)):
            assert_strict_parity(
                gc[r : r + 1, c : c + 1],
                ge[r : r + 1, c : c + 1],
                rtol=1e-10,
                require_nonzero=True,
                label=f"acc{accuracy}/{prop}/{device}/g[{idx}]/corner({r},{c})",
            )


_1D_PROPS = tuple(p for p in _ALL_PROPS if 1 in deepwave.spec(p).ndims)


@pytest.mark.parametrize("prop", _1D_PROPS)
@pytest.mark.parametrize("device", _DEVICES)
def test_1d_all_cell_types_nonzero_gradient_zero_init_receiver_only(
    prop: str, device: str
) -> None:
    """1-D zero-init receiver-only gradients hit interior, pure PML, and both ends.

    ``nt=24`` at ``accuracy=4`` (``fd_pad=2``) with asymmetric
    ``pml_width=[5, 6]`` (``>= 2 * fd_pad + 1 = 5``) guarantees true pure
    PML-interior cells on both ends AND lets both forward and adjoint cones
    reach every interior, stencil-collar, and outer-end cell (``0`` through
    ``nx - 1``) across every model parameter. Do not shrink ``nt`` or
    ``pml_width``.
    """
    pw = [5, 6]
    pos0, raw_kw, _ = _build_problem(
        prop, 1, device, nt=24, n_shots=1, accuracy=4, pml_width=pw, seed=8110
    )
    kw_models0: dict[str, torch.Tensor] = raw_kw.pop("_kw_models")
    gs = raw_kw.pop("_grid_spacing")
    dt_val = raw_kw.pop("_dt")
    src0 = raw_kw.pop("_src")
    src_key = next(k for k in raw_kw if k.startswith("source_amplitudes"))
    raw_kw.pop(src_key)
    fn = getattr(deepwave, prop)

    grads: dict[str, list[torch.Tensor]] = {}
    for bk in ("compiled", "eager"):
        pos = [m.clone().requires_grad_(True) for m in pos0]
        kwm = {k: v.clone().requires_grad_(True) for k, v in kw_models0.items()}
        src = src0.clone().requires_grad_(True)
        out = fn(*pos, gs, dt_val, **raw_kw, **kwm, **{src_key: src}, backend=bk)
        rec = torch.cat([t.reshape(-1) for t in receiver_tensors(out)])
        grads[bk] = [
            g.detach()
            for g in torch.autograd.grad(rec.pow(2).sum(), [*pos, *kwm.values(), src])
        ]

    n_models = len(pos0) + len(kw_models0)
    for idx, (gc, ge) in enumerate(zip(grads["compiled"], grads["eager"], strict=True)):
        assert_strict_parity(
            gc,
            ge,
            rtol=1e-11,
            require_nonzero=True,
            label=f"1D/{prop}/{device} grad[{idx}]",
        )
        if idx < n_models:
            nx = gc.shape[0]
            for zname, sl_z in (
                ("interior", slice(3, nx - 3)),
                ("end_lo", slice(0, 1)),
                ("off1_lo", slice(1, 2)),
                ("off2_lo", slice(2, 3)),
                ("off2_hi", slice(nx - 3, nx - 2)),
                ("off1_hi", slice(nx - 2, nx - 1)),
                ("end_hi", slice(nx - 1, nx)),
            ):
                assert_strict_parity(
                    gc[sl_z],
                    ge[sl_z],
                    rtol=1e-10,
                    require_nonzero=True,
                    label=f"1D/{prop}/{device} grad[{idx}]/{zname}",
                )


@pytest.mark.parametrize("prop", _ALL_PROPS)
@pytest.mark.parametrize("device", _DEVICES)
def test_3d_zero_init_receiver_only_all_cell_types_and_all_params(
    prop: str, device: str
) -> None:
    """3-D zero-init receiver-only loss reaches all 8 corners, 12 edges, and 6 faces.

    Unlike ``test_all_3d_channels_and_all_8_corners_nonzero_gradient`` (which
    seeds a non-zero initial wavefield to exercise all channels simultaneously),
    this test starts strictly from rest (zero initial wavefield) with a
    receiver-only loss. ``shape = all_zones_shape(3, 4, core="nodal") =
    (13, 14, 15)``, ``accuracy=4`` (``fd_pad=2``), ``pml_width=5``
    (``>= 2 * fd_pad + 1``), and ``nt=30`` are chosen deliberately so that:

    1. Compact 6-slab PML kernels activate on ALL 10 propagators (including
       ``scalar`` and ``scalar_born``, which stay unsplit on ``(10, 11, 12)``).
    2. True pure PML-interior cells exist on all 6 faces.
    3. Forward and adjoint cones from the interior source/receiver reach every
       face, all 12 edges, and all 8 corners (verified strictly non-zero on
       every model parameter). Do not shrink ``shape``, ``pml_width``, or ``nt``.
    """
    shape = all_zones_shape(3, 4, core="nodal")
    pw = 5
    nt = 30
    spec = get_propagator_spec(prop)
    fd_sum = 3 if spec.staggered else 4
    full_shape = tuple(s + 2 * pw + fd_sum for s in shape)
    assert plan_pml_slabs(spec, 3, full_shape, 4, [pw] * 6) is not None, (
        f"3D-zeroinit/{prop}: compact 6-slab PML did not activate on {full_shape}"
    )
    models, kwargs = _make_aniso_problem(
        prop,
        ndim=3,
        shape=shape,
        nt=nt,
        dt=4e-4,
        grid_spacing=[8.0, 9.0, 10.0],
        device=device,
        pml_width=pw,
        accuracy=4,
        n_shots=1,
        seed=8150 + len(prop),
    )
    fn = getattr(deepwave, prop)
    mc, kwc, lc = _clone_leaves(models, kwargs)
    me, kwe, le = _clone_leaves(models, kwargs)
    oc = fn(*mc, backend="compiled", **kwc)
    oe = fn(*me, backend="eager", **kwe)
    rc = torch.cat([t.reshape(-1) for t in receiver_tensors(oc)])
    re = torch.cat([t.reshape(-1) for t in receiver_tensors(oe)])
    assert_strict_parity(
        rc,
        re,
        rtol=1e-11,
        require_nonzero=True,
        label=f"3D-zeroinit/{prop}/{device}/rec",
    )
    gc = torch.autograd.grad(rc.pow(2).sum(), lc)
    ge = torch.autograd.grad(re.pow(2).sum(), le)

    # Identify model leaves (3-D tensors matching ``shape``) vs 1-D source leaf.
    nz, ny, nx = shape
    for idx, (a, b) in enumerate(zip(gc, ge, strict=True)):
        assert_strict_parity(
            a,
            b,
            rtol=1e-11,
            require_nonzero=True,
            label=f"3D-zeroinit/{prop}/{device}/g[{idx}]",
        )
        if a.shape != shape:
            continue
        # Per-zone local strict parity across interior, all 6 faces, all 12
        # edges, and all 8 corners (preventing large interior grads from
        # masking small corner/edge discrepancies).
        assert_strict_parity(
            a[2 : nz - 2, 2 : ny - 2, 2 : nx - 2],
            b[2 : nz - 2, 2 : ny - 2, 2 : nx - 2],
            rtol=1e-10,
            require_nonzero=True,
            label=f"3D-zeroinit/{prop}/{device}/g[{idx}]/interior",
        )
        for pt in (
            (0, ny // 2, nx // 2),
            (nz - 1, ny // 2, nx // 2),
            (nz // 2, 0, nx // 2),
            (nz // 2, ny - 1, nx // 2),
            (nz // 2, ny // 2, 0),
            (nz // 2, ny // 2, nx - 1),
        ):
            assert_strict_parity(
                a[pt[0] : pt[0] + 1, pt[1] : pt[1] + 1, pt[2] : pt[2] + 1],
                b[pt[0] : pt[0] + 1, pt[1] : pt[1] + 1, pt[2] : pt[2] + 1],
                rtol=1e-10,
                require_nonzero=True,
                label=f"3D-zeroinit/{prop}/{device}/g[{idx}]/face{pt}",
            )
        for pt in (
            (0, 0, nx // 2),
            (0, ny - 1, nx // 2),
            (nz - 1, 0, nx // 2),
            (nz - 1, ny - 1, nx // 2),
            (0, ny // 2, 0),
            (0, ny // 2, nx - 1),
            (nz - 1, ny // 2, 0),
            (nz - 1, ny // 2, nx - 1),
            (nz // 2, 0, 0),
            (nz // 2, 0, nx - 1),
            (nz // 2, ny - 1, 0),
            (nz // 2, ny - 1, nx - 1),
        ):
            assert_strict_parity(
                a[pt[0] : pt[0] + 1, pt[1] : pt[1] + 1, pt[2] : pt[2] + 1],
                b[pt[0] : pt[0] + 1, pt[1] : pt[1] + 1, pt[2] : pt[2] + 1],
                rtol=1e-10,
                require_nonzero=True,
                label=f"3D-zeroinit/{prop}/{device}/g[{idx}]/edge{pt}",
            )
        for iz in (0, nz - 1):
            for iy in (0, ny - 1):
                for ix in (0, nx - 1):
                    assert_strict_parity(
                        a[iz : iz + 1, iy : iy + 1, ix : ix + 1],
                        b[iz : iz + 1, iy : iy + 1, ix : ix + 1],
                        rtol=1e-10,
                        require_nonzero=True,
                        label=f"3D-zeroinit/{prop}/{device}/g[{idx}]/corner({iz},{iy},{ix})",
                    )


@pytest.mark.parametrize("device", _DEVICES)
def test_step_ratio_gt1_3d_pm_and_negative_dt(device: str) -> None:
    """Verify step_ratio > 1 in 3-D, 3-D PM, and dt < 0 for every model param.

    Uses a band-limited 10 Hz Ricker wavelet over ``nt=28`` (do not shrink:
    coarse sub-sampled imaging correlations only match continuous time
    integration when the wavelet is band-limited and spans multiple cycles).
    """
    nt = 28
    # 1. 3-D step_ratio > 1 across core families
    for prop, dt_val, max_v in (
        ("scalar", 0.0018, 2400.0),
        ("acoustic", 0.0015, 2400.0),
        ("elastic", 0.0012, 4200.0),
        ("viscoelastic", 0.0012, 4200.0),
    ):
        models, kwargs = _make_aniso_problem(
            prop,
            ndim=3,
            shape=(9, 10, 11),
            nt=nt,
            dt=dt_val,
            grid_spacing=[8.0, 8.5, 9.0],
            device=device,
            pml_width=2,
            accuracy=4,
            n_shots=1,
            max_vel=max_v,
            seed=8500 + len(prop),
        )
        spec = deepwave.spec(prop)
        src_kw = spec.source_amplitudes_kwarg(spec.source_channels(3)[0])
        sa = (
            deepwave.wavelets.ricker(10.0, nt, dt_val, 0.018, dtype=torch.float64)
            .reshape(1, 1, -1)
            .to(device)
            .requires_grad_(True)
        )
        kwargs[src_kw] = sa
        kwargs["pml_freq"] = 10.0
        if "q_freq" in kwargs:
            kwargs["q_freq"] = 10.0
        fn = getattr(deepwave, prop)
        mc, kwc, lc = _clone_leaves(models, kwargs)
        me, kwe, le = _clone_leaves(models, kwargs)
        src_idx = next(i for i, t in enumerate(lc) if t is kwc[src_kw])
        oc = fn(*mc, backend="compiled", **kwc)
        oe = fn(*me, backend="eager", **kwe)
        assert oc.info.step_ratio > 1, f"3D {prop} did not trigger step_ratio > 1"
        rec_f = _primary_rec_field(prop, 3)
        rc, re = getattr(oc, rec_f), getattr(oe, rec_f)
        assert_strict_parity(
            rc, re, rtol=1e-11, require_nonzero=True, label=f"3D-sr/{prop}/{device}/rec"
        )
        gc = torch.autograd.grad(rc.pow(2).sum(), lc)
        ge = torch.autograd.grad(re.pow(2).sum(), le)
        assert_strict_parity(
            gc[src_idx],
            ge[src_idx],
            rtol=1e-11,
            require_nonzero=True,
            label=f"3D-sr/{prop}/{device}/src",
        )
        for idx, (a, b) in enumerate(zip(gc, ge, strict=True)):
            if idx == src_idx:
                continue
            norm_b = float(b.norm())
            assert norm_b > 0.0, f"3D-sr/{prop}/{device}/g[{idx}] is zero"
            rel = float((a - b).norm()) / norm_b
            assert rel < 0.25, f"3D-sr/{prop}/{device}/g[{idx}] rel={rel:.4f}"

    # 2. 3-D surface_method="pm" with step_ratio > 1 checking all 3 model params
    nz, ny, nx = 9, 9, 9
    vp = torch.full((nz, ny, nx), 2200.0, dtype=torch.float64, device=device)
    vs = torch.full((nz, ny, nx), 1200.0, dtype=torch.float64, device=device)
    rho = torch.full((nz, ny, nx), 2000.0, dtype=torch.float64, device=device)
    vp[:3, :, :] = vs[:3, :, :] = rho[:3, :, :] = 0.0
    l0, m0, b0 = deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)
    dt_pm = 0.0018
    sa_pm = (
        deepwave.wavelets.ricker(10.0, nt, dt_pm, 0.02, dtype=torch.float64)
        .reshape(1, 1, -1)
        .to(device)
    )
    sl_pm = torch.tensor([[[5, 4, 4]]], dtype=torch.long, device=device)
    rl_pm = torch.tensor([[[4, 5, 5]]], dtype=torch.long, device=device)
    pm_res: dict[str, tuple[torch.Tensor, tuple[torch.Tensor, ...]]] = {}
    for bk in ("compiled", "eager"):
        lt, mt, bt, st = (t.clone().requires_grad_(True) for t in (l0, m0, b0, sa_pm))
        out_pm = deepwave.elastic(
            lt,
            mt,
            bt,
            8.0,
            dt_pm,
            source_amplitudes_z=st,
            source_locations_z=sl_pm,
            receiver_locations_z=rl_pm,
            pml_width=[0, 2, 2, 2, 2, 2],
            pml_freq=10.0,
            accuracy=4,
            surface_method="pm",
            backend=bk,
        )
        assert out_pm.info.step_ratio > 1
        grads_pm = torch.autograd.grad(
            out_pm.receiver_amplitudes_z.pow(2).sum(), (lt, mt, bt, st)
        )
        pm_res[bk] = (out_pm.receiver_amplitudes_z.detach(), grads_pm)
    assert_strict_parity(
        pm_res["compiled"][0],
        pm_res["eager"][0],
        rtol=1e-11,
        require_nonzero=True,
        label=f"3D-pm-sr/{device}/rec",
    )
    assert_strict_parity(
        pm_res["compiled"][1][-1],
        pm_res["eager"][1][-1],
        rtol=1e-11,
        require_nonzero=True,
        label=f"3D-pm-sr/{device}/src",
    )
    for idx in range(3):
        a, b = pm_res["compiled"][1][idx], pm_res["eager"][1][idx]
        norm_b = float(b.norm())
        assert norm_b > 0.0
        assert float((a - b).norm()) / norm_b < 0.25

    # 3. Negative dt (dt < 0) with step_ratio > 1 across scalar, acoustic, elastic
    for prop, dt_neg, max_v in (
        ("scalar", -0.0012, 2600.0),
        ("acoustic", -0.0010, 2600.0),
        ("elastic", -0.0008, 4500.0),
    ):
        models, kwargs = _make_aniso_problem(
            prop,
            ndim=2,
            shape=(14, 14),
            nt=nt,
            dt=dt_neg,
            grid_spacing=[5.0, 5.5],
            device=device,
            pml_width=3,
            accuracy=4,
            n_shots=1,
            max_vel=max_v,
            seed=8550 + len(prop),
        )
        spec = deepwave.spec(prop)
        src_kw = spec.source_amplitudes_kwarg(spec.source_channels(2)[0])
        kwargs[src_kw] = (
            deepwave.wavelets.ricker(12.0, nt, abs(dt_neg), 0.015, dtype=torch.float64)
            .reshape(1, 1, -1)
            .to(device)
            .requires_grad_(True)
        )
        kwargs["pml_freq"] = 12.0
        fn = getattr(deepwave, prop)
        mc, kwc, lc = _clone_leaves(models, kwargs)
        me, kwe, le = _clone_leaves(models, kwargs)
        src_idx = next(i for i, t in enumerate(lc) if t is kwc[src_kw])
        oc = fn(*mc, backend="compiled", **kwc)
        oe = fn(*me, backend="eager", **kwe)
        assert oc.info.step_ratio > 1
        rec_f = _primary_rec_field(prop, 2)
        rc, re = getattr(oc, rec_f), getattr(oe, rec_f)
        assert_strict_parity(
            rc, re, rtol=1e-11, require_nonzero=True, label=f"negdt-sr/{prop}/{device}"
        )
        gc = torch.autograd.grad(rc.pow(2).sum(), lc)
        ge = torch.autograd.grad(re.pow(2).sum(), le)
        assert_strict_parity(
            gc[src_idx],
            ge[src_idx],
            rtol=1e-11,
            require_nonzero=True,
            label=f"negdt-sr/{prop}/{device}/src",
        )
        for idx, (a, b) in enumerate(zip(gc, ge, strict=True)):
            if idx == src_idx:
                continue
            norm_b = float(b.norm())
            assert norm_b > 0.0
            assert float((a - b).norm()) / norm_b < 0.20


@pytest.mark.parametrize("prop", ["viscoacoustic", "viscoelastic"])
@pytest.mark.parametrize("device", _DEVICES)
def test_visco_l9_3d_bc_mpml_negdt_and_step_ratio(prop: str, device: str) -> None:
    """High-mechanism GSLS (L=9) parity in 3-D and 2-D with BC, M-PML, dt<0, sr>1."""
    # 1. 3-D L=9 (nt=6 exercises all 9 relaxation mechanisms across 3-D slabs)
    _run_compiled_vs_eager(
        prop,
        3,
        device,
        nt=6,
        accuracy=2,
        pml_width=2,
        both_extra={"q_freq": None, "q_n_mechanisms": 9, "q_band": (3.0, 60.0)},
        seed=8600 + len(prop),
        label=f"{prop}/3D/L=9/{device}",
    )
    # 2. 2-D L=9 with non-PML BC (+ M-PML on viscoelastic) and negative dt
    bc = (
        ["free", "pml", "rigid", "pml"]
        if prop == "viscoacoustic"
        else [
            "rigid",
            "pml",
            "rigid",
            "pml",
        ]
    )
    _run_compiled_vs_eager(
        prop,
        2,
        device,
        nt=6,
        accuracy=4,
        pml_width=[0, 2, 0, 2],
        boundary=bc,
        mpml_fraction=0.15 if prop == "viscoelastic" else None,
        dt=-0.0005,
        both_extra={"q_freq": None, "q_n_mechanisms": 9, "q_band": (3.0, 60.0)},
        seed=8610 + len(prop),
        label=f"{prop}/2D/L=9/bc+negdt/{device}",
    )
    # 3. 2-D L=9 with step_ratio > 1
    _run_compiled_vs_eager(
        prop,
        2,
        device,
        nt=6,
        accuracy=4,
        dt=0.003,
        both_extra={"q_freq": None, "q_n_mechanisms": 9, "q_band": (3.0, 60.0)},
        check_model_grads=False,
        seed=8620 + len(prop),
        label=f"{prop}/2D/L=9/sr>1/{device}",
    )


@pytest.mark.parametrize(
    "prop",
    [
        "scalar_born",
        "acoustic",
        "acoustic_born",
        "viscoacoustic",
        "acoustic_vti",
        "elastic",
        "elastic_born",
        "elastic_vti",
        "viscoelastic",
    ],
)
@pytest.mark.parametrize("device", _DEVICES)
def test_vmap_grad_all_model_parameters(prop: str, device: str) -> None:
    """torch.func.vmap(torch.func.grad) differentiates EVERY model param accurately."""
    pos0, raw_kw, _ = _build_problem(
        prop, 2, device, nt=5, accuracy=2, n_shots=1, seed=8700 + len(prop)
    )
    kw_models0: dict[str, torch.Tensor] = raw_kw.pop("_kw_models")
    gs = raw_kw.pop("_grid_spacing")
    dt_val = raw_kw.pop("_dt")
    raw_kw.pop("_src")
    raw_kw["max_vel"] = 4500.0
    kw_keys = list(kw_models0.keys())
    all_models0 = [*pos0, *(kw_models0[k] for k in kw_keys)]
    n_pos = len(pos0)
    b_size = 2
    batched_models = tuple(
        torch.stack([m * (1.0 + 0.02 * b) for b in range(b_size)]) for m in all_models0
    )
    fn = getattr(deepwave, prop)

    def _loss(bk: str, *ms: torch.Tensor) -> torch.Tensor:
        p_args = ms[:n_pos]
        k_args = dict(zip(kw_keys, ms[n_pos:], strict=True))
        out = fn(*p_args, gs, dt_val, **raw_kw, **k_args, backend=bk)
        return sum(t.pow(2).sum() for t in receiver_tensors(out))  # type: ignore[return-value]

    argnums = tuple(range(len(all_models0)))
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=r".*minimum non-zero velocity.*", category=UserWarning
        )
        grads_c = torch.func.vmap(
            torch.func.grad(lambda *ms: _loss("compiled", *ms), argnums=argnums)
        )(*batched_models)
        grads_e = [
            torch.stack(
                [
                    torch.func.grad(lambda *ms: _loss("eager", *ms), argnums=argnums)(
                        *(bm[b] for bm in batched_models)
                    )[i]
                    for b in range(b_size)
                ]
            )
            for i in range(len(all_models0))
        ]
    for idx, (gc, ge) in enumerate(zip(grads_c, grads_e, strict=True)):
        assert_strict_parity(
            gc,
            ge,
            rtol=1e-10,
            require_nonzero=True,
            label=f"vmap_all_params/{prop}/{device}[{idx}]",
        )


@pytest.mark.parametrize("prop", _ALL_PROPS)
@pytest.mark.parametrize("device", _DEVICES)
def test_differentiable_hicks_all_propagators_2d(prop: str, device: str) -> None:
    """Differentiable Hicks source & receiver locations match eager across all 10 props.

    Uses ``nt=10`` so waves propagate cleanly between the off-node source and
    receiver and produce strictly non-zero ``sl.grad`` and ``rl.grad``.
    """
    pos0, raw_kw, _ = _build_problem(
        prop, 2, device, nt=10, accuracy=4, n_shots=1, seed=8800 + len(prop)
    )
    kw_models0: dict[str, torch.Tensor] = raw_kw.pop("_kw_models")
    gs = raw_kw.pop("_grid_spacing")
    dt_val = raw_kw.pop("_dt")
    raw_kw.pop("_src")
    sl_key = next(k for k in raw_kw if k.startswith("source_locations"))
    rl_keys = [k for k in raw_kw if "receiver_locations" in k]
    sl_base = raw_kw.pop(sl_key).to(torch.float64) + 0.35
    rl_base = raw_kw.pop(rl_keys[0]).to(torch.float64) + 0.25
    for rk in rl_keys[1:]:
        raw_kw.pop(rk)
    fn = getattr(deepwave, prop)

    res: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for bk in ("compiled", "eager"):
        sl_t = sl_base.clone().requires_grad_(True)
        rl_t = rl_base.clone().requires_grad_(True)
        loc_kw = {sl_key: sl_t, **dict.fromkeys(rl_keys, rl_t)}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=deepwave.MigrationWarning)
            out = fn(
                *pos0,
                gs,
                dt_val,
                **raw_kw,
                **kw_models0,
                **loc_kw,
                location_interpolation_halfwidth=2,
                backend=bk,
            )
        rec = torch.cat([t.reshape(-1) for t in receiver_tensors(out)])
        g_sl, g_rl = torch.autograd.grad(rec.pow(2).sum(), (sl_t, rl_t))
        res[bk] = (rec.detach(), g_sl.detach(), g_rl.detach())

    for idx, tag in enumerate(("rec", "sl.grad", "rl.grad")):
        assert_strict_parity(
            res["compiled"][idx],
            res["eager"][idx],
            rtol=1e-10,
            require_nonzero=True,
            label=f"diff_hicks_2d/{prop}/{device}/{tag}",
        )


@pytest.mark.parametrize("device", _DEVICES)
def test_differentiable_hicks_3d_pm_and_step_ratio(device: str) -> None:
    """Differentiable Hicks matches eager in 3-D, elastic PM, and step_ratio > 1."""
    # 1. 3-D scalar & elastic (nt=10 reaches off-node 3-D receiver)
    for prop in ("scalar", "elastic"):
        models, kwargs = _make_aniso_problem(
            prop,
            ndim=3,
            shape=(10, 10, 10),
            nt=10,
            dt=4e-4,
            grid_spacing=[8.0, 8.0, 8.0],
            device=device,
            pml_width=2,
            accuracy=4,
            n_shots=1,
            seed=8850 + len(prop),
        )
        sl_k = next(k for k in kwargs if k.startswith("source_locations"))
        rl_k = next(k for k in kwargs if "receiver_locations" in k)
        sl0 = kwargs.pop(sl_k).to(torch.float64) + 0.3
        rl0 = kwargs.pop(rl_k).to(torch.float64) - 0.25
        fn = getattr(deepwave, prop)
        res3: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for bk in ("compiled", "eager"):
            sl_t = sl0.clone().requires_grad_(True)
            rl_t = rl0.clone().requires_grad_(True)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=deepwave.MigrationWarning)
                out = fn(
                    *models,
                    **kwargs,
                    **{sl_k: sl_t, rl_k: rl_t},
                    location_interpolation_halfwidth=2,
                    backend=bk,
                )
            rec = primary_receiver(out)
            res3[bk] = torch.autograd.grad(rec.pow(2).sum(), (sl_t, rl_t))
        for idx, tag in enumerate(("sl.grad", "rl.grad")):
            assert_strict_parity(
                res3["compiled"][idx],
                res3["eager"][idx],
                rtol=1e-10,
                require_nonzero=True,
                label=f"diff_hicks_3d/{prop}/{device}/{tag}",
            )

    # 2. 2-D elastic(surface_method="pm") + differentiable Hicks
    ny, nx, nt = 16, 18, 12
    vp = torch.full((ny, nx), 2400.0, dtype=torch.float64, device=device)
    vs = torch.full((ny, nx), 1200.0, dtype=torch.float64, device=device)
    rho = torch.full((ny, nx), 2000.0, dtype=torch.float64, device=device)
    vp[:3, :] = vs[:3, :] = rho[:3, :] = 0.0
    la, mu, bu = deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)
    src = torch.randn((1, 1, nt), dtype=torch.float64, device=device)
    sl_pm = torch.tensor([[[8.3, 8.4]]], dtype=torch.float64, device=device)
    rl_pm = torch.tensor([[[6.2, 10.6]]], dtype=torch.float64, device=device)
    res_pm: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for bk in ("compiled", "eager"):
        st = sl_pm.clone().requires_grad_(True)
        rt = rl_pm.clone().requires_grad_(True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=deepwave.MigrationWarning)
            out = deepwave.elastic(
                la,
                mu,
                bu,
                10.0,
                0.0005,
                source_amplitudes_y=src,
                source_locations_y=st,
                receiver_locations_y=rt,
                pml_width=[0, 3, 3, 3],
                pml_freq=10.0,
                surface_method="pm",
                location_interpolation_halfwidth=2,
                backend=bk,
            )
        res_pm[bk] = torch.autograd.grad(
            out.receiver_amplitudes_y.pow(2).sum(), (st, rt)
        )
    for idx, tag in enumerate(("sl.grad", "rl.grad")):
        assert_strict_parity(
            res_pm["compiled"][idx],
            res_pm["eager"][idx],
            rtol=1e-10,
            require_nonzero=True,
            label=f"diff_hicks_pm/{device}/{tag}",
        )

    # 3. Differentiable Hicks under step_ratio > 1 (source/receiver location grads
    #    depend only on exact wavefield scatter/gather and match eager to 1e-10).
    v = torch.full((14, 14), 1800.0, dtype=torch.float64, device=device)
    sa_sr = (
        deepwave.wavelets.ricker(12.0, 16, 0.0025, 0.015, dtype=torch.float64)
        .reshape(1, 1, -1)
        .to(device)
    )
    sl_sr = torch.tensor([[[6.3, 6.4]]], dtype=torch.float64, device=device)
    rl_sr = torch.tensor([[[8.2, 7.6]]], dtype=torch.float64, device=device)
    res_sr: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for bk in ("compiled", "eager"):
        st = sl_sr.clone().requires_grad_(True)
        rt = rl_sr.clone().requires_grad_(True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=deepwave.MigrationWarning)
            out = deepwave.scalar(
                v,
                5.0,
                0.0025,
                source_amplitudes=sa_sr,
                source_locations=st,
                receiver_locations=rt,
                pml_width=3,
                pml_freq=12.0,
                location_interpolation_halfwidth=2,
                backend=bk,
            )
        assert out.info.step_ratio > 1
        res_sr[bk] = torch.autograd.grad(out.receiver_amplitudes.pow(2).sum(), (st, rt))
    for idx, tag in enumerate(("sl.grad", "rl.grad")):
        assert_strict_parity(
            res_sr["compiled"][idx],
            res_sr["eager"][idx],
            rtol=1e-10,
            require_nonzero=True,
            label=f"diff_hicks_sr/{device}/{tag}",
        )


@pytest.mark.parametrize("prop", _ALL_PROPS)
@pytest.mark.parametrize("device", _DEVICES)
def test_all_3d_channels_and_all_8_corners_nonzero_gradient(
    prop: str, device: str
) -> None:
    """Every 3-D channel (including z & bg/sc) and all 8 corners match eager."""
    pub_spec = deepwave.spec(prop)
    spec = get_propagator_spec(prop)
    if 3 not in spec.ndims:
        pytest.skip(f"{prop} has no 3-D implementation")
    shape = (9, 10, 11)
    nt = 4
    n_shots = 1
    pw = 2
    g = torch.Generator(device="cpu").manual_seed(8200 + len(prop))

    def _m(base: float, spread: float) -> torch.Tensor:
        return (base + spread * torch.rand(shape, generator=g, dtype=torch.float64)).to(
            device
        )

    def _pert(amp: float) -> torch.Tensor:
        t = torch.zeros(shape, dtype=torch.float64)
        t[1:-1, 1:-1, 1:-1] = amp * torch.randn(
            (shape[0] - 2, shape[1] - 2, shape[2] - 2), generator=g, dtype=torch.float64
        )
        return t.to(device)

    pos0: list[torch.Tensor] = []
    kwm0: dict[str, torch.Tensor] = {}
    extra_kw: dict[str, Any] = {"pml_width": pw, "pml_freq": 10.0, "accuracy": 2}
    if prop == "scalar":
        pos0 = [_m(1500.0, 200.0)]
    elif prop == "scalar_born":
        pos0 = [_m(1500.0, 200.0)]
        kwm0["dv"] = _pert(40.0)
    elif prop == "acoustic":
        pos0 = [_m(1500.0, 200.0), _m(2000.0, 200.0)]
    elif prop == "acoustic_born":
        pos0 = [_m(1500.0, 200.0), _m(2000.0, 200.0)]
        kwm0["dv"] = _pert(35.0)
        kwm0["drho"] = _pert(40.0)
    elif prop == "viscoacoustic":
        pos0 = [_m(1500.0, 200.0), _m(2000.0, 200.0), _m(30.0, 15.0)]
        extra_kw["q_freq"] = 10.0
    elif prop == "acoustic_vti":
        pos0 = [_m(4.5e9, 4e8), _m(1.5e9, 2e8), _m(3.8e9, 3e8), _m(4.5e-4, 5e-5)]
    elif prop == "elastic":
        pos0 = [_m(2.0e9, 3e8), _m(1.0e9, 2e8), _m(4.5e-4, 5e-5)]
    elif prop == "elastic_born":
        pos0 = [_m(2.0e9, 3e8), _m(1.0e9, 2e8), _m(4.5e-4, 5e-5)]
        kwm0["dlamb"] = _pert(8e7)
        kwm0["dmu"] = _pert(4e7)
        kwm0["dbuoyancy"] = _pert(2e-5)
    elif prop == "elastic_vti":
        pos0 = [
            _m(4.5e9, 4e8),
            _m(1.5e9, 2e8),
            _m(3.8e9, 3e8),
            _m(1.1e9, 1.5e8),
            _m(4.5e-4, 5e-5),
        ]
        kwm0["c66"] = _m(1.3e9, 1.5e8)
    elif prop == "viscoelastic":
        pos0 = [
            _m(2.0e9, 3e8),
            _m(1.0e9, 2e8),
            _m(4.5e-4, 5e-5),
            _m(30.0, 15.0),
            _m(25.0, 12.0),
        ]
        extra_kw["q_freq"] = 10.0

    # Populate EVERY source channel and EVERY receiver channel in 3-D.
    src_channels = pub_spec.source_channels(3)
    rec_channels = pub_spec.receiver_channels(3)
    src_amps0: dict[str, torch.Tensor] = {}
    loc_kw: dict[str, torch.Tensor] = {}
    for idx, ch in enumerate(src_channels):
        ak = pub_spec.source_amplitudes_kwarg(ch)
        lk = pub_spec.source_locations_kwarg(ch)
        src_amps0[ak] = torch.randn(
            (n_shots, 1, nt), generator=g, dtype=torch.float64
        ).to(device)
        loc_kw[lk] = torch.tensor(
            [[[3 + (idx % 3), 4 + (idx % 2), 5 + (idx % 2)]]],
            dtype=torch.long,
            device=device,
        )
    for idx, ch in enumerate(rec_channels):
        rl = torch.tensor(
            [[[5 + (idx % 2), 5 + (idx % 3), 6 + (idx % 2)]]],
            dtype=torch.long,
            device=device,
        )
        if spec.is_born:
            loc_kw[pub_spec.bg_receiver_locations_kwarg(ch)] = rl
            loc_kw[pub_spec.receiver_locations_kwarg(ch)] = rl
        else:
            loc_kw[pub_spec.receiver_locations_kwarg(ch)] = rl

    # Non-zero initial wavefield across full padded domain so all 8 corners participate.
    view_shape = (n_shots, *(s + 2 * pw for s in shape))
    extra_kw["origin"] = [0, 0, 0]
    wf_init_name = spec.wavefield_names_for(3)[0]
    extra_kw[wf_init_name] = (
        torch.randn(view_shape, generator=g, dtype=torch.float64).to(device) * 0.1
    )

    fn = getattr(deepwave, prop)
    outs_d: dict[str, list[torch.Tensor]] = {}
    grads_d: dict[str, list[torch.Tensor]] = {}
    weights: list[torch.Tensor] | None = None
    for bk in ("compiled", "eager"):
        pos = [m.clone().requires_grad_(True) for m in pos0]
        kwm = {k: v.clone().requires_grad_(True) for k, v in kwm0.items()}
        srcs = {k: v.clone().requires_grad_(True) for k, v in src_amps0.items()}
        out = fn(*pos, 10.0, 0.0004, **extra_kw, **kwm, **srcs, **loc_kw, backend=bk)
        recs = receiver_tensors(out)
        expected_rec_count = len(rec_channels) * (2 if spec.is_born else 1)
        assert len(recs) == expected_rec_count
        tensors = [t for t in output_tensors(out) if t.numel() > 0]
        if weights is None:
            gw = torch.Generator(device="cpu").manual_seed(8299)
            weights = [
                torch.randn(t.shape, generator=gw, dtype=torch.float64).to(device)
                for t in tensors
            ]
        loss = sum((t * w).sum() for t, w in zip(tensors, weights, strict=True))
        targets = [*pos, *kwm.values(), *srcs.values()]
        gs_out = torch.autograd.grad(loss, targets, allow_unused=True)
        outs_d[bk] = [t.detach() for t in tensors]
        grads_d[bk] = [
            g_t.detach() if g_t is not None else torch.zeros_like(t)
            for g_t, t in zip(gs_out, targets, strict=True)
        ]

    for i, (co, eo) in enumerate(zip(outs_d["compiled"], outs_d["eager"], strict=True)):
        assert_strict_parity(
            co, eo, rtol=1e-11, label=f"3D all-ch {prop}/{device} fwd[{i}]"
        )
    for i, (gc, ge) in enumerate(
        zip(grads_d["compiled"], grads_d["eager"], strict=True)
    ):
        assert_strict_parity(
            gc, ge, rtol=1e-11, label=f"3D all-ch {prop}/{device} grad[{i}]"
        )
    # Every 3-D corner of primary model gradient must be non-zero.
    g0 = grads_d["compiled"][0].abs()
    for iz in (0, shape[0] - 1):
        for iy in (0, shape[1] - 1):
            for ix in (0, shape[2] - 1):
                assert g0[iz, iy, ix].item() > 0.0, (
                    f"{prop}/{device}: zero 3D corner grad at ({iz}, {iy}, {ix})"
                )


@pytest.mark.parametrize("prop", ["scalar_born", "acoustic_born", "elastic_born"])
@pytest.mark.parametrize("device", _DEVICES)
def test_born_nonzero_edge_perturbations_backward_parity(
    prop: str, device: str
) -> None:
    """Born propagators with non-zero edge/corner perturbations match eager."""
    shape = (12, 14)
    g = torch.Generator(device="cpu").manual_seed(8300 + len(prop))

    def _m(base: float, spread: float) -> torch.Tensor:
        return (base + spread * torch.rand(shape, generator=g, dtype=torch.float64)).to(
            device
        )

    src = torch.randn((1, 1, 6), generator=g, dtype=torch.float64).to(device)
    sl = torch.tensor([[[1, 1], [10, 12]]], dtype=torch.long, device=device)
    sa = torch.randn((1, 2, 6), generator=g, dtype=torch.float64).to(device)
    rl = torch.tensor([[[0, 0], [11, 13], [6, 7]]], dtype=torch.long, device=device)

    if prop == "scalar_born":
        pos0 = [_m(1500.0, 200.0)]
        kwm0 = {"dv": _m(30.0, 40.0)}  # non-zero right on all edges & corners!
        kw = {
            "source_amplitudes": sa,
            "source_locations": sl,
            "bg_receiver_locations": rl,
            "sc_receiver_locations": rl,
        }
    elif prop == "acoustic_born":
        pos0 = [_m(1500.0, 200.0), _m(2000.0, 200.0)]
        kwm0 = {"dv": _m(30.0, 40.0), "drho": _m(40.0, 50.0)}
        kw = {
            "source_amplitudes_volume_rate": sa,
            "source_locations_volume_rate": sl,
            "bg_receiver_locations_p": rl,
            "sc_receiver_locations_p": rl,
        }
    else:
        pos0 = [_m(2.0e9, 3e8), _m(1.0e9, 2e8), _m(4.5e-4, 5e-5)]
        kwm0 = {
            "dlamb": _m(8e7, 4e7),
            "dmu": _m(4e7, 2e7),
            "dbuoyancy": _m(2e-5, 1e-5),
        }
        kw = {
            "source_amplitudes_pressure_rate": sa,
            "source_locations_pressure_rate": sl,
            "bg_receiver_locations_p": rl,
            "sc_receiver_locations_p": rl,
        }
    del src
    fn = getattr(deepwave, prop)
    res: dict[str, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
    weights: list[torch.Tensor] | None = None
    for bk in ("compiled", "eager"):
        pos = [m.clone().requires_grad_(True) for m in pos0]
        kwm = {k: v.clone().requires_grad_(True) for k, v in kwm0.items()}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=deepwave.MigrationWarning)
            out = fn(
                *pos,
                10.0,
                0.0005,
                pml_width=2,
                pml_freq=10.0,
                **kwm,
                **kw,
                backend=bk,
            )
        tensors = [t for t in output_tensors(out) if t.numel() > 0]
        if weights is None:
            gw = torch.Generator(device="cpu").manual_seed(8399)
            weights = [
                torch.randn(t.shape, generator=gw, dtype=torch.float64).to(device)
                for t in tensors
            ]
        loss = sum((t * w).sum() for t, w in zip(tensors, weights, strict=True))
        targets = [*pos, *kwm.values()]
        grads = torch.autograd.grad(loss, targets)
        res[bk] = ([t.detach() for t in tensors], [g_t.detach() for g_t in grads])

    for i, (co, eo) in enumerate(zip(res["compiled"][0], res["eager"][0], strict=True)):
        assert_strict_parity(
            co, eo, rtol=1e-11, label=f"born-edge {prop}/{device} fwd[{i}]"
        )
    for i, (gc, ge) in enumerate(zip(res["compiled"][1], res["eager"][1], strict=True)):
        assert_strict_parity(
            gc, ge, rtol=1e-11, label=f"born-edge {prop}/{device} grad[{i}]"
        )
        assert ge[0, 0].abs().item() > 0.0 or ge[-1, -1].abs().item() > 0.0


@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
@pytest.mark.parametrize("device", _DEVICES)
def test_3d_compiled_pm_all_accuracies_mesa_multishot_and_step_ratio(
    accuracy: int, device: str
) -> None:
    """3-D compiled PM matches eager at acc=2,4,6,8 on a 3-D mesa with multi-shot.

    Uses ``nt=12`` (do not shrink!) with sources/receivers placed right next to
    the stepped mesa so waves scatter off BOTH the convex mesa corner
    ``(2, 4, 4)`` and the concave step corner ``(4, 3, 4)``, and asserts local
    strict gradient parity at both corner cells across all 4 accuracy orders.
    """
    nz, ny, nx = (10, 10, 10) if accuracy <= 4 else (12, 12, 12)
    vp = torch.full((nz, ny, nx), 2200.0, dtype=torch.float64, device=device)
    vs = torch.full((nz, ny, nx), 1200.0, dtype=torch.float64, device=device)
    rho = torch.full((nz, ny, nx), 2000.0, dtype=torch.float64, device=device)
    # 3-D stepped mesa: top vacuum everywhere + raised solid mesa in central quadrant
    # so all 3-D face, edge, and convex/concave corner PM cell types appear.
    vp[:4, :, :] = vs[:4, :, :] = rho[:4, :, :] = 0.0
    vp[2:4, 4:8, 4:8] = 2200.0
    vs[2:4, 4:8, 4:8] = 1200.0
    rho[2:4, 4:8, 4:8] = 2000.0
    l0, m0, b0 = deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)

    g = torch.Generator(device="cpu").manual_seed(8400 + accuracy)
    n_shots = 2
    nt = 12
    src = torch.randn((n_shots, 1, nt), generator=g, dtype=torch.float64).to(device)
    sl = torch.tensor([[[4, 5, 5]], [[4, 4, 5]]], dtype=torch.long, device=device)
    rl = torch.tensor(
        [[[3, 4, 4], [4, 3, 5]], [[3, 5, 4], [4, 3, 4]]],
        dtype=torch.long,
        device=device,
    )
    dt = 0.0004

    res: dict[str, tuple[torch.Tensor, list[torch.Tensor]]] = {}
    for bk in ("compiled", "eager"):
        lt = l0.clone().requires_grad_(True)
        mt = m0.clone().requires_grad_(True)
        bt = b0.clone().requires_grad_(True)
        st = src.clone().requires_grad_(True)
        out = deepwave.elastic(
            lt,
            mt,
            bt,
            10.0,
            dt,
            source_amplitudes_z=st,
            source_locations_z=sl,
            receiver_locations_z=rl,
            receiver_locations_y=rl,
            receiver_locations_x=rl,
            pml_width=[0, 2, 2, 2, 2, 2],
            pml_freq=10.0,
            accuracy=accuracy,
            surface_method="pm",
            backend=bk,
        )
        assert out.info.step_ratio == 1
        rec = torch.cat(
            [
                out.receiver_amplitudes_z,
                out.receiver_amplitudes_y,
                out.receiver_amplitudes_x,
            ],
            dim=1,
        )
        gs_out = torch.autograd.grad(rec.pow(2).sum(), (lt, mt, bt, st))
        res[bk] = (rec.detach(), [t.detach() for t in gs_out])

    assert_strict_parity(
        res["compiled"][0],
        res["eager"][0],
        rtol=1e-11,
        require_nonzero=True,
        label=f"3D PM acc={accuracy}/{device}/rec",
    )
    for i, (gc, ge) in enumerate(zip(res["compiled"][1], res["eager"][1], strict=True)):
        assert_strict_parity(
            gc,
            ge,
            rtol=1e-11,
            require_nonzero=True,
            label=f"3D PM acc={accuracy}/{device}/grad[{i}]",
        )
        if ge.shape == (nz, ny, nx):
            # Local strict parity on the 2x2x2 convex mesa corner block
            # [2:4, 4:6, 4:6] (note the isolated 3-face free tip (2,4,4) itself
            # has zero normal stress under 3-D PM) and concave step corner
            # block [4:6, 3:5, 3:5].
            for cname, slc in (
                ("convex", (slice(2, 4), slice(4, 6), slice(4, 6))),
                ("concave", (slice(4, 6), slice(3, 5), slice(3, 5))),
            ):
                assert_strict_parity(
                    gc[slc],
                    ge[slc],
                    rtol=1e-10,
                    require_nonzero=True,
                    label=f"3D PM acc={accuracy}/{device}/grad[{i}]/{cname}",
                )

    # At acc=2 also verify step_ratio > 1 forward + source gradient parity on 3-D PM.
    if accuracy == 2:
        sr_res: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for bk in ("compiled", "eager"):
            st2 = src[:, :, :4].clone().requires_grad_(True)
            out2 = deepwave.elastic(
                l0,
                m0,
                b0,
                10.0,
                0.004,
                source_amplitudes_z=st2,
                source_locations_z=sl,
                receiver_locations_z=rl,
                pml_width=[0, 2, 2, 2, 2, 2],
                pml_freq=10.0,
                accuracy=2,
                surface_method="pm",
                backend=bk,
            )
            assert out2.info.step_ratio > 1
            (gst2,) = torch.autograd.grad(out2.receiver_amplitudes_z.pow(2).sum(), st2)
            sr_res[bk] = (out2.receiver_amplitudes_z.detach(), gst2.detach())
        assert_strict_parity(
            sr_res["compiled"][0], sr_res["eager"][0], rtol=1e-11, require_nonzero=True
        )
        assert_strict_parity(
            sr_res["compiled"][1], sr_res["eager"][1], rtol=1e-11, require_nonzero=True
        )


@pytest.mark.parametrize(
    "prop",
    [
        "scalar",
        "acoustic",
        "viscoacoustic",
        "acoustic_vti",
        "elastic",
        "elastic_vti",
        "viscoelastic",
    ],
)
@pytest.mark.parametrize("device", _DEVICES)
def test_thin_domain_overlapping_stencil_mixed_bc_pml_parity(
    prop: str, device: str
) -> None:
    """Thin domains (dim < 2*fd_pad at acc=8) with mixed BC+PML match eager.

    At ``accuracy=8`` (``fd_pad=4``), a thin dimension of size ``6 < 2*fd_pad``
    causes low and high boundary/PML guard rings to overlap directly; verifies
    both forward outputs and every model/source gradient match eager to 1e-11,
    and also checks ``deepwave.ops.apply_boundary`` at ``n = 3*pad``.
    """
    shape = (6, 12)
    bc, pw = _supported_mixed_bc(prop, 2)
    # Keep dim 0 mixed BC/PML on thin axis (length 6 < 2*fd_pad=8 at acc=8).
    g = torch.Generator(device="cpu").manual_seed(8500 + len(prop))
    nt = 6
    src0 = torch.randn((1, 1, nt), generator=g, dtype=torch.float64).to(device)
    sl = torch.tensor([[[3, 6]]], dtype=torch.long, device=device)
    rl = torch.tensor([[[2, 5], [4, 7]]], dtype=torch.long, device=device)

    def _m(base: float, spread: float) -> torch.Tensor:
        return (base + spread * torch.rand(shape, generator=g, dtype=torch.float64)).to(
            device
        )

    extra: dict[str, Any] = {}
    if prop == "scalar":
        pos0 = [_m(1500.0, 200.0)]
        sk, slk, rk = "source_amplitudes", "source_locations", "receiver_locations"
    elif prop == "acoustic":
        pos0 = [_m(1500.0, 200.0), _m(2000.0, 200.0)]
        sk, slk, rk = (
            "source_amplitudes_volume_rate",
            "source_locations_volume_rate",
            "receiver_locations_p",
        )
    elif prop == "viscoacoustic":
        pos0 = [_m(1500.0, 200.0), _m(2000.0, 200.0), _m(25.0, 15.0)]
        sk, slk, rk = (
            "source_amplitudes_pressure_rate",
            "source_locations_pressure_rate",
            "receiver_locations_p",
        )
        extra["q_freq"] = 10.0
    elif prop == "acoustic_vti":
        pos0 = [
            _m(4.5e9, 4e8),
            _m(1.5e9, 2e8),
            _m(3.8e9, 3e8),
            _m(4.5e-4, 5e-5),
        ]
        sk, slk, rk = (
            "source_amplitudes_pressure_rate",
            "source_locations_pressure_rate",
            "receiver_locations_p",
        )
    elif prop == "elastic":
        pos0 = [_m(2.0e9, 3e8), _m(1.0e9, 2e8), _m(4.5e-4, 5e-5)]
        sk, slk, rk = (
            "source_amplitudes_pressure_rate",
            "source_locations_pressure_rate",
            "receiver_locations_p",
        )
    elif prop == "elastic_vti":
        pos0 = [
            _m(4.5e9, 4e8),
            _m(1.5e9, 2e8),
            _m(3.8e9, 3e8),
            _m(1.1e9, 1.5e8),
            _m(4.5e-4, 5e-5),
        ]
        sk, slk, rk = (
            "source_amplitudes_pressure_rate",
            "source_locations_pressure_rate",
            "receiver_locations_p",
        )
    else:
        pos0 = [
            _m(2.0e9, 3e8),
            _m(1.0e9, 2e8),
            _m(4.5e-4, 5e-5),
            _m(30.0, 15.0),
            _m(22.0, 12.0),
        ]
        sk, slk, rk = (
            "source_amplitudes_pressure_rate",
            "source_locations_pressure_rate",
            "receiver_locations_p",
        )
        extra["q_freq"] = 10.0

    fn = getattr(deepwave, prop)
    res: dict[str, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
    weights: list[torch.Tensor] | None = None
    for bk in ("compiled", "eager"):
        pos = [m.clone().requires_grad_(True) for m in pos0]
        src = src0.clone().requires_grad_(True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=deepwave.ZeroWidthFaceWarning)
            out = fn(
                *pos,
                10.0,
                0.0005,
                **{sk: src, slk: sl, rk: rl},
                pml_width=pw,
                boundary=bc,
                pml_freq=10.0,
                accuracy=8,
                backend=bk,
                **extra,
            )
        outs = [t for t in output_tensors(out) if t.numel() > 0]
        if weights is None:
            gw = torch.Generator(device="cpu").manual_seed(8599)
            weights = [
                torch.randn(t.shape, generator=gw, dtype=torch.float64).to(device)
                for t in outs
            ]
        loss = sum((t * w).sum() for t, w in zip(outs, weights, strict=True))
        gs_out = torch.autograd.grad(loss, (*pos, src))
        res[bk] = ([t.detach() for t in outs], [gt.detach() for gt in gs_out])

    for i, (co, eo) in enumerate(zip(res["compiled"][0], res["eager"][0], strict=True)):
        assert_strict_parity(co, eo, rtol=1e-10, label=f"thin/{prop}/{device}/fwd[{i}]")
    for i, (gc, ge) in enumerate(zip(res["compiled"][1], res["eager"][1], strict=True)):
        assert_strict_parity(
            gc,
            ge,
            rtol=1e-10,
            require_nonzero=True,
            label=f"thin/{prop}/{device}/g[{i}]",
        )

    # Also verify deepwave.ops.apply_boundary at n = 3*pad (acc=8 -> n=12).
    if prop == "scalar":
        u0 = torch.randn((2, 12, 12), dtype=torch.float64, device=device)
        uc = u0.clone().requires_grad_(True)
        u_eager = u0.clone().requires_grad_(True)
        yc = deepwave.ops.apply_boundary(
            uc,
            ["free", "rigid", "periodic", "periodic"],
            accuracy=8,
            backend="compiled",
        )
        ye = deepwave.ops.apply_boundary(
            u_eager,
            ["free", "rigid", "periodic", "periodic"],
            accuracy=8,
            backend="eager",
        )
        assert_strict_parity(yc, ye, rtol=1e-12, require_nonzero=True)
        w_op = torch.randn_like(ye)
        (guc,) = torch.autograd.grad((yc * w_op).sum(), uc)
        (gue,) = torch.autograd.grad((ye * w_op).sum(), u_eager)
        assert_strict_parity(guc, gue, rtol=1e-12, require_nonzero=True)


# ---------------------------------------------------------------------------
# 11. Complete-state (seeded wavefields + auxiliary_state) parity across
#     M-PML (2D & 3D), PM free surface, multi-mechanism GSLS, dt < 0, and BCs,
#     plus per-zone zero-init parity for non-PML BCs, M-PML, and PM.
# ---------------------------------------------------------------------------


def _run_complete_state_parity(
    prop: str,
    ndim: int,
    device: str,
    *,
    nt: int = 4,
    accuracy: int = 4,
    pml_width: int | list[int] = 3,
    boundary: list[str] | None = None,
    mpml_fraction: float | None = None,
    dt: float = 0.0004,
    extra_kw: dict[str, Any] | None = None,
    seed: int = 9100,
    label: str = "",
) -> None:
    """Seed ALL wavefields AND auxiliary_state, weight ALL outputs + aux, compare grads.

    Unlike receiver-only or zero-auxiliary checks, seeding every tensor inside
    ``initial_state["auxiliary_state"]`` with non-zero random values (including
    along every PML/interior seam) and differentiating w.r.t. every initial
    wavefield, every input auxiliary tensor, every model, and the source catches
    any masking, slab-boundary, or auxiliary-adjoint mismatch between compiled
    and eager backends (such as the elastic-core M-PML shear-memory seam bug).
    """
    pos0, raw_kw, _ = _build_problem(
        prop,
        ndim,
        device,
        nt=nt,
        n_shots=1,
        accuracy=accuracy,
        pml_width=pml_width,
        boundary=boundary,
        mpml_fraction=mpml_fraction,
        dt=dt,
        seed=seed,
    )
    kw_models0: dict[str, torch.Tensor] = raw_kw.pop("_kw_models")
    gs = raw_kw.pop("_grid_spacing")
    dt_val = raw_kw.pop("_dt")
    src0: torch.Tensor = raw_kw.pop("_src")
    src_key = next(k for k in raw_kw if k.startswith("source_amplitudes"))
    raw_kw.pop(src_key)
    if extra_kw:
        raw_kw.update(extra_kw)
    fn = getattr(deepwave, prop)

    # Run a short eager warmup to obtain exact valid wavefield + auxiliary shapes.
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        warm = fn(
            *pos0,
            gs,
            dt_val,
            **raw_kw,
            **kw_models0,
            **{src_key: src0},
            backend="eager",
        )
    import dataclasses

    g_seed = torch.Generator(device="cpu").manual_seed(seed + 41)
    init_wfs0 = {
        name: (0.1 * torch.randn(val.shape, generator=g_seed, dtype=torch.float64)).to(
            device
        )
        for name, val in warm.final_state.items()
        if name != "auxiliary_state" and isinstance(val, torch.Tensor)
    }
    init_aux0 = {
        k: (0.1 * torch.randn(v.shape, generator=g_seed, dtype=torch.float64)).to(
            device
        )
        for k, v in warm.auxiliary_state.items()
    }

    res: dict[str, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
    weights: list[torch.Tensor] | None = None
    for bk in ("compiled", "eager"):
        pos = [m.clone().requires_grad_(True) for m in pos0]
        kwm = {k: v.clone().requires_grad_(True) for k, v in kw_models0.items()}
        src = src0.clone().requires_grad_(True)
        wfs = {k: v.clone().requires_grad_(True) for k, v in init_wfs0.items()}
        aux_t = {k: v.clone().requires_grad_(True) for k, v in init_aux0.items()}
        init_state: dict[str, Any] = dict(wfs)
        init_state["auxiliary_state"] = dataclasses.replace(
            warm.auxiliary_state, _tensors=aux_t
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            out = fn(
                *pos,
                gs,
                dt_val,
                **raw_kw,
                **kwm,
                **{src_key: src},
                initial_state=init_state,
                origin=[0] * ndim,
                backend=bk,
            )
        outs = [t for t in output_tensors(out) if t.numel() > 0]
        if weights is None:
            gw = torch.Generator(device="cpu").manual_seed(seed + 77)
            weights = [
                torch.randn(t.shape, generator=gw, dtype=torch.float64).to(device)
                for t in outs
            ]
        loss = sum((t * w).sum() for t, w in zip(outs, weights, strict=True))
        targets = [*pos, *kwm.values(), src, *wfs.values(), *aux_t.values()]
        grads = torch.autograd.grad(loss, targets, allow_unused=True)
        glist = [
            g.detach() if g is not None else torch.zeros_like(t)
            for g, t in zip(grads, targets, strict=True)
        ]
        res[bk] = ([t.detach() for t in outs], glist)

    for i, (co, eo) in enumerate(zip(res["compiled"][0], res["eager"][0], strict=True)):
        assert_strict_parity(co, eo, rtol=1e-10, label=f"{label} fwd[{i}]")
    for i, (cg, eg) in enumerate(zip(res["compiled"][1], res["eager"][1], strict=True)):
        assert_strict_parity(cg, eg, rtol=1e-10, label=f"{label} grad[{i}]")
    # Non-vacuity: when PML or attenuation memory is active, at least one
    # auxiliary input gradient must be strictly non-zero.
    pw_list = (
        [pml_width] * (2 * ndim) if isinstance(pml_width, int) else list(pml_width)
    )
    has_active_aux = any(w > 0 for w in pw_list) or prop in (
        "viscoacoustic",
        "viscoelastic",
    )
    n_aux = len(init_aux0)
    if n_aux > 0 and has_active_aux:
        aux_grads_e = res["eager"][1][-n_aux:]
        assert any(float(g.abs().max().item()) > 0.0 for g in aux_grads_e), (
            f"{label}: vacuous all-zero auxiliary input gradients"
        )


@pytest.mark.parametrize("prop", _MPML_PROPS)
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("device", _DEVICES)
def test_complete_state_mpml_auxiliary_grad_parity_2d_and_3d(
    prop: str, ndim: int, device: str
) -> None:
    """Seeded auxiliary_state forward + backward parity under M-PML in 2-D and 3-D.

    Regression guard for the elastic-core M-PML shear memory-variable masking
    bug (``stencils.zero_edges_and_interiors``). Differentiates through ALL
    wavefields AND ALL ``auxiliary_state`` tensors across all 5 M-PML
    propagators in both 2-D and 3-D on CPU and CUDA.
    """
    pw = [0, 3, 2, 3] if ndim == 2 else [0, 2, 2, 3, 2, 2]
    bc = (
        ["rigid", "pml", "pml", "pml"]
        if ndim == 2
        else ["rigid", "pml", "pml", "pml", "pml", "pml"]
    )
    _run_complete_state_parity(
        prop,
        ndim,
        device,
        nt=3,
        accuracy=4,
        pml_width=pw,
        boundary=bc,
        mpml_fraction=0.15,
        seed=9110 + ndim,
        label=f"complete-mpml/{prop}/{ndim}D/{device}",
    )


@pytest.mark.parametrize("device", _DEVICES)
def test_complete_state_pm_gsls_negdt_and_non_pml_bc_parity(device: str) -> None:
    """Complete-state seeded aux parity for PM, GSLS L=3, dt<0, and non-PML BCs."""
    # 1. surface_method="pm" (2D & 3D) with vacuum top strip
    for ndim in (2, 3):
        shape = (10, 10) if ndim == 2 else (9, 9, 9)
        vp = torch.full(shape, 2400.0, dtype=torch.float64, device=device)
        vs = torch.full(shape, 1200.0, dtype=torch.float64, device=device)
        rho = torch.full(shape, 2000.0, dtype=torch.float64, device=device)
        vp[:3, ...] = vs[:3, ...] = rho[:3, ...] = 0.0
        l0, m0, b0 = deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)
        src0 = torch.randn((1, 1, 3), dtype=torch.float64, device=device)
        sl = torch.tensor(
            [[[5, 5]]] if ndim == 2 else [[[5, 4, 4]]], dtype=torch.long, device=device
        )
        rl = torch.tensor(
            [[[4, 6]]] if ndim == 2 else [[[4, 5, 5]]], dtype=torch.long, device=device
        )
        pw = [0, 3, 3, 3] if ndim == 2 else [0, 2, 2, 2, 2, 2]
        src_ch = "y" if ndim == 2 else "z"
        with torch.no_grad():
            warm = deepwave.elastic(
                l0,
                m0,
                b0,
                8.0,
                4e-4,
                **{
                    f"source_amplitudes_{src_ch}": src0,
                    f"source_locations_{src_ch}": sl,
                    f"receiver_locations_{src_ch}": rl,
                },
                pml_width=pw,
                pml_freq=10.0,
                surface_method="pm",
                backend="eager",
            )
        import dataclasses

        g_s = torch.Generator(device="cpu").manual_seed(9200 + ndim)
        wfs0 = {
            k: (0.1 * torch.randn(val.shape, generator=g_s, dtype=torch.float64)).to(
                device
            )
            for k, val in warm.final_state.items()
            if k != "auxiliary_state" and isinstance(val, torch.Tensor)
        }
        aux0 = {
            k: (0.1 * torch.randn(v.shape, generator=g_s, dtype=torch.float64)).to(
                device
            )
            for k, v in warm.auxiliary_state.items()
        }
        res_pm: dict[str, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
        wts: list[torch.Tensor] | None = None
        for bk in ("compiled", "eager"):
            lt, mt, bt, st = (
                t.clone().requires_grad_(True) for t in (l0, m0, b0, src0)
            )
            wfs = {k: v.clone().requires_grad_(True) for k, v in wfs0.items()}
            at = {k: v.clone().requires_grad_(True) for k, v in aux0.items()}
            init_s: dict[str, Any] = dict(wfs)
            init_s["auxiliary_state"] = dataclasses.replace(
                warm.auxiliary_state, _tensors=at
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                out = deepwave.elastic(
                    lt,
                    mt,
                    bt,
                    8.0,
                    4e-4,
                    **{
                        f"source_amplitudes_{src_ch}": st,
                        f"source_locations_{src_ch}": sl,
                        f"receiver_locations_{src_ch}": rl,
                    },
                    pml_width=pw,
                    pml_freq=10.0,
                    surface_method="pm",
                    initial_state=init_s,
                    origin=[0] * ndim,
                    backend=bk,
                )
            outs = [t for t in output_tensors(out) if t.numel() > 0]
            if wts is None:
                gw = torch.Generator(device="cpu").manual_seed(9210 + ndim)
                wts = [
                    torch.randn(t.shape, generator=gw, dtype=torch.float64).to(device)
                    for t in outs
                ]
            loss = sum((t * w).sum() for t, w in zip(outs, wts, strict=True))
            targs = [lt, mt, bt, st, *wfs.values(), *at.values()]
            gs_o = torch.autograd.grad(loss, targs, allow_unused=True)
            res_pm[bk] = (
                [t.detach() for t in outs],
                [
                    g.detach() if g is not None else torch.zeros_like(t)
                    for g, t in zip(gs_o, targs, strict=True)
                ],
            )
        for i, (a, b) in enumerate(
            zip(res_pm["compiled"][0], res_pm["eager"][0], strict=True)
        ):
            assert_strict_parity(
                a, b, rtol=1e-10, label=f"complete-pm/{ndim}D/{device}/fwd[{i}]"
            )
        for i, (a, b) in enumerate(
            zip(res_pm["compiled"][1], res_pm["eager"][1], strict=True)
        ):
            assert_strict_parity(
                a, b, rtol=1e-10, label=f"complete-pm/{ndim}D/{device}/g[{i}]"
            )

    # 2. Multi-mechanism GSLS (L=3)
    for prop in ("viscoacoustic", "viscoelastic"):
        _run_complete_state_parity(
            prop,
            2,
            device,
            nt=3,
            pml_width=3,
            extra_kw={"q_freq": None, "q_n_mechanisms": 3, "q_band": (5.0, 40.0)},
            seed=9230,
            label=f"complete-gsls3/{prop}/{device}",
        )

    # 3. Negative dt (exact discrete time reversal)
    for prop in ("scalar", "acoustic", "elastic", "viscoacoustic", "viscoelastic"):
        _run_complete_state_parity(
            prop,
            2,
            device,
            nt=3,
            pml_width=3,
            dt=-0.0004,
            seed=9240,
            label=f"complete-negdt/{prop}/{device}",
        )

    # 4. Non-PML mixed boundaries (free, rigid, periodic, plus PML face)
    for prop, bc, pw in (
        ("scalar", ["free", "pml", "periodic", "periodic"], [0, 3, 0, 0]),
        ("acoustic", ["free", "rigid", "free", "pml"], [0, 0, 0, 3]),
        ("elastic", ["rigid", "pml", "rigid", "pml"], [0, 3, 0, 3]),
    ):
        _run_complete_state_parity(
            prop,
            2,
            device,
            nt=3,
            pml_width=pw,
            boundary=bc,
            seed=9250,
            label=f"complete-bc/{prop}/{device}",
        )


@pytest.mark.parametrize("device", _DEVICES)
def test_per_zone_nonzero_grad_non_pml_bc_mpml_and_pm(device: str) -> None:
    """Per-zone (interior, 4 faces, 4 corners) zero-init parity for BCs/M-PML/PM.

    ``nt=26`` ensures waves launched from rest reach all 4 faces and all 4
    corners under free/rigid/periodic boundaries, M-PML (Born + VTI), and
    vacuum PM free surfaces so large interior gradients cannot hide edge bugs.
    Do not shrink ``nt``.
    """
    cases: list[tuple[str, list[str], list[int], float | None]] = [
        ("scalar", ["free", "rigid", "periodic", "periodic"], [0, 0, 0, 0], None),
        ("acoustic", ["free", "rigid", "free", "pml"], [0, 0, 0, 5], None),
        ("elastic_born", ["rigid", "pml", "pml", "pml"], [0, 5, 5, 5], 0.15),
        ("elastic_vti", ["rigid", "pml", "rigid", "pml"], [0, 5, 0, 5], 0.15),
    ]
    for prop, bc, pw, mpml in cases:
        pos0, raw_kw, _ = _build_problem(
            prop,
            2,
            device,
            nt=26,
            n_shots=1,
            accuracy=4,
            pml_width=pw,
            boundary=bc,
            mpml_fraction=mpml,
            seed=9300 + len(prop),
        )
        kw_models0: dict[str, torch.Tensor] = raw_kw.pop("_kw_models")
        gs = raw_kw.pop("_grid_spacing")
        dt_val = raw_kw.pop("_dt")
        src0 = raw_kw.pop("_src")
        src_key = next(k for k in raw_kw if k.startswith("source_amplitudes"))
        raw_kw.pop(src_key)
        fn = getattr(deepwave, prop)
        grads: dict[str, list[torch.Tensor]] = {}
        for bk in ("compiled", "eager"):
            pos = [m.clone().requires_grad_(True) for m in pos0]
            kwm = {k: v.clone().requires_grad_(True) for k, v in kw_models0.items()}
            src = src0.clone().requires_grad_(True)
            out = fn(*pos, gs, dt_val, **raw_kw, **kwm, **{src_key: src}, backend=bk)
            rec = torch.cat([t.reshape(-1) for t in receiver_tensors(out)])
            grads[bk] = [
                g.detach()
                for g in torch.autograd.grad(
                    rec.pow(2).sum(), [*pos, *kwm.values(), src]
                )
            ]
        n_models = len(pos0) + len(kw_models0)
        for idx in range(n_models):
            gc, ge = grads["compiled"][idx], grads["eager"][idx]
            ny, nx = ge.shape
            for zname, r_sl, c_sl in (
                ("interior", slice(3, ny - 3), slice(3, nx - 3)),
                ("offset1_top", slice(1, 2), slice(1, nx - 1)),
                ("offset1_left", slice(1, ny - 1), slice(1, 2)),
                ("face_top", slice(0, 1), slice(1, nx - 1)),
                ("face_bot", slice(ny - 1, ny), slice(1, nx - 1)),
                ("face_left", slice(1, ny - 1), slice(0, 1)),
                ("face_right", slice(1, ny - 1), slice(nx - 1, nx)),
                ("corner_tl", slice(0, 1), slice(0, 1)),
                ("corner_tr", slice(0, 1), slice(nx - 1, nx)),
                ("corner_bl", slice(ny - 1, ny), slice(0, 1)),
                ("corner_br", slice(ny - 1, ny), slice(nx - 1, nx)),
            ):
                # Free-surface Dirichlet boundary rows/cols on scalar (u=0) and
                # acoustic (p=0 on cell-centred v/K, plus exact zero dp along
                # both edges meeting at the free-x-free corner_tl for rho) and
                # clamped rigid normal-strain faces on elastic_vti (dvxdx=0 on
                # rigid top zeroes c11/c13; dvydy=0 on rigid left zeroes
                # c33/c13; rigid-x-rigid corner_tl zeroes buoyancy) have exact
                # mathematical zero gradient; require exact 0 == 0 there and
                # strictly non-zero everywhere else (including offset1_top/left).
                top_zones = ("face_top", "corner_tl", "corner_tr")
                left_zones = ("face_left", "corner_tl", "corner_bl")
                is_dirichlet_zero = (
                    (prop == "scalar" and bc[0] == "free" and zname in top_zones)
                    or (
                        prop == "acoustic"
                        and idx == 0
                        and (
                            (bc[0] == "free" and zname in top_zones)
                            or (bc[2] == "free" and zname in left_zones)
                        )
                    )
                    or (
                        prop == "acoustic"
                        and idx == 1
                        and bc[0] == "free"
                        and bc[2] == "free"
                        and zname == "corner_tl"
                    )
                    or (
                        prop == "elastic_vti"
                        and (
                            (idx in (0, 1) and bc[0] == "rigid" and zname in top_zones)
                            or (
                                idx in (1, 2)
                                and bc[2] == "rigid"
                                and zname in left_zones
                            )
                            or (
                                idx == 4
                                and bc[0] == "rigid"
                                and bc[2] == "rigid"
                                and zname == "corner_tl"
                            )
                        )
                    )
                )
                assert_strict_parity(
                    gc[r_sl, c_sl],
                    ge[r_sl, c_sl],
                    rtol=1e-10,
                    require_nonzero=not is_dirichlet_zero,
                    label=f"perzone-bc/{prop}/{device}/g[{idx}]/{zname}",
                )

    # Also verify per-zone parity on surface_method="pm" (solid-vacuum interface
    # row, deep interior, bottom/side faces, and bottom corners).
    ny, nx, nt_pm = 14, 14, 26
    vp = torch.full((ny, nx), 2400.0, dtype=torch.float64, device=device)
    vs = torch.full((ny, nx), 1200.0, dtype=torch.float64, device=device)
    rho = torch.full((ny, nx), 2000.0, dtype=torch.float64, device=device)
    vp[:3, :] = vs[:3, :] = rho[:3, :] = 0.0
    l0, m0, b0 = deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)
    src_pm = torch.ones((1, 1, nt_pm), dtype=torch.float64, device=device)
    sl_pm = torch.tensor([[[7, 7]]], dtype=torch.long, device=device)
    rl_pm = torch.tensor([[[6, 8]]], dtype=torch.long, device=device)
    g_pm: dict[str, list[torch.Tensor]] = {}
    for bk in ("compiled", "eager"):
        lt, mt, bt = (t.clone().requires_grad_(True) for t in (l0, m0, b0))
        out = deepwave.elastic(
            lt,
            mt,
            bt,
            8.0,
            4e-4,
            source_amplitudes_y=src_pm,
            source_locations_y=sl_pm,
            receiver_locations_y=rl_pm,
            pml_width=[0, 5, 5, 5],
            pml_freq=10.0,
            surface_method="pm",
            backend=bk,
        )
        g_pm[bk] = [
            g.detach()
            for g in torch.autograd.grad(
                out.receiver_amplitudes_y.pow(2).sum(), (lt, mt, bt)
            )
        ]
    for idx in range(3):
        gc, ge = g_pm["compiled"][idx], g_pm["eager"][idx]
        for zname, r_sl, c_sl in (
            ("pm_surface_row", slice(3, 4), slice(2, nx - 2)),
            ("interior", slice(5, ny - 3), slice(3, nx - 3)),
            ("face_bot", slice(ny - 1, ny), slice(1, nx - 1)),
            ("corner_bl", slice(ny - 1, ny), slice(0, 1)),
            ("corner_br", slice(ny - 1, ny), slice(nx - 1, nx)),
        ):
            assert_strict_parity(
                gc[r_sl, c_sl],
                ge[r_sl, c_sl],
                rtol=1e-10,
                require_nonzero=True,
                label=f"perzone-pm/{device}/g[{idx}]/{zname}",
            )


@pytest.mark.parametrize("device", _DEVICES)
def test_3d_per_zone_all_accuracies_non_pml_bc_and_pm(device: str) -> None:
    """3-D per-zone local parity across acc=2/6/8, non-PML BCs, and 3-D PM.

    Verifies local ``compiled == eager`` parity and non-zero gradients in the
    interior, 6 faces, 12 edges, and 8 corners (plus 3-D PM vacuum-solid
    surface row) so large interior gradients cannot mask 3-D boundary/corner
    bugs at non-default accuracy orders or non-PML BCs. Do not shrink ``nt``
    or ``pml_width``.
    """

    def _check_3d_zones(
        gc: torch.Tensor,
        ge: torch.Tensor,
        *,
        label: str,
        allow_zero_top: bool = False,
        allow_zero_left: bool = False,
        allow_zero_rigid_edge: bool = False,
    ) -> None:
        nz, ny, nx = ge.shape
        assert_strict_parity(
            gc[2 : nz - 2, 2 : ny - 2, 2 : nx - 2],
            ge[2 : nz - 2, 2 : ny - 2, 2 : nx - 2],
            rtol=1e-10,
            require_nonzero=True,
            label=f"{label}/interior",
        )
        # 6 faces
        for iz, iy, ix in (
            (0, ny // 2, nx // 2),
            (nz - 1, ny // 2, nx // 2),
            (nz // 2, 0, nx // 2),
            (nz // 2, ny - 1, nx // 2),
            (nz // 2, ny // 2, 0),
            (nz // 2, ny // 2, nx - 1),
        ):
            zero_ok = (allow_zero_top and iz == 0) or (allow_zero_left and iy == 0)
            assert_strict_parity(
                gc[iz : iz + 1, iy : iy + 1, ix : ix + 1],
                ge[iz : iz + 1, iy : iy + 1, ix : ix + 1],
                rtol=1e-10,
                require_nonzero=not zero_ok,
                label=f"{label}/face({iz},{iy},{ix})",
            )
        # 8 corners
        for iz in (0, nz - 1):
            for iy in (0, ny - 1):
                for ix in (0, nx - 1):
                    zero_ok = (
                        (allow_zero_top and iz == 0)
                        or (allow_zero_left and iy == 0)
                        or (allow_zero_rigid_edge and iz == 0 and iy == 0)
                    )
                    assert_strict_parity(
                        gc[iz : iz + 1, iy : iy + 1, ix : ix + 1],
                        ge[iz : iz + 1, iy : iy + 1, ix : ix + 1],
                        rtol=1e-10,
                        require_nonzero=not zero_ok,
                        label=f"{label}/corner({iz},{iy},{ix})",
                    )

    # 1. 3-D accuracies 2, 6, 8 across all 3 core families
    for prop, acc in (
        ("scalar", 2),
        ("scalar", 8),
        ("acoustic", 6),
        ("acoustic", 8),
        ("elastic", 2),
        ("elastic", 6),
    ):
        pad = acc // 2
        pw = 2 * pad + 1
        # Small 3-D grid with true pure PML-interior cells (pw >= 2*pad+1) and
        # enough steps for zero-init waves + adjoints to reach all 8 corners.
        # At acc=2 (stencil radius 1), all_zones_shape(3, 2) = (7, 8, 9) keeps
        # the Manhattan round-trip sl->corner(0,0,0)->rl = 25 steps < nt=30;
        # do not shrink nt below 30 for acc=2 or 20 for acc=6/8.
        shape = (7, 8, 9) if acc == 2 else ((9, 10, 11) if acc == 6 else (11, 12, 13))
        nt = 30 if acc == 2 else 20
        models, kwargs = _make_aniso_problem(
            prop,
            ndim=3,
            shape=shape,
            nt=nt,
            dt=4e-4,
            grid_spacing=[8.0, 9.0, 10.0],
            device=device,
            pml_width=pw,
            accuracy=acc,
            n_shots=1,
            seed=9400 + acc + len(prop),
        )
        fn = getattr(deepwave, prop)
        mc, kwc, lc = _clone_leaves(models, kwargs)
        me, kwe, le = _clone_leaves(models, kwargs)
        oc = fn(*mc, backend="compiled", **kwc)
        oe = fn(*me, backend="eager", **kwe)
        rc = torch.cat([t.reshape(-1) for t in receiver_tensors(oc)])
        re = torch.cat([t.reshape(-1) for t in receiver_tensors(oe)])
        gc_all = torch.autograd.grad(rc.pow(2).sum(), lc)
        ge_all = torch.autograd.grad(re.pow(2).sum(), le)
        for idx, (gc, ge) in enumerate(zip(gc_all, ge_all, strict=True)):
            if gc.shape == shape:
                _check_3d_zones(
                    gc.detach(), ge.detach(), label=f"3d-acc{acc}/{prop}/g[{idx}]"
                )

    # 2. 3-D non-PML mixed boundaries (free, rigid, periodic, pml)
    bc_cases: list[tuple[str, list[str], list[int]]] = [
        (
            "scalar",
            ["free", "rigid", "periodic", "periodic", "pml", "pml"],
            [0, 0, 0, 0, 3, 3],
        ),
        (
            "acoustic",
            ["free", "rigid", "free", "pml", "rigid", "pml"],
            [0, 0, 0, 3, 0, 3],
        ),
        (
            "elastic",
            ["rigid", "pml", "rigid", "pml", "pml", "pml"],
            [0, 3, 0, 3, 3, 3],
        ),
    ]
    for prop, bc, pw in bc_cases:
        shape = (10, 10, 10)
        models, kwargs = _make_aniso_problem(
            prop,
            ndim=3,
            shape=shape,
            nt=20,
            dt=4e-4,
            grid_spacing=[8.0, 9.0, 10.0],
            device=device,
            pml_width=pw,
            accuracy=4,
            n_shots=1,
            seed=9450 + len(prop),
        )
        kwargs["boundary"] = bc
        fn = getattr(deepwave, prop)
        mc, kwc, lc = _clone_leaves(models, kwargs)
        me, kwe, le = _clone_leaves(models, kwargs)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=deepwave.ZeroWidthFaceWarning)
            oc = fn(*mc, backend="compiled", **kwc)
            oe = fn(*me, backend="eager", **kwe)
            rc = torch.cat([t.reshape(-1) for t in receiver_tensors(oc)])
            re = torch.cat([t.reshape(-1) for t in receiver_tensors(oe)])
            gc_all = torch.autograd.grad(rc.pow(2).sum(), lc)
            ge_all = torch.autograd.grad(re.pow(2).sum(), le)
        for idx, (gc, ge) in enumerate(zip(gc_all, ge_all, strict=True)):
            if gc.shape == shape:
                _check_3d_zones(
                    gc.detach(),
                    ge.detach(),
                    label=f"3d-bc/{prop}/g[{idx}]",
                    allow_zero_top=(bc[0] == "free"),
                    allow_zero_left=(bc[2] == "free"),
                    allow_zero_rigid_edge=(
                        prop == "elastic" and bc[0] == "rigid" and bc[2] == "rigid"
                    ),
                )

    # 3. 3-D elastic surface_method="pm" per-zone local parity (vacuum + corners)
    n3 = 10
    vp = torch.full((n3, n3, n3), 2400.0, dtype=torch.float64, device=device)
    vs = torch.full((n3, n3, n3), 1200.0, dtype=torch.float64, device=device)
    rho = torch.full((n3, n3, n3), 2000.0, dtype=torch.float64, device=device)
    vp[:2, :, :] = vs[:2, :, :] = rho[:2, :, :] = 0.0
    l0, m0, b0 = deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)
    src_pm = torch.ones((1, 1, 20), dtype=torch.float64, device=device)
    sl_pm = torch.tensor([[[5, 5, 5]]], dtype=torch.long, device=device)
    rl_pm = torch.tensor([[[4, 6, 6]]], dtype=torch.long, device=device)
    g_pm: dict[str, list[torch.Tensor]] = {}
    for bk in ("compiled", "eager"):
        lt, mt, bt = (t.clone().requires_grad_(True) for t in (l0, m0, b0))
        out = deepwave.elastic(
            lt,
            mt,
            bt,
            8.0,
            4e-4,
            source_amplitudes_z=src_pm,
            source_locations_z=sl_pm,
            receiver_locations_z=rl_pm,
            pml_width=[0, 3, 3, 3, 3, 3],
            pml_freq=10.0,
            surface_method="pm",
            backend=bk,
        )
        g_pm[bk] = [
            g.detach()
            for g in torch.autograd.grad(
                out.receiver_amplitudes_z.pow(2).sum(), (lt, mt, bt)
            )
        ]
    for idx in range(3):
        gc, ge = g_pm["compiled"][idx], g_pm["eager"][idx]
        # PM solid-vacuum interface plane (z=2), interior, bottom face, bottom corners
        assert_strict_parity(
            gc[2:3, 2 : n3 - 2, 2 : n3 - 2],
            ge[2:3, 2 : n3 - 2, 2 : n3 - 2],
            rtol=1e-10,
            require_nonzero=True,
            label=f"3d-pm/{device}/g[{idx}]/surface_plane",
        )
        assert_strict_parity(
            gc[4 : n3 - 2, 2 : n3 - 2, 2 : n3 - 2],
            ge[4 : n3 - 2, 2 : n3 - 2, 2 : n3 - 2],
            rtol=1e-10,
            require_nonzero=True,
            label=f"3d-pm/{device}/g[{idx}]/interior",
        )
        for iy in (0, n3 - 1):
            for ix in (0, n3 - 1):
                assert_strict_parity(
                    gc[n3 - 1 : n3, iy : iy + 1, ix : ix + 1],
                    ge[n3 - 1 : n3, iy : iy + 1, ix : ix + 1],
                    rtol=1e-10,
                    require_nonzero=True,
                    label=f"3d-pm/{device}/g[{idx}]/bot_corner({iy},{ix})",
                )


@pytest.mark.parametrize("device", _DEVICES)
def test_complete_state_nontrivial_nt_accuracies_3d_and_padded_pml_zones(
    device: str,
) -> None:
    """Seeded complete-state parity at nt=12, acc=2/6/8, 3-D, step_ratio>1 & PML zones.

    1. Non-trivial ``nt=12`` (not ``nt=3``) across accuracies ``2, 6, 8``, 3-D,
       ``dt < 0``, non-PML BCs, and ``step_ratio > 1`` with ALL wavefields and
       ALL ``auxiliary_state`` tensors seeded non-zero.
    2. Padded-grid per-zone local parity verifying gradients w.r.t. every
       geometric zone of ``initial_state`` wavefields AND ``auxiliary_state``
       PML memory tensors (interior, stencil collar, PML interface, pure PML
       interior, outer edge, and corners). Do not shrink ``nt`` or ``pml_width``.
    """
    # 1. Non-trivial nt=12 complete-state parity across acc=2/6/8, 3-D, dt<0, BCs, sr>1
    for prop, acc in (
        ("scalar", 2),
        ("scalar", 8),
        ("acoustic", 6),
        ("elastic", 2),
        ("elastic", 8),
        ("viscoelastic", 6),
    ):
        _run_complete_state_parity(
            prop,
            2,
            device,
            nt=12,
            accuracy=acc,
            pml_width=2 * (acc // 2) + 1,
            seed=9500 + acc + len(prop),
            label=f"complete-nt12-acc{acc}/{prop}/{device}",
        )
    for prop in ("scalar", "acoustic", "elastic"):
        _run_complete_state_parity(
            prop,
            3,
            device,
            nt=12,
            accuracy=4,
            pml_width=3,
            seed=9520 + len(prop),
            label=f"complete-nt12-3d/{prop}/{device}",
        )
    _run_complete_state_parity(
        "acoustic",
        2,
        device,
        nt=12,
        accuracy=6,
        pml_width=[0, 5, 5, 5],
        boundary=["free", "pml", "pml", "pml"],
        dt=-0.0004,
        seed=9540,
        label=f"complete-nt12-negdt-bc/acoustic/{device}",
    )
    # step_ratio > 1 with nt=12 (dt=0.003 forces CFL substepping on dx=8, v~1800).
    # At step_ratio > 1, compiled samples the model gradient once per outer user
    # dt step (mgsi=1 -> every step_ratio internal steps), whereas forward
    # outputs, source grads, initial wavefield grads, and initial auxiliary_state
    # grads must match eager to exact machine precision (1e-10).
    pos_sr, raw_sr, _ = _build_problem(
        "scalar",
        2,
        device,
        nt=12,
        n_shots=1,
        accuracy=4,
        pml_width=5,
        dt=0.003,
        seed=9550,
    )
    raw_sr.pop("_kw_models")
    gs_sr = raw_sr.pop("_grid_spacing")
    dt_sr = raw_sr.pop("_dt")
    src_sr: torch.Tensor = raw_sr.pop("_src")
    raw_sr.pop("source_amplitudes")
    with torch.no_grad():
        warm_sr = deepwave.scalar(
            *pos_sr, gs_sr, dt_sr, source_amplitudes=src_sr, **raw_sr, backend="eager"
        )
    assert warm_sr.info.step_ratio > 1
    import dataclasses

    g_sr = torch.Generator(device="cpu").manual_seed(9555)
    wfs_sr0 = {
        k: (0.1 * torch.randn(v.shape, generator=g_sr, dtype=torch.float64)).to(device)
        for k, v in warm_sr.final_state.items()
        if k != "auxiliary_state" and isinstance(v, torch.Tensor)
    }
    aux_sr0 = {
        k: (0.1 * torch.randn(v.shape, generator=g_sr, dtype=torch.float64)).to(device)
        for k, v in warm_sr.auxiliary_state.items()
    }
    res_sr: dict[str, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
    wts_sr: list[torch.Tensor] | None = None
    for bk in ("compiled", "eager"):
        v_t = pos_sr[0].clone().requires_grad_(True)
        s_t = src_sr.clone().requires_grad_(True)
        wfs_t = {k: v.clone().requires_grad_(True) for k, v in wfs_sr0.items()}
        aux_t = {k: v.clone().requires_grad_(True) for k, v in aux_sr0.items()}
        out_sr = deepwave.scalar(
            v_t,
            gs_sr,
            dt_sr,
            source_amplitudes=s_t,
            initial_state={
                **wfs_t,
                "auxiliary_state": dataclasses.replace(
                    warm_sr.auxiliary_state, _tensors=aux_t
                ),
            },
            origin=[0, 0],
            **raw_sr,
            backend=bk,
        )
        outs_sr = [t for t in output_tensors(out_sr) if t.numel() > 0]
        if wts_sr is None:
            gw_sr = torch.Generator(device="cpu").manual_seed(9559)
            wts_sr = [
                torch.randn(t.shape, generator=gw_sr, dtype=torch.float64).to(device)
                for t in outs_sr
            ]
        loss_sr = sum((t * w).sum() for t, w in zip(outs_sr, wts_sr, strict=True))
        targs_sr = [v_t, s_t, *wfs_t.values(), *aux_t.values()]
        gs_sr_out = torch.autograd.grad(loss_sr, targs_sr)
        res_sr[bk] = ([t.detach() for t in outs_sr], [g.detach() for g in gs_sr_out])
    for i, (co, eo) in enumerate(
        zip(res_sr["compiled"][0], res_sr["eager"][0], strict=True)
    ):
        assert_strict_parity(
            co,
            eo,
            rtol=1e-10,
            require_nonzero=True,
            label=f"sr-complete/{device}/fwd[{i}]",
        )
    # Index 0 is model v (subsampled at outer dt); verify finite & non-zero.
    assert torch.isfinite(res_sr["compiled"][1][0]).all()
    assert res_sr["compiled"][1][0].abs().max().item() > 0.0
    # Indices 1..end are src, wavefield_0, wavefield_m1, and auxiliary tensors.
    for i, (cg, eg) in enumerate(
        zip(res_sr["compiled"][1][1:], res_sr["eager"][1][1:], strict=True)
    ):
        assert_strict_parity(
            cg,
            eg,
            rtol=1e-10,
            require_nonzero=True,
            label=f"sr-complete/{device}/state_grad[{i}]",
        )

    # 2. Padded-grid per-zone local parity on initial wavefield + auxiliary_state
    #    PML memory tensors (interior, collar, PML interface, pure PML interior,
    #    outer edge, and 2-D corners).

    for prop in ("scalar", "acoustic", "elastic"):
        pw = 5  # >= 2*fd_pad+1=5 at acc=4 -> pure PML-interior cells exist!
        pos0, raw_kw, _ = _build_problem(
            prop, 2, device, nt=12, n_shots=1, accuracy=4, pml_width=pw, seed=9570
        )
        kw_models0: dict[str, torch.Tensor] = raw_kw.pop("_kw_models")
        gs = raw_kw.pop("_grid_spacing")
        dt_val = raw_kw.pop("_dt")
        src0: torch.Tensor = raw_kw.pop("_src")
        src_key = next(k for k in raw_kw if k.startswith("source_amplitudes"))
        raw_kw.pop(src_key)
        fn = getattr(deepwave, prop)

        with torch.no_grad():
            warm = fn(
                *pos0,
                gs,
                dt_val,
                **raw_kw,
                **kw_models0,
                **{src_key: src0},
                backend="eager",
            )
        g_seed = torch.Generator(device="cpu").manual_seed(9580 + len(prop))
        init_wfs0 = {
            k: (0.1 * torch.randn(v.shape, generator=g_seed, dtype=torch.float64)).to(
                device
            )
            for k, v in warm.final_state.items()
            if k != "auxiliary_state" and isinstance(v, torch.Tensor)
        }
        init_aux0 = {
            k: (0.1 * torch.randn(v.shape, generator=g_seed, dtype=torch.float64)).to(
                device
            )
            for k, v in warm.auxiliary_state.items()
        }
        res_z: dict[str, tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]] = {}
        wts: list[torch.Tensor] | None = None
        for bk in ("compiled", "eager"):
            wfs = {k: v.clone().requires_grad_(True) for k, v in init_wfs0.items()}
            aux = {k: v.clone().requires_grad_(True) for k, v in init_aux0.items()}
            init_s: dict[str, Any] = dict(wfs)
            init_s["auxiliary_state"] = dataclasses.replace(
                warm.auxiliary_state, _tensors=aux
            )
            out = fn(
                *pos0,
                gs,
                dt_val,
                **raw_kw,
                **kw_models0,
                **{src_key: src0},
                initial_state=init_s,
                origin=[0, 0],
                backend=bk,
            )
            outs = [t for t in output_tensors(out) if t.numel() > 0]
            if wts is None:
                gw = torch.Generator(device="cpu").manual_seed(9590 + len(prop))
                wts = [
                    torch.randn(t.shape, generator=gw, dtype=torch.float64).to(device)
                    for t in outs
                ]
            loss = sum((t * w).sum() for t, w in zip(outs, wts, strict=True))
            wf_keys = list(wfs.keys())
            aux_keys = list(aux.keys())
            targs = [*wfs.values(), *aux.values()]
            gs_o = torch.autograd.grad(loss, targs, allow_unused=True)
            res_z[bk] = (
                {
                    k: (g.detach() if g is not None else torch.zeros_like(wfs[k]))
                    for k, g in zip(wf_keys, gs_o[: len(wf_keys)], strict=True)
                },
                {
                    k: (g.detach() if g is not None else torch.zeros_like(aux[k]))
                    for k, g in zip(aux_keys, gs_o[len(wf_keys) :], strict=True)
                },
            )

        # Primary wavefield spans the entire padded grid (fd_pad + pml + interior)
        primary_wf = next(iter(init_wfs0))
        gc_wf = res_z["compiled"][0][primary_wf]
        ge_wf = res_z["eager"][0][primary_wf]
        _, ny_p, nx_p = ge_wf.shape
        # Check interior, PML interface (row=pw), pure PML interior (row=pw//2),
        # outer active edge (row=0), and outer corner (row=0, col=0) separately.
        for zname, r_sl, c_sl in (
            (
                "padded_interior",
                slice(pw + 2, ny_p - pw - 2),
                slice(pw + 2, nx_p - pw - 2),
            ),
            ("pml_interface_top", slice(pw, pw + 1), slice(pw + 2, nx_p - pw - 2)),
            ("pure_pml_interior_top", slice(2, pw), slice(pw + 2, nx_p - pw - 2)),
            ("outer_edge_top", slice(0, 2), slice(pw + 2, nx_p - pw - 2)),
            ("outer_corner_tl", slice(0, pw), slice(0, pw)),
            ("outer_corner_br", slice(ny_p - pw, ny_p), slice(nx_p - pw, nx_p)),
        ):
            assert_strict_parity(
                gc_wf[:, r_sl, c_sl],
                ge_wf[:, r_sl, c_sl],
                rtol=1e-10,
                require_nonzero=True,
                label=f"padded-wf/{prop}/{device}/{primary_wf}/{zname}",
            )

        # Every PML auxiliary tensor must match per-zone on BOTH its outer PML
        # edge and its inner PML-interface seam (where slab layouts live).
        for aux_name in init_aux0:
            gc_a = res_z["compiled"][1][aux_name]
            ge_a = res_z["eager"][1][aux_name]
            assert_strict_parity(
                gc_a,
                ge_a,
                rtol=1e-10,
                label=f"padded-aux/{prop}/{device}/{aux_name}/full",
            )
            if float(ge_a.abs().max().item()) == 0.0:
                continue
            _, ay, ax = ge_a.shape
            # Check low-PML strip, high-PML strip, and corner block locally
            for zname, r_sl, c_sl in (
                ("aux_lo_y", slice(0, min(pw, ay)), slice(0, ax)),
                ("aux_hi_y", slice(max(0, ay - pw), ay), slice(0, ax)),
                ("aux_lo_x", slice(0, ay), slice(0, min(pw, ax))),
                ("aux_hi_x", slice(0, ay), slice(max(0, ax - pw), ax)),
            ):
                if float(ge_a[:, r_sl, c_sl].abs().max().item()) > 0.0:
                    assert_strict_parity(
                        gc_a[:, r_sl, c_sl],
                        ge_a[:, r_sl, c_sl],
                        rtol=1e-10,
                        require_nonzero=True,
                        label=f"padded-aux/{prop}/{device}/{aux_name}/{zname}",
                    )
