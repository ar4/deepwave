"""Unit tests for ``deepwave._engine`` helpers and ``deepwave.common``."""

from __future__ import annotations

import inspect
import warnings

import pytest
import torch

import deepwave
from deepwave._engine import discretise, survey_prep, validation
from deepwave._engine.discretise import (
    _critical_courant_number,
    cfl_condition_n,
    infer_pml_freq,
)


def test_get_n_batch_cases() -> None:
    """get_n_batch infers batch size from locations/wavefields and rejects bad ones."""
    loc = torch.zeros((3, 2, 2), dtype=torch.long)
    wf = torch.zeros((3, 8, 8))
    assert survey_prep.get_n_batch([loc], [None]) == 3
    assert survey_prep.get_n_batch([None], [wf]) == 3
    assert survey_prep.get_n_batch([loc], [wf]) == 3
    assert (
        survey_prep.get_n_batch([torch.empty((0, 1, 2), dtype=torch.long)], [None]) == 0
    )

    with pytest.raises(deepwave.DeepwaveRuntimeError):
        survey_prep.get_n_batch([None], [None])


def test_set_grid_spacing_and_accuracy_and_pml_width() -> None:
    """Grid spacing, accuracy, and pml_width normalise values and reject bad inputs."""
    assert discretise.set_grid_spacing(5.0, 2) == [5.0, 5.0]
    assert discretise.set_grid_spacing([4.0, 6.0], 2) == [4.0, 6.0]
    assert discretise.set_grid_spacing(torch.tensor(5.0), 3) == [5.0, 5.0, 5.0]
    with pytest.raises(deepwave.DeepwaveValueError):
        discretise.set_grid_spacing(-1.0, 2)
    with pytest.raises(deepwave.DeepwaveRuntimeError):
        discretise.set_grid_spacing([4.0], 2)

    for acc in (2, 4, 6, 8):
        assert discretise.set_accuracy(acc) == acc
    with pytest.raises(deepwave.DeepwaveValueError):
        discretise.set_accuracy(3)  # type: ignore[arg-type]

    assert discretise.set_pml_width(10, 2) == [10, 10, 10, 10]
    assert discretise.set_pml_width([0, 5, 10, 15], 2) == [0, 5, 10, 15]
    with pytest.raises(deepwave.DeepwaveValueError):
        discretise.set_pml_width(-1, 2)
    with pytest.raises(deepwave.DeepwaveRuntimeError):
        discretise.set_pml_width([10, 10], 2)


def test_cfl_condition_and_max_vel() -> None:
    """CFL condition computes stable step_ratio and set_max_vel validates bounds."""
    inner_dt, ratio = deepwave.discretisation.cfl_condition(5.0, 5.0, 0.004, 3000.0)
    assert ratio >= 1
    assert inner_dt == pytest.approx(0.004 / ratio)

    inner_dt_n, ratio_n = deepwave.discretisation.cfl_condition_n(
        [5.0, 10.0, 10.0], 0.004, 3000.0
    )
    assert ratio_n >= 1
    assert inner_dt_n == pytest.approx(0.004 / ratio_n)

    assert discretise.set_max_vel(None, 2500.0) == pytest.approx(2500.0)
    assert discretise.set_max_vel(3000.0, 2500.0) == pytest.approx(3000.0)
    with pytest.raises(deepwave.DeepwaveValueError):
        discretise.set_max_vel(1000.0, 2500.0)


def test_upsample_downsample_and_cosine_taper_roundtrip() -> None:
    """Band-limited upsample -> downsample round-trips smooth wavelets cleanly."""
    w = deepwave.wavelets.ricker(15.0, 64, 0.004, 0.08, dtype=torch.float64)
    up = deepwave.discretisation.upsample(w, 4)
    assert up.shape[-1] == 256
    down = deepwave.discretisation.downsample(up, 4)
    assert down.shape == w.shape
    assert torch.allclose(down, w, atol=1e-4)

    tapered = deepwave.discretisation.cosine_taper_end(torch.ones(20), 5)
    assert float(tapered[0]) == pytest.approx(1.0)
    assert float(tapered[-1]) == pytest.approx(0.0, abs=1e-6)


def test_pml_profiles_monotone_and_zero_in_interior() -> None:
    """CPML profiles vanish in interior and have a in (0, 1), b < 0 inside PML."""
    a, b = discretise.setup_pml(
        [6, 6],
        [6.0, 18.0],
        10.0,
        0.001,
        24,
        2000.0,
        torch.float64,
        torch.device("cpu"),
        15.0,
    )
    assert torch.allclose(a[6:18], torch.zeros(12, dtype=torch.float64))
    assert torch.allclose(b[6:18], torch.zeros(12, dtype=torch.float64))
    assert bool((a[:6] > 0).all() and (a[:6] < 1).all())
    assert bool((b[:6] < 0).all())


# ---------------------------------------------------------------------------
# deepwave.to_cells (10 restored tests)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("grid_spacing", [4.0, [4.0, 5.0]])
@pytest.mark.parametrize("grid_origin", [None, 0.0, [2.0, 3.0]])
def test_to_cells_integer_and_float_coordinates(
    grid_spacing: float | list[float], grid_origin: float | list[float] | None
) -> None:
    """to_cells converts integer and float coordinates with scalar/vector spacing."""
    coords_int = torch.tensor([[[12, 20], [16, 25]]], dtype=torch.long)
    coords_flt = coords_int.to(torch.get_default_dtype())
    out_int = deepwave.to_cells(coords_int, grid_spacing, grid_origin)
    out_flt = deepwave.to_cells(coords_flt, grid_spacing, grid_origin)
    assert torch.allclose(out_int, out_flt)
    assert out_int.is_floating_point()


def test_to_cells_physical_origin_is_spelled_grid_origin() -> None:
    """The origin parameter is named ``grid_origin`` (not ``origin``)."""
    params = inspect.signature(deepwave.to_cells).parameters
    assert "grid_origin" in params
    assert "origin" not in params
    with pytest.raises(TypeError, match="origin"):
        deepwave.to_cells(torch.tensor([[10.0]]), 2.0, origin=2.0)  # type: ignore[call-arg]


def test_to_cells_snap_semantics_and_validation() -> None:
    """snap=False/True/custom/negative/keyword-only and float32 on-node recovery."""
    # Exact metres that divide cleanly in float32 land a few ulp off an integer
    spacing = 12.5
    coords = torch.tensor(
        [[i * spacing for i in range(1, 40)]], dtype=torch.float32
    ).unsqueeze(-1)
    raw = deepwave.to_cells(coords, spacing)
    raw_false = deepwave.to_cells(coords, spacing, snap=False)
    assert torch.equal(raw, raw_false)

    snapped = deepwave.to_cells(coords, spacing, snap=True)
    assert torch.equal(snapped, snapped.round())
    assert (raw - snapped).abs().max() <= deepwave.ON_NODE_TOLERANCE

    # Only coordinates within tolerance are snapped; off-node stays untouched
    mixed = torch.tensor(
        [[[5.0 + 1e-7, 7.25], [deepwave.IGNORE_LOCATION, 3.0 - 1e-7]]],
        dtype=torch.float64,
    )
    snapped_m = deepwave.to_cells(mixed, 1.0, snap=True)
    assert snapped_m[0, 0, 0].item() == 5.0
    assert snapped_m[0, 0, 1].item() == 7.25
    assert snapped_m[0, 1, 1].item() == 3.0

    # Custom tolerance
    near = torch.tensor([[[5.002, 5.05]]], dtype=torch.float64)
    custom = deepwave.to_cells(near, 1.0, snap=1e-2)
    assert custom[0, 0, 0].item() == 5.0
    assert custom[0, 0, 1].item() == 5.05

    # Negative tolerance rejected
    with pytest.raises(deepwave.DeepwaveValueError, match="non-negative"):
        deepwave.to_cells(near, 1.0, snap=-1e-3)

    # Keyword-only snap
    with pytest.raises(TypeError):
        deepwave.to_cells(near, 1.0, None, True)  # type: ignore[misc]


# ---------------------------------------------------------------------------
# infer_pml_freq suite (restored from f82d913)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("freq", "dt", "nt"),
    [
        (10.0, 0.004, 400),
        (25.0, 0.004, 200),
        (40.0, 0.002, 300),
        (2.5e6, 2.0e-8, 400),  # ultrasound MHz scale
    ],
)
def test_infer_pml_freq_recovers_ricker_centre_frequency(
    freq: float, dt: float, nt: int
) -> None:
    """infer_pml_freq recovers Ricker peak frequency across seismic & ultrasound."""
    w = deepwave.wavelets.ricker(freq, nt, dt, 1.5 / freq, dtype=torch.float64)
    inferred = infer_pml_freq([w.reshape(1, 1, -1)], dt)
    assert inferred == pytest.approx(freq, rel=0.05)


def test_infer_pml_freq_docs_style_25hz_and_3sf_rounding() -> None:
    """Docs 25 Hz Ricker infers ~25 Hz and results round to 3 significant figures."""
    dt = 0.004
    w = deepwave.wavelets.ricker(25.0, 300, dt, 1.5 / 25.0, dtype=torch.float64)
    inferred = infer_pml_freq([w.reshape(1, 1, -1)], dt)
    assert abs(inferred - 25.0) < 0.1
    assert inferred == float(f"{inferred:.3g}")


def test_infer_pml_freq_invariances_and_channel_weighting() -> None:
    """Invariance to zero-padding, delay, polarity, float32 scale, and channel scale."""
    dt = 0.004
    base = deepwave.wavelets.ricker(18.0, 200, dt, 1.5 / 18.0, dtype=torch.float64)
    f_base = infer_pml_freq([base.reshape(1, 1, -1)], dt)

    padded = torch.cat([base, torch.zeros(300, dtype=torch.float64)])
    assert infer_pml_freq([padded.reshape(1, 1, -1)], dt) == pytest.approx(
        f_base, rel=0.02
    )

    delayed = torch.cat([torch.zeros(40, dtype=torch.float64), base[:-40]])
    assert infer_pml_freq([delayed.reshape(1, 1, -1)], dt) == pytest.approx(
        f_base, rel=0.02
    )
    assert infer_pml_freq([(-base).reshape(1, 1, -1)], dt) == f_base

    # Scale invariance in float32 across 20 orders of magnitude
    base_f32 = base.float().reshape(1, 1, -1)
    f32_ref = infer_pml_freq([base_f32], dt)
    for scale in (1e-10, 1e10):
        assert infer_pml_freq([base_f32 * scale], dt) == pytest.approx(
            f32_ref, rel=1e-2
        )

    # Equal weighting across dual channels despite disparate unit scales
    w1 = deepwave.wavelets.ricker(15.0, 250, dt, 0.1, dtype=torch.float64).reshape(
        1, 1, -1
    )
    w2 = deepwave.wavelets.ricker(30.0, 250, dt, 0.1, dtype=torch.float64).reshape(
        1, 1, -1
    )
    f_eq = infer_pml_freq([w1, w2], dt)
    f_scaled = infer_pml_freq([w1 * 1e6, w2 * 1e-6], dt)
    assert f_scaled == pytest.approx(f_eq, rel=1e-6)


def test_infer_pml_freq_fallbacks_and_nyquist_bound() -> None:
    """Fallback to Nyquist/5 when no usable sources, and never exceeds Nyquist."""
    dt = 0.004
    expected_fallback = 0.5 / dt / 5.0
    assert infer_pml_freq([], dt) == pytest.approx(expected_fallback)
    assert infer_pml_freq([None], dt) == pytest.approx(expected_fallback)
    assert infer_pml_freq([torch.zeros(1, 1, 20)], dt) == pytest.approx(
        expected_fallback
    )
    assert infer_pml_freq([torch.ones(1, 1, 1)], dt) == pytest.approx(expected_fallback)

    # Alternating (+1, -1) Nyquist signal never exceeds Nyquist
    alt = torch.tensor([[[(-1.0) ** k for k in range(64)]]], dtype=torch.float64)
    assert infer_pml_freq([alt], dt) <= 0.5 / dt + 1e-9

    # Forward-mode dual tensor is readable cleanly
    w = deepwave.wavelets.ricker(20.0, 200, dt, 0.1, dtype=torch.float64).reshape(
        1, 1, -1
    )
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(w, torch.ones_like(w))
        assert infer_pml_freq([dual], dt) == infer_pml_freq([w], dt)


# ---------------------------------------------------------------------------
# CFL warning tiers, locations, float16/bfloat16, critical_courant_number,
# staggered N-1 OOB, and model-shaped initial wavefield auto-padding
# ---------------------------------------------------------------------------


def test_cfl_condition_n_warning_tiers_and_once_per_process() -> None:
    """step_ratio in [8, 20) emits mild warning; >= 20 emits extreme warning once."""
    saved = set(deepwave._engine._warned_once_causes)
    deepwave._engine._warned_once_causes.discard("cfl_step_ratio_mild")
    deepwave._engine._warned_once_causes.discard("cfl_step_ratio_extreme")
    try:
        with pytest.warns(
            UserWarning, match=r"step_ratio=8 internal steps per output sample"
        ) as rec_mild:
            _, sr_mild = cfl_condition_n([5.0, 5.0], 0.011, 1500.0)
        assert sr_mild == 8
        assert len(rec_mild) == 1

        with pytest.warns(
            UserWarning, match="greatly exceeds the CFL-stable internal time step"
        ) as rec_ext:
            _, sr_ext = cfl_condition_n([5.0, 5.0], 0.03, 1500.0)
        assert sr_ext >= 20
        assert len(rec_ext) == 1

        # Second extreme call does not re-warn in the same process
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            cfl_condition_n([5.0, 5.0], 0.04, 1500.0)
    finally:
        deepwave._engine._warned_once_causes.clear()
        deepwave._engine._warned_once_causes.update(saved)


def test_check_locations_within_model_partial_ignore_and_negative_hint() -> None:
    """check_locations_are_within_model rejects partial IGNORE_LOCATION & negatives."""
    # Negative coordinate mentions grid-cell / metres hint
    neg = torch.tensor([[[-3, 4]]], dtype=torch.long)
    with pytest.raises(deepwave.DeepwaveRuntimeError, match="grid_spacing"):
        survey_prep.check_locations_are_within_model(
            [10, 10], [neg], names=["source_locations"]
        )

    # Partial IGNORE_LOCATION (only one axis set to sentinel) is rejected
    partial = torch.tensor([[[deepwave.IGNORE_LOCATION, 4]]], dtype=torch.long)
    with pytest.raises(deepwave.DeepwaveRuntimeError, match="IGNORE_LOCATION"):
        survey_prep.check_locations_are_within_model(
            [10, 10], [partial], names=["source_locations"]
        )

    # Full IGNORE_LOCATION is valid
    full_ign = torch.tensor(
        [[[deepwave.IGNORE_LOCATION, deepwave.IGNORE_LOCATION]]], dtype=torch.long
    )
    survey_prep.check_locations_are_within_model(
        [10, 10], [full_ign], names=["source_locations"]
    )


@pytest.mark.parametrize("bad_dtype", [torch.float16, torch.bfloat16])
def test_half_precision_models_rejected_with_dtype_error(
    bad_dtype: torch.dtype,
) -> None:
    """float16/bfloat16 models raise DeepwaveTypeError before source validation."""
    v = torch.full((12, 12), 1500.0, dtype=bad_dtype)
    with pytest.raises(deepwave.DeepwaveTypeError, match=r"float32|float64"):
        deepwave.scalar(
            v,
            4.0,
            0.001,
            source_amplitudes=torch.ones(1, 1, 4, dtype=torch.float32),
            source_locations=torch.tensor([[[5, 5]]]),
            pml_freq=25.0,
        )


@pytest.mark.parametrize("name", deepwave._engine.PROPAGATOR_NAMES)
@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
def test_critical_courant_number_matches_grid_and_validates(
    name: str, accuracy: int
) -> None:
    """critical_courant_number matches internal table across all 10 propagators."""
    ccn = deepwave.discretisation.critical_courant_number
    staggered = deepwave._engine.propagator_spec(name).staggered
    assert ccn(accuracy, propagator=name) == _critical_courant_number(
        accuracy, staggered
    )


def test_critical_courant_number_spellings_and_errors() -> None:
    """Accepts name/function/Module; rejects missing, unknown, or legacy staggered=."""
    ccn = deepwave.discretisation.critical_courant_number
    expected = _critical_courant_number(4, True)
    assert ccn(4, propagator=deepwave.elastic) == expected
    assert ccn(4, propagator=deepwave.Elastic) == expected
    assert ccn(4, propagator="elastic") == expected
    with pytest.raises(TypeError, match="staggered"):
        ccn(4, staggered=True)  # type: ignore[call-arg]
    with pytest.raises(deepwave.DeepwaveValueError, match="propagator="):
        ccn(4)
    with pytest.raises(deepwave.DeepwaveValueError, match="viscoelastic"):
        ccn(4, propagator="acoustic_tti")


def test_check_staggered_velocity_locations_rejects_final_cell_n_minus_1() -> None:
    """Staggered velocity channels reject coordinate N-1 on elastic/Born propagators."""
    ny, nx = 12, 12
    lamb = torch.full((ny, nx), 2.0e9, dtype=torch.float64)
    mu = torch.full((ny, nx), 1.0e9, dtype=torch.float64)
    b = torch.full((ny, nx), 1.0 / 2000.0, dtype=torch.float64)
    v = torch.full((ny, nx), 1500.0, dtype=torch.float64)
    rho = torch.full((ny, nx), 1000.0, dtype=torch.float64)
    amp = torch.ones(1, 1, 4, dtype=torch.float64)
    oob_y = torch.tensor([[[ny - 1, 5]]], dtype=torch.long)

    with pytest.raises(deepwave.DeepwaveRuntimeError, match="out of bounds"):
        deepwave.elastic(
            lamb,
            mu,
            b,
            4.0,
            0.001,
            source_amplitudes_y=amp,
            source_locations_y=oob_y,
            pml_width=2,
            pml_freq=25.0,
        )
    with pytest.raises(deepwave.DeepwaveRuntimeError, match="out of bounds"):
        deepwave.acoustic_born(
            v,
            rho,
            4.0,
            0.001,
            dv=torch.zeros_like(v),
            source_amplitudes_y=amp,
            source_locations_y=oob_y,
            pml_width=2,
            pml_freq=25.0,
        )
    with pytest.raises(deepwave.DeepwaveRuntimeError, match="out of bounds"):
        deepwave.elastic_born(
            lamb,
            mu,
            b,
            4.0,
            0.001,
            dlamb=torch.zeros_like(lamb),
            source_amplitudes_y=amp,
            source_locations_y=oob_y,
            pml_width=2,
            pml_freq=25.0,
        )


def test_model_shaped_initial_wavefield_auto_padding_grad_and_ambiguity() -> None:
    """Model-shaped initial wavefields auto-pad, backprop, and warn if ambiguous."""
    ny, nx, pml = 16, 16, 4
    v = torch.full((ny, nx), 1500.0, dtype=torch.float64)
    torch.manual_seed(0)
    wf_model = torch.randn(1, ny, nx, dtype=torch.float64, requires_grad=True)
    wf_pad = torch.nn.functional.pad(wf_model.detach(), (pml, pml, pml, pml))
    rec_edge = torch.tensor([[[ny - 2, nx - 2]]], dtype=torch.long)

    out_m = deepwave.scalar(
        v,
        4.0,
        0.001,
        nt=4,
        wavefield_0=wf_model,
        receiver_locations=rec_edge,
        origin=[0, 0],
        pml_width=pml,
        pml_freq=25.0,
    )
    out_p = deepwave.scalar(
        v,
        4.0,
        0.001,
        nt=4,
        wavefield_0=wf_pad,
        receiver_locations=rec_edge,
        origin=[0, 0],
        pml_width=pml,
        pml_freq=25.0,
    )
    assert torch.equal(out_m.wavefield_0, out_p.wavefield_0)
    assert torch.equal(out_m.receiver_amplitudes, out_p.receiver_amplitudes)
    out_m.wavefield_0.sum().backward()
    assert wf_model.grad is not None
    assert wf_model.grad.shape == (1, ny, nx)
    assert wf_model.grad.abs().sum() > 0

    # Ambiguity warning when a model-shaped wavefield could also be padded
    ny2, nx2 = 40, 20
    v2 = torch.full((ny2, nx2), 1500.0, dtype=torch.float64)
    wf2 = torch.zeros(1, ny2, nx2, dtype=torch.float64)
    wf2[0, 20, 10] = 1.0
    with pytest.warns(UserWarning, match="is ambiguous"):
        deepwave.scalar(
            v2,
            4.0,
            0.001,
            source_amplitudes=torch.zeros(1, 1, 4, dtype=torch.float64),
            source_locations=torch.tensor([[[5, 10]]]),
            receiver_locations=torch.tensor([[[10, 10]]]),
            wavefield_0=wf2,
            origin=[0, 0],
            boundary=["pml", "pml", "free", "free"],
            pml_width=[4, 4, 0, 0],
            accuracy=4,
            pml_freq=25.0,
        )
    assert validation.check_finite(v2) is v2


def test_mixed_padded_and_model_shaped_initial_wavefields_rejected() -> None:
    """Mixing padded-domain and unpadded-model initial wavefields raises."""
    v = torch.full((24, 24), 1500.0, dtype=torch.float64)
    # Unambiguous full-model vs padded-domain pair (rec at (20, 20) forces full model)
    rec_edge = torch.tensor([[[20, 20]]])
    wf_full_model = torch.zeros(1, 24, 24, dtype=torch.float64)
    wf_full_padded = torch.zeros(1, 32, 32, dtype=torch.float64)
    for wf0, wfm1 in (
        (wf_full_model, wf_full_padded),
        (wf_full_padded, wf_full_model),
    ):
        with pytest.raises(deepwave.DeepwaveValueError, match="mix simulation-domain"):
            deepwave.scalar(
                v,
                4.0,
                0.001,
                nt=2,
                wavefield_0=wf0,
                wavefield_m1=wfm1,
                receiver_locations=rec_edge,
                origin=[0, 0],
                pml_width=4,
                pml_freq=25.0,
            )

    # Sub-region model-shaped (16, 16) vs padded-domain (24, 24) pair
    rec_inner = torch.tensor([[[10, 10]]])
    wf_sub_model = torch.zeros(1, 16, 16, dtype=torch.float64)
    wf_sub_padded = torch.zeros(1, 24, 24, dtype=torch.float64)
    with pytest.raises(deepwave.DeepwaveValueError, match="mix simulation-domain"):
        deepwave.scalar(
            v,
            4.0,
            0.001,
            nt=2,
            wavefield_0=wf_sub_model,
            wavefield_m1=wf_sub_padded,
            receiver_locations=rec_inner,
            origin=[0, 0],
            pml_width=4,
            pml_freq=25.0,
        )
    with (
        pytest.warns(UserWarning, match="is ambiguous"),
        pytest.raises(deepwave.DeepwaveValueError, match="mix simulation-domain"),
    ):
        deepwave.scalar(
            v,
            4.0,
            0.001,
            nt=2,
            wavefield_0=wf_sub_padded,
            wavefield_m1=wf_sub_model,
            receiver_locations=rec_inner,
            origin=[0, 0],
            pml_width=4,
            pml_freq=25.0,
        )


def test_get_ndim_wavefield_rank_and_guarded_shot_hint() -> None:
    """1-D wavefield without shot dim fails directly; guarded hint skips 1-D models."""
    v1 = torch.full((20,), 1500.0)
    with pytest.raises(deepwave.DeepwaveValueError, match="at least 2 dimensions"):
        deepwave.scalar(
            v1, 4.0, 0.001, nt=2, wavefield_0=torch.zeros(20), pml_width=0, pml_freq=10
        )

    # 2-D model with unbatched 2-D wavefield + 2-D locations -> exact prefix + hint
    v2 = torch.full((20, 20), 1500.0)
    with pytest.raises(
        deepwave.DeepwaveValueError,
        match=(
            r"The number of spatial coordinates in a location Tensor does not "
            r"match expectations: Expected 1, but found 2\..*leading shot dimension"
        ),
    ):
        deepwave.scalar(
            v2,
            4.0,
            0.001,
            nt=2,
            wavefield_0=torch.zeros(20, 20),
            receiver_locations=torch.tensor([[[10, 10]]]),
            pml_width=0,
            pml_freq=10,
        )

    # Genuine 1-D model with valid 1-D wavefield + buggy 2-D locations -> no hint
    with pytest.raises(deepwave.DeepwaveValueError) as exc_1d:
        deepwave.scalar(
            v1,
            4.0,
            0.001,
            nt=2,
            wavefield_0=torch.zeros(2, 20),
            receiver_locations=torch.tensor([[[5, 5]], [[5, 5]]]),
            pml_width=0,
            pml_freq=10,
        )
    assert "leading shot dimension" not in str(exc_1d.value)
