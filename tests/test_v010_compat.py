"""Regression guard for the Deepwave v0.1.0 public API & 0.4.0 deprecation contract."""

import warnings

import pytest
import torch

import deepwave


def test_all_v010_public_exports_still_exist() -> None:
    """Every public name exported by v0.1.0/v0.1.1 remains in ``deepwave.__all__``."""
    v010_exports = {
        "DEFAULT_COURANT_NUMBER",
        "IGNORE_LOCATION",
        "ON_NODE_TOLERANCE",
        "Accuracy",
        "Acoustic",
        "AcousticBorn",
        "AcousticVti",
        "AuxiliaryState",
        "Callback",
        "CallbackDirection",
        "CallbackKind",
        "CallbackMode",
        "CallbackRole",
        "CallbackState",
        "DeepwaveError",
        "DeepwaveFloatingPointError",
        "DeepwaveFutureWarning",
        "DeepwaveNotImplementedError",
        "DeepwaveOSError",
        "DeepwaveRuntimeError",
        "DeepwaveTypeError",
        "DeepwaveValueError",
        "DeepwaveWarning",
        "Discretisation",
        "Elastic",
        "ElasticBorn",
        "ElasticVti",
        "Hicks",
        "InitialState",
        "LocationInterp",
        "LocationsLike",
        "MemoryEstimate",
        "MigrationWarning",
        "Plan",
        "PmlFreqInferenceWarning",
        "PropagatorOutput",
        "PropagatorSpec",
        "ReceiverSpec",
        "Reduction",
        "RunInfo",
        "Scalar",
        "ScalarBorn",
        "SourceSpec",
        "Storage",
        "StorageLike",
        "StorageMode",
        "StoragePath",
        "Viscoacoustic",
        "WavefieldView",
        "ZeroWidthFaceWarning",
        "__version__",
        "acoustic",
        "acoustic_born",
        "acoustic_vti",
        "anisotropy",
        "attenuation",
        "boundaries",
        "check_finite",
        "checkpointing",
        "das",
        "diagnostics",
        "discretisation",
        "elastic",
        "elastic_born",
        "elastic_vti",
        "estimate_memory",
        "introspection",
        "lambmubuoyancy_to_vpvsrho",
        "misfits",
        "plan",
        "receiver_names",
        "scalar",
        "scalar_born",
        "spec",
        "suggest_discretisation",
        "time_dispersion",
        "to_cells",
        "transducers",
        "viscoacoustic",
        "vpvsrho_to_lambmubuoyancy",
        "wavefield_names",
        "wavefields",
        "wavelets",
    }
    missing = v010_exports - set(deepwave.__all__)
    assert not missing, f"Missing v0.1.0 exports: {sorted(missing)}"


def test_v0027_module_shims_resolve_with_future_warning() -> None:
    """All five v0.0.27 shims resolve and emit DeepwaveFutureWarning."""
    import deepwave.backend_utils
    import deepwave.common
    import deepwave.location_interpolation
    import deepwave.regular_grid
    import deepwave.staggered_grid

    with pytest.warns(deepwave.DeepwaveFutureWarning, match="0.4.0"):
        assert deepwave.common.cfl_condition is deepwave.discretisation.cfl_condition
    with pytest.warns(deepwave.DeepwaveFutureWarning, match="0.4.0"):
        assert deepwave.location_interpolation.Hicks is deepwave.Hicks
    with pytest.warns(deepwave.DeepwaveFutureWarning, match="0.4.0"):
        assert deepwave.location_interpolation.DEFAULT_EPS == deepwave.ON_NODE_TOLERANCE
    with pytest.warns(deepwave.DeepwaveFutureWarning, match="0.4.0"):
        assert deepwave.backend_utils.dll is not None
    with pytest.warns(deepwave.DeepwaveFutureWarning, match="0.4.0"):
        assert deepwave.regular_grid.set_pml_profiles is not None
    with pytest.warns(deepwave.DeepwaveFutureWarning, match="0.4.0"):
        assert deepwave.staggered_grid.diff1 is not None


def test_v010_deprecated_propagator_aliases_and_scalar_born_compat() -> None:
    """python_backend, scatter, bare receiver_locations, and 'p' source channel work."""
    v = torch.full((12, 12), 1500.0, dtype=torch.float64)
    dv = torch.zeros((12, 12), dtype=torch.float64)
    dv[3:-3, 3:-3] = 10.0
    rho = torch.full((12, 12), 1000.0, dtype=torch.float64)
    sa = torch.ones(1, 1, 4, dtype=torch.float64)
    sl = torch.tensor([[[5, 5]]])
    rl = torch.tensor([[[7, 7]]])

    with pytest.warns(deepwave.DeepwaveFutureWarning, match="python_backend"):
        out = deepwave.scalar(
            v,
            4.0,
            0.001,
            source_amplitudes=sa,
            source_locations=sl,
            receiver_locations=rl,
            pml_width=2,
            pml_freq=20.0,
            max_vel=1600.0,
            python_backend="eager",
        )
    assert out.info.backend == "eager"

    with pytest.warns(deepwave.DeepwaveFutureWarning, match="0.4.0"):
        out_sb = deepwave.scalar_born(
            v,
            4.0,
            0.001,
            scatter=dv,
            source_amplitudes=sa,
            source_locations=sl,
            receiver_locations=rl,
            pml_width=2,
            pml_freq=20.0,
            max_vel=1600.0,
        )
    ref_sb = deepwave.scalar_born(
        v,
        4.0,
        0.001,
        dv=dv,
        source_amplitudes=sa,
        source_locations=sl,
        sc_receiver_locations=rl,
        pml_width=2,
        pml_freq=20.0,
        max_vel=1600.0,
    )
    torch.testing.assert_close(
        out_sb.sc_receiver_amplitudes, ref_sb.sc_receiver_amplitudes
    )

    with pytest.warns(deepwave.DeepwaveFutureWarning, match="0.4.0"):
        mod = deepwave.ScalarBorn(v, 4.0, scatter=dv, scatter_requires_grad=True)
    assert mod.dv.requires_grad
    with pytest.warns(deepwave.DeepwaveFutureWarning, match="ScalarBorn.scatter"):
        assert mod.scatter is mod.dv
    expected_dv = (dv * 2.0).clone()
    sd = {"v": v.clone(), "scatter": expected_dv.clone()}
    with pytest.warns(deepwave.DeepwaveFutureWarning, match="state_dict"):
        mod.load_state_dict(sd)
    torch.testing.assert_close(mod.dv.detach(), expected_dv)

    with pytest.warns(deepwave.DeepwaveFutureWarning, match="0.4.0"):
        out_ac = deepwave.acoustic(
            v,
            rho,
            4.0,
            0.001,
            source_amplitudes_p=sa,
            source_locations_p=sl,
            receiver_locations_p=rl,
            pml_width=2,
            pml_freq=20.0,
            max_vel=1600.0,
        )
    ref_ac = deepwave.acoustic(
        v,
        rho,
        4.0,
        0.001,
        source_amplitudes_volume_rate=sa,
        source_locations_volume_rate=sl,
        receiver_locations_p=rl,
        pml_width=2,
        pml_freq=20.0,
        max_vel=1600.0,
    )
    torch.testing.assert_close(
        out_ac.receiver_amplitudes_p, ref_ac.receiver_amplitudes_p
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", deepwave.DeepwaveFutureWarning)
        with pytest.raises(deepwave.DeepwaveValueError, match="not both"):
            deepwave.scalar_born(
                v,
                4.0,
                0.001,
                dv=dv,
                scatter=dv,
                source_amplitudes=sa,
                source_locations=sl,
                sc_receiver_locations=rl,
                pml_width=2,
                pml_freq=20.0,
                max_vel=1600.0,
            )


def test_python_backend_true_mapping_and_explicit_auto_conflict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``python_backend=True`` tracks USE_OPENMP and conflicts with explicit backend."""
    from deepwave._compat import _coerce_python_backend
    from deepwave._engine import native

    monkeypatch.setattr(native, "USE_OPENMP", True)
    assert _coerce_python_backend(True) == "torch_compile"
    monkeypatch.setattr(native, "USE_OPENMP", False)
    assert _coerce_python_backend(True) == "eager"

    v = torch.full((12, 12), 1500.0, dtype=torch.float64)
    sa = torch.ones(1, 1, 4, dtype=torch.float64)
    sl = torch.tensor([[[5, 5]]])
    rl = torch.tensor([[[7, 7]]])
    with (
        pytest.warns(deepwave.DeepwaveFutureWarning, match="python_backend"),
        pytest.raises(deepwave.DeepwaveValueError, match="not both"),
    ):
        deepwave.scalar(
            v,
            4.0,
            0.001,
            source_amplitudes=sa,
            source_locations=sl,
            receiver_locations=rl,
            pml_width=2,
            pml_freq=20.0,
            max_vel=1600.0,
            backend="auto",
            python_backend=True,
        )


def test_spec_deprecated_source_channels_and_backend_utils_surface() -> None:
    """``spec.deprecated_source_channels`` and ``backend_utils`` preserve v0.1.0 API."""
    import deepwave.backend_utils as bu

    assert dict(deepwave.spec("acoustic").deprecated_source_channels()) == {
        "p": "volume_rate"
    }
    assert dict(deepwave.spec("elastic").deprecated_source_channels()) == {
        "p": "pressure_rate"
    }
    assert len(bu.__all__) == 19
    with pytest.warns(deepwave.DeepwaveFutureWarning, match="0.4.0"):
        fn = bu.get_backend_function
    assert callable(fn)
    with pytest.warns(deepwave.DeepwaveFutureWarning, match="0.4.0"):
        tpl = bu.get_scalar_forward_template
    with pytest.raises(deepwave.DeepwaveRuntimeError, match="DwCall"):
        tpl(2)


def test_scatter_requires_grad_without_scatter_and_duplicate_p_source_channel() -> None:
    """Edge regressions: scatter_requires_grad without scatter, duplicate 'p' source."""
    v = torch.full((12, 12), 1500.0, dtype=torch.float64)
    dv = torch.zeros((12, 12), dtype=torch.float64)
    rho = torch.full((12, 12), 1000.0, dtype=torch.float64)
    lamb = torch.full((12, 12), 2.0e9, dtype=torch.float64)
    mu = torch.full((12, 12), 1.0e9, dtype=torch.float64)
    b = torch.full((12, 12), 1.0 / 2000.0, dtype=torch.float64)
    sa = torch.ones(1, 1, 4, dtype=torch.float64)
    sl = torch.tensor([[[5, 5]]])
    rl = torch.tensor([[[7, 7]]])

    with pytest.raises(deepwave.DeepwaveValueError, match="without scatter"):
        deepwave.ScalarBorn(v, 4.0, dv=dv, scatter_requires_grad=True)

    with pytest.raises(deepwave.DeepwaveValueError, match="twice"):
        deepwave.acoustic(
            v,
            rho,
            4.0,
            0.001,
            sources={"p": (sa, sl), "volume_rate": (sa, sl)},
            receiver_locations_p=rl,
            pml_width=2,
            pml_freq=20.0,
            max_vel=1600.0,
        )

    with pytest.raises(deepwave.DeepwaveValueError, match="twice"):
        deepwave.elastic(
            lamb,
            mu,
            b,
            4.0,
            0.001,
            sources={"p": (sa, sl), "pressure_rate": (sa, sl)},
            receiver_locations_p=rl,
            pml_width=2,
            pml_freq=20.0,
            max_vel=3000.0,
        )
