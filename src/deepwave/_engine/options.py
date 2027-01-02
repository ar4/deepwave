"""Internal TypedDict option schemas (PEP 692 ``Unpack``) for all propagators."""

import sys
from collections.abc import Mapping, Sequence
from typing import (
    Any,
    Literal,
    TypedDict,
)

if sys.version_info >= (3, 11):
    from typing import Unpack
else:
    try:
        from typing_extensions import Unpack
    except ImportError:

        class _UnpackFallback:
            def __class_getitem__(cls, item: Any) -> Any:
                return item

        Unpack = _UnpackFallback  # type: ignore[assignment]

import torch

from deepwave.types import (
    Accuracy,
    Callback,
    InitialState,
    LocationsLike,
    ReceiverSpec,
    SourceSpec,
    StorageLike,
    StorageMode,
    StoragePath,
)


class CommonOptions(TypedDict, total=False):
    """Shared keyword options accepted by every Deepwave propagator."""

    sources: Mapping[str, SourceSpec] | None
    receivers: Mapping[str, ReceiverSpec] | None
    initial_state: InitialState | None
    accuracy: Accuracy
    pml_width: int | Sequence[int]
    boundary: str | Sequence[str] | None
    pml_freq: float | None
    max_vel: float | None
    courant_number: float | None
    survey_pad: int | Sequence[int | None] | None
    origin: Sequence[int] | None
    nt: int | None
    model_gradient_sampling_interval: int
    checkpoint_segments: int | None
    freq_taper_frac: float
    time_pad_frac: float
    time_taper: bool
    check_inputs: bool
    check_output_finite: bool
    forward_callback: Callback | None
    backward_callback: Callback | None
    callback_frequency: int
    backend: Literal["auto", "compiled", "eager", "torch_compile"]
    storage: StorageLike
    storage_mode: StorageMode | None
    storage_path: StoragePath | None
    storage_compression: bool | None
    location_interpolation: Literal["auto", "hicks", "none"]
    location_interpolation_halfwidth: int


class ScalarOptions(CommonOptions, total=False):
    """Keyword options for :func:`deepwave.scalar`."""

    source_amplitudes: torch.Tensor | None
    source_locations: LocationsLike | None
    source_mask: torch.Tensor | None
    receiver_locations: LocationsLike | None
    receiver_mask: torch.Tensor | None
    wavefield_0: torch.Tensor | None
    wavefield_m1: torch.Tensor | None
    backward_callback_needs_forward_wavefield: bool
    # Deprecated (v0.1.0; removed in 0.4.0): use ``backend`` instead.
    python_backend: bool | str | None


class ScalarBornForwardOptions(CommonOptions, total=False):
    """Forward-call keyword options for :class:`deepwave.ScalarBorn`."""

    bg_receivers: Mapping[str, ReceiverSpec] | None
    source_amplitudes: torch.Tensor | None
    source_locations: LocationsLike | None
    source_mask: torch.Tensor | None
    bg_receiver_locations: LocationsLike | None
    bg_receiver_mask: torch.Tensor | None
    sc_receiver_locations: LocationsLike | None
    sc_receiver_mask: torch.Tensor | None
    wavefield_0: torch.Tensor | None
    wavefield_m1: torch.Tensor | None
    wavefield_sc_0: torch.Tensor | None
    wavefield_sc_m1: torch.Tensor | None
    # Deprecated (v0.1.0; removed in 0.4.0): use ``backend`` or
    # ``sc_receiver_locations`` instead.
    python_backend: bool | str | None
    receiver_locations: LocationsLike | None


class ScalarBornOptions(ScalarBornForwardOptions, total=False):
    """Keyword options for :func:`deepwave.scalar_born`."""

    dv: torch.Tensor | None
    # Deprecated (v0.1.0; removed in 0.4.0): use ``dv`` instead.
    scatter: torch.Tensor | None


class _VelocitySourceOptions(TypedDict, total=False):
    source_amplitudes_z: torch.Tensor | None
    source_amplitudes_y: torch.Tensor | None
    source_amplitudes_x: torch.Tensor | None
    source_locations_z: LocationsLike | None
    source_locations_y: LocationsLike | None
    source_locations_x: LocationsLike | None
    source_mask_z: torch.Tensor | None
    source_mask_y: torch.Tensor | None
    source_mask_x: torch.Tensor | None


class _PressureVelocityReceiverOptions(TypedDict, total=False):
    receiver_locations_p: LocationsLike | None
    receiver_locations_z: LocationsLike | None
    receiver_locations_y: LocationsLike | None
    receiver_locations_x: LocationsLike | None
    receiver_mask_p: torch.Tensor | None
    receiver_mask_z: torch.Tensor | None
    receiver_mask_y: torch.Tensor | None
    receiver_mask_x: torch.Tensor | None


class _BornPressureVelocityReceiverOptions(TypedDict, total=False):
    bg_receivers: Mapping[str, ReceiverSpec] | None
    bg_receiver_locations_p: LocationsLike | None
    bg_receiver_locations_z: LocationsLike | None
    bg_receiver_locations_y: LocationsLike | None
    bg_receiver_locations_x: LocationsLike | None
    bg_receiver_mask_p: torch.Tensor | None
    bg_receiver_mask_z: torch.Tensor | None
    bg_receiver_mask_y: torch.Tensor | None
    bg_receiver_mask_x: torch.Tensor | None
    sc_receiver_locations_p: LocationsLike | None
    sc_receiver_locations_z: LocationsLike | None
    sc_receiver_locations_y: LocationsLike | None
    sc_receiver_locations_x: LocationsLike | None
    sc_receiver_mask_p: torch.Tensor | None
    sc_receiver_mask_z: torch.Tensor | None
    sc_receiver_mask_y: torch.Tensor | None
    sc_receiver_mask_x: torch.Tensor | None


class _VolumeRateSourceOptions(_VelocitySourceOptions, total=False):
    source_amplitudes_volume_rate: torch.Tensor | None
    source_locations_volume_rate: LocationsLike | None
    source_mask_volume_rate: torch.Tensor | None


class _PressureRateSourceOptions(_VelocitySourceOptions, total=False):
    source_amplitudes_pressure_rate: torch.Tensor | None
    source_locations_pressure_rate: LocationsLike | None
    source_mask_pressure_rate: torch.Tensor | None


class _AcousticWavefieldOptions(TypedDict, total=False):
    pressure_0: torch.Tensor | None
    vz_0: torch.Tensor | None
    vy_0: torch.Tensor | None
    vx_0: torch.Tensor | None


class _ElasticWavefieldOptions(TypedDict, total=False):
    vz_0: torch.Tensor | None
    vy_0: torch.Tensor | None
    vx_0: torch.Tensor | None
    sigmazz_0: torch.Tensor | None
    sigmayz_0: torch.Tensor | None
    sigmaxz_0: torch.Tensor | None
    sigmayy_0: torch.Tensor | None
    sigmaxy_0: torch.Tensor | None
    sigmaxx_0: torch.Tensor | None


class AcousticOptions(
    CommonOptions,
    _VolumeRateSourceOptions,
    _PressureVelocityReceiverOptions,
    _AcousticWavefieldOptions,
    total=False,
):
    """Keyword options for :func:`deepwave.acoustic`."""

    # Deprecated (v0.1.0; removed in 0.4.0): use ``backend`` and ``*_volume_rate``.
    python_backend: bool | str | None
    source_amplitudes_p: torch.Tensor | None
    source_locations_p: LocationsLike | None


class AcousticBornForwardOptions(
    CommonOptions,
    _VolumeRateSourceOptions,
    _BornPressureVelocityReceiverOptions,
    _AcousticWavefieldOptions,
    total=False,
):
    """Forward-call keyword options for :class:`deepwave.AcousticBorn`."""

    pressure_sc_0: torch.Tensor | None
    vz_sc_0: torch.Tensor | None
    vy_sc_0: torch.Tensor | None
    vx_sc_0: torch.Tensor | None


class AcousticBornOptions(AcousticBornForwardOptions, total=False):
    """Keyword options for :func:`deepwave.acoustic_born`."""

    dv: torch.Tensor | None
    drho: torch.Tensor | None


class ViscoacousticOptions(
    CommonOptions,
    _PressureRateSourceOptions,
    _PressureVelocityReceiverOptions,
    _AcousticWavefieldOptions,
    total=False,
):
    """Keyword options for :func:`deepwave.viscoacoustic`."""

    q_freq: float | None
    q_n_mechanisms: int
    q_band: tuple[float, float] | None


class AcousticVtiOptions(
    CommonOptions,
    _PressureRateSourceOptions,
    _PressureVelocityReceiverOptions,
    total=False,
):
    """Keyword options for :func:`deepwave.acoustic_vti`."""

    source_amplitudes_sigma_v: torch.Tensor | None
    source_amplitudes_sigma_h: torch.Tensor | None
    source_locations_sigma_v: LocationsLike | None
    source_locations_sigma_h: LocationsLike | None
    source_mask_sigma_v: torch.Tensor | None
    source_mask_sigma_h: torch.Tensor | None
    receiver_locations_sigma_v: LocationsLike | None
    receiver_locations_sigma_h: LocationsLike | None
    receiver_mask_sigma_v: torch.Tensor | None
    receiver_mask_sigma_h: torch.Tensor | None
    vz_0: torch.Tensor | None
    vy_0: torch.Tensor | None
    vx_0: torch.Tensor | None
    sigma_v_0: torch.Tensor | None
    sigma_h_0: torch.Tensor | None
    mpml_fraction: float


class ElasticOptions(
    CommonOptions,
    _PressureRateSourceOptions,
    _PressureVelocityReceiverOptions,
    _ElasticWavefieldOptions,
    total=False,
):
    """Keyword options for :func:`deepwave.elastic`."""

    mpml_fraction: float
    surface_method: Literal["ivm", "pm"]
    # Deprecated (v0.1.0; removed in 0.4.0): use ``backend`` and ``*_pressure_rate``.
    python_backend: bool | str | None
    source_amplitudes_p: torch.Tensor | None
    source_locations_p: LocationsLike | None


class ElasticBornForwardOptions(
    CommonOptions,
    _PressureRateSourceOptions,
    _BornPressureVelocityReceiverOptions,
    _ElasticWavefieldOptions,
    total=False,
):
    """Forward-call keyword options for :class:`deepwave.ElasticBorn`."""

    vz_sc_0: torch.Tensor | None
    vy_sc_0: torch.Tensor | None
    vx_sc_0: torch.Tensor | None
    sigmazz_sc_0: torch.Tensor | None
    sigmayz_sc_0: torch.Tensor | None
    sigmaxz_sc_0: torch.Tensor | None
    sigmayy_sc_0: torch.Tensor | None
    sigmaxy_sc_0: torch.Tensor | None
    sigmaxx_sc_0: torch.Tensor | None
    mpml_fraction: float


class ElasticBornOptions(ElasticBornForwardOptions, total=False):
    """Keyword options for :func:`deepwave.elastic_born`."""

    dlamb: torch.Tensor | None
    dmu: torch.Tensor | None
    dbuoyancy: torch.Tensor | None


class ElasticVtiForwardOptions(
    CommonOptions,
    _PressureRateSourceOptions,
    _PressureVelocityReceiverOptions,
    _ElasticWavefieldOptions,
    total=False,
):
    """Forward-call keyword options for :class:`deepwave.ElasticVti`."""

    mpml_fraction: float


class ElasticVtiOptions(ElasticVtiForwardOptions, total=False):
    """Keyword options for :func:`deepwave.elastic_vti`."""

    c66: torch.Tensor | None


class ViscoelasticOptions(
    CommonOptions,
    _PressureRateSourceOptions,
    _PressureVelocityReceiverOptions,
    _ElasticWavefieldOptions,
    total=False,
):
    """Keyword options for :func:`deepwave.viscoelastic`."""

    mpml_fraction: float
    q_freq: float | None
    q_n_mechanisms: int
    q_band: tuple[float, float] | None


__all__ = [
    "AcousticBornForwardOptions",
    "AcousticBornOptions",
    "AcousticOptions",
    "AcousticVtiOptions",
    "CommonOptions",
    "ElasticBornForwardOptions",
    "ElasticBornOptions",
    "ElasticOptions",
    "ElasticVtiForwardOptions",
    "ElasticVtiOptions",
    "ScalarBornForwardOptions",
    "ScalarBornOptions",
    "ScalarOptions",
    "Unpack",
    "ViscoacousticOptions",
    "ViscoelasticOptions",
]
