"""Declarative propagator decorator, signature/docstring composer, and nn.Module."""

import functools
import inspect
from collections import abc
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, TypeVar, cast

import torch

from deepwave import _compat as _compat
from deepwave._engine.discretise import set_accuracy
from deepwave._engine.runner import (
    FrontEndInputs,
    SurveySetup,
    finalize_and_run,
    prepare_front_end,
    setup_survey_and_grid,
)
from deepwave._engine.runtime import delegate_checkpoint_segments
from deepwave._engine.spec import PropagatorSpec
from deepwave._engine.validation import (
    _ANISOTROPIC_AXIS_CARVE_OUT_DOC,
    _ANISOTROPIC_PROPAGATOR_NAMES,
    _AXIS_CONVENTION_DOC,
    MODEL_OWNERSHIP_DOC,
    SHARED_PROPAGATOR_ARGS_DOC,
    check_q_n_mechanisms,
    check_strict_bool,
    check_strict_float,
    make_model_parameter,
    reject_model_as_grid_spacing,
    resolve_requires_grad,
)
from deepwave._exceptions import DeepwaveValueError
from deepwave._storage import STORAGE_DEFAULT, Storage, resolve_storage
from deepwave.types import (
    Accuracy,
    Callback,
    LocationInterp,
    LocationsLike,
    PropagatorOutput,
    StorageLike,
    StorageMode,
    StoragePath,
)

F = TypeVar("F", bound=Callable[..., Any])

COMMON_DEFAULTS: dict[str, Any] = {
    "sources": None,
    "receivers": None,
    "initial_state": None,
    "accuracy": 4,
    "pml_width": 20,
    "boundary": None,
    "pml_freq": None,
    "max_vel": None,
    "courant_number": None,
    "survey_pad": None,
    "origin": None,
    "nt": None,
    "model_gradient_sampling_interval": 1,
    "checkpoint_segments": None,
    "freq_taper_frac": 0.0,
    "time_pad_frac": 0.0,
    "time_taper": False,
    "check_inputs": True,
    "check_output_finite": True,
    "forward_callback": None,
    "backward_callback": None,
    "callback_frequency": 1,
    "backend": "auto",
    "storage": STORAGE_DEFAULT,
    "storage_mode": None,
    "storage_path": None,
    "storage_compression": None,
    "location_interpolation": "auto",
    "location_interpolation_halfwidth": 4,
}

OPTION_DEFAULTS: dict[str, Any] = {
    "bg_receivers": None,
    "mpml_fraction": 0.0,
    "surface_method": "ivm",
    "q_freq": None,
    "q_n_mechanisms": 1,
    "q_band": None,
    "backward_callback_needs_forward_wavefield": False,
}


@dataclass(frozen=True)
class PropagatorMeta:
    """Import-time metadata derived once from ``SPEC`` and the propagator ``def``."""

    spec: PropagatorSpec
    required_models: tuple[str, ...]
    optional_models: tuple[str, ...]
    model_docs: dict[str, str]
    channel_keys: tuple[str, ...]
    public_wf_keys: tuple[str, ...]
    all_aux_wf_keys: tuple[str, ...]
    scalar_wf_keys: tuple[str, ...]
    z_wf_keys: tuple[str, ...]
    y_wf_keys: tuple[str, ...]
    x_wf_keys: tuple[str, ...]
    location_keys: tuple[str, ...]
    z_location_keys: tuple[str, ...]
    y_location_keys: tuple[str, ...]
    kw_defaults: dict[str, Any]
    allowed_kwargs: frozenset[str]
    signature: inspect.Signature
    check_model_domain: bool


def _derive_channel_keys(
    spec: PropagatorSpec,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    max_ndim = max(spec.ndims)
    two_d_src = set(spec.source_channels(2)) if 2 in spec.ndims else set()
    two_d_rec = set(spec.receiver_channels(2)) if 2 in spec.ndims else set()
    one_d_src = set(spec.source_channels(1)) if 1 in spec.ndims else set()
    one_d_rec = set(spec.receiver_channels(1)) if 1 in spec.ndims else set()
    keys: list[str] = []
    loc_keys: list[str] = []
    z_loc_keys: list[str] = []
    y_loc_keys: list[str] = []

    def _add(
        stems: tuple[str, ...],
        channels: Sequence[str],
        loc_stem: str,
        two_d: set[str],
        one_d: set[str],
    ) -> None:
        for stem in stems:
            for ch in channels:
                kw = f"{stem}_{ch}" if spec.channel_suffixes else stem
                keys.append(kw)
                if stem == loc_stem:
                    loc_keys.append(kw)
                    if 2 in spec.ndims and ch not in two_d:
                        z_loc_keys.append(kw)
                    if 1 in spec.ndims and ch not in one_d and ch in two_d:
                        y_loc_keys.append(kw)

    _add(
        ("source_amplitudes", "source_locations", "source_mask"),
        spec.source_channels(max_ndim),
        "source_locations",
        two_d_src,
        one_d_src,
    )
    if spec.is_born:
        _add(
            ("bg_receiver_locations", "bg_receiver_mask"),
            spec.bg_receiver_channels(max_ndim),
            "bg_receiver_locations",
            two_d_rec,
            one_d_rec,
        )
        _add(
            ("sc_receiver_locations", "sc_receiver_mask"),
            spec.receiver_channels(max_ndim),
            "sc_receiver_locations",
            two_d_rec,
            one_d_rec,
        )
    else:
        _add(
            ("receiver_locations", "receiver_mask"),
            spec.receiver_channels(max_ndim),
            "receiver_locations",
            two_d_rec,
            one_d_rec,
        )
    return tuple(keys), tuple(loc_keys), tuple(z_loc_keys), tuple(y_loc_keys)


def _derive_wavefield_keys(
    spec: PropagatorSpec,
) -> tuple[
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
]:
    max_ndim = max(spec.ndims)
    pub_all = spec.public_state_names(max_ndim)
    aux_max = set(
        spec._names_for_mechanisms(spec.auxiliary_state_names, max_ndim, 1)  # noqa: SLF001
    )
    public_wf = tuple(n for n in pub_all if n not in aux_max)
    aux_union = list(
        dict.fromkeys(
            n
            for d in sorted(spec.ndims, reverse=True)
            for n in spec._names_for_mechanisms(spec.auxiliary_state_names, d, 1)  # noqa: SLF001
        )
    )
    all_3 = set(spec.public_state_names(3)) if 3 in spec.ndims else set()
    all_2 = set(spec.public_state_names(2)) if 2 in spec.ndims else set()
    all_1 = set(spec.public_state_names(1)) if 1 in spec.ndims else set()
    z_wf, y_wf, x_wf, scalar_wf = [], [], [], []
    x_tokens = (
        "vx_",
        "sigmaxx_",
        "psix_",
        "zetax_",
        "phi_x_",
        "psi_x_",
        "m_vxx",
        "m_sigmaxxx",
        "m_sigma_h_x",
    )
    for name in dict.fromkeys((*public_wf, *aux_union)):
        if 2 in spec.ndims and name in all_3 and name not in all_2:
            z_wf.append(name)
        elif 1 in spec.ndims and name in all_2 and name not in all_1:
            y_wf.append(name)
        elif any(tok in name for tok in x_tokens):
            x_wf.append(name)
        else:
            scalar_wf.append(name)
    return (
        public_wf,
        tuple(aux_union),
        tuple(scalar_wf),
        tuple(z_wf),
        tuple(y_wf),
        tuple(x_wf),
    )


_CANONICAL_CONFIG_ORDER: tuple[str, ...] = (
    "initial_state",
    "accuracy",
    "pml_width",
    "boundary",
    "pml_freq",
    "mpml_fraction",
    "surface_method",
    "q_freq",
    "q_n_mechanisms",
    "q_band",
    "max_vel",
    "courant_number",
    "survey_pad",
    "origin",
    "nt",
    "model_gradient_sampling_interval",
    "checkpoint_segments",
    "freq_taper_frac",
    "time_pad_frac",
    "time_taper",
    "check_inputs",
    "check_output_finite",
    "forward_callback",
    "backward_callback",
    "callback_frequency",
    "backward_callback_needs_forward_wavefield",
    "backend",
    "storage",
    "storage_mode",
    "storage_path",
    "storage_compression",
    "location_interpolation",
    "location_interpolation_halfwidth",
)

_OPTION_ANNOTATIONS: dict[str, Any] = {
    "accuracy": Accuracy,
    "check_inputs": bool,
    "check_output_finite": bool,
    "forward_callback": Callback | None,
    "backward_callback": Callback | None,
    "callback_frequency": int,
    "backward_callback_needs_forward_wavefield": bool,
    "backend": str,
    "storage": StorageLike,
    "storage_mode": StorageMode | None,
    "storage_path": StoragePath | None,
    "storage_compression": bool | None,
    "location_interpolation": LocationInterp,
    "location_interpolation_halfwidth": int,
}

_MODEL_SHAPE_SENTENCE = (
    "of shape ``[*model_shape]`` or, for a batched model, "
    "``[n_shots, *model_shape]``, where ``model_shape`` has ``ndim`` "
    "entries. See :ref:`batched-models`."
)
_BUOYANCY_SENTINEL_PREFIX = (
    "The buoyancy (1/density) model. "
    "A cell with ``buoyancy = 0`` is a vacuum, not an infinitely dense cell: "
    "it is a *sentinel* marking air or free-surface cells. "
)
_ELASTIC_2D_PRESSURE_CAVEAT = (
    "In 2-D the recorded pressure is the in-plane mean normal stress "
    "``-(sigma_xx + sigma_yy)/2``, which under plane strain is not the "
    "thermodynamic pressure."
)
_ELASTIC_PRESSURE_FAMILY = frozenset(
    {"elastic", "elastic_born", "elastic_vti", "viscoelastic"}
)
_MODEL_UNITS: dict[str, str] = {
    "v": "units of length/time",
    "dv": "units of length/time",
    "rho": "units of mass/volume",
    "drho": "units of mass/volume",
    "q": "dimensionless quality factor",
    "q_k": "dimensionless bulk quality factor",
    "q_s": "dimensionless shear quality factor",
    "lamb": "units of force/area",
    "dlamb": "units of force/area",
    "mu": "units of force/area",
    "dmu": "units of force/area",
    "buoyancy": "units of 1/density",
    "dbuoyancy": "units of 1/density",
    "c11": "units of force/area",
    "c13": "units of force/area",
    "c33": "units of force/area",
    "c55": "units of force/area",
    "c66": "units of force/area",
}
_EXTRA_OPTION_DOCS: dict[str, str] = {
    "check_inputs": (
        "    check_inputs: Validate model domain, finiteness, and location "
        "bounds/uniqueness before running (default ``True``). Set to "
        "``False`` together with explicit ``max_vel``, ``pml_freq``, and "
        "``check_output_finite=False`` for zero-synchronisation GPU execution."
    ),
    "q_freq": (
        "    q_freq: Reference frequency in cycles per unit time (Hz when ``dt`` "
        "is in seconds) for single-mechanism GSLS relaxation (required when "
        "``q_n_mechanisms == 1``; must be ``None`` when ``q_n_mechanisms > 1``)."
    ),
    "q_n_mechanisms": (
        "    q_n_mechanisms: Number of GSLS relaxation mechanisms ``L >= 1`` (default "
        "``1``)."
    ),
    "q_band": (
        "    q_band: ``(f_min, f_max)`` frequency band in cycles per unit time "
        "(Hz when ``dt`` is in seconds) for multi-mechanism GSLS fitting "
        "(required when ``q_n_mechanisms > 1`` with ``q_freq=None``; must be "
        "``None`` when ``q_n_mechanisms == 1``)."
    ),
    "backward_callback_needs_forward_wavefield": (
        "    backward_callback_needs_forward_wavefield: Retain a sampled "
        "forward history so ``backward_callback`` can inspect ``role='forward'`` "
        "(default ``False``)."
    ),
}


def _format_model_doc(name: str, raw_desc: str) -> str:
    if name == "buoyancy":
        return (
            f"    buoyancy: {_BUOYANCY_SENTINEL_PREFIX}"
            f"Measured in units of 1/density; it is {_MODEL_SHAPE_SENTENCE}"
        )
    desc = raw_desc.strip().rstrip(".")
    unit = _MODEL_UNITS.get(name, "unit-agnostic")
    return f"    {name}: {desc} ({unit}), {_MODEL_SHAPE_SENTENCE}"


def _format_channel_kwarg_doc(spec: PropagatorSpec, kw: str) -> str:
    is_elastic_p = spec.name in _ELASTIC_PRESSURE_FAMILY and kw.endswith("_p")
    dim_note = " (3-D only)" if kw.endswith("_z") else ""
    if kw.startswith("source_amplitudes"):
        if kw.endswith("_volume_rate"):
            qty = "volume-injection rate (1/time)"
        elif kw.endswith("_pressure_rate"):
            qty = "pressure-rate (pressure/time)"
        elif kw.endswith(("_z", "_y", "_x")):
            qty = "force density (force/volume)"
        elif kw.endswith(("_sigma_v", "_sigma_h")):
            qty = "stress-rate (stress/time)"
        else:
            qty = "unit-agnostic source amplitude"
        return (
            f"    {kw}: Source waveforms of shape ``[n_shots, n_sources, nt]`` "
            f"in units of {qty}{dim_note}. Optional."
        )
    if "_locations" in kw:
        extra = f" {_ELASTIC_2D_PRESSURE_CAVEAT}" if is_elastic_p else ""
        return (
            f"    {kw}: Point coordinates of shape ``[n_shots, n_points, ndim]`` "
            f"or a :class:`deepwave.Hicks` interpolator{dim_note} (use "
            f"``deepwave.IGNORE_LOCATION`` to disable individual points).{extra} "
            "Optional."
        )
    consequence = "injects nothing" if "source_mask" in kw else "records zeros"
    return (
        f"    {kw}: Boolean mask of shape ``[n_shots, n_points]``{dim_note} where "
        f"``True`` means active and ``False`` {consequence} (equivalent to "
        "``deepwave.IGNORE_LOCATION``; cannot be combined with a "
        ":class:`deepwave.Hicks` object). Optional."
    )


def _ordered_option_keys(kw_defaults: abc.Mapping[str, Any]) -> list[str]:
    ordered = [k for k in _CANONICAL_CONFIG_ORDER if k in kw_defaults]
    ordered.extend(
        k
        for k in kw_defaults
        if k not in ("sources", "receivers", "bg_receivers") and k not in ordered
    )
    return ordered


def _compose_arg_entries(meta: PropagatorMeta) -> dict[str, str]:
    spec = meta.spec
    max_ndim = max(spec.ndims)
    entries = {
        m: _format_model_doc(m, meta.model_docs.get(m, f"Model tensor ``{m}``."))
        for m in (*meta.required_models, *meta.optional_models)
    }
    entries["grid_spacing"] = SHARED_PROPAGATOR_ARGS_DOC["grid_spacing"]
    entries["dt"] = SHARED_PROPAGATOR_ARGS_DOC["dt"]
    src_ch = ", ".join(f"``{c}``" for c in spec.source_channels(max_ndim))
    rec_ch = ", ".join(f"``{c}``" for c in spec.receiver_channels(max_ndim))
    entries["sources"] = (
        f"    sources: Survey sources keyed by channel; channels are {src_ch}. "
        "Maps each channel to ``(amplitudes, locations)`` or "
        "``(amplitudes, locations, mask)``. Boolean masks (``True`` means active) "
        "and ``deepwave.IGNORE_LOCATION`` exclude individual points per shot. Optional."
    )
    entries["receivers"] = (
        f"    receivers: Survey receivers keyed by channel; channels are {rec_ch}. "
        "Maps each channel to ``locations`` or ``(locations, mask)``. Boolean "
        "masks (``True`` means active) and ``deepwave.IGNORE_LOCATION`` exclude "
        "individual points per shot. Optional."
    )
    if spec.is_born:
        bg_ch = ", ".join(f"``{c}``" for c in spec.bg_receiver_channels(max_ndim))
        entries["bg_receivers"] = (
            f"    bg_receivers: Background-field receivers keyed by channel; "
            f"channels are {bg_ch}. Optional."
        )
    for kw in meta.channel_keys:
        entries[kw] = _format_channel_kwarg_doc(spec, kw)
    for wf in meta.public_wf_keys:
        entries[wf] = (
            f"    {wf}: Initial wavefield tensor of shape ``[n_shots, *domain_shape]`` "
            "(prefer ``initial_state`` for time continuation). Optional."
        )
    for k in _ordered_option_keys(meta.kw_defaults):
        if k in SHARED_PROPAGATOR_ARGS_DOC:
            entries[k] = SHARED_PROPAGATOR_ARGS_DOC[k]
        elif k in _EXTRA_OPTION_DOCS:
            entries[k] = _EXTRA_OPTION_DOCS[k]
    return entries


def _axis_note(spec: PropagatorSpec) -> str:
    if spec.name in _ANISOTROPIC_PROPAGATOR_NAMES:
        return f"{_AXIS_CONVENTION_DOC} {_ANISOTROPIC_AXIS_CARVE_OUT_DOC}"
    return _AXIS_CONVENTION_DOC


def _compose_propagator_doc(base_doc: str, meta: PropagatorMeta) -> str:
    spec = meta.spec
    header = (
        inspect.cleandoc(base_doc) if base_doc else f"{spec.name} wave propagation."
    )
    entries = _compose_arg_entries(meta)
    out_names = ", ".join(f"``{n}``" for n in spec.output_names(max(spec.ndims)))
    return "\n".join(
        [
            header,
            "",
            f"Stability: {spec.status} (see :doc:`/stability`).",
            "",
            _axis_note(spec),
            "",
            "Args:",
            *[entries[p] for p in meta.signature.parameters if p in entries],
            "",
            "Returns:",
            "    deepwave.PropagatorOutput: Named tuple subclass with fields "
            f"({out_names}) "
            "and run metadata ``.info``.",
            "",
        ]
    )


def _kw_param(
    name: str, default: Any = None, ann: Any = inspect.Parameter.empty
) -> inspect.Parameter:
    return inspect.Parameter(
        name, inspect.Parameter.KEYWORD_ONLY, default=default, annotation=ann
    )


def _build_signature(meta: PropagatorMeta) -> inspect.Signature:
    param = inspect.Parameter
    params = [
        *(
            param(m, param.POSITIONAL_OR_KEYWORD, annotation=torch.Tensor)
            for m in meta.required_models
        ),
        param(
            "grid_spacing",
            param.POSITIONAL_OR_KEYWORD,
            annotation=float | Sequence[float],
        ),
        param("dt", param.POSITIONAL_OR_KEYWORD, annotation=float),
        *(_kw_param(m, None, torch.Tensor | None) for m in meta.optional_models),
        *(
            _kw_param(k)
            for k in (
                "sources",
                "receivers",
                *("bg_receivers",) * int(meta.spec.is_born),
            )
        ),
        *(
            _kw_param(
                k,
                None,
                LocationsLike | None if "locations" in k else torch.Tensor | None,
            )
            for k in meta.channel_keys
        ),
        *(_kw_param(k, None, torch.Tensor | None) for k in meta.public_wf_keys),
        *(
            _kw_param(k, meta.kw_defaults[k], _OPTION_ANNOTATIONS.get(k, param.empty))
            for k in _ordered_option_keys(meta.kw_defaults)
        ),
    ]
    return inspect.Signature(params, return_annotation=PropagatorOutput)


def propagator(
    spec: PropagatorSpec,
    *,
    required_models: Sequence[str],
    optional_models: Sequence[str] = (),
    model_docs: abc.Mapping[str, str],
    run_physics: Callable[
        [FrontEndInputs, dict[str, Any], Any, float, dict[str, Any]], PropagatorOutput
    ],
    check_model_domain: bool = True,
    pre_validate: Callable[[dict[str, Any]], None] | None = None,
) -> Callable[[F], F]:
    """Turn a physics ``def`` into a fully-validated, documented propagator."""

    def decorate(fn: F) -> F:
        orig_sig = inspect.signature(fn)
        pos_names = [
            name
            for name, p in orig_sig.parameters.items()
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]
        expected_pos = [*required_models, "grid_spacing", "dt"]
        if pos_names != expected_pos:
            raise AssertionError(
                f"{spec.name}: def positional args {pos_names} != expected "
                f"{expected_pos}"
            )

        ch_keys, loc_keys, z_loc_keys, y_loc_keys = _derive_channel_keys(spec)
        pub_wf, aux_wf, sc_wf, z_wf, y_wf, x_wf = _derive_wavefield_keys(spec)

        kw_defaults = dict(COMMON_DEFAULTS)
        if spec.is_born:
            kw_defaults["bg_receivers"] = None
        for opt in spec.supported_options:
            if opt in OPTION_DEFAULTS:
                kw_defaults[opt] = OPTION_DEFAULTS[opt]
        if spec.has_forward_wavefield:
            kw_defaults["backward_callback_needs_forward_wavefield"] = False

        allowed = frozenset((*optional_models, *ch_keys, *pub_wf, *kw_defaults))
        placeholder = PropagatorMeta(
            spec=spec,
            required_models=tuple(required_models),
            optional_models=tuple(optional_models),
            model_docs=dict(model_docs),
            channel_keys=ch_keys,
            public_wf_keys=pub_wf,
            all_aux_wf_keys=aux_wf,
            scalar_wf_keys=sc_wf,
            z_wf_keys=z_wf,
            y_wf_keys=y_wf,
            x_wf_keys=x_wf,
            location_keys=loc_keys,
            z_location_keys=z_loc_keys,
            y_location_keys=y_loc_keys,
            kw_defaults=kw_defaults,
            allowed_kwargs=allowed,
            signature=orig_sig,
            check_model_domain=check_model_domain,
        )
        full_sig = _build_signature(placeholder)
        meta = replace(placeholder, signature=full_sig)

        n_req = len(required_models)
        req_tuple, opt_tuple = meta.required_models, meta.optional_models
        ch_tuple, pub_wf_tuple, aux_wf_tuple = (
            meta.channel_keys,
            meta.public_wf_keys,
            meta.all_aux_wf_keys,
        )
        has_bg_rec = spec.is_born

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> PropagatorOutput:
            n_pos_expected = n_req + 2
            n_args = len(args)
            if n_args > n_pos_expected:
                raise TypeError(
                    f"{spec.name}() takes {n_pos_expected} positional arguments "
                    f"but {n_args} were given"
                )
            pos_vals = list(args)
            if n_args < n_pos_expected:
                for pname in expected_pos[n_args:]:
                    if pname in kwargs:
                        pos_vals.append(kwargs.pop(pname))
                    else:
                        raise TypeError(
                            f"{spec.name}() missing required argument: {pname!r}"
                        )
            normalize_compat_kwargs(spec.name, kwargs)
            for k in kwargs:
                if k not in allowed:
                    import difflib

                    close = difflib.get_close_matches(k, allowed, n=1, cutoff=0.6)
                    hint = f". Did you mean {close[0]!r}?" if close else ""
                    raise TypeError(
                        f"{spec.name}() got an unexpected keyword argument {k!r}{hint}"
                    )

            req_model_vals, grid_spacing, dt = (
                pos_vals[:n_req],
                pos_vals[n_req],
                pos_vals[n_req + 1],
            )
            if isinstance(req_model_vals[0], torch.Tensor):
                reject_model_as_grid_spacing(
                    grid_spacing, req_model_vals[0].ndim, spec.name
                )
            # Build opts from a fresh {} rather than dict(kw_defaults): PyTorch
            # 2.4 Dynamo's BuiltinVariable.call_custom_dict clones a dict
            # without clearing its source, so mutating dict(kw_defaults) before
            # a graph break silently reconstructs unmodified kw_defaults in
            # resume frames.
            opts: dict[str, Any] = {}
            opts.update(kw_defaults)
            for k in opt_tuple:
                opts[k] = None
            opts.update(kwargs)
            if pre_validate is not None:
                pre_validate(opts)

            if opts["checkpoint_segments"] is not None:
                return delegate_checkpoint_segments(
                    wrapper,
                    spec,
                    {
                        **dict(zip(req_tuple, req_model_vals, strict=True)),
                        "grid_spacing": grid_spacing,
                        "dt": dt,
                        **{k: kwargs.get(k) for k in ch_tuple},
                        **{k: kwargs.get(k) for k in pub_wf_tuple},
                        **opts,
                    },
                )

            model_dict: dict[str, Any] = dict(
                zip(req_tuple, req_model_vals, strict=True)
            )
            fe_models, fe_model_names = list(req_model_vals), list(req_tuple)
            for m_name in opt_tuple:
                m_val = opts[m_name]
                model_dict[m_name] = m_val
                if m_val is not None:
                    fe_models.append(m_val)
                    fe_model_names.append(m_name)

            raw_q_mech = opts.get("q_n_mechanisms", 1)
            q_n_mech = (
                check_q_n_mechanisms(raw_q_mech, propagator=spec.name)
                if "q_n_mechanisms" in spec.supported_options
                else 1
            )
            if q_n_mech != 1 and spec._fn_accepts_n_mechanisms(  # noqa: SLF001
                spec.auxiliary_state_names
            ):
                eff_aux = tuple(
                    dict.fromkeys(
                        n
                        for d in sorted(spec.ndims, reverse=True)
                        for n in spec._names_for_mechanisms(  # noqa: SLF001
                            spec.auxiliary_state_names, d, q_n_mech
                        )
                    )
                )
                eff_scalar_wf = tuple(dict.fromkeys((*meta.scalar_wf_keys, *eff_aux)))
            else:
                eff_aux, eff_scalar_wf = aux_wf_tuple, meta.scalar_wf_keys

            channels = {k: kwargs.get(k) for k in ch_tuple}
            init_wf_map: dict[str, torch.Tensor | None] = {
                **{k: kwargs.get(k) for k in pub_wf_tuple},
                **dict.fromkeys(eff_aux),
            }
            front = prepare_front_end(
                spec,
                models=fe_models,
                model_names=fe_model_names,
                channels=channels,
                sources=opts["sources"],
                receivers=opts["receivers"],
                bg_receivers=opts.get("bg_receivers") if has_bg_rec else None,
                storage=opts["storage"],
                storage_mode=opts["storage_mode"],
                storage_path=opts["storage_path"],
                storage_compression=opts["storage_compression"],
                backend=opts["backend"],
                initial_state=opts["initial_state"],
                initial_wavefields_map=init_wf_map,
                auxiliary_state_names_all=eff_aux,
                origin=opts["origin"],
                survey_pad=opts["survey_pad"],
                pml_freq=opts["pml_freq"],
                max_vel=opts["max_vel"],
                scalar_wavefields=eff_scalar_wf,
                z_wavefields=meta.z_wf_keys,
                y_wavefields=meta.y_wf_keys,
                x_wavefields=meta.x_wf_keys,
                location_keys=meta.location_keys,
                z_location_keys=meta.z_location_keys,
                y_location_keys=meta.y_location_keys,
                check_model_domain=check_model_domain,
                check_inputs=check_strict_bool(opts["check_inputs"], "check_inputs"),
            )
            if spec.has_forward_wavefield:
                check_strict_bool(
                    opts["backward_callback_needs_forward_wavefield"],
                    "backward_callback_needs_forward_wavefield",
                )
            check_strict_bool(opts["check_output_finite"], "check_output_finite")
            opts["accuracy"] = set_accuracy(opts["accuracy"])
            if opts["courant_number"] is not None:
                opts["courant_number"] = check_strict_float(
                    opts["courant_number"], "courant_number", positive=True
                )
            return run_physics(front, model_dict, grid_spacing, dt, opts)

        wrapper.__signature__ = full_sig  # type: ignore[attr-defined]
        wrapper.__doc__ = _compose_propagator_doc(fn.__doc__ or "", meta)
        wrapper._prop_meta = meta  # type: ignore[attr-defined]  # noqa: SLF001
        return cast("F", wrapper)

    return decorate


def _build_module_init_signature(meta: PropagatorMeta) -> inspect.Signature:
    param = inspect.Parameter
    owned = (*meta.required_models, *meta.optional_models)
    return inspect.Signature(
        [
            param("self", param.POSITIONAL_OR_KEYWORD),
            *(
                param(m, param.POSITIONAL_OR_KEYWORD, annotation=torch.Tensor)
                for m in meta.required_models
            ),
            param(
                "grid_spacing",
                param.POSITIONAL_OR_KEYWORD,
                annotation=float | Sequence[float],
            ),
            *(_kw_param(m, None, torch.Tensor | None) for m in meta.optional_models),
            _kw_param("requires_grad", None, bool | Sequence[str] | None),
            *(_kw_param(f"{m}_requires_grad", None, bool | None) for m in owned),
            _kw_param("storage", STORAGE_DEFAULT, StorageLike),
            _kw_param("storage_mode", None, StorageMode | None),
            _kw_param("storage_path", None, StoragePath | None),
            _kw_param("storage_compression", None, bool | None),
        ],
        return_annotation=None,
    )


def _build_module_forward_signature(meta: PropagatorMeta) -> inspect.Signature:
    excluded = {*meta.required_models, *meta.optional_models, "grid_spacing"}
    return inspect.Signature(
        [
            inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD),
            *(p for n, p in meta.signature.parameters.items() if n not in excluded),
        ],
        return_annotation=PropagatorOutput,
    )


class _StorageModuleBase(torch.nn.Module):
    """Shared model ownership, ``grid_spacing``, and ``Storage`` policy base."""

    grid_spacing: float | abc.Sequence[float]
    storage: Storage | None
    _functional: Callable[..., PropagatorOutput]
    _prop_meta: PropagatorMeta

    def _register_models(
        self,
        meta: PropagatorMeta,
        req_vals: abc.Mapping[str, Any],
        opt_vals: abc.Mapping[str, Any],
        requires_grad: bool | Sequence[str] | None,
        individual: abc.Mapping[str, bool | None],
        class_label: str,
    ) -> None:
        owned = (*meta.required_models, *meta.optional_models)
        supplied = [
            *meta.required_models,
            *(m for m in meta.optional_models if opt_vals[m] is not None),
        ]
        grad = resolve_requires_grad(
            requires_grad, owned, supplied, individual, class_label
        )
        for m in meta.required_models:
            setattr(self, m, make_model_parameter(req_vals[m], grad[m], m))
        for m in meta.optional_models:
            val = opt_vals[m]
            setattr(
                self,
                m,
                make_model_parameter(val, grad[m], m) if val is not None else None,
            )

    def _init_storage(
        self,
        grid_spacing: float | abc.Sequence[float],
        storage: StorageLike,
        storage_mode: StorageMode | None,
        storage_path: StoragePath | None,
        storage_compression: bool | None,
    ) -> None:
        self.grid_spacing = grid_spacing
        self.storage = resolve_storage(
            storage, storage_mode, storage_path, storage_compression
        )

    def _effective_storage(self) -> Storage:
        return Storage() if self.storage is None else self.storage

    @property
    def storage_mode(self) -> StorageMode:
        """Resolved default storage mode for this module."""
        return self._effective_storage().mode

    @storage_mode.setter
    def storage_mode(self, value: StorageMode) -> None:
        eff = self._effective_storage()
        self.storage = Storage(
            mode=value,
            path=eff.path if value == "disk" else None,
            lossy_compression=False if value == "none" else eff.lossy_compression,
            dtype=None if value == "none" else eff.dtype,
        )

    @property
    def storage_path(self) -> StoragePath | None:
        """Resolved default storage path for this module."""
        return self._effective_storage().path

    @storage_path.setter
    def storage_path(self, value: StoragePath | None) -> None:
        eff = self._effective_storage()
        self.storage = Storage(
            mode=eff.mode,
            path=value,
            lossy_compression=eff.lossy_compression,
            dtype=eff.dtype,
        )

    @property
    def storage_compression(self) -> bool:
        """Whether 8-bit lossy checkpoint compression is enabled by default."""
        return self._effective_storage().lossy_compression

    @storage_compression.setter
    def storage_compression(self, value: bool) -> None:
        eff = self._effective_storage()
        self.storage = Storage(
            mode=eff.mode,
            path=eff.path,
            lossy_compression=value,
            dtype=None if value else eff.dtype,
        )

    def _call_storage(
        self,
        storage: StorageLike,
        storage_mode: StorageMode | None,
        storage_path: StoragePath | None,
        storage_compression: bool | None,
    ) -> StorageLike:
        if (
            storage is None
            and self.storage is not None
            and any(
                v is not None for v in (storage_mode, storage_path, storage_compression)
            )
        ):
            eff_mode = self.storage.mode if storage_mode is None else storage_mode
            eff_path = (
                (self.storage.path if eff_mode == "disk" else None)
                if storage_path is None
                else storage_path
            )
            eff_comp = (
                (False if eff_mode == "none" else self.storage.lossy_compression)
                if storage_compression is None
                else storage_compression
            )
            eff_dtype = None if (eff_mode == "none" or eff_comp) else self.storage.dtype
            return Storage(
                mode=eff_mode,
                path=eff_path,
                lossy_compression=eff_comp,
                dtype=eff_dtype,
            )
        override = resolve_storage(
            storage, storage_mode, storage_path, storage_compression
        )
        if override is None:
            override = self.storage
        return STORAGE_DEFAULT if override is None else override

    def _forward_impl(
        self, dt: float, kwargs: dict[str, Any], *, reject_optional_models: bool
    ) -> PropagatorOutput:
        meta = self._prop_meta
        eff_storage = self._call_storage(
            kwargs.pop("storage", STORAGE_DEFAULT),
            kwargs.pop("storage_mode", None),
            kwargs.pop("storage_path", None),
            kwargs.pop("storage_compression", None),
        )
        req_models = [getattr(self, m) for m in meta.required_models]
        if (
            reject_optional_models
            and meta.spec.name == "scalar_born"
            and "scatter" in kwargs
        ):
            raise TypeError(
                f"{type(self).__name__}.forward() does not accept model "
                "keyword argument 'scatter'; pass 'dv' to the constructor."
            )
        for m in meta.optional_models:
            if reject_optional_models and m in kwargs:
                raise TypeError(
                    f"{type(self).__name__}.forward() does not accept model "
                    f"keyword argument {m!r}; pass it to the constructor."
                )
            val = getattr(self, m)
            if val is not None:
                kwargs[m] = val
        return self._functional(
            *req_models, self.grid_spacing, dt, storage=eff_storage, **kwargs
        )


class PropagatorModule(_StorageModuleBase):
    """Unified ``nn.Module`` base class for all 10 Deepwave propagators."""

    _spec: PropagatorSpec

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        fn = getattr(cls, "_functional", None)
        meta: PropagatorMeta | None = (
            None if fn is None else getattr(fn, "_prop_meta", None)
        )
        if meta is None:
            return
        cls._prop_meta = meta

        def _sub_init(self: "PropagatorModule", *args: Any, **kw: Any) -> None:
            PropagatorModule.__init__(self, *args, **kw)

        def _sub_forward(
            self: "PropagatorModule", dt: float, **kw: Any
        ) -> PropagatorOutput:
            return self._forward_impl(dt, kw, reject_optional_models=True)

        _sub_init.__signature__ = _build_module_init_signature(meta)  # type: ignore[attr-defined]
        fwd_sig = _build_module_forward_signature(meta)
        _sub_forward.__signature__ = fwd_sig  # type: ignore[attr-defined]
        _sub_init.__doc__ = f"Initialise the :class:`{cls.__name__}` module."
        arg_entries = _compose_arg_entries(meta)
        fwd_arg_lines = "\n".join(
            arg_entries[p]
            for p in fwd_sig.parameters
            if p != "self" and p in arg_entries
        )
        _sub_forward.__doc__ = (
            "Perform forward propagation/modelling.\n\n"
            "Uses the models, ``grid_spacing``, and default storage stored on "
            "this module; all other keyword arguments match "
            f":func:`deepwave.{meta.spec.name}`.\n\n"
            f"Args:\n{fwd_arg_lines}\n"
        )
        cls.__init__ = _sub_init  # type: ignore[method-assign]
        cls.forward = _sub_forward

        base_doc = inspect.cleandoc(
            cls.__doc__
            or f"``nn.Module`` wrapper for :func:`deepwave.{meta.spec.name}`."
        )
        model_lines = "\n".join(
            _format_model_doc(m, meta.model_docs.get(m, f"Model tensor ``{m}``."))
            for m in (*meta.required_models, *meta.optional_models)
        )
        cls.__doc__ = (
            f"{base_doc}\n\n"
            f"Stability: {meta.spec.status} (see :doc:`/stability`).\n\n"
            f"{_axis_note(meta.spec)}\n\n"
            f"Args:\n{model_lines}\n"
            f"{SHARED_PROPAGATOR_ARGS_DOC['grid_spacing']}\n"
            "    requires_grad: ``bool`` or sequence of model names selecting which\n"
            "        owned models require gradients (mutually exclusive with\n"
            "        ``<model>_requires_grad``).\n"
            f"{SHARED_PROPAGATOR_ARGS_DOC['storage']}\n"
            f"{SHARED_PROPAGATOR_ARGS_DOC['storage_mode']}\n"
            f"{SHARED_PROPAGATOR_ARGS_DOC['storage_path']}\n"
            f"{SHARED_PROPAGATOR_ARGS_DOC['storage_compression']}\n\n"
            f"{MODEL_OWNERSHIP_DOC}\n"
        )

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__()
        meta = self._prop_meta
        req, opt = meta.required_models, meta.optional_models
        owned = (*req, *opt)
        expected_pos = [*req, "grid_spacing"]

        if len(args) > len(expected_pos):
            raise TypeError(
                f"{type(self).__name__}.__init__() takes {len(expected_pos) + 1} "
                "positional "
                f"arguments but {len(args) + 1} were given"
            )
        pos_vals = list(args)
        if len(args) < len(expected_pos):
            for pname in expected_pos[len(args) :]:
                if pname in kwargs:
                    pos_vals.append(kwargs.pop(pname))
                else:
                    raise TypeError(
                        f"{type(self).__name__}() missing required argument: {pname!r}"
                    )
        if isinstance(pos_vals[0], torch.Tensor):
            reject_model_as_grid_spacing(
                pos_vals[len(req)], pos_vals[0].ndim, meta.spec.name
            )
        if kwargs:
            _compat.normalize_module_init_kwargs(meta.spec.name, kwargs)
        allowed_kw = {
            *opt,
            "requires_grad",
            *(f"{m}_requires_grad" for m in owned),
            "storage",
            "storage_mode",
            "storage_path",
            "storage_compression",
        }
        for k in kwargs:
            if k not in allowed_kw:
                raise TypeError(
                    f"{type(self).__name__}() got an unexpected keyword argument {k!r}"
                )
        if meta.spec.name == "scalar_born" and kwargs.get("dv") is None:
            raise DeepwaveValueError(
                "scalar_born: at least one scattering model (dv) must be provided."
            )
        if meta.spec.name == "elastic_vti" and isinstance(pos_vals[0], torch.Tensor):
            gs_arg = pos_vals[len(req)]
            ndim_hint: int | None = None
            if isinstance(gs_arg, abc.Sequence) and not isinstance(
                gs_arg, (str, bytes)
            ):
                ndim_hint = len(gs_arg)
            elif pos_vals[0].ndim == 2:
                ndim_hint = 2
            elif pos_vals[0].ndim == 4:
                ndim_hint = 3
            if ndim_hint == 3 and kwargs.get("c66") is None:
                raise DeepwaveValueError(
                    "elastic_vti: c66 is required for 3-D propagation."
                )
            if ndim_hint == 2 and kwargs.get("c66") is not None:
                raise DeepwaveValueError(
                    "elastic_vti: c66 is only used in 3-D propagation "
                    "(got c66 for a 2-D model)."
                )

        self._register_models(
            meta,
            dict(zip(req, pos_vals[: len(req)], strict=True)),
            {m: kwargs.get(m) for m in opt},
            kwargs.get("requires_grad"),
            {m: kwargs.get(f"{m}_requires_grad") for m in owned},
            type(self).__name__,
        )
        self._init_storage(
            pos_vals[len(req)],
            kwargs.get("storage", STORAGE_DEFAULT),
            kwargs.get("storage_mode"),
            kwargs.get("storage_path"),
            kwargs.get("storage_compression"),
        )


def setup_from_opts(
    spec: PropagatorSpec,
    front: FrontEndInputs,
    grid_spacing: Any,
    dt: float,
    opts: dict[str, Any],
    **kwargs: Any,
) -> SurveySetup:
    return setup_survey_and_grid(
        spec,
        front,
        grid_spacing=grid_spacing,
        dt=dt,
        accuracy=opts["accuracy"],
        pml_width=opts["pml_width"],
        boundary=opts["boundary"],
        courant_number=opts["courant_number"],
        survey_pad=opts["survey_pad"],
        nt=opts["nt"],
        model_gradient_sampling_interval=opts["model_gradient_sampling_interval"],
        freq_taper_frac=opts["freq_taper_frac"],
        time_pad_frac=opts["time_pad_frac"],
        time_taper=opts["time_taper"],
        location_interpolation=opts["location_interpolation"],
        location_interpolation_halfwidth=opts["location_interpolation_halfwidth"],
        callback_frequency=opts["callback_frequency"],
        initial_state=opts["initial_state"],
        is_mpml=(
            not isinstance(opts.get("mpml_fraction", 0.0), bool)
            and float(opts.get("mpml_fraction", 0.0)) > 0.0
        ),
        is_pm=opts.get("surface_method", "ivm") == "pm",
        has_callbacks=(
            opts["forward_callback"] is not None
            or opts["backward_callback"] is not None
        ),
        **kwargs,
    )


def normalize_compat_kwargs(spec_name: str, kwargs: dict[str, Any]) -> None:
    """Normalise v0.0.27/v0.1.0 deprecated keyword arguments once in-place."""
    if kwargs:
        _compat.normalize_propagator_kwargs(spec_name, kwargs)


def finalize_from_opts(
    spec: PropagatorSpec,
    front: FrontEndInputs,
    setup: SurveySetup,
    user_dt: float,
    opts: dict[str, Any],
    **kwargs: Any,
) -> PropagatorOutput:
    return finalize_and_run(
        spec,
        front,
        setup,
        user_dt=user_dt,
        requested_mgsi=opts["model_gradient_sampling_interval"],
        forward_callback=opts["forward_callback"],
        backward_callback=opts["backward_callback"],
        check_output_finite=opts["check_output_finite"],
        **kwargs,
    )
