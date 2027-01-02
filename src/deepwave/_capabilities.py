"""Declared capability matrix, runtime conformance probes, and RST table generators."""

import dataclasses
import inspect
import tempfile
import warnings
from collections.abc import Callable
from typing import Any, cast

import torch

import deepwave
from deepwave._engine import PROPAGATOR_NAMES, PropagatorSpec, propagator_spec
from deepwave._engine import native as _native
from deepwave._exceptions import DeepwaveTypeError, DeepwaveValueError
from deepwave.checkpointing import _get_spec
from deepwave.wavelets import ricker

jvp: Any = cast("Any", torch.func).jvp
vmap: Any = cast("Any", torch.func).vmap

_DTYPE = torch.float64
_N, _NT, _DX, _DT, _FREQ, _MAX_VEL = 10, 6, 5.0, 0.001, 25.0, 4000.0

_REC_NAME: dict[str, str] = {
    "scalar": "receiver_amplitudes",
    "scalar_born": "sc_receiver_amplitudes",
    "acoustic": "receiver_amplitudes_p",
    "acoustic_born": "sc_receiver_amplitudes_p",
    "acoustic_vti": "receiver_amplitudes_x",
    "viscoacoustic": "receiver_amplitudes_p",
    "elastic": "receiver_amplitudes_p",
    "elastic_born": "sc_receiver_amplitudes_p",
    "elastic_vti": "receiver_amplitudes_p",
    "viscoelastic": "receiver_amplitudes_p",
}


def _survey(ndim: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    src = ricker(_FREQ, _NT, _DT, 1.5 / _FREQ).to(_DTYPE).reshape(1, 1, -1)
    sl = torch.tensor([[[_N // 2] * ndim]])
    rl = torch.tensor([[[min(_N // 2 + 2, _N - 1)] * ndim]])
    return src, sl, rl


def _base_kwargs(prop: str, ndim: int, backend: str | None) -> dict[str, Any]:
    src, sl, rl = _survey(ndim)
    kwargs: dict[str, Any] = {
        "grid_spacing": _DX,
        "dt": _DT,
        "pml_width": 2,
        "accuracy": 2,
        "max_vel": _MAX_VEL,
        "backend": backend if backend else "auto",
    }
    spec = deepwave.spec(prop)
    if prop == "acoustic_vti":
        src_ch = rec_ch = "x"
    else:
        src_ch, rec_ch = spec.source_channels(ndim)[0], spec.receiver_channels(ndim)[0]
    kwargs[spec.source_amplitudes_kwarg(src_ch)] = src
    kwargs[spec.source_locations_kwarg(src_ch)] = sl
    kwargs[spec.receiver_locations_kwarg(rec_ch)] = rl
    if prop in ("viscoacoustic", "viscoelastic"):
        kwargs["q_freq"] = _FREQ
    return kwargs


def _models(prop: str, ndim: int) -> tuple[torch.Tensor, ...]:
    s = (_N,) * ndim

    def f(val: float) -> torch.Tensor:
        return torch.full(s, val, dtype=_DTYPE)

    if prop in ("scalar", "scalar_born"):
        return (f(1500.0),)
    if prop in ("acoustic", "acoustic_born"):
        return (f(1500.0), f(1000.0))
    if prop == "acoustic_vti":
        return (f(9.0e9), f(3.0e9), f(9.0e9), f(1.0 / 1000.0))
    if prop == "viscoacoustic":
        return (f(1500.0), f(1000.0), f(30.0))
    if prop in ("elastic", "elastic_born"):
        return (f(4.0e9), f(2.0e9), f(1.0 / 1000.0))
    if prop == "elastic_vti":
        return (f(9.0e9), f(3.0e9), f(9.0e9), f(2.0e9), f(1.0 / 1000.0))
    if prop == "viscoelastic":
        q = f(30.0)
        return (f(4.0e9), f(2.0e9), f(1.0 / 1000.0), q, q)
    raise DeepwaveValueError(f"unknown propagator {prop!r}")


def _extra_kwargs(prop: str, ndim: int) -> dict[str, Any]:
    s = (_N,) * ndim
    zeros = torch.zeros(s, dtype=_DTYPE)
    _, _, rl = _survey(ndim)
    if prop == "scalar_born":
        return {"dv": torch.full(s, 20.0, dtype=_DTYPE), "bg_receiver_locations": rl}
    if prop == "acoustic_born":
        return {
            "dv": torch.full(s, 20.0, dtype=_DTYPE),
            "drho": zeros,
            "bg_receiver_locations_p": rl,
        }
    if prop == "elastic_born":
        return {
            "dlamb": torch.full(s, 1e8, dtype=_DTYPE),
            "dmu": torch.full(s, 5e7, dtype=_DTYPE),
            "dbuoyancy": zeros,
            "bg_receiver_locations_p": rl,
        }
    if prop == "elastic_vti" and ndim == 3:
        return {"c66": torch.full(s, 2.0e9, dtype=_DTYPE)}
    return {}


def _receiver_index(prop: str, ndim: int) -> int:
    return propagator_spec(prop).output_names(ndim).index(_REC_NAME[prop])


def _call(
    prop: str,
    ndim: int,
    backend: str | None,
    primary_model: torch.Tensor | None = None,
    **overrides: Any,
) -> tuple[torch.Tensor, ...]:
    fn = getattr(deepwave, prop)
    models_override = overrides.pop("_models_override", None)
    models = tuple(models_override) if models_override else _models(prop, ndim)
    if primary_model is not None:
        models = (primary_model, *models[1:])
    kwargs = _base_kwargs(prop, ndim, backend)
    kwargs.update(_extra_kwargs(prop, ndim))
    kwargs.update(overrides)
    return cast("tuple[torch.Tensor, ...]", fn(*models, **kwargs))


def _receiver(
    prop: str,
    ndim: int,
    backend: str | None,
    primary_model: torch.Tensor | None = None,
    **overrides: Any,
) -> torch.Tensor:
    return _call(prop, ndim, backend, primary_model, **overrides)[
        _receiver_index(prop, ndim)
    ]


def _succeeds(fn: Callable[[], Any]) -> bool:
    def finite(v: Any) -> bool:
        if isinstance(v, torch.Tensor):
            return not (v.is_floating_point() or v.is_complex()) or bool(
                torch.isfinite(v).all()
            )
        if isinstance(v, (tuple, list)):
            return all(finite(x) for x in v)
        if isinstance(v, dict):
            return all(finite(x) for x in v.values())
        return True

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return finite(fn())
    except Exception:  # noqa: BLE001
        return False


def _probe_dims(name: str) -> tuple[int, ...]:
    return tuple(
        d
        for d in (1, 2, 3)
        if _succeeds(lambda d=d: _receiver(name, d, None))  # type: ignore[misc]
    )


def _has_compiled_backend(name: str) -> bool:
    try:
        spec = propagator_spec(name)
        _native.validate_compiled_target(spec, 2, 2, torch.float64, torch.device("cpu"))
    except (AttributeError, KeyError, ValueError, RuntimeError):
        return False
    return bool(spec.has_compiled_backend)


def _probe_backends(name: str) -> str:
    has_compiled = _has_compiled_backend(name)
    compile_ok = _succeeds(lambda: _receiver(name, 2, "torch_compile"))
    if has_compiled and compile_ok:
        return "``auto`` (default), ``compiled``, ``eager``, ``torch_compile``"
    if compile_ok:
        return (
            "``auto`` (default, resolves to ``eager``), ``eager``, "
            "``torch_compile`` (no compiled C/CUDA backend; "
            "``compiled`` raises NotImplementedError)"
        )
    if has_compiled:
        return (
            "``auto`` (default), ``compiled``, ``eager`` "
            "(``torch_compile`` raises NotImplementedError)"
        )
    return (
        "``auto`` (default, resolves to ``eager``), ``eager`` only "
        "(``compiled``/``torch_compile`` raise NotImplementedError)"
    )


_BOUNDARY_PROBES: tuple[tuple[str, list[str], bool], ...] = (
    ("free on every face", ["free"] * 4, True),
    ("free on the low faces", ["free", "pml", "free", "pml"], True),
    ("rigid on every face", ["rigid"] * 4, True),
    ("rigid on the low faces", ["rigid", "pml", "rigid", "pml"], True),
    ("periodic", ["periodic"] * 4, True),
    ("pml", ["pml"] * 4, False),
    ("mixed per-face combination", ["free", "pml", "rigid", "pml"], True),
)


def _probe_boundary_faces(name: str) -> str:
    backends: dict[str, list[str]] = {}
    for backend, label in ((None, "default"), ("eager", "eager")):
        for face, boundary, zero_pml in _BOUNDARY_PROBES:
            overrides: dict[str, Any] = {"boundary": boundary, "accuracy": 4}
            if zero_pml:
                overrides["pml_width"] = [0, 0, 0, 0]
            if _succeeds(
                lambda b=backend, o=overrides: _receiver(name, 2, b, **o)  # type: ignore[misc]
            ):
                backends.setdefault(face, []).append(label)
    groups: dict[tuple[str, ...], list[str]] = {}
    for face, _, _ in _BOUNDARY_PROBES:
        groups.setdefault(tuple(backends.get(face, ())), []).append(face)
    return "; ".join(
        f"{', '.join(faces)} ({' + '.join(labels) if labels else 'not accepted'})"
        for labels, faces in groups.items()
    )


def _probe_option_backends(
    name: str,
    option_name: str,
    targets: tuple[tuple[str | None, str], ...],
    probe_fn: Callable[[str | None], Any],
    *,
    tag: str = "",
    eager_only_label: str | None = None,
) -> str:
    if option_name not in _get_spec(getattr(deepwave, name)).supported_options:
        return "no"
    ok = [label for b, label in targets if _succeeds(lambda b=b: probe_fn(b))]  # type: ignore[misc]
    all_labels = {label for _, label in targets}
    prefix = f"{tag}, " if tag else ""
    if set(ok) == all_labels:
        return f"yes ({prefix}all backends)"
    if eager_only_label is not None and ok == ["eager"]:
        return eager_only_label
    if ok:
        return f"yes ({prefix}{' + '.join(ok)} only)"
    if tag:
        return f"yes (signature only; {tag} rejected at runtime on every backend)"
    return "yes (signature only; rejected at runtime on every backend)"


def _probe_mpml_fraction(name: str) -> str:
    return _probe_option_backends(
        name,
        "mpml_fraction",
        (("compiled", "compiled"), ("eager", "eager")),
        lambda b: _receiver(name, 2, b, mpml_fraction=0.1),
        eager_only_label="yes (eager, torch_compile)",
    )


def _vacuum_models(name: str, ndim: int) -> list[torch.Tensor]:
    models = list(_models(name, ndim))
    for i in (0, 1, 2):
        m = models[i].clone()
        m[0] = 0.0
        models[i] = m
    return models


def _probe_surface_method(name: str) -> str:
    return _probe_option_backends(
        name,
        "surface_method",
        ((None, "default"), ("eager", "eager")),
        lambda b: _receiver(
            name,
            2,
            b,
            surface_method="pm",
            _models_override=_vacuum_models(name, 2),
        ),
        tag='"pm"',
    )


def _probe_q_options(name: str) -> str:
    return _probe_option_backends(
        name,
        "q_freq",
        ((None, "default"), ("eager", "eager")),
        lambda b: _receiver(name, 2, b, q_freq=25.0),
    )


def _probe_storage_modes(name: str) -> tuple[str, ...]:
    with tempfile.TemporaryDirectory() as path:
        return tuple(
            mode
            for mode in ("device", "cpu", "disk", "none")
            if _succeeds(
                lambda m=mode: _receiver(  # type: ignore[misc]
                    name,
                    2,
                    None,
                    storage_mode=m,
                    **({"storage_path": path} if m == "disk" else {}),  # type: ignore[arg-type]
                )
            )
        )


def _python_backend_storage_modes(name: str) -> tuple[str, ...]:
    return _get_spec(getattr(deepwave, name)).python_backend_storage_modes


def _probe_batching(name: str) -> str:
    primary = _models(name, 2)[0]
    batch = torch.stack([primary, primary * 1.001, primary * 1.002])
    ok = [
        label
        for b, label in ((None, "default"), ("eager", "eager"))
        if _succeeds(
            lambda b=b: vmap(lambda v: _receiver(name, 2, b, v))(batch)  # type: ignore[misc]
        )
    ]
    return (
        f"yes, over models, sources & wavefields ({' + '.join(ok)})"
        if ok
        else "not supported"
    )


def _probe_second_order(name: str) -> str:
    ok = []
    for b, label in ((None, "default"), ("eager", "eager")):
        primary = _models(name, 2)[0].clone().requires_grad_(True)

        def run(dt: float, b: str | None = b, p: torch.Tensor = primary) -> Any:
            out = _receiver(name, 2, b, p, dt=dt, pml_freq=_FREQ)
            (g,) = torch.autograd.grad((out**2).sum(), p, create_graph=True)
            (g2,) = torch.autograd.grad((g * torch.ones_like(g)).sum(), p)
            return out, g, g2

        if _succeeds(lambda: run(_DT / 5)):
            ok.append(
                f"{label} (effective stride 1)"
                if not _succeeds(lambda: run(_DT))
                else label
            )
    return " + ".join(ok) if ok else "not supported"


def _probe_jvp(name: str) -> str:
    ok = []
    for b, label in ((None, "default"), ("eager", "eager")):
        primary = _models(name, 2)[0]
        tangent = torch.ones_like(primary)

        def run(
            b: str | None = b, p: torch.Tensor = primary, t: torch.Tensor = tangent
        ) -> Any:
            primal, deriv = jvp(lambda v: _receiver(name, 2, b, v), (p,), (t,))
            if not (
                bool(torch.isfinite(primal).all())
                and bool(torch.isfinite(deriv).all())
                and bool((deriv != 0).any())
            ):
                raise AssertionError("JVP probe must have a finite nonzero derivative")
            return primal, deriv

        if _succeeds(run):
            ok.append(label)
    return " + ".join(ok) if ok else "not supported"


def _probe_forward_callback(name: str) -> bool:
    fired: list[int] = []
    return _succeeds(
        lambda: _call(name, 2, None, forward_callback=lambda s: fired.append(s.step))
    ) and bool(fired)


def _probe_backward_callback(name: str) -> tuple[str, bool]:
    ok: list[str] = []
    role_forward = False
    extra: dict[str, Any] = (
        {"backward_callback_needs_forward_wavefield": True}
        if _get_spec(getattr(deepwave, name)).has_forward_wavefield
        else {}
    )
    for b, label in ((None, "default"), ("eager", "eager")):
        fired: list[int] = []
        roles: list[bool] = []

        def cb(state: Any, f: list[int] = fired, r: list[bool] = roles) -> None:
            f.append(state.step)
            try:
                state.get_wavefield("__deepwave_capabilities_probe__", role="forward")
                r.append(True)
            except KeyError:
                r.append(True)
            except NotImplementedError:
                r.append(False)

        primary = _models(name, 2)[0].clone().requires_grad_(True)

        def run(
            b: str | None = b,
            cb: Callable[[Any], None] = cb,
            p: torch.Tensor = primary,
        ) -> Any:
            out = _receiver(name, 2, b, p, backward_callback=cb, **extra)
            backward_fn: Any = out.sum().backward
            backward_fn()
            if p.grad is None:
                raise AssertionError("backward probe did not produce a model gradient")
            return out, p.grad

        if _succeeds(run) and fired:
            ok.append(label)
            if any(roles):
                role_forward = True
    return (" + ".join(ok), role_forward) if ok else ("not supported", False)


def _propagator_status(name: str) -> str:
    return _get_spec(getattr(deepwave, name)).status


@dataclasses.dataclass(frozen=True)
class PropagatorCapabilities:
    name: str
    status: str
    dims: tuple[int, ...]
    backends: str
    boundary_faces: str
    storage_modes: tuple[str, ...]
    python_backend_storage_modes: tuple[str, ...]
    mpml_fraction: str
    surface_method: str
    q_options: str
    batching: str
    second_order: str
    jvp: str
    forward_callback: bool
    backward_callback: str
    role_forward: bool


_BOUNDARY_FACES = {
    "scalar": (
        "free on every face, free on the low faces, rigid on every face, "
        "rigid on the low faces, periodic, pml, mixed per-face combination "
        "(default + eager)"
    ),
    "acoustic": (
        "free on every face, periodic (not accepted); free on the low faces, "
        "rigid on every face, rigid on the low faces, pml, mixed per-face "
        "combination (default + eager)"
    ),
    "acoustic_vti": (
        "free on every face, free on the low faces, periodic, mixed per-face "
        "combination (not accepted); rigid on every face, rigid on the low "
        "faces, pml (default + eager)"
    ),
    "elastic": (
        "free on every face, free on the low faces, rigid on every face, "
        "periodic, mixed per-face combination (not accepted); rigid on the "
        "low faces, pml (default + eager)"
    ),
}


def declared_capabilities(
    names: tuple[str, ...] = PROPAGATOR_NAMES,
) -> list[PropagatorCapabilities]:
    """Return declared capability rows without executing any propagator."""
    backends = "``auto`` (default), ``compiled``, ``eager``, ``torch_compile``"
    storage = ("device", "cpu", "disk", "none")
    rows = []
    for name in names:
        spec = propagator_spec(name)
        family = (
            "scalar"
            if name in ("scalar", "scalar_born")
            else "acoustic"
            if name in ("acoustic", "acoustic_born", "viscoacoustic")
            else "acoustic_vti"
            if name == "acoustic_vti"
            else "elastic"
        )
        compiled_higher = name in ("scalar", "acoustic", "elastic")
        rows.append(
            PropagatorCapabilities(
                name=name,
                status=spec.status,
                dims=spec.ndims,
                backends=backends,
                boundary_faces=_BOUNDARY_FACES[family],
                storage_modes=storage,
                python_backend_storage_modes=spec.python_backend_storage_modes,
                mpml_fraction="yes (all backends)"
                if "mpml_fraction" in spec.supported_options
                else "no",
                surface_method='yes ("pm", all backends)'
                if "surface_method" in spec.supported_options
                else "no",
                q_options="yes (all backends)"
                if "q_freq" in spec.supported_options
                else "no",
                batching="yes, over models, sources & wavefields (default + eager)",
                second_order="default (effective stride 1) + eager"
                if compiled_higher
                else "eager",
                jvp="default + eager" if compiled_higher else "eager",
                forward_callback=True,
                backward_callback="default + eager"
                if spec.python_backend_backward_callback
                else "default",
                role_forward=spec.has_forward_wavefield,
            )
        )
    return rows


def probe_capabilities(
    names: tuple[str, ...] = PROPAGATOR_NAMES,
) -> list[PropagatorCapabilities]:
    """Probe every propagator at runtime for declaration conformance."""
    rows = []
    for name in names:
        bwd_cb, role_fwd = _probe_backward_callback(name)
        rows.append(
            PropagatorCapabilities(
                name=name,
                status=_propagator_status(name),
                dims=_probe_dims(name),
                backends=_probe_backends(name),
                boundary_faces=_probe_boundary_faces(name),
                storage_modes=_probe_storage_modes(name),
                python_backend_storage_modes=_python_backend_storage_modes(name),
                mpml_fraction=_probe_mpml_fraction(name),
                surface_method=_probe_surface_method(name),
                q_options=_probe_q_options(name),
                batching=_probe_batching(name),
                second_order=_probe_second_order(name),
                jvp=_probe_jvp(name),
                forward_callback=_probe_forward_callback(name),
                backward_callback=bwd_cb,
                role_forward=role_fwd,
            )
        )
    return rows


def _yn(value: bool) -> str:
    return "yes" if value else "no"


def _list_table(title: str, header: list[str], body: list[list[str]]) -> list[str]:
    lines = [title, "-" * len(title), "", ".. list-table::", "   :header-rows: 1", ""]
    lines.append("   * - " + "\n     - ".join(header))
    lines.extend("   * - " + "\n     - ".join(row) for row in body)
    lines.append("")
    return lines


def _render_storage_modes(r: PropagatorCapabilities) -> str:
    python = ", ".join(r.python_backend_storage_modes)
    if not propagator_spec(r.name).has_compiled_backend:
        return f"``eager``/``torch_compile``: {python}"
    return (
        f"``compiled``: {', '.join(r.storage_modes)}; "
        f"``eager``/``torch_compile``: {python}"
    )


def capabilities_rst(rows: list[PropagatorCapabilities] | None = None) -> str:
    """Render the capability matrix as Sphinx RST list-tables."""
    if rows is None:
        rows = declared_capabilities()
    lines = _list_table(
        "Scope and backends",
        [
            "Propagator",
            "Status",
            "Dims",
            "Backends",
            "Boundary faces accepted",
            "Storage modes",
        ],
        [
            [
                f"``{r.name}``",
                r.status,
                ", ".join(f"{d}-D" for d in r.dims),
                r.backends,
                r.boundary_faces,
                _render_storage_modes(r),
            ]
            for r in rows
        ],
    )
    lines += _list_table(
        "Physics options and differentiation",
        [
            "Propagator",
            "mpml_fraction",
            "surface_method",
            "Q options",
            "Batching (vmap)",
            "Second-order (create_graph)",
            "jvp",
        ],
        [
            [
                f"``{r.name}``",
                r.mpml_fraction,
                r.surface_method,
                r.q_options,
                r.batching,
                r.second_order,
                r.jvp,
            ]
            for r in rows
        ],
    )
    lines += _list_table(
        "Callbacks",
        [
            "Propagator",
            "forward_callback",
            "backward_callback",
            'get_wavefield(role="forward")',
        ],
        [
            [
                f"``{r.name}``",
                _yn(r.forward_callback),
                r.backward_callback,
                _yn(r.role_forward),
            ]
            for r in rows
        ],
    )
    return "\n".join(lines) + "\n"


def _spec_n_mechanisms(spec: PropagatorSpec) -> int | None:
    param = inspect.signature(spec.wavefield_names).parameters.get("n_mechanisms")
    if param is None:
        return None
    if not isinstance(param.default, int):
        raise DeepwaveTypeError(
            f"{spec.name}'s wavefield_names has no default n_mechanisms"
        )
    return param.default


@dataclasses.dataclass(frozen=True)
class PropagatorInternalNames:
    name: str
    ndim: int
    models: tuple[str, ...]
    wavefields: tuple[str, ...]
    auxiliary: tuple[str, ...]
    n_mechanisms: int | None


def internal_names(
    names: tuple[str, ...] = PROPAGATOR_NAMES,
) -> list[PropagatorInternalNames]:
    """Return internal callback names for every ``(propagator, ndim)`` pair."""
    rows = []
    for name in names:
        spec = propagator_spec(name)
        for ndim in spec.ndims:
            wfs = tuple(spec.wavefield_names(ndim))
            to_int = spec.internal_state_name_map(ndim)
            aux = {to_int.get(pub, pub) for pub in spec.auxiliary_state_names(ndim)}
            missing = aux - set(wfs)
            if missing:
                raise AssertionError(
                    f"{name} ({ndim}-D) declares auxiliary state names "
                    f"{sorted(missing)} "
                    f"not in internal wavefield names {list(wfs)}."
                )
            rows.append(
                PropagatorInternalNames(
                    name=name,
                    ndim=ndim,
                    models=tuple(spec.model_names(ndim)),
                    wavefields=wfs,
                    auxiliary=tuple(n for n in wfs if n in aux),
                    n_mechanisms=_spec_n_mechanisms(spec),
                )
            )
    return rows


def _names_cell(names: tuple[str, ...]) -> str:
    return ", ".join(f"``{n}``" for n in names) if names else "(none)"


def _dims_cell(row: PropagatorInternalNames) -> str:
    return (
        f"{row.ndim}-D"
        if row.n_mechanisms is None
        else f"{row.ndim}-D, ``q_n_mechanisms={row.n_mechanisms}``"
    )


def callback_names_rst(rows: list[PropagatorInternalNames] | None = None) -> str:
    """Render internal callback names as a Sphinx RST list-table."""
    if rows is None:
        rows = internal_names()
    lines = _list_table(
        "Internal names, per propagator",
        [
            "Propagator",
            "Dimensionality",
            "Models (``get_model``, ``get_gradient``)",
            "Wavefields (``get_wavefield``)",
            "Of which absorbing-boundary/attenuation auxiliary",
        ],
        [
            [
                f"``{r.name}``",
                _dims_cell(r),
                _names_cell(r.models),
                _names_cell(r.wavefields),
                _names_cell(r.auxiliary),
            ]
            for r in rows
        ],
    )
    return "\n".join(lines) + "\n"
