"""Import-surface tests for Deepwave's clean public namespace.

Locks the exact public root namespace ``deepwave.__all__``, verifies that
privatised internal modules live exclusively under ``_``-prefixed names,
and enforces bidirectional parity between ``__all__`` and ``docs/``.
"""

import importlib
import os
import pathlib
import re
import subprocess
import sys
import types
import warnings

import pytest

import deepwave

_EXPECTED_ALL = {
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
    "DEFAULT_COURANT_NUMBER",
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
    "MigrationWarning",
    "PmlFreqInferenceWarning",
    "ZeroWidthFaceWarning",
    "Hicks",
    "IGNORE_LOCATION",
    "InitialState",
    "LocationInterp",
    "LocationsLike",
    "MemoryEstimate",
    "Plan",
    "ON_NODE_TOLERANCE",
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
    "StoragePath",
    "StorageMode",
    "Viscoacoustic",
    "Viscoelastic",
    "WavefieldView",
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
    "ops",
    "plan",
    "receiver_names",
    "scalar",
    "scalar_born",
    "spec",
    "suggest_discretisation",
    "survey",
    "time_dispersion",
    "to_cells",
    "transducers",
    "viscoacoustic",
    "viscoelastic",
    "vpvsrho_to_lambmubuoyancy",
    "wavefield_names",
    "wavefields",
    "wavelets",
}


def test_root_all_is_exactly_the_frozen_list() -> None:
    """``deepwave.__all__`` is exactly the frozen v0.2.0 public surface."""
    assert set(deepwave.__all__) == _EXPECTED_ALL
    assert len(deepwave.__all__) == len(_EXPECTED_ALL)


def test_every_root_all_name_resolves() -> None:
    """Every name in ``deepwave.__all__`` is a real, resolvable attribute."""
    for name in deepwave.__all__:
        getattr(deepwave, name)


def test_private_engine_module_is_importable() -> None:
    """The private module ``deepwave._engine`` is importable."""
    import deepwave._engine

    assert hasattr(deepwave._engine, "PropagatorOutput")


@pytest.mark.parametrize(
    "module_name",
    [
        "engine",
        "storage",
    ],
)
def test_old_public_module_names_no_longer_exist(module_name: str) -> None:
    """Privatised/internal module names are not reachable as public submodules."""
    with pytest.raises((AttributeError, ModuleNotFoundError)):
        getattr(deepwave, module_name)
    with pytest.raises((AttributeError, ModuleNotFoundError)):
        __import__(f"deepwave.{module_name}")


def test_boundaries_is_the_helper_function_not_the_old_private_module() -> None:
    """``deepwave.boundaries`` is the helper; private module is ``_boundaries``."""
    assert callable(deepwave.boundaries)
    assert deepwave.boundaries(2, top="free") == (
        ["free", "pml", "pml", "pml"],
        [0, 20, 20, 20],
    )
    with pytest.raises(ModuleNotFoundError):
        __import__("deepwave.boundaries")
    assert (
        importlib.import_module("deepwave._physics.boundaries")
        is not deepwave.boundaries
    )


# ---------------------------------------------------------------------------
# Every autodoc target is in some __all__
# ---------------------------------------------------------------------------

_AUTODOC_ALLOWED_OUTSIDE_ALL: frozenset[str] = frozenset()

_AUTODOC_DIRECTIVE = re.compile(
    r"^\s*\.\.\s+auto(?:module|class|function|data|method|exception)::"
    r"\s*([^\s(]+)",
    re.M,
)


def _autodoc_targets() -> list[tuple[str, str]]:
    """(target, page) for every autodoc directive under ``docs/``."""
    docs = pathlib.Path(__file__).resolve().parent.parent / "docs"
    out = []
    for path in sorted([*docs.rglob("*.rst"), *docs.rglob("*.md")]):
        page = str(path.relative_to(docs))
        out.extend(
            (target, page)
            for target in _AUTODOC_DIRECTIVE.findall(path.read_text(encoding="utf-8"))
        )
    return out


def test_autodoc_targets_were_found() -> None:
    """The scanner finds targets at all -- otherwise the check is vacuous."""
    targets = _autodoc_targets()
    assert len(targets) > 50, f"only found {len(targets)} autodoc targets"
    assert any(t.startswith("deepwave.") for t, _ in targets)


def test_every_autodoc_target_is_in_some_dunder_all() -> None:
    """Anything the documentation documents is advertised by its module."""
    failures = []
    for target, page in _autodoc_targets():
        if not target.startswith("deepwave"):
            continue
        parts = target.split(".")
        module = None
        depth = 0
        for i in range(len(parts), 0, -1):
            try:
                module = importlib.import_module(".".join(parts[:i]))
                depth = i
                break
            except ImportError:
                continue
        if module is None:
            failures.append(f"{target} ({page}): no importable module prefix")
            continue
        if depth == len(parts):
            continue
        attribute = parts[depth]
        if attribute in _AUTODOC_ALLOWED_OUTSIDE_ALL:
            continue
        exported = getattr(module, "__all__", None)
        if exported is None:
            failures.append(f"{target} ({page}): {module.__name__} has no __all__")
        elif attribute not in exported:
            failures.append(
                f"{target} ({page}): {attribute!r} is not in {module.__name__}.__all__"
            )
    assert not failures, "documented but not advertised:\n  " + "\n  ".join(failures)


def test_autodoc_allowlist_contains_no_name_that_is_actually_exported() -> None:
    """The exemption list cannot rot into a list of already-fixed names."""
    stale = []
    for name in _AUTODOC_ALLOWED_OUTSIDE_ALL:
        for module_name in (
            "deepwave",
            "deepwave.discretisation",
            "deepwave.anisotropy",
            "deepwave.diagnostics",
        ):
            module = importlib.import_module(module_name)
            if name in getattr(module, "__all__", ()):
                stale.append(f"{name} is in {module_name}.__all__")
    assert not stale, "stale exemptions:\n  " + "\n  ".join(stale)


# ---------------------------------------------------------------------------
# Every public module advertises exactly its own interface
# ---------------------------------------------------------------------------

_PUBLIC_MODULES = (
    "anisotropy",
    "attenuation",
    "checkpointing",
    "das",
    "diagnostics",
    "discretisation",
    "introspection",
    "misfits",
    "ops",
    "time_dispersion",
    "transducers",
    "types",
    "wavefields",
    "wavelets",
)

_STDLIB_REEXPORTS = frozenset(
    {
        "Any",
        "Callable",
        "Container",
        "ForwardRef",
        "Iterator",
        "Literal",
        "Mapping",
        "MappingProxyType",
        "NamedTuple",
        "Optional",
        "Protocol",
        "Sequence",
        "TYPE_CHECKING",
        "TypedDict",
        "Union",
        "Unpack",
        "cast",
        "dataclass",
        "get_args",
        "runtime_checkable",
    }
)


def _defined_in_deepwave(value: object) -> bool:
    return str(getattr(value, "__module__", "")).startswith("deepwave")


@pytest.mark.parametrize("module_name", _PUBLIC_MODULES)
def test_public_module_namespace_is_exactly_its_dunder_all(module_name: str) -> None:
    """Nothing a module happens to import is advertised as its interface."""
    module = importlib.import_module(f"deepwave.{module_name}")
    exported = set(module.__all__)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stray = []
        for name in dir(module):
            if name.startswith("_") or name in exported:
                continue
            value = getattr(module, name)
            if isinstance(value, types.ModuleType):
                continue
            if name in _STDLIB_REEXPORTS and not _defined_in_deepwave(value):
                continue
            stray.append(name)
    assert not stray, (
        f"deepwave.{module_name} exposes {stray}, which are not in its __all__; "
        "rename them with a leading underscore (e.g. `import X as _X`) or add "
        "them to __all__ and document them"
    )


def test_stdlib_reexport_allowlist_holds_no_deepwave_name() -> None:
    """The allowlist above cannot be used to hide a Deepwave name."""
    offenders = []
    for module_name in _PUBLIC_MODULES:
        module = importlib.import_module(f"deepwave.{module_name}")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for name in _STDLIB_REEXPORTS:
                value = getattr(module, name, None)
                if value is not None and _defined_in_deepwave(value):
                    offenders.append(f"deepwave.{module_name}.{name}")
    assert not offenders, offenders


@pytest.mark.parametrize("module_name", _PUBLIC_MODULES)
def test_every_dunder_all_name_is_documented(module_name: str) -> None:
    """Every name advertised in a public module's ``__all__`` appears in ``docs/``."""
    docs = pathlib.Path(__file__).resolve().parent.parent / "docs"
    text = "\n".join(
        path.read_text(encoding="utf-8")
        for path in [*docs.rglob("*.rst"), *docs.rglob("*.md")]
    )
    module = importlib.import_module(f"deepwave.{module_name}")
    undocumented = [
        name
        for name in module.__all__
        if not re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text)
    ]
    assert not undocumented, (
        f"deepwave.{module_name} advertises {undocumented}, which docs/ never mentions"
    )


# ---------------------------------------------------------------------------
# Five v0.0.27 PEP 562 compatibility shims (removed in 0.4.0)
# ---------------------------------------------------------------------------

_V0027_COMMON_NAMES = (
    "IGNORE_LOCATION",
    "Callback",
    "CallbackState",
    "cfl_condition",
    "cfl_condition_n",
    "cosine_taper_end",
    "downsample",
    "lambmubuoyancy_to_vpvsrho",
    "upsample",
    "vpvsrho_to_lambmubuoyancy",
)
_RESTORED_SHIMS = ("backend_utils", "regular_grid", "staggered_grid")


def _subproc_env() -> dict[str, str]:
    """Return subprocess env matching the parent interpreter's Deepwave import."""
    return dict(os.environ)


def test_common_shim_star_import_and_from_import_warn() -> None:
    """``from deepwave.common import *`` and ``from ... import X`` bind and warn."""
    expected = sorted(_V0027_COMMON_NAMES)
    source = (
        "import warnings\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always')\n"
        "    from deepwave.common import *\n"
        "import deepwave\n"
        f"expected = {expected!r}\n"
        "for name in expected:\n"
        "    assert name in dir(), f'{name} was not bound by the star-import'\n"
        "assert upsample is deepwave.discretisation.upsample\n"
        "assert IGNORE_LOCATION == deepwave.IGNORE_LOCATION\n"
        "hits = sorted(str(w.message).split()[0] for w in caught\n"
        "              if issubclass(w.category, deepwave.DeepwaveFutureWarning)\n"
        "              and str(w.message).startswith('deepwave.common.'))\n"
        "assert hits == ['deepwave.common.' + n for n in expected], hits\n"
    )
    subprocess.run(  # noqa: S603
        [sys.executable, "-c", source],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=_subproc_env(),
    )

    from_src = (
        "import warnings, deepwave\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always')\n"
        "    from deepwave.common import cosine_taper_end\n"
        "assert cosine_taper_end is not None\n"
        "hits = [w for w in caught\n"
        "        if issubclass(w.category, deepwave.DeepwaveFutureWarning)\n"
        "        and 'deepwave.common.cosine_taper_end' in str(w.message)]\n"
        "assert len(hits) == 1\n"
    )
    subprocess.run(  # noqa: S603
        [sys.executable, "-c", from_src],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=_subproc_env(),
    )


def test_location_interpolation_shim_all_and_star_import() -> None:
    """``deepwave.location_interpolation`` warns on every access and star-imports."""
    shim = importlib.import_module("deepwave.location_interpolation")
    assert set(shim.__all__) == set(shim._ALIASES)
    assert sorted(dir(shim)) == sorted(shim.__all__)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        hicks = shim.Hicks
        eps = shim.DEFAULT_EPS
        # Accessing a second time warns again (not cached into module globals)
        _ = shim.Hicks
    fut = [
        str(w.message)
        for w in caught
        if issubclass(w.category, deepwave.DeepwaveFutureWarning)
    ]
    assert len(fut) == 3
    assert hicks is deepwave.Hicks
    assert eps == deepwave.ON_NODE_TOLERANCE
    with pytest.raises(AttributeError):
        _ = shim.not_a_real_name

    star_src = (
        "import warnings\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always')\n"
        "    from deepwave.location_interpolation import *\n"
        "import deepwave\n"
        "assert Hicks is deepwave.Hicks\n"
        "assert DEFAULT_EPS == deepwave.ON_NODE_TOLERANCE\n"
        "hits = [w for w in caught\n"
        "        if issubclass(w.category, deepwave.DeepwaveFutureWarning)]\n"
        "assert len(hits) == 2\n"
    )
    subprocess.run(  # noqa: S603
        [sys.executable, "-c", star_src],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=_subproc_env(),
    )


@pytest.mark.parametrize("module_name", _RESTORED_SHIMS)
def test_restored_shim_imports_silently_and_warns_every_access(
    module_name: str,
) -> None:
    """Importing the shim is silent; every attribute access warns and names 0.4.0."""
    module = importlib.import_module(f"deepwave.{module_name}")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        importlib.reload(module)
    assert [
        w for w in caught if issubclass(w.category, deepwave.DeepwaveFutureWarning)
    ] == []

    for name in module.__all__:
        for _ in range(2):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                _ = getattr(module, name)
            msgs = [
                str(w.message)
                for w in caught
                if issubclass(w.category, deepwave.DeepwaveFutureWarning)
            ]
            assert len(msgs) == 1, (name, msgs)
            assert f"deepwave.{module_name}.{name}" in msgs[0]
            assert "0.4.0" in msgs[0]
            if module_name in ("regular_grid", "staggered_grid"):
                assert "deepwave.ops." in msgs[0]

    with pytest.raises(AttributeError, match="not_a_real_name"):
        _ = module.not_a_real_name


@pytest.mark.parametrize("module_name", _RESTORED_SHIMS)
def test_restored_shim_carries_exact_v0027_surface_and_star_import(
    module_name: str,
) -> None:
    """The three restored shims carry the exact v0.0.27 surface and star-import."""
    expected = {
        "backend_utils": {
            "CFunctionPointer",
            "FLOAT_TYPE",
            "SO_EXT",
            "USE_OPENMP",
            "current_accuracy",
            "current_dtype",
            "current_ndim",
            "dll",
            "get_acoustic_backward_template",
            "get_acoustic_forward_template",
            "get_backend_function",
            "get_elastic_backward_template",
            "get_elastic_forward_template",
            "get_scalar_backward_template",
            "get_scalar_born_backward_sc_template",
            "get_scalar_born_backward_template",
            "get_scalar_born_forward_template",
            "get_scalar_forward_template",
            "templates",
        },
        "regular_grid": {
            "diff1",
            "diff2",
            "diffx1",
            "diffx2",
            "diffy1",
            "diffy2",
            "diffz1",
            "diffz2",
            "set_pml_profiles",
        },
        "staggered_grid": {
            "diff1",
            "diff1h",
            "diffx1",
            "diffxh1",
            "diffy1",
            "diffyh1",
            "diffz1",
            "diffzh1",
            "set_pml_profiles",
        },
    }[module_name]
    module = importlib.import_module(f"deepwave.{module_name}")
    assert set(module.__all__) == expected
    assert sorted(dir(module)) == sorted(expected)

    source = (
        "import warnings\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always')\n"
        f"    from deepwave.{module_name} import *\n"
        "import deepwave\n"
        f"expected = {sorted(expected)!r}\n"
        "for name in expected:\n"
        "    assert name in dir(), name\n"
        "hits = [w for w in caught\n"
        "        if issubclass(w.category, deepwave.DeepwaveFutureWarning)]\n"
        "assert len(hits) == len(expected), len(hits)\n"
    )
    subprocess.run(  # noqa: S603
        [sys.executable, "-c", source],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=_subproc_env(),
    )
