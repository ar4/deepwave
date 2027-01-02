"""Dot-product (adjoint) tests for every propagator's linear inputs.

Each Deepwave propagator is a linear operator ``F`` with respect to several of
its inputs: the ``source_amplitudes`` (a source injected linearly into the wave
equation), the initial wavefields (which evolve linearly under the
homogeneous propagator), and -- for the Born pairs -- the scattering model
(which enters the scattered field linearly, with the background field as its
coefficient). For any such linear input, the discrete adjoint identity

    <F s, r> == <s, F* r>

must hold to machine precision, where ``F* r`` is the transpose (adjoint) of
``F`` applied to ``r``. Deepwave computes ``F* r`` by reverse-mode autograd:
``r`` seeds ``backward`` on ``loss = sum(F(s) * r)``, and (because ``F`` is
linear) the resulting input gradient *is* ``F* r`` independent of the point
``s``. The identity then reduces to Euler's relation for the degree-1
homogeneous ``loss``: ``<s, d loss / d s> == loss``.

This is therefore a genuine test that each hand-written C/CUDA *backward*
kernel is the exact transpose of its *forward* kernel -- on the **compiled**
backend the backward is hand-written C (autograd only wires it up), and on the
**eager** backend it is PyTorch's own reverse-mode of the reference
implementation (a softer cross-check). A wrong adjoint (e.g. a mismatched PML
memory-variable swap, or a missing guard-ring term at a reflecting face) breaks
the identity by many orders of magnitude; a correct one holds it at ~1e-15.

The tolerance is ``1e-10`` relative in float64 (the measured residual is
~1e-15; the margin absorbs the compiled backend's ``-Ofast`` reordering). The
grids are deliberately sized: 2-D ``24x24`` with ``nt=30`` and one 3-D ``14^3``
case per propagator family, plus a reflecting (zero-PML top face) variant for
the propagators that support first-class faces. Do not shrink ``nt`` or the
grid dimensions: waves must propagate from the source through the interior,
into every absorbing/reflecting boundary, and back to the receivers so that
``<F s, r>`` is non-trivial and every boundary/PML adjoint term contributes.

There is no pre-existing formal dot-product test in the suite (searched for
``adjoint``/``dot-product``/``<F s``); the closest existing coverage is
``torch.autograd.gradcheck`` (finite-difference Jacobian checks, e.g. in
``test_boundary.py`` and ``test_viscoacoustic.py``) and the cross-backend
gradient-equality checks, both of which this complements rather than
duplicates: gradcheck compares the adjoint against a finite difference of the
forward, whereas this compares it against the forward's exact transpose.
"""

import hashlib
import warnings

import pytest
import torch
from helpers import c_backend_available

import deepwave
from deepwave import vpvsrho_to_lambmubuoyancy
from deepwave.acoustic import acoustic_output_names, acoustic_wavefield_names
from deepwave.acoustic_born import acoustic_born_output_names
from deepwave.acoustic_vti import (
    acoustic_vti_output_names,
    acoustic_vti_wavefield_names,
)
from deepwave.elastic import elastic_output_names, elastic_wavefield_names
from deepwave.elastic_born import elastic_born_output_names
from deepwave.elastic_vti import elastic_vti_output_names
from deepwave.scalar import scalar_output_names, scalar_wavefield_names
from deepwave.scalar_born import scalar_born_output_names, scalar_born_wavefield_names
from deepwave.viscoacoustic import (
    viscoacoustic_output_names,
    viscoacoustic_wavefield_names,
)
from deepwave.viscoelastic import (
    viscoelastic_output_names,
    viscoelastic_wavefield_names,
)
from deepwave.wavelets import ricker

DTYPE = torch.float64
DEVICE = torch.device("cpu")
DX = 5.0
FREQ = 25.0
# Relative tolerance on the adjoint identity. The measured residual is ~1e-15
# in float64; this margin absorbs the compiled backend's -Ofast reordering.
RTOL = 1e-10

BACKENDS = [
    pytest.param("eager", id="eager"),
    pytest.param("compiled", id="c"),
]

# Per-propagator metadata: the receiver output whose adjoint we test (the
# scattered receivers for the Born pairs), and the functions naming the output
# tuple and the initial-wavefield inputs. ``elastic_vti`` shares elastic's
# wavefield layout and public field ordering, but names its own outputs
# (its absorbing-boundary memory variables are still
# individual public fields).
_REC_NAME = {
    "scalar": "receiver_amplitudes",
    "acoustic": "receiver_amplitudes_p",
    "viscoacoustic": "receiver_amplitudes_p",
    "elastic": "receiver_amplitudes_p",
    "elastic_vti": "receiver_amplitudes_p",
    "viscoelastic": "receiver_amplitudes_p",
    # acoustic_vti has no combined pressure channel (task 7.H); use the
    # (always-present) x velocity receiver instead.
    "acoustic_vti": "receiver_amplitudes_x",
    "scalar_born": "sc_receiver_amplitudes",
    "acoustic_born": "sc_receiver_amplitudes_p",
    "elastic_born": "sc_receiver_amplitudes_p",
}
_OUTPUT_NAMES = {
    "scalar": scalar_output_names,
    "acoustic": acoustic_output_names,
    "viscoacoustic": viscoacoustic_output_names,
    "elastic": elastic_output_names,
    "elastic_vti": elastic_vti_output_names,
    "viscoelastic": viscoelastic_output_names,
    "acoustic_vti": acoustic_vti_output_names,
    "scalar_born": scalar_born_output_names,
    "acoustic_born": acoustic_born_output_names,
    "elastic_born": elastic_born_output_names,
}
_WAVEFIELD_NAMES = {
    "scalar": scalar_wavefield_names,
    "acoustic": acoustic_wavefield_names,
    "viscoacoustic": viscoacoustic_wavefield_names,
    "elastic": elastic_wavefield_names,
    "elastic_vti": elastic_wavefield_names,
    "viscoelastic": viscoelastic_wavefield_names,
    "acoustic_vti": acoustic_vti_wavefield_names,
    "scalar_born": scalar_born_wavefield_names,
}


def _grid(ndim: int) -> dict:
    """Small, stable simulation grid parameters for the given dimensionality."""
    if ndim == 1:
        return {"n": 24, "nt": 30, "dt": 0.0006, "acc": 4}
    if ndim == 2:
        return {"n": 24, "nt": 30, "dt": 0.0006, "acc": 4}
    return {"n": 14, "nt": 16, "dt": 0.0005, "acc": 2}


def _media(ndim: int, n: int) -> dict:
    """Deterministic smooth-ish random models for every propagator family.

    Returns the scalar/acoustic velocity and density, the viscoacoustic Q, the
    isotropic elastic Lame parameters and buoyancy, the VTI stiffnesses built
    from the isotropic Lame parameters (so all families see a mutually
    consistent medium).
    """
    torch.manual_seed(1234 + ndim)
    shape = (n,) * ndim
    v = 1500.0 + 20.0 * torch.randn(shape, dtype=DTYPE)
    rho = 1000.0 + 30.0 * torch.randn(shape, dtype=DTYPE)
    q = torch.full(shape, 30.0, dtype=DTYPE)
    vp = 1600.0 + 50.0 * torch.rand(shape, dtype=DTYPE)
    vs = 800.0 + 50.0 * torch.rand(shape, dtype=DTYPE)
    rho_e = 2000.0 + 100.0 * torch.rand(shape, dtype=DTYPE)
    lamb, mu, buoyancy = (t.detach() for t in vpvsrho_to_lambmubuoyancy(vp, vs, rho_e))
    return {
        "v": v,
        "rho": rho,
        "q": q,
        "q_k": q,
        "q_s": q * 0.75,
        "lamb": lamb,
        "mu": mu,
        "buoyancy": buoyancy,
        "c11": (lamb + 2 * mu).clone(),
        "c13": lamb.clone(),
        "c33": (lamb + 2 * mu).clone(),
        "c55": mu.clone(),
        "c66": mu.clone(),
    }


def _survey(ndim: int, n: int, nt: int, dt: float) -> tuple:
    """A single central source and a line of near-surface receivers.

    Place the Ricker peak cleanly inside the simulated window ``[0, nt * dt]``
    (using ``min(1.5 / FREQ, 0.35 * nt * dt)``) so Born background wavefields
    are O(1) rather than truncated to the tiny Gaussian tail.
    """
    peak_time = min(1.5 / FREQ, 0.35 * nt * dt)
    src = ricker(FREQ, nt, dt, peak_time).to(DTYPE).reshape(1, 1, -1)
    src_loc = torch.tensor([[[n // 2] * ndim]], dtype=torch.long)
    nrec = 6
    rec_loc = torch.zeros(1, nrec, ndim, dtype=torch.long)
    for j in range(nrec):
        rec_loc[0, j, 0] = 3 + j
        rec_loc[0, j, 1:] = n // 2
    return src, src_loc, rec_loc


def _build_forward(
    prop,
    kind,
    ndim,
    face,
    backend,
    storage_mode="device",
    mpml_fraction=0.0,
    storage_path=None,
):
    """Build ``(forward, x_shape)`` for one (propagator, linear-input) case.

    ``forward(x)`` returns the designated receiver output as a function of the
    single linear input ``x`` (all other inputs held fixed), so that the adjoint
    identity can be checked by seeding ``backward`` on ``sum(forward(x) * r)``.
    ``kind`` selects which input is linear: ``"source"`` (source amplitudes),
    ``"wavefield"`` (the leading initial wavefield, with no source so the map is
    purely linear), or a scattering-model role for the Born pairs (``"scatter"``
    for scalar_born; ``"dv"``/``"drho"`` for acoustic_born; ``"dlamb"``/
    ``"dmu"``/``"dbuoyancy"`` for elastic_born). ``face`` selects the boundary
    treatment: ``"pml"`` (uniform absorbing PML), ``"free"`` (a reflecting
    zero-PML-width top face, an approximate free/rigid reflector), or
    ``"free_bc"`` (a REAL first-class free surface: zero-PML-width top face
    plus ``boundary=["free", ...]``, the exact odd-image pressure-release
    condition), or ``"rigid_bc"`` (the same, with ``boundary=["rigid", ...]``
    -- the first-class face the elastic family accepts, which does not accept
    ``"free"``). ``storage_mode`` and ``mpml_fraction`` are threaded straight through
    to the propagator when non-default.
    """
    g = _grid(ndim)
    n, nt, dt, acc = g["n"], g["nt"], g["dt"], g["acc"]
    m = _media(ndim, n)
    src, src_loc, rec_loc = _survey(ndim, n, nt, dt)
    common = {"dt": dt, "pml_freq": FREQ, "accuracy": acc, "backend": backend}
    if face == "free":
        # A reflecting (free/rigid) top face: zero PML width there, PML elsewhere.
        common["pml_width"] = [0] + [4] * (2 * ndim - 1)
    elif face == "free_bc":
        # A real first-class free surface: zero PML width on the top face,
        # plus the exact odd-image "free" boundary condition there.
        common["pml_width"] = [0] + [4] * (2 * ndim - 1)
        common["boundary"] = ["free"] + ["pml"] * (2 * ndim - 1)
    elif face == "rigid_bc":
        # A first-class rigid wall on the top face: the elastic family's
        # equivalent of "free_bc" above, since it does not accept "free".
        common["pml_width"] = [0] + [4] * (2 * ndim - 1)
        common["boundary"] = ["rigid"] + ["pml"] * (2 * ndim - 1)
    else:
        common["pml_width"] = 4
    if storage_mode != "device":
        common["storage_mode"] = storage_mode
    if storage_path is not None:
        common["storage_path"] = storage_path
    if mpml_fraction:
        common["mpml_fraction"] = mpml_fraction
    rec_idx = _OUTPUT_NAMES[prop](ndim).index(_REC_NAME[prop])
    zeros = torch.zeros((n,) * ndim, dtype=DTYPE)

    # Source/receiver keyword names differ between the scalar-style and
    # multi-component (pressure) propagators.
    if prop in ("scalar", "scalar_born"):
        src_kw = {"source_amplitudes": src, "source_locations": src_loc}
        rec_kw = {"receiver_locations": rec_loc}
        src_amp_key = "source_amplitudes"
    elif prop == "acoustic_vti":
        # No combined pressure channel (task 7.H); use the x velocity
        # source/receiver (always present, both 2-D and 3-D).
        src_kw = {"source_amplitudes_x": src, "source_locations_x": src_loc}
        rec_kw = {"receiver_locations_x": rec_loc}
        src_amp_key = "source_amplitudes_x"
    else:
        # The scalar source channel is named for the quantity it injects, so
        # it differs between the two families; ask the spec rather than
        # guessing.
        rate = deepwave.spec(prop).source_channels(ndim)[0]
        src_amp_key = f"source_amplitudes_{rate}"
        src_kw = {src_amp_key: src, f"source_locations_{rate}": src_loc}
        rec_kw = {"receiver_locations_p": rec_loc}
    # The Born propagators spell their scattered receivers ``sc_``;
    # resolve the keyword from the spec rather than assuming a spelling.
    if deepwave.spec(prop).has_bg_receivers:
        rec_kw = {f"sc_{k}": v for k, v in rec_kw.items()}
    if prop in ("viscoacoustic", "viscoelastic"):
        common["q_freq"] = FREQ

    def positional(scatter_overrides):
        """The propagator's positional model arguments.

        ``dv``/``drho`` (Born perturbations) and ``c66`` are
        keyword-only under the "ONE signature convention" (see
        ``tests/test_signature_consistency.py``) -- they are threaded into
        ``kwargs`` by ``call()`` below instead of returned here
        (``scatter_overrides`` is unused now,
        kept as a parameter for call-site symmetry with the elastic_born
        branch, which still routes its perturbations through this
        mechanism's caller-side kwargs update).
        """
        if prop == "scalar":
            return (m["v"], DX)
        if prop == "acoustic":
            return (m["v"], m["rho"], DX)
        if prop == "viscoacoustic":
            return (m["v"], m["rho"], m["q"], DX)
        if prop in ("elastic", "elastic_born"):
            return (m["lamb"], m["mu"], m["buoyancy"], DX)
        if prop == "viscoelastic":
            return (m["lamb"], m["mu"], m["buoyancy"], m["q_k"], m["q_s"], DX)
        if prop == "acoustic_vti":
            return (m["c11"], m["c13"], m["c33"], m["buoyancy"], DX)
        if prop in ("elastic_vti",):
            return (m["c11"], m["c13"], m["c33"], m["c55"], m["buoyancy"], DX)
        if prop == "scalar_born":
            return (m["v"], DX)
        if prop == "acoustic_born":
            return (m["v"], m["rho"], DX)
        raise AssertionError(prop)

    def scatter_kwargs(scatter_overrides):
        """Keyword-only Born perturbations / ``c66`` for ``prop``."""
        if prop == "scalar_born":
            return {"dv": scatter_overrides["scatter"]}
        if prop == "acoustic_born":
            return {"dv": scatter_overrides["dv"], "drho": scatter_overrides["drho"]}
        if prop == "elastic_vti" and ndim == 3:
            return {"c66": m["c66"]}
        return {}

    pfunc = getattr(deepwave, prop)

    # Fixed (non-linearised) scattering model for the Born source/wavefield
    # cases, so the scattered receivers are a non-trivial linear map of the
    # linear input. For the scatter cases these are overridden by ``x``.
    scat_fixed = {
        "scatter": 0.05 * m["v"],
        "dv": 0.05 * m["v"],
        "drho": zeros,
        "dlamb": 0.02 * m["lamb"],
        "dmu": zeros,
        "dbuoyancy": zeros,
    }

    def call(x):
        kwargs = dict(common)
        kwargs.update(rec_kw)
        # ``scatter``/``elastic_born_sc`` hold the Born scattering models. For
        # the source/wavefield cases they are the fixed non-zero background
        # scatter (so the scattered receivers are a non-trivial linear map of
        # the varied input). For a scatter case only the varied component is
        # non-zero, so the output is *purely* linear in it (zero constant term).
        scatter = dict(scat_fixed)
        elastic_born_sc = {
            "dlamb": scat_fixed["dlamb"],
            "dmu": scat_fixed["dmu"],
            "dbuoyancy": scat_fixed["dbuoyancy"],
        }
        if kind == "source":
            kwargs.update(src_kw)
            kwargs[src_amp_key] = x
        elif kind == "wavefield":
            # No source: the receiver output is then purely linear in the
            # initial wavefield ``x``.
            kwargs["nt"] = nt
            kwargs["origin"] = [0] * ndim
            wf_name = _WAVEFIELD_NAMES[prop](ndim)[0]
            kwargs[wf_name] = x
        else:
            # A scattering-model role: source fixed, only ``x`` scatters.
            kwargs.update(src_kw)
            if prop == "elastic_born":
                elastic_born_sc = {"dlamb": zeros, "dmu": zeros, "dbuoyancy": zeros}
                elastic_born_sc[kind] = x
            else:
                scatter = {"scatter": zeros, "dv": zeros, "drho": zeros}
                scatter[kind] = x
        if prop == "elastic_born":
            kwargs.update(elastic_born_sc)
        kwargs.update(scatter_kwargs(scatter))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=deepwave.ZeroWidthFaceWarning)
            warnings.filterwarnings("ignore", category=deepwave.MigrationWarning)
            return pfunc(*positional(scatter), **kwargs)[rec_idx]

    # Discover the shape of ``x``.
    if kind == "source":
        x_shape = tuple(src.shape)
    elif kind == "wavefield":
        probe_kwargs = dict(common)
        probe_kwargs.update(rec_kw)
        probe_kwargs.update(src_kw)
        probe_kwargs.update(scatter_kwargs(scat_fixed))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=deepwave.ZeroWidthFaceWarning)
            warnings.filterwarnings("ignore", category=deepwave.MigrationWarning)
            probe = pfunc(*positional(scat_fixed), **probe_kwargs)
        x_shape = tuple(probe[0].shape)
    else:
        x_shape = (n,) * ndim

    return call, x_shape


def _assert_adjoint(forward, x_shape, seed):
    """Assert the dot-product identity ``<F s, r> == <s, F* r>``."""
    torch.manual_seed(seed)
    s = torch.randn(x_shape, dtype=DTYPE)
    leaf = s.clone().requires_grad_(True)
    out = forward(leaf)
    # A non-trivial output makes the identity a meaningful check.
    assert out.abs().max().item() > 0
    r = torch.randn_like(out)
    loss = (out * r).sum()  # <F s, r>
    loss.backward()
    assert leaf.grad is not None
    lhs = loss.item()
    rhs = (s * leaf.grad).sum().item()  # <s, F* r>
    denom = max(abs(lhs), abs(rhs), 1e-300)
    assert abs(lhs - rhs) / denom < RTOL, (lhs, rhs, abs(lhs - rhs) / denom)


def _case(prop, kind, ndim, face, storage_mode="device", mpml_fraction=0.0):
    """Build one ``_CASES`` row, defaulting ``storage_mode``/``mpml_fraction``."""
    return (prop, kind, ndim, face, storage_mode, mpml_fraction)


def _case_id(c):
    """The pytest id for a ``_CASES`` row, extended only when non-default."""
    prop, kind, ndim, face, storage_mode, mpml_fraction = c
    case_id = f"{prop}-{kind}-{ndim}d-{face}"
    if storage_mode != "device":
        case_id += f"-{storage_mode}"
    if mpml_fraction:
        case_id += f"-mpml{mpml_fraction}"
    return case_id


# (propagator, linear-input kind, ndim, face, storage_mode, mpml_fraction). Every
# propagator is checked for source amplitudes (2-D + one 3-D) and its leading
# initial wavefield, with a reflecting-face variant for a representative
# subset; the Born pairs add each scattering-model component (2-D + one 3-D on
# the primary component).
_CASES = [
    # source amplitudes, 2-D PML
    _case("scalar", "source", 2, "pml"),
    _case("acoustic", "source", 2, "pml"),
    _case("viscoacoustic", "source", 2, "pml"),
    _case("elastic", "source", 2, "pml"),
    _case("elastic_vti", "source", 2, "pml"),
    _case("viscoelastic", "source", 2, "pml"),
    _case("acoustic_vti", "source", 2, "pml"),
    _case("scalar_born", "source", 2, "pml"),
    _case("acoustic_born", "source", 2, "pml"),
    _case("elastic_born", "source", 2, "pml"),
    # source amplitudes, 1-D PML for all 1-D-capable propagators
    _case("scalar", "source", 1, "pml"),
    _case("scalar_born", "source", 1, "pml"),
    _case("acoustic", "source", 1, "pml"),
    _case("acoustic_born", "source", 1, "pml"),
    _case("viscoacoustic", "source", 1, "pml"),
    _case("elastic", "source", 1, "pml"),
    _case("elastic_born", "source", 1, "pml"),
    # source amplitudes, one 3-D case per family
    _case("scalar", "source", 3, "pml"),
    _case("acoustic", "source", 3, "pml"),
    _case("viscoacoustic", "source", 3, "pml"),
    _case("elastic", "source", 3, "pml"),
    _case("elastic_vti", "source", 3, "pml"),
    _case("viscoelastic", "source", 3, "pml"),
    _case("acoustic_vti", "source", 3, "pml"),
    _case("scalar_born", "source", 3, "pml"),
    _case("acoustic_born", "source", 3, "pml"),
    _case("elastic_born", "source", 3, "pml"),
    # initial wavefields (where accepted), 2-D PML
    _case("scalar", "wavefield", 2, "pml"),
    _case("acoustic", "wavefield", 2, "pml"),
    _case("viscoacoustic", "wavefield", 2, "pml"),
    _case("elastic", "wavefield", 2, "pml"),
    _case("elastic_vti", "wavefield", 2, "pml"),
    _case("viscoelastic", "wavefield", 2, "pml"),
    _case("acoustic_vti", "wavefield", 2, "pml"),
    _case("scalar_born", "wavefield", 2, "pml"),
    # Born scattering models, 2-D PML
    _case("scalar_born", "scatter", 2, "pml"),
    _case("acoustic_born", "dv", 2, "pml"),
    _case("acoustic_born", "drho", 2, "pml"),
    _case("elastic_born", "dlamb", 2, "pml"),
    _case("elastic_born", "dmu", 2, "pml"),
    _case("elastic_born", "dbuoyancy", 2, "pml"),
    # Born scattering models, one 3-D case per family (primary component)
    _case("scalar_born", "scatter", 3, "pml"),
    _case("acoustic_born", "dv", 3, "pml"),
    _case("elastic_born", "dlamb", 3, "pml"),
    # reflecting (zero-PML top) face variant, 2-D
    _case("scalar", "source", 2, "free"),
    _case("acoustic", "source", 2, "free"),
    _case("elastic", "source", 2, "free"),
    _case("scalar_born", "scatter", 2, "free"),
    # REAL first-class free-surface (boundary=["free", ...]) variant, 2-D, on
    # the same subset covered by the reflecting-face variant above.
    _case("scalar", "source", 2, "free_bc"),
    _case("acoustic", "source", 2, "free_bc"),
    _case("elastic", "source", 2, "rigid_bc"),
    _case("viscoelastic", "source", 2, "rigid_bc"),
    _case("scalar_born", "scatter", 2, "free_bc"),
    # viscoacoustic's free surface (unlike the propagators above) also
    # exercises an SLS memory-variable ("r") guard-ring image fill that is a
    # no-op in the forward kernel (FUNC(forward_p_cell) reads rmem only at the
    # centre point) and matters ONLY in the backward/adjoint kernel (B_EFF
    # reads rmem's guard ring at the same offsets the forward velocity update
    # reads p's -- see viscoacoustic.c's FUNC(fill_p_bc) comment). The
    # forward-only free-surface tests in test_boundary.py (including the
    # physical-Q reflection-coefficient one) therefore cannot exercise this
    # rule at all; this dot-product row does, since it seeds a genuine
    # backward pass through every step. ``_media`` already sets Q=30 (a
    # physically realistic quality factor, not the Q=5000 near-lossless limit
    # used by the reflection-coefficient tests), so this is also the
    # physical-Q row.
    _case("viscoacoustic", "source", 2, "free_bc"),
    # Multiaxial PML (mpml_fraction > 0), elastic-only, 2-D (it requires at
    # least two spatial dimensions).
    _case("elastic", "source", 2, "pml", mpml_fraction=0.15),
    _case("viscoelastic", "source", 2, "pml", mpml_fraction=0.15),
    # Source adjoints with storage options accepted. Fixed models need no
    # saved history, so these do not test history reconstruction. The Born
    # model-adjoint tests below exercise actual disk history. On this CPU
    # fixture, "cpu" storage also resolves to "device"; GPU offload needs
    # separate GPU tests.
    _case("scalar", "source", 2, "pml", storage_mode="cpu"),
    _case("scalar", "source", 2, "pml", storage_mode="disk"),
    _case("elastic", "source", 2, "pml", storage_mode="cpu"),
    _case("elastic", "source", 2, "pml", storage_mode="disk"),
]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("prop", "kind", "ndim", "face", "storage_mode", "mpml_fraction"),
    [pytest.param(*c, id=_case_id(c)) for c in _CASES],
)
def test_adjoint_dot_product(
    prop, kind, ndim, face, storage_mode, mpml_fraction, backend, tmp_path
) -> None:
    """The backward kernel is the exact transpose of the forward kernel.

    Verifies ``<F s, r> == <s, F* r>`` (relative residual ``< 1e-10`` in
    float64) for the linear input selected by ``kind``, on both the compiled
    (hand-written C adjoint) and eager (autograd reference) backends.
    """
    if backend == "compiled" and not c_backend_available(prop, ndim, device=DEVICE):
        pytest.skip(f"compiled {prop} backend not present in libdeepwave_C")
    if backend == "eager" and storage_mode != "device":
        # The Python (eager) backend does not accept a non-default
        # storage_mode at all (it raises RuntimeError); these rows exist to
        # exercise acceptance of storage options on the compiled backend,
        # so skip the eager half of the cross product.
        pytest.skip("storage_mode overrides are not supported on the eager backend")
    forward, x_shape = _build_forward(
        prop,
        kind,
        ndim,
        face,
        backend,
        storage_mode,
        mpml_fraction,
        storage_path=str(tmp_path) if storage_mode == "disk" else None,
    )
    import warnings

    with warnings.catch_warnings():
        if prop == "scalar_born":
            warnings.filterwarnings("ignore", category=deepwave.MigrationWarning)
        _assert_adjoint(
            forward,
            x_shape,
            # Python's hash(str) is salted per process, so it would change the
            # random test problem between serial runs and xdist workers.
            seed=int.from_bytes(
                hashlib.sha256(
                    _case_id(
                        (prop, kind, ndim, face, storage_mode, mpml_fraction)
                    ).encode()
                ).digest()[:4],
                "big",
            ),
        )


@pytest.mark.parametrize(
    ("prop", "kind"),
    [("scalar_born", "scatter"), ("acoustic_born", "dv"), ("elastic_born", "dlamb")],
)
def test_disk_history_model_adjoint(prop, kind, tmp_path) -> None:
    """A Born model transpose must consume a nonempty saved forward history.

    Source-only adjoints do not need that history. Differentiating a Born
    perturbation both requires it and provides a linear operator whose
    transpose can be checked independently by the dot-product identity.
    """
    if not c_backend_available(prop, 2, device=DEVICE):
        pytest.skip(f"compiled {prop} backend not present in libdeepwave_C")
    forward, x_shape = _build_forward(
        prop, kind, 2, "pml", "compiled", storage_mode="disk", storage_path=tmp_path
    )

    def with_history_check(x):
        result = forward(x)
        # Check while the autograd graph still owns the files, before backward
        # consumes them. A no-history or device-storage fallback must fail.
        assert any(p.stat().st_size > 0 for p in tmp_path.rglob("shot_*.bin"))
        return result

    _assert_adjoint(with_history_check, x_shape, seed=20261023)


_EXT_DEVICES = ["cpu"] + (
    [pytest.param("cuda", marks=pytest.mark.gpu)] if torch.cuda.is_available() else []
)


@pytest.mark.parametrize("device", _EXT_DEVICES)
@pytest.mark.parametrize(
    "variant",
    [
        "acc6_scalar",
        "acc8_acoustic",
        "acc8_elastic",
        "periodic_scalar",
        "pm_elastic",
        "step_ratio_gt1_acoustic",
        "neg_dt_elastic",
        "multimech_l3_viscoelastic",
    ],
)
def test_adjoint_dot_product_extended_options(device: str, variant: str) -> None:
    """Exact compiled adjoint dot-product identity across CUDA and extended options.

    Covers high-order stencils (acc=6, 8), periodic BCs, ``surface_method="pm"``,
    CFL sub-stepping (``step_ratio > 1``), negative ``dt``, and multi-mechanism
    GSLS (``q_n_mechanisms=3``) on both CPU and CUDA. Uses ``nt=24`` on a
    ``24x24`` grid so wave energy reaches the receivers cleanly for every option.
    """
    dev = torch.device(device)
    n, nt = 24, 24
    m = {k: v.to(dev) for k, v in _media(2, n).items()}
    dt = 0.0006
    src, src_loc, rec_loc = _survey(2, n, nt, dt)
    src_loc, rec_loc = src_loc.to(dev), rec_loc.to(dev)

    if variant == "acc6_scalar":

        def fwd(x: torch.Tensor) -> torch.Tensor:
            return deepwave.scalar(
                m["v"],
                DX,
                dt,
                source_amplitudes=x,
                source_locations=src_loc,
                receiver_locations=rec_loc,
                pml_width=4,
                pml_freq=FREQ,
                accuracy=6,
                backend="compiled",
            ).receiver_amplitudes
    elif variant == "acc8_acoustic":

        def fwd(x: torch.Tensor) -> torch.Tensor:
            return deepwave.acoustic(
                m["v"],
                m["rho"],
                DX,
                dt,
                source_amplitudes_volume_rate=x,
                source_locations_volume_rate=src_loc,
                receiver_locations_p=rec_loc,
                pml_width=4,
                pml_freq=FREQ,
                accuracy=8,
                backend="compiled",
            ).receiver_amplitudes_p
    elif variant == "acc8_elastic":

        def fwd(x: torch.Tensor) -> torch.Tensor:
            return deepwave.elastic(
                m["lamb"],
                m["mu"],
                m["buoyancy"],
                DX,
                dt,
                source_amplitudes_pressure_rate=x,
                source_locations_pressure_rate=src_loc,
                receiver_locations_p=rec_loc,
                pml_width=4,
                pml_freq=FREQ,
                accuracy=8,
                backend="compiled",
            ).receiver_amplitudes_p
    elif variant == "periodic_scalar":

        def fwd(x: torch.Tensor) -> torch.Tensor:
            return deepwave.scalar(
                m["v"],
                DX,
                dt,
                source_amplitudes=x,
                source_locations=src_loc,
                receiver_locations=rec_loc,
                boundary=["periodic", "periodic", "pml", "pml"],
                pml_width=[0, 0, 4, 4],
                pml_freq=FREQ,
                accuracy=4,
                backend="compiled",
            ).receiver_amplitudes
    elif variant == "pm_elastic":
        la, mu, bu = m["lamb"].clone(), m["mu"].clone(), m["buoyancy"].clone()
        la[:3, :] = mu[:3, :] = bu[:3, :] = 0.0
        rl_pm = rec_loc.clone()
        rl_pm[..., 0] = rl_pm[..., 0] + 1

        def fwd(x: torch.Tensor) -> torch.Tensor:
            return deepwave.elastic(
                la,
                mu,
                bu,
                DX,
                dt,
                source_amplitudes_y=x,
                source_locations_y=src_loc,
                receiver_locations_y=rl_pm,
                pml_width=[0, 4, 4, 4],
                pml_freq=FREQ,
                accuracy=4,
                surface_method="pm",
                backend="compiled",
            ).receiver_amplitudes_y
    elif variant == "step_ratio_gt1_acoustic":
        dt_sr = 0.004  # forces step_ratio > 1 at dx=5, v~1500

        def fwd(x: torch.Tensor) -> torch.Tensor:
            out = deepwave.acoustic(
                m["v"],
                m["rho"],
                DX,
                dt_sr,
                source_amplitudes_volume_rate=x,
                source_locations_volume_rate=src_loc,
                receiver_locations_p=rec_loc,
                pml_width=4,
                pml_freq=FREQ,
                accuracy=4,
                backend="compiled",
            )
            assert out.info.step_ratio > 1
            return out.receiver_amplitudes_p
    elif variant == "neg_dt_elastic":

        def fwd(x: torch.Tensor) -> torch.Tensor:
            return deepwave.elastic(
                m["lamb"],
                m["mu"],
                m["buoyancy"],
                DX,
                -dt,
                source_amplitudes_pressure_rate=x,
                source_locations_pressure_rate=src_loc,
                receiver_locations_p=rec_loc,
                pml_width=4,
                pml_freq=FREQ,
                accuracy=4,
                backend="compiled",
            ).receiver_amplitudes_p
    elif variant == "multimech_l3_viscoelastic":

        def fwd(x: torch.Tensor) -> torch.Tensor:
            return deepwave.viscoelastic(
                m["lamb"],
                m["mu"],
                m["buoyancy"],
                m["q_k"],
                m["q_s"],
                DX,
                dt,
                q_n_mechanisms=3,
                q_band=(5.0, 50.0),
                source_amplitudes_pressure_rate=x,
                source_locations_pressure_rate=src_loc,
                receiver_locations_p=rec_loc,
                pml_width=4,
                pml_freq=FREQ,
                accuracy=4,
                backend="compiled",
            ).receiver_amplitudes_p
    else:
        raise AssertionError(variant)

    torch.manual_seed(202612 + len(variant))
    s = torch.randn(tuple(src.shape), dtype=DTYPE, device=dev)
    leaf = s.clone().requires_grad_(True)
    out = fwd(leaf)
    assert out.abs().max().item() > 0.0
    r = torch.randn_like(out)
    loss = (out * r).sum()
    loss.backward()
    assert leaf.grad is not None
    lhs = loss.item()
    rhs = (s * leaf.grad).sum().item()
    denom = max(abs(lhs), abs(rhs), 1e-300)
    assert abs(lhs - rhs) / denom < RTOL, (variant, device, lhs, rhs)


@pytest.mark.parametrize(
    "device",
    ["cpu"]
    + (
        [pytest.param("cuda", marks=pytest.mark.gpu)]
        if torch.cuda.is_available()
        else []
    ),
)
def test_adjoint_dot_product_control_mpml_periodic_and_visco_rmem_nonvacuous(
    device: str,
) -> None:
    """Verify M-PML, periodic wrap, and viscoacoustic free-surface contribute.

    Without a control check, an adjoint test on a small grid could pass even if
    the wave never reached the M-PML layer or periodic wrap boundary. This pins
    that each tested mechanism changes the receiver output by > 1% relative and
    still satisfies the exact dot-product identity ``<F s, r> == <s, F* r>``.
    """
    dev = torch.device(device)
    # 1. M-PML control: elastic source right at PML corner (0, 0) changes final
    #    PML wavefield & receiver output strongly vs mpml_fraction=0.
    n, nt, dt = 20, 36, 0.0006
    m = {k: v.to(dev) for k, v in _media(2, n).items()}
    torch.manual_seed(9901)
    s = torch.randn((1, 1, nt), dtype=DTYPE, device=dev)
    sl = torch.tensor([[[0, 0]]], dtype=torch.long, device=dev)
    rl = torch.tensor([[[0, 1], [1, 0]]], dtype=torch.long, device=dev)
    with torch.no_grad():
        ref0 = deepwave.elastic(
            m["lamb"],
            m["mu"],
            m["buoyancy"],
            DX,
            dt,
            source_amplitudes_pressure_rate=s,
            source_locations_pressure_rate=sl,
            receiver_locations_p=rl,
            pml_width=6,
            pml_freq=FREQ,
            mpml_fraction=0.0,
            backend="compiled",
        )
    leaf = s.clone().requires_grad_(True)
    out_mpml = deepwave.elastic(
        m["lamb"],
        m["mu"],
        m["buoyancy"],
        DX,
        dt,
        source_amplitudes_pressure_rate=leaf,
        source_locations_pressure_rate=sl,
        receiver_locations_p=rl,
        pml_width=6,
        pml_freq=FREQ,
        mpml_fraction=0.25,
        backend="compiled",
    )
    assert (
        out_mpml.sigmayy_0.detach() - ref0.sigmayy_0
    ).abs().max() / ref0.sigmayy_0.abs().max() > 1e-2
    r = torch.randn_like(out_mpml.receiver_amplitudes_p)
    r_wf = torch.randn_like(out_mpml.sigmayy_0)
    loss = (out_mpml.receiver_amplitudes_p * r).sum() + (
        out_mpml.sigmayy_0 * r_wf
    ).sum()
    loss.backward()
    assert leaf.grad is not None
    lhs, rhs = loss.item(), (s * leaf.grad).sum().item()
    assert abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-300) < RTOL

    # 2. Periodic wrap control: scalar source at row 1 wraps to row n-2 within nt=40
    nt_p = 40
    s_p = torch.randn((1, 1, nt_p), dtype=DTYPE, device=dev)
    sl_p = torch.tensor([[[1, 10]]], dtype=torch.long, device=dev)
    rl_p = torch.tensor([[[n - 2, 10]]], dtype=torch.long, device=dev)
    with torch.no_grad():
        ref_pml = deepwave.scalar(
            m["v"],
            DX,
            dt,
            source_amplitudes=s_p,
            source_locations=sl_p,
            receiver_locations=rl_p,
            pml_width=4,
            pml_freq=FREQ,
            backend="compiled",
        ).receiver_amplitudes
    leaf_p = s_p.clone().requires_grad_(True)
    out_per = deepwave.scalar(
        m["v"],
        DX,
        dt,
        source_amplitudes=leaf_p,
        source_locations=sl_p,
        receiver_locations=rl_p,
        boundary=["periodic", "periodic", "pml", "pml"],
        pml_width=[0, 0, 4, 4],
        pml_freq=FREQ,
        backend="compiled",
    ).receiver_amplitudes
    assert (out_per.detach() - ref_pml).abs().max() / out_per.detach().abs().max() > 0.1
    r_p = torch.randn_like(out_per)
    loss_p = (out_per * r_p).sum()
    loss_p.backward()
    assert leaf_p.grad is not None
    lhs_p, rhs_p = loss_p.item(), (s_p * leaf_p.grad).sum().item()
    assert abs(lhs_p - rhs_p) / max(abs(lhs_p), abs(rhs_p), 1e-300) < RTOL

    # 3. Viscoacoustic free-surface (Q=30) control: reflection from free face >10%
    sl_v = torch.tensor([[[2, 10]]], dtype=torch.long, device=dev)
    rl_v = torch.tensor([[[1, 10], [3, 10]]], dtype=torch.long, device=dev)
    with torch.no_grad():
        ref_va = deepwave.viscoacoustic(
            m["v"],
            m["rho"],
            m["q"],
            DX,
            dt,
            q_freq=FREQ,
            source_amplitudes_pressure_rate=s,
            source_locations_pressure_rate=sl_v,
            receiver_locations_p=rl_v,
            pml_width=4,
            pml_freq=FREQ,
            backend="compiled",
        ).receiver_amplitudes_p
    leaf_v = s.clone().requires_grad_(True)
    out_va = deepwave.viscoacoustic(
        m["v"],
        m["rho"],
        m["q"],
        DX,
        dt,
        q_freq=FREQ,
        source_amplitudes_pressure_rate=leaf_v,
        source_locations_pressure_rate=sl_v,
        receiver_locations_p=rl_v,
        boundary=["free", "pml", "pml", "pml"],
        pml_width=[0, 4, 4, 4],
        pml_freq=FREQ,
        backend="compiled",
    ).receiver_amplitudes_p
    assert (out_va.detach() - ref_va).abs().max() / ref_va.abs().max() > 0.1
    r_v = torch.randn_like(out_va)
    loss_v = (out_va * r_v).sum()
    loss_v.backward()
    assert leaf_v.grad is not None
    lhs_v, rhs_v = loss_v.item(), (s * leaf_v.grad).sum().item()
    assert abs(lhs_v - rhs_v) / max(abs(lhs_v), abs(rhs_v), 1e-300) < RTOL
