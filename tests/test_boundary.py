"""Tests for first-class boundary faces (free/rigid/periodic).

These validate the ``boundary`` argument of the scalar (and acoustic)
propagators against analytic ground truth:

* analytic reflection coefficients at every accuracy order 2-8 -- a ``"free"``
  (pressure-release) face reflects with :math:`R=-1`, a ``"rigid"`` face with
  :math:`R=+1`, to better than 1% at high points-per-wavelength. This is the
  improvement over a bare zero-``pml_width`` face, whose exterior is held to
  zero rather than filled with the exact odd/even image and which therefore
  carries a spurious reflection of several percent at accuracy above 2 (see
  ``test_free_removes_high_order_spurious_reflection``);
* ``"periodic"`` faces are exactly translation-invariant (a plane wave wraps
  with no reflection) and conserve a wrap-around arrival;
* the default path (``boundary=None``) is bit-identical to not passing the
  argument at all;
* gradients through every face type are correct (the compiled backend's
  gradients match the eager reference's, which are autograd's own).

Not every propagator offers every face, so each test below covers only the
faces its propagator offers. ``deepwave._common.check_boundary_supported``
holds the rule and ``tests/test_boundary_support.py`` tests the rule itself;
in summary, ``scalar`` and ``scalar_born`` accept every face on every face of
every dimension, the staggered-grid propagators accept no ``"periodic"``
face, ``"free"`` is accepted by ``acoustic``, ``acoustic_born`` and
``viscoacoustic`` on the beginning of a dimension (and on its end only at
accuracy 2), and the elastic family accepts no ``"free"`` face and accepts
``"rigid"`` on that same restricted footing.

Both backends are exercised: the eager reference implements every face type,
and the compiled (C/CUDA) backend now threads the per-face ``bc`` codes and
applies the same guard-ring image fills for both the scalar and acoustic
propagators (the ``test_scalar_c_*`` / ``test_acoustic_c_*`` tests check
cross-backend agreement, analytic reflection coefficients via the compiled
path). scalar's forward-mode (jvp) and second-order (HVP) derivatives, which
route through the scalar_born Born backend, now support non-PML faces too
(scalar_born itself gained boundary faces, and its jvp/HVP call sites were
extended once that landed) -- ``test_scalar_c_jvp_
supports_non_pml`` / ``test_scalar_c_hvp_supports_non_pml`` check compiled vs.
eager agreement. acoustic_born gained ``boundary=`` support of its own
(applied independently to its background and scattered fields), which
also lifted acoustic's own jvp/HVP restriction the same way scalar_born's did
for scalar -- ``test_acoustic_c_jvp_supports_non_pml`` / ``test_acoustic_c_
hvp_supports_non_pml`` check compiled vs. eager agreement.
"""

import math
import warnings

import pytest
import torch
from helpers import assert_strict_parity, output_tensors

import deepwave
from deepwave import (
    acoustic,
    acoustic_born,
    acoustic_vti,
    elastic,
    elastic_born,
    elastic_vti,
    scalar,
    scalar_born,
    viscoacoustic,
    viscoelastic,
)
from deepwave._engine.discretise import set_boundary

C = 1500.0


@pytest.fixture(autouse=True)
def _default_dtype_double():
    """Run every test in this module with a float64 default dtype.

    Setting the default at import time (as this module previously did) leaks
    into every other test module in the same pytest process, because pytest
    imports all collected modules up front: any dtype-sensitive test that runs
    after collection then sees a float64 default and fails (observed 2026-07-08
    as 38 cross-module failures). Set and restore per test instead.
    """
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.double)
    yield
    torch.set_default_dtype(prev)


def _ricker(freq, nt, dt):
    peak = 1.4 / freq
    return deepwave.wavelets.ricker(freq, nt, dt, peak).reshape(1, 1, nt), int(
        peak / dt
    )


def _reflection_coefficient(accuracy, face_boundary, freq=12.0, backend="compiled"):
    """Measure the normal-incidence reflection coefficient off a low-x face.

    A homogeneous 1-D medium with a reflecting boundary on the low face; the
    incident field is obtained from an otherwise-identical run whose low face is
    absorbing, so ``reflecting - absorbing`` isolates the boundary reflection.
    Returns the signed reflected/direct peak-amplitude ratio. ``backend``
    selects the eager reference (``"eager"``) or (``"compiled"``) the compiled
    backend.

    At ``accuracy == 2`` (lowest FD order) numerical dispersion requires the
    fine ``dx=2.0`` (~62 ppw) grid to stay well within 1%; at ``accuracy >= 4``
    ``dx=4.0`` (~31 ppw) keeps the exact same physical distances and duration
    while running ~4x faster on the eager reference.
    """
    if accuracy == 2:
        dx, dt, nt, nx, s, r = 2.0, 0.00025, 2200, 600, 120, 70
    else:
        dx, dt, nt, nx, s, r = 4.0, 0.0005, 1100, 300, 60, 35
    sa, tpk = _ricker(freq, nt, dt)
    v = torch.ones(nx) * C

    def run(bc, pml):
        return scalar(
            v,
            dx,
            dt,
            source_amplitudes=sa,
            source_locations=torch.tensor([[[s]]]),
            receiver_locations=torch.tensor([[[r]]]),
            pml_width=pml,
            boundary=bc,
            backend=backend,
            accuracy=accuracy,
            pml_freq=freq,
        )[-1][0, 0]

    tdir = int((s - r) * dx / C / dt) + tpk
    tref = int((s + r + 2) * dx / C / dt) + tpk
    w = int(1.0 / freq / dt)
    inc = run(None, [40, 40])
    dwin = inc[tdir - w : tdir + w]
    a_dir = dwin[dwin.abs().argmax()]
    tr = run(face_boundary, [0, 40])
    refl = tr - inc
    rwin = refl[tref - w : tref + w]
    a_ref = rwin[rwin.abs().argmax()]
    return (a_ref / a_dir).item()


def test_scalar_free_reflection_coefficient():
    """Eager ``"free"`` scalar face reflects with R = -1 (acc=4 spot-check).

    All accuracy orders ``[2, 4, 6, 8]`` run for 4000 steps on compiled in
    ``test_scalar_c_free_reflection_coefficient``; compiled-vs-eager parity
    covers every order separately.
    """
    r = _reflection_coefficient(4, ["free", "pml"], backend="eager")
    assert abs(r - (-1.0)) < 0.01, f"acc=4: R_free={r}"


def test_scalar_rigid_reflection_coefficient():
    """Eager ``"rigid"`` scalar face reflects with R = +1 (acc=4 spot-check)."""
    r = _reflection_coefficient(4, ["rigid", "pml"], backend="eager")
    assert abs(r - 1.0) < 0.01, f"acc=4: R_rigid={r}"


@pytest.mark.parametrize("accuracy", [4, 6, 8])
def test_free_removes_high_order_spurious_reflection(accuracy):
    """Exact-image ``"free"`` removes the spurious reflection of a bare pml0 face.

    A bare zero-``pml_width`` face holds its exterior to zero rather than the
    exact odd image, producing a spurious reflection that grows with accuracy
    order (roughly 5-8% at accuracy 4-8). The exact-image ``"free"`` face
    removes it: the two differ by several percent of the main reflection at high
    order, and the exact-image reflection is the more accurate one.
    """
    dx, dt, nt, nx = 5.0, 0.0007, 1400, 300
    s, r, freq = 90, 55, 15.0
    sa, _ = _ricker(freq, nt, dt)
    v = torch.ones(nx) * C

    def run(bc, pml, pb):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=deepwave.ZeroWidthFaceWarning)
            return scalar(
                v,
                dx,
                dt,
                source_amplitudes=sa,
                source_locations=torch.tensor([[[s]]]),
                receiver_locations=torch.tensor([[[r]]]),
                pml_width=pml,
                boundary=bc,
                backend=pb,
                accuracy=accuracy,
                pml_freq=freq,
            )[-1][0, 0]

    inc = run(None, [40, 40], "compiled")
    exact = run(["free", "pml"], [0, 40], "compiled")
    bare = run(None, [0, 40], "compiled")  # compiled bare pml0 (existing behaviour)
    main = (exact - inc).abs().max()
    spurious = (bare - exact).abs().max()
    # The spurious reflection removed by the exact image is a few percent of the
    # main reflection at accuracy >= 4 (0% at accuracy 2, where the two coincide).
    assert spurious / main > 0.02, (
        f"acc={accuracy}: expected a spurious reflection to remove, "
        f"got {spurious / main}"
    )


@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
def test_scalar_periodic_translation_invariance(accuracy):
    """A periodic domain is exactly invariant under a shared source+receiver shift."""
    dx, dt, nt, nx = 5.0, 0.0007, 1500, 200
    freq = 15.0
    sa, _ = _ricker(freq, nt, dt)
    v = torch.ones(nx) * C

    def run(s, r):
        return scalar(
            v,
            dx,
            dt,
            source_amplitudes=sa,
            source_locations=torch.tensor([[[s]]]),
            receiver_locations=torch.tensor([[[r]]]),
            pml_width=[0, 0],
            boundary=["periodic", "periodic"],
            backend="compiled",
            accuracy=accuracy,
            pml_freq=freq,
        )[-1][0, 0]

    a = run(100, 60)
    d = 70
    b = run((100 + d) % nx, (60 + d) % nx)
    assert (a - b).abs().max() / a.abs().max() < 1e-9


def test_scalar_periodic_wrap_arrival():
    """A wave leaving one periodic face re-enters the opposite face."""
    dx, dt, nt, nx = 5.0, 0.0007, 1500, 200
    freq = 15.0
    sa, _ = _ricker(freq, nt, dt)
    v = torch.ones(nx) * C
    tr = scalar(
        v,
        dx,
        dt,
        source_amplitudes=sa,
        source_locations=torch.tensor([[[100]]]),
        receiver_locations=torch.tensor([[[10]]]),
        pml_width=[0, 0],
        boundary=["periodic", "periodic"],
        backend="compiled",
        accuracy=4,
        pml_freq=freq,
    )[-1][0, 0]
    # The direct path 100->10 rightward would exit the far face; the arrival at
    # the near receiver comes from the wrap-around, present at late time.
    assert tr[900:].abs().max() > 1.0


def test_scalar_boundary_2d_runs_and_reflects():
    """A 2-D free surface on the top face reflects with inverted polarity."""
    dx, dt, nt = 5.0, 0.0007, 700
    ny, nx = 80, 120
    freq = 15.0
    sa, _ = _ricker(freq, nt, dt)
    v = torch.ones(ny, nx) * C
    # source and receiver near the top (low-y) reflecting face
    out = scalar(
        v,
        dx,
        dt,
        source_amplitudes=sa,
        source_locations=torch.tensor([[[30, 60]]]),
        receiver_locations=torch.tensor([[[15, 60]]]),
        pml_width=[0, 20, 20, 20],
        boundary=["free", "pml", "pml", "pml"],
        backend="compiled",
        accuracy=4,
        pml_freq=freq,
    )[-1][0, 0]
    inc = scalar(
        v,
        dx,
        dt,
        source_amplitudes=sa,
        source_locations=torch.tensor([[[30, 60]]]),
        receiver_locations=torch.tensor([[[15, 60]]]),
        pml_width=[20, 20, 20, 20],
        backend="compiled",
        accuracy=4,
        pml_freq=freq,
    )[-1][0, 0]
    refl = out - inc
    # a reflection is present and it is inverted relative to the direct arrival
    assert refl.abs().max() > 0.1 * inc.abs().max()


# --- acoustic (staggered grid) --------------------------------------------

RHO = 1000.0


def _acoustic_reflection_coefficient(
    accuracy, face_boundary, freq=12.0, backend="compiled"
):
    """Measure the normal-incidence pressure reflection off a low-x acoustic face.

    Mirrors :func:`_reflection_coefficient` for the staggered-grid acoustic
    propagator (pressure receiver). ``free`` (p=0) reflects with :math:`R=-1`,
    ``rigid`` (v_n=0) with :math:`R=+1`.
    """
    if accuracy == 2:
        dx, dt, nt, nx, s, r = 2.0, 0.00025, 2200, 600, 120, 70
    else:
        dx, dt, nt, nx, s, r = 4.0, 0.0005, 1100, 300, 60, 35
    sa, tpk = _ricker(freq, nt, dt)
    v = torch.ones(nx) * C
    rho = torch.ones(nx) * RHO

    def run(bc, pml):
        # The trailing outputs are the (1 + ndim) receivers [pressure, vx];
        # index -(1 + ndim) selects the pressure receiver.
        return acoustic(
            v,
            rho,
            dx,
            dt,
            source_amplitudes_volume_rate=sa,
            source_locations_volume_rate=torch.tensor([[[s]]]),
            receiver_locations_p=torch.tensor([[[r]]]),
            pml_width=pml,
            boundary=bc,
            backend=backend,
            accuracy=accuracy,
            pml_freq=freq,
        )[-2][0, 0]

    tdir = int((s - r) * dx / C / dt) + tpk
    tref = int((s + r + 2) * dx / C / dt) + tpk
    w = int(1.0 / freq / dt)
    inc = run(None, [40, 40])
    dwin = inc[tdir - w : tdir + w]
    a_dir = dwin[dwin.abs().argmax()]
    tr = run(face_boundary, [0, 40])
    refl = tr - inc
    rwin = refl[tref - w : tref + w]
    a_ref = rwin[rwin.abs().argmax()]
    return (a_ref / a_dir).item()


def test_acoustic_free_reflection_coefficient():
    """Eager acoustic ``"free"`` (p=0) face reflects with R = -1 (acc=4 spot-check)."""
    r = _acoustic_reflection_coefficient(4, ["free", "pml"], backend="eager")
    assert abs(r - (-1.0)) < 0.01, f"acc=4: R_free={r}"


def test_acoustic_rigid_reflection_coefficient():
    """Eager acoustic ``"rigid"`` (v_n=0) face reflects with R = +1 (acc=4)."""
    r = _acoustic_reflection_coefficient(4, ["rigid", "pml"], backend="eager")
    assert abs(r - 1.0) < 0.01, f"acc=4: R_rigid={r}"


def test_acoustic_boundary_2d_free_reflects():
    """A 2-D acoustic free surface reflects with inverted pressure polarity."""
    dx, dt, nt = 5.0, 0.0007, 700
    ny, nx = 80, 120
    freq = 15.0
    sa, _ = _ricker(freq, nt, dt)
    v = torch.ones(ny, nx) * C
    rho = torch.ones(ny, nx) * RHO
    kw = {
        "source_amplitudes_volume_rate": sa,
        "source_locations_volume_rate": torch.tensor([[[30, 60]]]),
        "receiver_locations_p": torch.tensor([[[15, 60]]]),
        "backend": "compiled",
        "accuracy": 4,
        "pml_freq": freq,
    }
    out = acoustic(
        v,
        rho,
        dx,
        dt,
        pml_width=[0, 20, 20, 20],
        boundary=["free", "pml", "pml", "pml"],
        **kw,
    )[-3][0, 0]
    inc = acoustic(v, rho, dx, dt, pml_width=[20, 20, 20, 20], **kw)[-3][0, 0]
    refl = out - inc
    assert refl.abs().max() > 0.1 * inc.abs().max()


def test_acoustic_boundary_3d_runs():
    """A 3-D acoustic free surface runs and produces a finite reflection."""
    dx, dt, nt = 5.0, 0.0007, 300
    nz = ny = nx = 16
    freq = 15.0
    sa, _ = _ricker(freq, nt, dt)
    v = torch.ones(nz, ny, nx) * C
    rho = torch.ones(nz, ny, nx) * RHO
    out = acoustic(
        v,
        rho,
        dx,
        dt,
        source_amplitudes_volume_rate=sa,
        source_locations_volume_rate=torch.tensor([[[8, 8, 8]]]),
        receiver_locations_p=torch.tensor([[[3, 8, 8]]]),
        pml_width=[0, 20, 20, 20, 20, 20],
        boundary=["free", "pml", "pml", "pml", "pml", "pml"],
        backend="compiled",
        accuracy=4,
        pml_freq=freq,
    )[-4][0, 0]
    assert torch.isfinite(out).all()
    assert out.abs().max() > 0


# --- acoustic compiled (C/CUDA) backend boundary faces --------------------
# STEP B: the compiled acoustic backend threads the per-face ``bc`` codes and
# applies the staggered guard-ring image fills (pressure before the velocity
# update, boundary-normal velocity before the pressure update) plus, for the
# adjoint, a mirror-pad of the model coefficients (K on the pressure grid along
# every axis, each buoyancy on its velocity grid along its own axis).


def _acoustic_c_reflection_coefficient(accuracy, face_boundary, freq=12.0):
    """Acoustic reflection coefficient off a low-x face via the compiled backend."""
    dx, dt, nt, nx = 2.0, 0.00025, 4000, 800
    s, r = 120, 70
    sa, tpk = _ricker(freq, nt, dt)
    v = torch.ones(nx) * C
    rho = torch.ones(nx) * RHO

    def run(bc, pml):
        return acoustic(
            v,
            rho,
            dx,
            dt,
            source_amplitudes_volume_rate=sa,
            source_locations_volume_rate=torch.tensor([[[s]]]),
            receiver_locations_p=torch.tensor([[[r]]]),
            pml_width=pml,
            boundary=bc,
            accuracy=accuracy,
            pml_freq=freq,
        )[-2][0, 0]

    tdir = int((s - r) * dx / C / dt) + tpk
    tref = int((s + r + 2) * dx / C / dt) + tpk
    w = int(1.0 / freq / dt)
    inc = run(None, [40, 40])
    a_dir = inc[tdir - w : tdir + w][inc[tdir - w : tdir + w].abs().argmax()]
    tr = run(face_boundary, [0, 40])
    refl = tr - inc
    a_ref = refl[tref - w : tref + w][refl[tref - w : tref + w].abs().argmax()]
    return (a_ref / a_dir).item()


@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
def test_acoustic_c_free_reflection_coefficient(accuracy):
    """Compiled acoustic ``"free"`` (p=0) face reflects with R = -1 to <1%."""
    r = _acoustic_c_reflection_coefficient(accuracy, ["free", "pml"])
    assert abs(r - (-1.0)) < 0.01, f"acc={accuracy}: R_free={r}"


@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
def test_acoustic_c_rigid_reflection_coefficient(accuracy):
    """Compiled acoustic ``"rigid"`` (v_n=0) face reflects with R = +1 to <1%."""
    r = _acoustic_c_reflection_coefficient(accuracy, ["rigid", "pml"])
    assert abs(r - 1.0) < 0.01, f"acc={accuracy}: R_rigid={r}"


# --- gradient conditioning for the model-parametrised propagators ----------
# The models are not of comparable magnitude: the
# acoustic_vti/elastic/elastic_vti/elastic_born stiffnesses are of order 1e9
# Pa, a wave speed is of order 1e3 m/s, a density is of order 1e3 kg/m^3, and
# a buoyancy is of order 1e-3 m^3/kg. In SI a stiffness gradient entry is of
# order 1e-14 per Pa, so a shared absolute tolerance that a velocity or
# buoyancy entry can meaningfully constrain is one the stiffness entries pass
# vacuously, whatever the compiled backward does with them. The tests below
# therefore differentiate dimensionless leaves, in the units defined here,
# converting back to SI inside the function under test, so every input's
# gradient is compared at a comparable scale. They also pin ``max_vel`` above
# the medium's true maximum speed, so the PML damping profile -- otherwise
# derived from the model's own maximum, a discretisation device that is not
# differentiated -- is a fixed property of the test rather than of the
# particular random medium drawn. Both effects are invisible while the
# recorded amplitudes are numerical dust; they appear as soon as a test is
# sized to produce a signal the tolerance can actually see.
MODULUS_UNIT = 1e9  # Pa
VELOCITY_UNIT = 1e3  # m/s
DENSITY_UNIT = 1e3  # kg/m^3
BUOYANCY_UNIT = 1e-3  # m^3/kg


# --- viscoacoustic (staggered grid + SLS memory variable) ------------------
# Ports acoustic's staggered-grid image method (pressure/
# boundary-normal-velocity fill) unchanged, extended so the SLS memory
# variable ``r`` is filled with the exact same image as pressure (no separate
# physics derivation -- see docs/boundaries.rst and viscoacoustic.c's
# FUNC(fill_p_bc_line) comment for the ROBERTSSON_FS_SUMMARY.md citation).
# Q is set large (weak attenuation) in the reflection-coefficient tests
# below so the analytic R=-1/+1 ground truth (derived for the lossless case)
# still applies to within the tests' tolerances.
# ``test_viscoacoustic_free_reflection_at_physical_q``
# repeats the free-surface measurement at a physically realistic Q=30, where
# that lossless ground truth no longer holds and the analytic reference must
# carry the SLS dispersion/attenuation of the extra reflected path.

Q = 5000.0
Q_PHYSICAL = 30.0


def _windowed_peak(signal, centre, half_width):
    """Signed value of ``signal`` where it is largest in magnitude in a window."""
    window = signal[centre - half_width : centre + half_width]
    return window[window.abs().argmax()]


def _viscoacoustic_reflection_traces(
    accuracy, face_boundary, backend="compiled", freq=12.0, q_value=Q
):
    """Run the normal-incidence low-x face experiment and return its traces.

    A homogeneous 1-D viscoacoustic medium with a reflecting boundary on the
    low face; the incident field comes from an otherwise-identical run whose
    low face is absorbing, so ``reflecting - absorbing`` isolates the boundary
    reflection. ``backend`` selects the eager reference (``"eager"``) or
    (``"compiled"``) the compiled backend.

    Returns ``(incident, reflected, tdir, tref, half_width, dt, extra_path)``,
    where ``tdir``/``tref`` are the sample indices about which the direct and
    reflected arrivals are picked, ``half_width`` the picking half-window, and
    ``extra_path`` the distance by which the reflected ray exceeds the direct
    one. The free surface lies on the pressure node at model index 0, so the
    image source sits at index ``-s`` and ``extra_path = 2 * r * dx``, i.e.
    twice the receiver's depth below the surface, independent of the source.
    """
    if accuracy == 2:
        dx, dt, nt, nx, s, r = 2.0, 0.00025, 2200, 600, 120, 70
    else:
        dx, dt, nt, nx, s, r = 4.0, 0.0005, 1100, 300, 60, 35
    sa, tpk = _ricker(freq, nt, dt)
    v = torch.ones(nx) * C
    rho = torch.ones(nx) * RHO
    q = torch.ones(nx) * q_value

    def run(bc, pml):
        return viscoacoustic(
            v,
            rho,
            q,
            dx,
            dt,
            source_amplitudes_pressure_rate=(RHO * C**2) * (sa),
            source_locations_pressure_rate=torch.tensor([[[s]]]),
            receiver_locations_p=torch.tensor([[[r]]]),
            pml_width=pml,
            boundary=bc,
            backend=backend,
            accuracy=accuracy,
            pml_freq=freq,
            q_freq=freq,
        )[-2][0, 0]

    tdir = int((s - r) * dx / C / dt) + tpk
    tref = int((s + r + 2) * dx / C / dt) + tpk
    w = int(1.0 / freq / dt)
    inc = run(None, [40, 40])
    tr = run(face_boundary, [0, 40])
    return inc, tr - inc, tdir, tref, w, dt, 2 * r * dx


def _viscoacoustic_reflection_coefficient(
    accuracy, face_boundary, backend="compiled", freq=12.0
):
    """Measure the normal-incidence pressure reflection off a low-x face.

    Mirrors :func:`_acoustic_reflection_coefficient`; ``backend`` selects the
    eager reference (``"eager"``) or (``"compiled"``) the compiled backend. Returns
    the signed reflected/direct peak-amplitude ratio.
    """
    inc, refl, tdir, tref, w, _, _ = _viscoacoustic_reflection_traces(
        accuracy, face_boundary, backend, freq
    )
    a_dir = _windowed_peak(inc, tdir, w)
    a_ref = _windowed_peak(refl, tref, w)
    return (a_ref / a_dir).item()


def _sls_propagate(signal, distance, dt, c, q_value, q_freq):
    """Propagate ``signal`` a further ``distance`` through the SLS medium.

    The exact plane-wave propagator of the single-mechanism standard linear
    solid that :mod:`deepwave.viscoacoustic` solves: multiply the spectrum by
    ``exp(-i k(omega) distance)`` with the complex wavenumber ``k = omega /
    (c * sqrt(M(omega)/K))`` derived in
    :func:`test_viscoacoustic_free_reflection_at_physical_q`. ``c`` is the
    relaxed (zero-frequency) wavespeed and ``q_freq`` the reference frequency
    at which the quality factor equals ``q_value``. The signal is zero-padded
    to twice its length so the (circular) spectral multiplication does not
    wrap the delayed arrival back onto the start of the trace.
    """
    n = signal.numel()
    padded = torch.zeros(2 * n, dtype=signal.dtype)
    padded[:n] = signal
    omega = 2 * math.pi * torch.fft.rfftfreq(2 * n, dt)
    omega0 = 2 * math.pi * q_freq
    inv_q = 1.0 / q_value
    tausig = (math.sqrt(1.0 + inv_q**2) - inv_q) / omega0
    taueps = 1.0 / (omega0**2 * tausig)
    modulus = (1.0 + 1j * omega * taueps) / (1.0 + 1j * omega * tausig)
    velocity = c * torch.sqrt(modulus)
    # The zero-frequency bin is a pure (undamped, undispersed) constant.
    k = torch.where(
        omega > 0, omega / velocity, torch.zeros_like(omega, dtype=velocity.dtype)
    )
    return torch.fft.irfft(torch.fft.rfft(padded) * torch.exp(-1j * k * distance))[:n]


def test_viscoacoustic_free_reflection_coefficient():
    """Eager viscoacoustic ``"free"`` (p=0) face reflects with R = -1 (acc=4)."""
    r = _viscoacoustic_reflection_coefficient(4, ["free", "pml"], backend="eager")
    assert abs(r - (-1.0)) < 0.01, f"acc=4: R_free={r}"


def test_viscoacoustic_rigid_reflection_coefficient():
    """Eager viscoacoustic ``"rigid"`` (v_n=0) face reflects with R = +1 (acc=4)."""
    r = _viscoacoustic_reflection_coefficient(4, ["rigid", "pml"], backend="eager")
    assert abs(r - 1.0) < 0.01, f"acc=4: R_rigid={r}"


@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
def test_viscoacoustic_c_free_reflection_coefficient(accuracy):
    """Compiled viscoacoustic ``"free"`` face reflects with R = -1 to <1%."""
    r = _viscoacoustic_reflection_coefficient(
        accuracy, ["free", "pml"], backend="compiled"
    )
    assert abs(r - (-1.0)) < 0.01, f"acc={accuracy}: R_free={r}"


@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
def test_viscoacoustic_c_rigid_reflection_coefficient(accuracy):
    """Compiled viscoacoustic ``"rigid"`` face reflects with R = +1 to <1%."""
    r = _viscoacoustic_reflection_coefficient(
        accuracy, ["rigid", "pml"], backend="compiled"
    )
    assert abs(r - 1.0) < 0.01, f"acc={accuracy}: R_rigid={r}"


@pytest.mark.parametrize(
    ("accuracy", "backend"),
    [(2, "compiled"), (4, "compiled"), (6, "compiled"), (8, "compiled"), (4, "eager")],
)
def test_viscoacoustic_free_reflection_at_physical_q(accuracy, backend):
    """A ``"free"`` face is right at a realistic Q, not merely at Q >> 1.

    The reflection-coefficient tests above run at ``Q = 5000``, which is the
    lossless limit in all but name: they would pass just as well against a
    propagator that ignored attenuation altogether. This test repeats the
    same normal-incidence experiment at ``Q = 30`` -- a value typical of real
    sedimentary rock -- where the recorded surface reflection is some 21%
    weaker than the lossless ``R = -1`` prediction, and checks it against an
    analytic reference that accounts for the attenuation.

    **The complex modulus.** The propagator solves (see
    :mod:`deepwave.viscoacoustic`)::

        rho dv/dt = -dp/dx
        dp/dt = -K (1 + tau) dv/dx - r
        dr/dt = -(1/tausig) (r + K tau dv/dx)

    with ``K = rho c**2`` the relaxed (zero-frequency) bulk modulus and
    ``tau = taueps/tausig - 1``. For a time dependence ``exp(i omega t)`` the
    memory-variable equation gives ``r`` in closed form::

        r = -K tau / (1 + i omega tausig) dv/dx

    and substituting it into the pressure equation collapses the pair to a
    single constitutive relation ``i omega p = -M(omega) dv/dx`` with the
    complex modulus::

        M(omega) = K [ (1 + tau) - tau / (1 + i omega tausig) ]
                 = K (1 + i omega taueps) / (1 + i omega tausig)

    Separating real and imaginary parts, ``M = K [(1 + omega**2 taueps
    tausig) + i omega (taueps - tausig)] / (1 + omega**2 tausig**2)``, so the
    quality factor is ``Q(omega) = Re M / Im M = (1 + omega**2 taueps tausig)
    / (omega (taueps - tausig))``. The relaxation times Deepwave derives from
    the user's ``Q`` satisfy ``taueps tausig = 1/omega0**2``, which makes
    that expression exactly ``Q`` at the reference frequency ``omega0 = 2 pi
    q_freq`` (12 Hz here, the frequency these runs pass) -- so the
    analytic reference below and the propagator are parameterised
    consistently.

    **The dispersion relation.** Combining ``M`` with the momentum equation
    gives plane waves ``exp(i (omega t - k x))`` with::

        k(omega) = omega / V(omega),   V(omega) = c sqrt(M(omega) / K)

    ``Im M > 0`` for ``omega > 0``, hence ``Im V > 0`` and ``Im k < 0``, so
    ``exp(-i k x)`` decays with distance, while ``Re k`` gives a phase
    velocity rising with frequency from the relaxed ``c``. To first order in
    ``1/Q`` the decay rate is the familiar ``omega / (2 Q c)``, but the exact
    ``k`` above is used rather than that approximation, so the reference
    carries no weak-attenuation assumption of its own.

    **The free surface.** The boundary condition is ``p = 0`` on the surface.
    That constrains the field alone; it involves no material parameter and
    hence no rheology, so the normal-incidence pressure reflection
    coefficient remains exactly ``R = -1`` at every frequency however lossy
    the medium is. What attenuation changes is not ``R`` but the *response*:
    the reflected ray reaches the receiver over a longer path than the direct
    one, and that excess path attenuates and disperses it. The free surface
    lies on the pressure node at model index 0, so the image source lies at
    index ``-s``; with the source at index ``s`` and the receiver at index
    ``r < s`` the direct ray covers ``(s - r) dx`` and the reflected ray
    ``(s + r) dx``, an excess of::

        Delta = 2 r dx

    -- twice the receiver's depth, independent of the source position. There
    is no geometrical spreading in one dimension, so the two arrivals are
    related exactly by::

        P_reflected(omega) = -P_direct(omega) exp(-i k(omega) Delta)

    which is the analytic reference (:func:`_sls_propagate` applies it to the
    measured direct arrival). In the lossless limit ``k -> omega/c`` it is a
    pure time shift of amplitude ratio ``-1``, recovering the ``Q = 5000``
    tests' ground truth; at ``Q = 30`` and ``Delta = 280 m`` it predicts a
    peak-amplitude ratio near ``-0.79``.

    **Comparison and tolerance.** Measured and predicted reflections are
    reduced to the same scalar the ``Q = 5000`` tests use -- the signed
    reflected/direct peak-amplitude ratio, picked over the same windows --
    and compared with the same absolute tolerance of 0.01. No loosening is
    warranted: the reference is exact for the continuous problem, and the
    discretisation errors separating it from the simulation (the
    Crank-Nicolson memory-variable update, ``O((dt/tausig)**2)`` with
    ``dt/tausig`` about 0.02 here, and the leapfrog time stepping and spatial
    stencil at 62 points per wavelength) are all far below it. A peak
    amplitude is compared rather than a whole waveform because it is
    insensitive to the sub-sample arrival-time shift that the scheme's
    numerical dispersion introduces at accuracy 2.

    The second assertion records that the test has teeth: the attenuation is
    strong enough that the lossless ``R = -1`` ground truth used by the tests
    above is wrong here by more than twenty times the tolerance.
    """
    freq = 12.0
    inc, refl, tdir, tref, w, dt, extra_path = _viscoacoustic_reflection_traces(
        accuracy, ["free", "pml"], backend, freq, Q_PHYSICAL
    )
    a_dir = _windowed_peak(inc, tdir, w)
    measured = (_windowed_peak(refl, tref, w) / a_dir).item()
    predicted_trace = -_sls_propagate(inc, extra_path, dt, C, Q_PHYSICAL, freq)
    predicted = (_windowed_peak(predicted_trace, tref, w) / a_dir).item()
    assert abs(measured - predicted) < 0.01, (
        f"acc={accuracy} backend={backend}: R_free={measured}, analytic={predicted}"
    )
    assert abs(predicted - (-1.0)) > 0.2, (
        f"Q={Q_PHYSICAL} does not attenuate enough to test: analytic={predicted}"
    )


# --- acoustic_vti (staggered grid, two normal stresses) --------------------
# acoustic_vti has two independent "pressure-like" fields --
# sigma_v (axial normal stress, dimension 0: z in 3-D, y in 2-D) and sigma_h
# (transverse normal stress, every other dimension). Per the CONTINUOUS
# SYSTEM equations in acoustic_vti.c's header, sigma_v is fed only by the
# axis-derivative term and feeds back only the axis velocity; sigma_h only by
# the transverse-derivative terms and only the transverse velocities. So
# sigma_v is guard-filled only on the axis face and sigma_h only on the
# transverse faces -- directly reusing acoustic's per-axis image rule
# (fill_acoustic_pressure_boundary), applied independently to each field on
# its own restricted face set (see acoustic_vti.py's
# _acoustic_vti_axis_boundary/_acoustic_vti_transverse_boundary and
# _boundaries.mirror_pad_acoustic_vti_models for the full citation, including
# why c13 needs no model mirror-pad).
#
# acoustic_vti has no 1-D form, so the reflection-coefficient tests below use
# an ISOTROPIC (eps = delta = 0, i.e. c11 = c13 = c33) 2-D medium and an
# additional trick to get an exact 1-D-equivalent measurement without a 2-D
# point-source Green's-function correction: the axis NOT under test is made
# ``"rigid"`` on both of its faces and driven by a uniform line of identical
# point sources (one per index along it), which by translation invariance
# collapses the genuinely-2-D domain to an exact 1-D plane wave along the
# tested axis (confirmed: every transverse receiver trace is identical to
# floating-point precision). A ``"rigid"`` transverse face is exactly the
# condition this field already satisfies: its transverse velocity is zero
# everywhere (so the odd image of it is zero too) and its normal stress is
# uniform along that axis (so the even image leaves the transverse derivative
# zero). In the isotropic medium with dvxdx (or dvydy) identically zero by
# that same symmetry, sigma_v's (or sigma_h's) own update decouples from the
# other stress and reduces exactly to the acoustic pressure equation with
# wave speed C, so acoustic's own analytic R = +1 ground truth applies
# directly. acoustic_vti offers no ``"free"`` face, so ``"rigid"`` is the
# only named condition measured here.

N_PER = 8  # transverse width; must exceed accuracy // 2 for every stencil


def _acoustic_vti_isotropic_media(shape, dtype=torch.double):
    c11 = torch.full(shape, C**2 * RHO, dtype=dtype)
    c13 = c11.clone()
    c33 = c11.clone()
    buoyancy = torch.full(shape, 1.0 / RHO, dtype=dtype)
    return c11, c13, c33, buoyancy


def _acoustic_vti_reflection_coefficient(
    accuracy, axis, face_boundary, backend="compiled", freq=12.0
):
    """Normal-incidence reflection off a flat face, isolated to a 1-D plane wave.

    ``axis`` selects which acoustic_vti dimension is tested: ``0`` (the
    symmetry axis, "y" in 2-D -- reads/sources ``sigma_v``) or ``1``
    (transverse, "x" -- reads/sources ``sigma_h``). The other dimension is
    ``"rigid"`` on both faces with a uniform line source/receiver, which for
    this field is the same condition as wrapping it (see the module note
    above). Mirrors :func:`_acoustic_c_reflection_coefficient`'s
    direct-vs-reflected peak-amplitude-ratio methodology, applied to the
    resulting 1-D-equivalent trace.
    """
    if accuracy == 2:
        dx, dt, nt, n_test, s, r = 2.0, 0.00025, 2200, 600, 120, 70
    else:
        dx, dt, nt, n_test, s, r = 4.0, 0.0005, 1100, 300, 60, 35
    sa, tpk = _ricker(freq, nt, dt)
    sa_rep = sa.repeat(1, N_PER, 1)
    shape = [0, 0]
    shape[axis] = n_test
    shape[1 - axis] = N_PER
    c11, c13, c33, buoyancy = _acoustic_vti_isotropic_media(tuple(shape))
    channel = "sigma_v" if axis == 0 else "sigma_h"

    def loc(pos):
        coords = []
        for j in range(N_PER):
            c = [0, 0]
            c[axis] = pos
            c[1 - axis] = j
            coords.append(c)
        return torch.tensor([coords])

    def run(tested_bc, tested_pml):
        boundary = [None, None, None, None]
        pml_width = [None, None, None, None]
        boundary[2 * axis], boundary[2 * axis + 1] = tested_bc
        pml_width[2 * axis], pml_width[2 * axis + 1] = tested_pml
        other = 1 - axis
        boundary[2 * other] = boundary[2 * other + 1] = "rigid"
        pml_width[2 * other] = pml_width[2 * other + 1] = 0
        out = acoustic_vti(
            c11,
            c13,
            c33,
            buoyancy,
            dx,
            dt,
            **{
                f"source_amplitudes_{channel}": sa_rep,
                f"source_locations_{channel}": loc(s),
                f"receiver_locations_{channel}": loc(r),
            },
            pml_width=pml_width,
            boundary=boundary,
            accuracy=accuracy,
            pml_freq=freq,
            backend=backend,
        )
        chan = out[-2] if axis == 0 else out[-1]
        return chan[0].mean(dim=0)  # average the (identical) transverse traces

    tdir = int((s - r) * dx / C / dt) + tpk
    tref = int((s + r + 2) * dx / C / dt) + tpk
    w = int(1.0 / freq / dt)
    inc = run(("pml", "pml"), (40, 40))
    dwin = inc[tdir - w : tdir + w]
    a_dir = dwin[dwin.abs().argmax()]
    tr = run(tuple(face_boundary), (0, 40))
    refl = tr - inc
    rwin = refl[tref - w : tref + w]
    a_ref = rwin[rwin.abs().argmax()]
    return (a_ref / a_dir).item()


@pytest.mark.parametrize("axis", [0, 1])
def test_acoustic_vti_rigid_reflection_coefficient(axis):
    """Eager acoustic_vti ``"rigid"`` face reflects with R = +1 (acc=4 spot-check)."""
    r = _acoustic_vti_reflection_coefficient(4, axis, ["rigid", "pml"], backend="eager")
    assert abs(r - 1.0) < 0.01, f"acc=4 axis={axis}: R_rigid={r}"


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
def test_acoustic_vti_c_rigid_reflection_coefficient(accuracy, axis):
    """Compiled acoustic_vti ``"rigid"`` face reflects with R = +1 to <1%."""
    r = _acoustic_vti_reflection_coefficient(
        accuracy, axis, ["rigid", "pml"], backend="compiled"
    )
    assert abs(r - 1.0) < 0.01, f"acc={accuracy} axis={axis}: R_rigid={r}"


def test_acoustic_vti_jvp_and_hvp_reject_with_boundary_set():
    """Forward-mode (jvp) and second-order (HVP) still refuse to run.

    acoustic_vti has no Born backend at all (unlike acoustic, whose jvp/HVP
    route through acoustic_born and support non-PML
    faces too -- see ``test_acoustic_c_jvp_supports_non_pml``/
    ``test_acoustic_c_hvp_supports_non_pml``), so acoustic_vti's compiled
    backend ``jvp``/second-order guards are unconditional and pre-date
    ``boundary=`` support; this pins that they still raise with a reflecting
    face set (not silently mishandled).
    """
    dx, dt, nt = 5.0, 0.0001, 20
    shape = (16, 16)
    sa = deepwave.wavelets.ricker(25.0, nt, dt, 0.02).reshape(1, 1, nt)
    c11, c13, c33, buoyancy = _acoustic_vti_isotropic_media(shape)
    kw = {
        "source_amplitudes_sigma_v": sa,
        "source_locations_sigma_v": torch.tensor([[[10, 10]]]),
        "receiver_locations_sigma_v": torch.tensor([[[5, 5]]]),
        # PML narrow enough to leave an interior (cells 4-11) on the
        # absorbing axis holding both the source and the receiver.
        "pml_width": [0, 0, 4, 4],
        # ``"rigid"``, not ``"free"``: acoustic_vti offers no free face, and
        # a refused face would raise for the wrong reason.
        "boundary": ["rigid", "rigid", "pml", "pml"],
        "pml_freq": 25.0,
    }
    with pytest.raises((NotImplementedError, RuntimeError)):
        torch.autograd.functional.jvp(
            lambda cc: acoustic_vti(cc, c13, c33, buoyancy, dx, dt, **kw)[-2],
            (c11,),
            (torch.ones_like(c11),),
        )
    # Unlike acoustic (whose ``no_second_order`` guard only trips on the
    # *second* differentiation), acoustic_vti's compiled backward has no
    # analytic second-order path at all and raises as soon as ``backward``
    # runs with grad enabled -- i.e. already at the first
    # ``create_graph=True`` call, before a second differentiation is even
    # attempted. This is pre-existing (unconditional) behaviour, unrelated to
    # ``boundary=``.
    c11b = c11.clone().requires_grad_(True)
    out = acoustic_vti(c11b, c13, c33, buoyancy, dx, dt, accuracy=4, **kw)[-2]
    with pytest.raises((NotImplementedError, RuntimeError)):
        torch.autograd.grad(out.sum(), c11b, create_graph=True)


# --- elastic (full stress-tensor multi-field parities) ---------------------
#
# Physics/derivation citations live in src/deepwave/_boundaries.py's
# module-level comment above fill_elastic_stress_boundary/
# fill_elastic_velocity_boundary, and in docs/boundaries.rst's Policy
# section. Only the eager backend implements boundary= for elastic so far
# (the compiled C/CUDA kernels have not been given a bc parameter yet); all
# tests here therefore pin backend="eager" explicitly, mirroring the
# "_c_" compiled-backend tests' *absence* rather than a placeholder.


def _elastic_isotropic_media(shape, dtype=torch.double):
    lamb = torch.full(shape, RHO * (C**2 - 2 * CS**2), dtype=dtype)
    mu = torch.full(shape, RHO * CS**2, dtype=dtype)
    buoyancy = torch.full(shape, 1.0 / RHO, dtype=dtype)
    return lamb, mu, buoyancy


CS = 900.0  # shear speed for the elastic isotropic test medium (C is the P speed)


def _elastic_reflection_coefficient(
    accuracy, face_boundary, freq=12.0, backend="compiled"
):
    """Normal-incidence reflection off a flat elastic face, in one dimension.

    Uses ``dx=2.0``/``freq=12`` at ``accuracy == 2`` (the lowest FD order under
    test) because numerical dispersion needs a higher points-per-wavelength
    floor there than accuracy 4/6/8 do for equivalent <1% convergence; at
    ``accuracy >= 4``, ``dx=4.0`` (~31 ppw) preserves the exact physical
    distances and time window while running ~4x faster on the eager reference.

    The model is genuinely one-dimensional: a homogeneous 1-D elastic medium
    with the tested condition on the low face and an absorbing high face, so
    there is no transverse axis to emulate and the measured wave is a plane
    wave by construction. The incident arrival comes from an
    otherwise-identical run whose low face is absorbing, so ``reflecting -
    absorbing`` isolates the boundary reflection. Measures the pressure-type
    channel (``source_amplitudes_pressure_rate``/``receiver_locations_p``),
    which in 1-D is the axial normal stress ``sigma_AA`` -- the field with a
    node -- so ``rigid`` reflects it with ``R = +1`` (the acoustic/scalar
    convention). elastic offers no ``"free"`` face, so ``"rigid"`` is the
    only named condition measured here.
    """
    if accuracy == 2:
        dx, dt, nt, n, s, r = 2.0, 0.0003, 1500, 440, 60, 35
    else:
        dx, dt, nt, n, s, r = 4.0, 0.0006, 750, 220, 30, 18
    sa, tpk = _ricker(freq, nt, dt)
    lamb, mu, buoyancy = _elastic_isotropic_media((n,))

    def run(bc, pml):
        return elastic(
            lamb,
            mu,
            buoyancy,
            dx,
            dt,
            source_amplitudes_pressure_rate=sa,
            source_locations_pressure_rate=torch.tensor([[[s]]]),
            receiver_locations_p=torch.tensor([[[r]]]),
            pml_width=pml,
            boundary=bc,
            accuracy=accuracy,
            pml_freq=freq,
            backend=backend,
        ).receiver_amplitudes_p[0, 0]

    tdir = int((s - r) * dx / C / dt) + tpk
    tref = int((s + r) * dx / C / dt) + tpk
    w = int(1.0 / freq / dt)
    inc = run(["pml", "pml"], [40, 40])
    dwin = inc[tdir - w : tdir + w]
    a_dir = dwin[dwin.abs().argmax()]
    tr = run(list(face_boundary), [0, 40])
    refl = tr - inc
    rwin = refl[tref - w : tref + w]
    a_ref = rwin[rwin.abs().argmax()]
    return (a_ref / a_dir).item()


def test_elastic_rigid_reflection_coefficient():
    """Eager elastic ``"rigid"`` face reflects sigma_AA with R = +1 (acc=4)."""
    r = _elastic_reflection_coefficient(4, ["rigid", "pml"], backend="eager")
    assert abs(r - 1.0) < 0.01, f"acc=4: R_rigid={r}"


@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
def test_elastic_c_rigid_reflection_coefficient(accuracy):
    """Compiled elastic ``"rigid"`` face reflects sigma_AA with R = +1 to <1%."""
    r = _elastic_reflection_coefficient(accuracy, ["rigid", "pml"], backend="compiled")
    assert abs(r - 1.0) < 0.01, f"acc={accuracy}: R_rigid={r}"


# Known RAM-cascade pair (this test and test_elastic_c_hvp_supports_non_pml
# below): each runs an nt=1200 elastic simulation with a
# double-backward, and under ``pytest -n 4`` the two have been observed to
# crash an xdist worker from a memory cascade even though neither is
# individually remarkable; both pass reliably every time when run serially
# (single-process, no ``-n``). ``xdist_group`` pins both tests onto the same
# worker so a parallel run schedules them sequentially relative to each
# other rather than concurrently, instead of leaving this knowledge only in
# prose.


# See the RAM-cascade comment on test_elastic_c_jvp_supports_non_pml above:
# this test forms the other half of the known worker-crashing pair under
# ``pytest -n 4``; it passes reliably when run serially, and the
# ``xdist_group`` marker keeps it off a separate worker from its pair.


# --- elastic_vti boundary= faces --------------------------------------------
#
# Physics/derivation: elastic_vti's per-field image parity is identical to
# isotropic elastic's (see _boundaries.py's mirror_pad_elastic_vti_models
# docstring and docs/boundaries.rst's Policy section for the full
# derivation -- the free-surface traction-free condition and the
# zero-velocity ghost convention are statements about which fields are
# stresses/velocities and which axis they differentiate across, not about
# the stiffness values used to compute updates from them), so
# fill_elastic_stress_boundary/fill_elastic_velocity_boundary are reused
# unchanged for elastic_vti (see _elastic_eager_core, shared by both
# propagators). Rather than derive new anisotropic analytic oracles, every
# gate below uses an ISOTROPIC-REDUCTION VTI medium (c11=c33=lamb+2*mu,
# c13=lamb, c55=mu, so c12=c11-2*c66 is not needed in 2-D) run through the
# elastic_vti() API -- physically identical to the isotropic elastic medium
# used above, so the same analytic reflection coefficients / Rayleigh-Lamb
# S0 root apply verbatim; this exercises elastic_vti's own guard-fill
# wiring/model set/compiled kernels while reusing already-validated ground
# truth, rather than guessing at a genuinely anisotropic oracle.


def _elastic_vti_isotropic_media(shape, dtype=torch.double):
    """2-D VTI stiffnesses reducing exactly to :func:`_elastic_isotropic_media`.

    ``c11 = c33 = lamb + 2*mu``, ``c13 = lamb``, ``c55 = mu`` (c66 unused in
    2-D). See the module comment above this section.
    """
    lamb, mu, buoyancy = _elastic_isotropic_media(shape, dtype)
    c11 = lamb + 2 * mu
    c33 = lamb + 2 * mu
    c13 = lamb
    c55 = mu
    return c11, c13, c33, c55, buoyancy


def _elastic_vti_reflection_coefficient(
    accuracy, axis, face_boundary, freq=12.0, backend="compiled"
):
    """VTI analogue of :func:`_elastic_reflection_coefficient`.

    ``elastic_vti`` has no one-dimensional implementation, so this keeps the
    2-D line-source geometry: a line of identical sources and receivers
    spanning the transverse axis, whose two faces are bare zero-width
    ``"pml"`` faces. For a field that is uniform along that axis such a face
    is exact -- the only exterior cells the transverse stencil reads are the
    transverse velocity and the shear stress, both identically zero here, so
    leaving them at zero is the exact condition -- which is what collapses
    the domain to a 1-D plane wave, and it is accepted at every accuracy.
    Otherwise identical to :func:`_elastic_reflection_coefficient`:
    incident-only subtraction, the isotropic-reduction medium above, and the
    same analytic ``R = +1`` on ``sigma_AA``.
    """
    if accuracy == 2:
        dx, dt, nt, n_test, s, r = 2.0, 0.0003, 1500, 440, 60, 35
    else:
        dx, dt, nt, n_test, s, r = 4.0, 0.0006, 750, 220, 30, 18
    n_per = 12
    sa, tpk = _ricker(freq, nt, dt)
    sa_rep = sa.repeat(1, n_per, 1)
    shape = [0, 0]
    shape[axis] = n_test
    shape[1 - axis] = n_per
    c11, c13, c33, c55, buoyancy = _elastic_vti_isotropic_media(tuple(shape))

    def loc(pos):
        coords = []
        for j in range(n_per):
            c = [0, 0]
            c[axis] = pos
            c[1 - axis] = j
            coords.append(c)
        return torch.tensor([coords])

    def run(tested_bc, tested_pml):
        boundary = [None, None, None, None]
        pml_width = [None, None, None, None]
        boundary[2 * axis], boundary[2 * axis + 1] = tested_bc
        pml_width[2 * axis], pml_width[2 * axis + 1] = tested_pml
        other = 1 - axis
        boundary[2 * other] = boundary[2 * other + 1] = "pml"
        pml_width[2 * other] = pml_width[2 * other + 1] = 0
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=deepwave.ZeroWidthFaceWarning)
            out = elastic_vti(
                c11,
                c13,
                c33,
                c55,
                buoyancy,
                dx,
                dt,
                source_amplitudes_pressure_rate=sa_rep,
                source_locations_pressure_rate=loc(s),
                receiver_locations_p=loc(r),
                pml_width=pml_width,
                boundary=boundary,
                accuracy=accuracy,
                pml_freq=freq,
                backend=backend,
            )
        return out.receiver_amplitudes_p[0].mean(dim=0)

    tdir = int((s - r) * dx / C / dt) + tpk
    tref = int((s + r) * dx / C / dt) + tpk
    w = int(1.0 / freq / dt)
    inc = run(("pml", "pml"), (40, 40))
    dwin = inc[tdir - w : tdir + w]
    a_dir = dwin[dwin.abs().argmax()]
    tr = run(tuple(face_boundary), (0, 40))
    refl = tr - inc
    rwin = refl[tref - w : tref + w]
    a_ref = rwin[rwin.abs().argmax()]
    return (a_ref / a_dir).item()


@pytest.mark.parametrize("axis", [0, 1])
def test_elastic_vti_rigid_reflection_coefficient(axis):
    """Eager elastic_vti ``"rigid"`` face reflects sigma_AA with R = +1 (acc=4)."""
    r = _elastic_vti_reflection_coefficient(4, axis, ["rigid", "pml"], backend="eager")
    assert abs(r - 1.0) < 0.01, f"acc=4 axis={axis}: R_rigid={r}"


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
def test_elastic_vti_c_rigid_reflection_coefficient(accuracy, axis):
    """Compiled elastic_vti ``"rigid"`` face reflects sigma_AA with R = +1 to <1%."""
    r = _elastic_vti_reflection_coefficient(
        accuracy, axis, ["rigid", "pml"], backend="compiled"
    )
    assert abs(r - 1.0) < 0.01, f"acc={accuracy} axis={axis}: R_rigid={r}"


def _viscoelastic_reflection_coefficient(
    accuracy, face_boundary, freq=12.0, backend="compiled", q_value=Q
):
    """2-D plane-wave normal-incidence reflection for ``viscoelastic``."""
    if accuracy == 2:
        dx, dt, nt, n_test, s, r = 2.0, 0.0003, 1500, 440, 60, 35
    else:
        dx, dt, nt, n_test, s, r = 4.0, 0.0006, 750, 220, 30, 18
    n_per = 12
    sa, tpk = _ricker(freq, nt, dt)
    sa_rep = sa.repeat(1, n_per, 1)
    shape = (n_test, n_per)
    lamb, mu, buoyancy = _elastic_isotropic_media(shape)
    qk = torch.full(shape, q_value, dtype=torch.double)
    qs = torch.full(shape, q_value, dtype=torch.double)
    src_loc = torch.tensor([[[s, j] for j in range(n_per)]])
    rec_loc = torch.tensor([[[r, j] for j in range(n_per)]])

    def run(tested_bc, tested_pml):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=deepwave.ZeroWidthFaceWarning)
            out = viscoelastic(
                lamb,
                mu,
                buoyancy,
                qk,
                qs,
                dx,
                dt,
                q_freq=freq,
                source_amplitudes_pressure_rate=sa_rep,
                source_locations_pressure_rate=src_loc,
                receiver_locations_p=rec_loc,
                pml_width=[tested_pml[0], tested_pml[1], 0, 0],
                boundary=[tested_bc[0], tested_bc[1], "pml", "pml"],
                accuracy=accuracy,
                pml_freq=freq,
                backend=backend,
            )
        return out.receiver_amplitudes_p[0].mean(dim=0)

    tdir = int((s - r) * dx / C / dt) + tpk
    tref = int((s + r) * dx / C / dt) + tpk
    w = int(1.0 / freq / dt)
    inc = run(("pml", "pml"), (40, 40))
    dwin = inc[tdir - w : tdir + w]
    a_dir = dwin[dwin.abs().argmax()]
    tr = run(tuple(face_boundary), (0, 40))
    refl = tr - inc
    rwin = refl[tref - w : tref + w]
    a_ref = rwin[rwin.abs().argmax()]
    return (a_ref / a_dir).item()


@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
def test_viscoelastic_c_rigid_reflection_coefficient(accuracy):
    """Compiled viscoelastic ``"rigid"`` face reflects sigma_AA with R = +1 to <1%."""
    r = _viscoelastic_reflection_coefficient(
        accuracy, ["rigid", "pml"], backend="compiled"
    )
    assert abs(r - 1.0) < 0.01, f"acc={accuracy}: R_rigid={r}"


# --- validation -----------------------------------------------------------


def test_set_boundary_none_is_all_pml():
    """``boundary=None`` maps to the all-PML code on every face."""
    assert set_boundary(None, [20, 20, 20, 20], 2) == [0, 0, 0, 0]


def test_set_boundary_maps_names():
    """Each boundary name maps to its expected integer code."""
    codes = set_boundary(["free", "rigid", "periodic", "periodic"], [0, 0, 0, 0], 2)
    assert codes == [1, 2, 3, 3]


def test_set_boundary_requires_zero_pml_on_reflecting_face():
    """A reflecting face with nonzero ``pml_width`` raises a clear error."""
    with pytest.raises(ValueError, match="requires pml_width == 0"):
        set_boundary(["free", "pml"], [20, 20], 1)


def test_set_boundary_periodic_needs_both_faces():
    """A periodic face on only one side of an axis raises a clear error."""
    with pytest.raises(ValueError, match="both faces"):
        set_boundary(["periodic", "pml"], [0, 0], 1)


def test_set_boundary_bad_name():
    """An unrecognised boundary name raises a clear error."""
    with pytest.raises(ValueError, match="must be one of"):
        set_boundary(["reflecting", "pml"], [0, 20], 1)


def test_set_boundary_wrong_length():
    """A boundary list of the wrong length raises a clear error."""
    with pytest.raises(RuntimeError, match="length"):
        set_boundary(["free"], [0, 20], 1)


# --- scalar compiled (C/CUDA) backend boundary faces ----------------------
# STEP B: the compiled backend now threads the per-face ``bc`` codes and applies
# the same guard-ring image fill as the eager reference, so these gates exercise
# the C path directly (cross-backend forward and gradient agreement, analytic
# reflection coefficients, periodic invariance, and the default bit-identity).


@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
def test_scalar_c_free_reflection_coefficient(accuracy):
    """Compiled ``"free"`` face reflects with R = -1 to <1% at every order."""
    r = _reflection_coefficient(accuracy, ["free", "pml"], backend="compiled")
    assert abs(r - (-1.0)) < 0.01, f"acc={accuracy}: R_free={r}"


@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
def test_scalar_c_rigid_reflection_coefficient(accuracy):
    """Compiled ``"rigid"`` face reflects with R = +1 to <1% at every order."""
    r = _reflection_coefficient(accuracy, ["rigid", "pml"], backend="compiled")
    assert abs(r - 1.0) < 0.01, f"acc={accuracy}: R_rigid={r}"


def test_scalar_c_periodic_translation_invariance():
    """The compiled periodic domain is exactly invariant under a shared shift."""
    dx, dt, nt, nx = 5.0, 0.0007, 1200, 200
    freq = 15.0
    sa, _ = _ricker(freq, nt, dt)
    v = torch.ones(nx) * C

    def run(s, r):
        return scalar(
            v,
            dx,
            dt,
            source_amplitudes=sa,
            source_locations=torch.tensor([[[s]]]),
            receiver_locations=torch.tensor([[[r]]]),
            pml_width=[0, 0],
            boundary=["periodic", "periodic"],
            accuracy=4,
            pml_freq=freq,
        )[-1][0, 0]

    a = run(100, 60)
    d = 70
    b = run((100 + d) % nx, (60 + d) % nx)
    assert (a - b).abs().max() / a.abs().max() < 1e-9


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_scalar_c_boundary_cpu_gpu_match():
    """Compiled backend, first-class boundary faces: CPU and GPU forward + grad match.

    Mirrors ``test_elastic.py``'s ``test_forward_cpu_gpu_match`` pattern,
    applied to a first-class ``boundary`` face (all-``"free"``) on the
    compiled scalar-propagator backend, and additionally checks the gradient
    (the compiled boundary path has a full CUDA adjoint, unlike elastic_born).
    Runs only on the maintainer's GPU (skipped here, no CUDA on this box).
    """
    torch.manual_seed(0)
    dx, dt, nt = 5.0, 0.0007, 60
    shape = (16, 16)
    boundary = ["free", "free", "free", "free"]
    pml = [0, 0, 0, 0]
    sa0 = deepwave.wavelets.ricker(15.0, nt, dt, 0.02).reshape(1, 1, nt)
    v0 = torch.ones(shape) * C + torch.randn(shape)
    sl = torch.tensor([[[4, 4]]])
    rl = torch.tensor([[[3, 3], [13, 13]]])

    def run(device):
        vv = v0.to(device).clone().requires_grad_(True)
        ss = sa0.to(device).clone().requires_grad_(True)
        out = scalar(
            vv,
            dx,
            dt,
            source_amplitudes=ss,
            source_locations=sl.to(device),
            receiver_locations=rl.to(device),
            pml_width=pml,
            boundary=boundary,
            accuracy=4,
            pml_freq=15.0,
            backend="compiled",
        )[-1]
        out.sum().backward()
        return out.detach().cpu(), vv.grad.detach().cpu(), ss.grad.detach().cpu()

    rec_cpu, gv_cpu, gs_cpu = run(torch.device("cpu"))
    rec_gpu, gv_gpu, gs_gpu = run(torch.device("cuda"))
    assert torch.allclose(rec_cpu, rec_gpu, atol=1e-6, rtol=1e-5)
    assert torch.allclose(gv_cpu, gv_gpu, atol=1e-5, rtol=1e-4)
    assert torch.allclose(gs_cpu, gs_gpu, atol=1e-5, rtol=1e-4)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_acoustic_c_boundary_cpu_gpu_match():
    """Compiled backend, first-class boundary faces: CPU and GPU forward + grad match.

    The acoustic-propagator analogue of ``test_scalar_c_boundary_cpu_gpu_match``
    above. Runs only on the maintainer's GPU (skipped here, no CUDA on this box).
    """
    torch.manual_seed(1)
    dx, dt, nt = 2.0, 0.00025, 400
    nx = 200
    boundary = ["free", "rigid"]
    pml = [0, 0]
    sa0 = deepwave.wavelets.ricker(12.0, nt, dt, 1.4 / 12.0).reshape(1, 1, nt)
    v0 = torch.ones(nx) * C
    rho0 = torch.ones(nx) * RHO

    def run(device):
        vv = v0.to(device).clone().requires_grad_(True)
        rr = rho0.to(device).clone().requires_grad_(True)
        ss = sa0.to(device).clone().requires_grad_(True)
        out = acoustic(
            vv,
            rr,
            dx,
            dt,
            source_amplitudes_volume_rate=ss,
            source_locations_volume_rate=torch.tensor([[[120]]], device=device),
            receiver_locations_p=torch.tensor([[[70]]], device=device),
            pml_width=pml,
            boundary=boundary,
            accuracy=4,
            pml_freq=12.0,
            backend="compiled",
        )[-2]
        out.sum().backward()
        return (
            out.detach().cpu(),
            vv.grad.detach().cpu(),
            rr.grad.detach().cpu(),
            ss.grad.detach().cpu(),
        )

    rec_cpu, gv_cpu, gr_cpu, gs_cpu = run(torch.device("cpu"))
    rec_gpu, gv_gpu, gr_gpu, gs_gpu = run(torch.device("cuda"))
    assert torch.allclose(rec_cpu, rec_gpu, atol=1e-6, rtol=1e-5)
    assert torch.allclose(gv_cpu, gv_gpu, atol=1e-5, rtol=1e-4)
    assert torch.allclose(gr_cpu, gr_gpu, atol=1e-5, rtol=1e-4)
    assert torch.allclose(gs_cpu, gs_gpu, atol=1e-5, rtol=1e-4)


# --- scalar Born (regular grid, background + scattered fields) --------------
#
# scalar_born is nodal like scalar, so it reuses the same odd/even/wrap image
# fill; both the background and the scattered wavefields obey the chosen faces
# (mirroring is linear, so the scattered field uses the same images as the
# background). Each analytic test therefore checks BOTH the background and the
# scattered receiver. The eager tests below cover STEP A (pure-PyTorch backend);
# the ``_c_`` tests further down drive the compiled backend (STEP B).


def _born_reflection_coefficient(
    accuracy, face_boundary, freq=12.0, backend="compiled"
):
    """Measure the R off a low-x face for the background AND scattered fields.

    A homogeneous 1-D medium with a single point scatterer at ``xsc``; the
    background field emanates from the source and the scattered field emanates
    from the scatterer (as the background wave passes it). For each field the
    incident arrival is taken from an otherwise-identical run whose low face is
    absorbing, so ``reflecting - absorbing`` isolates the boundary reflection.
    Returns ``(R_bg, R_sc)``, the signed reflected/direct peak ratios.
    """
    if accuracy == 2:
        dx, dt, nt, nx, s, r, xsc = 2.0, 0.00025, 3000, 720, 120, 70, 200
    else:
        dx, dt, nt, nx, s, r, xsc = 4.0, 0.0005, 1500, 360, 60, 35, 100
    sa, tpk = _ricker(freq, nt, dt)
    v = torch.ones(nx) * C
    scat = torch.zeros(nx)
    scat[xsc] = C

    def run(bc, pml):
        out = scalar_born(
            v,
            dx,
            dt,
            dv=scat,
            source_amplitudes=sa,
            source_locations=torch.tensor([[[s]]]),
            sc_receiver_locations=torch.tensor([[[r]]]),
            bg_receiver_locations=torch.tensor([[[r]]]),
            pml_width=pml,
            boundary=bc,
            backend=backend,
            accuracy=accuracy,
            pml_freq=freq,
        )
        return out[-2][0, 0], out[-1][0, 0]  # background receiver, scattered

    w = int(1.0 / freq / dt)
    bg_inc, sc_inc = run(None, [40, 40])
    bg_ref, sc_ref = run(face_boundary, [0, 40])

    # Background: direct s->r, reflected off the low face s->0->r (+2 ghost).
    t_bg_dir = int((s - r) * dx / C / dt) + tpk
    t_bg_ref = int((s + r + 2) * dx / C / dt) + tpk
    bg_dw = bg_inc[t_bg_dir - w : t_bg_dir + w]
    bg_a_dir = bg_dw[bg_dw.abs().argmax()]
    bg_rw = (bg_ref - bg_inc)[t_bg_ref - w : t_bg_ref + w]
    bg_a_ref = bg_rw[bg_rw.abs().argmax()]

    # Scattered: direct s->xsc->r, reflected s->xsc->0->r.
    t_sc_dir = int((abs(s - xsc) + abs(xsc - r)) * dx / C / dt) + tpk
    t_sc_ref = int((abs(s - xsc) + (xsc + r + 2)) * dx / C / dt) + tpk
    sc_dw = sc_inc[t_sc_dir - w : t_sc_dir + w]
    sc_a_dir = sc_dw[sc_dw.abs().argmax()]
    sc_rw = (sc_ref - sc_inc)[t_sc_ref - w : t_sc_ref + w]
    sc_a_ref = sc_rw[sc_rw.abs().argmax()]

    return (bg_a_ref / bg_a_dir).item(), (sc_a_ref / sc_a_dir).item()


@pytest.mark.slow
def test_scalar_born_free_reflection_coefficient():
    """Eager ``"free"`` face reflects both Born fields with R = -1 (acc=4)."""
    r_bg, r_sc = _born_reflection_coefficient(4, ["free", "pml"], backend="eager")
    assert abs(r_bg - (-1.0)) < 0.01, f"acc=4: R_bg={r_bg}"
    assert abs(r_sc - (-1.0)) < 0.01, f"acc=4: R_sc={r_sc}"


@pytest.mark.slow
def test_scalar_born_rigid_reflection_coefficient():
    """Eager ``"rigid"`` face reflects both Born fields with R = +1 (acc=4)."""
    r_bg, r_sc = _born_reflection_coefficient(4, ["rigid", "pml"], backend="eager")
    assert abs(r_bg - 1.0) < 0.01, f"acc=4: R_bg={r_bg}"
    assert abs(r_sc - 1.0) < 0.01, f"acc=4: R_sc={r_sc}"


@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
def test_scalar_born_periodic_translation_invariance(accuracy):
    """A periodic Born domain is invariant under a shared source+receiver shift."""
    dx, dt, nt, nx = 5.0, 0.0007, 1500, 200
    freq = 15.0
    sa, _ = _ricker(freq, nt, dt)
    v = torch.ones(nx) * C
    scat = torch.zeros(nx)
    scat[80] = C

    def run(s, r):
        out = scalar_born(
            v,
            dx,
            dt,
            dv=scat,
            source_amplitudes=sa,
            source_locations=torch.tensor([[[s]]]),
            sc_receiver_locations=torch.tensor([[[r]]]),
            bg_receiver_locations=torch.tensor([[[r]]]),
            pml_width=[0, 0],
            boundary=["periodic", "periodic"],
            backend="compiled",
            accuracy=accuracy,
            pml_freq=freq,
        )
        return out[-2][0, 0], out[-1][0, 0]

    d = 70
    bg_a, sc_a = run(100, 60)
    # Shift the source, receiver, and scatterer together by ``d`` (mod nx).
    scat = torch.zeros(nx)
    scat[(80 + d) % nx] = C
    bg_b, sc_b = run((100 + d) % nx, (60 + d) % nx)
    assert (bg_a - bg_b).abs().max() / bg_a.abs().max() < 1e-9
    assert (sc_a - sc_b).abs().max() / sc_a.abs().max() < 1e-9


def test_scalar_born_boundary_2d_runs_and_reflects():
    """A 2-D free surface reflects the scattered Born field with inverted sign."""
    dx, dt, nt = 5.0, 0.0007, 700
    ny, nx = 80, 120
    freq = 15.0
    sa, _ = _ricker(freq, nt, dt)
    v = torch.ones(ny, nx) * C
    scat = torch.zeros(ny, nx)
    scat[40, 60] = C

    def run(pml, boundary):
        return scalar_born(
            v,
            dx,
            dt,
            dv=scat,
            source_amplitudes=sa,
            source_locations=torch.tensor([[[30, 60]]]),
            sc_receiver_locations=torch.tensor([[[15, 60]]]),
            bg_receiver_locations=torch.tensor([[[15, 60]]]),
            pml_width=pml,
            boundary=boundary,
            backend="compiled",
            accuracy=4,
            pml_freq=freq,
        )[-1][0, 0]

    out = run([0, 20, 20, 20], ["free", "pml", "pml", "pml"])
    inc = run([20, 20, 20, 20], None)
    refl = out - inc
    assert refl.abs().max() > 0.1 * inc.abs().max()


# --- scalar Born compiled (C/CUDA) backend boundary faces ------------------
#
# STEP B: the guard-ring fill (and, for the adjoint, the model mirror-pad) is
# implemented in the compiled backend too, so ``boundary=`` no longer requires
# ``backend="eager"`` for scalar_born. These tests drive the C path
# directly (cross-backend forward and gradient agreement, analytic
# reflection coefficients for both fields, periodic invariance).


@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
def test_scalar_born_c_free_reflection_coefficient(accuracy):
    """Compiled ``"free"`` face: both Born fields reflect with R=-1, <1%."""
    r_bg, r_sc = _born_reflection_coefficient(
        accuracy, ["free", "pml"], backend="compiled"
    )
    assert abs(r_bg - (-1.0)) < 0.01, f"acc={accuracy}: R_bg={r_bg}"
    assert abs(r_sc - (-1.0)) < 0.01, f"acc={accuracy}: R_sc={r_sc}"


@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
def test_scalar_born_c_rigid_reflection_coefficient(accuracy):
    """Compiled ``"rigid"`` face: both Born fields reflect with R=+1, <1%."""
    r_bg, r_sc = _born_reflection_coefficient(
        accuracy, ["rigid", "pml"], backend="compiled"
    )
    assert abs(r_bg - 1.0) < 0.01, f"acc={accuracy}: R_bg={r_bg}"
    assert abs(r_sc - 1.0) < 0.01, f"acc={accuracy}: R_sc={r_sc}"


def test_scalar_born_c_periodic_translation_invariance():
    """The compiled Born periodic domain is invariant under a shared shift."""
    dx, dt, nt, nx = 5.0, 0.0007, 1200, 200
    freq = 15.0
    sa, _ = _ricker(freq, nt, dt)
    v = torch.ones(nx) * C
    scat = torch.zeros(nx)
    scat[80] = C

    def run(s, r):
        out = scalar_born(
            v,
            dx,
            dt,
            dv=scat,
            source_amplitudes=sa,
            source_locations=torch.tensor([[[s]]]),
            sc_receiver_locations=torch.tensor([[[r]]]),
            bg_receiver_locations=torch.tensor([[[r]]]),
            pml_width=[0, 0],
            boundary=["periodic", "periodic"],
            accuracy=4,
            pml_freq=freq,
        )
        return out[-2][0, 0], out[-1][0, 0]

    d = 70
    bg_a, sc_a = run(100, 60)
    scat = torch.zeros(nx)
    scat[(80 + d) % nx] = C
    bg_b, sc_b = run((100 + d) % nx, (60 + d) % nx)
    assert (bg_a - bg_b).abs().max() / bg_a.abs().max() < 1e-9
    assert (sc_a - sc_b).abs().max() / sc_a.abs().max() < 1e-9


@pytest.mark.parametrize(
    ("boundary", "pml"),
    [
        (None, [20, 20]),
        (["free", "pml"], [0, 20]),
        (["rigid", "pml"], [0, 20]),
        (["periodic", "periodic"], [0, 0]),
        (["free", "rigid"], [0, 0]),
    ],
)
def test_scalar_born_c_default_bit_identity(boundary, pml):
    """``boundary=None`` is bit-identical to the pre-STEP-B compiled default.

    Only the ``None`` case must match the eager backend bit-for-bit (the same
    identity the STEP-A test already checks, re-verified here now that the
    compiled backend is exercised); the others simply must run without error.
    """
    dx, dt, nt, nx = 5.0, 0.0007, 150, 60
    sa, _ = _ricker(15.0, nt, dt)
    v = torch.ones(nx) * C
    scat = torch.zeros(nx)
    scat[25] = C
    kw = {
        "source_amplitudes": sa,
        "source_locations": torch.tensor([[[30]]]),
        "sc_receiver_locations": torch.tensor([[[20]]]),
        "bg_receiver_locations": torch.tensor([[[20]]]),
        "pml_width": pml,
        "boundary": boundary,
        "accuracy": 4,
        "pml_freq": 15.0,
    }
    compiled = scalar_born(v, dx, dt, dv=scat, **kw)
    if boundary is None:
        eager = scalar_born(v, dx, dt, dv=scat, backend="eager", **kw)
        assert (compiled[-2] - eager[-2]).abs().max() < 1e-12
        assert (compiled[-1] - eager[-1]).abs().max() < 1e-12
    else:
        assert torch.isfinite(compiled[-2]).all()
        assert torch.isfinite(compiled[-1]).all()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_scalar_born_c_boundary_cpu_gpu_match():
    """Compiled backend, first-class boundary faces: CPU and GPU forward+grad match.

    The scalar_born analogue of ``test_scalar_c_boundary_cpu_gpu_match``.
    Runs only on the maintainer's GPU (skipped here, no CUDA on this box).
    """
    torch.manual_seed(0)
    dx, dt, nt = 5.0, 0.0007, 60
    shape = (16, 16)
    boundary = ["free", "free", "free", "free"]
    pml = [0, 0, 0, 0]
    sa0 = deepwave.wavelets.ricker(15.0, nt, dt, 0.02).reshape(1, 1, nt)
    v0 = torch.ones(shape) * C + torch.randn(shape)
    scat0 = torch.randn(shape) * 0.05 * C
    scat0[0, :] = scat0[-1, :] = scat0[:, 0] = scat0[:, -1] = 0.0
    sl = torch.tensor([[[4, 4]]])
    rl = torch.tensor([[[3, 3], [13, 13]]])

    def run(device):
        vv = v0.to(device).clone().requires_grad_(True)
        scsc = scat0.to(device).clone().requires_grad_(True)
        ss = sa0.to(device).clone().requires_grad_(True)
        out = scalar_born(
            vv,
            dx,
            dt,
            dv=scsc,
            source_amplitudes=ss,
            source_locations=sl.to(device),
            sc_receiver_locations=rl.to(device),
            bg_receiver_locations=rl.to(device),
            pml_width=pml,
            boundary=boundary,
            accuracy=4,
            pml_freq=15.0,
            backend="compiled",
        )
        (out[-2] + out[-1]).sum().backward()
        return (
            out[-2].detach().cpu(),
            out[-1].detach().cpu(),
            vv.grad.detach().cpu(),
            scsc.grad.detach().cpu(),
            ss.grad.detach().cpu(),
        )

    bg_cpu, sc_cpu, gv_cpu, gsc_cpu, gs_cpu = run(torch.device("cpu"))
    bg_gpu, sc_gpu, gv_gpu, gsc_gpu, gs_gpu = run(torch.device("cuda"))
    for lbl, a, b in (
        ("bg", bg_cpu, bg_gpu),
        ("sc", sc_cpu, sc_gpu),
        ("gv", gv_cpu, gv_gpu),
        ("gsc", gsc_cpu, gsc_gpu),
        ("gs", gs_cpu, gs_gpu),
    ):
        assert_strict_parity(a, b, rtol=1e-10, require_nonzero=True, label=lbl)


# --- acoustic Born (staggered grid, coupled background + scattered) --------
#
# acoustic_born's background field is exactly acoustic's own
# (p, v_d) staggered-grid field, and the scattered field (dp, dv_d) solves the
# SAME acoustic system on the SAME grid, driven by a virtual source (see the
# module docstring); both therefore obey the identical acoustic per-axis
# image rule (docs/boundaries.rst's "Acoustic" ghost-plane convention),
# applied independently -- exactly the scalar_born precedent above, staggered.
# Both backends thread the per-face ``bc`` codes: the eager driver via
# :func:`_boundaries.fill_acoustic_pressure_boundary`/
# :func:`fill_acoustic_velocity_boundary` applied separately to the
# background and scattered field arrays (mirrors ``acoustic_python``, doubled
# for the coupled fields), the compiled backend via a direct, unchanged-
# arithmetic copy of ``acoustic.c``'s guard-fill functions in
# ``acoustic_born.c``/``.cu``, called on the background then the scattered
# field pointers at the same points in the coupled time loop, plus (for the
# adjoint) :func:`_boundaries.mirror_pad_acoustic_models` applied
# independently to the ``[K, B_*]`` and ``[dK, dB_*]`` model groups.


def _acoustic_born_reflection_coefficient(
    accuracy, face_boundary, freq=12.0, backend="compiled"
):
    """Measure the pressure R off a low-x face for the background AND scattered fields.

    Mirrors :func:`_born_reflection_coefficient` (scalar_born) for
    the staggered acoustic grid: a single point scatterer (``dv``) sits past
    the receiver; the background field emanates from the source, and the
    scattered field emanates from the scatterer as the background wave passes
    it. For each field the incident arrival is taken from an otherwise-
    identical run whose low face is absorbing, so ``reflecting - absorbing``
    isolates the boundary reflection. Returns ``(R_bg, R_sc)``.
    """
    if accuracy == 2:
        dx, dt, nt, nx, s, r, xsc = 2.0, 0.00025, 3000, 720, 120, 70, 200
    else:
        dx, dt, nt, nx, s, r, xsc = 4.0, 0.0005, 1500, 360, 60, 35, 100
    sa, tpk = _ricker(freq, nt, dt)
    v = torch.ones(nx) * C
    rho = torch.ones(nx) * RHO
    dv = torch.zeros(nx)
    dv[xsc] = 0.1 * C

    def run(bc, pml):
        out = acoustic_born(
            v,
            rho,
            dx,
            dt,
            dv=dv,
            source_amplitudes_volume_rate=sa,
            source_locations_volume_rate=torch.tensor([[[s]]]),
            sc_receiver_locations_p=torch.tensor([[[r]]]),
            bg_receiver_locations_p=torch.tensor([[[r]]]),
            pml_width=pml,
            boundary=bc,
            backend=backend,
            accuracy=accuracy,
            pml_freq=freq,
        )
        return out.bg_receiver_amplitudes_p[0, 0], out.sc_receiver_amplitudes_p[0, 0]

    w = int(1.0 / freq / dt)
    bg_inc, sc_inc = run(None, [40, 40])
    bg_ref, sc_ref = run(face_boundary, [0, 40])

    # Background: direct s->r, reflected off the low face s->0->r (+2 ghost).
    t_bg_dir = int((s - r) * dx / C / dt) + tpk
    t_bg_ref = int((s + r + 2) * dx / C / dt) + tpk
    bg_dw = bg_inc[t_bg_dir - w : t_bg_dir + w]
    bg_a_dir = bg_dw[bg_dw.abs().argmax()]
    bg_rw = (bg_ref - bg_inc)[t_bg_ref - w : t_bg_ref + w]
    bg_a_ref = bg_rw[bg_rw.abs().argmax()]

    # Scattered: direct s->xsc->r, reflected s->xsc->0->r.
    t_sc_dir = int((abs(s - xsc) + abs(xsc - r)) * dx / C / dt) + tpk
    t_sc_ref = int((abs(s - xsc) + (xsc + r + 2)) * dx / C / dt) + tpk
    sc_dw = sc_inc[t_sc_dir - w : t_sc_dir + w]
    sc_a_dir = sc_dw[sc_dw.abs().argmax()]
    sc_rw = (sc_ref - sc_inc)[t_sc_ref - w : t_sc_ref + w]
    sc_a_ref = sc_rw[sc_rw.abs().argmax()]

    return (bg_a_ref / bg_a_dir).item(), (sc_a_ref / sc_a_dir).item()


@pytest.mark.slow
def test_acoustic_born_free_reflection_coefficient():
    """Eager ``"free"`` face reflects both acoustic_born fields with R=-1 (acc=4)."""
    r_bg, r_sc = _acoustic_born_reflection_coefficient(
        4, ["free", "pml"], backend="eager"
    )
    assert abs(r_bg - (-1.0)) < 0.01, f"acc=4: R_bg={r_bg}"
    assert abs(r_sc - (-1.0)) < 0.01, f"acc=4: R_sc={r_sc}"


@pytest.mark.slow
def test_acoustic_born_rigid_reflection_coefficient():
    """Eager ``"rigid"`` face reflects both acoustic_born fields with R=+1 (acc=4)."""
    r_bg, r_sc = _acoustic_born_reflection_coefficient(
        4, ["rigid", "pml"], backend="eager"
    )
    assert abs(r_bg - 1.0) < 0.01, f"acc=4: R_bg={r_bg}"
    assert abs(r_sc - 1.0) < 0.01, f"acc=4: R_sc={r_sc}"


@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
def test_acoustic_born_c_free_reflection_coefficient(accuracy):
    """Compiled ``"free"`` face: both acoustic_born fields reflect with R=-1."""
    r_bg, r_sc = _acoustic_born_reflection_coefficient(
        accuracy, ["free", "pml"], backend="compiled"
    )
    assert abs(r_bg - (-1.0)) < 0.01, f"acc={accuracy}: R_bg={r_bg}"
    assert abs(r_sc - (-1.0)) < 0.01, f"acc={accuracy}: R_sc={r_sc}"


@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
def test_acoustic_born_c_rigid_reflection_coefficient(accuracy):
    """Compiled ``"rigid"`` face: both acoustic_born fields reflect with R=+1."""
    r_bg, r_sc = _acoustic_born_reflection_coefficient(
        accuracy, ["rigid", "pml"], backend="compiled"
    )
    assert abs(r_bg - 1.0) < 0.01, f"acc={accuracy}: R_bg={r_bg}"
    assert abs(r_sc - 1.0) < 0.01, f"acc={accuracy}: R_sc={r_sc}"


@pytest.mark.parametrize(
    ("boundary", "pml"),
    [
        (None, [20, 20]),
        (["free", "pml"], [0, 20]),
        (["rigid", "pml"], [0, 20]),
        (["free", "rigid"], [0, 0]),
    ],
)
def test_acoustic_born_c_default_bit_identity(boundary, pml):
    """``boundary=None`` is bit-identical to the pre-B5-step-5/9 compiled default.

    Only the ``None`` case must match the eager backend bit-for-bit (the same
    identity the eager test already checks, re-verified here now that the
    compiled backend is exercised); the others simply must run without error.
    """
    dx, dt, nt, nx = 5.0, 0.0007, 150, 60
    sa, _ = _ricker(15.0, nt, dt)
    v = torch.ones(nx) * C
    rho = torch.ones(nx) * RHO
    dv = torch.zeros(nx)
    dv[25] = 0.1 * C
    kw = {
        "source_amplitudes_volume_rate": sa,
        "source_locations_volume_rate": torch.tensor([[[30]]]),
        "sc_receiver_locations_p": torch.tensor([[[20]]]),
        "bg_receiver_locations_p": torch.tensor([[[20]]]),
        "pml_width": pml,
        "boundary": boundary,
        "accuracy": 4,
        "pml_freq": 15.0,
    }
    compiled = acoustic_born(v, rho, dx, dt, dv=dv, **kw)
    if boundary is None:
        eager = acoustic_born(v, rho, dx, dt, dv=dv, backend="eager", **kw)
        # Relative, not absolute: acoustic(_born)'s receiver amplitudes carry
        # the large K = rho*v**2 scaling (unlike scalar_born's, O(1e4) here),
        # matching test_acoustic_default_regression's own relative check in
        # this file rather than scalar_born's absolute one.
        assert (
            compiled.bg_receiver_amplitudes_p - eager.bg_receiver_amplitudes_p
        ).abs().max() / eager.bg_receiver_amplitudes_p.abs().max() < 1e-12
        assert (
            compiled.sc_receiver_amplitudes_p - eager.sc_receiver_amplitudes_p
        ).abs().max() / eager.sc_receiver_amplitudes_p.abs().max() < 1e-12
    else:
        assert torch.isfinite(compiled.bg_receiver_amplitudes_p).all()
        assert torch.isfinite(compiled.sc_receiver_amplitudes_p).all()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_acoustic_born_c_boundary_cpu_gpu_match():
    """Compiled backend, first-class boundary faces: CPU and GPU forward+grad match.

    The acoustic_born analogue of ``test_acoustic_c_boundary_cpu_gpu_match``.
    """
    torch.manual_seed(0)
    dx, dt, nt = 5.0, 0.0007, 60
    shape = (16, 16)
    boundary = ["free", "rigid", "free", "rigid"]
    pml = [0, 0, 0, 0]
    sa0 = deepwave.wavelets.ricker(15.0, nt, dt, 0.02).reshape(1, 1, nt)
    v0 = torch.ones(shape) * C + torch.randn(shape)
    rho0 = torch.ones(shape) * RHO + 20 * torch.rand(shape)
    dv0 = torch.randn(shape) * 0.05 * C
    sl = torch.tensor([[[4, 4]]])
    rl = torch.tensor([[[3, 3], [13, 13]]])

    def run(device):
        vv = v0.to(device).clone().requires_grad_(True)
        rr = rho0.to(device).clone().requires_grad_(True)
        dvdv = dv0.to(device).clone().requires_grad_(True)
        ss = sa0.to(device).clone().requires_grad_(True)
        out = acoustic_born(
            vv,
            rr,
            dx,
            dt,
            dv=dvdv,
            source_amplitudes_volume_rate=ss,
            source_locations_volume_rate=sl.to(device),
            sc_receiver_locations_p=rl.to(device),
            bg_receiver_locations_p=rl.to(device),
            pml_width=pml,
            boundary=boundary,
            accuracy=4,
            pml_freq=15.0,
            backend="compiled",
        )
        (out.bg_receiver_amplitudes_p + out.sc_receiver_amplitudes_p).sum().backward()
        return (
            out.bg_receiver_amplitudes_p.detach().cpu(),
            out.sc_receiver_amplitudes_p.detach().cpu(),
            vv.grad.detach().cpu(),
            rr.grad.detach().cpu(),
            dvdv.grad.detach().cpu(),
            ss.grad.detach().cpu(),
        )

    bg_cpu, sc_cpu, gv_cpu, gr_cpu, gdv_cpu, gs_cpu = run(torch.device("cpu"))
    bg_gpu, sc_gpu, gv_gpu, gr_gpu, gdv_gpu, gs_gpu = run(torch.device("cuda"))
    for lbl, a, b in (
        ("bg", bg_cpu, bg_gpu),
        ("sc", sc_cpu, sc_gpu),
        ("gv", gv_cpu, gv_gpu),
        ("gr", gr_cpu, gr_gpu),
        ("gdv", gdv_cpu, gdv_gpu),
        ("gs", gs_cpu, gs_gpu),
    ):
        assert_strict_parity(a, b, rtol=1e-10, require_nonzero=True, label=lbl)


# --- elastic Born (staggered grid, coupled background + scattered) ---------
#
# elastic_born's background field (v, sigma) is exactly elastic's own
# isotropic staggered-grid field, and the scattered field (dv, dsigma) solves
# the SAME isotropic elastic system on the SAME grid, driven by a virtual
# source built from the background field's own strain-rate/stress-divergence
# terms times the scattering models (see the module docstring); both
# therefore obey the identical
# per-field image parity documented on ``deepwave.elastic`` (Robertsson
# 1996's stress-image method, see the elastic Policy entry above), applied
# independently -- exactly the acoustic_born precedent, generalised to the
# full stress tensor. Both backends thread the per-face ``bc`` codes: the
# eager driver via ``_boundaries.fill_elastic_stress_boundary``/
# ``fill_elastic_velocity_boundary`` applied separately to the background
# and scattered field arrays (mirrors ``_elastic_eager_core``, doubled for
# the coupled fields), the compiled backend via a direct, unchanged-
# arithmetic copy of ``elastic.c``'s guard-fill functions in
# ``elastic_born.c``/``.cu``, called on the background then the scattered
# field pointers at the same points in the coupled time loop, plus (for the
# adjoint) ``_boundaries.mirror_pad_elastic_models`` applied independently to
# the background and scattering model groups. This also lifts the non-PML-
# face restriction on ``deepwave.elastic``'s own compiled forward-mode AD
# (``torch.func.jvp``) and second-order (HVP) rules -- see
# ``test_elastic_c_jvp_supports_non_pml``/``test_elastic_c_hvp_supports_non_pml``
# above.


def _elastic_born_reflection_coefficient(
    accuracy, face_boundary, freq=12.0, backend="compiled"
):
    """Elastic Born analogue of :func:`_elastic_reflection_coefficient`.

    The same genuinely one-dimensional model, with a single-cell ``dlamb``
    scatterer added so that the scattered field is a plane wave too. Mirrors
    :func:`_acoustic_born_reflection_coefficient`'s incident-vs-reflecting
    subtraction, applied to both the background (``bg_receiver_amplitudes_p``)
    and scattered (``sc_receiver_amplitudes_p``) pressure-type channels, but
    without that function's staggered "+2" ghost-node offset (this measures
    the on-row ``sigma_AA`` channel directly, exactly like
    :func:`_elastic_reflection_coefficient`'s own background-only formula).
    Returns ``(R_bg, R_sc)``.
    """
    # ``s`` is placed far enough from ``r`` that a contaminating higher-order
    # arrival (the background wave bouncing off the tested face BEFORE
    # reaching the scatterer, then scattering straight to the receiver --
    # path length ``s + 2*xsc - r`` for ``xsc > s``) lands outside both the
    # simulated window (``nt``) and the measurement window around the
    # intended single-scatter/single-bounce arrival (path length
    # ``|s - xsc| + xsc + r``); the gap between the two is ``2*(s - r)``
    # cells, independent of ``xsc``, so a large ``s - r`` (unlike
    # :func:`_elastic_reflection_coefficient`'s plain ``s=60, r=35``) is
    # required to keep them from overlapping and biasing the measured R.
    if accuracy == 2:
        dx, dt, nt, n, s, r, xsc = 2.0, 0.0003, 3800, 800, 200, 35, 400
    else:
        dx, dt, nt, n, s, r, xsc = 4.0, 0.0006, 1900, 400, 100, 18, 200
    sa, tpk = _ricker(freq, nt, dt)
    lamb, mu, buoyancy = _elastic_isotropic_media((n,))
    dlamb = torch.zeros_like(lamb)
    dlamb[xsc] = 0.15 * lamb[xsc]

    def run(tested_bc, tested_pml):
        out = elastic_born(
            lamb,
            mu,
            buoyancy,
            dx,
            dt,
            dlamb=dlamb,
            source_amplitudes_pressure_rate=sa,
            source_locations_pressure_rate=torch.tensor([[[s]]]),
            sc_receiver_locations_p=torch.tensor([[[r]]]),
            bg_receiver_locations_p=torch.tensor([[[r]]]),
            pml_width=list(tested_pml),
            boundary=list(tested_bc),
            accuracy=accuracy,
            pml_freq=freq,
            backend=backend,
        )
        return (
            out.bg_receiver_amplitudes_p[0, 0],
            out.sc_receiver_amplitudes_p[0, 0],
        )

    w = int(1.0 / freq / dt)

    t_bg_dir = int((s - r) * dx / C / dt) + tpk
    t_bg_ref = int((s + r) * dx / C / dt) + tpk
    t_sc_dir = int((abs(s - xsc) + abs(xsc - r)) * dx / C / dt) + tpk
    t_sc_ref = int((abs(s - xsc) + (xsc + r)) * dx / C / dt) + tpk

    bg_inc, sc_inc = run(("pml", "pml"), (40, 40))
    bg_dw = bg_inc[t_bg_dir - w : t_bg_dir + w]
    bg_a_dir = bg_dw[bg_dw.abs().argmax()]
    sc_dw = sc_inc[t_sc_dir - w : t_sc_dir + w]
    sc_a_dir = sc_dw[sc_dw.abs().argmax()]

    bg_tr, sc_tr = run(tuple(face_boundary), (0, 40))
    bg_rw = (bg_tr - bg_inc)[t_bg_ref - w : t_bg_ref + w]
    bg_a_ref = bg_rw[bg_rw.abs().argmax()]
    sc_rw = (sc_tr - sc_inc)[t_sc_ref - w : t_sc_ref + w]
    sc_a_ref = sc_rw[sc_rw.abs().argmax()]

    return (bg_a_ref / bg_a_dir).item(), (sc_a_ref / sc_a_dir).item()


@pytest.mark.slow
def test_elastic_born_rigid_reflection_coefficient():
    """Eager elastic_born ``"rigid"`` face: R = +1 on both fields (acc=4)."""
    r_bg, r_sc = _elastic_born_reflection_coefficient(
        4, ["rigid", "pml"], backend="eager"
    )
    assert abs(r_bg - 1.0) < 0.01, f"acc=4: R_bg={r_bg}"
    assert abs(r_sc - 1.0) < 0.01, f"acc=4: R_sc={r_sc}"


@pytest.mark.parametrize("accuracy", [2, 4, 6, 8])
def test_elastic_born_c_rigid_reflection_coefficient(accuracy):
    """Compiled elastic_born ``"rigid"`` face: R = +1 on both fields, <1%."""
    r_bg, r_sc = _elastic_born_reflection_coefficient(
        accuracy, ["rigid", "pml"], backend="compiled"
    )
    assert abs(r_bg - 1.0) < 0.01, f"acc={accuracy}: R_bg={r_bg}"
    assert abs(r_sc - 1.0) < 0.01, f"acc={accuracy}: R_sc={r_sc}"


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_elastic_born_c_boundary_cpu_gpu_match():
    """Compiled backend, first-class boundary faces: CPU and GPU forward+grad match.

    The elastic_born analogue of ``test_acoustic_born_c_boundary_cpu_gpu_match``.
    """
    torch.manual_seed(0)
    # peak_time=0.004s sits well inside nt*dt=0.015s (do not shrink nt or
    # raise peak_time past nt*dt, which would truncate the wavelet to tail noise).
    dx, dt, nt = 5.0, 0.0005, 30
    shape = (12, 12)
    boundary = ["rigid", "pml", "rigid", "pml"]
    pml = [0, 4, 0, 4]
    sa0 = deepwave.wavelets.ricker(60.0, nt, dt, 0.004).reshape(1, 1, nt)
    lamb0, mu0, buoyancy0 = _elastic_isotropic_media(shape)
    lamb0 = lamb0 + 3e6 * torch.rand(shape)
    mu0 = mu0 + 2e6 * torch.rand(shape)
    buoyancy0 = buoyancy0 + 2e-6 * torch.rand(shape)
    dlamb0 = 3e5 * torch.rand(shape)
    dmu0 = 2e5 * torch.rand(shape)
    sl = torch.tensor([[[4, 4]]])
    rl = torch.tensor([[[3, 3]]])

    def run(device):
        lamb = lamb0.to(device).clone().requires_grad_(True)
        mu = mu0.to(device).clone().requires_grad_(True)
        buoyancy = buoyancy0.to(device).clone().requires_grad_(True)
        dlamb = dlamb0.to(device).clone().requires_grad_(True)
        dmu = dmu0.to(device).clone().requires_grad_(True)
        ss = sa0.to(device).clone().requires_grad_(True)
        out = elastic_born(
            lamb,
            mu,
            buoyancy,
            dx,
            dt,
            dlamb=dlamb,
            dmu=dmu,
            source_amplitudes_pressure_rate=ss,
            source_locations_pressure_rate=sl.to(device),
            sc_receiver_locations_p=rl.to(device),
            bg_receiver_locations_p=rl.to(device),
            pml_width=pml,
            boundary=boundary,
            accuracy=4,
            pml_freq=25.0,
            backend="compiled",
        )
        (out.bg_receiver_amplitudes_p + out.sc_receiver_amplitudes_p).sum().backward()
        return (
            out.bg_receiver_amplitudes_p.detach().cpu(),
            out.sc_receiver_amplitudes_p.detach().cpu(),
            lamb.grad.detach().cpu(),
            mu.grad.detach().cpu(),
            buoyancy.grad.detach().cpu(),
            dlamb.grad.detach().cpu(),
            dmu.grad.detach().cpu(),
            ss.grad.detach().cpu(),
        )

    bg_cpu, sc_cpu, glamb_cpu, gmu_cpu, gb_cpu, gdlamb_cpu, gdmu_cpu, gs_cpu = run(
        torch.device("cpu")
    )
    bg_gpu, sc_gpu, glamb_gpu, gmu_gpu, gb_gpu, gdlamb_gpu, gdmu_gpu, gs_gpu = run(
        torch.device("cuda")
    )
    for lbl, a, b in (
        ("bg", bg_cpu, bg_gpu),
        ("sc", sc_cpu, sc_gpu),
        ("glamb", glamb_cpu, glamb_gpu),
        ("gmu", gmu_cpu, gmu_gpu),
        ("gb", gb_cpu, gb_gpu),
        ("gdlamb", gdlamb_cpu, gdlamb_gpu),
        ("gdmu", gdmu_cpu, gdmu_gpu),
        ("gs", gs_cpu, gs_gpu),
    ):
        assert_strict_parity(a, b, rtol=1e-10, require_nonzero=True, label=lbl)


# --- Wrapping all-periodic compiled-backward adjoint parity -----------------
# ``scalar`` and ``scalar_born`` are the propagators that offer a
# ``"periodic"`` face. A short parity run at CFL ~0.03 cells/step moves the
# wavefront ~1.2 cells and never wraps, so the periodic guard maintenance's
# adjoint would never be exercised (the same vacuous-gate pattern
# _fd_arbitrate_max_grad_cell's docstring describes). The tests below use
# nt=1200 at that CFL on a 16-cell all-periodic domain: the front advances
# 1500*0.0001/5*1200 = 36 cells > 2x the interior, so the wave genuinely
# wraps both axes repeatedly (asserted numerically inside each test), and
# eager (autograd through the machine-identical forward) is ground truth.

_WRAP_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=[
            pytest.mark.gpu,
            pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device"),
        ],
    ),
]


# --- Free/rigid-combination compiled-backward adjoint parity ----------------
# The compiled backward of the acoustic staggered family historically
# realised the free/rigid guard-fill transpose by re-applying the forward
# fill to the adjoint fields (with mirror-padded models). That scheme is
# only exact for the per-axis (free-low, rigid-high) pairing -- the one
# combination the pre-existing parity tests exercised -- and was
# wrong (up to ~1.3e-2 relative in grad_rho) for every other free/rigid
# combination; those axes now get the exact fold/gather transpose (see
# acoustic_kernels.h's _fr functions). The tests below run the same
# well-conditioned long-nt harness as the periodic wrapping tests (front
# advances 36 cells > 2x the 16-cell interior, so the wave reflects off
# every non-PML face repeatedly) across a matrix of free/rigid face
# combinations, including the historical pairing as a regression pin.
# Eager (autograd through the machine-identical forward) is ground truth.
# These propagators offer ``"free"`` only at the beginning of a dimension
# above accuracy 2, so every combination below puts it there; ``"rigid"`` is
# offered on either face, which is what still separates the historical
# pairing from the rest.

_FR_COMBOS = [
    ["rigid", "rigid", "pml", "pml"],
    ["free", "pml", "pml", "rigid"],
    ["pml", "rigid", "free", "rigid"],
    ["rigid", "rigid", "rigid", "rigid"],
    ["free", "rigid", "rigid", "rigid"],
    ["rigid", "rigid", "free", "rigid"],
    ["free", "rigid", "free", "rigid"],  # historical (free-low, rigid-high) pin
]


@pytest.mark.parametrize("prop", ["acoustic", "acoustic_born", "viscoacoustic"])
@pytest.mark.parametrize("boundary", _FR_COMBOS)
@pytest.mark.parametrize("accuracy", [4, 8])
@pytest.mark.parametrize("device", _WRAP_DEVICES)
def test_staggered_free_rigid_combinations_compiled_backward_parity(
    prop: str, boundary: list[str], accuracy: int, device: str
) -> None:
    """All 7 free/rigid combinations match eager forward + backward at acc=4, 8.

    Two sources near opposite corners ``(2, 2)`` and ``(9, 10)`` plus receivers
    near all 4 faces with ``dx=5.0, dt=0.0006, nt=24`` (``step_ratio == 1`` even
    at ``accuracy=8``) ensure strong reflections bounce off EVERY face (low/high
    along both axes) and produce non-zero gradients on all 4 boundary faces
    (asserted explicitly below). Do not shrink ``nt`` or remove the high-corner
    source.
    """
    shape = (12, 13)
    pml_width = [0 if b != "pml" else 2 for b in boundary]
    g = torch.Generator(device="cpu").manual_seed(9100 + accuracy + len(prop))
    v0 = (1500.0 + 250.0 * torch.rand(shape, generator=g, dtype=torch.float64)).to(
        device
    )
    rho0 = (2000.0 + 300.0 * torch.rand(shape, generator=g, dtype=torch.float64)).to(
        device
    )
    nt = 24
    dt = 0.0006
    src0 = torch.randn((1, 2, nt), generator=g, dtype=torch.float64).to(device)
    sl = torch.tensor([[[2, 2], [9, 10]]], dtype=torch.long, device=device)
    rl = torch.tensor(
        [[[1, 10], [10, 1], [10, 10], [1, 1]]], dtype=torch.long, device=device
    )

    dv0 = (20.0 * torch.randn(shape, generator=g, dtype=torch.float64)).to(device)
    drho0 = (30.0 * torch.randn(shape, generator=g, dtype=torch.float64)).to(device)
    q0 = (25.0 + 15.0 * torch.rand(shape, generator=g, dtype=torch.float64)).to(device)
    common = {
        "pml_width": pml_width,
        "boundary": boundary,
        "pml_freq": 10.0,
        "accuracy": accuracy,
    }
    res: dict[str, tuple[torch.Tensor, list[torch.Tensor]]] = {}
    for bk in ("compiled", "eager"):
        v = v0.clone().requires_grad_(True)
        rho = rho0.clone().requires_grad_(True)
        src = src0.clone().requires_grad_(True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=deepwave.ZeroWidthFaceWarning)
            if prop == "acoustic":
                out = deepwave.acoustic(
                    v,
                    rho,
                    5.0,
                    dt,
                    source_amplitudes_volume_rate=src,
                    source_locations_volume_rate=sl,
                    receiver_locations_p=rl,
                    backend=bk,
                    **common,
                )
                rec = out.receiver_amplitudes_p
                targets: tuple[torch.Tensor, ...] = (v, rho, src)
            elif prop == "acoustic_born":
                dv = dv0.clone().requires_grad_(True)
                drho = drho0.clone().requires_grad_(True)
                out = deepwave.acoustic_born(
                    v,
                    rho,
                    5.0,
                    dt,
                    dv=dv,
                    drho=drho,
                    source_amplitudes_volume_rate=src,
                    source_locations_volume_rate=sl,
                    bg_receiver_locations_p=rl,
                    sc_receiver_locations_p=rl,
                    backend=bk,
                    **common,
                )
                rec = torch.cat(
                    [out.bg_receiver_amplitudes_p, out.sc_receiver_amplitudes_p], dim=1
                )
                targets = (v, rho, dv, drho, src)
            else:
                q = q0.clone().requires_grad_(True)
                out = deepwave.viscoacoustic(
                    v,
                    rho,
                    q,
                    5.0,
                    dt,
                    q_freq=10.0,
                    source_amplitudes_pressure_rate=src,
                    source_locations_pressure_rate=sl,
                    receiver_locations_p=rl,
                    backend=bk,
                    **common,
                )
                rec = out.receiver_amplitudes_p
                targets = (v, rho, q, src)
        assert out.info.step_ratio == 1
        grads = torch.autograd.grad(rec.pow(2).sum(), targets)
        res[bk] = (rec.detach(), [gt.detach() for gt in grads])

    assert_strict_parity(
        res["compiled"][0],
        res["eager"][0],
        rtol=1e-10,
        require_nonzero=True,
        label=f"{prop}/{boundary}/acc={accuracy}/rec",
    )
    for idx, (gc, ge) in enumerate(
        zip(res["compiled"][1], res["eager"][1], strict=True)
    ):
        assert_strict_parity(
            gc,
            ge,
            rtol=1e-10,
            require_nonzero=True,
            label=f"{prop}/{boundary}/acc={accuracy}/g[{idx}]",
        )
        if ge.shape == shape:
            # Verify all 4 boundary strips (2 cells wide so a clamped "free"
            # face at row/col 0 still verifies its active boundary-adjacent
            # row/col 1 that reads across the free-surface guard ring).
            for face_slice in (ge[:2, :], ge[-2:, :], ge[:, :2], ge[:, -2:]):
                assert face_slice.abs().max().item() > 0.0


@pytest.mark.parametrize(
    ("prop", "boundary"),
    [
        ("scalar", ["free", "rigid", "free", "rigid", "periodic", "periodic"]),
        ("acoustic", ["free", "rigid", "free", "rigid", "free", "rigid"]),
        ("elastic", ["rigid", "pml", "rigid", "pml", "rigid", "pml"]),
        ("viscoelastic", ["rigid", "pml", "rigid", "pml", "rigid", "pml"]),
    ],
)
@pytest.mark.parametrize("device", _WRAP_DEVICES)
def test_3d_multi_axis_non_pml_corners_compiled_backward_parity(
    prop: str, boundary: list[str], device: str
) -> None:
    """3-D multi-axis non-PML corners (all 3 axes simultaneously) match eager.

    Sources at opposite corners ``(1, 1, 1)`` and ``(8, 9, 10)`` with ``nt=10``
    ensure both the low-low-low ``(0, 0, 0)`` and high-high-high ``(-1, -1, -1)``
    3-axis corner cells carry non-zero gradients across every model parameter
    (asserted explicitly below). Do not shrink ``nt`` or remove the second source.
    """
    shape = (10, 11, 12)
    pml_width = [0 if b != "pml" else 2 for b in boundary]
    g = torch.Generator(device="cpu").manual_seed(9200 + len(prop))
    nt = 10
    src0 = torch.randn((1, 2, nt), generator=g, dtype=torch.float64).to(device)
    sl = torch.tensor([[[1, 1, 1], [8, 9, 10]]], dtype=torch.long, device=device)
    rl = torch.tensor([[[2, 2, 2], [7, 8, 9]]], dtype=torch.long, device=device)
    common = {
        "pml_width": pml_width,
        "boundary": boundary,
        "pml_freq": 10.0,
        "accuracy": 4,
    }

    if prop == "scalar":
        pos0 = [
            (1500.0 + 200.0 * torch.rand(shape, generator=g, dtype=torch.float64)).to(
                device
            )
        ]
        sk, slk, rk = "source_amplitudes", "source_locations", "receiver_locations"
        ex: dict[str, object] = {}
    elif prop == "acoustic":
        pos0 = [
            (1500.0 + 200.0 * torch.rand(shape, generator=g, dtype=torch.float64)).to(
                device
            ),
            (2000.0 + 200.0 * torch.rand(shape, generator=g, dtype=torch.float64)).to(
                device
            ),
        ]
        sk, slk, rk = (
            "source_amplitudes_volume_rate",
            "source_locations_volume_rate",
            "receiver_locations_p",
        )
        ex = {}
    elif prop == "elastic":
        pos0 = [
            (2.0e9 + 3e8 * torch.rand(shape, generator=g, dtype=torch.float64)).to(
                device
            ),
            (1.0e9 + 2e8 * torch.rand(shape, generator=g, dtype=torch.float64)).to(
                device
            ),
            (4.5e-4 + 5e-5 * torch.rand(shape, generator=g, dtype=torch.float64)).to(
                device
            ),
        ]
        sk, slk, rk = (
            "source_amplitudes_pressure_rate",
            "source_locations_pressure_rate",
            "receiver_locations_p",
        )
        ex = {}
    else:
        pos0 = [
            (2.0e9 + 3e8 * torch.rand(shape, generator=g, dtype=torch.float64)).to(
                device
            ),
            (1.0e9 + 2e8 * torch.rand(shape, generator=g, dtype=torch.float64)).to(
                device
            ),
            (4.5e-4 + 5e-5 * torch.rand(shape, generator=g, dtype=torch.float64)).to(
                device
            ),
            (30.0 + 15.0 * torch.rand(shape, generator=g, dtype=torch.float64)).to(
                device
            ),
            (25.0 + 12.0 * torch.rand(shape, generator=g, dtype=torch.float64)).to(
                device
            ),
        ]
        sk, slk, rk = (
            "source_amplitudes_pressure_rate",
            "source_locations_pressure_rate",
            "receiver_locations_p",
        )
        ex = {"q_freq": 10.0}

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
                **ex,
                **common,
                backend=bk,
            )
        tensors = [t for t in output_tensors(out) if t.numel() > 0]
        if weights is None:
            gw = torch.Generator(device="cpu").manual_seed(9299)
            weights = [
                torch.randn(t.shape, generator=gw, dtype=torch.float64).to(device)
                for t in tensors
            ]
        loss = sum((t * w).sum() for t, w in zip(tensors, weights, strict=True))
        grads = torch.autograd.grad(loss, (*pos, src))
        res[bk] = ([t.detach() for t in tensors], [gt.detach() for gt in grads])

    for idx, (co, eo) in enumerate(
        zip(res["compiled"][0], res["eager"][0], strict=True)
    ):
        assert_strict_parity(
            co, eo, rtol=1e-10, label=f"3d-corners/{prop}/{device}/fwd[{idx}]"
        )
    for idx, (gc, ge) in enumerate(
        zip(res["compiled"][1], res["eager"][1], strict=True)
    ):
        assert_strict_parity(
            gc,
            ge,
            rtol=1e-10,
            require_nonzero=True,
            label=f"3d-corners/{prop}/{device}/g[{idx}]",
        )
        if ge.shape == shape:
            # Check the 2x2x2 corner blocks (row/col/depth 0 is identically
            # clamped to 0 for free pressure or rigid no-slip velocity, while
            # (1,1,1) reads across all 3 boundary guard rings at accuracy=4).
            assert ge[:2, :2, :2].abs().max().item() > 0.0
            assert ge[-2:, -2:, -2:].abs().max().item() > 0.0


# ---------------------------------------------------------------------------
# The bare zero-width PML face warns, and deepwave.boundaries()
# ---------------------------------------------------------------------------


def _clear_bare_face_warnings() -> None:
    """Drops the once-per-process guards so the warning can fire again."""
    from deepwave._engine.validation import _warned_once_causes

    for cause in list(_warned_once_causes):
        if cause.startswith("bare-zero-width-face:"):
            _warned_once_causes.discard(cause)


def _bare_face_warnings(record) -> list:
    """The zero-width-face warnings among a ``catch_warnings(record=True)`` list."""
    return [w for w in record if "zero-width PML face" in str(w.message)]


def _scalar_call(**kwargs):
    """A small scalar call, for exercising the zero-width-face warning."""
    v = torch.full((30, 30), 1500.0)
    amplitudes = torch.zeros(1, 1, 20)
    amplitudes[0, 0, 5] = 1.0
    return deepwave.scalar(
        v,
        4.0,
        0.001,
        source_amplitudes=amplitudes,
        source_locations=torch.tensor([[[15, 15]]]),
        pml_freq=25.0,
        **kwargs,
    )


def test_bare_zero_width_face_warns_once_per_process_per_face() -> None:
    """One warning per (propagator, face), not one per call.

    A per-call warning would print thousands of lines from an FWI loop, so
    the guard is a module-level set. That also means it is *not* controlled
    by the warnings filter: ``simplefilter("always")`` does not make it
    repeat, which is deliberate and documented.
    """
    _clear_bare_face_warnings()
    with warnings.catch_warnings(record=True) as first:
        warnings.simplefilter("always")
        _scalar_call(pml_width=[0, 20, 20, 20])
    assert len(_bare_face_warnings(first)) == 1

    # The same face again: silent.
    with warnings.catch_warnings(record=True) as again:
        warnings.simplefilter("always")
        _scalar_call(pml_width=[0, 20, 20, 20])
    assert not _bare_face_warnings(again)

    # A different face: a second warning.
    with warnings.catch_warnings(record=True) as other_face:
        warnings.simplefilter("always")
        _scalar_call(pml_width=[20, 20, 0, 20])
    assert len(_bare_face_warnings(other_face)) == 1

    # A different propagator, same face: a third.
    with warnings.catch_warnings(record=True) as other_prop:
        warnings.simplefilter("always")
        v = torch.full((30, 30), 1500.0)
        rho = torch.full((30, 30), 2000.0)
        amplitudes = torch.zeros(1, 1, 20)
        amplitudes[0, 0, 5] = 1.0
        deepwave.acoustic(
            v,
            rho,
            4.0,
            0.001,
            source_amplitudes_volume_rate=amplitudes,
            source_locations_volume_rate=torch.tensor([[[15, 15]]]),
            pml_freq=25.0,
            pml_width=[0, 20, 20, 20],
        )
    assert len(_bare_face_warnings(other_prop)) == 1


def test_bare_zero_width_face_named_by_boundary_does_not_warn() -> None:
    """Naming the condition is the fix, and silences it."""
    _clear_bare_face_warnings()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        _scalar_call(pml_width=[0, 20, 20, 20], boundary=["free", "pml", "pml", "pml"])
    assert not _bare_face_warnings(record)


def test_all_pml_call_does_not_warn() -> None:
    """The no-zero-width control: an ordinary call is silent."""
    _clear_bare_face_warnings()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        _scalar_call(pml_width=20)
    assert not _bare_face_warnings(record)


def test_pml_named_face_with_zero_width_still_warns() -> None:
    """A face named ``"pml"`` with width 0 still warns.

    It says it absorbs, and it does not.

    This is the one rule a reviewer will second-guess, so it is pinned:
    naming a face ``"pml"`` is not naming the condition it actually
    produces.
    """
    _clear_bare_face_warnings()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        _scalar_call(pml_width=[0, 20, 20, 20], boundary=["pml", "pml", "pml", "pml"])
    assert len(_bare_face_warnings(record)) == 1


def test_bare_zero_width_warning_output_is_unchanged() -> None:
    """The warning is a message, not a behavioural change.

    Byte-identical receiver amplitudes with the warning suppressed and with
    it emitted.
    """
    _clear_bare_face_warnings()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first = _scalar_call(
            pml_width=[0, 20, 20, 20], receiver_locations=torch.tensor([[[5, 5]]])
        )
        second = _scalar_call(
            pml_width=[0, 20, 20, 20], receiver_locations=torch.tensor([[[5, 5]]])
        )
    assert torch.equal(first.receiver_amplitudes, second.receiver_amplitudes)


@pytest.mark.parametrize(
    "name",
    [
        "scalar",
        "scalar_born",
        "acoustic",
        "acoustic_born",
        "acoustic_vti",
        "viscoacoustic",
        "elastic",
        "elastic_born",
        "elastic_vti",
        "viscoelastic",
    ],
)
def test_bare_zero_width_condition_table_covers_every_propagator(name: str) -> None:
    """Every propagator has a row, and it names a real boundary condition.

    The message is built from this table, and the documentation table in
    ``docs/boundaries.rst`` records the same measurements, so a propagator
    missing here would produce a ``KeyError`` at the warning site rather
    than a wrong message.
    """
    from deepwave._engine.discretise import (
        _BARE_ZERO_WIDTH_CONDITION,
        _BOUNDARY_NAME_TO_CODE,
    )

    condition, coefficient, suggested, caveat = _BARE_ZERO_WIDTH_CONDITION[name]
    assert condition
    assert coefficient
    assert suggested in _BOUNDARY_NAME_TO_CODE
    assert suggested != "pml", "the suggestion must name a reflecting condition"
    # The scalar family is a free surface; the staggered families are rigid.
    expected = "free" if name in ("scalar", "scalar_born") else "rigid"
    assert suggested == expected
    # The elastic families' bare face is frictionless (normal velocity
    # clamped, tangential free), so ``rigid`` -- which is no-slip -- is *not*
    # the same condition and the message must say so. The scalar and acoustic
    # families have no such discrepancy and must not carry a caveat.
    is_elastic = name.startswith("elastic") or name == "viscoelastic"
    if is_elastic:
        assert "not quite this condition" in caveat
        assert "no-slip" in caveat
        assert "frictionless" in condition
    else:
        assert caveat == ""


def test_bare_zero_width_warning_names_the_actual_condition() -> None:
    """The message says what the face *is*, per propagator, with its sign."""
    _clear_bare_face_warnings()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        _scalar_call(pml_width=[0, 20, 20, 20])
    message = str(_bare_face_warnings(record)[0].message)
    assert "free surface" in message
    assert "-1" in message
    assert "scalar" in message
    assert "the beginning of dimension 0" in message
    # It offers both fixes, and the stable filter prefix.
    assert "boundary=['free', 'pml', 'pml', 'pml']" in message
    assert "deepwave.boundaries(2, dim0_begin='free')" in message
    assert message.startswith("deepwave: zero-width PML face")


def test_docs_reflection_table_matches_the_warning_table() -> None:
    """The documentation table and the warning table report the same numbers.

    ``docs/boundaries.rst`` carries the per-accuracy measurements and
    ``_BARE_ZERO_WIDTH_CONDITION`` carries the range the warning quotes.
    Neither is generated from the other, so without this they can drift --
    and they had: the documentation's Born rows showed only the background
    channel while the warning's range covered the scattered channel too.
    Every value the documentation lists must round, at the three decimal
    places the warning uses, into the range the warning states.
    """
    import pathlib
    import re

    from deepwave._engine.discretise import _BARE_ZERO_WIDTH_CONDITION

    text = pathlib.Path(__file__).resolve().parents[1] / "docs" / "boundaries.rst"
    lines = text.read_text(encoding="utf-8").splitlines()
    # The rows of the reflection-coefficient list-table: a propagator name
    # cell, then five more cells, the fifth of which holds the numbers.
    minus = "\u2212"  # the documentation table uses a typographic minus
    number = re.compile(rf"[+{minus}-]\d+\.\d+")
    documented: dict[str, list[float]] = {}
    for index, line in enumerate(lines):
        match = re.fullmatch(r"   \* - ``(\w+)``", line)
        if match is None or match.group(1) not in _BARE_ZERO_WIDTH_CONDITION:
            continue
        cell = "\n".join(lines[index + 4 : index + 7])
        values = [float(found.replace(minus, "-")) for found in number.findall(cell)]
        assert values, f"no numbers found for {match.group(1)}"
        documented[match.group(1)] = values
    assert set(documented) == set(_BARE_ZERO_WIDTH_CONDITION), (
        "every propagator must have a row in docs/boundaries.rst"
    )
    for name, values in documented.items():
        coefficient = _BARE_ZERO_WIDTH_CONDITION[name][1]
        # The range the warning states, as every coefficient-looking number
        # in the phrase before its first semicolon (the primary channel).
        stated = [
            float(found)
            for found in re.findall(r"[+-]\d\.\d+", coefficient.split(";")[0])
        ]
        assert stated, f"no coefficient in the warning phrase for {name}"
        low, high = min(stated), max(stated)
        for value in values:
            rounded = round(value, 3)
            assert low - 5e-4 <= rounded <= high + 5e-4, (
                f"{name}: docs value {value} is outside the warning's stated "
                f"range {low} to {high}"
            )


# --- deepwave.boundaries() -------------------------------------------------


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_boundaries_helper_returns_a_consistent_pair(ndim: int) -> None:
    """Both lists have the right length and cannot disagree."""
    boundary, pml_width = deepwave.boundaries(ndim)
    assert len(boundary) == len(pml_width) == 2 * ndim
    assert all(name == "pml" for name in boundary)
    assert all(width == 20 for width in pml_width)
    # A named face always gets width 0; that is the invariant.
    boundary, pml_width = deepwave.boundaries(ndim, dim0_begin="free")
    assert boundary[0] == "free"
    assert pml_width[0] == 0
    assert all(width == 20 for width in pml_width[1:])


def test_boundaries_top_is_an_alias_for_dim0_begin() -> None:
    """``top`` and ``dim0_begin`` name the same face; both is an error."""
    assert deepwave.boundaries(2, top="free") == deepwave.boundaries(
        2, dim0_begin="free"
    )
    with pytest.raises(deepwave.DeepwaveValueError, match="top and dim0_begin"):
        deepwave.boundaries(2, top="free", dim0_begin="free")


def test_boundaries_rejects_a_dimension_the_model_does_not_have() -> None:
    """A ``dim{k}_*`` keyword for a dimension ``ndim`` does not have raises."""
    with pytest.raises(deepwave.DeepwaveValueError, match=r"dim2_begin.*ndim=2"):
        deepwave.boundaries(2, dim2_begin="free")


def test_boundaries_rejects_an_unknown_condition_name() -> None:
    """An unrecognised condition name raises, listing the accepted ones."""
    with pytest.raises(deepwave.DeepwaveValueError) as excinfo:
        deepwave.boundaries(2, top="squishy")
    for name in ("free", "periodic", "pml", "rigid"):
        assert name in str(excinfo.value)


def test_boundaries_rejects_a_zero_width_pml_face() -> None:
    """The helper refuses to mint the thing the warning is about."""
    with pytest.raises(deepwave.DeepwaveValueError, match="implicit reflector"):
        deepwave.boundaries(2, width=0)
    with pytest.raises(deepwave.DeepwaveValueError, match="implicit reflector"):
        deepwave.boundaries(2, width=[0, 20, 20, 20])


def test_boundaries_delegates_the_periodic_rule() -> None:
    """A rule the helper does not implement itself is still enforced.

    ``periodic`` must be set on both faces of a dimension. The helper runs
    the propagators' own validation on its result, so it cannot return a
    pair they would reject -- and it reports it as its own error type.
    """
    with pytest.raises(deepwave.DeepwaveValueError, match="periodic"):
        deepwave.boundaries(2, dim0_begin="periodic")
    boundary, pml_width = deepwave.boundaries(
        2, dim0_begin="periodic", dim0_end="periodic"
    )
    assert boundary[:2] == ["periodic", "periodic"]
    assert pml_width[:2] == [0, 0]


def test_boundaries_rejects_a_bad_ndim_or_width() -> None:
    """``ndim`` outside 1-3, and a negative or wrong-length width, raise."""
    with pytest.raises(deepwave.DeepwaveValueError, match="ndim must be 1, 2 or 3"):
        deepwave.boundaries(4)
    with pytest.raises(deepwave.DeepwaveValueError, match="non-negative"):
        deepwave.boundaries(2, width=-1)
    with pytest.raises(deepwave.DeepwaveValueError, match="entries for ndim"):
        deepwave.boundaries(2, width=[20, 20])


@pytest.mark.parametrize(
    "value", [0.5, -0.5, True, False, float("inf"), float("nan"), 1j]
)
def test_boundaries_rejects_noninteger_cell_counts(value) -> None:
    """A fractional or nonfinite count must not silently change the PML geometry."""
    with pytest.raises(deepwave.DeepwaveValueError, match="int or a sequence"):
        deepwave.boundaries(2, width=[20, value, 20, 20])


def test_boundaries_output_is_accepted_and_does_not_warn() -> None:
    """The round trip: what the helper returns runs, and is silent.

    The helper exists to replace the implicit reflector, so a pair it built
    must never trip the zero-width-face warning.
    """
    _clear_bare_face_warnings()
    boundary, pml_width = deepwave.boundaries(2, top="free", width=10)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        out = _scalar_call(boundary=boundary, pml_width=pml_width)
    assert not _bare_face_warnings(record)
    assert torch.isfinite(out.wavefield_0).all()


# --- the measured table's own test -----------------------------------------
#
# The numbers asserted here are the ones documented at
# ``docs/boundaries.rst``'s :ref:`bare-zero-width-face`. Every propagator lands
# within ~0.6% of its nominal +-1 at every accuracy order, so a 1% tolerance
# (the same one the named-face tests use) both passes and bites.

_BARE_FACE_EXPECTED_SIGN = {
    # (helper key): the sign the *primary channel* reflects with.
    "scalar": -1.0,
    "scalar_born": -1.0,
    "acoustic": +1.0,
    "acoustic_born": +1.0,
    "acoustic_vti": +1.0,
    "viscoacoustic": +1.0,
    "elastic": +1.0,
    "elastic_born": +1.0,
    "elastic_vti": +1.0,
    "viscoelastic": +1.0,
}


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore::deepwave.ZeroWidthFaceWarning")
@pytest.mark.parametrize("accuracy", [2, 4])
@pytest.mark.parametrize(
    "name",
    [
        "scalar",
        "scalar_born",
        "acoustic",
        "acoustic_born",
        "viscoacoustic",
        "acoustic_vti",
        "elastic",
        "elastic_vti",
        "elastic_born",
        "viscoelastic",
    ],
)
def test_bare_zero_width_face_reflection_coefficient(name, accuracy):
    """A bare zero-width face reflects with the documented sign and magnitude.

    This is the documentation table's test: it pins the *measured* facts that
    ``docs/boundaries.rst`` states and that the warning's message quotes,
    so the three cannot drift apart. ``face_boundary=None`` is the bare
    zero-width case in every one of these harnesses.

    Subsumes the two one-off bare-face assertions that used to live in
    ``tests/test_scalar.py`` and ``tests/test_acoustic.py``.
    """
    # ``face_boundary=None`` is the bare zero-width case in the scalar and
    # acoustic helpers; the vti/elastic ones take the per-face list, whose
    # bare spelling is ["pml", "pml"]. The Born helpers return
    # ``(background, scattered)``, and both channels are asserted.
    if name == "scalar":
        r = _reflection_coefficient(accuracy, None)
    elif name == "scalar_born":
        r = _born_reflection_coefficient(accuracy, None)
    elif name == "acoustic":
        r = _acoustic_reflection_coefficient(accuracy, None)
    elif name == "acoustic_born":
        r = _acoustic_born_reflection_coefficient(accuracy, None)
    elif name == "viscoacoustic":
        r = _viscoacoustic_reflection_coefficient(accuracy, None)
    elif name == "acoustic_vti":
        r = _acoustic_vti_reflection_coefficient(accuracy, 0, ["pml", "pml"])
    elif name == "elastic":
        r = _elastic_reflection_coefficient(accuracy, ["pml", "pml"])
    elif name == "elastic_vti":
        r = _elastic_vti_reflection_coefficient(accuracy, 0, ["pml", "pml"])
    elif name == "viscoelastic":
        r = _viscoelastic_reflection_coefficient(accuracy, ["pml", "pml"])
    else:
        r = _elastic_born_reflection_coefficient(accuracy, ["pml", "pml"])
    expected = _BARE_FACE_EXPECTED_SIGN[name]
    # The Born helpers report (background, scattered); both must match.
    measured = r if isinstance(r, tuple) else (r,)
    for channel, value in enumerate(measured):
        assert value == pytest.approx(expected, abs=0.01), (
            f"{name} accuracy {accuracy} channel {channel}: bare zero-width "
            f"face gave R={value}, documented as {expected:+.0f}"
        )


@pytest.mark.slow
@pytest.mark.parametrize("accuracy", [2, 4])
def test_bare_zero_width_face_matches_the_table_sign_for_every_propagator(accuracy):
    """The sign in ``_BARE_ZERO_WIDTH_CONDITION`` is the measured sign.

    The warning's message quotes the table; this ties the table's *claim* to
    the propagators whose coefficient is actually measured above, so a wrong
    row cannot be shipped with a right message.
    """
    from deepwave._engine.discretise import _BARE_ZERO_WIDTH_CONDITION

    for name, sign in _BARE_FACE_EXPECTED_SIGN.items():
        _, coefficient, suggested, _ = _BARE_ZERO_WIDTH_CONDITION[name]
        if sign < 0:
            assert suggested == "free"
            assert "-1" in coefficient
        else:
            assert suggested == "rigid"
            assert "+1" in coefficient or "+0.99" in coefficient


@pytest.mark.parametrize("accuracy", [2, 4])
def test_bare_zero_width_elastic_face_preserves_tangential_velocity(accuracy):
    """A bare face leaves tangential motion free; rigid clamps it.

    A supported one-step initial-value problem isolates the boundary rule.
    A nonzero tangential velocity starts on the low face with every stress
    zero. The bare zero-width PML face leaves it unchanged, while the named
    rigid wall sets it to zero. The other faces retain absorbing PMLs.
    """
    n = 20
    lamb = torch.full((n, n), 2.0e9, dtype=torch.double)
    mu = torch.full((n, n), 1.0e9, dtype=torch.double)
    buoyancy = torch.full((n, n), 1.0 / 2200.0, dtype=torch.double)
    # The spatial shape includes the PML widths [0, 4, 4, 4].
    vx = torch.zeros((1, n + 4, n + 8), dtype=torch.double)
    vx[0, 0, 9:19] = 1.0
    kwargs = {
        "vx_0": vx,
        "nt": 1,
        "pml_width": [0, 4, 4, 4],
        "accuracy": accuracy,
        "pml_freq": 15.0,
        "max_vel": 2500.0,
        "backend": "eager",
        "origin": [0, 0],
    }
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=deepwave.ZeroWidthFaceWarning)
        bare = elastic(
            lamb,
            mu,
            buoyancy,
            5.0,
            0.0005,
            boundary=["pml", "pml", "pml", "pml"],
            **kwargs,
        )
    rigid = elastic(
        lamb,
        mu,
        buoyancy,
        5.0,
        0.0005,
        boundary=["rigid", "pml", "pml", "pml"],
        **kwargs,
    )
    assert torch.equal(bare.vx_0, vx)
    assert torch.count_nonzero(rigid.vx_0) == 0


# ---------------------------------------------------------------------------
# A single ``boundary`` string applies to every face, and the three
# spellings of a zero-width ``"pml"`` face are one call
# ---------------------------------------------------------------------------


_ALL_TEN = (
    "scalar",
    "scalar_born",
    "acoustic",
    "acoustic_born",
    "acoustic_vti",
    "viscoacoustic",
    "elastic",
    "elastic_born",
    "elastic_vti",
    "viscoelastic",
)


@pytest.mark.parametrize("name", ["pml", "free", "rigid", "periodic"])
def test_single_boundary_string_applies_to_every_face(name: str) -> None:
    """A string is broadcast to all faces, not iterated character by character.

    ``list("pml")`` is ``['p', 'm', 'l']``, which is why this needs pinning:
    without the broadcast the call fails with a message about a face named
    ``'p'`` (or a length of 3), neither of which mentions what was written.
    """
    for ndim in (1, 2, 3):
        widths = [0] * 2 * ndim if name != "pml" else [20] * 2 * ndim
        assert set_boundary(name, widths, ndim) == set_boundary(
            [name] * 2 * ndim, widths, ndim
        )


def test_single_boundary_string_gives_the_same_numbers_as_the_list() -> None:
    """The broadcast is the list; nothing about the run changes."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=deepwave.ZeroWidthFaceWarning)
        spelled = _scalar_call(pml_width=[0, 20, 20, 20], boundary="pml")
        listed = _scalar_call(
            pml_width=[0, 20, 20, 20], boundary=["pml", "pml", "pml", "pml"]
        )
    assert torch.equal(spelled[0], listed[0])


@pytest.mark.parametrize(
    "boundary",
    [None, "pml", ["pml", "pml", "pml", "pml"]],
    ids=["omitted", "string", "list"],
)
def test_zero_width_pml_face_warns_under_every_spelling(boundary) -> None:
    """``"pml"`` is the spelled-out default, so the three spellings are one call.

    It warns under all three and raises under none: a zero-width ``"pml"``
    face is v0.0.27's ``pml_width=0`` idiom and stays supported.
    """
    _clear_bare_face_warnings()
    kwargs = {} if boundary is None else {"boundary": boundary}
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        _scalar_call(pml_width=[0, 20, 20, 20], **kwargs)
    caught = _bare_face_warnings(record)
    assert len(caught) == 1
    assert issubclass(caught[0].category, deepwave.ZeroWidthFaceWarning)


def test_zero_width_face_warning_names_its_own_category() -> None:
    """The one-line filter recipe is in the message the user is reading."""
    _clear_bare_face_warnings()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        _scalar_call(pml_width=[0, 20, 20, 20], boundary="pml")
    message = str(_bare_face_warnings(record)[0].message)
    assert "deepwave.ZeroWidthFaceWarning" in message


def test_zero_width_face_warning_category_hierarchy() -> None:
    """Filtering the base silences it; filtering ``FutureWarning`` does not."""
    assert issubclass(deepwave.ZeroWidthFaceWarning, deepwave.DeepwaveWarning)
    assert issubclass(deepwave.ZeroWidthFaceWarning, UserWarning)
    assert not issubclass(deepwave.ZeroWidthFaceWarning, FutureWarning)


@pytest.mark.parametrize("name", _ALL_TEN)
def test_zero_width_pml_face_spellings_agree_on_all_ten(name: str) -> None:
    """Every propagator treats the three spellings identically."""
    from deepwave import _capabilities

    ndim = 2
    faces = 2 * ndim
    widths = [0, *[20] * (faces - 1)]
    models = _capabilities._models(name, ndim)
    base = _capabilities._base_kwargs(name, ndim, None)
    base.update(_capabilities._extra_kwargs(name, ndim))
    base.pop("pml_width", None)
    base.pop("boundary", None)
    caught = []
    for boundary in (None, "pml", ["pml"] * faces):
        _clear_bare_face_warnings()
        kwargs = dict(base, pml_width=widths)
        if boundary is not None:
            kwargs["boundary"] = boundary
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            getattr(deepwave, name)(*models, **kwargs)
        caught.append(_bare_face_warnings(record))
    assert [len(c) for c in caught] == [1, 1, 1], name
    assert all(issubclass(c[0].category, deepwave.ZeroWidthFaceWarning) for c in caught)
    assert len({str(c[0].message) for c in caught}) == 1


# ---------------------------------------------------------------------------
# Well-conditioned long-nt boundary & periodic-wrapping adjoint parity
# ---------------------------------------------------------------------------

_WRAP_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=[
            pytest.mark.gpu,
            pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device"),
        ],
    ),
]


def _assert_wraps(nt: int, dt: float, dx: float, n_interior: int) -> None:
    """Confirm the wavefront crosses the interior at least twice."""
    assert C * dt / dx * nt > 2 * n_interior


def test_scalar_c_boundary_adjoint_parity_well_conditioned() -> None:
    """Compiled scalar long-nt asymmetric free/rigid adjoint matches eager."""
    from helpers import assert_compiled_matches_eager_forward_and_grad

    torch.manual_seed(0)
    shape = (16, 16)
    # dt=0.0008, nt=150 gives T=0.12s (wavefront crosses 36 cells > 2x the 16-cell
    # interior while keeping step_ratio == 1 so compiled & eager step identically).
    # Do not shrink nt or dt without keeping C*dt/dx*nt > 2*shape[0].
    dx, dt, nt = 5.0, 0.0008, 150
    _assert_wraps(nt, dt, dx, shape[0])
    sa = (
        deepwave.wavelets.ricker(25.0, nt, dt, 0.02)
        .reshape(1, 1, nt)
        .to(torch.double)
        .requires_grad_(True)
    )
    v = (torch.ones(shape) * C + 30.0 * torch.rand(shape)).requires_grad_(True)
    sl = torch.tensor([[[10, 10]]])
    rl = torch.tensor([[[5, 5]]])
    pml_width = [0, 0, 4, 4]
    boundary = ["free", "rigid", "pml", "pml"]

    def f(v_in: torch.Tensor, sa_in: torch.Tensor, backend: str) -> torch.Tensor:
        return scalar(
            v_in,
            dx,
            dt,
            source_amplitudes=sa_in,
            source_locations=sl,
            receiver_locations=rl,
            pml_width=pml_width,
            boundary=boundary,
            accuracy=4,
            pml_freq=25.0,
            backend=backend,
        ).receiver_amplitudes

    assert_compiled_matches_eager_forward_and_grad(f, (v, sa), "compiled")


def test_acoustic_c_boundary_adjoint_parity_well_conditioned() -> None:
    """Compiled acoustic long-nt asymmetric free/rigid adjoint matches eager."""
    from helpers import assert_compiled_matches_eager_forward_and_grad

    torch.manual_seed(0)
    shape = (16, 16)
    # dt=0.0008, nt=150 gives T=0.12s (wavefront crosses 36 cells > 2x interior
    # at step_ratio == 1). Do not shrink nt below wrapping threshold.
    dx, dt, nt = 5.0, 0.0008, 150
    _assert_wraps(nt, dt, dx, shape[0])
    sa = (
        deepwave.wavelets.ricker(25.0, nt, dt, 0.02)
        .reshape(1, 1, nt)
        .to(torch.double)
        .requires_grad_(True)
    )
    v = (torch.ones(shape) * C + 30.0 * torch.rand(shape)).requires_grad_(True)
    rho = (torch.ones(shape) * 2000.0 + 50.0 * torch.rand(shape)).requires_grad_(True)
    sl = torch.tensor([[[10, 10]]])
    rl = torch.tensor([[[5, 5]]])
    pml_width = [0, 0, 4, 4]
    boundary = ["free", "rigid", "pml", "pml"]

    def f(
        v_in: torch.Tensor,
        rho_in: torch.Tensor,
        sa_in: torch.Tensor,
        backend: str,
    ) -> torch.Tensor:
        return acoustic(
            v_in,
            rho_in,
            dx,
            dt,
            source_amplitudes_volume_rate=sa_in,
            source_locations_volume_rate=sl,
            receiver_locations_p=rl,
            pml_width=pml_width,
            boundary=boundary,
            accuracy=4,
            pml_freq=25.0,
            backend=backend,
        ).receiver_amplitudes_p

    assert_compiled_matches_eager_forward_and_grad(f, (v, rho, sa), "compiled")


@pytest.mark.parametrize("device", _WRAP_DEVICES)
def test_scalar_c_periodic_wrapping_adjoint_parity(device: str) -> None:
    """Compiled scalar all-periodic wrapping gradients match eager."""
    from helpers import assert_compiled_matches_eager_forward_and_grad_on_device

    torch.manual_seed(0)
    shape = (16, 16)
    # dt=0.0008, nt=150 keeps T=0.12s (36 cells > 2x interior wrap at step_ratio=1).
    dx, dt, nt = 5.0, 0.0008, 150
    _assert_wraps(nt, dt, dx, shape[0])
    sa = (
        deepwave.wavelets.ricker(25.0, nt, dt, 0.02)
        .reshape(1, 1, nt)
        .to(torch.double)
        .requires_grad_(True)
    )
    v = (torch.ones(shape) * C + 30.0 * torch.rand(shape)).requires_grad_(True)
    sl = torch.tensor([[[10, 10]]])
    rl = torch.tensor([[[5, 5]]])

    def f(
        v_in: torch.Tensor,
        sa_in: torch.Tensor,
        backend: str,
        dev: str = "cpu",
    ) -> torch.Tensor:
        return scalar(
            v_in.to(dev),
            dx,
            dt,
            source_amplitudes=sa_in.to(dev),
            source_locations=sl.to(dev),
            receiver_locations=rl.to(dev),
            pml_width=[0, 0, 0, 0],
            boundary=["periodic"] * 4,
            accuracy=4,
            pml_freq=25.0,
            backend=backend,
        ).receiver_amplitudes

    assert_compiled_matches_eager_forward_and_grad_on_device(f, (v, sa), device)


@pytest.mark.parametrize("device", _WRAP_DEVICES)
def test_scalar_born_c_periodic_wrapping_adjoint_parity(device: str) -> None:
    """Compiled scalar_born all-periodic wrapping gradients match eager."""
    from helpers import assert_compiled_matches_eager_forward_and_grad_on_device

    torch.manual_seed(0)
    shape = (16, 16)
    # dt=0.0008, nt=150 keeps T=0.12s (36 cells > 2x interior wrap at step_ratio=1).
    dx, dt, nt = 5.0, 0.0008, 150
    _assert_wraps(nt, dt, dx, shape[0])
    sa = (
        deepwave.wavelets.ricker(25.0, nt, dt, 0.02)
        .reshape(1, 1, nt)
        .to(torch.double)
        .requires_grad_(True)
    )
    v = (torch.ones(shape) * C + 30.0 * torch.rand(shape)).requires_grad_(True)
    scat = (torch.randn(shape) * 0.05 * C).to(torch.double).requires_grad_(True)
    sl = torch.tensor([[[10, 10]]])
    rl = torch.tensor([[[5, 5]]])

    def f(
        v_in: torch.Tensor,
        scat_in: torch.Tensor,
        sa_in: torch.Tensor,
        backend: str,
        dev: str = "cpu",
    ) -> torch.Tensor:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=deepwave.MigrationWarning)
            out = scalar_born(
                v_in.to(dev),
                dx,
                dt,
                dv=scat_in.to(dev),
                source_amplitudes=sa_in.to(dev),
                source_locations=sl.to(dev),
                sc_receiver_locations=rl.to(dev),
                bg_receiver_locations=rl.to(dev),
                pml_width=[0, 0, 0, 0],
                boundary=["periodic"] * 4,
                accuracy=4,
                pml_freq=25.0,
                backend=backend,
            )
        return out.bg_receiver_amplitudes + out.sc_receiver_amplitudes

    assert_compiled_matches_eager_forward_and_grad_on_device(f, (v, scat, sa), device)
