Boundary conditions
===================

Every finite simulation has edges, and what happens at those edges matters: you
usually want most edges to absorb outgoing waves (as if the model continued
forever), but sometimes you want an edge to reflect (for example, a free
surface at the top of an Earth model). This page explains how Deepwave treats
the edges of the model and how to control them. Getting this wrong is a common,
silent source of confusion (unexpected reflections, or a missing surface
multiple), so it is worth understanding.

Absorbing edges: the PML
------------------------

By default each edge of the model is surrounded by a Perfectly Matched Layer
(PML), an absorbing region that strongly attenuates waves entering it so they do
not reflect back into the simulation. Every propagator uses the same family of
absorbing boundary: a convolutional, complex-frequency-shifted PML (CFS-C-PML).
The complex-frequency-shift ("alpha") term is what makes this a *CFS* PML rather
than a plain PML. It is designed to give good absorption of
near-grazing-incidence waves and of evanescent waves, and to avoid the long-time,
low-frequency drift that a plain (non-shifted) PML can suffer. Concretely, the
scalar propagator uses the CFS-C-PML of `Pasalic and McGarry (2010)
<https://doi.org/10.1190/1.3513453>`_; the acoustic and elastic propagators use
the CFS-C-PML of `Komatitsch and Martin (2007)
<https://doi.org/10.1190/1.2757586>`_.

The width of the PML on each edge is controlled by ``pml_width``. You can give a
single number (used for every edge) or a list with one value per face, in the
order

* beginning of the first (slowest) dimension,
* end of the first dimension,
* beginning of the second dimension,
* end of the second dimension,
* ... and so on for higher dimensions.

Typical widths are 10 to 20 cells; wider PMLs absorb better (and cost more).
The wavespeed used inside the PML is obtained by replicating the values on the
edge of the model.

.. note::

   **Each absorbing face uses its own physical width.** For polynomial order
   :math:`N`, the damping amplitude is
   :math:`\sigma_0=-(N+1)v_{\max}\log(R)/(2L)`, where :math:`L` is that
   face's cell width times its axis's grid spacing and :math:`R=0.001` is the
   continuous normal-incidence design target. Widening another face does not
   weaken this face's damping. This follows the local-width normalisation in
   the authors' `SEISMIC_CPML implementation
   <https://github.com/geodynamics/seismic_cpml/blob/master/seismic_CPML_2D_pressure_second_order.f90>`_.

   The design target is **not a bound on measured discrete reflection**.
   Frequency, angle, material contrasts and grid resolution matter; a very
   thin layer can reflect strongly despite the same continuous target.
   Check absorption for your configuration. Versions through v0.0.27 used
   the globally longest physical width, so unequal face widths or unequal
   grid spacing can give different results after this correction.

.. _pml-freq:

Choosing ``pml_freq``
---------------------

``pml_freq`` sets the CFS (complex frequency shift) of the PML: the frequency
shift is :math:`\alpha = \pi\,f_\text{pml}`, tapering from that value at the
inner edge of the layer to zero at the outer edge. The layer absorbs best
around this frequency, so it should be the dominant frequency of your source.

**You do not have to pass it.** If you leave ``pml_freq`` unset, Deepwave
infers it from the peak of the source amplitudes' energy spectrum -- for a
Ricker wavelet, the wavelet's own centre frequency. Spectra from all shots and
all sources are combined as a sum of squared magnitudes, so the answer does not
depend on the sources' relative delays or polarities, and zero-padding a
wavelet in time does not change it. Channels in different units (a pressure and
a body force, say) are each normalised before being combined, so no channel
dominates merely by having larger numbers. The result is rounded to three
significant figures, so trimming or extending a record does not quietly move
it. A simulation with **no sources at all** (an initial-wavefield-only run) has
nothing to infer from and uses :math:`0.5/dt/5`, a fifth of the Nyquist
frequency. Either way, the value actually used is reported as
``out.info.pml_freq``.

.. warning::

   **Pin** ``pml_freq`` **explicitly for anything you publish, and for any
   inversion.** Inference makes the absorbing boundary a function of the
   wavelet, so changing the wavelet -- a different source estimate, a
   band-limited FWI stage, a filtered field record -- also changes the
   boundary, and with it the last few digits of every trace. Passing
   ``pml_freq=<your dominant frequency>`` (or feeding back the
   ``out.info.pml_freq`` of a reference run) makes the boundary a fixed
   property of the experiment. It is also required when pairing
   :func:`deepwave.wavefields.record_boundary` with
   :func:`deepwave.wavefields.reinject_boundary`; this keeps the absorbing
   boundary configuration consistent across the recording and replay runs.

.. note::

   Deepwave 0.0.27 and earlier used a fixed ``pml_freq`` of ``25.0`` whenever
   the argument was omitted -- a seismic value, and wrong by five orders of
   magnitude for, say, ultrasound. The inference reproduces it exactly for the
   classic 25 Hz seismic call, which therefore says nothing. Wherever the
   inferred value is anything other than exactly ``25.0`` Deepwave warns once,
   naming the resolved value and how it was inferred;
   ``pml_freq=25.0`` restores the old behaviour exactly. That warning is a
   migration aid and is removed in 0.4.0.

**Is a lower** ``pml_freq`` **better?** Sometimes, and not reliably. A smaller
:math:`\alpha` is closer to a classic (unshifted) PML; the frequency shift is
what a CFS-PML adds to handle evanescent and grazing energy and to keep the
layer well behaved at late times, so driving it towards zero trades one kind
of error for another. Measurements across scalar and elastic propagators, 2-D
and 3-D, PML widths 10/20/40, normal and grazing incidence found
``pml_freq`` = a quarter to a half of the peak frequency better than the peak
itself for 2-D scalar (by up to 2x in reflection error), essentially neutral
in 3-D, and *worse* for some elastic cases -- while ``pml_freq = 0`` (no
frequency shift at all) left 2-10x more energy in a scalar model at late
times than any small non-zero choice. There is no fraction that wins
everywhere, so Deepwave infers the peak itself, which is also the value
``check_points_per_wavelength`` wants. (It is *not* used for
viscoacoustic ``q_freq``, which you must give: the frequency at
which you specified ``Q`` is a property of your medium, not of the boundary.)
If boundary reflections dominate your error budget in a 2-D scalar
simulation, it is worth trying
``pml_freq`` at half your dominant frequency -- and measuring.

.. _bare-zero-width-face:

Reflecting edges
----------------

To make an edge reflective instead of absorbing, set its ``pml_width`` to zero
(or use :func:`deepwave.boundaries`, signature
``boundaries(ndim, *, default="pml", width=20, top=None, dim0_begin=None, dim0_end=None, ...)``,
which returns matching ``(boundary, pml_width)`` lists). For example, in 2D, to
make the beginning of the first dimension (the top, in a typical depth-oriented
model) reflective while keeping the other three edges absorbing::

    boundary, pml_width = deepwave.boundaries(2, width=20, top="free")
    # boundary == ["free", "pml", "pml", "pml"], pml_width == [0, 20, 20, 20]

What that edge does mechanically is determined entirely by the discrete update,
and is most precisely stated in terms of *which quantity is held to zero just
outside the model* and *how the evolved field reflects*. The two propagators
behave differently because they discretise the wavefield differently.

**Scalar.** The scalar propagator evolves a single field :math:`u` that obeys
:math:`\nabla^2 u - c^{-2}\ddot u = f`; :math:`u` is whatever quantity you choose
to model with that equation (often, but not necessarily, pressure). At a
zero-PML edge the exterior values of :math:`u` itself are held to zero, which
imposes :math:`u = 0` on the boundary — a Dirichlet (nodal) condition. The
evolved field therefore reflects with **inverted** polarity, reflection
coefficient :math:`R_u = -1`, and is *odd* (antisymmetric) about a mirror plane
**one cell** outside the model edge (exactly, for ``accuracy=2``).

Whether you call this a "free" or a "rigid" surface is *not* an intrinsic
property of the propagator — it depends on what :math:`u` represents, because
"free" and "rigid" are statements about a mechanical surface, while :math:`u=0`
is a statement about the field:

* If :math:`u` is **pressure**, then :math:`u=0` is the pressure-release
  condition — a **free surface** (e.g. the sea surface). Pressure has a node
  there.
* If :math:`u` is a **displacement** (or particle velocity), then :math:`u=0` is
  the clamped condition — a **rigid** surface. Displacement has a node there.

Both are the *same* numerics (:math:`u=0`, :math:`R_u=-1`); the label flips
because pressure is proportional to the spatial gradient of displacement, so
where one has a node the other has an antinode. The intrinsic, unambiguous facts
are: :math:`u=0` on the boundary, :math:`R_u=-1`, odd image one cell out. The
"free surface" name used elsewhere in Deepwave assumes the pressure
interpretation.

**Acoustic.** The acoustic propagator evolves pressure :math:`p` *and* the
particle-velocity components on a staggered grid, so the outermost grid point
just outside the model edge is a normal-*velocity* node (half a cell beyond the
last pressure node). A zero-PML edge holds that velocity to zero. Zero normal
velocity is an unambiguous **rigid** wall (no flow through it) — this does *not*
depend on interpretation, because particle velocity is a named physical
quantity. Consequently pressure reflects with **preserved** polarity,
:math:`R_p = +1`, and is *even* (symmetric) about a mirror plane **half a cell**
outside the edge; the normal velocity is odd (:math:`R_v=-1`) with a node on that
plane.

So the scalar and acoustic zero-PML edges differ in both the *sign* of the
reflection and the *position* of the effective mirror plane (one cell out vs.
half a cell out). This matters when interpolating sources and receivers near such
an edge (see below).

Per-propagator reflection coefficients
--------------------------------------

The condition a bare zero-``pml_width`` face produces, measured on every
propagator. **Prefer naming the condition** with ``boundary`` (or
:func:`deepwave.boundaries`) when a supported named face represents it: the
call then states the physics and uses its exact image. The elastic family's
bare frictionless wall has no named equivalent. Deepwave emits a one-time
:class:`deepwave.ZeroWidthFaceWarning` for a bare face.

.. _zero-width-pml-face-spellings:

**A zero-width** ``"pml"`` **face is the same call however it is spelled.**
``"pml"`` is the spelled-out default, so these three are one call, and all
three warn::

    pml_width=[0, 20, 20, 20]                                  # boundary omitted
    pml_width=[0, 20, 20, 20], boundary="pml"                   # one string, every face
    pml_width=[0, 20, 20, 20], boundary=["pml"] * 4             # per face

Naming a face ``"pml"`` says it absorbs, and a zero-width face does not, so
saying it explicitly cannot make the warning go away. It never raises: a
zero-width ``"pml"`` face is Deepwave 0.0.27's ``pml_width=0`` idiom and
stays fully supported on all ten propagators. What the face *is*:
**exact Dirichlet** (the field held to zero on the boundary) on the scalar
family, and a **frictionless (roller) wall** on the elastic family -- clamped
normal velocity, free tangential velocity, which is *not* the same condition
as ``boundary="rigid"`` (see the warning below).

To silence the warning, either name the condition you meant -- the point of
the warning; see the *Condition* column in the table below (exact on the scalar
family, or with the roller-wall caveat below on the elastic family) --
or filter the category::

    warnings.filterwarnings(
        "ignore", category=deepwave.ZeroWidthFaceWarning
    )

.. list-table::
   :header-rows: 1
   :widths: 18 10 16 20 22 14

   * - Propagator
     - Grid
     - Channel measured
     - Condition
     - R (accuracy 2 / 4 / 6 / 8)
     - Surface
   * - ``scalar``
     - regular
     - wavefield
     - free surface
     - −1.0043 / −1.0001 / −1.0001 / −1.0001
     - 1 cell out
   * - ``scalar_born``
     - regular
     - wavefield (bg, sc)
     - free surface
     - bg −1.0043 / −1.0001 / −1.0001 / −1.0001;
       sc −0.9998 / −1.0000 / −1.0000 / −1.0000
     - 1 cell out
   * - ``acoustic``
     - staggered
     - pressure ``p``
     - rigid for pressure
     - +0.9999 / +1.0000 / +1.0000 / +1.0000
     - ½ cell out
   * - ``acoustic_born``
     - staggered
     - pressure ``p`` (bg, sc)
     - rigid for pressure
     - bg +0.9999 / +1.0000 / +1.0000 / +1.0000;
       sc +1.0058 / +1.0002 / +1.0002 / +1.0002
     - ½ cell out
   * - ``acoustic_vti``
     - staggered
     - ``sigma_v``, ``sigma_h``
     - rigid for pressure
     - +0.9999 / +1.0000 / +1.0000 / +1.0000
     - ½ cell out
   * - ``viscoacoustic``
     - staggered
     - pressure ``p``
     - rigid for pressure
     - +0.9984 / +0.9985 / +0.9985 / +0.9985
     - ½ cell out
   * - ``elastic``
     - staggered
     - ``sigma_AA``
     - frictionless rigid
     - +0.9999 / +1.0001 / +1.0001 / +1.0001
     - ½ cell out
   * - ``elastic_born``
     - staggered
     - ``sigma_AA`` (bg, sc)
     - frictionless rigid
     - bg +1.0000 / +1.0000 / +1.0000 / +1.0000;
       sc +1.0026 / +1.0001 / +1.0001 / +1.0001
     - ½ cell out
   * - ``elastic_vti``
     - staggered
     - ``sigma_AA``
     - frictionless rigid
     - +0.9999 / +1.0001 / +1.0001 / +1.0001
     - ½ cell out
   * - ``viscoelastic``
     - staggered
     - ``sigma_AA``
     - frictionless rigid
     - +0.998 / +0.998 / +0.998 / +0.998 (attenuated by Q)
     - ½ cell out

Every number is measured, at normal incidence on a flat face in a homogeneous
medium, in a model whose only reflector is the face under test, with the
incident and reflected pulses separated in time at a receiver placed so that
no other arrival overlaps them; ``tests/test_boundary.py``'s
reflection-coefficient tests measure the same quantity the same way. The
viscoacoustic family's ~0.1% deficit is Q attenuation over the reflected
path, not boundary error. The Born propagators are measured on both of their
channels, and the ~0.3–0.6% excursions on the scattered channel at accuracy 2
are grid dispersion at the lowest order, not boundary error: an explicit
``free``/``rigid`` face on the same geometry drifts by the same amount.

The warning Deepwave emits for a bare zero-width face quotes these same
measurements, rounded to three decimal places, as a range per propagator.
The two are **not** generated from one another, so they must be kept in sync
by hand: if you change a row here, re-measure and change
``_BARE_ZERO_WIDTH_CONDITION`` in ``deepwave/_engine/discretise.py`` as well.
``tests/test_boundary.py::test_docs_reflection_table_matches_the_warning_table``
compares them, so the two cannot drift silently.

**Why the table splits the way it does.** There is no distinct boundary code
for a bare zero-width face: it is internally a ``pml`` face, and a ``pml``
face is never visited by any guard-ring fill, so its guard cells keep their
initial value of **zero** for the whole run. Whether that reads as "free" or
"rigid" depends only on which field the guard ring holds. Zeroing the
wavefield (the regular-grid, scalar family) is a Dirichlet/free surface.
Zeroing the *velocity* outside the pressure nodes (the staggered families) is
a Neumann/rigid surface for pressure. That one sentence makes the whole table
predictable instead of a list of coincidences.

.. warning::

   **The elastic families' bare face is frictionless, and is not the same
   thing as** ``boundary="rigid"``. Outside the last normal-stress row sit
   *both* the normal velocity and the shear stress, and both stay zero
   forever. That is simultaneously a clamped normal velocity and a
   traction-free tangential direction — a **roller wall**. Measured on the
   velocity components: R = −1 on the normal velocity (clamped, as for
   ``rigid``) but R = **+1** on the tangential velocity (free, the *opposite*
   sign to ``rigid``, which is genuinely no-slip). If you want a clamped
   wall, ask for ``boundary="rigid"``; there is no named condition for the
   frictionless one.

**A bare zero-width face is only an approximate reflector above accuracy 2.**
The guard ring is never refilled with the exact odd/even image, so at accuracy
2 — where the stencil reaches only the nearest exterior cell — it *is* the
exact image and the two paths are bit-identical, while at higher orders the
deeper exterior cells the stencil reaches are also left at zero. The resulting
spurious reflection is a few percent of the reflected amplitude and does not
decrease with accuracy order (up to ~5% / ~7% / ~7% at accuracy 4 / 6 / 8 on
the geometry of
``test_free_removes_high_order_spurious_reflection``; smaller on a
finer grid). **The peak amplitude is nonetheless ≈ ∓1 at every order** — the
table above — so the error is in waveform *shape*, not in the polarity or the
magnitude of the reflection. Naming the face with ``boundary`` removes it.

First-class boundary faces
--------------------------

In addition to the implicit zero-``pml_width`` reflector above, the scalar
propagator accepts an explicit ``boundary`` argument that selects a boundary
*type* per face. It fills the exterior with the **exact** image of the interior
at every accuracy order (not just accuracy 2). ``boundary`` is either ``None``
(the default: every face is absorbing/PML, bit-identical to previous behaviour)
or a single string applying to every face, or a list of ``2 * ndim``
strings, in the same face order as ``pml_width``. A single string is
broadcast, not iterated: ``boundary="free"`` means ``"free"`` on every face,
not one character per face. The entries are:

* ``"pml"`` — absorbing, using ``pml_width`` for that face as usual;
* ``"free"`` — a pressure-release (free) surface: the field is held to zero on
  the boundary and reflects with **inverted** polarity, :math:`R=-1`;
* ``"rigid"`` — a rigid wall: the field reflects with **preserved** polarity,
  :math:`R=+1`;
* ``"periodic"`` — the face wraps around to the opposite face (no reflection;
  energy that leaves one side re-enters the other travelling in the same
  direction).

A ``"free"``, ``"rigid"``, or ``"periodic"`` face requires ``pml_width`` to be
zero on that face (validated, with a clear error otherwise), and ``"periodic"``
must be set on **both** faces of a dimension. Example (2-D, free surface on the
beginning of the second dimension, absorbing elsewhere)::

    out = deepwave.scalar(
        v, grid_spacing, dt,
        source_amplitudes=source, source_locations=source_locations,
        pml_width=[20, 20, 0, 20],
        boundary=["pml", "pml", "free", "pml"],
    )

Unlike a bare zero-``pml_width`` face — which leaves deeper exterior guard
cells at zero and introduces a few-percent spurious reflection above
``accuracy=2`` — an explicit ``"free"`` or ``"rigid"`` face refills the whole
guard ring with the exact odd/even image every step, matching the analytic
reflection coefficient (:math:`R=\mp 1`) across all accuracy orders. Measured
spurious reflection removed (fraction of the main reflection on a scalar free
surface): 0% at ``accuracy=2`` (where the two paths coincide bit-for-bit),
~5% at ``accuracy=4``, ~7% at ``accuracy=6``, and ~7% at ``accuracy=8``.

The flat-face ``boundary=`` argument is available on every propagator; see
`boundary= across propagators`_ below for the per-propagator backend and
test status. Not every propagator accepts every face type, and for one of
them it depends on which face of the axis and on ``accuracy``:
:ref:`boundary-faces-accepted` is the full list, and a face that is not
accepted raises rather than running. See the appendix
(:ref:`boundaries-appendix`) for the exact per-field image formulas, the
adjoint implementation, and the full list of checks.

Placing sources and receivers near a reflecting edge
----------------------------------------------------

A source or receiver given at a non-integer (floating point) location is spread
onto / gathered from the grid with a windowed-sinc (Hicks) interpolation
stencil. That stencil is ``2 * location_interpolation_halfwidth`` cells wide
(eight by default), so a point fewer than
``location_interpolation_halfwidth - 1`` cells from an edge has part of it
outside the model. Near a reflecting edge the exterior part has to be folded
back into the model by the method of images:

* a **free surface** (the scalar reflecting edge) folds with a sign flip;
* a **rigid surface** (the acoustic pressure reflecting edge) folds without a
  sign flip.

``scalar`` and ``scalar_born`` do this for you. Their source and receiver
points live on the regular grid, and the mirror plane of their ``"free"`` and
``"rigid"`` faces is exactly the one :class:`deepwave.Hicks` images about, so
a plain float location next to such a face is folded automatically::

    out = deepwave.scalar(
        v, dx, dt,
        source_amplitudes=source,
        source_locations=torch.tensor([[[1.5, 30.0]]]),   # 1.5 cells down
        boundary=["free", "pml", "pml", "pml"],
        pml_width=[0, 20, 20, 20],
    )

which gives exactly (bit for bit) what building the interpolator yourself
gives (``free_surfaces`` has length ``2 * ndim`` in the same face order as
``pml_width``: ``[dim0_begin, dim0_end, dim1_begin, dim1_end, ...]``)::

    from deepwave import Hicks
    hicks = Hicks(locations, free_surfaces=[True, False, False, False],
                  model_shape=model.shape, dtype=model.dtype)
    # feed hicks.get_locations() / hicks.source(amplitudes) to the propagator,
    # with pml_width=0 on that same face.

Everywhere else the fold is **not** applied, and a float location whose
stencil would cross the face raises
:exc:`deepwave.DeepwaveNotImplementedError` naming what to do instead, rather
than quietly interpolating against the wrong image. That covers the eight
staggered-grid propagators, whose source and receiver components sit on
staggered nodes where the image is component dependent (Robertsson, 1996);
the ``"periodic"`` faces, which have no image at all; and any call that
propagates an extracted sub-region (``survey_pad``, ``origin``, or an initial
wavefield that sets the extents), where the face is not at the edge of the
model the coordinates are measured against. The two ways round it are to give
such a point an integer (on-node) coordinate in that dimension, which takes
the exact path and needs no stencil, or to keep off-node coordinates at least
``location_interpolation_halfwidth - 1`` cells from the face.

Building the interpolator yourself with the right reflection type and location
reproduces the field of a true point source in the half space to machine
precision (validated against the propagators in the test suite). Using the
wrong type or location injects a slightly mispositioned, wrong-polarity image
and degrades near-surface amplitudes.

An **absorbing** (``"pml"``) face has no image either: the model is padded
with the absorbing layer, but interpolation happens in the coordinates of the
unpadded model, so a stencil that leaves it is out of bounds. The message
reports the coordinate you passed, its grid cell, and the cell the stencil
reaches.

Free surface in the elastic propagator
--------------------------------------

This is the way to put a free surface on an elastic model:
``boundary="free"`` is not accepted by the elastic family or by
``acoustic_vti`` (see :ref:`boundary-faces-accepted`).

The elastic propagator models a true free surface using the "improved vacuum"
method of Zeng et al. (2012). You represent the vacuum above the surface
directly in the model, by setting the stiffness (``mu``, and ``lamb``) of the
cells above the surface to zero. Deepwave's elastic parameter preparation
harmonically averages ``mu`` so that these zero-stiffness cells impose the free
condition at the surface. Combine this with ``pml_width=0`` on that face so the
surface is not absorbing. The ``example_elastic_complex_freesurface`` example
demonstrates this, including a non-flat (topographic) free surface.

The vacuum free-surface method is accurate for typical configurations but
becomes less accurate at steep angles of incidence and where there is a strong
material contrast immediately below the surface. Keep this in mind when
interpreting surface waves and near-surface multiples.

.. note::

   **A bare zero-``pml_width`` elastic edge is not a free surface.** If you
   set ``pml_width=0`` on an elastic face *without* a vacuum layer, the
   truncation leaves both the exterior normal velocity and the exterior shear
   stress at zero, which clamps the normal velocity (it reflects with
   inverted polarity, and the normal stress with :math:`R=+1`) while leaving
   the tangential direction traction-free. That is a **frictionless** rigid
   wall, not a clamped one, and not a stress-free surface either — see
   :ref:`bare-zero-width-face` for the measurements, including the tangential
   velocity, which distinguishes it from ``boundary="rigid"``. A genuine
   elastic free surface requires the vacuum layer described above. (The
   scalar propagator's bare zero-PML edge, by contrast, *is* a free surface.)

.. _vacuum-sentinel:

.. warning::

   **Do not compute** ``buoyancy`` **as** ``1/density`` **for a vacuum.** A
   vacuum cell is one whose ``buoyancy`` is **zero**. That is a *sentinel*, not
   an arithmetic value: literally ``1/density`` would be infinite for a vacuum,
   and a literal infinity is treated as an ordinary, very light cell rather
   than as vacuum. Dividing by a zero density therefore produces a model that
   looks plausible and is not a free surface.

.. note::

   **Vacuum convention, and how to build one.** A vacuum cell is one whose
   ``buoyancy`` is zero; it is treated internally as having zero density and
   zero stiffness.

   The safe way to build one is to work in
   :math:`v_p`/:math:`v_s`/:math:`\rho` and let Deepwave do the conversion.
   :func:`deepwave.vpvsrho_to_lambmubuoyancy` maps ``rho = 0`` to
   ``buoyancy = 0`` rather than to infinity, and zero velocities give
   ``lamb = mu = 0``, so one mask expression produces all three models::

       vacuum = torch.arange(ny).reshape(-1, 1) < surface.reshape(1, -1)
       vp[vacuum] = 0.0
       vs[vacuum] = 0.0
       rho[vacuum] = 0.0
       lamb, mu, buoyancy = deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)

   :doc:`example_topography` does exactly this for an irregular surface.

   **What the sentinel does at the interface.** Deepwave's elastic scheme is
   staggered, and the models are averaged onto the staggered nodes before the
   kernels see them, so a zeroed cell is not simply a hole. ``buoyancy`` is
   averaged as a density (``buoyancy[i+1/2] = 2 / (rho[i] + rho[i+1])``), so a
   node between a vacuum cell and a solid cell gets **twice** the solid's
   buoyancy -- half the density -- rather than zero; only a node with vacuum on
   both sides is itself zero. That doubling is the improved-vacuum free surface
   working as intended, and is the same halving of the density described for
   the velocity nodes in :doc:`elastic`. ``mu`` is averaged harmonically with a
   hard vacuum mask, so one zeroed ``mu`` cell zeroes all four adjacent shear
   nodes, while ``lamb`` is used unaveraged. In short: set the whole cell to
   vacuum and let the averaging build the surface; do not try to place the
   surface by zeroing individual staggered components.

**Placing sources and receivers near an elastic free surface.** The elastic
free surface is realised by the material properties of real grid cells (the
vacuum cells are part of the domain), so it is *not* a truncated domain
boundary. The image-folding used for the scalar/acoustic reflecting edges
does **not** apply here. Use ordinary interior interpolation
(:class:`~deepwave.Hicks` with ``free_surfaces`` and
``rigid_surfaces`` left at their defaults, i.e. all ``False``) and place sources
and receivers in the solid (the first solid row and below; a receiver placed on a
vacuum cell records zero). The free-surface image symmetry in the elastic case is
*component dependent* (`Robertsson (1996)
<https://doi.org/10.1190/1.1444107>`_): e.g. :math:`\sigma_{yy}` and
:math:`\sigma_{xy}` are odd, :math:`v_y` even, :math:`v_x` odd about the
surface. A single scalar sign-flip fold therefore cannot be correct for all
staggered components simultaneously — the vacuum method encodes each component's parity
implicitly through the moduli/density averaging, so no folding is needed.

``boundary=`` across propagators
---------------------------------

All ten of Deepwave's propagators accept the flat-face ``boundary=``
argument. The available face types differ: in particular, the elastic
family rejects ``free`` and ``periodic`` guard-ring faces because their
discrete updates do not conserve energy (use vacuum cells with IVM or
``surface_method="pm"`` for an elastic free surface instead). Every
propagator implements its accepted faces on both the eager and compiled
CPU/CUDA backends.

The improved-vacuum method described above remains the only way to model an
irregular (non-flat) free surface. ``boundary=`` is a separate, faster
shortcut for a flat, grid-aligned face. It is implemented independently, by
refilling the guard ring outside the domain edge with the exact mirror image
of the interior field, rather than by representing a vacuum region in the
model; the two are checked to agree wherever both apply. See the appendix
(:ref:`boundaries-appendix`) for the ghost-plane image formulas and discrete
adjoint notes.

.. _boundary-faces-accepted:

Which faces each propagator accepts
------------------------------------

The ``boundary=`` argument is the same on all ten propagators, but the
faces it accepts are not. A face is accepted only where its guard-ring fill
**conserves a discrete energy**, so that a run cannot grow without bound; a
face that does not conserve raises :class:`deepwave.DeepwaveNotImplementedError`
while the arguments are validated, before anything is computed, on every
backend and through the Module form alike.

.. list-table:: Faces accepted, by propagator
   :header-rows: 1
   :widths: 30 14 20 20 12

   * - Propagator
     - ``"pml"``
     - ``"free"``
     - ``"rigid"``
     - ``"periodic"``
   * - ``scalar``, ``scalar_born``
     - every face
     - every face
     - every face
     - yes
   * - ``acoustic``, ``acoustic_born``, ``viscoacoustic``
     - every face
     - beginning of an axis at every accuracy; either face at ``accuracy=2``
     - every face
     - no
   * - ``acoustic_vti`` (pseudo-acoustic VTI)
     - every face
     - no
     - every face
     - no
   * - ``elastic``, ``elastic_vti``, ``elastic_born``, ``viscoelastic``
     - every face
     - no
     - beginning of an axis at every accuracy; either face at ``accuracy=2``
     - no

"Beginning of an axis" is the low face, the one at index 0 along that
dimension -- entries 0, 2 and 4 of ``boundary``. The high face of the same
axis is accepted at ``accuracy=2``, where the guard ring is a single cell and
the fill is the exact image, and not at ``accuracy`` 4 or more, where it
reaches deeper and the replacement rows are no longer the transpose of their
partners. A zero-width ``"pml"`` face is always accepted: it is reflecting
(see :ref:`bare-zero-width-face`) but it runs no fill at all, so it conserves.

**What to do instead.**

* *A free surface on an elastic or acoustic_vti model.* Use the
  vacuum layer described in `Free surface in the elastic propagator`_: set
  ``vp``, ``vs`` and ``rho`` (or, for ``acoustic_vti``, the stiffnesses and
  ``buoyancy``) to zero in the cells above the surface, with ``pml_width=0``
  on that face. That is also the only way to model an irregular surface, and
  ``elastic`` adds ``surface_method="pm"`` for a more accurate flat or
  topographic one.
* *A reflecting face at the end of an axis, at ``accuracy`` 4 or more.* Put it
  at the beginning of the axis instead -- flip the model along that axis, and
  the sources, receivers and any initial wavefield with it -- or use
  ``accuracy=2``.
* *A periodic axis.* ``scalar`` and ``scalar_born`` accept ``"periodic"``; no
  other propagator does.

Faces may be accepted in a later release, as their fills are derived so that
they conserve; that is an addition, and nothing accepted here is withdrawn.

Known limitations
------------------

**Elastic long-run PML instability with thin free-surface waveguides.** Elastic
models that combine (a) a thin propagating region sandwiched between two facing
free surfaces (vacuum layers) — for example a thin, high-Poisson's-ratio
near-surface layer — with (b) a PML on a face perpendicular to those free
surfaces, can exhibit slow exponential growth after many thousands of
timesteps, eventually swamping the simulation. This is not a Deepwave-specific
bug: it is a known weakness of ordinary C-PML (including the CFS variant
Deepwave uses) for elastic media, rooted in the geometric PML stability
condition of `Bécache, Fauqueux and Joly (2003)
<https://doi.org/10.1016/S0021-9991(03)00184-0>`_. A mode is unstable whenever
its phase and group velocity have components of opposite sign along the PML
normal, which can happen for evanescent/surface-wave energy trapped between two
nearby free surfaces at high Poisson's ratio.

.. note::

   **A fluid layer over a solid (water-over-seabed / transcranial) is *not*
   subject to this instability.** A common fluid-solid configuration -- a water
   layer (``vs = 0``) over an elastic solid, with a vacuum free surface on top of
   the water -- has only a *single* free surface. The water's lower boundary is a
   fluid-solid interface, which partially transmits energy into the solid rather
   than reflecting it like a second free surface. The Bécache-Fauqueux-Joly
   trapping condition is therefore not met, and such models are long-run stable.
   Direct testing used a water layer over a solid, free surface on top, PMLs
   on the other faces, driven and then run many thousands of steps past the
   end of the source. In both thin and thick water layers, at ``mpml_fraction = 0``
   (no M-PML needed), the total wavefield energy stays bounded -- it neither
   grows nor is spuriously amplified at the interface. This is the
   configuration of Deepwave issue #116: the *oscillations near the
   interface* reported there are a near-interface numerical/physical effect
   (Scholte interface waves and grid dispersion), not a late-time
   instability. See :doc:`ultrasound` for the
   fluid-solid modelling recipe and :doc:`troubleshooting` for reducing the
   oscillations. The genuinely-unstable case remains the thin high-Poisson slab
   between two *facing* free surfaces described above.

Multiaxial PML (``mpml_fraction``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The elastic family (``elastic``, ``elastic_born``, ``elastic_vti``,
``viscoelastic``) and ``acoustic_vti`` provide an opt-in multiaxial PML
(M-PML), following `Meza-Fajardo and Papageorgiou (2008)
<https://doi.org/10.1785/0120070223>`_, that addresses this failure mode
directly. It is controlled by the ``mpml_fraction`` argument (the cross-damping
fraction):

* ``mpml_fraction=0`` (the default) is the standard CFS-C-PML; behaviour and
  performance are byte-identical to not having the feature.
* ``mpml_fraction>0`` adds, inside each PML region, a fraction ``mpml_fraction`` of the
  boundary-normal damping to the tangential directions as well (a CFS-M-PML
  hybrid — the CFS frequency shift is retained). This tangential damping is
  what cures the late-time growth.

The trade-off is that M-PML is no longer *perfectly* matched: the reflection
from the layer grows roughly linearly with ``mpml_fraction``, so use the smallest
value that stabilises your model. A value in the range **0.15–0.2** is a good
starting point (it stabilises the reproduction above while keeping the extra
reflection small); increase it only if growth persists. There is no universal
value — the required fraction is medium-dependent — so treat ``mpml_fraction`` as a
stability knob to be tuned per problem.

For a measured 3D elastic VTI example with unequal grid spacing, asymmetric
8--13-cell layers, grazing/corner receivers and a late record, ordinary PML
has 0.040% relative trace error against a larger-domain reference, compared
with 96.1% without absorption. At ``mpml_fraction=0.15``, the trace error is
1.90%; the largest late residual is 11.7% of that receiver's direct peak
(0.29% with ordinary PML). These are scoped measurements, not universal
reflection bounds. Cross damping can be useful for stability while materially
changing a weak receiver component; compare both stability and reflected
amplitudes when choosing the fraction.

M-PML requires at least two spatial
dimensions (the cross-axis damping has no meaning in 1D). It is offered only
on the propagators with the instability-prone physics it targets: the elastic
family (``elastic``, ``elastic_vti``, ``elastic_born``, ``viscoelastic``) and
``acoustic_vti`` (the pseudo-acoustic reduction of
``elastic_vti``, which inherits the same anisotropic corner behaviour). It is
not offered on the isotropic scalar/acoustic propagators (``scalar``,
``scalar_born``, ``acoustic``, ``acoustic_born``, ``viscoacoustic``), whose
isotropic PML is already stable. There are no shear waves and no
free-surface waveguide mode to trap, and ``viscoacoustic``'s SLS attenuation
is itself dissipative.

Example::

    out = deepwave.elastic(
        lamb, mu, buoyancy, grid_spacing, dt,
        source_amplitudes_y=source, source_locations_y=source_locations,
        pml_freq=freq,
        mpml_fraction=0.15,   # opt in to multiaxial PML
    )

**A slab bounded by any two reflectors, not only by two vacuum free
surfaces.** The trapping condition needs a slab, not a particular way of
closing it, so the same late growth appears when a reflecting *boundary face*
plays the part of the second surface. Measured: a 2-D ``elastic`` waveguide --
a low-velocity surface layer (:math:`v_p` 1200, :math:`v_s` 400 m/s) over
2000/1000 m/s, 60x300 cells of 5 m, ``dt`` 0.5 ms, float64, with
``boundary=["rigid", "pml", "pml", "pml"]`` and C-PML on the other faces --
grew from about 24,000 time steps onwards at ``mpml_fraction=0``, and stayed bounded
for 60,000 time steps at ``mpml_fraction=0.2``. High-contrast marine
fluid-solid models with a free surface can show the same late-time C-PML growth
and are likewise stabilised by ``mpml_fraction=0.15``. If a long run in a
layered model with a reflecting top face starts to grow late, ``mpml_fraction``
is the first thing to try.

If you would rather not enable M-PML, the following workarounds also reduce the
instability without any change to ``mpml_fraction``:

* widen the PML on the affected face(s) (``pml_width``);
* reduce the Poisson's-ratio contrast in the material immediately below the
  free surface, if physically acceptable;
* shorten the simulation, or taper/limit the source, so that less late-time
  energy is present to be amplified;
* move the model boundary (and hence the PML) farther from the free surfaces,
  giving the trapped mode more room to decay before it reaches the PML.

**Elastic free-surface (IVM) accuracy with rugged topography.** The improved
vacuum method (Zeng et al., 2012, used for the elastic free surface as
described above) is accurate for flat surfaces. Per the analysis of
vacuum-family methods in `Cao and Chen (2018)
<https://doi.org/10.1190/geo2018-0098.1>`_, however, its Rayleigh-wave accuracy
degrades with staircase (rugged) topography, and that degradation grows with
Poisson's ratio. If you are modelling rugged topography, particularly in
high-Poisson's-ratio near-surface material, increase the number of points per
wavelength near the surface to compensate.

Practical notes
---------------

* A zero-``pml_width`` edge is reflecting; a non-zero one is absorbing. There is
  no separate flag to turn an edge "off" — absorbing is the default and
  reflecting is requested by zero width.
* Because the reflecting edge in the scalar propagator inverts polarity (it is a
  free surface), a surface reflection (or surface multiple) recorded just below
  such an edge will have opposite sign to the direct arrival. The acoustic
  reflecting edge is a rigid surface and preserves polarity, so its surface
  reflection has the same sign as the direct arrival — a useful way to tell which
  edge condition you are actually using.
* When you crop the model for efficiency with ``survey_pad`` or ``origin``, the
  PML is still added around the cropped simulation domain, so interior crop
  faces remain absorbing.

.. _boundaries-appendix:

Appendix: image-rule derivations and implementation policy
=============================================================

This appendix is verification and implementation detail: the exact per-field
image formulas the guard-fill uses (odd/even parity, adjoint mechanics), and
the policy and evidence trail for how the flat-face ``boundary=`` argument is
implemented and validated for each propagator. It is written for a maintainer
extending ``boundary=`` support to a new propagator, or a reader who wants to
check the mathematics or the test evidence directly. None of it is required
to use Deepwave's boundary conditions -- see the sections above for that.

.. _ghost-plane-conventions:

Ghost-plane conventions (the image rules)
--------------------------------------------

Let :math:`P` be the stencil half-width (``accuracy // 2``), so the model
interior occupies indices :math:`[P,\,n-P)` of the padded grid and the guard
ring is the outer :math:`P` cells on each side. For the beginning face of a
dimension (the end face is the mirror image):

**Scalar (nodal grid, field** :math:`u` **).**

* ``"free"`` (pressure release, :math:`u=0`): :math:`u` is **odd** about the
  node plane one cell outside the model edge (grid node :math:`P-1`). The image
  fill is :math:`u_{\text{guard}}[g] = -u[\,2P-2-g\,]` for
  :math:`g=0,\dots,P-1`; the node on the plane (:math:`g=P-1`) is zero. This is
  the exact continuation of the current scalar zero-PML edge (identical at
  accuracy 2), so :math:`R=-1` at every order.
* ``"rigid"`` (:math:`\partial_n u = 0`): :math:`u` is **even** about the
  half-cell plane :math:`P-\tfrac12` (no node lies on the plane, so there is no
  under-determined boundary value). The fill is
  :math:`u_{\text{guard}}[g] = +u[\,2P-1-g\,]`, giving :math:`R=+1`.
* ``"periodic"``: :math:`u_{\text{guard}}[g] = u[\,g+m\,]` with period
  :math:`m=n-2P` (the interior/model length); exactly translation-invariant.

**Acoustic (staggered grid: pressure** :math:`p` **at integer nodes, velocity
components at the half-nodes; low pad** :math:`P` **, high pad** :math:`P-1`
**).** The staggered image rules follow from the first-order system
:math:`\partial_t p = -K\,\nabla\!\cdot v`,
:math:`\partial_t v = -b\,\nabla p`, which fix each field's parity from the
imposed condition:

* ``"rigid"`` (:math:`v_n=0`, wall at the half-cell plane, the outer
  velocity node): **pressure even**, **normal velocity odd** (its node sits on
  the wall and is held to zero), **tangential velocity even**. This coincides
  with the current acoustic zero-PML edge at accuracy 2 (:math:`R_p=+1`).
* ``"free"`` (:math:`p=0`, surface at the first interior pressure node):
  **pressure odd** (the surface pressure node is held to zero), **normal
  velocity even**, **tangential velocity odd** (its node on the surface is held
  to zero). Gives :math:`R_p=-1` — a genuine pressure-release surface for the
  acoustic propagator, previously only available (as a true free surface) in the
  elastic propagator via the vacuum method.
* ``"periodic"``: index wrap with period equal to the model length, applied to
  every component.

Because only the boundary-normal derivative of each field is taken across a
face (the divergence/gradient stencils are dimension-separable), a face in
dimension :math:`d` only needs the pressure and the dimension-:math:`d` velocity
guard cells refilled along axis :math:`d`; corner guard cells and the
tangential-velocity guard cells along that axis are never read by an interior
update.

**Adjoint.** Every guard-ring fill is a linear operator. The pure-PyTorch
eager backend differentiates it automatically through autograd, and the
compiled C/CUDA backend implements the exact discrete transpose (folding
adjoint guard-cell contributions back into their interior source nodes with
the fill's sign), matching eager forward outputs and gradients to machine
precision across all ten propagators and accuracy orders 2–8. See
:doc:`capabilities` for the full per-propagator boundary support table.
