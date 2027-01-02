Viscoelastic propagation
========================

:func:`deepwave.viscoelastic` (and :class:`deepwave.Viscoelastic`) solves the
isotropic 2-D (exact 3-D plane-strain) and 3-D velocity-stress viscoelastic
wave equations with a Generalised Standard Linear Solid (GSLS) constant-Q
attenuation model.

What it models
--------------

Each grid cell carries five physical fields:

- ``lamb`` and ``mu``: relaxed Lamé parameters (Pa, or any consistent stress
  unit).
- ``buoyancy``: inverse density ``1 / rho`` (``0`` marks vacuum cells).
- ``q_k`` and ``q_s``: dimensionless bulk-modulus and shear-modulus quality
  factors (positive; ``+inf`` is the exact lossless elastic limit).

If your model is specified in P-wave and S-wave quality factors ``(qp, qs)``,
convert them with :func:`deepwave.attenuation.qpqs_to_qkqs` (which checks
thermodynamic passivity, raising :exc:`deepwave.DeepwaveValueError` — a
subclass of ``ValueError`` — if :math:`1/Q_K < 0`, i.e. if
:math:`M/Q_P - \tfrac{4}{3}\mu/Q_S < 0` beyond numerical tolerance; equality
corresponds to lossless bulk attenuation :math:`Q_K = +\infty`).
``qpqs_to_qkqs(vp, vs, qp, qs)`` is a purely algebraic conversion taking only
those four tensors; pass ``q_n_mechanisms`` and ``q_band`` (or ``q_freq``) to
:func:`deepwave.viscoelastic` itself, not to ``qpqs_to_qkqs``. Both
:func:`deepwave.vpvsrho_to_lambmubuoyancy` and
:func:`deepwave.attenuation.qpqs_to_qkqs` are differentiable PyTorch
operations, so setting ``requires_grad_(True)`` on ``vp``, ``vs``, ``rho``,
``qp``, or ``qs`` before converting lets ``loss.backward()`` compute gradients
directly in velocity/Q space:

.. code-block:: python

    import torch
    import deepwave
    from deepwave.attenuation import qpqs_to_qkqs

    lamb, mu, buoyancy = deepwave.vpvsrho_to_lambmubuoyancy(vp, vs, rho)
    q_k, q_s = qpqs_to_qkqs(vp, vs, qp, qs)

    out = deepwave.viscoelastic(
        lamb,
        mu,
        buoyancy,
        q_k,
        q_s,
        grid_spacing=dx,
        dt=dt,
        q_band=(5.0, 50.0),
        q_n_mechanisms=3,
        source_amplitudes_y=src_amp,
        source_locations_y=src_loc,
        receiver_locations_y=rec_loc,
        pml_freq=20.0,
    )

2-D plane strain and the lossless limit
---------------------------------------

The 2-D viscoelastic propagator uses the 3-D bulk modulus
``K = lamb + (2/3) * mu`` and tracks three deviatoric memory variables
(``r_yy_d``, ``r_xx_d``, ``r_yx``) plus the volumetric memory variable
``r_k``. This means a 2-D simulation matches a z-invariant slice of a 3-D
simulation to machine precision, and sending ``q_k, q_s -> +inf`` recovers
:func:`deepwave.elastic` identically.

Single-mechanism vs constant-Q GSLS
-----------------------------------

- **Single mechanism** (``q_n_mechanisms=1``, default): pass ``q_freq`` (the
  reference frequency at which ``q_k`` and ``q_s`` are defined) and leave
  ``q_band=None``.
- **Multi-mechanism constant-Q** (``q_n_mechanisms > 1``, typically ``3``):
  pass ``q_band=(f_min, f_max)`` and leave ``q_freq=None`` to fit nearly
  constant Q across the seismic band. Passing both ``q_freq`` and ``q_band``,
  or neither, raises :exc:`deepwave.DeepwaveValueError`.

Boundaries, M-PML, and gradients
--------------------------------

``viscoelastic`` supports the same boundary conditions, multiaxial PML
(``mpml_fraction``), and Improved Vacuum Method (IVM) free surfaces
(``lamb = mu = buoyancy = 0`` with ``pml_width=[0, ...]``, reported as
``out.info.surface_method == "ivm"``) as :func:`deepwave.elastic`. It computes
exact reverse-mode gradients with respect to ``lamb``, ``mu``, ``buoyancy``,
``q_k``, ``q_s``, source amplitudes, and initial wavefields on both CPU and
CUDA.

See :doc:`example_viscoelastic` for a worked example with figures and
:doc:`reference_elastic` for the full API reference.

.. note::

   **Negative** ``dt`` **(discrete time reversal).** As in
   :doc:`viscoacoustic`, passing ``dt < 0`` runs the exact discrete time-reversed
   GSLS recurrence, which amplifies waves exponentially over many attenuation
   periods; use it only for short-time reversibility tests.
