Elastic propagator reference
============================

The elastic propagators -- ``elastic``, ``elastic_born``, ``elastic_vti`` and
``viscoelastic`` -- in both their
Module class and functional forms. :doc:`usage` covers the conventions
they share with every other propagator, and :doc:`elastic`,
:doc:`elastic_born`, :doc:`elastic_vti` and :doc:`viscoelastic` cover the
physics.

.. list-table::
   :header-rows: 1
   :widths: 16 24 18 20 22

   * - Propagator
     - Positional models
     - Keyword-only models / options
     - Scalar source channel
     - Receiver attributes
   * - :func:`~deepwave.elastic`
     - ``lamb, mu, buoyancy``
     - --
     - ``"pressure_rate"`` (``source_amplitudes_pressure_rate``)
     - ``out.receiver_amplitudes_p`` (plus ``_z/_y/_x``)
   * - :func:`~deepwave.elastic_born`
     - ``lamb, mu, buoyancy``
     - ``dlamb, dmu, dbuoyancy``
     - ``"pressure_rate"`` (``source_amplitudes_pressure_rate``)
     - ``out.sc_receiver_amplitudes_p``, ``out.bg_receiver_amplitudes_p`` (plus ``_z/_y/_x``)
   * - :func:`~deepwave.elastic_vti`
     - ``c11, c13, c33, c55, buoyancy``
     - ``c66`` (3-D only)
     - ``"pressure_rate"`` (``source_amplitudes_pressure_rate``)
     - ``out.receiver_amplitudes_p`` (plus ``_z/_y/_x``)
   * - :func:`~deepwave.viscoelastic`
     - ``lamb, mu, buoyancy, q_k, q_s``
     - ``q_freq`` or ``q_band`` / ``q_n_mechanisms`` (options)
     - ``"pressure_rate"`` (``source_amplitudes_pressure_rate``)
     - ``out.receiver_amplitudes_p`` (plus ``_z/_y/_x``)

Component suffixes count from the fastest axis: in 2-D, depth (axis 0) is
``_y`` and horizontal (axis 1) is ``_x``; in 3-D, depth (axis 0) becomes
``_z``, axis 1 is ``_y``, and axis 2 is ``_x`` (see :ref:`axis-convention`).

.. contents:: :local:

Elastic Class
-------------

.. autoclass:: deepwave.Elastic
    :members:

Elastic Function
----------------

.. autofunction:: deepwave.elastic

ElasticBorn Class
-----------------

Born (linearised) modelling for the isotropic elastic wave equation. The
background field solves the ordinary elastic system for
``lamb``/``mu``/``buoyancy``, while the scattered field is the exact
first-order linearisation for the perturbations ``dlamb``/``dmu``/``dbuoyancy``.
This is the elastic analogue of LSRTM and the linear map differentiated in
elastic FWI. The scattered receiver data is linear in that
``(dlamb, dmu, dbuoyancy)`` scattering. See :doc:`elastic_born` for the physics (and :doc:`scalar_born`
for the background theory of Born modelling in general) and
:doc:`elastic_born_derivation` for this propagator's discrete derivation and
its adjoint.

.. autoclass:: deepwave.ElasticBorn
    :members:

ElasticBorn Function
--------------------

.. autofunction:: deepwave.elastic_born

Elastic VTI
-----------

.. autoclass:: deepwave.ElasticVti
    :members:

Elastic VTI Function
--------------------

.. autofunction:: deepwave.elastic_vti

Viscoelastic Class
------------------

.. autoclass:: deepwave.Viscoelastic
    :members:

Viscoelastic Function
---------------------

.. autofunction:: deepwave.viscoelastic
