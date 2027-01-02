Viscoelastic constant-Q modelling
=================================

This example models 2-D isotropic viscoelastic wave propagation through a
layered medium containing a low-Q attenuating anomaly using
:func:`deepwave.viscoelastic` with three GSLS relaxation mechanisms
(``q_n_mechanisms=3`` over ``q_band=(5.0, 50.0)`` Hz).

First, convert P-wave and S-wave quality factors ``(qp, qs)`` to the bulk and
shear quality factors ``(q_k, q_s)`` required by :func:`deepwave.viscoelastic`:

.. code-block:: python

    from deepwave import viscoelastic, vpvsrho_to_lambmubuoyancy
    from deepwave.attenuation import qpqs_to_qkqs

    lamb, mu, buoyancy = vpvsrho_to_lambmubuoyancy(vp, vs, rho)
    q_k, q_s = qpqs_to_qkqs(vp, vs, qp, qs)

    out = viscoelastic(
        lamb,
        mu,
        buoyancy,
        q_k,
        q_s,
        dx,
        dt,
        q_band=(5.0, 50.0),
        q_n_mechanisms=3,
        source_amplitudes_y=source_amplitudes,
        source_locations_y=source_locations,
        receiver_locations_y=receiver_locations,
        pml_width=20,
        pml_freq=freq,
    )

Comparing against a lossless :func:`deepwave.elastic` run shows both amplitude
decay and causal phase dispersion across the low-Q zone, and PyTorch autograd
yields the exact sensitivity gradient with respect to ``q_s``:

.. image:: example_viscoelastic.jpg

`Full example code <https://github.com/ar4/deepwave/blob/master/docs/example_viscoelastic.py>`_
