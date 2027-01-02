Scalar propagator reference
===========================

The ``scalar`` and ``scalar_born`` propagators, in both their Module
class and functional forms. :doc:`usage` covers the conventions they
share with every other propagator, and :doc:`scalar` and
:doc:`scalar_born` cover the physics.

.. list-table::
   :header-rows: 1
   :widths: 18 18 18 22 24

   * - Propagator
     - Positional models
     - Keyword-only models
     - Source channel
     - Receiver attributes
   * - :func:`~deepwave.scalar`
     - ``v``
     - --
     - ``"u"`` (``source_amplitudes``)
     - ``out.receiver_amplitudes``
   * - :func:`~deepwave.scalar_born`
     - ``v``
     - ``dv``
     - ``"u"`` (``source_amplitudes``)
     - ``out.sc_receiver_amplitudes``, ``out.bg_receiver_amplitudes``

.. contents:: :local:

Scalar Class
------------

.. autoclass:: deepwave.Scalar
    :members:

Scalar Function
---------------

.. autofunction:: deepwave.scalar

ScalarBorn Class
----------------

.. autoclass:: deepwave.ScalarBorn
    :members:

ScalarBorn Function
-------------------

.. autofunction:: deepwave.scalar_born
