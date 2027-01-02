Examples guide
==============

Start with :doc:`quickstart` for one forward simulation and its gradient, then
jump directly to the example closest to your task. Every example is a
standalone Python script under ``docs/`` in the `repository
<https://github.com/ar4/deepwave>`_.

.. list-table:: Choose a starting point
   :header-rows: 1
   :widths: 35 65

   * - Task
     - Example
   * - Recover a velocity model (FWI)
     - :doc:`example_fwi_generated` (self-contained) or :doc:`example_fwi` (Marmousi)
   * - Image reflectors (RTM / LSRTM)
     - :doc:`example_rtm`, :doc:`example_lsrtm`, :doc:`example_acoustic_born`
   * - Elastic, VTI, or attenuating waves
     - :doc:`example_elastic`, :doc:`example_viscoelastic`, :doc:`example_viscoacoustic`, :doc:`example_vti`
   * - Prototype a custom wave equation
     - :doc:`example_custom_pde` (damped scalar) and :doc:`example_tti_ops` (2-D TTI with ``torch.compile``)
   * - Batch with ``torch.func`` or ``torch.compile``
     - :doc:`example_torch_func` (native compiled ``vmap``, ``grad``, ``jvp``)
   * - Simulate an ultrasound array
     - :doc:`ultrasound` (``docs/example_ultrasound.py``)
   * - Reconstruct initial pressure
     - :doc:`example_photoacoustic`
   * - Fit a large 3-D run or split across GPUs
     - :doc:`example_distributed` (:func:`deepwave.survey`, DDP), :doc:`example_checkpointing` (Revolve), :doc:`example_storage`, :doc:`example_flagship_3d`

.. _running-the-examples:

Running the examples
--------------------

Deepwave itself only depends on PyTorch. The example scripts additionally use
``matplotlib`` (and a few use ``scipy``, ``torchaudio``, or ``geomloss``).
Install them with::

    pip install 'deepwave[examples]'

Run any script directly from ``docs/``::

    cd docs
    python example_fwi_generated.py

Self-contained examples generate their own models and data. The Marmousi
examples (:doc:`example_forward_model`, :doc:`example_fwi`, :doc:`example_rtm`,
:doc:`example_lsrtm`, :doc:`example_joint_migration_inversion`,
:doc:`example_custom_imaging_condition`, plus the full multi-GPU scripts in
:doc:`example_distributed`) read ``marmousi_vp.bin`` and ``marmousi_data.bin``,
which you can download and generate once with::

    python docs/get_marmousi.py

(In Deepwave >= 0.1.0, ``marmousi_vp.bin`` is stored depth-first as
``751 x 2301``; re-run ``get_marmousi.py`` if upgrading from v0.0.27.)

Quick smoke checks
------------------

Every example honours ``DEEPWAVE_SMOKE=1``, shrinking the grid, shot count, and
time steps so the script completes in seconds without downloading Marmousi::

    DEEPWAVE_SMOKE=1 python example_fwi.py

To run all CPU smoke checks at once from the repository root::

    python scripts/run_examples_smoke.py

Add ``--include gpu`` or ``--include multi_gpu`` on CUDA machines.

Colab notebooks
---------------

Four self-contained examples are paired with Jupyter notebooks via `jupytext
<https://jupytext.readthedocs.io/>`_ and run directly in Google Colab:

.. list-table::
   :widths: 70 30

   * - :doc:`example_generated_model`
     - |colab_generated_model|
   * - :doc:`example_elastic`
     - |colab_elastic|
   * - :doc:`example_photoacoustic`
     - |colab_photoacoustic|
   * - :doc:`example_fwi_recipes`
     - |colab_fwi_recipes|

.. |colab_generated_model| image:: https://colab.research.google.com/assets/colab-badge.svg
   :target: https://colab.research.google.com/github/ar4/deepwave/blob/master/docs/example_generated_model.ipynb
.. |colab_elastic| image:: https://colab.research.google.com/assets/colab-badge.svg
   :target: https://colab.research.google.com/github/ar4/deepwave/blob/master/docs/example_elastic.ipynb
.. |colab_photoacoustic| image:: https://colab.research.google.com/assets/colab-badge.svg
   :target: https://colab.research.google.com/github/ar4/deepwave/blob/master/docs/example_photoacoustic.ipynb
.. |colab_fwi_recipes| image:: https://colab.research.google.com/assets/colab-badge.svg
   :target: https://colab.research.google.com/github/ar4/deepwave/blob/master/docs/example_fwi_recipes.ipynb
