Deepwave
========

Deepwave provides differentiable wave propagators as PyTorch modules for
forward modelling, imaging, inversion, and scientific machine learning. It
includes ten compiled CPU/CUDA propagators across 1-D, 2-D, and 3-D — scalar,
acoustic, elastic, Born, VTI anisotropic, viscoacoustic, and constant-Q
viscoelastic — with native ``torch.compile(fullgraph=True)`` and
``torch.func.vmap`` support, Revolve binomial checkpointing, one-line multi-GPU
survey execution (:func:`deepwave.survey`), and composable :mod:`deepwave.ops`
primitives for custom wave equations.

Examples
--------

Start with :doc:`quickstart` (20 lines) or jump straight to an example below.
Every example is a standalone Python script under ``docs/`` (see
:doc:`examples` for running instructions and Colab links).

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Category
     - Examples
   * - **Forward modelling & FWI**
     - :doc:`example_fwi_generated`, :doc:`example_forward_model`,
       :doc:`example_fwi`, :doc:`example_generated_model`,
       :doc:`example_fwi_recipes`, :doc:`example_gsot`,
       :doc:`example_parameterisation`, :doc:`example_source_encoding`
   * - **Imaging (RTM / LSRTM / JMI)**
     - :doc:`example_rtm`, :doc:`example_lsrtm`, :doc:`example_acoustic_born`,
       :doc:`example_joint_migration_inversion`,
       :doc:`example_custom_imaging_condition`
   * - **Elastic, anisotropic & attenuating**
     - :doc:`example_elastic`, :doc:`example_viscoelastic`,
       :doc:`example_viscoacoustic`, :doc:`example_vti`,
       :doc:`example_moment_tensor`, :doc:`example_topography`
   * - **Custom PDEs (``deepwave.ops``)**
     - :doc:`example_custom_pde`, :doc:`example_tti_ops`
   * - **Ultrasound, photoacoustics & DAS**
     - :doc:`ultrasound`, :doc:`example_photoacoustic`, :doc:`das`
   * - **Scaling, memory & PyTorch transforms**
     - :doc:`example_distributed`, :doc:`example_checkpointing`,
       :doc:`example_storage`, :doc:`example_flagship_3d`,
       :doc:`example_torch_func`, :doc:`example_hessian`,
       :doc:`example_batched_models`
   * - **Boundaries, interpolation & callbacks**
     - :doc:`example_boundary_faces`, :doc:`example_location_interpolation`,
       :doc:`example_time_dispersion`, :doc:`example_taper_and_pad`,
       :doc:`example_large_edge_gradient`, :doc:`example_callback_animation`,
       :doc:`example_target_wavefield`

Installation
------------

Deepwave requires Python 3.10+ and PyTorch 2.4+. Install PyTorch for your CPU
or CUDA device from `pytorch.org <https://pytorch.org>`_, then install Deepwave:

.. code-block:: bash

    python -m pip install deepwave

PyTorch is Deepwave's only dependency. Prebuilt wheels cover Linux (x86-64 with
runtime AVX2/AVX-512 dispatch and CUDA), macOS (Apple Silicon), and Windows
(x86-64 and CUDA). Install optional example dependencies with
``pip install 'deepwave[examples]'``.

To build from source instead of using a wheel (requires a C/C++ compiler, plus
NVCC for CUDA):

.. code-block:: bash

    python -m pip install --force-reinstall --no-deps --no-binary deepwave deepwave

See :doc:`capabilities` for per-propagator support, :doc:`glossary` for seismic
terms, and :doc:`troubleshooting` for diagnostics.

Citing
------

Deepwave is archived on Zenodo at DOI `10.5281/zenodo.3829886
<https://doi.org/10.5281/zenodo.3829886>`_:

.. parsed-literal::

    @software{richardson_alan_2026,
      author       = {Richardson, Alan},
      title        = {Deepwave},
      year         = 2026,
      publisher    = {Zenodo},
      version      = {|version|},
      doi          = {10.5281/zenodo.3829886},
      url          = {https://doi.org/10.5281/zenodo.3829886}
    }

Support
-------

Report bugs or request features on `GitHub
<https://github.com/ar4/deepwave/issues>`_ or via
`email <mailto:alan@ausargeo.com>`_.

.. toctree::
   :maxdepth: 1
   :caption: Getting started

   quickstart
   examples
   usage
   pytorch
   glossary
   upgrading

.. toctree::
   :maxdepth: 1
   :caption: Examples (self-contained)

   example_fwi_generated
   example_generated_model
   example_elastic
   example_viscoelastic
   example_viscoacoustic
   example_vti
   example_acoustic_born
   example_moment_tensor
   example_photoacoustic
   example_custom_pde
   example_tti_ops
   example_storage
   example_checkpointing
   example_distributed
   example_flagship_3d
   example_batched_models
   example_callback_animation
   example_target_wavefield
   example_location_interpolation
   example_taper_and_pad
   example_time_dispersion
   example_boundary_faces
   example_topography
   example_large_edge_gradient
   example_gsot
   example_hessian
   example_parameterisation
   example_fwi_recipes
   example_source_encoding
   example_torch_func

.. toctree::
   :maxdepth: 1
   :caption: Examples (Marmousi model)

   example_forward_model
   example_fwi
   example_rtm
   example_lsrtm
   example_joint_migration_inversion
   example_custom_imaging_condition

.. toctree::
   :maxdepth: 1
   :caption: User guide

   capabilities
   backends
   ops
   boundaries
   wavefields
   accuracy
   units
   materials
   time_dispersion
   callback_names
   scaling
   troubleshooting
   stability
   ultrasound
   das
   comparison

.. toctree::
   :maxdepth: 1
   :caption: API & propagator reference

   reference_scalar
   reference_acoustic
   reference_elastic
   reference_utilities
   reference_errors
   scalar
   scalar_born
   acoustic
   acoustic_born
   viscoacoustic
   elastic
   elastic_born
   elastic_vti
   viscoelastic
   acoustic_vti

.. toctree::
   :maxdepth: 1
   :caption: Theory & developer notes

   what_deepwave_calculates
   discretisation
   operator_contract
   acoustic_born_derivation
   acoustic_vti_derivation
   elastic_born_derivation
   design/index
   dev/release_validation
   dev/releasing
