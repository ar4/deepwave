# Deepwave

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.3829886.svg)](https://doi.org/10.5281/zenodo.3829886)

Deepwave provides differentiable wave propagators as PyTorch modules for seismic
imaging (RTM, LSRTM), full-waveform inversion (FWI), ultrasound, photoacoustics,
and scientific machine learning.

**Upgrading from v0.0.27?** See [the upgrading guide](https://ausargeo.com/deepwave/upgrading).

## Quick Example

```python
import torch
import deepwave
import matplotlib.pyplot as plt

v = 1500 * torch.ones(100, 100)
v[50:] = 2000
v.requires_grad_()

out = deepwave.scalar(
    v, grid_spacing=4, dt=0.004,
    source_amplitudes=deepwave.wavelets.ricker(25, 200, 0.004, 0.06).reshape(1, 1, -1),
    source_locations=torch.tensor([[[0, 0]]]),
    receiver_locations=torch.tensor([[[0, 99]]]),
    pml_freq=25,
    max_vel=2000,
)

(out.receiver_amplitudes**2).sum().backward()

_, ax = plt.subplots(1, 3, figsize=(9, 3))
ax[0].imshow(v.detach())
ax[0].set_title("Velocity model")
ax[1].plot(out.receiver_amplitudes.detach().flatten())
ax[1].set_title("Receiver data")
ax[2].imshow(v.grad.detach(), vmin=-1e-5, vmax=1e-5)
ax[2].set_title("Gradient")
plt.show()
```

![Output from quick example](https://raw.githubusercontent.com/ar4/deepwave/master/docs/quick_example.jpg)

Move tensors to GPU with `.to("cuda")` for CUDA execution. See
[the documentation](https://ausargeo.com/deepwave) for 35+ runnable examples
with figures, or watch [a short video summary](https://www.youtube.com/watch?v=rTVEV-EHl98).

## Installation

Deepwave requires Python 3.10+ and PyTorch 2.4+. Install PyTorch for your CPU or
CUDA device from [pytorch.org](https://pytorch.org), then install Deepwave:

```bash
pip install deepwave
```

PyTorch is Deepwave's only dependency. Prebuilt wheels cover Linux (x86-64 with
runtime AVX2/AVX-512 dispatch and CUDA), macOS (Apple Silicon), and Windows
(x86-64 and CUDA) without linking against `libtorch`, `libpython`, or
`libcudart`. To run the example scripts in `docs/`, install the optional
dependencies:

```bash
pip install 'deepwave[examples]'
```

## Capabilities

- **Ten compiled CPU/CUDA propagators** in 1-D, 2-D, and 3-D:
  `scalar`, `scalar_born`, `acoustic`, `acoustic_born`, `viscoacoustic`,
  `acoustic_vti`, `elastic`, `elastic_born`, `elastic_vti`, and constant-Q
  `viscoelastic` (2-D plane strain and 3-D).
- **Native PyTorch composition**: full `torch.compile(fullgraph=True)` fusion
  (no graph breaks when coupling neural networks with propagators), native
  compiled `torch.func.vmap` / `vmap(grad)` / `grad` / `vjp` / `jacrev`, and
  analytic `jvp` and second-order `create_graph=True` Hessian-vector products
  for `scalar`, `acoustic`, and `elastic`.
- **Custom PDEs (`deepwave.ops`)**: differentiable C/CUDA Laplacian, staggered
  gradient/divergence, elastic stress/strain-rate, C-PML/M-PML, boundary, and
  Hicks scatter/gather primitives — all `torch.compile(fullgraph=True)`-ready —
  plus Griewank–Walther binomial checkpointing (`revolve_time_loop`).
- **Memory & multi-GPU scaling**: compact live per-axis C-PML slabs
  (cutting 3-D live VRAM by 40–56%), minimal exact adjoint carriers,
  `Storage(dtype=torch.bfloat16)` fused native bf16 checkpoint compression,
  `deepwave.survey(..., devices="auto")` for one-line single-process multi-GPU
  and microbatched FWI, optimal Revolve binomial checkpointing
  (`deepwave.checkpointing.revolve`), `checkpoint_segments`, `storage_mode`
  (`"device"`, `"cpu"`, `"disk"`, `"none"`), optional 8-bit compression, and
  `DistributedDataParallel`.
- **Domain helpers**: DAS strain-rate receivers (`deepwave.das`), ultrasound
  transducer arrays (`deepwave.transducers`), differentiable off-grid Hicks
  interpolation (`deepwave.Hicks`), Koene–Robertsson time-dispersion correction
  (`deepwave.time_dispersion`), and cycle-skip-resistant misfits
  (`deepwave.misfits`).

Deepwave focuses on differentiable single-node PyTorch workflows rather than
symbolic code generation or multi-node MPI clusters (see the
[comparison guide](https://ausargeo.com/deepwave/comparison) for Devito,
SPECFEM, and k-Wave). Note: the `DeepWave-KAUST` GitHub organisation (SWEEP) is
unrelated to this project.

## Example notebooks (Google Colab)

| Example | Colab |
| --- | --- |
| Generated model FWI | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ar4/deepwave/blob/master/docs/example_generated_model.ipynb) |
| Elastic FWI | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ar4/deepwave/blob/master/docs/example_elastic.ipynb) |
| Photoacoustic reconstruction | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ar4/deepwave/blob/master/docs/example_photoacoustic.ipynb) |
| FWI recipes (OT, soft-DTW, deep image prior, UQ) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ar4/deepwave/blob/master/docs/example_fwi_recipes.ipynb) |

## Citing

```bibtex
@software{richardson_alan_2026,
  author       = {Richardson, Alan},
  title        = {Deepwave},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {0.2.0},
  doi          = {10.5281/zenodo.3829886},
  url          = {https://doi.org/10.5281/zenodo.3829886}
}
```
