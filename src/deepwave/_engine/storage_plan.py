"""Single-source-of-truth backward-storage carrier & compact PML collar planner.

Shared by:
  - :mod:`deepwave._engine.runtime` (live ``StorageManager`` allocation)
  - :mod:`deepwave._engine.custom_ops` (``torch.compile`` & fake-tensor shapes)
  - :mod:`deepwave._engine.memory` (``estimate_memory`` & ``plan``)
  - :mod:`deepwave._engine.native` (``DwCall.flags`` & slot mapping)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch

    from deepwave._engine.spec import PropagatorSpec

# Mirrors dw_abi.h DwCall.flags bits
DW_FLAG_PRESSURE_CARRIER: int = 1 << 2
DW_FLAG_VELOCITY_CARRIER: int = 1 << 3


@dataclass(frozen=True)
class PmlSlabLayout:
    """Per-axis compact live C-PML slab layout matching ``DwGrid.slab_*``."""

    ndim: int
    model_shape: tuple[int, ...]
    fd_pad_list: tuple[int, ...]
    hi_beg: tuple[int, int, int]
    shift: tuple[int, int, int]
    slab_len: tuple[int, int, int]
    cut_lo_view: tuple[int, ...]
    field_axes: dict[str, int]

    def padded_shape_for(self, wf_name: str) -> tuple[int, ...]:
        axis = self.field_axes.get(wf_name)
        if axis is None:
            return self.model_shape
        ax3 = 3 - self.ndim + axis
        if self.shift[ax3] <= 0:
            return self.model_shape
        shape = list(self.model_shape)
        shape[axis] = self.slab_len[ax3]
        return tuple(shape)

    def view_shape_for(self, wf_name: str) -> tuple[int, ...]:
        padded = self.padded_shape_for(wf_name)
        fd = self.fd_pad_list
        return tuple(padded[d] - fd[2 * d] - fd[2 * d + 1] for d in range(self.ndim))

    def needs_expand_for_spatial(
        self, wf_name: str, spatial_shape: Sequence[int]
    ) -> bool:
        axis = self.field_axes.get(wf_name)
        if axis is None:
            return False
        ax3 = 3 - self.ndim + axis
        if self.shift[ax3] <= 0 or len(spatial_shape) != self.ndim:
            return False
        fd = self.fd_pad_list
        full_len = self.model_shape[axis] - fd[2 * axis] - fd[2 * axis + 1]
        return int(spatial_shape[axis]) == full_len

    def pack_if_full(self, tensor: torch.Tensor, wf_name: str) -> torch.Tensor:
        if tensor.ndim < self.ndim + 1:
            return tensor
        axis = self.field_axes.get(wf_name)
        if axis is None:
            return tensor
        ax3 = 3 - self.ndim + axis
        sh = self.shift[ax3]
        if sh <= 0:
            return tensor
        dim = tensor.ndim - self.ndim + axis
        fd = self.fd_pad_list
        full_len = self.model_shape[axis] - fd[2 * axis] - fd[2 * axis + 1]
        if tensor.shape[dim] != full_len:
            return tensor
        return pack_pml_slab(tensor, dim, self.cut_lo_view[axis], sh)

    def expand_if_needed(
        self, tensor: torch.Tensor, wf_name: str, expand: bool
    ) -> torch.Tensor:
        if not expand or tensor.ndim < self.ndim + 1:
            return tensor
        axis = self.field_axes.get(wf_name)
        if axis is None:
            return tensor
        ax3 = 3 - self.ndim + axis
        sh = self.shift[ax3]
        if sh <= 0:
            return tensor
        dim = tensor.ndim - self.ndim + axis
        fd = self.fd_pad_list
        compact_len = self.slab_len[ax3] - fd[2 * axis] - fd[2 * axis + 1]
        if tensor.shape[dim] != compact_len:
            return tensor
        return expand_pml_slab(tensor, dim, self.cut_lo_view[axis], sh)

    def public_slab_axes(
        self, spec: PropagatorSpec, n_mechanisms: int = 1
    ) -> tuple[tuple[str, int, int, int, int], ...]:
        pub_map = spec.public_state_name_map(self.ndim, n_mechanisms)
        entries: list[tuple[str, int, int, int, int]] = []
        for int_name, axis in self.field_axes.items():
            ax3 = 3 - self.ndim + axis
            sh = self.shift[ax3]
            if sh > 0 and int_name in pub_map:
                entries.append(
                    (pub_map[int_name], axis, self.cut_lo_view[axis], sh, self.ndim)
                )
        return tuple(entries)


def pack_pml_slab(
    tensor: torch.Tensor, dim: int, cut_lo_view: int, shift: int
) -> torch.Tensor:
    """Pack a full view-space PML tensor into its compact two-slab buffer."""
    import torch

    length = tensor.size(dim)
    hi_start = cut_lo_view + shift
    parts: list[torch.Tensor] = []
    if cut_lo_view > 0:
        parts.append(tensor.narrow(dim, 0, cut_lo_view))
    if hi_start < length:
        parts.append(tensor.narrow(dim, hi_start, length - hi_start))
    if len(parts) == 1:
        return parts[0].contiguous()
    return torch.cat(parts, dim=dim).contiguous()


def expand_pml_slab(
    tensor: torch.Tensor, dim: int, cut_lo_view: int, shift: int
) -> torch.Tensor:
    """Differentiably expand a compact two-slab PML tensor to full view space."""
    import torch

    length = tensor.size(dim)
    gap_shape = list(tensor.shape)
    gap_shape[dim] = shift
    parts: list[torch.Tensor] = []
    if cut_lo_view > 0:
        parts.append(tensor.narrow(dim, 0, cut_lo_view))
    parts.append(tensor.new_zeros(gap_shape))
    if cut_lo_view < length:
        parts.append(tensor.narrow(dim, cut_lo_view, length - cut_lo_view))
    return torch.cat(parts, dim=dim)


def plan_pml_slabs(
    spec: PropagatorSpec,
    ndim: int,
    model_shape: Sequence[int],
    accuracy: int,
    pml_width: Sequence[int],
    *,
    is_mpml: bool = False,
    has_callbacks: bool = False,
) -> PmlSlabLayout | None:
    """Plan per-axis compact live C-PML slabs matching ``native._build_grid``.

    Returns ``None`` when compaction does not apply (1-D, M-PML, callbacks
    active, or all spatial axes already have zero interior gap).
    """
    from deepwave._engine.spec import CoreFamily

    if ndim < 2 or is_mpml or has_callbacks or spec.pml_slab_axes is None:
        return None
    field_axes = spec.pml_slab_axes(ndim)
    if not field_axes:
        return None

    pad = int(accuracy) // 2
    full_shape = tuple(int(s) for s in model_shape)
    fd_pad_list = (
        tuple([pad, pad - 1] * ndim) if spec.staggered else tuple([pad] * (2 * ndim))
    )
    dims3 = [1, 1, 1]
    hi_beg = [1, 1, 1]
    shift = [0, 0, 0]
    slab_len = [1, 1, 1]
    cut_lo_view = [0] * ndim
    ax_start = 3 - ndim
    any_compact = False

    for a in range(ndim):
        ax3 = ax_start + a
        nax = full_shape[a]
        dims3[ax3] = nax
        pw0, pw1 = int(pml_width[2 * a]), int(pml_width[2 * a + 1])
        if spec.core == CoreFamily.SCALAR:
            lo_end = min(pw0 + 3 * pad, nax - pad)
            hi = max(lo_end, nax - pw1 - 3 * pad)
            cushion = 2 * pad
            cut_lo_full = lo_end + pad
        elif spec.core == CoreFamily.STAGGERED_SCALAR:
            int_end = nax - pad + 1
            pml_b_lo = min(pad + pw0 + pad, int_end) if pw0 > 0 else pad
            pml_b_hi = max(pml_b_lo, int_end - pw1 - pad) if pw1 > 0 else int_end
            lo_end = pml_b_lo
            hi = max(pml_b_lo, pml_b_hi - 1)
            cushion = 2 * pad
            cut_lo_full = lo_end + pad
        else:  # CoreFamily.ELASTIC
            int_end = nax - pad + 1
            pml_lo = min(pad + pw0, int_end) if pw0 > 0 else pad
            pml_hi = max(pml_lo, int_end - pw1) if pw1 > 0 else int_end
            lo_end = pml_lo
            hi = max(pml_lo, pml_hi - 1)
            cushion = 0
            cut_lo_full = lo_end

        sh = hi - lo_end - cushion
        if sh > 0:
            hi_beg[ax3] = hi
            shift[ax3] = sh
            slab_len[ax3] = nax - sh
            cut_lo_view[a] = cut_lo_full - fd_pad_list[2 * a]
            any_compact = True
        else:
            hi_beg[ax3] = nax
            shift[ax3] = 0
            slab_len[ax3] = nax
            cut_lo_view[a] = 0

    if not any_compact:
        return None
    return PmlSlabLayout(
        ndim=ndim,
        model_shape=full_shape,
        fd_pad_list=fd_pad_list,
        hi_beg=(hi_beg[0], hi_beg[1], hi_beg[2]),
        shift=(shift[0], shift[1], shift[2]),
        slab_len=(slab_len[0], slab_len[1], slab_len[2]),
        cut_lo_view=tuple(cut_lo_view),
        field_axes=dict(field_axes),
    )


@dataclass(frozen=True)
class StoragePlan:
    """Per-slot spatial shapes and native carrier flags for backward storage."""

    slot_shapes: tuple[tuple[int, ...] | None, ...]
    carrier_flags: int = 0

    @property
    def slot_flags(self) -> list[bool]:
        return [s is not None for s in self.slot_shapes]

    def total_shot_elements(self) -> int:
        return sum(math.prod(s) for s in self.slot_shapes if s is not None)


def _staggered_pml_bounds(
    model_shape: Sequence[int],
    accuracy: int,
    pml_width: Sequence[int],
) -> tuple[list[int], list[int], list[int], list[int], list[int], list[int], list[int]]:
    """Exact staggered integer/half-grid PML bounds matching ``native._build_grid``."""
    ndim = len(model_shape)
    fd_pad = accuracy // 2
    dims = [1, 1, 1]
    int_lo = [0, 0, 0]
    int_hi = [1, 1, 1]
    c1_h = [1, 1, 1]
    pml_lo = [0, 0, 0]
    pml_hi = [1, 1, 1]
    pml_h_hi = [1, 1, 1]
    ax_start = 3 - ndim
    for a in range(ndim):
        ax3 = ax_start + a
        n = int(model_shape[a])
        pw0 = int(pml_width[2 * a])
        pw1 = int(pml_width[2 * a + 1])
        dims[ax3] = n
        int_lo[ax3] = fd_pad
        int_hi[ax3] = n - fd_pad + 1
        c1_h[ax3] = n - fd_pad
        lo = min(fd_pad + pw0, int_hi[ax3]) if pw0 > 0 else fd_pad
        hi = max(lo, int_hi[ax3] - pw1) if pw1 > 0 else int_hi[ax3]
        pml_lo[ax3] = lo
        pml_hi[ax3] = hi
        pml_h_hi[ax3] = hi - 1 if hi - 1 > lo else lo
    return dims, int_lo, int_hi, c1_h, pml_lo, pml_hi, pml_h_hi


def acoustic_psi_collar_numel(
    model_shape: Sequence[int],
    accuracy: int,
    pml_width: Sequence[int],
) -> int:
    """Exact per-shot element count of packed 1D half-grid ``psi`` PML collars."""
    ndim = len(model_shape)
    dims, int_lo, _int_hi, c1_h, pml_lo, _pml_hi, pml_h_hi = _staggered_pml_bounds(
        model_shape, accuracy, pml_width
    )
    nz, ny, nx = dims
    ax_start = 3 - ndim
    total = 0
    for a in range(ndim):
        ax3 = ax_start + a
        lo_end = min(c1_h[ax3], max(int_lo[ax3], pml_lo[ax3]))
        hi_beg = max(lo_end, min(c1_h[ax3], pml_h_hi[ax3]))
        slab_len = (lo_end - int_lo[ax3]) + (c1_h[ax3] - hi_beg)
        if slab_len <= 0:
            continue
        if ax3 == 0:
            total += slab_len * ny * nx
        elif ax3 == 1:
            total += nz * slab_len * nx
        else:
            total += nz * ny * slab_len
    return total


def elastic_mv_collar_numel(
    model_shape: Sequence[int],
    accuracy: int,
    pml_width: Sequence[int],
) -> int:
    """Exact per-shot element count of packed 1D ``mv`` PML collars (3D only)."""
    if len(model_shape) != 3:
        return 0
    dims, int_lo, int_hi, c1_h, pml_lo, pml_hi, pml_h_hi = _staggered_pml_bounds(
        model_shape, accuracy, pml_width
    )
    nz, ny, nx = dims
    total = 0
    for ax3 in range(3):
        n_lo_end = min(int_hi[ax3], max(int_lo[ax3], pml_lo[ax3]))
        n_hi_beg = max(n_lo_end, min(int_hi[ax3], pml_hi[ax3]))
        n_slab = (n_lo_end - int_lo[ax3]) + (int_hi[ax3] - n_hi_beg)

        h_lo_end = min(c1_h[ax3], max(int_lo[ax3], pml_lo[ax3]))
        h_hi_beg = max(h_lo_end, min(c1_h[ax3], pml_h_hi[ax3]))
        h_slab = (h_lo_end - int_lo[ax3]) + (c1_h[ax3] - h_hi_beg)

        slabs = n_slab + 2 * h_slab
        if slabs <= 0:
            continue
        # 1 normal mv slab + 2 half-grid shear mv slabs per axis
        if ax3 == 0:
            total += slabs * ny * nx
        elif ax3 == 1:
            total += nz * slabs * nx
        else:
            total += nz * ny * slabs
    return total


def plan_storage_slots(
    spec: PropagatorSpec,
    base_slot_flags: Sequence[bool],
    ndim: int,
    model_shape: Sequence[int],
    accuracy: int,
    pml_width: Sequence[int],
    *,
    is_mpml: bool = False,
    storage_compression: bool = False,
    storage_dtype: torch.dtype | None = None,
    is_pm: bool = False,
    device_type: str = "cuda",
) -> StoragePlan:
    """Compute minimal exact per-slot shapes and carrier flags.

    Applies carrier compression strictly monotonically: a carrier representation
    is selected only when its total per-shot elements (carrier grids + compact
    PML collar) are strictly smaller than the direct derivative slots it
    replaces, when snapshots are stored at full precision (lossy codecs such as
    INT8 or bfloat16 store direct derivatives so finite-differencing a quantised
    carrier never amplifies mantissa rounding), and when recomputation does not
    regress L1-bound 2D in-RAM CPU throughput.
    """
    full_shape = tuple(int(s) for s in model_shape)
    shot_numel = math.prod(full_shape)
    shapes: list[tuple[int, ...] | None] = [
        full_shape if flag else None for flag in base_slot_flags
    ]

    # elastic_pm needs all individual normal strain rates even when only lamb
    # requires a gradient because its asymmetric C_ij couples all axes.
    if spec.name == "elastic" and is_pm:
        if ndim == 3 and shapes[1] is not None:
            shapes[5] = full_shape
            shapes[8] = full_shape
        elif ndim == 2 and shapes[1] is not None:
            shapes[4] = full_shape
        return StoragePlan(tuple(shapes), 0)

    if is_mpml or storage_compression or storage_dtype is not None:
        return StoragePlan(tuple(shapes), 0)

    # 1. Pressure carrier for 2D/3D acoustic & viscoacoustic when buoyancy
    # requires grad: replace ndim dp_{z,y,x} grids with p + compact psi collar.
    # Skip on 2D CPU where recomputing two staggered stencils during backward
    # overflows L1d/prefetcher streams.
    if (
        spec.name in ("acoustic", "viscoacoustic")
        and ndim >= 2
        and not (device_type == "cpu" and ndim == 2)
    ):
        buoy_active = all(shapes[1 + a] is not None for a in range(ndim))
        if buoy_active:
            collar = acoustic_psi_collar_numel(full_shape, accuracy, pml_width)
            if shot_numel + collar < ndim * shot_numel:
                shapes[1] = full_shape
                shapes[2] = (collar,) if collar > 0 else None
                for a in range(2, ndim):
                    shapes[1 + a] = None
                return StoragePlan(tuple(shapes), DW_FLAG_PRESSURE_CARRIER)

    # 2. Velocity carrier for 3D elastic & elastic_vti when >= 4
    # strain-rate grids would be stored: replace them with (vz, vy, vx) +
    # compact mv collar. Skipped for viscoelastic where GSLS memory-variable
    # snapshots (6*L slots) dominate storage and velocity-carrier recomputation
    # regresses 3D CUDA throughput.
    if spec.name in ("elastic", "elastic_vti") and ndim == 3:
        # Matches _EL_STOR_MAP[3] = (1, 5, 8, 3, 2, 6, 0, 4, 7)
        v_slots = (1, 5, 8)
        collar_slot = 3
        drop_slots = (2, 6)
        strain_slots = (1, 5, 8, 3, 2, 6)
        n_active_strain = sum(1 for idx in strain_slots if shapes[idx] is not None)
        if n_active_strain >= 4:
            collar = elastic_mv_collar_numel(full_shape, accuracy, pml_width)
            if 3 * shot_numel + collar < n_active_strain * shot_numel:
                for idx in v_slots:
                    shapes[idx] = full_shape
                shapes[collar_slot] = (collar,) if collar > 0 else None
                for idx in drop_slots:
                    shapes[idx] = None
                return StoragePlan(tuple(shapes), DW_FLAG_VELOCITY_CARRIER)

    return StoragePlan(tuple(shapes), 0)


def plan_pml_slabs_for_cfg(
    spec: PropagatorSpec,
    cfg: object,
    ndim: int,
    model_shape: tuple[int, ...],
    *,
    has_callbacks: bool | None = None,
) -> PmlSlabLayout | None:
    """Build the compact C-PML slab layout for a compiled ``PropagatorConfig``."""
    eff_cb = (
        has_callbacks
        if has_callbacks is not None
        else (
            not getattr(cfg, "allow_compact_pml", True)
            or getattr(cfg, "forward_callback", None) is not None
            or getattr(cfg, "backward_callback", None) is not None
        )
    )
    return plan_pml_slabs(
        spec,
        ndim,
        model_shape,
        int(getattr(cfg, "accuracy", 4)),
        list(getattr(cfg, "pml_width", ())),
        is_mpml=bool(getattr(cfg, "mpml", False)),
        has_callbacks=eff_cb,
    )


def compute_wf_expand_mask(
    pml_slab: PmlSlabLayout | None,
    spec: PropagatorSpec,
    ndim: int,
    n_mechanisms: int,
    wavefields: Sequence[torch.Tensor],
    *,
    wf_names: Sequence[str] | None = None,
) -> tuple[bool, ...] | None:
    """Return per-wavefield bool mask for inputs supplied in full-grid layout."""
    if pml_slab is None:
        return None
    names = (
        wf_names
        if wf_names is not None
        else spec.wavefield_names_for(ndim, n_mechanisms)
    )
    return tuple(
        w.ndim >= ndim + 1 and pml_slab.needs_expand_for_spatial(wn, w.shape[-ndim:])
        for wn, w in zip(names, wavefields, strict=True)
    )
