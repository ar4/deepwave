"""Dimension-generic regular and staggered Taylor finite-difference stencils."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F  # noqa: N812

from deepwave import _engine
from deepwave._engine.discretise import (
    _DEFAULT_COURANT_NUMBER,
    _critical_courant_number,
)
from deepwave._exceptions import DeepwaveValueError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from deepwave.types import Accuracy

REG_D1: dict[int, tuple[float, ...]] = {
    2: (0.5,),
    4: (8 / 12, -1 / 12),
    6: (3 / 4, -3 / 20, 1 / 60),
    8: (4 / 5, -1 / 5, 4 / 105, -1 / 280),
}

REG_D2: dict[int, tuple[float, ...]] = {
    2: (1.0,),
    4: (4 / 3, -1 / 12),
    6: (3 / 2, -3 / 20, 1 / 90),
    8: (8 / 5, -1 / 5, 8 / 315, -1 / 560),
}

STAG_D1: dict[int, tuple[float, ...]] = {
    2: (1.0,),
    4: (9 / 8, -1 / 24),
    6: (75 / 64, -25 / 384, 3 / 640),
    8: (1225 / 1024, -245 / 3072, 49 / 5120, -5 / 7168),
}


def _axis_pad(ndim: int, dim: int, lo: int, hi: int) -> tuple[int, ...]:
    return (0, 0) * (ndim - 1 - dim) + (lo, hi)


def reg_diff1(
    wf: torch.Tensor, dim: int, accuracy: int, rdx: float, ndim: int
) -> torch.Tensor:
    """Centred first derivative on a regular grid along spatial ``dim``."""
    ax = wf.ndim - ndim + dim
    n, r = wf.size(ax), accuracy // 2
    m = n - 2 * r
    coeffs = REG_D1[accuracy]
    acc = coeffs[0] * (wf.narrow(ax, r + 1, m) - wf.narrow(ax, r - 1, m))
    for k in range(2, r + 1):
        acc = acc + coeffs[k - 1] * (wf.narrow(ax, r + k, m) - wf.narrow(ax, r - k, m))
    return F.pad(acc * rdx, _axis_pad(ndim, dim, r, r))


def reg_diff2(
    wf: torch.Tensor, dim: int, accuracy: int, rdx2: float, ndim: int
) -> torch.Tensor:
    """Constant-preserving second derivative on a regular grid along ``dim``."""
    ax = wf.ndim - ndim + dim
    n, r = wf.size(ax), accuracy // 2
    m = n - 2 * r
    centre = wf.narrow(ax, r, m)
    coeffs = REG_D2[accuracy]
    acc = coeffs[0] * (
        (wf.narrow(ax, r + 1, m) - centre) + (wf.narrow(ax, r - 1, m) - centre)
    )
    for k in range(2, r + 1):
        acc = acc + coeffs[k - 1] * (
            (wf.narrow(ax, r + k, m) - centre) + (wf.narrow(ax, r - k, m) - centre)
        )
    return F.pad(acc * rdx2, _axis_pad(ndim, dim, r, r))


def stag_diff1(
    wf: torch.Tensor, dim: int, accuracy: int, rdx: float, ndim: int
) -> torch.Tensor:
    """Staggered first derivative at integer nodes along spatial ``dim``."""
    ax = wf.ndim - ndim + dim
    n, r = wf.size(ax), accuracy // 2
    m = n - (2 * r - 1)
    coeffs = STAG_D1[accuracy]
    acc = coeffs[0] * (wf.narrow(ax, r, m) - wf.narrow(ax, r - 1, m))
    for k in range(1, r):
        acc = acc + coeffs[k] * (wf.narrow(ax, r + k, m) - wf.narrow(ax, r - 1 - k, m))
    return F.pad(acc * rdx, _axis_pad(ndim, dim, r, r - 1))


def stag_diff1h(
    wf: torch.Tensor, dim: int, accuracy: int, rdx: float, ndim: int
) -> torch.Tensor:
    """Staggered first derivative at half-integer nodes along spatial ``dim``."""
    ax = wf.ndim - ndim + dim
    n, r = wf.size(ax), accuracy // 2
    m = n - 2 * r
    coeffs = STAG_D1[accuracy]
    acc = coeffs[0] * (wf.narrow(ax, r + 1, m) - wf.narrow(ax, r, m))
    for k in range(1, r):
        acc = acc + coeffs[k] * (wf.narrow(ax, r + 1 + k, m) - wf.narrow(ax, r - k, m))
    return F.pad(acc * rdx, _axis_pad(ndim, dim, r, r))


def zero_edge(tensor: torch.Tensor, fd_pad: int, dim: int) -> torch.Tensor:
    """Zero the outermost half-grid node at index ``-fd_pad`` along ``dim``."""
    tensor[(slice(None),) + (slice(None),) * dim + (-fd_pad,)].fill_(0)
    return tensor


def zero_edges_and_interiors(
    wavefields: list[torch.Tensor],
    ndim: int,
    fd_pad: int,
    fd_pad_list: list[int],
    pml_width: list[int],
    half_grid: list[list[bool]],
    pml_edge_idx: list[list[int]],
    interior: bool = True,
    mpml: bool = False,
) -> None:
    """Zero staggered half-grid edges and/or PML memory-variable interiors."""
    for i in range(len(wavefields)):
        for dim in range(ndim):
            if half_grid[i][dim]:
                wavefields[i] = zero_edge(wavefields[i], fd_pad, dim)
    if not interior:
        return
    if mpml:
        # M-PML profiles use half-grid active bounds ONLY along each memory
        # variable's own derivative axis (dim_deriv), and integer bounds on all
        # orthogonal axes (matching pml.py:set_mpml_profiles and native CPU/CUDA
        # elastic kernels). Shifting orthogonal staggered axes leaves a 1-cell
        # interior strip unzeroed and unvisited in compiled forward/backward.
        for dim_deriv, idxs in enumerate(pml_edge_idx):
            for i in idxs:
                pad = list(fd_pad_list)
                if half_grid[i][dim_deriv]:
                    pad[2 * dim_deriv + 1] += 1
                wavefields[i] = _engine.zero_interior_box(wavefields[i], pad, pml_width)
    else:
        for dim, idxs in enumerate(pml_edge_idx):
            for i in idxs:
                pad = list(fd_pad_list)
                if half_grid[i][dim]:
                    pad[2 * dim + 1] += 1
                wavefields[i] = _engine.zero_interior(
                    wavefields[i], pad, pml_width, dim
                )


def _buoyancy_pair_avg(b0: torch.Tensor, b1: torch.Tensor, tiny: float) -> torch.Tensor:
    """Overflow/underflow-free arithmetic-mean density converted to face buoyancy.

    Computes ``2 / (1/b0 + 1/b1) = b_min * (2 / (1 + b_min / b_max))`` across
    ``[tiny, max]``, using Zeng et al. (2012) half-density (``2 * b_other``) at
    single-sided vacuum faces and ``0`` when both cells are vacuum.
    """
    nz0, nz1 = b0.abs() >= tiny, b1.abs() >= tiny
    both = nz0 & nz1
    swap = b0.abs() <= b1.abs()
    b_min = torch.where(swap, b0, b1)
    b_max = torch.where(swap, b1, b0)
    safe_max = torch.where(both, b_max, torch.ones_like(b_max))
    denom = torch.where(both, b_min / safe_max, torch.zeros_like(b_min)) + 1.0
    valid_both = both & (denom.abs() >= tiny)
    safe_d = torch.where(valid_both, denom, torch.ones_like(denom))
    return torch.where(
        valid_both,
        # Keep tensors on the left of ``*`` and use unary ``reciprocal()`` to
        # avoid a PyTorch 2.4 AOTAutograd decomposition bug on scalar-left
        # rdiv/rmul under jvp (called via elastic_born.prepare_scatter_parameters).
        b_min * (safe_d.reciprocal() * 2.0),
        torch.where(
            nz0 & ~nz1,
            b0 * 2.0,
            torch.where(~nz0 & nz1, b1 * 2.0, torch.zeros_like(b0)),
        ),
    )


def compute_bulk_modulus(
    v: torch.Tensor,
    rho: torch.Tensor,
    propagator: str,
    *,
    check_inputs: bool = True,
) -> torch.Tensor:
    """Compute ``K = rho * v**2`` in float64 intermediates with range checks."""
    bulk = (rho.to(torch.float64) * v.to(torch.float64).square()).to(v.dtype)
    if (
        check_inputs
        and not _engine.torch_is_compiling()
        and _engine.values_readable(v)
        and _engine.values_readable(rho)
    ):
        if not bool(torch.isfinite(bulk).all()):
            raise DeepwaveValueError(
                f"{propagator}: bulk modulus rho * v**2 overflowed in {v.dtype}; "
                "rescale units or use float64."
            )
        if bool(((rho != 0) & (v != 0) & (bulk < torch.finfo(v.dtype).tiny)).any()):
            raise DeepwaveValueError(
                f"{propagator}: bulk modulus rho * v**2 underflowed in "
                f"{v.dtype}; rescale units or use float64."
            )
    return bulk


def stagger_density_arithmetic_mean(
    density: torch.Tensor, ndim: int, *, invert_first: bool = False
) -> list[torch.Tensor]:
    """Compute arithmetic-mean staggered buoyancies ``2 / (rho[i] + rho[i+1])``."""
    tiny = torch.finfo(density.dtype).tiny
    result: list[torch.Tensor] = []
    if invert_first:
        for dim in range(ndim):
            ax = density.ndim - ndim + dim
            n = density.size(ax)
            avg = _buoyancy_pair_avg(
                density.narrow(ax, 0, n - 1), density.narrow(ax, 1, n - 1), tiny
            )
            result.append(F.pad(avg, _axis_pad(ndim, dim, 0, 1)))
        return result

    for dim in range(ndim):
        ax = density.ndim - ndim + dim
        n = density.size(ax)
        avg = density.narrow(ax, 0, n - 1) * 0.5 + density.narrow(ax, 1, n - 1) * 0.5
        rho_h = F.pad(avg, _axis_pad(ndim, dim, 0, 1))
        result.append(_engine.reciprocal_vacuum_safe(rho_h))
    return result


def update_staggered_velocities(
    buoyancy: Sequence[torch.Tensor],
    p: torch.Tensor,
    velocities: list[torch.Tensor],
    psi: list[torch.Tensor],
    pml_profiles: list[torch.Tensor],
    grid_spacing: list[float],
    dt: float,
    accuracy: int,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Advance staggered pressure-velocity fields and half-grid PML memory."""
    ndim = len(grid_spacing)
    ah, bh = pml_profiles[2::4], pml_profiles[3::4]
    for d in range(ndim):
        gp = stag_diff1h(p, d, accuracy, 1 / grid_spacing[d], ndim)
        psi[d] = ah[d] * psi[d] + bh[d] * gp
        velocities[d] = velocities[d] - dt * buoyancy[d] * (gp + psi[d])
    return velocities, psi


def _shifted_index(
    n: int, offset: int, mode: str, device: torch.device
) -> torch.Tensor:
    idx = torch.arange(n, device=device) + offset
    if mode == "clamp":
        return idx.clamp(0, n - 1)
    if mode == "periodic":
        return idx % n
    # Mirror reflection across both faces (-1 -> 0, -2 -> 1, n -> n-1, ...).
    m = idx % (2 * n)
    return torch.where(m >= n, 2 * n - 1 - m, m)


def _staggered_buoyancy_bound(buoyancy: torch.Tensor, ndim: int) -> list[torch.Tensor]:
    """Arithmetic-mean face buoyancies with replicate/periodic high-face upper bound."""
    tiny = torch.finfo(buoyancy.dtype).tiny
    out: list[torch.Tensor] = []
    for dim in range(ndim):
        ax = buoyancy.ndim - ndim + dim
        n = buoyancy.size(ax)
        if n == 1:
            out.append(buoyancy)
            continue
        b_rep = torch.cat(
            [buoyancy.narrow(ax, 1, n - 1), buoyancy.narrow(ax, n - 1, 1)], dim=ax
        )
        b_per = torch.roll(buoyancy, shifts=-1, dims=ax)
        out.append(
            torch.maximum(
                _buoyancy_pair_avg(buoyancy, b_rep, tiny),
                _buoyancy_pair_avg(buoyancy, b_per, tiny),
            )
        )
    return out


def elastic_stability_speed(
    stiffness_bound: torch.Tensor,
    buoyancy: torch.Tensor,
    accuracy: Accuracy,
    maximum_speed: float,
    courant_number: float | None = None,
    material_models: Sequence[torch.Tensor] | None = None,
    *,
    grid_spacing: Sequence[float] | None = None,
    shear_stiffnesses: Sequence[tuple[int, int, torch.Tensor]] | None = None,
    pm_mu: torch.Tensor | None = None,
) -> float:
    """Operator CFL speed bound for heterogeneous elastic/viscoelastic media.

    When ``grid_spacing`` is provided, computes the tight local staggered-grid
    block-operator energy bound over the actual arithmetic-mean face buoyancies
    (including transverse 4-corner harmonic-mean shear coupling and Cao & Chen
    PM surface buoyancy doubling), avoiding the massive over-estimation of a
    global ``max(stiffness) * max(buoyancy)`` product on high-contrast media
    such as solid + air/water models.
    """
    courant = _DEFAULT_COURANT_NUMBER if courant_number is None else courant_number
    critical = _critical_courant_number(accuracy, True)
    stiff_det = stiffness_bound.detach()
    buoy_det = buoyancy.detach()
    s_max = float(stiff_det.max()) if stiff_det.numel() > 0 else 0.0
    if shear_stiffnesses:
        for _, _, sh in shear_stiffnesses:
            if sh.numel() > 0:
                s_max = max(s_max, float(sh.detach().max()))
    b_max = float(buoy_det.max()) if buoy_det.numel() > 0 else 0.0
    if s_max <= 0.0 or b_max <= 0.0:
        return maximum_speed
    # Multiply separate square roots so large stiffness * buoyancy never
    # overflows float64 when the speed itself is representable.
    global_speed = (courant / critical) * (math.sqrt(s_max) * math.sqrt(b_max))
    if global_speed <= maximum_speed:
        return maximum_speed
    if (
        pm_mu is None
        and material_models is not None
        and all(
            torch.equal(m.detach(), m.detach().flatten()[0].expand_as(m))
            for m in material_models
        )
    ):
        return maximum_speed
    if grid_spacing is None:
        return global_speed

    ndim = len(grid_spacing)
    if stiff_det.ndim < ndim or buoy_det.ndim < ndim:
        return global_speed

    # Normalise stiffness and buoyancy in float64 so huge/tiny moduli never
    # overflow or underflow intermediate products.
    s_n = stiff_det.to(torch.float64) / s_max
    b_n = buoy_det.to(torch.float64) / b_max
    face_b = _staggered_buoyancy_bound(b_n, ndim)
    if pm_mu is not None:
        from deepwave._physics.elastic_ops import pm_modify_buoyancy, pm_surface_masks

        face_b = pm_modify_buoyancy(face_b, pm_surface_masks(pm_mu.detach(), ndim))

    coefficients = STAG_D1[accuracy]
    min_dx = min(grid_spacing)
    inv_dx = [min_dx / float(dx) for dx in grid_spacing]
    inv_norm = math.hypot(*inv_dx)
    # Elastic, VTI, and viscoelastic propagators only support edge-replicated
    # PML ("clamp") and reflecting rigid/free/zero-width ("mirror") faces;
    # none supports "periodic". Checking "periodic" would wrap opposite faces
    # (e.g. bottom rock mu into top air buoyancy), over-bounding by ~8-10x.
    modes = ("clamp", "mirror")

    # Normal-stress operator norm along each velocity axis a (stag_diff1 offsets
    # k and -k-1 coupling cell-centred normal stiffness to face buoyancy B_a).
    comp_h = [0.0] * ndim
    for a in range(ndim):
        ba = face_b[a]
        ax_b = ba.ndim - ndim + a
        n_a = ba.size(ax_b)
        nb_a = 0.0
        for k, coeff in enumerate(coefficients):
            c_abs = abs(coeff)
            for offset in (k, -k - 1):
                peak = 0.0
                for mode in modes:
                    idx = _shifted_index(n_a, offset, mode, ba.device)
                    prod = s_n * ba.index_select(ax_b, idx)
                    peak = max(peak, float(prod.max()))
                nb_a += c_abs * math.sqrt(max(0.0, peak))
        comp_h[a] += (nb_a * inv_dx[a]) ** 2

    # Transverse shear-stress coupling: sigma_{d1,d2} sits on half-grid (d1,d2)
    # and differentiates v_{d1} along d2 and v_{d2} along d1 via stag_diff1h
    # (offsets k+1 and -k). Energy 2*E_shear <= sum 2*mu_{d1,d2}*(|D_d2 v_d1|^2
    # + |D_d1 v_d2|^2) contributes 2*(sb / dx_other)^2 to each coupled component.
    if shear_stiffnesses is None and ndim > 1:
        # Caller omitted explicit shear tensors on a multi-D grid: fall back
        # safely to global bound so shear coupling is never under-estimated.
        return global_speed
    for d1, d2, sh_raw in shear_stiffnesses or ():
        sh_n = sh_raw.detach().to(torch.float64) / s_max
        for v_ax, diff_ax in ((d1, d2), (d2, d1)):
            bv = face_b[v_ax]
            ax_b = bv.ndim - ndim + diff_ax
            n_d = bv.size(ax_b)
            sb = 0.0
            for k, coeff in enumerate(coefficients):
                c_abs = abs(coeff)
                for offset in (k + 1, -k):
                    peak = 0.0
                    for mode in modes:
                        idx = _shifted_index(n_d, offset, mode, bv.device)
                        prod = sh_n * bv.index_select(ax_b, idx)
                        peak = max(peak, float(prod.max()))
                    sb += c_abs * math.sqrt(max(0.0, peak))
            comp_h[v_ax] += 2.0 * (sb * inv_dx[diff_ax]) ** 2

    h_max = max(comp_h)
    local_speed = (
        (courant / (2.0 * inv_norm))
        * math.sqrt(max(0.0, h_max))
        * math.sqrt(s_max)
        * math.sqrt(b_max)
    )
    return max(maximum_speed, local_speed)


def pressure_stability_speed(
    speed: torch.Tensor,
    density: torch.Tensor,
    accuracy: Accuracy,
    grid_spacing: list[float],
    courant_number: float | None = None,
) -> float:
    """Operator CFL speed bound for heterogeneous staggered acoustic media."""
    speed, density = speed.detach(), density.detach()
    maximum = float(speed.abs().max())
    max_rho = float(density.max())
    if max_rho <= 0.0 or maximum == 0.0:
        return maximum
    courant = _DEFAULT_COURANT_NUMBER if courant_number is None else courant_number
    coefficients = STAG_D1[accuracy]
    min_rho = float(density.min())
    contrast = max_rho / min_rho if min_rho > 0.0 else float("inf")
    if courant * sum(abs(c) for c in coefficients) * math.sqrt(contrast) <= 1.0:
        return maximum

    # Normalise density and speed in float64 so neither huge (1e15) nor tiny
    # (1e-25) valid float32 parameters overflow or underflow bulk / edge_rho.
    rho_n = density.to(torch.float64) / max_rho
    v_n = speed.abs().to(torch.float64) / maximum
    bulk_n = rho_n * v_n.square()
    min_dx = min(grid_spacing)
    axis_bounds: list[float] = []
    for dim, dx in enumerate(grid_spacing):
        axis = density.ndim - len(grid_spacing) + dim
        index = torch.arange(density.shape[axis], device=density.device)
        bound = 0.0
        for k, coeff in enumerate(coefficients):
            for offset in (k, -k - 1):
                peak = 0.0
                for periodic in (False, True):
                    left, right = index + offset, index + offset + 1
                    if periodic:
                        left, right = left % index.numel(), right % index.numel()
                    else:
                        left = left.clamp(0, index.numel() - 1)
                        right = right.clamp(0, index.numel() - 1)
                    edge_rho = (
                        rho_n.index_select(axis, left) * 0.5
                        + rho_n.index_select(axis, right) * 0.5
                    )
                    active = edge_rho > 0.0
                    ratio = torch.where(
                        active, bulk_n / torch.where(active, edge_rho, 1.0), 0.0
                    )
                    peak = max(peak, float(ratio.max()))
                bound += abs(coeff) * math.sqrt(peak)
        axis_bounds.append(bound * (min_dx / dx))
    inv_norm = math.hypot(*(min_dx / dx for dx in grid_spacing))
    return max(
        maximum,
        maximum * (courant * math.hypot(*axis_bounds) / (2.0 * inv_norm)),
    )
