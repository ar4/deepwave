"""Shared pure-PyTorch elastic staggered-grid operators, PM surface, and layouts."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812

from deepwave._physics.stencils import (
    stag_diff1,
    stag_diff1h,
    stagger_density_arithmetic_mean,
    zero_edges_and_interiors,
)


def elastic_wavefield_names(ndim: int) -> list[str]:
    """Canonical kind-grouped elastic wavefield names (matches public order)."""
    if ndim == 3:
        return [
            "vz_0",
            "vy_0",
            "vx_0",
            "sigmazz_0",
            "sigmayz_0",
            "sigmaxz_0",
            "sigmayy_0",
            "sigmaxy_0",
            "sigmaxx_0",
            "m_vzz_0",
            "m_vzy_0",
            "m_vzx_0",
            "m_vyz_0",
            "m_vxz_0",
            "m_vyy_0",
            "m_vyx_0",
            "m_vxy_0",
            "m_vxx_0",
            "m_sigmazzz_0",
            "m_sigmayzy_0",
            "m_sigmaxzx_0",
            "m_sigmayzz_0",
            "m_sigmaxzz_0",
            "m_sigmayyy_0",
            "m_sigmaxyy_0",
            "m_sigmaxyx_0",
            "m_sigmaxxx_0",
        ]
    if ndim == 2:
        return [
            "vy_0",
            "vx_0",
            "sigmayy_0",
            "sigmaxy_0",
            "sigmaxx_0",
            "m_vyy_0",
            "m_vyx_0",
            "m_vxy_0",
            "m_vxx_0",
            "m_sigmayyy_0",
            "m_sigmaxyy_0",
            "m_sigmaxyx_0",
            "m_sigmaxxx_0",
        ]
    return ["vx_0", "sigmaxx_0", "m_vxx_0", "m_sigmaxxx_0"]


def unpack_elastic_wavefields(
    wf: list[torch.Tensor], ndim: int
) -> tuple[
    list[torch.Tensor],
    list[torch.Tensor],
    list[list[torch.Tensor]],
    list[torch.Tensor],
    list[list[torch.Tensor]],
    list[torch.Tensor],
    list[list[torch.Tensor]],
]:
    """Unpack canonical flat elastic wavefields into structured containers."""
    e = torch.empty(0)
    if ndim == 3:
        return (
            [wf[0], wf[1], wf[2]],
            [wf[3], wf[6], wf[8]],
            [[e, wf[4], wf[5]], [wf[4], e, wf[7]], [wf[5], wf[7], e]],
            [wf[9], wf[14], wf[17]],
            [[e, wf[10], wf[11]], [wf[12], e, wf[15]], [wf[13], wf[16], e]],
            [wf[18], wf[23], wf[26]],
            [[e, wf[19], wf[20]], [wf[21], e, wf[25]], [wf[22], wf[24], e]],
        )
    if ndim == 2:
        return (
            [wf[0], wf[1]],
            [wf[2], wf[4]],
            [[e, wf[3]], [wf[3], e]],
            [wf[5], wf[8]],
            [[e, wf[6]], [wf[7], e]],
            [wf[9], wf[12]],
            [[e, wf[11]], [wf[10], e]],
        )
    return ([wf[0]], [wf[1]], [[]], [wf[2]], [[]], [wf[3]], [[]])


def pack_elastic_wavefields(
    velocities: list[torch.Tensor],
    normal_stresses: list[torch.Tensor],
    shear_stresses: list[list[torch.Tensor]],
    v_mem_normal: list[torch.Tensor],
    v_mem_shear: list[list[torch.Tensor]],
    s_mem_normal: list[torch.Tensor],
    s_mem_shear: list[list[torch.Tensor]],
    ndim: int,
) -> list[torch.Tensor]:
    """Pack structured elastic containers back into canonical flat order."""
    if ndim == 3:
        return [
            velocities[0],
            velocities[1],
            velocities[2],
            normal_stresses[0],
            shear_stresses[0][1],
            shear_stresses[0][2],
            normal_stresses[1],
            shear_stresses[1][2],
            normal_stresses[2],
            v_mem_normal[0],
            v_mem_shear[0][1],
            v_mem_shear[0][2],
            v_mem_shear[1][0],
            v_mem_shear[2][0],
            v_mem_normal[1],
            v_mem_shear[1][2],
            v_mem_shear[2][1],
            v_mem_normal[2],
            s_mem_normal[0],
            s_mem_shear[0][1],
            s_mem_shear[0][2],
            s_mem_shear[1][0],
            s_mem_shear[2][0],
            s_mem_normal[1],
            s_mem_shear[2][1],
            s_mem_shear[1][2],
            s_mem_normal[2],
        ]
    if ndim == 2:
        return [
            velocities[0],
            velocities[1],
            normal_stresses[0],
            shear_stresses[0][1],
            normal_stresses[1],
            v_mem_normal[0],
            v_mem_shear[0][1],
            v_mem_shear[1][0],
            v_mem_normal[1],
            s_mem_normal[0],
            s_mem_shear[1][0],
            s_mem_shear[0][1],
            s_mem_normal[1],
        ]
    return [velocities[0], normal_stresses[0], v_mem_normal[0], s_mem_normal[0]]


def zero_elastic_wavefields(
    wavefields: list[torch.Tensor],
    ndim: int,
    fd_pad: int,
    fd_pad_list: list[int],
    pml_width: list[int],
    interior: bool = True,
    mpml: bool = False,
    **_kwargs: Any,
) -> None:
    """Zero staggered half-grid edges and PML interiors of canonical elastic fields."""
    dims = ["z", "y", "x"][-ndim:]
    names = elastic_wavefield_names(ndim)
    half_grid: list[list[bool]] = []
    pml_edge_idx: list[list[int]] = [[] for _ in range(ndim)]
    for i, name in enumerate(names):
        hg = [False] * ndim
        if name.startswith("v"):
            hg[dims.index(name[1])] = True
        elif name.startswith("sigma") and name[5] != name[6]:
            hg[dims.index(name[5])] = True
            hg[dims.index(name[6])] = True
        elif name.startswith("m_v"):
            # m_v{c}{d}_0: derivative of v_c along d -> half-grid on c and d when c != d
            c, d = dims.index(name[3]), dims.index(name[4])
            if c != d:
                hg[c] = True
                hg[d] = True
            pml_edge_idx[d].append(i)
        elif name.startswith("m_sigma"):
            # m_sigma{a}{b}{d}_0: derivative of sigma_{ab} along d
            a, b, d = dims.index(name[7]), dims.index(name[8]), dims.index(name[9])
            if a == b:
                hg[a] = True
            else:
                other = b if a == d else a
                hg[other] = True
            pml_edge_idx[d].append(i)
        half_grid.append(hg)
    zero_edges_and_interiors(
        wavefields,
        ndim,
        fd_pad,
        fd_pad_list,
        pml_width,
        half_grid,
        pml_edge_idx,
        interior=interior,
        mpml=mpml,
    )


def _harmonic_mean_4pt(
    mu: torch.Tensor, tiny: float, d1: int, d2: int, ndim: int
) -> torch.Tensor:
    a1, a2 = mu.ndim - ndim + d1, mu.ndim - ndim + d2
    n1, n2 = mu.size(a1), mu.size(a2)
    c00 = mu.narrow(a1, 0, n1 - 1).narrow(a2, 0, n2 - 1)
    c10 = mu.narrow(a1, 1, n1 - 1).narrow(a2, 0, n2 - 1)
    c01 = mu.narrow(a1, 0, n1 - 1).narrow(a2, 1, n2 - 1)
    c11 = mu.narrow(a1, 1, n1 - 1).narrow(a2, 1, n2 - 1)
    mask = (
        (c00.abs() >= tiny)
        & (c10.abs() >= tiny)
        & (c01.abs() >= tiny)
        & (c11.abs() >= tiny)
    )
    ones = torch.ones_like(c00)
    a00 = torch.where(mask, c00.abs(), ones)
    a10 = torch.where(mask, c10.abs(), ones)
    a01 = torch.where(mask, c01.abs(), ones)
    a11 = torch.where(mask, c11.abs(), ones)
    scale = torch.minimum(torch.minimum(a00, a10), torch.minimum(a01, a11)).detach()
    u00 = torch.where(mask, c00 / scale, ones)
    u10 = torch.where(mask, c10 / scale, ones)
    u01 = torch.where(mask, c01 / scale, ones)
    u11 = torch.where(mask, c11 / scale, ones)
    # Use unary reciprocal() with tensor on the left of ``*`` rather than
    # ``1.0 / u`` or ``4.0 * t`` to avoid a PyTorch 2.4 AOTAutograd
    # decomposition bug on scalar-left rdiv/rmul under jvp (called via
    # elastic_born.prepare_scatter_parameters).
    denom = u00.reciprocal() + u10.reciprocal() + u01.reciprocal() + u11.reciprocal()
    valid = mask & (denom.abs() >= tiny)
    safe_d = torch.where(valid, denom, ones)
    val = safe_d.reciprocal() * scale * 4.0
    pad = [0] * (2 * ndim)
    pad[2 * (ndim - 1 - d1) + 1] = 1
    pad[2 * (ndim - 1 - d2) + 1] = 1
    return F.pad(torch.where(valid, val, torch.zeros_like(val)), tuple(pad))


def prepare_elastic_parameters(
    mu: torch.Tensor, buoyancy: torch.Tensor
) -> list[torch.Tensor]:
    """Compute Zeng et al. (2012) harmonic shear moduli and staggered buoyancies."""
    ndim = mu.ndim - 1
    tiny = torch.finfo(mu.dtype).tiny
    pairs = [(0, 1), (0, 2), (1, 2)] if ndim == 3 else ([(0, 1)] if ndim == 2 else [])
    params = [_harmonic_mean_4pt(mu, tiny, d1, d2, ndim) for d1, d2 in pairs]
    params.extend(stagger_density_arithmetic_mean(buoyancy, ndim, invert_first=True))
    return params


def stress_divergence(
    normal_stresses: list[torch.Tensor],
    shear_stresses: list[list[torch.Tensor]],
    s_mem_normal: list[torch.Tensor],
    s_mem_shear: list[list[torch.Tensor]],
    pml_profiles: list[torch.Tensor],
    grid_spacing: list[float],
    accuracy: int,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[list[torch.Tensor]]]:
    """Compute PML-corrected stress divergence for elastic velocity updates."""
    ndim = len(grid_spacing)
    a, b, ah, bh = (
        pml_profiles[::4],
        pml_profiles[1::4],
        pml_profiles[2::4],
        pml_profiles[3::4],
    )
    sigma_sum: list[torch.Tensor] = []
    for dim in range(ndim):
        d = stag_diff1h(
            normal_stresses[dim], dim, accuracy, 1 / grid_spacing[dim], ndim
        )
        s_mem_normal[dim] = ah[dim] * s_mem_normal[dim] + bh[dim] * d
        sigma_sum.append(d + s_mem_normal[dim])
    for d1 in range(ndim - 1):
        for d2 in range(d1 + 1, ndim):
            ds2 = stag_diff1(
                shear_stresses[d1][d2], d2, accuracy, 1 / grid_spacing[d2], ndim
            )
            m2 = a[d2] * s_mem_shear[d1][d2] + b[d2] * ds2
            s_mem_shear[d1][d2] = m2
            sigma_sum[d1] = sigma_sum[d1] + ds2 + m2
            ds1 = stag_diff1(
                shear_stresses[d1][d2], d1, accuracy, 1 / grid_spacing[d1], ndim
            )
            m1 = a[d1] * s_mem_shear[d2][d1] + b[d1] * ds1
            s_mem_shear[d2][d1] = m1
            sigma_sum[d2] = sigma_sum[d2] + ds1 + m1
    return sigma_sum, s_mem_normal, s_mem_shear


def velocity_strain_rates(
    velocities: list[torch.Tensor],
    v_mem_normal: list[torch.Tensor],
    v_mem_shear: list[list[torch.Tensor]],
    pml_profiles: list[torch.Tensor],
    grid_spacing: list[float],
    accuracy: int,
) -> tuple[
    list[torch.Tensor],
    list[list[torch.Tensor]],
    list[torch.Tensor],
    list[list[torch.Tensor]],
]:
    """Compute PML-corrected normal and shear velocity strain rates."""
    ndim = len(grid_spacing)
    a, b, ah, bh = (
        pml_profiles[::4],
        pml_profiles[1::4],
        pml_profiles[2::4],
        pml_profiles[3::4],
    )
    dvxdx: list[torch.Tensor] = []
    for dim in range(ndim):
        d = stag_diff1(velocities[dim], dim, accuracy, 1 / grid_spacing[dim], ndim)
        v_mem_normal[dim] = a[dim] * v_mem_normal[dim] + b[dim] * d
        dvxdx.append(d + v_mem_normal[dim])
    dvxdy = [[torch.empty(0) for _ in range(ndim)] for _ in range(ndim)]
    for d1 in range(ndim):
        for d2 in range(ndim):
            if d1 != d2:
                d = stag_diff1h(
                    velocities[d1], d2, accuracy, 1 / grid_spacing[d2], ndim
                )
                m = ah[d2] * v_mem_shear[d1][d2] + bh[d2] * d
                v_mem_shear[d1][d2] = m
                dvxdy[d1][d2] = d + m
    return dvxdx, dvxdy, v_mem_normal, v_mem_shear


def pm_surface_masks(
    mu: torch.Tensor, ndim: int
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Classify cells into Cao & Chen (2018) PM free-surface face/transition masks."""
    # Evaluate neighbour/face masks in ``mu.dtype`` via ``torch.cat`` and float
    # arithmetic rather than ``F.pad(..., value=1.0) == 0`` or ``~bool``:
    # PyTorch 2.6 CPU Inductor fails to compile float64 bool-pad/scatter kernels
    # (VecMask<double, 2> vs VecMask<float, 1>).
    dtype = mu.dtype if mu.is_floating_point() else torch.float32
    solid_f = (mu != 0).to(dtype)
    vac_f = 1.0 - solid_f

    def _nb_vac_f(axis: int, side: int) -> torch.Tensor:
        dim = mu.ndim - ndim + axis
        n = mu.shape[dim]
        if n <= 1:
            return torch.zeros_like(vac_f)
        z_shape = list(vac_f.shape)
        z_shape[dim] = 1
        zeros = torch.zeros(z_shape, dtype=dtype, device=mu.device)
        if side < 0:
            return torch.cat([zeros, vac_f.narrow(dim, 0, n - 1)], dim=dim)
        return torch.cat([vac_f.narrow(dim, 1, n - 1), zeros], dim=dim)

    ax_vac_f = [
        torch.clamp(_nb_vac_f(a, -1) + _nb_vac_f(a, 1), max=1.0) for a in range(ndim)
    ]
    n_vac = ax_vac_f[0]
    for a in range(1, ndim):
        n_vac = n_vac + ax_vac_f[a]
    is_single = (n_vac == 1.0).to(dtype)
    is_multi = (n_vac >= 2.0).to(dtype)
    face = [(solid_f * ax_vac_f[k] * is_single) > 0.0 for k in range(ndim)]
    trans = (solid_f * is_multi) > 0.0
    return face, trans


def pm_normal_stiffness(
    lamb: torch.Tensor, mu: torch.Tensor, masks: tuple[list[torch.Tensor], torch.Tensor]
) -> list[list[torch.Tensor]]:
    """Per-component normal-stress stiffness matrix for Cao & Chen (2018) PM."""
    face, trans = masks
    ndim = len(face)
    lp2m = lamb + 2.0 * mu
    # Rescale by detached max(|lamb|, |mu|) so 2*mu*(lamb+mu)/(lamb+2*mu) and
    # mu*lamb/(lamb+2*mu) neither overflow at large moduli (>= 1e20 in float32)
    # nor underflow at tiny moduli (<= 1e-20), while preserving exact gradients.
    tiny = torch.finfo(lamb.dtype).tiny
    raw_scale = torch.maximum(lamb.abs(), mu.abs())
    scale = torch.where(
        raw_scale > tiny, raw_scale, torch.ones_like(raw_scale)
    ).detach()
    ls, ms = lamb / scale, mu / scale
    lp2ms = ls + 2.0 * ms
    ds = torch.where(lp2ms > 0, lp2ms, torch.ones_like(lp2ms))
    alpha = (2.0 * ms * (ls + ms) / ds) * scale
    beta = (ms * ls / ds) * scale
    dtype = lamb.dtype
    face_f = [f.to(dtype) for f in face]
    trans_f = trans.to(dtype)
    # Use float mask arithmetic rather than ``~bool`` / nested ``torch.where``
    # so CPU Inductor does not generate mixed scalar/vector float64 ternaries.
    stiff: list[list[torch.Tensor]] = []
    for i in range(ndim):
        other_face = torch.zeros_like(trans_f)
        for k in range(ndim):
            if k != i:
                other_face = other_face + face_f[k]
        other_face = torch.clamp(other_face, max=1.0)
        row: list[torch.Tensor] = []
        for j in range(ndim):
            if i == j:
                keep = 1.0 - torch.clamp(trans_f + face_f[i], max=1.0)
                row.append(keep * (other_face * alpha + (1.0 - other_face) * lp2m))
            else:
                base = lamb
                for k in range(ndim):
                    if k != i and k != j:
                        fk = face_f[k]
                        base = fk * beta + (1.0 - fk) * base
                keep = 1.0 - torch.clamp(trans_f + face_f[i] + face_f[j], max=1.0)
                row.append(keep * base)
        stiff.append(row)
    return stiff


def pm_modify_buoyancy(
    buoyancies: list[torch.Tensor], masks: tuple[list[torch.Tensor], torch.Tensor]
) -> list[torch.Tensor]:
    """Double in-surface-plane buoyancies at PM surface cells."""
    face, trans = masks
    ndim = len(face)
    dtype = buoyancies[0].dtype
    face_f = [f.to(dtype) for f in face]
    trans_f = trans.to(dtype)
    out: list[torch.Tensor] = []
    for i in range(ndim):
        dbl = trans_f
        for k in range(ndim):
            if k != i:
                dbl = dbl + face_f[k]
        dbl = torch.clamp(dbl, max=1.0)
        out.append((1.0 + dbl) * buoyancies[i])
    return out


def pm_modify_shear(
    shear_models: list[list[torch.Tensor]],
    masks: tuple[list[torch.Tensor], torch.Tensor],
) -> list[list[torch.Tensor]]:
    """Halve in-surface-plane shear moduli at 3-D PM surface cells."""
    face, trans = masks
    ndim = len(face)
    out = [list(row) for row in shear_models]
    if ndim <= 1:
        return out
    dtype = shear_models[0][1].dtype
    face_f = [f.to(dtype) for f in face]
    trans_f = trans.to(dtype)
    for i in range(ndim):
        for j in range(i + 1, ndim):
            halve = trans_f
            for k in range(ndim):
                if k != i and k != j:
                    halve = halve + face_f[k]
            halve = torch.clamp(halve, max=1.0)
            h = (1.0 - 0.5 * halve) * shear_models[i][j]
            out[i][j] = out[j][i] = h
    return out
