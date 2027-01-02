"""Unified 5-grid guard-ring boundary conditions (free / rigid / periodic)."""

from __future__ import annotations

import torch

from deepwave._engine.discretise import BC_FREE, BC_PERIODIC, BC_PML, BC_RIGID


def _scalar_face(
    interior: torch.Tensor, dim: int, pad: int, code: int, is_low: bool
) -> torch.Tensor:
    m = interior.size(dim)
    if code == BC_PERIODIC:
        return interior.narrow(dim, m - pad if is_low else 0, pad)
    if code == BC_RIGID:
        return torch.flip(interior.narrow(dim, 0 if is_low else m - pad, pad), [dim])
    zero = interior.narrow(dim, 0, 1) * 0
    if pad == 1:
        return zero
    if is_low:
        return torch.cat(
            [-torch.flip(interior.narrow(dim, 0, pad - 1), [dim]), zero], dim
        )
    return torch.cat(
        [zero, -torch.flip(interior.narrow(dim, m - pad + 1, pad - 1), [dim])], dim
    )


def fill_scalar_boundary(
    wf: torch.Tensor, boundary: list[int], fd_pad: int
) -> torch.Tensor:
    """Fill nodal guard rings for free/rigid/periodic faces."""
    p = fd_pad
    for d in range(wf.dim() - 1):
        lo, hi = boundary[2 * d], boundary[2 * d + 1]
        if lo == BC_PML and hi == BC_PML:
            continue
        ax = 1 + d
        n = wf.size(ax)
        interior = wf.narrow(ax, p, n - 2 * p)
        low = (
            wf.narrow(ax, 0, p)
            if lo == BC_PML
            else _scalar_face(interior, ax, p, lo, True)
        )
        high = (
            wf.narrow(ax, n - p, p)
            if hi == BC_PML
            else _scalar_face(interior, ax, p, hi, False)
        )
        wf = torch.cat([low, interior, high], ax)
    return wf


def _onrow_face(
    interior: torch.Tensor, ax: int, pad: int, code: int, is_low: bool
) -> torch.Tensor:
    m = interior.size(ax)
    if is_low:
        if code == BC_PERIODIC:
            return interior.narrow(ax, m - 1 - pad, pad)
        if code == BC_RIGID:
            return torch.flip(interior.narrow(ax, 0, pad), [ax])
        return -torch.flip(interior.narrow(ax, 1, pad), [ax])
    w = pad - 1
    if code == BC_PERIODIC:
        return interior.narrow(ax, 1, w)
    if code == BC_RIGID:
        return torch.flip(interior.narrow(ax, m - w, w), [ax])
    return -torch.flip(interior.narrow(ax, m - pad, w), [ax])


def _offrow_face(
    interior: torch.Tensor, ax: int, pad: int, code: int, is_low: bool
) -> torch.Tensor:
    m = interior.size(ax)
    if is_low:
        if code == BC_PERIODIC:
            return interior.narrow(ax, m - 1 - pad, pad)
        if code == BC_FREE:
            return torch.flip(interior.narrow(ax, 0, pad), [ax])
        body = -torch.flip(interior.narrow(ax, 0, pad - 1), [ax])
        return torch.cat([body, interior.narrow(ax, 0, 1) * 0], ax)
    w = pad - 1
    if code == BC_PERIODIC:
        return interior.narrow(ax, 1, w)
    if code == BC_FREE:
        return torch.flip(interior.narrow(ax, m - pad - 1, w), [ax])
    return -torch.flip(interior.narrow(ax, m - pad, w), [ax])


def _zero_end(interior: torch.Tensor, ax: int, is_low: bool) -> torch.Tensor:
    m = interior.size(ax)
    if is_low:
        return torch.cat(
            [interior.narrow(ax, 0, 1) * 0, interior.narrow(ax, 1, m - 1)], ax
        )
    return torch.cat(
        [interior.narrow(ax, 0, m - 1), interior.narrow(ax, m - 1, 1) * 0], ax
    )


def _wrap_high(interior: torch.Tensor, ax: int) -> torch.Tensor:
    m = interior.size(ax)
    return torch.cat([interior.narrow(ax, 0, m - 1), interior.narrow(ax, 0, 1)], ax)


def fill_acoustic_pressure_boundary(
    p: torch.Tensor, boundary: list[int], fd_pad: int
) -> torch.Tensor:
    """Fill staggered pressure guard rings per face."""
    pad = fd_pad
    for d in range(p.dim() - 1):
        lo, hi = boundary[2 * d], boundary[2 * d + 1]
        if lo == BC_PML and hi == BC_PML:
            continue
        ax = 1 + d
        n = p.size(ax)
        interior = p.narrow(ax, pad, n - 2 * pad + 1)
        if lo == BC_FREE:
            interior = _zero_end(interior, ax, True)
        if hi == BC_FREE:
            interior = _zero_end(interior, ax, False)
        low = (
            p.narrow(ax, 0, pad)
            if lo == BC_PML
            else _onrow_face(interior, ax, pad, lo, True)
        )
        high = (
            p.narrow(ax, n - (pad - 1), pad - 1)
            if hi == BC_PML
            else _onrow_face(interior, ax, pad, hi, False)
        )
        p = torch.cat([low, interior, high], ax)
    return p


def fill_acoustic_velocity_boundary(
    velocities: list[torch.Tensor], boundary: list[int], fd_pad: int
) -> list[torch.Tensor]:
    """Fill boundary-normal staggered velocity guard rings per face."""
    pad = fd_pad
    for d in range(len(velocities)):
        lo, hi = boundary[2 * d], boundary[2 * d + 1]
        if lo == BC_PML and hi == BC_PML:
            continue
        ax = 1 + d
        v = velocities[d]
        n = v.size(ax)
        interior = v.narrow(ax, pad, n - 2 * pad + 1)
        if hi == BC_RIGID:
            interior = _zero_end(interior, ax, False)
        elif hi == BC_PERIODIC:
            interior = _wrap_high(interior, ax)
        low = (
            v.narrow(ax, 0, pad)
            if lo == BC_PML
            else _offrow_face(interior, ax, pad, lo, True)
        )
        high = (
            v.narrow(ax, n - (pad - 1), pad - 1)
            if hi == BC_PML
            else _offrow_face(interior, ax, pad, hi, False)
        )
        velocities[d] = torch.cat([low, interior, high], ax)
    return velocities


def _shear_face(
    interior: torch.Tensor, ax: int, pad: int, code: int, is_low: bool
) -> torch.Tensor:
    if code == BC_PERIODIC:
        return _offrow_face(interior, ax, pad, BC_PERIODIC, is_low)
    if code == BC_FREE:
        return -_offrow_face(interior, ax, pad, BC_FREE, is_low)
    return (
        _offrow_face(interior, ax, pad, BC_FREE, True)
        if is_low
        else -_offrow_face(interior, ax, pad, BC_RIGID, False)
    )


def fill_elastic_stress_boundary(
    normal_stresses: list[torch.Tensor],
    shear_stresses: list[list[torch.Tensor]],
    boundary: list[int],
    fd_pad: int,
) -> tuple[list[torch.Tensor], list[list[torch.Tensor]]]:
    """Fill elastic normal and shear stress guard rings per face."""
    ndim, pad = len(normal_stresses), fd_pad
    normal_stresses = list(normal_stresses)
    shear_stresses = [list(row) for row in shear_stresses]
    for a in range(ndim):
        lo, hi = boundary[2 * a], boundary[2 * a + 1]
        if lo == BC_PML and hi == BC_PML:
            continue
        ax = 1 + a
        s = normal_stresses[a]
        n = s.size(ax)
        interior = s.narrow(ax, pad, n - 2 * pad + 1)
        if lo == BC_FREE:
            interior = _zero_end(interior, ax, True)
        if hi == BC_FREE:
            interior = _zero_end(interior, ax, False)
        low = (
            s.narrow(ax, 0, pad)
            if lo == BC_PML
            else _onrow_face(interior, ax, pad, lo, True)
        )
        high = (
            s.narrow(ax, n - (pad - 1), pad - 1)
            if hi == BC_PML
            else _onrow_face(interior, ax, pad, hi, False)
        )
        normal_stresses[a] = torch.cat([low, interior, high], ax)

        for b in range(ndim):
            if b == a:
                continue
            sh = shear_stresses[a][b]
            n = sh.size(ax)
            interior = sh.narrow(ax, pad, n - 2 * pad + 1)
            if hi == BC_PERIODIC:
                interior = _wrap_high(interior, ax)
            low = (
                sh.narrow(ax, 0, pad)
                if lo == BC_PML
                else _shear_face(interior, ax, pad, lo, True)
            )
            high = (
                sh.narrow(ax, n - (pad - 1), pad - 1)
                if hi == BC_PML
                else _shear_face(interior, ax, pad, hi, False)
            )
            new_sh = torch.cat([low, interior, high], ax)
            shear_stresses[a][b] = new_sh
            shear_stresses[b][a] = new_sh
    return normal_stresses, shear_stresses


def fill_elastic_velocity_boundary(
    velocities: list[torch.Tensor], boundary: list[int], fd_pad: int
) -> list[torch.Tensor]:
    """Fill elastic velocity guard rings (all components) per face."""
    ndim, pad = len(velocities), fd_pad
    velocities = list(velocities)
    for a in range(ndim):
        lo, hi = boundary[2 * a], boundary[2 * a + 1]
        if lo == BC_PML and hi == BC_PML:
            continue
        ax = 1 + a
        for k in range(ndim):
            v = velocities[k]
            n = v.size(ax)
            interior = v.narrow(ax, pad, n - 2 * pad + 1)
            if k == a:
                if hi == BC_RIGID:
                    interior = _zero_end(interior, ax, False)
                elif hi == BC_PERIODIC:
                    interior = _wrap_high(interior, ax)
                low = (
                    v.narrow(ax, 0, pad)
                    if lo == BC_PML
                    else (
                        v.narrow(ax, 0, pad) * 0
                        if lo == BC_FREE
                        else _offrow_face(interior, ax, pad, lo, True)
                    )
                )
                high = (
                    v.narrow(ax, n - (pad - 1), pad - 1)
                    if hi == BC_PML
                    else (
                        v.narrow(ax, n - (pad - 1), pad - 1) * 0
                        if hi == BC_FREE
                        else _offrow_face(interior, ax, pad, hi, False)
                    )
                )
            else:
                if lo == BC_RIGID:
                    interior = _zero_end(interior, ax, True)
                if hi == BC_RIGID:
                    interior = _zero_end(interior, ax, False)
                low = (
                    v.narrow(ax, 0, pad)
                    if lo == BC_PML
                    else (
                        v.narrow(ax, 0, pad) * 0
                        if lo == BC_FREE
                        else _onrow_face(
                            interior,
                            ax,
                            pad,
                            BC_FREE if lo == BC_RIGID else BC_PERIODIC,
                            True,
                        )
                    )
                )
                high = (
                    v.narrow(ax, n - (pad - 1), pad - 1)
                    if hi == BC_PML
                    else (
                        v.narrow(ax, n - (pad - 1), pad - 1) * 0
                        if hi == BC_FREE
                        else _onrow_face(
                            interior,
                            ax,
                            pad,
                            BC_FREE if hi == BC_RIGID else BC_PERIODIC,
                            False,
                        )
                    )
                )
            velocities[k] = torch.cat([low, interior, high], ax)
    return velocities
