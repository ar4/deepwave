"""Viscoelastic (Carcione K_3D-mu GSLS) velocity-stress wave propagation (2-D, 3-D)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch

from deepwave import _engine, _physics
from deepwave._engine.options import Unpack, ViscoelasticOptions

if TYPE_CHECKING:
    from deepwave.types import StorageLike, StorageMode, StoragePath
from deepwave._exceptions import (
    DeepwaveNotImplementedError,
    DeepwaveValueError,
)
from deepwave._physics.elastic_ops import elastic_wavefield_names as _el_wf_names
from deepwave._physics.elastic_ops import (
    pack_elastic_wavefields,
    prepare_elastic_parameters,
    unpack_elastic_wavefields,
    zero_elastic_wavefields,
)
from deepwave.elastic import (
    _extract_elastic_channels,
    _reorder_elastic_outputs,
    _scale_elastic_sources,
    elastic_auxiliary_state_names,
    elastic_pml_slab_axes,
    elastic_receiver_names,
    update_velocities,
)
from deepwave.types import Accuracy, PropagatorOutput

USER_MODEL_NAMES = ("lamb", "mu", "buoyancy", "q_k", "q_s")


def _gsls_prefixes(ndim: int) -> tuple[str, ...]:
    if ndim == 3:
        return ("r_k", "r_zz_d", "r_yy_d", "r_zy", "r_zx", "r_yx")
    if ndim == 2:
        return ("r_k", "r_yy_d", "r_xx_d", "r_yx")
    raise DeepwaveValueError(
        f"viscoelastic only supports 2-D and 3-D models, got {ndim}-D."
    )


def _gsls_memory_names(ndim: int, n_mechanisms: int = 1) -> list[str]:
    return [f"{p}_{m}" for p in _gsls_prefixes(ndim) for m in range(n_mechanisms)]


def viscoelastic_wavefield_names(ndim: int, n_mechanisms: int = 1) -> list[str]:
    """Return ordered internal wavefield names for ``ndim``."""
    if ndim not in (2, 3):
        raise DeepwaveValueError(
            f"viscoelastic only supports 2-D and 3-D models, got {ndim}-D."
        )
    return _el_wf_names(ndim) + _gsls_memory_names(ndim, n_mechanisms)


def viscoelastic_public_wavefield_names(ndim: int, n_mechanisms: int = 1) -> list[str]:
    """Return ordered internal wavefield names for ``ndim``."""
    return viscoelastic_wavefield_names(ndim, n_mechanisms)


def viscoelastic_model_names(ndim: int) -> list[str]:
    """Return ordered internal model tensor names for ``ndim``."""
    if ndim == 3:
        return [
            "m1_k",
            "c2_k",
            "ar_k",
            "m1_2mu",
            "c2_2mu",
            "ar_s",
            "m1_mu_zy",
            "c2_mu_zy",
            "ar_s_zy",
            "m1_mu_zx",
            "c2_mu_zx",
            "ar_s_zx",
            "m1_mu_yx",
            "c2_mu_yx",
            "ar_s_yx",
            "buoyancy_z",
            "buoyancy_y",
            "buoyancy_x",
        ]
    if ndim == 2:
        return [
            "m1_k",
            "c2_k",
            "ar_k",
            "m1_2mu",
            "c2_2mu",
            "ar_s",
            "m1_mu_yx",
            "c2_mu_yx",
            "ar_s_yx",
            "buoyancy_y",
            "buoyancy_x",
        ]
    raise DeepwaveValueError(
        f"viscoelastic only supports 2-D and 3-D models, got {ndim}-D."
    )


def internal_model_grad_flags(
    model_requires_grad: Sequence[bool], ndim: int
) -> list[bool]:
    """Expand user model gradient flags to internal model slots."""
    lamb_rg, mu_rg, buoy_rg, qk_rg, qs_rg = model_requires_grad
    k_rg, s_rg = lamb_rg or mu_rg or qk_rg, mu_rg or qs_rg
    return (
        [k_rg, k_rg, qk_rg, s_rg, s_rg, qs_rg]
        + [s_rg, s_rg, qs_rg] * (3 if ndim == 3 else 1)
        + [buoy_rg] * ndim
    )


def _visco_slot_flags(
    k_rg: bool,
    s_rg: bool,
    b_rg: bool,
    ar_k_rg: bool,
    ar_s_rg: bool,
    ndim: int,
    n_mech: int,
) -> list[bool]:
    norm = (
        ([True] + [False] * (ndim - 1))
        if (k_rg and not s_rg)
        else [k_rg or s_rg] * ndim
    )
    n_sh = 3 if ndim == 3 else 1
    return (
        norm
        + [s_rg] * n_sh
        + [b_rg] * ndim
        + [ar_k_rg] * n_mech
        + [ar_s_rg] * ((2 + n_sh) * n_mech)
    )


def _internal_storage_slot_flags(
    models: Sequence[torch.Tensor], ndim: int, n_mechanisms: int = 1
) -> list[bool]:
    return _visco_slot_flags(
        models[0].requires_grad or models[1].requires_grad,
        models[3].requires_grad or models[4].requires_grad,
        models[-1].requires_grad,
        models[2].requires_grad,
        models[5].requires_grad,
        ndim,
        n_mechanisms,
    )


def storage_slot_flags(
    model_requires_grad: Sequence[bool], ndim: int, n_mechanisms: int = 1
) -> list[bool]:
    """Return backward storage slot flags for the requested model gradients."""
    lamb_rg, mu_rg, b_rg, qk_rg, qs_rg = model_requires_grad
    return _visco_slot_flags(
        lamb_rg or mu_rg or qk_rg,
        mu_rg or qs_rg,
        b_rg,
        qk_rg if n_mechanisms == 1 else False,
        qs_rg if n_mechanisms == 1 else False,
        ndim,
        n_mechanisms,
    )


def user_model_grad_flags(models: Sequence[torch.Tensor], ndim: int) -> list[bool]:
    """Return per-user-model gradient requirement flags."""
    del ndim
    return [
        models[0].requires_grad,
        models[3].requires_grad,
        models[-1].requires_grad,
        models[1].requires_grad or models[2].requires_grad,
        models[4].requires_grad or models[5].requires_grad,
    ]


def viscoelastic_auxiliary_state_names(ndim: int, n_mechanisms: int = 1) -> list[str]:
    """Return public auxiliary-state field names folded into ``AuxiliaryState``."""
    return [
        *elastic_auxiliary_state_names(ndim),
        *_gsls_memory_names(ndim, n_mechanisms),
    ]


def viscoelastic_pml_slab_axes(ndim: int) -> dict[str, int]:
    """Map C-PML memory-variable field names to their spatial damping axis."""
    return dict(elastic_pml_slab_axes(ndim))


def viscoelastic_output_names(ndim: int, n_mechanisms: int = 1) -> list[str]:
    """Return ordered public ``PropagatorOutput`` field names for ``ndim``."""
    return [
        *_engine.collapse_auxiliary_state_names(
            viscoelastic_wavefield_names(ndim, n_mechanisms),
            viscoelastic_auxiliary_state_names(ndim, n_mechanisms),
        ),
        *elastic_receiver_names(ndim),
    ]


def zero_edges_and_interiors(
    wavefields: list[torch.Tensor],
    ndim: int,
    fd_pad: int,
    fd_pad_list: list[int],
    pml_width: list[int],
    n_mechanisms: int = 1,
    interior: bool = True,
    mpml: bool = False,
    *,
    stack_gsls: bool = True,
    **_kwargs: Any,
) -> None:
    """Zero staggered half-grid edges and PML memory-variable interiors."""
    n_e = len(_el_wf_names(ndim))
    zero_elastic_wavefields(
        wavefields[:n_e],
        ndim,
        fd_pad,
        fd_pad_list,
        pml_width,
        interior=interior,
        mpml=mpml,
    )
    n_gsls = len(wavefields) - n_e
    if n_gsls > 0:
        n_normal = 3 * n_mechanisms
        for k in range(n_normal, n_gsls):
            fam = (k - n_normal) // n_mechanisms
            half = (
                [True, True]
                if ndim == 2
                else [fam in (0, 1), fam in (0, 2), fam in (1, 2)]
            )
            w = wavefields[n_e + k]
            for dim in range(ndim):
                if half[dim]:
                    w = _physics.zero_edge(w, fd_pad, dim)
            wavefields[n_e + k] = w
    if stack_gsls:
        n_tot = len(_gsls_prefixes(ndim)) * n_mechanisms
        stack = torch.stack(wavefields[n_e : n_e + n_tot]).contiguous()
        for idx in range(n_tot):
            wavefields[n_e + idx] = stack[idx]


def _viscoelastic_grad_model_batched(
    models: list[torch.Tensor], ndim: int, n_mechanisms: int = 1
) -> list[bool]:
    ar_idx = (2, 5, 8, 11, 14) if ndim == 3 else (2, 5, 8)
    c2_idx = (1, 4, 7, 10, 13) if ndim == 3 else (1, 4, 7)
    return [
        (m.ndim == ndim + 2 and m.shape[0] > 1)
        if i in c2_idx
        else (
            False
            if (i in ar_idx and n_mechanisms > 1)
            else (m.ndim == ndim + 1 and m.shape[0] > 1)
        )
        for i, m in enumerate(models)
    ]


SPEC = _engine.PropagatorSpec(
    name="viscoelastic",
    status="experimental",
    ndims=(2, 3),
    source_channels=_engine.pressure_rate_velocity_channels,
    receiver_channels=_engine.pressure_velocity_channels,
    supported_options=frozenset(
        {"mpml_fraction", "q_freq", "q_n_mechanisms", "q_band"}
    ),
    staggered=True,
    model_names=viscoelastic_model_names,
    wavefield_names=viscoelastic_wavefield_names,
    n_source_types=lambda ndim: ndim + 1,
    n_receiver_types=lambda ndim: ndim + 1,
    output_names=viscoelastic_output_names,
    auxiliary_state_names=viscoelastic_auxiliary_state_names,
    public_wavefield_names=viscoelastic_public_wavefield_names,
    pml_slab_axes=viscoelastic_pml_slab_axes,
    core=_engine.CoreFamily.ELASTIC,
    zero_wavefields=zero_edges_and_interiors,
    storage_slot_flags_fn=_internal_storage_slot_flags,
    grad_model_batched_fn=_viscoelastic_grad_model_batched,
)


def _stagger_inv_q_2d_corners(inv_q: torch.Tensor, d1: int, d2: int) -> torch.Tensor:
    # Use narrow+cat shifting rather than index_select: PyTorch 2.6 CPU
    # Inductor miscompiles fused index_select backward on 3-mechanism 2-D
    # viscoelastic models, silently corrupting q_s.grad by 15%--132%.
    def _shift_avg(t: torch.Tensor, dim: int) -> torch.Tensor:
        sz = t.shape[dim]
        if sz <= 1:
            return t
        shifted = torch.cat(
            (t.narrow(dim, 1, sz - 1), t.narrow(dim, sz - 1, 1)), dim=dim
        )
        return 0.5 * (t + shifted)

    return _shift_avg(_shift_avg(inv_q, d1), d2)


def _normalize_c2_layout(c2: torch.Tensor, ndim: int, n_mech: int) -> torch.Tensor:
    if n_mech == 1:
        return (
            c2.unsqueeze(0).unsqueeze(0).contiguous()
            if c2.ndim == ndim
            else c2.unsqueeze(1).contiguous()
        )
    return (
        c2.unsqueeze(0).contiguous()
        if c2.ndim == ndim + 1
        else c2.movedim(0, 1).contiguous()
    )


def _align_batch_dim(tensors: list[torch.Tensor], ndim: int) -> list[torch.Tensor]:
    prom = [t.unsqueeze(0) if t.ndim == ndim else t for t in tensors]
    bat = [t.shape[0] for t in prom if t.shape[0] > 1]
    if not bat:
        return [t.contiguous() for t in prom]
    return [
        t.expand(bat[0], *t.shape[1:]).contiguous()
        if t.shape[0] == 1
        else t.contiguous()
        for t in prom
    ]


def prepare_parameters(
    lamb: torch.Tensor,
    mu: torch.Tensor,
    buoyancy: torch.Tensor,
    q_k: torch.Tensor,
    q_s: torch.Tensor,
    dt: float,
    omega0: float,
    q_n_mechanisms: int = 1,
    q_band: tuple[float, float] | None = None,
    *,
    check_inputs: bool = True,
) -> list[torch.Tensor]:
    """Compute internal constitutive parameters from user material models."""
    ndim = lamb.ndim - 1
    stag = prepare_elastic_parameters(mu, buoyancy)
    shear_pairs = (
        [(stag[0], -3, -2), (stag[1], -3, -1), (stag[2], -2, -1)]
        if ndim == 3
        else [(stag[0], -2, -1)]
    )
    buoys = stag[-ndim:]
    k3d = lamb + (2.0 / 3.0) * mu
    inv_qk = torch.where(
        k3d != 0, 1.0 / torch.where(k3d != 0, q_k, torch.ones_like(q_k)), 0.0
    )
    inv_qs = torch.where(
        mu != 0, 1.0 / torch.where(mu != 0, q_s, torch.ones_like(q_s)), 0.0
    )
    k3d_a, inv_qk_a = _align_batch_dim([k3d, inv_qk], ndim)
    s_base = _align_batch_dim([mu, inv_qs, *(p[0] for p in shear_pairs)], ndim)
    mu_a, inv_qs_a, shear_mus = s_base[0], s_base[1], s_base[2:]

    def _pack_sls(mod: torch.Tensor, iq: torch.Tensor) -> list[torch.Tensor]:
        m1, c2, ar = _physics.sls_coefficients_from_inv_q(
            mod,
            iq,
            dt,
            omega0,
            q_n_mechanisms,
            q_band,
            compact_ar=True,
            check_inputs=check_inputs,
        )
        return [
            m1.contiguous(),
            _normalize_c2_layout(c2, ndim, q_n_mechanisms),
            ar.contiguous(),
        ]

    out = _pack_sls(k3d_a, inv_qk_a) + _pack_sls(2.0 * mu_a, inv_qs_a)
    for mu_ij, (_, d1, d2) in zip(shear_mus, shear_pairs, strict=True):
        iq_ij = torch.where(
            mu_ij != 0, _stagger_inv_q_2d_corners(inv_qs_a, d1, d2), 0.0
        )
        out.extend(_pack_sls(mu_ij, iq_ij))
    return out + _align_batch_dim(list(buoys), ndim)


def _compute_unrelaxed_speeds(
    lamb: torch.Tensor,
    mu: torch.Tensor,
    buoyancy: torch.Tensor,
    q_k: torch.Tensor,
    q_s: torch.Tensor,
    q_n_mechanisms: int,
    q_band: tuple[float, float] | None,
    accuracy: Accuracy,
    courant_number: float | None,
    grid_spacing: list[float],
) -> tuple[float, float]:
    compiling = _engine.torch_is_compiling()
    for q_name, q_t in (("q_k", q_k), ("q_s", q_s)):
        if not compiling and _engine.values_readable(q_t) and not bool((q_t > 0).all()):
            raise DeepwaveValueError(
                f"viscoelastic: {q_name} must be positive; +inf denotes the lossless "
                "limit."
            )
    ndim = len(grid_spacing)
    ld = lamb.detach().to(torch.float64)
    md = mu.detach().to(torch.float64)
    bd = buoyancy.detach().to(torch.float64)
    qkd = q_k.detach().to(torch.float64)
    qsd = q_s.detach().to(torch.float64)
    k3d = ld + (2.0 / 3.0) * md
    fk = _physics.unrelaxed_factor(
        torch.where(k3d != 0, qkd, float("inf")),
        q_n_mechanisms,
        q_band,
    )
    fs = _physics.unrelaxed_factor(
        torch.where(md != 0, qsd, float("inf")),
        q_n_mechanisms,
        q_band,
    )
    m_unrel = k3d.abs() * fk + (4.0 / 3.0) * md.abs() * fs
    lamb_unrel = k3d * fk - (2.0 / 3.0) * md * fs
    normal_bound = m_unrel + (ndim - 1) * lamb_unrel.abs()
    vp_unrel = (m_unrel * bd.abs()).sqrt()
    if (
        not compiling
        and _engine.values_readable(vp_unrel)
        and not bool(torch.isfinite(vp_unrel).all())
    ):
        raise DeepwaveValueError(
            "viscoelastic: unrelaxed P-wave speed is non-finite. Check lamb, mu, "
            "buoyancy, q_k, and q_s."
        )
    vp_rel, vs_rel = (
        ((ld + 2.0 * md).abs() * bd.abs()).sqrt(),
        (md.abs() * bd.abs()).sqrt(),
    )
    inf_v = vp_rel.new_full((), float("inf"))
    vp_max_t = vp_unrel.amax() if vp_unrel.numel() > 0 else vp_unrel.new_zeros(())
    min_vs_t = torch.where(vs_rel > 0, vs_rel, inf_v).amin()
    min_vp_t = torch.where(vp_rel > 0, vp_rel, inf_v).amin()
    min_rel_t = torch.where(min_vs_t < float("inf"), min_vs_t, min_vp_t)
    vp_unrel_max, min_v = _engine.read_scalar_pair(vp_max_t, min_rel_t)

    # Match prepare_parameters' staggered shear stiffness exactly: 4-corner
    # harmonic mean of mu multiplied by the unrelaxed factor of the 4-corner
    # arithmetic mean of 1/q_s.
    from deepwave._engine.survey_prep import _harmonic_mean_4pt_bound

    inv_qs = torch.where(
        md != 0, 1.0 / torch.where(md != 0, qsd, torch.ones_like(qsd)), 0.0
    )
    pairs = [(0, 1), (0, 2), (1, 2)] if ndim == 3 else [(0, 1)]
    shear_stiffnesses: list[tuple[int, int, torch.Tensor]] = []
    for d1, d2 in pairs:
        mu_ij = _harmonic_mean_4pt_bound(md, d1, d2, ndim)
        iq_ij = _stagger_inv_q_2d_corners(
            inv_qs, inv_qs.ndim - ndim + d1, inv_qs.ndim - ndim + d2
        )
        q_ij = torch.where(
            (mu_ij != 0) & (iq_ij > 0),
            1.0 / torch.where(iq_ij > 0, iq_ij, torch.ones_like(iq_ij)),
            float("inf"),
        )
        shear_stiffnesses.append(
            (d1, d2, mu_ij * _physics.unrelaxed_factor(q_ij, q_n_mechanisms, q_band))
        )

    max_vel = _physics.elastic_stability_speed(
        normal_bound,
        bd.abs(),
        accuracy,
        float(vp_unrel_max),
        courant_number=courant_number,
        material_models=[lamb, mu, buoyancy, q_k, q_s],
        grid_spacing=grid_spacing,
        shear_stiffnesses=shear_stiffnesses,
    )
    min_vel = float(min_v) if min_v < float("inf") else 0.0
    return min_vel, max_vel


def update_stresses(
    models: list[torch.Tensor],
    velocities: list[torch.Tensor],
    normal_stresses: list[torch.Tensor],
    shear_stresses: list[list[torch.Tensor]],
    v_mem_normal: list[torch.Tensor],
    v_mem_shear: list[list[torch.Tensor]],
    r_mem: list[torch.Tensor],
    pml_profiles: list[torch.Tensor],
    grid_spacing: list[float],
    dt: float,
    accuracy: int,
    n_mechanisms: int,
) -> tuple[
    list[torch.Tensor],
    list[list[torch.Tensor]],
    list[torch.Tensor],
    list[list[torch.Tensor]],
    list[torch.Tensor],
]:
    """Advance stress components and integer-grid PML memory variables by one step."""
    ndim = len(grid_spacing)
    dvxdx, dvxdy, new_vmn, new_vms = _physics.velocity_strain_rates(
        velocities,
        list(v_mem_normal),
        [list(row) for row in v_mem_shear],
        pml_profiles,
        grid_spacing,
        accuracy,
    )
    m1_k, c2_k, ar_k, m1_2mu, c2_2mu, ar_s = models[:6]
    theta, half_dt = sum(dvxdx[1:], dvxdx[0]), 0.5 * dt
    new_r: list[torch.Tensor] = []
    bulk_inc = dt * m1_k * theta + half_dt * _physics.step_gsls_family(
        r_mem, 0, n_mechanisms, ar_k, c2_k, theta, new_r
    )
    e0, e1 = dvxdx[0] - theta / 3.0, dvxdx[1] - theta / 3.0
    r0 = _physics.step_gsls_family(
        r_mem, n_mechanisms, n_mechanisms, ar_s, c2_2mu, e0, new_r
    )
    r1 = _physics.step_gsls_family(
        r_mem, 2 * n_mechanisms, n_mechanisms, ar_s, c2_2mu, e1, new_r
    )
    new_normal = [
        normal_stresses[0] + bulk_inc + dt * m1_2mu * e0 + half_dt * r0,
        normal_stresses[1] + bulk_inc + dt * m1_2mu * e1 + half_dt * r1,
    ]
    if ndim == 3:
        new_normal.append(
            normal_stresses[2]
            + bulk_inc
            - dt * m1_2mu * (e0 + e1)
            - half_dt * (r0 + r1)
        )
    pairs = [(0, 1), (0, 2), (1, 2)] if ndim == 3 else [(0, 1)]
    new_shear = [list(row) for row in shear_stresses]
    for p_idx, (d1, d2) in enumerate(pairs):
        s_ij, mb = dvxdy[d1][d2] + dvxdy[d2][d1], 6 + 3 * p_idx
        r_sum = _physics.step_gsls_family(
            r_mem,
            (3 + p_idx) * n_mechanisms,
            n_mechanisms,
            models[mb + 2],
            models[mb + 1],
            s_ij,
            new_r,
        )
        new_shear[d1][d2] = new_shear[d2][d1] = (
            shear_stresses[d1][d2] + dt * models[mb] * s_ij + half_dt * r_sum
        )
    return new_normal, new_shear, new_vmn, new_vms, new_r


_update_v_cache = _engine.StepCache(update_velocities)
_update_s_cache = _engine.StepCache(update_stresses)


def _viscoelastic_eager(
    cfg: _engine.PropagatorConfig,
    pml_profiles: list[torch.Tensor],
    models: list[torch.Tensor],
    source_amplitudes: list[torch.Tensor],
    sources_i: list[torch.Tensor],
    receivers_i: list[torch.Tensor],
    wavefields: list[torch.Tensor],
    *,
    extra_models: Sequence[torch.Tensor] = (),
    backend: str = "eager",
) -> tuple[torch.Tensor, ...]:
    del extra_models
    ctx, wfs = _engine.prepare_eager_context(
        SPEC,
        cfg,
        backend,
        models,
        source_amplitudes,
        sources_i,
        receivers_i,
        wavefields,
    )
    ndim, n_mech, n_e = ctx.ndim, cfg.n_mechanisms, len(_el_wf_names(ctx.ndim))
    v, ns, ss, vmn, vms, smn, sms = unpack_elastic_wavefields(wfs[:n_e], ndim)
    r_mem = list(wfs[n_e:])
    wf_names, cb_models = (
        viscoelastic_wavefield_names(ndim, n_mech),
        dict(zip(viscoelastic_model_names(ndim), models, strict=True)),
    )
    uv, us = _update_v_cache.resolve(backend), _update_s_cache.resolve(backend)
    gs, boundary, sr = list(cfg.grid_spacing), list(cfg.boundary), cfg.step_ratio

    for step in range(cfg.nt // sr):
        _engine.maybe_invoke_eager_callback(
            ctx,
            step,
            wf_names,
            [*pack_elastic_wavefields(v, ns, ss, vmn, vms, smn, sms, ndim), *r_mem],
            cb_models,
            step_ratio=sr,
        )
        for inner in range(sr):
            t = step * sr + inner
            if ctx.has_boundary:
                ns, ss = _physics.fill_elastic_stress_boundary(
                    ns, ss, boundary, ctx.fd_pad
                )
            for dim in range(ndim):
                _engine.record_receiver(ctx, dim, t, v[dim])
            _engine.record_receiver_sum(ctx, ndim, t, ns)
            v, smn, sms = uv(
                models, ns, ss, v, smn, sms, pml_profiles, gs, cfg.dt, cfg.accuracy
            )
            v = [_engine.inject_source(ctx, dim, t, v[dim]) for dim in range(ndim)]
            if ctx.has_boundary:
                v = _physics.fill_elastic_velocity_boundary(v, boundary, ctx.fd_pad)
            ns, ss, vmn, vms, r_mem = us(
                models,
                v,
                ns,
                ss,
                vmn,
                vms,
                r_mem,
                pml_profiles,
                gs,
                cfg.dt,
                cfg.accuracy,
                n_mech,
            )
            ns = [_engine.inject_source(ctx, ndim, t, ns[dim]) for dim in range(ndim)]

    if ctx.has_boundary and cfg.nt > 0:
        ns, ss = _physics.fill_elastic_stress_boundary(ns, ss, boundary, ctx.fd_pad)
        v = _physics.fill_elastic_velocity_boundary(list(v), boundary, ctx.fd_pad)
    return _engine.finalize_eager_outputs(
        ctx, [*pack_elastic_wavefields(v, ns, ss, vmn, vms, smn, sms, ndim), *r_mem]
    )


_pre_validate_gsls = _physics.make_pre_validate_gsls("viscoelastic")


def _run_viscoelastic(
    front: _engine.FrontEndInputs,
    model_dict: dict[str, Any],
    grid_spacing: Any,
    dt: float,
    opts: dict[str, Any],
) -> PropagatorOutput:
    lamb, mu, buoyancy, q_k, q_s = (model_dict[k] for k in USER_MODEL_NAMES)
    ndim = front.ndim
    mpml_fraction = _engine.validate_mpml_fraction(
        "viscoelastic", opts["mpml_fraction"], ndim
    )
    q_freq, q_n_mechanisms, q_band = (
        opts["q_freq"],
        opts["q_n_mechanisms"],
        opts["q_band"],
    )

    rwf = front.resolved_wavefields
    src_amps_in, src_locs_in, rec_locs_in, offsets = _extract_elastic_channels(
        front.channels, ndim
    )

    accuracy_res = _engine.set_accuracy(opts["accuracy"])
    if (
        (_engine.torch_is_compiling() or not front.check_inputs)
        and front.max_vel is not None
    ) or not all(_engine.values_readable(p) for p in (lamb, mu, buoyancy, q_k, q_s)):
        if front.max_vel is None:
            raise _engine.max_vel_unreadable_error("viscoelastic")
        max_model_vel, min_vel = float(front.max_vel), 0.0
    else:
        min_vel, max_model_vel = _compute_unrelaxed_speeds(
            lamb,
            mu,
            buoyancy,
            q_k,
            q_s,
            q_n_mechanisms,
            q_band,
            accuracy_res,
            opts["courant_number"],
            _engine.set_grid_spacing(grid_spacing, ndim, "viscoelastic"),
        )
        if front.max_vel is not None:
            _engine.validate_unrelaxed_max_vel(
                "viscoelastic",
                front.max_vel,
                max_model_vel,
                speed_label="unrelaxed P-wave speed",
            )

    fd_pad = [accuracy_res // 2, accuracy_res // 2 - 1] * ndim
    setup = _engine.setup_from_opts(
        SPEC,
        front,
        grid_spacing,
        dt,
        {**opts, "accuracy": accuracy_res},
        models=[lamb, mu, buoyancy, q_k, q_s],
        model_pad_modes=["replicate"] * 5,
        model_names=list(USER_MODEL_NAMES),
        initial_wavefields=[
            rwf[n] for n in viscoelastic_wavefield_names(ndim, q_n_mechanisms)
        ],
        source_amplitudes_in=src_amps_in,
        source_locations_in=src_locs_in,
        receiver_locations_in=rec_locs_in,
        source_offsets=offsets,
        receiver_offsets=offsets,
        min_nonzero_model_vel=min_vel,
        max_model_vel=max_model_vel,
        fd_pad=fd_pad,
        staggered_velocity_offset=0,
        warn_zero_width_face=False,
        q_n_mechanisms=q_n_mechanisms,
    )
    q_freq_res = (
        q_freq
        if q_freq is not None
        else (math.sqrt(q_band[0] * q_band[1]) if q_band is not None else 1.0)
    )
    lamb_s, mu_s, bu_s, qk_s, qs_s = setup.models
    models = prepare_parameters(
        lamb_s,
        mu_s,
        bu_s,
        qk_s,
        qs_s,
        setup.dt,
        2.0 * math.pi * q_freq_res,
        q_n_mechanisms,
        q_band,
        check_inputs=front.check_inputs,
    )
    _engine.warn_zero_width_buoyancy_faces(
        front.check_inputs,
        opts["boundary"],
        setup.pml_width,
        setup.models[2],
        ndim,
        "viscoelastic",
    )
    model_shape = models[0].shape[-ndim:]
    scaled_sources = _scale_elastic_sources(setup, models[-ndim:], model_shape, ndim)
    pml_profiles = _physics.build_pml_profiles(
        True, setup, fd_pad, model_shape, mpml_fraction=mpml_fraction
    )
    return _engine.finalize_from_opts(
        SPEC,
        front,
        setup,
        dt,
        opts,
        models=models,
        source_amplitudes=scaled_sources,
        pml_profiles=pml_profiles,
        eager_fn=_viscoelastic_eager,
        mpml_fraction=mpml_fraction,
        q_freq=q_freq,
        q_n_mechanisms=q_n_mechanisms,
        q_band=q_band,
        output_names_override=viscoelastic_output_names(ndim, q_n_mechanisms),
        state_names_override=viscoelastic_public_wavefield_names(ndim, q_n_mechanisms),
        fold_names_override=viscoelastic_auxiliary_state_names(ndim, q_n_mechanisms),
        model_batched_override=tuple(
            _viscoelastic_grad_model_batched(models, ndim, q_n_mechanisms)
        ),
        postprocess_outputs=lambda outs: _reorder_elastic_outputs(outs, ndim),
    )


@_engine.propagator(
    SPEC,
    required_models=("lamb", "mu", "buoyancy", "q_k", "q_s"),
    model_docs={
        "lamb": (
            "Relaxed (zero-frequency) first Lamé parameter. See "
            ":func:`deepwave.attenuation.response` for dispersion at ``q_freq``."
        ),
        "mu": (
            "Relaxed (zero-frequency) shear modulus. See "
            ":func:`deepwave.attenuation.response` for dispersion at ``q_freq``."
        ),
        "buoyancy": "Inverse density ``1 / rho`` (``0`` denotes vacuum).",
        "q_k": "Bulk quality factor ``Q_K > 0`` (``+inf`` for lossless).",
        "q_s": "Shear quality factor ``Q_S > 0`` (``+inf`` for lossless).",
    },
    run_physics=_run_viscoelastic,
    pre_validate=_pre_validate_gsls,
)
def viscoelastic(
    lamb: torch.Tensor,
    mu: torch.Tensor,
    buoyancy: torch.Tensor,
    q_k: torch.Tensor,
    q_s: torch.Tensor,
    grid_spacing: float | Sequence[float],
    dt: float,
    **options: Unpack[ViscoelasticOptions],
) -> PropagatorOutput:
    """Propagate the 2-D/3-D constant-Q GSLS viscoelastic wave equation."""
    raise DeepwaveNotImplementedError  # pragma: no cover


class Viscoelastic(_engine.PropagatorModule):
    """``nn.Module`` wrapper for :func:`viscoelastic` wave propagation."""

    _spec = SPEC
    _functional = staticmethod(viscoelastic)

    if TYPE_CHECKING:

        def __init__(
            self,
            lamb: torch.Tensor,
            mu: torch.Tensor,
            buoyancy: torch.Tensor,
            q_k: torch.Tensor,
            q_s: torch.Tensor,
            grid_spacing: float | Sequence[float],
            *,
            requires_grad: bool | Sequence[str] | None = None,
            lamb_requires_grad: bool | None = None,
            mu_requires_grad: bool | None = None,
            buoyancy_requires_grad: bool | None = None,
            q_k_requires_grad: bool | None = None,
            q_s_requires_grad: bool | None = None,
            storage: StorageLike = ...,
            storage_mode: StorageMode | None = None,
            storage_path: StoragePath | None = None,
            storage_compression: bool | None = None,
        ) -> None:
            """Initialise the propagator module."""
            ...

        def forward(
            self, dt: float, **options: Unpack[ViscoelasticOptions]
        ) -> PropagatorOutput:
            """Run forward propagation."""
            ...

        def __call__(
            self, dt: float, **options: Unpack[ViscoelasticOptions]
        ) -> PropagatorOutput:
            """Call :meth:`forward`."""
            ...
