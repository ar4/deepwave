"""Rigorous verification of compact live per-axis C-PML slabs (DwPmlSlab).

Verifies:
1. Exact compiled-vs-eager float64 parity (forward + reverse gradients) across
   all 10 propagators in 2-D and 3-D, including symmetric, asymmetric, and
   zero-face ``pml_width`` on CPU and CUDA.
2. Live VRAM reduction on 3-D scalar, acoustic, and elastic propagations and
   strictly compact internal storage inside ``AuxiliaryState._tensors``.
3. Lazy differentiable expansion on ``AuxiliaryState.__getitem__``/``as_dict``
   plus logical ``shape``/``field_shapes`` and cross-backend compatibility.
4. Differentiable continuations (compiled->compiled, compiled->eager,
   eager->compiled), Born JVP, double-backward HVP, ``vmap`` (including
   ``batch_size=0``), ``torch.compile``, and segmented checkpointing.
"""

from __future__ import annotations

import pytest
import torch
from helpers import assert_strict_parity, build_propagator_problem, primary_receiver

import deepwave
from deepwave._engine.spec import propagator_spec
from deepwave._engine.storage_plan import plan_pml_slabs

DEVICES = ["cpu"] + (
    [pytest.param("cuda", marks=pytest.mark.gpu)] if torch.cuda.is_available() else []
)


def _make_inputs(
    prop_name: str,
    ndim: int,
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype = torch.float64,
    device: str = "cpu",
    nt: int = 7,
    n_shots: int = 2,
) -> tuple[list[torch.Tensor], dict[str, object]]:
    pos, kw_models, kw = build_propagator_problem(
        prop_name,
        ndim,
        device,
        shape=shape,
        nt=nt,
        n_shots=n_shots,
        dtype=dtype,
        pml_freq=5.0,
        q_freq=25.0,
        max_vel=2500.0,
        channel_mode="axis",
        amp_scale=1e-2,
        requires_grad=True,
        seed=1234,
    )
    kw.pop("pml_width")
    kw.pop("accuracy")
    kw["grid_spacing"] = 10.0
    kw["dt"] = 0.001
    return pos, {**kw, **kw_models}


def _clone_leaf(obj: object) -> object:
    if isinstance(obj, torch.Tensor) and obj.requires_grad:
        return obj.detach().clone().requires_grad_(True)
    return obj


def _leaf_list(
    models: list[torch.Tensor], kwargs: dict[str, object]
) -> list[torch.Tensor]:
    leaves = [m for m in models if m.requires_grad]
    leaves.extend(
        v for v in kwargs.values() if isinstance(v, torch.Tensor) and v.requires_grad
    )
    return leaves


@pytest.mark.parametrize(
    "prop_name",
    [
        "scalar",
        "scalar_born",
        "acoustic",
        "acoustic_born",
        "acoustic_vti",
        "viscoacoustic",
        "elastic",
        "elastic_born",
        "elastic_vti",
        "viscoelastic",
    ],
)
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("device", DEVICES)
def test_compact_pml_slabs_exact_parity_all_propagators(
    prop_name: str, ndim: int, device: str
) -> None:
    """Compact C-PML slabs match eager autograd to <= 1e-12 in f64."""
    # Grid large enough to guarantee non-zero interior shift along every axis.
    shape = (26, 28) if ndim == 2 else (24, 24, 24)
    pml_width = [0, 3, 2, 4] if ndim == 2 else [0, 3, 2, 3, 3, 2]
    no_free = ("acoustic_vti", "elastic", "elastic_born", "elastic_vti", "viscoelastic")
    face0 = "pml" if prop_name in no_free else "free"
    if face0 == "pml":
        pml_width[0] = 2
    boundary = (
        [face0, "pml", "pml", "pml"]
        if ndim == 2
        else [face0, "pml", "pml", "pml", "pml", "pml"]
    )
    prop = getattr(deepwave, prop_name)

    m_c, kw_c = _make_inputs(prop_name, ndim, shape, device=device)
    m_e = [m.detach().clone().requires_grad_(True) for m in m_c]
    kw_e = {k: _clone_leaf(v) for k, v in kw_c.items()}

    out_c = prop(
        *m_c, pml_width=pml_width, boundary=boundary, backend="compiled", **kw_c
    )
    out_e = prop(*m_e, pml_width=pml_width, boundary=boundary, backend="eager", **kw_e)

    # Verify internal compact storage actually activated on PML fields.
    aux_c = out_c.auxiliary_state
    aux_e = out_e.auxiliary_state
    assert aux_c.compatible_with(aux_e)
    assert aux_c.shape == aux_e.shape
    assert aux_c.field_shapes == aux_e.field_shapes
    assert aux_c._slab_axes is not None
    spec = propagator_spec(prop_name)
    pub_map = spec.public_state_name_map(ndim)
    slab_pub = {pub_map[k] for k in spec.pml_slab_axes(ndim)}
    assert any(aux_c._tensors[k].numel() < aux_e._tensors[k].numel() for k in slab_pub)

    # Compare every top-level output and every lazily-expanded auxiliary field.
    loss_c = torch.zeros((), dtype=torch.float64, device=device)
    loss_e = torch.zeros((), dtype=torch.float64, device=device)
    gen = torch.Generator(device="cpu").manual_seed(99)
    dict_c, dict_e = out_c.as_dict(), out_e.as_dict()

    for k in dict_c:
        vc, ve = dict_c[k], dict_e[k]
        if isinstance(vc, deepwave.AuxiliaryState):
            for ak in vc.names:
                t_comp, t_eager = vc[ak], ve[ak]
                assert_strict_parity(
                    t_comp, t_eager, rtol=1e-11, label=f"{prop_name}/aux/{ak}"
                )
                w = torch.randn(t_comp.shape, dtype=torch.float64, generator=gen).to(
                    device
                )
                loss_c = loss_c + (t_comp * w).sum()
                loss_e = loss_e + (t_eager * w).sum()
        else:
            assert_strict_parity(vc, ve, rtol=1e-11, label=f"{prop_name}/out/{k}")
            w = torch.randn(vc.shape, dtype=torch.float64, generator=gen).to(device)
            loss_c = loss_c + (vc * w).sum()
            loss_e = loss_e + (ve * w).sum()

    grads_c = torch.autograd.grad(loss_c, _leaf_list(m_c, kw_c))
    grads_e = torch.autograd.grad(loss_e, _leaf_list(m_e, kw_e))
    for gi, (gc, ge) in enumerate(zip(grads_c, grads_e, strict=True)):
        assert_strict_parity(gc, ge, rtol=1e-11, label=f"{prop_name}/grad[{gi}]")


@pytest.mark.parametrize("prop_name", ["scalar", "acoustic", "elastic"])
@pytest.mark.parametrize("device", DEVICES)
def test_compact_pml_continuations_and_cross_backend(
    prop_name: str, device: str
) -> None:
    """Differentiable continuations match single-run eager across all backend pairs.

    Places the source near the low-edge PML (``[2, 2]``) and runs ``nt=14``
    (split at ``t=7``) so the PML slab auxiliary fields are strictly non-zero
    at both the continuation boundary and the end of the run (do not move the
    source back to the domain centre or reduce ``nt``).
    """
    shape = (24, 24)
    pml_width = [4, 4, 4, 4]
    prop = getattr(deepwave, prop_name)

    def _near_pml_inputs() -> tuple[list[torch.Tensor], dict[str, object]]:
        ms, kw = _make_inputs(prop_name, 2, shape, device=device, nt=14)
        sl_key = next(k for k in kw if k.startswith("source_locations"))
        rl_key = next(k for k in kw if k.startswith("receiver_locations"))
        kw[sl_key] = torch.tensor([[[2, 2]], [[2, 3]]], dtype=torch.long, device=device)
        kw[rl_key] = torch.tensor([[[3, 4]], [[4, 3]]], dtype=torch.long, device=device)
        return ms, kw

    m_full, kw_full = _near_pml_inputs()
    out_ref = prop(*m_full, pml_width=pml_width, backend="eager", **kw_full)
    ref_rec = primary_receiver(out_ref)
    assert ref_rec.abs().max().item() > 0.0
    ref_grads = torch.autograd.grad(ref_rec.pow(2).sum(), _leaf_list(m_full, kw_full))
    assert ref_grads[0].abs().max().item() > 0.0

    for b1, b2 in (
        ("compiled", "compiled"),
        ("compiled", "eager"),
        ("eager", "compiled"),
    ):
        m, kw = _near_pml_inputs()
        src_key = next(k for k in kw if k.startswith("source_amplitudes"))
        src_full = kw[src_key]
        assert isinstance(src_full, torch.Tensor)
        kw1 = {**kw, src_key: src_full[..., :7]}
        kw2 = {**kw, src_key: src_full[..., 7:]}
        out1 = prop(*m, pml_width=pml_width, backend=b1, **kw1)
        # Confirm compact PML memory fields are genuinely non-zero at the split.
        assert any(
            out1.auxiliary_state[k].abs().max().item() > 0.0
            for k in out1.auxiliary_state.names
        ), f"{prop_name}/{b1}: vacuous zero PML slabs at continuation split"
        out2 = prop(*m, pml_width=pml_width, initial_state=out1, backend=b2, **kw2)
        rec = torch.cat([primary_receiver(out1), primary_receiver(out2)], dim=-1)
        assert_strict_parity(
            rec,
            ref_rec,
            rtol=1e-11,
            require_nonzero=True,
            label=f"cont/{prop_name}/rec",
        )
        grads = torch.autograd.grad(rec.pow(2).sum(), _leaf_list(m, kw))
        for gi, (g, gr) in enumerate(zip(grads, ref_grads, strict=True)):
            assert_strict_parity(
                g,
                gr,
                rtol=1e-11,
                require_nonzero=True,
                label=f"cont/{prop_name}/{b1}->{b2}/g[{gi}]",
            )


@pytest.mark.parametrize("prop_name", ["scalar", "acoustic", "elastic"])
@pytest.mark.parametrize("device", DEVICES)
def test_compact_pml_jvp_hvp_vmap_and_checkpointing(
    prop_name: str, device: str
) -> None:
    """JVP, HVP (create_graph=True), vmap, and checkpointing work with compact slabs."""
    shape = (24, 24)
    pml_width = [3, 3, 3, 3]
    prop = getattr(deepwave, prop_name)

    # 1. HVP (double backward)
    m_c, kw_c = _make_inputs(prop_name, 2, shape, device=device, nt=6, n_shots=1)
    m_e = [m.detach().clone().requires_grad_(True) for m in m_c]
    kw_e = {k: _clone_leaf(v) for k, v in kw_c.items()}
    out_c = prop(*m_c, pml_width=pml_width, backend="compiled", **kw_c)
    out_e = prop(*m_e, pml_width=pml_width, backend="eager", **kw_e)
    rec_c = primary_receiver(out_c)
    rec_e = primary_receiver(out_e)
    assert rec_e.abs().max().item() > 0.0
    g1_c = torch.autograd.grad(rec_c.pow(2).sum(), m_c[0], create_graph=True)[0]
    g1_e = torch.autograd.grad(rec_e.pow(2).sum(), m_e[0], create_graph=True)[0]
    vec = torch.ones_like(m_c[0])
    hvp_c = torch.autograd.grad((g1_c * vec).sum(), m_c[0])[0]
    hvp_e = torch.autograd.grad((g1_e * vec).sum(), m_e[0])[0]
    assert_strict_parity(
        hvp_c, hvp_e, rtol=1e-10, require_nonzero=True, label=f"hvp/{prop_name}"
    )

    # 2. Forward-mode JVP
    def _fn(m0: torch.Tensor, *, backend: str) -> torch.Tensor:
        return primary_receiver(
            prop(m0, *m_c[1:], pml_width=pml_width, backend=backend, **kw_c)
        )

    dm0 = torch.ones_like(m_c[0]) * 5.0
    p_c, t_c = torch.func.jvp(
        lambda x: _fn(x, backend="compiled"), (m_c[0].detach(),), (dm0,)
    )
    p_e, t_e = torch.func.jvp(
        lambda x: _fn(x, backend="eager"), (m_c[0].detach(),), (dm0,)
    )
    assert_strict_parity(
        p_c, p_e, rtol=1e-11, require_nonzero=True, label=f"jvp_p/{prop_name}"
    )
    assert_strict_parity(
        t_c, t_e, rtol=1e-10, require_nonzero=True, label=f"jvp_t/{prop_name}"
    )

    # 3. vmap (batch_size=2 and batch_size=0)
    def _fn_vmap(m0: torch.Tensor, *, backend: str) -> torch.Tensor:
        return primary_receiver(
            prop(
                m0,
                *m_c[1:],
                pml_width=pml_width,
                backend=backend,
                check_inputs=False,
                **kw_c,
            )
        )

    m0_b = torch.stack([m_c[0].detach(), m_c[0].detach() * 1.02])
    vm_c = torch.func.vmap(lambda x: _fn_vmap(x, backend="compiled"))(m0_b)
    vm_e = torch.func.vmap(lambda x: _fn_vmap(x, backend="eager"))(m0_b)
    assert_strict_parity(
        vm_c, vm_e, rtol=1e-11, require_nonzero=True, label=f"vmap/{prop_name}"
    )
    vm_0 = torch.func.vmap(lambda x: _fn_vmap(x, backend="compiled"))(m0_b[:0])
    assert vm_0.shape[0] == 0

    # 4. Segmented checkpointing
    m_k, kw_k = _make_inputs(prop_name, 2, shape, device=device, nt=8, n_shots=1)
    out_k = prop(
        *m_k, pml_width=pml_width, checkpoint_segments=2, backend="compiled", **kw_k
    )
    m_k2 = [m.detach().clone().requires_grad_(True) for m in m_k]
    kw_k2 = {k: _clone_leaf(v) for k, v in kw_k.items()}
    out_k2 = prop(*m_k2, pml_width=pml_width, backend="compiled", **kw_k2)
    rec_k = primary_receiver(out_k)
    rec_k2 = primary_receiver(out_k2)
    assert_strict_parity(
        rec_k, rec_k2, rtol=1e-11, require_nonzero=True, label=f"ckpt_rec/{prop_name}"
    )
    rec_k.pow(2).sum().backward()
    rec_k2.pow(2).sum().backward()
    assert m_k[0].grad is not None
    assert m_k2[0].grad is not None
    assert_strict_parity(
        m_k[0].grad,
        m_k2[0].grad,
        rtol=1e-11,
        require_nonzero=True,
        label=f"ckpt_grad/{prop_name}",
    )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("prop_name", ["scalar", "acoustic", "elastic"])
def test_compact_pml_slabs_3d_gpu_vram_reduction(prop_name: str) -> None:
    """3-D live wavefield VRAM drops substantially with compact C-PML slabs."""
    shape = (96, 96, 96)
    pml_width = 10
    n_shots = 4
    prop = getattr(deepwave, prop_name)
    m, kw = _make_inputs(
        prop_name, 3, shape, dtype=torch.float32, device="cuda", nt=4, n_shots=n_shots
    )
    # Disable grads so we measure pure live wavefield VRAM (no history snapshots).
    m = [x.detach() for x in m]
    kw = {k: (v.detach() if isinstance(v, torch.Tensor) else v) for k, v in kw.items()}

    def _measure_peak(**extra: object) -> tuple[int, deepwave.PropagatorOutput]:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        out = prop(*m, pml_width=pml_width, backend="compiled", **kw, **extra)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - base
        return peak, out

    # Warm up allocator & CUDA context
    _measure_peak()
    peak_compact, out_compact = _measure_peak()
    # Callback disables compact slabs on the same path for an A/B baseline.
    peak_full, out_full = _measure_peak(forward_callback=lambda _s: None)

    ratio = peak_full / max(1, peak_compact)
    assert ratio >= 1.45, (
        f"{prop_name} 3-D live peak VRAM compact={peak_compact / 1e6:.1f} MB "
        f"vs full={peak_full / 1e6:.1f} MB (ratio={ratio:.2f}x)"
    )

    # Exact storage size check on returned AuxiliaryState._tensors
    spec = propagator_spec(prop_name)
    padded_n = shape[0] + 2 * pml_width + (3 if spec.staggered else 4)
    layout = plan_pml_slabs(spec, 3, (padded_n, padded_n, padded_n), 4, [pml_width] * 6)
    assert layout is not None
    raw_compact = sum(
        t.numel() * t.element_size()
        for t in out_compact.auxiliary_state._tensors.values()
    )
    raw_full = sum(
        t.numel() * t.element_size() for t in out_full.auxiliary_state._tensors.values()
    )
    assert raw_compact < raw_full * 0.35, (
        f"{prop_name} compact aux {raw_compact / 1e6:.1f} MB "
        f"vs full {raw_full / 1e6:.1f} MB"
    )
    del out_compact, out_full


@pytest.mark.parametrize("prop_name", ["scalar", "acoustic"])
def test_jvp_and_hvp_with_callback_match_eager(prop_name: str) -> None:
    """Born JVP and HVP match eager when forward_callback disables compact slabs."""
    shape = (24, 24)
    pml_width = [3, 3, 3, 3]
    prop = getattr(deepwave, prop_name)

    def _noop_cb(_state: object) -> None:
        return None

    m_c, kw_c = _make_inputs(prop_name, 2, shape, device="cpu", nt=5, n_shots=1)
    m_e = [m.detach().clone().requires_grad_(True) for m in m_c]
    kw_e = {k: _clone_leaf(v) for k, v in kw_c.items()}

    # JVP with forward_callback
    dm0 = torch.ones_like(m_c[0]) * 3.0
    p_c, t_c = torch.func.jvp(
        lambda x: prop(
            x,
            *m_c[1:],
            pml_width=pml_width,
            backend="compiled",
            forward_callback=_noop_cb,
            **kw_c,
        ),
        (m_c[0].detach(),),
        (dm0,),
    )
    p_e, t_e = torch.func.jvp(
        lambda x: prop(
            x,
            *m_c[1:],
            pml_width=pml_width,
            backend="eager",
            forward_callback=_noop_cb,
            **kw_c,
        ),
        (m_c[0].detach(),),
        (dm0,),
    )
    torch.testing.assert_close(
        primary_receiver(p_c), primary_receiver(p_e), rtol=1e-11, atol=1e-12
    )
    torch.testing.assert_close(
        primary_receiver(t_c), primary_receiver(t_e), rtol=1e-10, atol=1e-10
    )
    assert primary_receiver(t_e).abs().max().item() > 0.0
    for k in p_c.auxiliary_state.names:
        torch.testing.assert_close(
            t_c.auxiliary_state[k], t_e.auxiliary_state[k], rtol=1e-10, atol=1e-10
        )

    # HVP with forward_callback and loss touching auxiliary_state
    out_c = prop(
        *m_c, pml_width=pml_width, backend="compiled", forward_callback=_noop_cb, **kw_c
    )
    out_e = prop(
        *m_e, pml_width=pml_width, backend="eager", forward_callback=_noop_cb, **kw_e
    )
    first_aux = out_c.auxiliary_state.names[0]
    loss_c = (
        primary_receiver(out_c).pow(2).sum()
        + out_c.auxiliary_state[first_aux].pow(2).sum()
    )
    loss_e = (
        primary_receiver(out_e).pow(2).sum()
        + out_e.auxiliary_state[first_aux].pow(2).sum()
    )
    g1_c = torch.autograd.grad(loss_c, m_c[0], create_graph=True)[0]
    g1_e = torch.autograd.grad(loss_e, m_e[0], create_graph=True)[0]
    vec = torch.ones_like(m_c[0])
    hvp_c = torch.autograd.grad((g1_c * vec).sum(), m_c[0])[0]
    hvp_e = torch.autograd.grad((g1_e * vec).sum(), m_e[0])[0]
    assert hvp_e.abs().max().item() > 0.0
    torch.testing.assert_close(hvp_c, hvp_e, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize(
    "prop_name", ["scalar", "acoustic", "scalar_born", "viscoacoustic"]
)
def test_vmap_grad_batch_zero_with_initial_wavefield(prop_name: str) -> None:
    """vmap(grad) with batch_size=0 handles initial wavefields and step_ratio > 1."""
    shape = (20, 20)
    pml_width = [3, 3, 3, 3]
    m, kw = _make_inputs(prop_name, 2, shape, device="cpu", nt=4, n_shots=1)
    m = [x.detach() for x in m]
    kw = {k: (v.detach() if isinstance(v, torch.Tensor) else v) for k, v in kw.items()}
    if prop_name == "viscoacoustic":
        # Force step_ratio > 1 to cover 0-batch upsample/downsample under vmap.
        kw["dt"] = 0.01
    prop = getattr(deepwave, prop_name)
    wf_key = "wavefield_0" if prop_name in ("scalar", "scalar_born") else "pressure_0"
    view_shape = (1, shape[0] + 6, shape[1] + 6)
    wf0_b = torch.zeros((0, *view_shape), dtype=torch.float64)
    m0_b = m[0].detach().unsqueeze(0)[:0]

    def _loss(m0: torch.Tensor, wf0: torch.Tensor) -> torch.Tensor:
        out = prop(
            m0,
            *m[1:],
            pml_width=pml_width,
            origin=[0, 0],
            backend="compiled",
            check_inputs=False,
            **{wf_key: wf0},
            **kw,
        )
        return primary_receiver(out).pow(2).sum()

    gm0, gwf0 = torch.func.vmap(torch.func.grad(_loss, argnums=(0, 1)))(m0_b, wf0_b)
    assert gm0.shape == m0_b.shape
    assert gwf0.shape == wf0_b.shape


def test_inference_mode_does_not_poison_pml_cache_or_aux_state() -> None:
    """torch.inference_mode() must not poison PML or AuxiliaryState caches."""
    import copy
    import pickle

    shape = (24, 24)
    pml_width = [3, 3, 3, 3]
    m, kw = _make_inputs("scalar", 2, shape, device="cpu", nt=5, n_shots=1)
    with torch.inference_mode():
        out_inf = deepwave.scalar(
            *(x.detach() for x in m),
            pml_width=pml_width,
            backend="compiled",
            **{
                k: (v.detach() if isinstance(v, torch.Tensor) else v)
                for k, v in kw.items()
            },
        )
        _ = out_inf.auxiliary_state["psiy_m1"]

    # Later eager autograd on the exact same grid must not see inference tensors.
    m_e = [x.detach().clone().requires_grad_(True) for x in m]
    kw_e = {k: _clone_leaf(v) for k, v in kw.items()}
    out_e = deepwave.scalar(*m_e, pml_width=pml_width, backend="eager", **kw_e)
    out_e[-1].pow(2).sum().backward()
    assert m_e[0].grad is not None

    # Grad-enabled compact AuxiliaryState: deepcopy and compact pickle must work.
    m_c = [x.detach().clone().requires_grad_(True) for x in m]
    kw_c = {k: _clone_leaf(v) for k, v in kw.items()}
    out_c = deepwave.scalar(*m_c, pml_width=pml_width, backend="compiled", **kw_c)
    aux = out_c.auxiliary_state
    _ = aux["psiy_m1"]  # populate _expanded_cache with non-leaf CatBackward0
    detached_aux = aux.detach()
    _ = detached_aux["psiy_m1"]
    aux_copy = copy.deepcopy(detached_aux)
    assert torch.equal(aux_copy["psiy_m1"], detached_aux["psiy_m1"])
    raw_bytes = sum(
        t.numel() * t.element_size() for t in detached_aux._tensors.values()
    )
    full_bytes = sum(t.numel() * t.element_size() for t in detached_aux.values())
    pickled = pickle.dumps(detached_aux)
    assert len(pickled) < full_bytes + raw_bytes // 2
    assert copy.deepcopy(aux.detach()) is not None
    # Directly verify __getstate__ strips _expanded_cache even on grad-enabled aux.
    assert aux.__getstate__()["_expanded_cache"] == {}


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="requires 2+ CUDA GPUs",
)
def test_cpml_profiles_unindexed_cuda_multi_gpu_no_aliasing() -> None:
    """Multi-GPU unindexed device='cuda' must not alias cuda:0 onto cuda:1."""
    prev = torch.cuda.current_device()
    try:
        torch.cuda.set_device(0)
        p0 = deepwave.ops.cpml_profiles(
            shape=(32, 32),
            grid_spacing=4.0,
            dt=0.004,
            max_vel=1500.0,
            pml_width=5,
            pml_freq=25.0,
            device="cuda",
        )
        torch.cuda.set_device(1)
        p1 = deepwave.ops.cpml_profiles(
            shape=(32, 32),
            grid_spacing=4.0,
            dt=0.004,
            max_vel=1500.0,
            pml_width=5,
            pml_freq=25.0,
            device="cuda",
        )
        assert p0[0].device == torch.device("cuda", 0)
        assert p1[0].device == torch.device("cuda", 1)
    finally:
        torch.cuda.set_device(prev)


def test_scalar_born_unpickled_loads_legacy_scatter_state_dict() -> None:
    """Unpickled ScalarBorn still translates legacy 'scatter' state_dict keys."""
    import pickle
    import warnings

    v = torch.full((12, 12), 1500.0, dtype=torch.float64)
    dv = torch.full((12, 12), 10.0, dtype=torch.float64)
    mod = deepwave.ScalarBorn(v, 4.0, dv=dv)
    reloaded = pickle.loads(pickle.dumps(mod))  # noqa: S301
    legacy_sd = {"v": v * 1.1, "scatter": dv * 2.0}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        reloaded.load_state_dict(legacy_sd)
    assert any(issubclass(w.category, deepwave.DeepwaveFutureWarning) for w in caught)
    torch.testing.assert_close(reloaded.dv, dv * 2.0)


def test_auxiliary_state_from_flat_and_pytree_compact_slab_invariants() -> None:
    """Rank-changed expanded tensors never double-expand; pytrees stay compact."""
    import torch.utils._pytree as pytree

    shape = (30, 30)
    pml_width = [3, 3, 3, 3]
    m, kw = _make_inputs("scalar", 2, shape, device="cpu", nt=5, n_shots=2)
    out = deepwave.scalar(*m, pml_width=pml_width, backend="compiled", **kw)
    aux = out.auxiliary_state
    assert aux._slab_axes is not None
    assert not aux._expanded_cache

    # 1. Pytree flatten/unflatten preserves compact slabs without populating cache.
    leaves, treespec = pytree.tree_flatten(aux)
    assert not aux._expanded_cache
    assert any(leaf.shape != aux.shape for leaf in leaves)
    rebuilt = pytree.tree_unflatten(leaves, treespec)
    assert not rebuilt._expanded_cache
    assert rebuilt._slab_axes == aux._slab_axes
    for name in aux.names:
        assert rebuilt[name].shape == aux.shape
        torch.testing.assert_close(rebuilt[name], aux[name], rtol=0.0, atol=0.0)

    # 2. _from_flat with sliced (rank-changed) already-expanded tensor must NOT
    #    double-expand it (previously (36, 36) became (44, 36)).
    full_2d = {n: aux[n][0] for n in aux.names}
    rebuilt_2d = deepwave.AuxiliaryState._from_flat(full_2d, aux)
    assert rebuilt_2d._slab_axes is None
    for name in aux.names:
        assert rebuilt_2d[name].shape == aux.shape[1:]

    # 3. _from_flat with sliced compact tensor still expands cleanly to (H, W).
    compact_2d = {n: aux._tensors[n][0] for n in aux.names}
    rebuilt_compact_2d = deepwave.AuxiliaryState._from_flat(compact_2d, aux)
    assert rebuilt_compact_2d._slab_axes is not None
    for name in aux.names:
        assert rebuilt_compact_2d[name].shape == aux.shape[1:]
        torch.testing.assert_close(
            rebuilt_compact_2d[name], aux[name][0], rtol=0.0, atol=0.0
        )


def test_estimate_memory_compact_slabs_and_fixed_staging() -> None:
    """estimate_memory uses compact PML slabs and never divides staging by segments."""
    est = deepwave.estimate_memory(
        "scalar",
        model_shape=(100, 100, 100),
        nt=10,
        n_shots=1,
        dtype=torch.float32,
        accuracy=4,
        pml_width=10,
        models_requiring_grad=[],
    )
    padded_n = 100 + 20 + 4
    naive_full = 8 * (padded_n**3) * 4
    # Exact compact live padded wavefield bytes: 2 full + 6*(slab=36)*124*124
    expected_compact = (2 * padded_n**3 + 6 * 36 * padded_n * padded_n) * 4
    assert est["forward_wavefields_bytes"] == expected_compact
    assert est["forward_wavefields_bytes"] < naive_full * 0.55

    # Staging buffers on cpu / disk / codec must NOT be divided by n_segments.
    est_cpu_1 = deepwave.estimate_memory(
        "scalar",
        model_shape=(40, 40),
        nt=20,
        n_shots=2,
        dtype=torch.float32,
        accuracy=4,
        pml_width=6,
        storage_mode="cpu",
        models_requiring_grad=["v"],
        n_segments=1,
    )
    est_cpu_4 = deepwave.estimate_memory(
        "scalar",
        model_shape=(40, 40),
        nt=20,
        n_shots=2,
        dtype=torch.float32,
        accuracy=4,
        pml_width=6,
        storage_mode="cpu",
        models_requiring_grad=["v"],
        n_segments=4,
    )
    one_step = 2 * est_cpu_1["padded_model_elements"] * 4
    assert est_cpu_1["backward_storage_bytes"] == 20 * one_step + one_step
    assert est_cpu_4["backward_storage_bytes"] == (20 // 4) * one_step + one_step

    est_disk_bf16 = deepwave.estimate_memory(
        "scalar",
        model_shape=(40, 40),
        nt=10,
        n_shots=1,
        dtype=torch.float32,
        accuracy=4,
        pml_width=6,
        device="cuda",
        storage=deepwave.Storage(mode="disk", dtype=torch.bfloat16),
        models_requiring_grad=["v"],
    )
    elems = est_disk_bf16["padded_model_elements"]
    # 10 steps bf16 history + store_1a(f32) + store_2(bf16) + store_3(bf16 pinned)
    assert est_disk_bf16["backward_storage_bytes"] == (
        10 * elems * 2 + elems * 4 + elems * 2 + elems * 2
    )


def test_pml_cache_isolation_storage_none_and_scalar_born_init_guards() -> None:
    """Verify PML cache mutation safety, Storage(none, bf16), and ScalarBorn guards."""
    import warnings

    from deepwave._physics.pml import _PML_CACHE, clear_pml_cache
    from deepwave._storage import materialise_storage

    clear_pml_cache()
    assert len(_PML_CACHE) == 0
    p1 = deepwave.ops.cpml_profiles(
        (24, 24), (5.0, 5.0), 0.001, max_vel=1500.0, pml_width=4, pml_freq=15.0
    )
    snap = [t.clone() for t in p1]
    p1[0].fill_(999.0)
    p2 = deepwave.ops.cpml_profiles(
        (24, 24), (5.0, 5.0), 0.001, max_vel=1500.0, pml_width=4, pml_freq=15.0
    )
    for a, b in zip(p2, snap, strict=True):
        assert torch.equal(a, b)
    clear_pml_cache()
    assert len(_PML_CACHE) == 0

    was_warned = "storage_dtype_ignored" in deepwave._engine._warned_once_causes
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st = deepwave.Storage(mode="none", dtype=torch.bfloat16)
    if not was_warned:
        deepwave._engine._warned_once_causes.discard("storage_dtype_ignored")
    mat = materialise_storage(st)
    assert mat.dtype is None
    assert mat.dtype == mat.as_storage().dtype

    v = torch.full((12, 12), 1500.0)
    dv = torch.zeros_like(v)
    with pytest.raises(deepwave.DeepwaveTypeError, match="grid_spacing"):
        deepwave.ScalarBorn(v, dv)  # type: ignore[arg-type]
    with pytest.raises(deepwave.DeepwaveValueError, match="at least one scattering"):
        deepwave.ScalarBorn(v, 4.0)
    with pytest.raises(deepwave.DeepwaveValueError, match="at least one scattering"):
        deepwave.scalar_born(v, 4.0, 0.001, nt=4)
