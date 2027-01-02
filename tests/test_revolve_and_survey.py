"""Oracle tests for Revolve binomial checkpointing and ``deepwave.survey``."""

from __future__ import annotations

import pytest
import torch
from helpers import assert_strict_parity, build_propagator_problem, receiver_tensors

import deepwave
from deepwave.checkpointing import _binomial_forward_checkpoints, _revolve_split

_DEVICES = ["cpu"] + (
    [pytest.param("cuda", marks=pytest.mark.gpu)] if torch.cuda.is_available() else []
)


def _scalar_problem(
    device: str,
    *,
    n_shots: int = 3,
    nt: int = 8,
    dt: float = 0.0005,
    seed: int = 100,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    v = (1500.0 + 180.0 * torch.rand((12, 14), generator=g, dtype=torch.float64)).to(
        device
    )
    src = torch.randn((n_shots, 1, nt), generator=g, dtype=torch.float64).to(device)
    sloc = torch.tensor(
        [[[4 + (i % 3), 4 + (i % 4)]] for i in range(n_shots)],
        dtype=torch.long,
        device=device,
    )
    rloc = torch.tensor(
        [[[7, 5 + (i % 4)], [8, 9]] for i in range(n_shots)],
        dtype=torch.long,
        device=device,
    )
    return v, src, sloc, rloc


# ---------------------------------------------------------------------------
# 1. Binomial scheduler mathematical properties
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n_segs", "slots"),
    [(2, 2), (6, 2), (8, 3), (15, 3), (20, 4), (50, 5)],
)
def test_binomial_scheduler_respects_slot_budget(n_segs: int, slots: int) -> None:
    """Simulated Griewank-Walther reverse traversal never exceeds ``slots``."""
    live: set[int] = {0} | _binomial_forward_checkpoints(0, n_segs, slots)
    assert len(live) <= slots
    peak = len(live)
    reversed_order: list[int] = []

    def _rev(start: int, end: int, c: int) -> None:
        nonlocal peak
        length = end - start
        if length == 1:
            assert start in live
            if start > 0:
                live.remove(start)
            reversed_order.append(start)
            return
        if c <= 1:
            assert start in live
            reversed_order.extend(range(end - 1, start, -1))
            if start > 0:
                live.remove(start)
            reversed_order.append(start)
            return
        k = _revolve_split(length, c)
        mid = start + k
        live.add(mid)
        peak = max(peak, len(live))
        _rev(mid, end, c - 1)
        _rev(start, mid, c)

    _rev(0, n_segs, slots)
    assert peak <= slots
    assert reversed_order == list(range(n_segs - 1, -1, -1))


# ---------------------------------------------------------------------------
# 2. Revolve checkpointing oracle (compiled & eager, .backward & autograd.grad)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("max_checkpoints", [1, 2, 3, None])
def test_revolve_scalar_exact_parity_and_autograd_grad(
    device: str,
    max_checkpoints: int | None,
) -> None:
    """Revolve matches monolithic eager for ``.backward()`` and ``autograd.grad``."""
    v0, src0, sloc, rloc = _scalar_problem(device, n_shots=2, nt=8, seed=201)
    v_ref = v0.clone().requires_grad_(True)
    s_ref = src0.clone().requires_grad_(True)
    out_ref = deepwave.scalar(
        v_ref,
        10.0,
        0.0005,
        source_amplitudes=s_ref,
        source_locations=sloc,
        receiver_locations=rloc,
        pml_width=2,
        pml_freq=10.0,
        max_vel=2000.0,
        backend="eager",
    )
    w_rec = torch.randn_like(out_ref.receiver_amplitudes)
    w_wf = torch.randn_like(out_ref.wavefield_0)
    loss_ref = (out_ref.receiver_amplitudes * w_rec).sum() + (
        out_ref.wavefield_0 * w_wf
    ).sum()
    gv_ref, gs_ref = torch.autograd.grad(loss_ref, (v_ref, s_ref))

    # Test via ergonomic deepwave.checkpointing.revolve + torch.autograd.grad()
    v_rev = v0.clone().requires_grad_(True)
    s_rev = src0.clone().requires_grad_(True)
    out_rev = deepwave.checkpointing.revolve(
        deepwave.scalar,
        v_rev,
        10.0,
        0.0005,
        source_amplitudes=s_rev,
        source_locations=sloc,
        receiver_locations=rloc,
        pml_width=2,
        pml_freq=10.0,
        max_vel=2000.0,
        n_segments=6,
        max_checkpoints=max_checkpoints,
        checkpoint_device="cpu" if device == "cuda" else None,
        backend="compiled",
    )
    assert_strict_parity(
        out_rev.receiver_amplitudes,
        out_ref.receiver_amplitudes,
        rtol=1e-10,
        label="revolve rec",
    )
    assert_strict_parity(
        out_rev.wavefield_0, out_ref.wavefield_0, rtol=1e-10, label="revolve wf0"
    )
    loss_rev = (out_rev.receiver_amplitudes * w_rec).sum() + (
        out_rev.wavefield_0 * w_wf
    ).sum()
    gv_rev, gs_rev = torch.autograd.grad(loss_rev, (v_rev, s_rev))
    assert_strict_parity(gv_rev, gv_ref, rtol=1e-10, label="revolve dv")
    assert_strict_parity(gs_rev, gs_ref, rtol=1e-10, label="revolve dsrc")


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("prop", ["scalar_born", "acoustic", "elastic", "viscoelastic"])
def test_revolve_propagator_families_and_step_ratio(
    device: str,
    prop: str,
) -> None:
    """Revolve matches eager across staggered, Born, viscoelastic and sub-step."""
    dt = 0.002 if prop == "acoustic" else 0.0005  # acoustic exercises step_ratio > 1
    pos0, opt0, kw = build_propagator_problem(
        prop,
        2,
        device,
        shape=(11, 13),
        nt=6,
        n_shots=2,
        pml_width=2,
        pml_freq=10.0,
        max_vel=2200.0
        if prop == "scalar_born"
        else (2500.0 if prop == "acoustic" else 3000.0),
        seed=300,
    )
    kw.pop("accuracy")

    fn = getattr(deepwave, prop)
    # When step_ratio > 1, compiled defaults to model-gradient subsampling at
    # step_ratio while eager differentiates every internal sub-step; compare
    # compiled revolve against monolithic compiled for step_ratio > 1 (and
    # against eager whenever step_ratio == 1).
    ref_backend = "compiled" if prop == "acoustic" else "eager"
    pos_e = [t.clone().requires_grad_(True) for t in pos0]
    opt_e = {k: t.clone().requires_grad_(True) for k, t in opt0.items()}
    out_e = fn(*pos_e, 10.0, dt, **opt_e, **kw, backend=ref_backend)
    if prop == "acoustic":
        assert out_e.info.step_ratio > 1
    rec_e = torch.cat([t.reshape(-1) for t in receiver_tensors(out_e)])
    assert rec_e.abs().max().item() > 0.0, f"{prop}: vacuous zero receiver"
    w = torch.randn_like(rec_e)
    loss_e = (rec_e * w).sum()
    loss_e.backward()

    pos_r = [t.clone().requires_grad_(True) for t in pos0]
    opt_r = {k: t.clone().requires_grad_(True) for k, t in opt0.items()}
    out_r = deepwave.checkpointing.revolve(
        fn,
        *pos_r,
        10.0,
        dt,
        **opt_r,
        **kw,
        n_segments=4,
        max_checkpoints=2,
        backend="compiled",
    )
    rec_r = torch.cat([t.reshape(-1) for t in receiver_tensors(out_r)])
    assert_strict_parity(rec_r, rec_e, rtol=1e-10, label=f"revolve {prop} rec")
    loss_r = (rec_r * w).sum()
    loss_r.backward()

    for idx, (t_rev, t_eager) in enumerate(zip(pos_r, pos_e, strict=True)):
        assert t_rev.grad is not None
        assert t_eager.grad is not None
        assert t_eager.grad.abs().max().item() > 0.0, (
            f"revolve {prop} pos[{idx}]: vacuous zero grad"
        )
        assert_strict_parity(
            t_rev.grad, t_eager.grad, rtol=1e-10, label=f"revolve {prop} pos[{idx}]"
        )
    for k in opt0:
        assert opt_r[k].grad is not None
        assert opt_e[k].grad is not None
        assert opt_e[k].grad.abs().max().item() > 0.0, (
            f"revolve {prop} {k}: vacuous zero grad"
        )
        assert_strict_parity(
            opt_r[k].grad, opt_e[k].grad, rtol=1e-10, label=f"revolve {prop} {k}"
        )


def test_revolve_initial_state_callback_eager_and_errors() -> None:
    """Cover differentiable initial_state, callbacks, eager backend, no_grad, guards."""
    v0, src0, sloc, rloc = _scalar_problem("cpu", n_shots=2, nt=6, seed=401)
    # Generate a non-zero initial state by running 2 steps first
    init_base = deepwave.scalar(
        v0,
        10.0,
        0.0005,
        source_amplitudes=src0[..., :2],
        source_locations=sloc,
        receiver_locations=rloc,
        pml_width=2,
        pml_freq=10.0,
        max_vel=2000.0,
    )
    wf0_ref = init_base.wavefield_0.detach().clone().requires_grad_(True)
    wf0_rev = init_base.wavefield_0.detach().clone().requires_grad_(True)
    v_ref = v0.clone().requires_grad_(True)
    v_rev = v0.clone().requires_grad_(True)

    out_ref = deepwave.scalar(
        v_ref,
        10.0,
        0.0005,
        source_amplitudes=src0,
        source_locations=sloc,
        receiver_locations=rloc,
        initial_state={"wavefield_0": wf0_ref},
        origin=[0, 0],
        pml_width=2,
        pml_freq=10.0,
        max_vel=2000.0,
        backend="eager",
    )
    seen_steps: list[int] = []
    out_rev = deepwave.checkpointing.run_segments(
        deepwave.scalar,
        (v_rev,),
        10.0,
        0.0005,
        {"source_amplitudes": src0},
        n_segments=3,
        initial_state={"wavefield_0": wf0_rev},
        origin=[0, 0],
        source_locations=sloc,
        receiver_locations=rloc,
        pml_width=2,
        pml_freq=10.0,
        max_vel=2000.0,
        checkpoint=True,
        schedule="revolve",
        max_checkpoints=2,
        segment_callback=lambda step, _o: seen_steps.append(step),
        backend="eager",
    )
    assert seen_steps == [2, 4, 6]
    w = torch.randn_like(out_ref.receiver_amplitudes)
    assert_strict_parity(
        out_rev.receiver_amplitudes, out_ref.receiver_amplitudes, rtol=1e-10
    )
    gv_ref, gw_ref = torch.autograd.grad(
        (out_ref.receiver_amplitudes * w).sum(), (v_ref, wf0_ref)
    )
    gv_rev, gw_rev = torch.autograd.grad(
        (out_rev.receiver_amplitudes * w).sum(), (v_rev, wf0_rev)
    )
    assert_strict_parity(gv_rev, gv_ref, rtol=1e-10, label="revolve init_state dv")
    assert_strict_parity(gw_rev, gw_ref, rtol=1e-10, label="revolve init_state dwf0")

    # retain_graph=True called twice raises clearly
    v_rg = v0.clone().requires_grad_(True)
    out_rg = deepwave.checkpointing.revolve(
        deepwave.scalar,
        v_rg,
        10.0,
        0.0005,
        source_amplitudes=src0,
        source_locations=sloc,
        receiver_locations=rloc,
        pml_width=2,
        pml_freq=10.0,
        max_vel=2000.0,
        n_segments=3,
        max_checkpoints=2,
    )
    out_rg.receiver_amplitudes.sum().backward(retain_graph=True)
    with pytest.raises(deepwave.DeepwaveRuntimeError, match="retain_graph"):
        out_rg.receiver_amplitudes.sum().backward()

    # no_grad fast path
    with torch.no_grad():
        out_ng = deepwave.checkpointing.revolve(
            deepwave.scalar,
            v_rg,
            10.0,
            0.0005,
            source_amplitudes=src0,
            source_locations=sloc,
            receiver_locations=rloc,
            pml_width=2,
            pml_freq=10.0,
            max_vel=2000.0,
            n_segments=3,
            max_checkpoints=2,
        )
        assert torch.isfinite(out_ng.receiver_amplitudes).all()

    # Validation guards
    with pytest.raises(deepwave.DeepwaveValueError, match="schedule"):
        deepwave.checkpointing.run_segments(
            deepwave.scalar,
            (v0,),
            10.0,
            0.0005,
            {"source_amplitudes": src0},
            n_segments=2,
            source_locations=sloc,
            receiver_locations=rloc,
            pml_width=2,
            pml_freq=10.0,
            checkpoint=False,
            schedule="revolve",
        )
    with pytest.raises(deepwave.DeepwaveTypeError, match="max_checkpoints"):
        deepwave.checkpointing.run_segments(
            deepwave.scalar,
            (v0,),
            10.0,
            0.0005,
            {"source_amplitudes": src0},
            n_segments=2,
            source_locations=sloc,
            receiver_locations=rloc,
            pml_width=2,
            pml_freq=10.0,
            checkpoint=True,
            schedule="revolve",
            max_checkpoints=True,
        )


# ---------------------------------------------------------------------------
# 3. deepwave.survey oracle (micro-batching, multi-device, mixed-batch, pad)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("batch_size", [1, 2, "auto"])
def test_survey_scalar_exact_parity_backward_and_autograd_grad(
    device: str,
    batch_size: int | str,
) -> None:
    """``deepwave.survey`` matches monolithic eager on CPU & CUDA."""
    v0, src0, sloc, rloc = _scalar_problem(device, n_shots=5, nt=6, seed=501)
    v_ref = v0.clone().requires_grad_(True)
    s_ref = src0.clone().requires_grad_(True)
    out_ref = deepwave.scalar(
        v_ref,
        10.0,
        0.0005,
        source_amplitudes=s_ref,
        source_locations=sloc,
        receiver_locations=rloc,
        pml_width=2,
        pml_freq=10.0,
        max_vel=2000.0,
        backend="eager",
    )
    w_rec = torch.randn_like(out_ref.receiver_amplitudes)
    w_wf = torch.randn_like(out_ref.wavefield_0)
    loss_ref = (out_ref.receiver_amplitudes * w_rec).sum() + (
        out_ref.wavefield_0 * w_wf
    ).sum()
    gv_ref, gs_ref = torch.autograd.grad(loss_ref, (v_ref, s_ref))

    v_s = v0.clone().requires_grad_(True)
    s_s = src0.clone().requires_grad_(True)
    out_s = deepwave.survey(
        deepwave.scalar,
        v_s,
        10.0,
        0.0005,
        source_amplitudes=s_s,
        source_locations=sloc,
        receiver_locations=rloc,
        pml_width=2,
        pml_freq=10.0,
        max_vel=2000.0,
        max_shots_per_batch=batch_size,  # type: ignore[arg-type]
        backend="compiled",
    )
    assert out_s.receiver_amplitudes.device == v_s.device
    assert_strict_parity(
        out_s.receiver_amplitudes,
        out_ref.receiver_amplitudes,
        rtol=1e-10,
        label="survey rec",
    )
    assert_strict_parity(
        out_s.wavefield_0, out_ref.wavefield_0, rtol=1e-10, label="survey wf0"
    )
    loss_s = (out_s.receiver_amplitudes * w_rec).sum() + (
        out_s.wavefield_0 * w_wf
    ).sum()
    gv_s, gs_s = torch.autograd.grad(loss_s, (v_s, s_s))
    assert_strict_parity(gv_s, gv_ref, rtol=1e-10, label="survey dv")
    assert_strict_parity(gs_s, gs_ref, rtol=1e-10, label="survey dsrc")


@pytest.mark.parametrize("device", _DEVICES)
def test_survey_mixed_batched_models_born_module_and_survey_pad(device: str) -> None:
    """Cover mixed batched+shared models, Born opt models, Module, pad & checkpoints."""
    g = torch.Generator(device="cpu").manual_seed(601)
    sh = (12, 14)
    n_shots = 4
    nt = 6
    src0 = torch.randn((n_shots, 1, nt), generator=g, dtype=torch.float64).to(device)
    sloc = torch.tensor(
        [[[4, 4]], [[4, 6]], [[5, 5]], [[5, 7]]], dtype=torch.long, device=device
    )
    rloc = torch.tensor(
        [[[7, 6]], [[7, 8]], [[8, 6]], [[8, 8]]], dtype=torch.long, device=device
    )

    # 1. Mixed batched v (n_shots, ny, nx) + shared rho (ny, nx) on acoustic
    v_bat = (
        1500.0 + 180.0 * torch.rand((n_shots, *sh), generator=g, dtype=torch.float64)
    ).to(device)
    rho_sh = (2000.0 + 200.0 * torch.rand(sh, generator=g, dtype=torch.float64)).to(
        device
    )
    vb_e = v_bat.clone().requires_grad_(True)
    rs_e = rho_sh.clone().requires_grad_(True)
    out_e = deepwave.acoustic(
        vb_e,
        rs_e,
        10.0,
        0.0005,
        source_amplitudes_volume_rate=src0,
        source_locations_volume_rate=sloc,
        receiver_locations_p=rloc,
        pml_width=2,
        pml_freq=10.0,
        max_vel=2200.0,
        backend="eager",
    )
    w = torch.randn_like(out_e.receiver_amplitudes_p)
    (out_e.receiver_amplitudes_p * w).sum().backward()

    vb_s = v_bat.clone().requires_grad_(True)
    rs_s = rho_sh.clone().requires_grad_(True)
    out_s = deepwave.survey(
        "acoustic",
        vb_s,
        rs_s,
        10.0,
        0.0005,
        source_amplitudes_volume_rate=src0,
        source_locations_volume_rate=sloc,
        receiver_locations_p=rloc,
        pml_width=2,
        pml_freq=10.0,
        max_vel=2200.0,
        max_shots_per_batch=2,
        checkpoint_segments=2,
        backend="compiled",
    )
    assert_strict_parity(
        out_s.receiver_amplitudes_p, out_e.receiver_amplitudes_p, rtol=1e-10
    )
    (out_s.receiver_amplitudes_p * w).sum().backward()
    assert vb_s.grad is not None
    assert vb_e.grad is not None
    assert rs_s.grad is not None
    assert rs_e.grad is not None
    assert_strict_parity(
        vb_s.grad, vb_e.grad, rtol=1e-10, label="survey batched v grad"
    )
    assert_strict_parity(
        rs_s.grad, rs_e.grad, rtol=1e-10, label="survey shared rho grad"
    )

    # 2. PropagatorModule instance + survey_pad
    v_mod_base = (1500.0 + 150.0 * torch.rand(sh, generator=g, dtype=torch.float64)).to(
        device
    )
    v_pad_e = v_mod_base.clone().requires_grad_(True)
    out_pad_e = deepwave.scalar(
        v_pad_e,
        10.0,
        0.0005,
        source_amplitudes=src0,
        source_locations=sloc,
        receiver_locations=rloc,
        survey_pad=2,
        pml_width=2,
        pml_freq=10.0,
        max_vel=2200.0,
        backend="eager",
    )
    wp = torch.randn_like(out_pad_e.receiver_amplitudes)
    (out_pad_e.receiver_amplitudes * wp).sum().backward()

    mod = deepwave.Scalar(v_mod_base.clone(), 10.0, requires_grad=True)
    out_pad_s = deepwave.survey(
        mod,
        0.0005,
        source_amplitudes=src0,
        source_locations=sloc,
        receiver_locations=rloc,
        survey_pad=2,
        pml_width=2,
        pml_freq=10.0,
        max_vel=2200.0,
        max_shots_per_batch=2,
        backend="compiled",
    )
    assert_strict_parity(
        out_pad_s.receiver_amplitudes, out_pad_e.receiver_amplitudes, rtol=1e-10
    )
    assert out_pad_s.info.origin == out_pad_e.info.origin
    (out_pad_s.receiver_amplitudes * wp).sum().backward()
    assert mod.v.grad is not None
    assert v_pad_e.grad is not None
    assert_strict_parity(
        mod.v.grad, v_pad_e.grad, rtol=1e-10, label="survey Module+pad grad"
    )


def test_survey_multi_device_parallel_and_guards() -> None:
    """Exercise parallel survey micro-batching on CPU and validation guards."""
    v0, src0, sloc, rloc = _scalar_problem("cpu", n_shots=4, nt=5, seed=701)
    v_ref = v0.clone().requires_grad_(True)
    out_ref = deepwave.scalar(
        v_ref,
        10.0,
        0.0005,
        source_amplitudes=src0,
        source_locations=sloc,
        receiver_locations=rloc,
        pml_width=2,
        pml_freq=10.0,
        max_vel=2000.0,
        backend="eager",
    )
    w = torch.randn_like(out_ref.receiver_amplitudes)
    (out_ref.receiver_amplitudes * w).sum().backward()

    v_s = v0.clone().requires_grad_(True)
    out_s = deepwave.survey(
        deepwave.scalar,
        v_s,
        10.0,
        0.0005,
        source_amplitudes=src0,
        source_locations=sloc,
        receiver_locations=rloc,
        pml_width=2,
        pml_freq=10.0,
        max_vel=2000.0,
        devices=["cpu"],
        max_shots_per_batch=1,
        backend="compiled",
    )
    assert out_s.receiver_amplitudes.device == v_s.device
    assert_strict_parity(
        out_s.receiver_amplitudes, out_ref.receiver_amplitudes, rtol=1e-10
    )
    (out_s.receiver_amplitudes * w).sum().backward()
    assert v_s.grad is not None
    assert v_ref.grad is not None
    assert_strict_parity(
        v_s.grad, v_ref.grad, rtol=1e-10, label="survey multi-device grad"
    )

    # Guards
    with pytest.raises(deepwave.DeepwaveTypeError, match="Scalar"):
        deepwave.survey(deepwave.Scalar, v0, 10.0, 0.0005)
    with pytest.raises(deepwave.DeepwaveValueError, match="forward_callback"):
        deepwave.survey(
            deepwave.scalar,
            v0,
            10.0,
            0.0005,
            source_amplitudes=src0,
            source_locations=sloc,
            receiver_locations=rloc,
            pml_width=2,
            pml_freq=10.0,
            forward_callback=lambda _s: None,
        )
    with pytest.raises(deepwave.DeepwaveValueError, match="max_shots_per_batch"):
        deepwave.survey(
            deepwave.scalar,
            v0,
            10.0,
            0.0005,
            source_amplitudes=src0,
            source_locations=sloc,
            receiver_locations=rloc,
            pml_width=2,
            pml_freq=10.0,
            max_shots_per_batch=0,
        )
    with pytest.raises(deepwave.DeepwaveValueError, match="devices"):
        deepwave.survey(
            deepwave.scalar,
            v0,
            10.0,
            0.0005,
            source_amplitudes=src0,
            source_locations=sloc,
            receiver_locations=rloc,
            devices=[],
        )
    with pytest.raises(deepwave.DeepwaveTypeError, match="survey"):
        deepwave.survey(123, v0, 10.0, 0.0005)  # type: ignore[arg-type]


@pytest.mark.parametrize("device", _DEVICES)
def test_survey_initial_state_born_no_grad_and_auto_devices(device: str) -> None:
    """Cover initial_state gradients, Born optional models, no_grad & auto devices."""
    g = torch.Generator(device="cpu").manual_seed(801)
    sh = (12, 14)
    n_shots = 4
    nt = 6
    v0 = (1500.0 + 180.0 * torch.rand(sh, generator=g, dtype=torch.float64)).to(device)
    dv0 = torch.zeros(sh, dtype=torch.float64, device=device)
    dv0[2:-2, 2:-2] = 35.0 * torch.randn(
        (sh[0] - 4, sh[1] - 4), generator=g, dtype=torch.float64
    ).to(device)
    src0 = torch.randn((n_shots, 1, nt), generator=g, dtype=torch.float64).to(device)
    sloc = torch.tensor(
        [[[4, 4]], [[4, 6]], [[5, 5]], [[5, 7]]], dtype=torch.long, device=device
    )
    rloc = torch.tensor(
        [[[7, 6]], [[7, 8]], [[8, 6]], [[8, 8]]], dtype=torch.long, device=device
    )

    # 1. Warm start -> differentiable initial_state across micro-batches + auto devices
    with torch.no_grad():
        warm = deepwave.scalar(
            v0,
            10.0,
            0.0005,
            source_amplitudes=src0,
            source_locations=sloc,
            pml_width=2,
            pml_freq=10.0,
            max_vel=2000.0,
            backend="compiled",
        )
    warm_aux = warm.auxiliary_state.detach()
    wf0_ref = warm.wavefield_0.detach().clone().requires_grad_(True)
    v_ref = v0.clone().requires_grad_(True)
    out_ref = deepwave.scalar(
        v_ref,
        10.0,
        0.0005,
        source_amplitudes=src0,
        source_locations=sloc,
        receiver_locations=rloc,
        initial_state={
            "wavefield_0": wf0_ref,
            "wavefield_m1": warm.wavefield_m1.detach().clone(),
            "auxiliary_state": warm_aux,
        },
        origin=[0, 0],
        pml_width=2,
        pml_freq=10.0,
        max_vel=2000.0,
        backend="eager",
    )
    w = torch.randn_like(out_ref.receiver_amplitudes)
    gv_ref, gwf_ref = torch.autograd.grad(
        (out_ref.receiver_amplitudes * w).sum(), (v_ref, wf0_ref)
    )

    wf0_s = warm.wavefield_0.detach().clone().requires_grad_(True)
    v_s = v0.clone().requires_grad_(True)
    out_s = deepwave.survey(
        deepwave.scalar,
        v_s,
        10.0,
        0.0005,
        source_amplitudes=src0,
        source_locations=sloc,
        receiver_locations=rloc,
        initial_state={
            "wavefield_0": wf0_s,
            "wavefield_m1": warm.wavefield_m1.detach().clone(),
            "auxiliary_state": warm_aux,
        },
        origin=[0, 0],
        pml_width=2,
        pml_freq=10.0,
        max_vel=2000.0,
        devices="auto",
        max_shots_per_batch=1,
        backend="compiled",
    )
    assert_strict_parity(
        out_s.receiver_amplitudes, out_ref.receiver_amplitudes, rtol=1e-10
    )
    assert out_s.auxiliary_state.shape is not None
    assert out_s.auxiliary_state.shape[0] == n_shots
    gv_s, gwf_s = torch.autograd.grad(
        (out_s.receiver_amplitudes * w).sum(), (v_s, wf0_s)
    )
    assert_strict_parity(gv_s, gv_ref, rtol=1e-10, label="survey init_state dv")
    assert_strict_parity(gwf_s, gwf_ref, rtol=1e-10, label="survey init_state dwf0")
    # Chaining survey() output directly into another survey() call succeeds
    with torch.no_grad():
        chained = deepwave.survey(
            deepwave.scalar,
            v0,
            10.0,
            0.0005,
            source_amplitudes=src0,
            source_locations=sloc,
            receiver_locations=rloc,
            initial_state=out_s.detach(),
            pml_width=2,
            pml_freq=10.0,
            max_vel=2000.0,
            devices="auto",
            max_shots_per_batch=2,
            backend="compiled",
        )
        chained_ref = deepwave.scalar(
            v0,
            10.0,
            0.0005,
            source_amplitudes=src0,
            source_locations=sloc,
            receiver_locations=rloc,
            initial_state=out_ref.detach(),
            pml_width=2,
            pml_freq=10.0,
            max_vel=2000.0,
            backend="eager",
        )
    assert_strict_parity(
        chained.receiver_amplitudes, chained_ref.receiver_amplitudes, rtol=1e-10
    )

    # 2. Born optional model (dv) + no_grad forward-only path
    vb_ref = v0.clone().requires_grad_(True)
    dvb_ref = dv0.clone().requires_grad_(True)
    out_b_ref = deepwave.scalar_born(
        vb_ref,
        10.0,
        0.0005,
        dv=dvb_ref,
        source_amplitudes=src0,
        source_locations=sloc,
        sc_receiver_locations=rloc,
        pml_width=2,
        pml_freq=10.0,
        max_vel=2000.0,
        backend="eager",
    )
    wb = torch.randn_like(out_b_ref.sc_receiver_amplitudes)
    gvb_ref, gdvb_ref = torch.autograd.grad(
        (out_b_ref.sc_receiver_amplitudes * wb).sum(), (vb_ref, dvb_ref)
    )

    vb_s = v0.clone().requires_grad_(True)
    dvb_s = dv0.clone().requires_grad_(True)
    out_b_s = deepwave.survey(
        deepwave.scalar_born,
        vb_s,
        10.0,
        0.0005,
        dv=dvb_s,
        source_amplitudes=src0,
        source_locations=sloc,
        sc_receiver_locations=rloc,
        pml_width=2,
        pml_freq=10.0,
        max_vel=2000.0,
        devices="auto",
        max_shots_per_batch=2,
        backend="compiled",
    )
    assert_strict_parity(
        out_b_s.sc_receiver_amplitudes, out_b_ref.sc_receiver_amplitudes, rtol=1e-10
    )
    gvb_s, gdvb_s = torch.autograd.grad(
        (out_b_s.sc_receiver_amplitudes * wb).sum(), (vb_s, dvb_s)
    )
    assert_strict_parity(gvb_s, gvb_ref, rtol=1e-10, label="survey born dv")
    assert_strict_parity(gdvb_s, gdvb_ref, rtol=1e-10, label="survey born d(dv)")

    with torch.no_grad():
        out_ng = deepwave.survey(
            deepwave.scalar_born,
            v0,
            10.0,
            0.0005,
            dv=dv0,
            source_amplitudes=src0,
            source_locations=sloc,
            sc_receiver_locations=rloc,
            pml_width=2,
            pml_freq=10.0,
            max_vel=2000.0,
            devices="auto",
            max_shots_per_batch=2,
            backend="compiled",
        )
    assert_strict_parity(
        out_ng.sc_receiver_amplitudes, out_b_ref.sc_receiver_amplitudes, rtol=1e-10
    )


_ALL_10_PROPS = (
    "scalar",
    "scalar_born",
    "acoustic",
    "acoustic_born",
    "viscoacoustic",
    "acoustic_vti",
    "elastic",
    "elastic_born",
    "elastic_vti",
    "viscoelastic",
)


def _make_prop_inputs(
    prop: str, ndim: int, device: str, *, n_shots: int = 3, nt: int = 8, seed: int = 900
) -> tuple[list[torch.Tensor], dict[str, torch.Tensor], dict[str, object]]:
    g = torch.Generator(device="cpu").manual_seed(seed + len(prop) + ndim)
    sh = (10, 12) if ndim == 2 else (8, 9, 10)

    def _f(base: float, spread: float) -> torch.Tensor:
        return (base + spread * torch.rand(sh, generator=g, dtype=torch.float64)).to(
            device
        )

    def _p(amp: float) -> torch.Tensor:
        t = torch.zeros(sh, dtype=torch.float64)
        sl_in = tuple(slice(1, s - 1) for s in sh)
        t[sl_in] = amp * torch.randn(t[sl_in].shape, generator=g, dtype=torch.float64)
        return t.to(device)

    pos: list[torch.Tensor]
    opt: dict[str, torch.Tensor] = {}
    extra: dict[str, object] = {}
    if prop == "scalar":
        pos = [_f(1500.0, 150.0)]
    elif prop == "scalar_born":
        pos = [_f(1500.0, 150.0)]
        opt["dv"] = _p(40.0)
    elif prop == "acoustic":
        pos = [_f(1500.0, 150.0), _f(2000.0, 200.0)]
    elif prop == "acoustic_born":
        pos = [_f(1500.0, 150.0), _f(2000.0, 200.0)]
        opt["dv"] = _p(35.0)
        opt["drho"] = _p(40.0)
    elif prop == "viscoacoustic":
        pos = [_f(1500.0, 150.0), _f(2000.0, 200.0), _f(25.0, 10.0)]
        extra["q_freq"] = 10.0
    elif prop == "acoustic_vti":
        pos = [_f(4.5e9, 3e8), _f(1.5e9, 1.5e8), _f(3.8e9, 2.5e8), _f(4.5e-4, 4e-5)]
    elif prop == "elastic":
        pos = [_f(2.0e9, 2e8), _f(1.0e9, 1.5e8), _f(4.5e-4, 4e-5)]
    elif prop == "elastic_born":
        pos = [_f(2.0e9, 2e8), _f(1.0e9, 1.5e8), _f(4.5e-4, 4e-5)]
        opt["dlamb"] = _p(8e7)
        opt["dmu"] = _p(4e7)
        opt["dbuoyancy"] = _p(2e-5)
    elif prop == "elastic_vti":
        pos = [
            _f(4.5e9, 3e8),
            _f(1.5e9, 1.5e8),
            _f(3.8e9, 2.5e8),
            _f(1.1e9, 1e8),
            _f(4.5e-4, 4e-5),
        ]
        if ndim == 3:
            opt["c66"] = _f(1.3e9, 1e8)
    elif prop == "viscoelastic":
        pos = [
            _f(2.0e9, 2e8),
            _f(1.0e9, 1.5e8),
            _f(4.5e-4, 4e-5),
            _f(25.0, 10.0),
            _f(20.0, 10.0),
        ]
        extra["q_freq"] = 10.0
    else:
        raise ValueError(prop)

    spec = deepwave.spec(prop)
    src_ch = spec.source_channels(ndim)[0]
    rec_ch = spec.receiver_channels(ndim)[0]
    sa = torch.randn((n_shots, 1, nt), generator=g, dtype=torch.float64).to(device)
    sl = torch.tensor(
        [
            [[s // 2 - (sh_i % 2) if d == 0 else s // 2 for d, s in enumerate(sh)]]
            for sh_i in range(n_shots)
        ],
        dtype=torch.long,
        device=device,
    )
    rl = torch.tensor(
        [[[min(s - 2, s // 2 + 1) for s in sh]] for _ in range(n_shots)],
        dtype=torch.long,
        device=device,
    )
    kw: dict[str, object] = {
        "pml_width": 2,
        "pml_freq": 10.0,
        "accuracy": 2,
        "max_vel": 4500.0,
        spec.source_amplitudes_kwarg(src_ch): sa,
        spec.source_locations_kwarg(src_ch): sl,
        spec.receiver_locations_kwarg(rec_ch): rl,
        **extra,
    }
    if spec.bg_receiver_channels(ndim):
        kw[spec.bg_receiver_locations_kwarg(rec_ch)] = rl
    return pos, opt, kw


@pytest.mark.parametrize("prop", _ALL_10_PROPS)
@pytest.mark.parametrize("device", _DEVICES)
def test_revolve_and_survey_all_10_propagators_parity(prop: str, device: str) -> None:
    """Both revolve() and survey() match monolithic eager across all 10 propagators.

    Uses ``nt=8`` across ``n_shots=3`` so 3 segments in ``revolve`` and 2
    micro-batches in ``survey`` both accumulate non-zero gradients across every
    model parameter (do not reduce ``nt`` below 6 or Born/GSLS gradients vanish).
    """
    pos0, opt0, kw = _make_prop_inputs(prop, 2, device, n_shots=3, nt=8)
    fn = getattr(deepwave, prop)

    def _eval(mode: str, w: torch.Tensor | None = None):
        pos = [m.clone().requires_grad_(True) for m in pos0]
        opt = {k: v.clone().requires_grad_(True) for k, v in opt0.items()}
        if mode == "eager":
            out = fn(*pos, 10.0, 0.0004, **opt, **kw, backend="eager")
        elif mode == "revolve":
            out = deepwave.checkpointing.revolve(
                fn,
                *pos,
                10.0,
                0.0004,
                **opt,
                **kw,
                n_segments=3,
                max_checkpoints=2,
                backend="compiled",
            )
        else:
            out = deepwave.survey(
                fn,
                *pos,
                10.0,
                0.0004,
                **opt,
                **kw,
                max_shots_per_batch=2,
                backend="compiled",
            )
        rec = torch.cat([t.reshape(-1) for t in receiver_tensors(out)])
        if w is None:
            w = torch.randn_like(rec)
        grads = torch.autograd.grad((rec * w).sum(), [*pos, *opt.values()])
        return rec.detach(), [g.detach() for g in grads], w

    rec_ref, grads_ref, w = _eval("eager")
    for mode in ("revolve", "survey"):
        rec_m, grads_m, _ = _eval(mode, w)
        assert_strict_parity(
            rec_m,
            rec_ref,
            rtol=1e-10,
            require_nonzero=True,
            label=f"{mode}/{prop}/{device}/rec",
        )
        for idx, (gm, gr) in enumerate(zip(grads_m, grads_ref, strict=True)):
            assert_strict_parity(
                gm,
                gr,
                rtol=1e-10,
                require_nonzero=True,
                label=f"{mode}/{prop}/{device}/g[{idx}]",
            )


@pytest.mark.parametrize("device", _DEVICES)
def test_revolve_and_survey_3d_pm_bf16_and_negative_dt(device: str) -> None:
    """Verify revolve() & survey() in 3-D, elastic PM, bf16 storage, and dt < 0."""
    # 1. 3-D scalar & elastic
    for prop in ("scalar", "elastic"):
        pos0, opt0, kw = _make_prop_inputs(prop, 3, device, n_shots=2, nt=6)
        fn = getattr(deepwave, prop)
        pos_e = [m.clone().requires_grad_(True) for m in pos0]
        out_e = fn(*pos_e, 10.0, 0.0004, **opt0, **kw, backend="eager")
        rec_e = torch.cat([t.reshape(-1) for t in receiver_tensors(out_e)])
        w = torch.randn_like(rec_e)
        g_e = torch.autograd.grad((rec_e * w).sum(), pos_e)

        pos_r = [m.clone().requires_grad_(True) for m in pos0]
        out_r = deepwave.checkpointing.revolve(
            fn,
            *pos_r,
            10.0,
            0.0004,
            **opt0,
            **kw,
            n_segments=2,
            max_checkpoints=2,
        )
        g_r = torch.autograd.grad(
            (torch.cat([t.reshape(-1) for t in receiver_tensors(out_r)]) * w).sum(),
            pos_r,
        )
        pos_s = [m.clone().requires_grad_(True) for m in pos0]
        out_s = deepwave.survey(
            fn,
            *pos_s,
            10.0,
            0.0004,
            **opt0,
            **kw,
            max_shots_per_batch=1,
        )
        g_s = torch.autograd.grad(
            (torch.cat([t.reshape(-1) for t in receiver_tensors(out_s)]) * w).sum(),
            pos_s,
        )
        for idx, (gr, gs, ge) in enumerate(zip(g_r, g_s, g_e, strict=True)):
            assert_strict_parity(
                gr, ge, rtol=1e-10, require_nonzero=True, label=f"3d-rev/{prop}[{idx}]"
            )
            assert_strict_parity(
                gs, ge, rtol=1e-10, require_nonzero=True, label=f"3d-surv/{prop}[{idx}]"
            )

    # 2. elastic(surface_method="pm") + negative dt through revolve() and survey()
    pos0, _, kw = _make_prop_inputs("elastic", 2, device, n_shots=2, nt=8)
    for m in pos0:
        m[:2, :] = 0.0
    kw_pm = {**kw, "pml_width": [0, 2, 2, 2], "surface_method": "pm"}
    for dt_v in (0.0004, -0.0004):
        pos_e = [m.clone().requires_grad_(True) for m in pos0]
        out_e = deepwave.elastic(*pos_e, 10.0, dt_v, **kw_pm, backend="eager")
        rec_e = out_e.receiver_amplitudes_p
        w = torch.randn_like(rec_e)
        g_e = torch.autograd.grad((rec_e * w).sum(), pos_e)

        pos_r = [m.clone().requires_grad_(True) for m in pos0]
        out_r = deepwave.checkpointing.revolve(
            deepwave.elastic,
            *pos_r,
            10.0,
            dt_v,
            **kw_pm,
            n_segments=2,
            max_checkpoints=2,
        )
        g_r = torch.autograd.grad((out_r.receiver_amplitudes_p * w).sum(), pos_r)

        pos_s = [m.clone().requires_grad_(True) for m in pos0]
        out_s = deepwave.survey(
            deepwave.elastic,
            *pos_s,
            10.0,
            dt_v,
            **kw_pm,
            max_shots_per_batch=1,
        )
        g_s = torch.autograd.grad((out_s.receiver_amplitudes_p * w).sum(), pos_s)
        for idx, (gr, gs, ge) in enumerate(zip(g_r, g_s, g_e, strict=True)):
            assert_strict_parity(
                gr, ge, rtol=1e-10, require_nonzero=True, label=f"pm-rev/{dt_v}[{idx}]"
            )
            assert_strict_parity(
                gs, ge, rtol=1e-10, require_nonzero=True, label=f"pm-surv/{dt_v}[{idx}]"
            )

    # 3. Storage(dtype=torch.bfloat16) through revolve() and survey() on elastic
    pos_f32 = [m.to(torch.float32) for m in pos0]
    kw_f32 = {
        k: (
            v.to(torch.float32)
            if isinstance(v, torch.Tensor) and v.is_floating_point()
            else v
        )
        for k, v in kw.items()
    }
    st_bf16 = deepwave.Storage(mode="device", dtype=torch.bfloat16)
    pos_d = [m.clone().requires_grad_(True) for m in pos_f32]
    out_d = deepwave.elastic(*pos_d, 10.0, 0.0004, **kw_f32, storage=st_bf16)
    g_d = torch.autograd.grad(out_d.receiver_amplitudes_p.pow(2).sum(), pos_d)

    pos_rb = [m.clone().requires_grad_(True) for m in pos_f32]
    out_rb = deepwave.checkpointing.revolve(
        deepwave.elastic,
        *pos_rb,
        10.0,
        0.0004,
        **kw_f32,
        storage=st_bf16,
        n_segments=2,
        max_checkpoints=2,
    )
    g_rb = torch.autograd.grad(out_rb.receiver_amplitudes_p.pow(2).sum(), pos_rb)

    pos_sb = [m.clone().requires_grad_(True) for m in pos_f32]
    out_sb = deepwave.survey(
        deepwave.elastic,
        *pos_sb,
        10.0,
        0.0004,
        **kw_f32,
        storage=st_bf16,
        max_shots_per_batch=1,
    )
    g_sb = torch.autograd.grad(out_sb.receiver_amplitudes_p.pow(2).sum(), pos_sb)
    for idx, (gd, gr, gs) in enumerate(zip(g_d, g_rb, g_sb, strict=True)):
        assert_strict_parity(
            gr, gd, rtol=1e-5, require_nonzero=True, label=f"bf16-rev[{idx}]"
        )
        assert_strict_parity(
            gs, gd, rtol=1e-5, require_nonzero=True, label=f"bf16-surv[{idx}]"
        )


def test_survey_bare_unpadded_initial_wavefield_and_initial_state_validation() -> None:
    """survey() handles bare unpadded wavefields and rejects invalid initial_state."""
    g = torch.Generator(device="cpu").manual_seed(941)
    # 1. Without survey_pad: shot 0 has a receiver near the far edge so the
    #    global domain is the full (20, 20) model while shot 1 alone would fit
    #    in (12, 12). Micro-batches must share the global padded domain.
    v0 = 1500.0 + 180.0 * torch.rand((20, 20), generator=g, dtype=torch.float64)
    wf0_base = torch.randn((2, 20, 20), generator=g, dtype=torch.float64)
    src = torch.randn((2, 1, 8), generator=g, dtype=torch.float64)
    sloc = torch.tensor([[[10, 10]], [[6, 6]]], dtype=torch.long)
    rloc = torch.tensor([[[17, 17]], [[5, 5]]], dtype=torch.long)

    v_ref = v0.clone().requires_grad_(True)
    wf_ref = wf0_base.clone().requires_grad_(True)
    out_ref = deepwave.scalar(
        v_ref,
        10.0,
        0.0005,
        source_amplitudes=src,
        source_locations=sloc,
        receiver_locations=rloc,
        initial_state={"wavefield_0": wf_ref},
        origin=[0, 0],
        pml_width=4,
        pml_freq=10.0,
        max_vel=2000.0,
        backend="eager",
    )
    w = torch.randn_like(out_ref.receiver_amplitudes)
    gv_ref, gwf_ref = torch.autograd.grad(
        (out_ref.receiver_amplitudes * w).sum(), (v_ref, wf_ref)
    )

    v_s = v0.clone().requires_grad_(True)
    wf_s = wf0_base.clone().requires_grad_(True)
    out_s = deepwave.survey(
        deepwave.scalar,
        v_s,
        10.0,
        0.0005,
        source_amplitudes=src,
        source_locations=sloc,
        receiver_locations=rloc,
        initial_state={"wavefield_0": wf_s},
        origin=[0, 0],
        pml_width=4,
        pml_freq=10.0,
        max_vel=2000.0,
        max_shots_per_batch=1,
        backend="compiled",
    )
    assert_strict_parity(
        out_s.receiver_amplitudes,
        out_ref.receiver_amplitudes,
        rtol=1e-11,
        require_nonzero=True,
        label="bare-unpadded-rec",
    )
    gv_s, gwf_s = torch.autograd.grad(
        (out_s.receiver_amplitudes * w).sum(), (v_s, wf_s)
    )
    assert_strict_parity(
        gv_s, gv_ref, rtol=1e-11, require_nonzero=True, label="bare-unpadded-gv"
    )
    assert_strict_parity(
        gwf_s, gwf_ref, rtol=1e-11, require_nonzero=True, label="bare-unpadded-gwf"
    )

    # 2. With survey_pad=3: unpadded wavefield matching cropped extent (12, 12)
    #    must not be re-cropped or rejected on micro-batches.
    v_big = 1500.0 + 180.0 * torch.rand((24, 24), generator=g, dtype=torch.float64)
    sl_pad = torch.tensor([[[8, 8]], [[10, 10]]], dtype=torch.long)
    rl_pad = torch.tensor([[[12, 12]], [[13, 13]]], dtype=torch.long)
    # Survey extent: [8-3, 13+3+1) = [5, 17) -> shape (12, 12).
    wf_pad_base = torch.randn((2, 12, 12), generator=g, dtype=torch.float64)

    vp_ref = v_big.clone().requires_grad_(True)
    wfp_ref = wf_pad_base.clone().requires_grad_(True)
    out_p_ref = deepwave.scalar(
        vp_ref,
        10.0,
        0.0005,
        source_amplitudes=src,
        source_locations=sl_pad,
        receiver_locations=rl_pad,
        wavefield_0=wfp_ref,
        survey_pad=3,
        pml_width=4,
        pml_freq=10.0,
        max_vel=2000.0,
        backend="eager",
    )
    wp = torch.randn_like(out_p_ref.receiver_amplitudes)
    gvp_ref, gwfp_ref = torch.autograd.grad(
        (out_p_ref.receiver_amplitudes * wp).sum(), (vp_ref, wfp_ref)
    )

    vp_s = v_big.clone().requires_grad_(True)
    wfp_s = wf_pad_base.clone().requires_grad_(True)
    out_p_s = deepwave.survey(
        deepwave.scalar,
        vp_s,
        10.0,
        0.0005,
        source_amplitudes=src,
        source_locations=sl_pad,
        receiver_locations=rl_pad,
        wavefield_0=wfp_s,
        survey_pad=3,
        pml_width=4,
        pml_freq=10.0,
        max_vel=2000.0,
        max_shots_per_batch=1,
        backend="compiled",
    )
    assert out_p_s.info.origin == out_p_ref.info.origin
    assert out_p_s.auxiliary_state.origin == out_p_ref.auxiliary_state.origin
    assert_strict_parity(
        out_p_s.receiver_amplitudes,
        out_p_ref.receiver_amplitudes,
        rtol=1e-11,
        require_nonzero=True,
        label="bare-survey-pad-rec",
    )
    gvp_s, gwfp_s = torch.autograd.grad(
        (out_p_s.receiver_amplitudes * wp).sum(), (vp_s, wfp_s)
    )
    assert_strict_parity(
        gvp_s, gvp_ref, rtol=1e-11, require_nonzero=True, label="bare-survey-pad-gv"
    )
    assert_strict_parity(
        gwfp_s, gwfp_ref, rtol=1e-11, require_nonzero=True, label="bare-survey-pad-gwf"
    )

    # 3. Invalid initial_state containers/keys are rejected even when
    #    auxiliary_state is present (needs_global_plan=False path on multi-device).
    with pytest.raises(deepwave.DeepwaveTypeError, match="initial_state"):
        deepwave.survey(
            deepwave.scalar,
            v0,
            10.0,
            0.0005,
            source_amplitudes=src,
            source_locations=sloc,
            receiver_locations=rloc,
            initial_state=123,  # type: ignore[arg-type]
            pml_width=4,
            pml_freq=10.0,
            max_shots_per_batch=1,
        )
    with pytest.raises(deepwave.DeepwaveTypeError, match="auxiliary_state"):
        deepwave.survey(
            deepwave.scalar,
            v0,
            10.0,
            0.0005,
            source_amplitudes=src,
            source_locations=sloc,
            receiver_locations=rloc,
            initial_state={"auxiliary_state": "bad"},
            pml_width=4,
            pml_freq=10.0,
            max_shots_per_batch=1,
        )
    with pytest.raises(deepwave.DeepwaveValueError, match="unexpected key"):
        deepwave.survey(
            deepwave.scalar,
            v0,
            10.0,
            0.0005,
            source_amplitudes=src,
            source_locations=sloc,
            receiver_locations=rloc,
            initial_state={
                "wavefield_0": out_ref.wavefield_0.detach(),
                "auxiliary_state": out_ref.auxiliary_state.detach(),
                "bogus_key": out_ref.wavefield_0.detach(),
            },
            pml_width=4,
            pml_freq=10.0,
            max_vel=2000.0,
            devices=["cpu"],
            max_shots_per_batch=1,
        )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_survey_heterogeneous_cpu_cuda_parallel_parity() -> None:
    """Heterogeneous CPU + CUDA parallel survey() matches eager fwd+bwd."""
    v0, src0, sloc, rloc = _scalar_problem("cpu", n_shots=4, nt=5, seed=701)
    v_ref = v0.clone().requires_grad_(True)
    out_ref = deepwave.scalar(
        v_ref,
        10.0,
        0.0005,
        source_amplitudes=src0,
        source_locations=sloc,
        receiver_locations=rloc,
        pml_width=2,
        pml_freq=10.0,
        max_vel=2000.0,
        backend="eager",
    )
    w = torch.randn_like(out_ref.receiver_amplitudes)
    (out_ref.receiver_amplitudes * w).sum().backward()

    v_s = v0.clone().requires_grad_(True)
    out_s = deepwave.survey(
        deepwave.scalar,
        v_s,
        10.0,
        0.0005,
        source_amplitudes=src0,
        source_locations=sloc,
        receiver_locations=rloc,
        pml_width=2,
        pml_freq=10.0,
        max_vel=2000.0,
        devices=["cpu", "cuda:0"],
        max_shots_per_batch=1,
        backend="compiled",
    )
    assert out_s.receiver_amplitudes.device == v_s.device
    assert_strict_parity(
        out_s.receiver_amplitudes,
        out_ref.receiver_amplitudes,
        rtol=1e-11,
        require_nonzero=True,
        label="survey-hetero-rec",
    )
    (out_s.receiver_amplitudes * w).sum().backward()
    assert v_s.grad is not None
    assert v_ref.grad is not None
    assert_strict_parity(
        v_s.grad,
        v_ref.grad,
        rtol=1e-11,
        require_nonzero=True,
        label="survey-hetero-grad",
    )
