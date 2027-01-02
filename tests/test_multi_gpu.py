"""Real multi-GPU safety, isolation, concurrency, and stream verification suite.

Runs on machines with >= 2 CUDA devices (skipped cleanly on single-GPU or
CPU-only hosts). Verifies every native engine (nodal, acoustic, elastic /
viscoelastic) under:

1. Cross-device exact parity between ``cuda:0`` and ``cuda:1`` (forward + grad).
2. Non-current device execution: invoking a propagator on ``cuda:1`` while
   ``torch.cuda.current_device() == 0`` preserves the caller's CUDA device
   and context (``DwCudaCtxGuard``).
3. Concurrent multi-threaded execution on ``cuda:0`` and ``cuda:1`` via
   ``ThreadPoolExecutor`` (no global/``__constant__`` device state races).
4. Non-default CUDA streams across devices with cached CPML profile reuse.
"""

from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from typing import TYPE_CHECKING, Any

import determinism_cases as dc
import pytest
import torch
from helpers import output_tensors, primary_receiver

import deepwave

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.gpu]

_ONE_GPU = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="Requires at least 1 CUDA device",
)
_TWO_GPU = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="Requires at least 2 CUDA devices",
)


def _run_engine_on_device(
    prop: str, device_idx: int, *, use_non_default_stream: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    dev = torch.device(f"cuda:{device_idx}")
    g = torch.Generator(device="cpu").manual_seed(2025)
    shape = (12, 13)
    sa = torch.randn((2, 1, 6), generator=g, dtype=torch.float64).to(dev)
    sl = torch.tensor([[[6, 6]], [[6, 7]]], dtype=torch.long, device=dev)
    rl = torch.tensor([[[6, 8]], [[7, 8]]], dtype=torch.long, device=dev)

    stream = torch.cuda.Stream(device=dev) if use_non_default_stream else None
    ctx = torch.cuda.stream(stream) if stream is not None else torch.cuda.device(dev)

    with ctx, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if prop == "scalar":
            m0 = (
                (1500.0 + 300.0 * torch.rand(shape, generator=g, dtype=torch.float64))
                .to(dev)
                .requires_grad_(True)
            )
            out = deepwave.scalar(
                m0,
                [5.0, 6.0],
                5e-4,
                source_amplitudes=sa,
                source_locations=sl,
                receiver_locations=rl,
                pml_width=2,
                pml_freq=25.0,
                max_vel=2500.0,
                backend="compiled",
            )
        elif prop == "acoustic":
            m0 = (
                (1500.0 + 300.0 * torch.rand(shape, generator=g, dtype=torch.float64))
                .to(dev)
                .requires_grad_(True)
            )
            rho = (
                1000.0 + 200.0 * torch.rand(shape, generator=g, dtype=torch.float64)
            ).to(dev)
            out = deepwave.acoustic(
                m0,
                rho,
                [5.0, 6.0],
                5e-4,
                source_amplitudes_volume_rate=sa,
                source_locations_volume_rate=sl,
                receiver_locations_p=rl,
                pml_width=2,
                pml_freq=25.0,
                max_vel=2500.0,
                backend="compiled",
            )
        elif prop == "elastic":
            m0 = (
                (3.5e9 + 5e8 * torch.rand(shape, generator=g, dtype=torch.float64))
                .to(dev)
                .requires_grad_(True)
            )
            mu = (2.0e9 + 3e8 * torch.rand(shape, generator=g, dtype=torch.float64)).to(
                dev
            )
            buoy = (
                0.0009 + 0.0002 * torch.rand(shape, generator=g, dtype=torch.float64)
            ).to(dev)
            out = deepwave.elastic(
                m0,
                mu,
                buoy,
                [5.0, 6.0],
                4e-4,
                source_amplitudes_pressure_rate=sa,
                source_locations_pressure_rate=sl,
                receiver_locations_p=rl,
                pml_width=2,
                pml_freq=25.0,
                max_vel=4500.0,
                backend="compiled",
            )
        elif prop == "viscoelastic":
            m0 = (
                (3.5e9 + 5e8 * torch.rand(shape, generator=g, dtype=torch.float64))
                .to(dev)
                .requires_grad_(True)
            )
            mu = (2.0e9 + 3e8 * torch.rand(shape, generator=g, dtype=torch.float64)).to(
                dev
            )
            buoy = (
                0.0009 + 0.0002 * torch.rand(shape, generator=g, dtype=torch.float64)
            ).to(dev)
            qk = (25.0 + 20.0 * torch.rand(shape, generator=g, dtype=torch.float64)).to(
                dev
            )
            qs = (22.0 + 20.0 * torch.rand(shape, generator=g, dtype=torch.float64)).to(
                dev
            )
            out = deepwave.viscoelastic(
                m0,
                mu,
                buoy,
                qk,
                qs,
                [5.0, 6.0],
                4e-4,
                source_amplitudes_pressure_rate=sa,
                source_locations_pressure_rate=sl,
                receiver_locations_p=rl,
                pml_width=2,
                pml_freq=25.0,
                q_freq=25.0,
                max_vel=4500.0,
                backend="compiled",
            )
        else:
            raise ValueError(prop)

        rec = primary_receiver(out)
        assert rec.abs().max().item() > 0.0
        (rec**2).sum().backward()
        assert m0.grad is not None
        assert m0.grad.abs().max().item() > 0.0
        if stream is not None:
            stream.synchronize()
        return rec.detach().cpu(), m0.grad.detach().cpu()


@_TWO_GPU
@pytest.mark.parametrize("prop", ["scalar", "acoustic", "elastic", "viscoelastic"])
def test_two_gpu_cross_device_parity_and_context_preservation(prop: str) -> None:
    """cuda:1 matches cuda:0 exactly and preserves caller's current CUDA device."""
    torch.cuda.set_device(0)
    rec0, grad0 = _run_engine_on_device(prop, 0)
    assert torch.cuda.current_device() == 0

    # Run on cuda:1 WITHOUT switching caller's current device!
    dev1 = torch.device("cuda:1")
    g = torch.Generator(device="cpu").manual_seed(2025)
    shape = (12, 13)
    sa = torch.randn((2, 1, 6), generator=g, dtype=torch.float64).to(dev1)
    sl = torch.tensor([[[6, 6]], [[6, 7]]], dtype=torch.long, device=dev1)
    rl = torch.tensor([[[6, 8]], [[7, 8]]], dtype=torch.long, device=dev1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if prop == "scalar":
            m0 = (
                (1500.0 + 300.0 * torch.rand(shape, generator=g, dtype=torch.float64))
                .to(dev1)
                .requires_grad_(True)
            )
            out1 = deepwave.scalar(
                m0,
                [5.0, 6.0],
                5e-4,
                source_amplitudes=sa,
                source_locations=sl,
                receiver_locations=rl,
                pml_width=2,
                pml_freq=25.0,
                max_vel=2500.0,
                backend="compiled",
            )
        elif prop == "acoustic":
            m0 = (
                (1500.0 + 300.0 * torch.rand(shape, generator=g, dtype=torch.float64))
                .to(dev1)
                .requires_grad_(True)
            )
            rho = (
                1000.0 + 200.0 * torch.rand(shape, generator=g, dtype=torch.float64)
            ).to(dev1)
            out1 = deepwave.acoustic(
                m0,
                rho,
                [5.0, 6.0],
                5e-4,
                source_amplitudes_volume_rate=sa,
                source_locations_volume_rate=sl,
                receiver_locations_p=rl,
                pml_width=2,
                pml_freq=25.0,
                max_vel=2500.0,
                backend="compiled",
            )
        elif prop == "elastic":
            m0 = (
                (3.5e9 + 5e8 * torch.rand(shape, generator=g, dtype=torch.float64))
                .to(dev1)
                .requires_grad_(True)
            )
            mu = (2.0e9 + 3e8 * torch.rand(shape, generator=g, dtype=torch.float64)).to(
                dev1
            )
            buoy = (
                0.0009 + 0.0002 * torch.rand(shape, generator=g, dtype=torch.float64)
            ).to(dev1)
            out1 = deepwave.elastic(
                m0,
                mu,
                buoy,
                [5.0, 6.0],
                4e-4,
                source_amplitudes_pressure_rate=sa,
                source_locations_pressure_rate=sl,
                receiver_locations_p=rl,
                pml_width=2,
                pml_freq=25.0,
                max_vel=4500.0,
                backend="compiled",
            )
        else:
            m0 = (
                (3.5e9 + 5e8 * torch.rand(shape, generator=g, dtype=torch.float64))
                .to(dev1)
                .requires_grad_(True)
            )
            mu = (2.0e9 + 3e8 * torch.rand(shape, generator=g, dtype=torch.float64)).to(
                dev1
            )
            buoy = (
                0.0009 + 0.0002 * torch.rand(shape, generator=g, dtype=torch.float64)
            ).to(dev1)
            qk = (25.0 + 20.0 * torch.rand(shape, generator=g, dtype=torch.float64)).to(
                dev1
            )
            qs = (22.0 + 20.0 * torch.rand(shape, generator=g, dtype=torch.float64)).to(
                dev1
            )
            out1 = deepwave.viscoelastic(
                m0,
                mu,
                buoy,
                qk,
                qs,
                [5.0, 6.0],
                4e-4,
                source_amplitudes_pressure_rate=sa,
                source_locations_pressure_rate=sl,
                receiver_locations_p=rl,
                pml_width=2,
                pml_freq=25.0,
                q_freq=25.0,
                max_vel=4500.0,
                backend="compiled",
            )
        rec1_t = primary_receiver(out1)
        assert rec1_t.abs().max().item() > 0.0
        (rec1_t**2).sum().backward()
        assert torch.cuda.current_device() == 0
        assert m0.grad is not None
        assert m0.grad.abs().max().item() > 0.0
        rec1, grad1 = rec1_t.detach().cpu(), m0.grad.detach().cpu()

    from helpers import assert_strict_parity

    # Use scale-relative parity (no fixed atol) so elastic/viscoelastic
    # gradients of O(1e-18) are never vacuously passed by atol=1e-12.
    assert_strict_parity(
        rec0, rec1, rtol=1e-12, require_nonzero=True, label=f"2gpu/{prop}/rec"
    )
    assert_strict_parity(
        grad0, grad1, rtol=1e-12, require_nonzero=True, label=f"2gpu/{prop}/grad"
    )


@_TWO_GPU
@pytest.mark.parametrize("prop", ["scalar", "acoustic", "elastic", "viscoelastic"])
def test_two_gpu_concurrent_threads_and_non_default_streams(prop: str) -> None:
    """Concurrent threads on cuda:0 and cuda:1 with non-default streams match."""
    from helpers import assert_strict_parity

    with ThreadPoolExecutor(max_workers=2) as pool:
        f0 = pool.submit(_run_engine_on_device, prop, 0, use_non_default_stream=True)
        f1 = pool.submit(_run_engine_on_device, prop, 1, use_non_default_stream=True)
        rec0, grad0 = f0.result()
        rec1, grad1 = f1.result()

    assert_strict_parity(
        rec0, rec1, rtol=1e-12, require_nonzero=True, label=f"2gpu_conc/{prop}/rec"
    )
    assert_strict_parity(
        grad0, grad1, rtol=1e-12, require_nonzero=True, label=f"2gpu_conc/{prop}/grad"
    )


@_TWO_GPU
@pytest.mark.parametrize(
    ("storage_mode", "compressed"),
    [("device", False), ("cpu", True), ("disk", False), ("disk", True)],
)
def test_native_forward_backward_restore_current_device(
    storage_mode: str, compressed: bool, tmp_path: Path
) -> None:
    """Forward, callbacks, and adjoint on cuda:1 leave cuda:0 current."""
    torch.cuda.set_device(0)
    model = torch.full(
        (24, 24),
        1500.0,
        dtype=torch.float32,
        device="cuda:1",
        requires_grad=True,
    )
    amplitudes = torch.zeros((1, 1, 24), device="cuda:1")
    amplitudes[0, 0, 3] = 1.0
    amplitudes.requires_grad_()
    locations = torch.tensor([[[12, 12]]], device="cuda:1")
    receiver_locations = torch.tensor([[[12, 13]]], device="cuda:1")
    forward_devices: list[int] = []
    backward_devices: list[int] = []

    def forward_callback(_state: object) -> None:
        forward_devices.append(torch.cuda.current_device())

    def backward_callback(_state: object) -> None:
        backward_devices.append(torch.cuda.current_device())

    assert torch.cuda.current_device() == 0
    output = deepwave.scalar(
        model,
        10.0,
        0.001,
        source_amplitudes=amplitudes,
        source_locations=locations,
        receiver_locations=receiver_locations,
        pml_width=4,
        pml_freq=15.0,
        max_vel=1500.0,
        backend="compiled",
        storage_mode=storage_mode,
        storage_path=tmp_path if storage_mode == "disk" else None,
        storage_compression=compressed,
        forward_callback=forward_callback,
        backward_callback=backward_callback,
        callback_frequency=5,
    )
    assert torch.cuda.current_device() == 0
    output.receiver_amplitudes.square().sum().backward()
    assert torch.cuda.current_device() == 0
    assert forward_devices
    assert all(device == 0 for device in forward_devices)
    assert backward_devices
    assert all(device == 1 for device in backward_devices)
    assert model.grad is not None
    assert model.grad.abs().max() > 0
    assert amplitudes.grad is not None
    assert amplitudes.grad.abs().max() > 0


def _run_concurrent_case(
    name: str,
    dt: float,
    pml_freq: float,
    storage_mode: str,
    barrier: Barrier | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[str]]:
    device = torch.device("cuda:0")
    kwargs, leaves, names = dc.build_case(name, device, backend="compiled", nt=96)
    models = kwargs.pop("_models")
    kwargs.update(pml_freq=pml_freq, storage_mode=storage_mode)
    if storage_mode == "cpu":
        kwargs.update(
            storage_compression=True,
            forward_callback=lambda _: None,
            backward_callback=lambda _: None,
            callback_frequency=13,
        )
    if barrier is not None:
        barrier.wait(timeout=30)
    out: Any = getattr(deepwave, name)(*models, dc.DX, dt, **kwargs)
    tensors = output_tensors(out)
    loss = sum(t.square().sum() for t in tensors)
    grads = torch.autograd.grad(loss, leaves, allow_unused=True)
    torch.cuda.synchronize(device)
    return (
        [t.detach().clone() for t in tensors],
        [
            torch.zeros((), device=device) if g is None else g.detach().clone()
            for g in grads
        ],
        names,
    )


@_ONE_GPU
@pytest.mark.parametrize(
    ("name", "storage_mode"),
    [("scalar", "device"), ("acoustic_born", "cpu"), ("elastic_vti", "device")],
)
def test_same_device_concurrent_configuration(name: str, storage_mode: str) -> None:
    """Concurrent calls with different configs agree bitwise with serial runs."""
    torch.cuda.set_device(0)
    settings = ((0.001, 15.0), (0.0007, 25.0))
    serial = [
        _run_concurrent_case(name, dt, freq, storage_mode) for dt, freq in settings
    ]
    serial_repeat = [
        _run_concurrent_case(name, dt, freq, storage_mode) for dt, freq in settings
    ]
    for first, second in zip(serial, serial_repeat, strict=True):
        for first_group, second_group in zip(first[:2], second[:2], strict=True):
            assert all(
                torch.equal(a, b)
                for a, b in zip(first_group, second_group, strict=True)
            )
    for outputs, grads, names in serial:
        assert any(t.abs().max().item() > 0 for t in outputs)
        for kind in ("model:", "source:"):
            assert any(
                t.abs().max().item() > 0
                for name_, t in zip(names, grads, strict=True)
                if name_.startswith(kind)
            )

    with ThreadPoolExecutor(max_workers=2) as pool:
        for repeat in range(8):
            barrier = Barrier(2)
            futures = [
                pool.submit(_run_concurrent_case, name, dt, freq, storage_mode, barrier)
                for dt, freq in settings
            ]
            parallel = [future.result(timeout=60) for future in futures]
            for case, (actual, expected) in enumerate(
                zip(parallel, serial, strict=True)
            ):
                for actual_tensors, expected_tensors in zip(
                    actual[:2], expected[:2], strict=True
                ):
                    for index, (got, want) in enumerate(
                        zip(actual_tensors, expected_tensors, strict=True)
                    ):
                        assert torch.equal(got, want), (
                            f"{name} repeat={repeat} case={case} tensor={index} "
                            f"max_abs={(got - want).abs().max().item()}"
                        )


@_ONE_GPU
@pytest.mark.parametrize("family", ["acoustic_born", "elastic", "elastic_born"])
def test_one_dimensional_cuda_receiver_and_parameter_gradients(family: str) -> None:
    """Exercise nonzero physical signals and derivatives in compiled CUDA 1D."""
    device = torch.device("cuda")
    dtype = torch.float64
    grid_size = 14
    nt = 24
    profile = torch.linspace(-1.0, 1.0, grid_size, dtype=dtype, device=device)

    values = {
        "v": 1500.0 * (1.0 + 0.01 * profile),
        "rho": 2000.0 * (1.0 + 0.01 * profile),
        "lamb": 4.0e9 * (1.0 + 0.01 * profile),
        "mu": 2.0e9 * (1.0 + 0.01 * profile),
        "buoyancy": 5.0e-4 * (1.0 - 0.01 * profile),
    }
    perturbation_values = {
        "dv": 10.0 * (1.0 + 0.05 * profile),
        "drho": 5.0 * (1.0 + 0.05 * profile),
        "dlamb": 1.0e7 * (1.0 + 0.05 * profile),
        "dmu": 5.0e6 * (1.0 + 0.05 * profile),
        "dbuoyancy": 1.0e-5 * (1.0 + 0.05 * profile),
    }
    spec = deepwave.spec(family)
    perturbation_names = set(perturbation_values)
    leaves_by_name: dict[str, torch.Tensor] = {}
    models: list[torch.Tensor] = []
    keyword_args: dict[str, Any] = {}
    for name in spec.model_names(1):
        if name in perturbation_names:
            leaf = perturbation_values[name].detach().requires_grad_()
            keyword_args[name] = leaf
        else:
            leaf = values[name].detach().requires_grad_()
            models.append(leaf)
        leaves_by_name[name] = leaf

    source_channel = spec.source_channels(1)[0]
    source = torch.zeros((1, 1, nt), dtype=dtype, device=device)
    source[0, 0, 1] = 1.0
    source[0, 0, 2] = -0.5
    source = source.requires_grad_()
    source_location = torch.tensor([[[6]]], dtype=torch.long, device=device)
    receiver_location = torch.tensor([[[7]]], dtype=torch.long, device=device)
    keyword_args[spec.source_amplitudes_kwarg(source_channel)] = source
    keyword_args[spec.source_locations_kwarg(source_channel)] = source_location

    for channel in spec.receiver_channels(1):
        keyword_args[spec.receiver_locations_kwarg(channel)] = receiver_location
    if spec.has_bg_receivers:
        for channel in spec.bg_receiver_channels(1):
            keyword_args[spec.bg_receiver_locations_kwarg(channel)] = receiver_location

    output = getattr(deepwave, family)(
        *models,
        5.0,
        0.0002,
        **keyword_args,
        pml_width=3,
        pml_freq=25.0,
        max_vel=4000.0,
        accuracy=8,
        backend="compiled",
        storage_mode="device",
    )
    receiver_outputs = {
        name: tensor
        for name, tensor in output.as_dict().items()
        if "receiver_amplitudes" in name
    }
    assert set(receiver_outputs) == set(spec.receiver_names(1))
    for receiver in receiver_outputs.values():
        assert torch.isfinite(receiver).all()
        assert torch.count_nonzero(receiver).item() > 0

    loss = sum(receiver.square().sum() for receiver in receiver_outputs.values())
    assert isinstance(loss, torch.Tensor)
    assert torch.isfinite(loss)
    assert loss.item() > 0.0
    gradient_names = [*leaves_by_name, "source_amplitudes"]
    gradient_leaves = [*leaves_by_name.values(), source]
    gradients = torch.autograd.grad(loss, gradient_leaves)
    for name, gradient in zip(gradient_names, gradients, strict=True):
        assert torch.isfinite(gradient).all(), name
        assert torch.count_nonzero(gradient).item() > 0, name


@_TWO_GPU
@pytest.mark.parametrize(
    "prop",
    [
        "scalar_born",
        "acoustic_born",
        "acoustic_vti",
        "elastic_born",
        "elastic_vti",
        "viscoacoustic",
    ],
)
def test_two_gpu_remaining_propagators_parity_context_and_streams(prop: str) -> None:
    """All remaining 6 propagators satisfy 2-GPU parity, ctx guard, & stream safety."""
    from helpers import assert_strict_parity

    def _run(
        dev_idx: int, *, non_default_stream: bool = False
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        dev = torch.device(f"cuda:{dev_idx}")
        kwargs, leaves, _ = dc.build_case(prop, dev, backend="compiled", nt=16)
        models = kwargs.pop("_models")
        stream = torch.cuda.Stream(device=dev) if non_default_stream else None
        ctx = (
            torch.cuda.stream(stream) if stream is not None else torch.cuda.device(dev)
        )
        with ctx, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out: Any = getattr(deepwave, prop)(*models, dc.DX, 4e-4, **kwargs)
            rec = primary_receiver(out)
            grads = torch.autograd.grad(rec.pow(2).sum(), leaves)
            if stream is not None:
                stream.synchronize()
            return rec.detach().cpu(), [g.detach().cpu() for g in grads]

    torch.cuda.set_device(0)
    rec0, grads0 = _run(0)
    assert torch.cuda.current_device() == 0

    # Non-current device execution on cuda:1 must leave current_device == 0.
    kwargs1, leaves1, _ = dc.build_case(
        prop, torch.device("cuda:1"), backend="compiled", nt=16
    )
    models1 = kwargs1.pop("_models")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out1: Any = getattr(deepwave, prop)(*models1, dc.DX, 4e-4, **kwargs1)
        rec1_nc = primary_receiver(out1)
        grads1_nc = torch.autograd.grad(rec1_nc.pow(2).sum(), leaves1)
    assert torch.cuda.current_device() == 0
    assert_strict_parity(
        rec1_nc.detach().cpu(),
        rec0,
        rtol=1e-12,
        require_nonzero=True,
        label=f"2gpu_rem/{prop}/nc_rec",
    )
    for idx, (g1, g0) in enumerate(zip(grads1_nc, grads0, strict=True)):
        assert_strict_parity(
            g1.detach().cpu(),
            g0,
            rtol=1e-12,
            require_nonzero=True,
            label=f"2gpu_rem/{prop}/nc_grad[{idx}]",
        )

    # Concurrent threads on cuda:0 and cuda:1 with non-default streams.
    with ThreadPoolExecutor(max_workers=2) as pool:
        f0 = pool.submit(_run, 0, non_default_stream=True)
        f1 = pool.submit(_run, 1, non_default_stream=True)
        c_rec0, c_grads0 = f0.result()
        c_rec1, c_grads1 = f1.result()
    assert_strict_parity(
        c_rec0,
        c_rec1,
        rtol=1e-12,
        require_nonzero=True,
        label=f"2gpu_rem_conc/{prop}/rec",
    )
    for idx, (g0, g1) in enumerate(zip(c_grads0, c_grads1, strict=True)):
        assert_strict_parity(
            g0,
            g1,
            rtol=1e-12,
            require_nonzero=True,
            label=f"2gpu_rem_conc/{prop}/grad[{idx}]",
        )
