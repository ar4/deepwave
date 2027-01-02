"""Tests for the unified native C ABI, binary hygiene, storage, and CUDA streams."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from helpers import assert_strict_parity, primary_receiver

import deepwave
from deepwave import scalar
from deepwave._engine import native as _native

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.platform_wheel_smoke import (  # noqa: E402
    EXPECTED_ABI_SYMBOLS,
    EXPECTED_CUDA_MODULES,
    check_native_abi,
    inspect_cuda_bundle,
)

_DEVICES = ["cpu"] + (
    [pytest.param("cuda", marks=pytest.mark.gpu)] if torch.cuda.is_available() else []
)


def test_unified_abi_symbols_and_version() -> None:
    """Native shared library exports the 6 unified ABI symbols with matching version."""
    dll = _native.dll

    assert dll is not None
    pkg_dir = Path(deepwave.__file__).resolve().parent
    env_bundle = os.environ.get("DEEPWAVE_CUDA_FATBIN")
    bundle = Path(env_bundle) if env_bundle else (pkg_dir / "deepwave_cuda.dwfb")
    check_native_abi(
        dll,
        bundle if bundle.is_file() else None,
        expected_abi_version=_native.DW_ABI_VERSION,
        require_cuda=torch.cuda.is_available(),
    )
    for sym in EXPECTED_ABI_SYMBOLS:
        assert hasattr(dll, sym), f"missing ABI symbol {sym}"
    assert int(dll.dw_abi_version()) == _native.DW_ABI_VERSION
    assert isinstance(int(dll.dw_cpu_features()), int)


def test_native_binary_hygiene() -> None:
    """Shared library has no forbidden deps and exports only the 6-symbol ABI."""
    pkg_dir = Path(deepwave.__file__).resolve().parent
    env_lib = os.environ.get("DEEPWAVE_NATIVE_LIBRARY")
    if env_lib and Path(env_lib).is_file():
        so_path = Path(env_lib)
    else:
        so_files = list(pkg_dir.glob("libdeepwave_C.*"))
        if so_files:
            so_path = so_files[0]
        else:
            # Editable scikit-build-core installs keep Python files in src/
            # while placing the compiled shared library in site-packages.
            loaded = Path(getattr(_native.dll, "_name", "")).resolve()
            assert loaded.is_file(), (
                "native library not found beside deepwave package or via loaded DLL"
            )
            so_path = loaded

    env_bundle = os.environ.get("DEEPWAVE_CUDA_FATBIN")
    bundle = Path(env_bundle) if env_bundle else (pkg_dir / "deepwave_cuda.dwfb")
    if bundle.is_file():
        assert EXPECTED_CUDA_MODULES.issubset(inspect_cuda_bundle(bundle))

    readelf_bin = shutil.which("readelf") if sys.platform.startswith("linux") else None
    if readelf_bin:
        proc = subprocess.run(  # noqa: S603 - fixed readelf binary and local .so
            [readelf_bin, "-d", str(so_path)],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        needed = [line for line in proc.stdout.splitlines() if "(NEEDED)" in line]
        forbidden = ("libtorch", "libpython", "libcudart", "libstdc++", "libc10")
        for line in needed:
            for bad in forbidden:
                assert bad not in line, f"forbidden DT_NEEDED dependency: {line}"

    nm_bin = shutil.which("nm") if sys.platform.startswith("linux") else None
    if nm_bin:
        proc = subprocess.run(  # noqa: S603 - fixed nm binary and local .so
            [nm_bin, "-D", "--defined-only", "--format=posix", str(so_path)],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        exported = {
            line.split()[0]
            for line in proc.stdout.splitlines()
            if line.strip() and not line.split()[0].startswith("_")
        }
        assert exported == set(EXPECTED_ABI_SYMBOLS), (
            f"unexpected exported ABI symbols: {sorted(exported)}"
        )


@pytest.mark.parametrize("device", _DEVICES)
def test_compiled_disk_gradient_uses_unicode_storage_path(
    tmp_path: Path, device: str
) -> None:
    """Disk checkpointing writes and reads gradients cleanly under non-ASCII paths."""
    if sys.getfilesystemencoding().lower() in ("ascii", "ansi_x3.4-1968"):
        pytest.skip("OS filesystem encoding is ASCII; cannot create non-ASCII paths")
    unicode_dir = tmp_path / "café_日本語"
    unicode_dir.mkdir()
    torch.manual_seed(0)
    v0 = torch.full((12, 12), 1500.0, dtype=torch.float64, device=device)
    amp0 = torch.randn(2, 1, 6, dtype=torch.float64, device=device)
    src = torch.tensor([[[6, 6]], [[5, 7]]], device=device)
    rec = torch.tensor([[[4, 5]], [[7, 6]]], device=device)

    grads = {}
    for mode in ("device", "disk"):
        v = v0.clone().requires_grad_(True)
        amp = amp0.clone().requires_grad_(True)
        out = scalar(
            v,
            5.0,
            0.001,
            source_amplitudes=amp,
            source_locations=src,
            receiver_locations=rec,
            pml_width=3,
            pml_freq=25.0,
            accuracy=4,
            storage_mode=mode,
            **({"storage_path": str(unicode_dir)} if mode == "disk" else {}),
            backend="compiled",
        )
        loss = (out.receiver_amplitudes**2).sum()
        grads[mode] = torch.autograd.grad(loss, (v, amp))

    for g_dev, g_disk in zip(grads["device"], grads["disk"], strict=True):
        assert torch.allclose(g_dev, g_disk, atol=1e-13, rtol=1e-12)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("shape", [(9,), (9, 7), (7, 7, 7)])
def test_storage_compression_small_and_zero_fields(
    device: str, dtype: torch.dtype, shape: tuple[int, ...]
) -> None:
    """8-bit storage compression handles tiny non-multiple-of-8 grids and zero input."""
    ndim = len(shape)
    v = torch.full(shape, 1500.0, dtype=dtype, device=device, requires_grad=True)
    amp = torch.zeros(1, 1, 4, dtype=dtype, device=device, requires_grad=True)
    center = [s // 2 for s in shape]
    loc = torch.tensor([[center]], device=device)
    out = scalar(
        v,
        5.0,
        0.0005,
        source_amplitudes=amp,
        source_locations=loc,
        receiver_locations=loc,
        pml_width=2,
        pml_freq=25.0,
        accuracy=2,
        storage_compression=True,
        backend="compiled",
    )
    loss = (out.receiver_amplitudes**2).sum() + (out.wavefield_0**2).sum()
    gv, ga = torch.autograd.grad(loss, (v, amp))
    assert torch.isfinite(gv).all()
    assert torch.isfinite(ga).all()
    assert ndim == len(shape)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_non_default_stream_and_cuda_graph_capture() -> None:
    """Native CUDA kernels run on non-default streams and capture into CUDA Graphs."""
    device = torch.device("cuda")
    torch.manual_seed(3)
    v = torch.full((24, 24), 1500.0, dtype=torch.float32, device=device)
    amp = torch.randn(2, 1, 8, dtype=torch.float32, device=device)
    src = torch.tensor([[[12, 12]], [[10, 14]]], device=device)
    rec = torch.tensor([[[8, 12]], [[14, 10]]], device=device)

    ref = scalar(
        v,
        5.0,
        0.001,
        source_amplitudes=amp,
        source_locations=src,
        receiver_locations=rec,
        pml_width=4,
        pml_freq=25.0,
        accuracy=4,
        backend="compiled",
    ).receiver_amplitudes.clone()

    # Non-default stream execution
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        out_stream = scalar(
            v,
            5.0,
            0.001,
            source_amplitudes=amp,
            source_locations=src,
            receiver_locations=rec,
            pml_width=4,
            pml_freq=25.0,
            accuracy=4,
            backend="compiled",
        ).receiver_amplitudes
    stream.synchronize()
    assert torch.equal(out_stream, ref)

    # CUDA Graph capture on deepwave.ops.laplacian_cpml (zero host-sync native op)
    u_static = torch.randn(2, 24, 24, dtype=torch.float32, device=device)
    ref_lap, _, _ = deepwave.ops.laplacian_cpml(
        u_static, (5.0, 5.0), accuracy=4, backend="compiled"
    )
    with torch.cuda.stream(stream):
        _ = deepwave.ops.laplacian_cpml(
            u_static, (5.0, 5.0), accuracy=4, backend="compiled"
        )
    stream.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        static_lap, _, _ = deepwave.ops.laplacian_cpml(
            u_static, (5.0, 5.0), accuracy=4, backend="compiled"
        )
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(static_lap, ref_lap)


def _probe_scalar_snapshot_value(
    x_val: float,
    *,
    device: str,
    storage: deepwave.Storage,
) -> float:
    """Recover the exact snapshot value stored/reloaded for ``x_val`` via 1-step bwd.

    With ``v = 0.25``, ``dx = 1.0``, ``dt = 1.0``, ``accuracy = 2``, ``pml_width = 0``:
    scalar stores ``w_store = 2 * v * dt^2 * L(u0) = 0.5 * L(u0)``. Setting
    ``u0[0, cy, cx + 1] = 2.0 * x_val`` gives ``w_store[cy, cx] = x_val``
    (exact) and ``d(u1[cy, cx]) / d(v[cy, cx]) = stored(x_val)``.
    """
    n = 9
    cy, cx = 4, 4
    v = torch.full((n, n), 0.25, dtype=torch.float64, device=device, requires_grad=True)
    u0 = torch.zeros((1, n, n), dtype=torch.float64, device=device)
    u0[0, cy, cx + 1] = 2.0 * x_val
    out = scalar(
        v,
        1.0,
        1.0,
        nt=1,
        wavefield_0=u0,
        origin=[0, 0],
        pml_width=0,
        boundary="free",
        accuracy=2,
        pml_freq=0.1,
        max_vel=0.25,
        storage=storage,
        check_inputs=False,
        check_output_finite=False,
        backend="compiled",
    )
    out.wavefield_0[0, cy, cx].backward()
    assert v.grad is not None
    return float(v.grad[cy, cx].item())


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    "peak",
    [1e-306, 1e-318, 1e-320, 1e-322, 5e-323],
)
def test_float64_subnormal_int8_storage_roundtrip(device: str, peak: float) -> None:
    """float64 subnormal INT8 decompression stays accurate down to ~DBL_TRUE_MIN."""
    got = _probe_scalar_snapshot_value(
        peak,
        device=device,
        storage=deepwave.Storage(mode="device", lossy_compression=True),
    )
    assert got > 0.0, f"subnormal {peak:e} underflowed to {got} on {device}"
    # The neighbouring cell (cy, cx + 1) in the same 8x8 block has
    # w_store = -4 * peak, so the block maximum is 4 * peak.
    block_max = 4.0 * peak
    min_subnormal = 5e-324
    assert abs(got - peak) <= block_max / 254.0 + block_max * 1e-6 + 2.0 * min_subnormal


@pytest.mark.parametrize("device", _DEVICES)
def test_float64_to_bfloat16_no_double_rounding(device: str) -> None:
    """Direct IEEE-754 RNE double->bfloat16 avoids double rounding at midpoints."""
    # Midpoint between 1 + 2^-7 (0x3F81, odd LSB) and 1 + 2*2^-7 (0x3F82, even)
    # minus 2^-33. Two-step (float)x rounds UP to the exact midpoint, and then
    # f32->bf16 ties-to-even rounds UP again to 1 + 2*2^-7 (wrong). Exact
    # single-rounded RNE must keep 1 + 2^-7.
    just_below_odd_mid = 1.0 + 2.0**-7 + 2.0**-8 - 2.0**-33
    just_above_even_mid = 1.0 + 2.0**-8 + 2.0**-33
    exact_even_mid = 1.0 + 2.0**-8
    exact_odd_mid = 1.0 + 2.0**-7 + 2.0**-8
    subnorm_below_half = 2.0**-134
    subnorm_above_half = 2.0**-134 * (1.0 + 2.0**-40)

    cases = [
        (just_below_odd_mid, 1.0 + 2.0**-7),
        (-just_below_odd_mid, -(1.0 + 2.0**-7)),
        (just_above_even_mid, 1.0 + 2.0**-7),
        (exact_even_mid, 1.0),
        (exact_odd_mid, 1.0 + 2.0**-6),
        (subnorm_below_half, 0.0),
        (subnorm_above_half, 2.0**-133),
    ]
    st = deepwave.Storage(mode="device", dtype=torch.bfloat16)
    for val, expected in cases:
        got = _probe_scalar_snapshot_value(val, device=device, storage=st)
        assert got == expected, (
            f"double->bf16 mismatch on {device} for {val!r}: "
            f"got {got!r}, expected {expected!r}"
        )


def test_c_abi_rejects_invalid_slabs_carriers_and_codecs() -> None:
    """Direct C-ABI guards reject stale ABI, mpml+slab, OOB slabs, and carrier+INT8."""
    import ctypes

    def _base_grid() -> _native.DwGrid:
        g = _native.DwGrid(
            ndim=2,
            accuracy=4,
            dtype=_native.DW_F32,
            is_cuda=0,
            device_id=0,
            n_threads=1,
            is_mpml=0,
            n_mech=0,
            ar_is_1d=0,
            has_bc=0,
            n_shots=1,
            nt=1,
            start_t=0,
            step_ratio=1,
            dt=0.001,
        )
        g.dims[:] = [1, 24, 24]
        g.pml_lo[:] = [0, 6, 6]
        g.pml_hi[:] = [1, 18, 18]
        g.pml_b_lo[:] = [0, 6, 6]
        g.pml_b_hi[:] = [1, 18, 18]
        g.slab_hi_beg[:] = [1, 24, 24]
        g.slab_shift[:] = [0, 0, 0]
        g.slab_len[:] = [1, 24, 24]
        g.rd[:] = [0.0, 0.2, 0.2]
        g.rd2[:] = [0.0, 0.04, 0.04]
        return g

    # 1. Stale ABI version 1 rejected.
    c_stale = _native.DwCall(
        abi_version=1,
        core=_native.DW_CORE_SCALAR,
        rheology=_native.DW_RHEO_SCALAR,
        direction=_native.DW_FWD,
        grid=_base_grid(),
    )
    assert _native.execute(c_stale) == -1
    assert _native.op_apply(_native.DW_OP_LAPLACIAN_CPML, c_stale) == -1

    # 2. is_mpml=1 with slab_shift > 0 rejected in BOTH dw_execute and dw_op_apply.
    g_mpml = _base_grid()
    g_mpml.is_mpml = 1
    g_mpml.slab_hi_beg[1] = 17
    g_mpml.slab_shift[1] = 4
    g_mpml.slab_len[1] = 20
    c_mpml = _native.DwCall(
        abi_version=_native.DW_ABI_VERSION,
        core=_native.DW_CORE_ELASTIC,
        rheology=_native.DW_RHEO_ELASTIC,
        direction=_native.DW_FWD,
        grid=g_mpml,
    )
    assert _native.execute(c_mpml) == -1
    assert _native.op_apply(_native.DW_OP_ELASTIC_STRAIN_RATE, c_mpml) == -1

    # 3. Slab bounds overlapping PML interior (lo_bound < pml_b_lo + 2*P) rejected.
    g_bad_slab = _base_grid()
    g_bad_slab.slab_hi_beg[1] = 18
    g_bad_slab.slab_shift[1] = 10  # lo_bound = 8 < pml_b_lo(6) + 2*P(4) = 10
    g_bad_slab.slab_len[1] = 14
    c_bad_slab = _native.DwCall(
        abi_version=_native.DW_ABI_VERSION,
        core=_native.DW_CORE_SCALAR,
        rheology=_native.DW_RHEO_SCALAR,
        direction=_native.DW_FWD,
        grid=g_bad_slab,
    )
    assert _native.execute(c_bad_slab) == -1
    assert _native.op_apply(_native.DW_OP_LAPLACIAN_CPML, c_bad_slab) == -1

    # 4. Unknown storage codec rejected.
    slot_bad = (_native.DwStorageSlot * 1)()
    slot_bad[0].active = 1
    slot_bad[0].compress = 99
    c_bad_codec = _native.DwCall(
        abi_version=_native.DW_ABI_VERSION,
        core=_native.DW_CORE_SCALAR,
        rheology=_native.DW_RHEO_SCALAR,
        direction=_native.DW_FWD,
        grid=_base_grid(),
        storage_mode=_native.DW_STORAGE_DEVICE,
        storage_compression=_native.DW_COMPRESS_NONE,
        n_storage=1,
        storage=ctypes.cast(slot_bad, ctypes.POINTER(_native.DwStorageSlot)),
    )
    assert _native.execute(c_bad_codec) == -1

    # 5. Pressure/velocity carrier + lossy codecs rejected in acoustic & elastic.
    for codec in (_native.DW_COMPRESS_INT8, _native.DW_COMPRESS_BF16):
        c_ac_carrier = _native.DwCall(
            abi_version=_native.DW_ABI_VERSION,
            core=_native.DW_CORE_STAGGERED_SCALAR,
            rheology=_native.DW_RHEO_ACOUSTIC,
            direction=_native.DW_FWD,
            flags=_native.DW_FLAG_PRESSURE_CARRIER,
            grid=_base_grid(),
            storage_mode=_native.DW_STORAGE_DEVICE,
            storage_compression=codec,
        )
        assert _native.execute(c_ac_carrier) == -1

    g_3d = _base_grid()
    g_3d.ndim = 3
    g_3d.dims[:] = [16, 16, 16]
    g_3d.pml_lo[:] = [4, 4, 4]
    g_3d.pml_hi[:] = [12, 12, 12]
    g_3d.pml_b_lo[:] = [4, 4, 4]
    g_3d.pml_b_hi[:] = [12, 12, 12]
    g_3d.slab_hi_beg[:] = [16, 16, 16]
    g_3d.slab_len[:] = [16, 16, 16]
    g_3d.rd[:] = [0.2, 0.2, 0.2]
    g_3d.rd2[:] = [0.04, 0.04, 0.04]
    for codec in (_native.DW_COMPRESS_INT8, _native.DW_COMPRESS_BF16):
        c_el_carrier = _native.DwCall(
            abi_version=_native.DW_ABI_VERSION,
            core=_native.DW_CORE_ELASTIC,
            rheology=_native.DW_RHEO_ELASTIC,
            direction=_native.DW_FWD,
            flags=_native.DW_FLAG_VELOCITY_CARRIER,
            grid=g_3d,
            storage_mode=_native.DW_STORAGE_DEVICE,
            storage_compression=codec,
        )
        assert _native.execute(c_el_carrier) == -1

    # 6. DW_CORE_SCALAR rejects invalid field_idx (!= 0 when non-dual) rather
    #    than reading OOB call->state[14..15].
    buf_grid = torch.zeros((1, 24, 24), dtype=torch.float32)
    buf_prof = torch.zeros((24,), dtype=torch.float32)
    buf_loc = torch.zeros((1, 1), dtype=torch.int64)
    buf_amp = torch.zeros((1, 1, 1), dtype=torch.float32)
    st_arr = (ctypes.c_void_p * 14)()
    for i in range(14):
        st_arr[i] = ctypes.c_void_p(buf_grid.data_ptr())
    m_arr = (ctypes.c_void_p * 1)(ctypes.c_void_p(buf_grid.data_ptr()))
    p_arr = (ctypes.c_void_p * 9)()
    for i in range(9):
        p_arr[i] = ctypes.c_void_p(buf_prof.data_ptr())
    for bad_idx in (1, 2, 14):
        ch = _native.DwSurveyChannel(
            amplitudes=ctypes.c_void_p(buf_amp.data_ptr()),
            locations=ctypes.cast(buf_loc.data_ptr(), ctypes.POINTER(ctypes.c_int64)),
            n_per_shot=1,
            field_idx=bad_idx,
            stage_slot=0,
            scale=1.0,
        )
        c_sc_bad = _native.DwCall(
            abi_version=_native.DW_ABI_VERSION,
            core=_native.DW_CORE_SCALAR,
            rheology=_native.DW_RHEO_SCALAR,
            direction=_native.DW_FWD,
            grid=_base_grid(),
            n_state=14,
            state=st_arr,
            n_model=1,
            model=m_arr,
            n_profiles=9,
            profiles=p_arr,
            n_sources=1,
            sources=ctypes.pointer(ch),
        )
        assert _native.execute(c_sc_bad) == -1

    # 7. DW_CORE_ELASTIC rejects field_idx == -2 (scattered pressure trace)
    #    when non-dual (n_state == 27) rather than reading OOB call->state[30..32].
    el_st = (ctypes.c_void_p * 27)()
    for i in range(27):
        el_st[i] = ctypes.c_void_p(buf_grid.data_ptr())
    el_m = (ctypes.c_void_p * 8)()
    for i in range(8):
        el_m[i] = ctypes.c_void_p(buf_grid.data_ptr())
    el_p = (ctypes.c_void_p * 12)()
    for i in range(12):
        el_p[i] = ctypes.c_void_p(buf_prof.data_ptr())
    ch_neg2 = _native.DwSurveyChannel(
        amplitudes=ctypes.c_void_p(buf_amp.data_ptr()),
        locations=ctypes.cast(buf_loc.data_ptr(), ctypes.POINTER(ctypes.c_int64)),
        n_per_shot=1,
        field_idx=-2,
        stage_slot=0,
        scale=1.0,
    )
    c_el_bad = _native.DwCall(
        abi_version=_native.DW_ABI_VERSION,
        core=_native.DW_CORE_ELASTIC,
        rheology=_native.DW_RHEO_ELASTIC,
        direction=_native.DW_FWD,
        grid=_base_grid(),
        n_state=27,
        state=el_st,
        n_model=8,
        model=el_m,
        n_profiles=12,
        profiles=el_p,
        n_receivers=1,
        receivers=ctypes.pointer(ch_neg2),
    )
    assert _native.execute(c_el_bad) == -1


_ALL_PROPAGATORS = (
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


def _cap_problem(
    name: str,
    *,
    dtype: torch.dtype,
    device: str,
    accuracy: int = 4,
    requires_grad: bool = True,
) -> tuple[list[torch.Tensor], dict[str, object]]:
    from deepwave import _capabilities as cap

    dev = torch.device(device)
    models = [
        m.to(device=dev, dtype=dtype).detach().clone().requires_grad_(requires_grad)
        for m in cap._models(name, 2)
    ]
    kw = cap._base_kwargs(name, 2, None)
    kw.update(cap._extra_kwargs(name, 2))
    out_kw: dict[str, object] = {}
    for k, v in kw.items():
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            out_kw[k] = (
                v.to(device=dev, dtype=dtype)
                .detach()
                .clone()
                .requires_grad_(requires_grad)
            )
        elif isinstance(v, torch.Tensor):
            out_kw[k] = v.to(device=dev)
        else:
            out_kw[k] = v
    out_kw.pop("backend", None)
    out_kw["accuracy"] = accuracy
    out_kw["pml_width"] = 2
    out_kw["pml_freq"] = 25.0
    out_kw["max_vel"] = 4500.0
    if name == "scalar_born":
        dv = torch.zeros_like(models[0].detach())
        dv[3:-3, 3:-3] = 10.0
        out_kw["dv"] = dv.requires_grad_(requires_grad)
    elif name == "acoustic_born":
        out_kw["dv"] = (0.01 * models[0].detach()).requires_grad_(requires_grad)
        out_kw["drho"] = (0.01 * models[1].detach()).requires_grad_(requires_grad)
    elif name == "elastic_born":
        out_kw["dlamb"] = (0.01 * models[0].detach()).requires_grad_(requires_grad)
        out_kw["dmu"] = (0.01 * models[1].detach()).requires_grad_(requires_grad)
        out_kw["dbuoyancy"] = (0.01 * models[2].detach()).requires_grad_(requires_grad)
    return models, out_kw


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("nx", [33, 37, 63, 65])
def test_block_int8_non_multiple_of_32_and_subnormal_and_snr(
    device: str, nx: int
) -> None:
    """Block-INT8 handles non-32-aligned nx, 1e-37 subnormals, and >0.995 FWI SNR."""
    dev = torch.device(device)
    ny = 19
    v_ref = torch.full(
        (ny, nx), 1500.0, dtype=torch.float32, device=dev, requires_grad=True
    )
    v_cmp = v_ref.detach().clone().requires_grad_(True)
    sa = (
        deepwave.wavelets.ricker(25.0, 20, 0.001, 0.01, dtype=torch.float32)
        .reshape(1, 1, -1)
        .to(dev)
    )
    sl = torch.tensor([[[ny // 2, nx // 2]]], device=dev)
    rl = torch.tensor([[[ny // 2, min(nx // 2 + 4, nx - 1)]]], device=dev)
    kw: dict[str, object] = {
        "grid_spacing": 5.0,
        "dt": 0.001,
        "source_amplitudes": sa,
        "source_locations": sl,
        "receiver_locations": rl,
        "pml_width": 4,
        "pml_freq": 25.0,
        "max_vel": 2000.0,
        "backend": "compiled",
    }
    out_ref = scalar(v_ref, **kw)  # type: ignore[arg-type]
    (out_ref[-1] ** 2).sum().backward()
    out_cmp = scalar(v_cmp, storage_compression=True, **kw)  # type: ignore[arg-type]
    (out_cmp[-1] ** 2).sum().backward()

    g_ref, g_cmp = v_ref.grad, v_cmp.grad
    assert g_ref is not None
    assert g_cmp is not None
    assert torch.isfinite(g_cmp).all()
    cos = float(
        torch.nn.functional.cosine_similarity(g_ref.flatten(), g_cmp.flatten(), dim=0)
    )
    assert cos > 0.995, f"INT8 gradient cosine SNR too low ({cos}) for nx={nx}"

    v_sub = torch.full(
        (ny, nx), 1500.0, dtype=torch.float32, device=dev, requires_grad=True
    )
    out_sub = scalar(
        v_sub,
        **{**kw, "source_amplitudes": sa * 1e-37},  # type: ignore[arg-type]
        storage_compression=True,
    )
    out_sub[-1].sum().backward()
    assert v_sub.grad is not None
    assert torch.isfinite(v_sub.grad).all()


@pytest.mark.parametrize("device", _DEVICES)
def test_block_int8_nan_propagation_not_silently_zeroed(device: str) -> None:
    """NaN in wavefield must not be silently masked to zero by INT8 quantisation."""
    dev = torch.device(device)
    v = torch.full(
        (12, 35), 1500.0, dtype=torch.float32, device=dev, requires_grad=True
    )
    sa = torch.ones((1, 1, 6), dtype=torch.float32, device=dev)
    sa[0, 0, 1] = float("nan")
    sl = torch.tensor([[[6, 17]]], device=dev)
    rl = torch.tensor([[[6, 20]]], device=dev)
    out = scalar(
        v,
        5.0,
        0.001,
        source_amplitudes=sa,
        source_locations=sl,
        receiver_locations=rl,
        pml_width=2,
        pml_freq=25.0,
        max_vel=2000.0,
        storage_compression=True,
        check_inputs=False,
        check_output_finite=False,
        backend="compiled",
    )
    out[-1].sum().backward()
    assert v.grad is not None
    assert torch.isnan(v.grad).any(), "NaN was silently masked by INT8 storage"


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("prop", _ALL_PROPAGATORS)
def test_strict_zero_sync_cuda_all_10_propagators(prop: str) -> None:
    """Forward + backward execute with zero CUDA host-device synchronisations."""
    import warnings

    models, kwargs = _cap_problem(prop, dtype=torch.float32, device="cuda")
    kwargs["check_inputs"] = False
    kwargs["check_output_finite"] = False
    fn = getattr(deepwave, prop)
    gs = kwargs.pop("grid_spacing")
    dt = kwargs.pop("dt")

    warm = fn(*models, gs, dt, backend="compiled", **kwargs)
    primary_receiver(warm).sum().backward()
    for m in models:
        m.grad = None
    torch.cuda.synchronize()

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Synchronization debug mode")
            torch.cuda.set_sync_debug_mode("error")
        out = fn(*models, gs, dt, backend="compiled", **kwargs)
        primary_receiver(out).sum().backward()
    finally:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Synchronization debug mode")
            torch.cuda.set_sync_debug_mode("default")
    assert models[0].grad is not None
    assert models[0].grad.abs().max().item() > 0.0


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("name", _ALL_PROPAGATORS)
def test_cuda_graph_capture_and_replay_all_propagators(name: str) -> None:
    """All 10 propagators capture and replay in torch.cuda.CUDAGraph (fwd + bwd)."""
    models, kwargs = _cap_problem(name, dtype=torch.float32, device="cuda")
    fn = getattr(deepwave, name)
    gs = kwargs.pop("grid_spacing")
    dt = kwargs.pop("dt")
    kwargs["check_inputs"] = False
    kwargs["check_output_finite"] = False

    def _run(ms: list[torch.Tensor], kw: dict[str, object]) -> torch.Tensor:
        out = fn(*ms, gs, dt, backend="compiled", **kw)
        total = sum(
            (t**2).sum() for t in out if isinstance(t, torch.Tensor) and t.numel() > 0
        )
        assert isinstance(total, torch.Tensor)
        return total

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        loss_warm = _run(models, kwargs)
        loss_warm.backward()
        for m in models:
            assert m.grad is not None
            m.grad.zero_()
        for v in kwargs.values():
            if isinstance(v, torch.Tensor) and v.requires_grad and v.grad is not None:
                v.grad.zero_()
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        loss_g = _run(models, kwargs)
        loss_g.backward()

    for m in models:
        assert m.grad is not None
        m.grad.zero_()
    for v in kwargs.values():
        if isinstance(v, torch.Tensor) and v.requires_grad and v.grad is not None:
            v.grad.zero_()
    g.replay()
    torch.cuda.synchronize()
    loss_replayed = loss_g.detach().clone()
    assert models[0].grad is not None
    grad_replayed = models[0].grad.detach().clone()

    m_ref = [m.detach().clone().requires_grad_(True) for m in models]
    kw_ref = {
        k: (
            v.detach().clone().requires_grad_(True)
            if isinstance(v, torch.Tensor) and v.requires_grad
            else v
        )
        for k, v in kwargs.items()
    }
    loss_ref = _run(m_ref, kw_ref)
    loss_ref.backward()
    assert m_ref[0].grad is not None
    assert_strict_parity(
        loss_replayed,
        loss_ref.detach(),
        rtol=1e-5,
        require_nonzero=True,
        label=f"{name}/cuda_graph/loss",
    )
    assert_strict_parity(
        grad_replayed,
        m_ref[0].grad.detach(),
        rtol=1e-4,
        require_nonzero=True,
        label=f"{name}/cuda_graph/grad0",
    )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("name", ["scalar", "acoustic", "elastic"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cuda_ptx_jit_fallback_accuracy6(name: str, dtype: torch.dtype) -> None:
    """PTX-only accuracy=6 modules JIT-compile cleanly and match eager on CUDA."""
    models_c, kw_c = _cap_problem(name, dtype=dtype, device="cuda", accuracy=6)
    models_e = [m.detach().clone().requires_grad_(True) for m in models_c]
    kw_e = {
        k: (
            v.detach().clone().requires_grad_(True)
            if isinstance(v, torch.Tensor) and v.requires_grad
            else v
        )
        for k, v in kw_c.items()
    }
    fn = getattr(deepwave, name)
    gs = kw_c.pop("grid_spacing")
    # Use a CFL-safe dt with step_ratio == 1 so compiled and eager accumulate
    # model gradients on identical steps (no step_ratio subsampling).
    dt = float(kw_c.pop("dt")) / 4.0  # type: ignore[arg-type]
    kw_e.pop("grid_spacing")
    kw_e.pop("dt")

    out_c = fn(*models_c, gs, dt, backend="compiled", **kw_c)
    out_e = fn(*models_e, gs, dt, backend="eager", **kw_e)
    assert out_c.info.step_ratio == 1
    rec_c = primary_receiver(out_c)
    rec_e = primary_receiver(out_e)
    tol = 1e-11 if dtype == torch.float64 else 1e-4
    assert_strict_parity(
        rec_c,
        rec_e,
        rtol=tol,
        require_nonzero=True,
        label=f"{name}/{dtype}/ptx_jit/rec",
    )
    rec_c.sum().backward()
    rec_e.sum().backward()
    assert models_c[0].grad is not None
    assert models_e[0].grad is not None
    assert_strict_parity(
        models_c[0].grad,
        models_e[0].grad,
        rtol=tol,
        require_nonzero=True,
        label=f"{name}/{dtype}/ptx_jit/grad0",
    )


def test_c_abi_hardening_fuzz_invalid_args_overflow_and_undersized_buffers() -> None:
    """Direct C-ABI guards reject invalid pairs, overflows, null/short arrays, ops."""
    import ctypes

    def _base_grid() -> _native.DwGrid:
        g = _native.DwGrid(
            ndim=2,
            accuracy=4,
            dtype=_native.DW_F32,
            is_cuda=0,
            device_id=0,
            n_threads=1,
            is_mpml=0,
            n_mech=0,
            ar_is_1d=0,
            has_bc=0,
            n_shots=1,
            nt=2,
            start_t=0,
            step_ratio=1,
            dt=0.001,
        )
        g.dims[:] = [1, 16, 16]
        g.pml_lo[:] = [0, 4, 4]
        g.pml_hi[:] = [1, 12, 12]
        g.pml_b_lo[:] = [0, 4, 4]
        g.pml_b_hi[:] = [1, 12, 12]
        g.slab_hi_beg[:] = [1, 16, 16]
        g.slab_shift[:] = [0, 0, 0]
        g.slab_len[:] = [1, 16, 16]
        g.rd[:] = [0.0, 0.2, 0.2]
        g.rd2[:] = [0.0, 0.04, 0.04]
        return g

    # 1. Invalid (core, rheology) pairings rejected across all 3 cores.
    for core, rheo in (
        (_native.DW_CORE_SCALAR, _native.DW_RHEO_ACOUSTIC),
        (_native.DW_CORE_STAGGERED_SCALAR, _native.DW_RHEO_SCALAR),
        (_native.DW_CORE_ELASTIC, _native.DW_RHEO_VISCOACOUSTIC),
        (99, _native.DW_RHEO_SCALAR),
    ):
        call = _native.DwCall(
            abi_version=_native.DW_ABI_VERSION,
            core=core,
            rheology=rheo,
            direction=_native.DW_FWD,
            grid=_base_grid(),
        )
        assert _native.execute(call) < 0

    # 2. Negative n_threads rejected.
    g_neg_thr = _base_grid()
    g_neg_thr.n_threads = -1
    assert (
        _native.execute(
            _native.DwCall(
                abi_version=_native.DW_ABI_VERSION,
                core=_native.DW_CORE_SCALAR,
                rheology=_native.DW_RHEO_SCALAR,
                direction=_native.DW_FWD,
                grid=g_neg_thr,
            )
        )
        == -1
    )

    # 3. start_t + nt int64 overflow rejected.
    g_ovf = _base_grid()
    g_ovf.start_t = (1 << 63) - 2
    g_ovf.nt = 10
    assert (
        _native.execute(
            _native.DwCall(
                abi_version=_native.DW_ABI_VERSION,
                core=_native.DW_CORE_SCALAR,
                rheology=_native.DW_RHEO_SCALAR,
                direction=_native.DW_FWD,
                grid=g_ovf,
            )
        )
        == -1
    )

    # 4. Huge grid dims overflowing byte size rejected.
    g_big = _base_grid()
    g_big.dims[:] = [1, 1 << 30, 1 << 30]
    g_big.pml_hi[:] = [1, 1 << 30, 1 << 30]
    g_big.pml_b_hi[:] = [1, 1 << 30, 1 << 30]
    g_big.slab_hi_beg[:] = [1, 1 << 30, 1 << 30]
    g_big.slab_len[:] = [1, 1 << 30, 1 << 30]
    assert (
        _native.execute(
            _native.DwCall(
                abi_version=_native.DW_ABI_VERSION,
                core=_native.DW_CORE_SCALAR,
                rheology=_native.DW_RHEO_SCALAR,
                direction=_native.DW_FWD,
                grid=g_big,
            )
        )
        == -1
    )

    # 5. has_bc == 0 with non-PML bc code rejected.
    g_bc_mismatch = _base_grid()
    g_bc_mismatch.has_bc = 0
    g_bc_mismatch.bc[2] = _native.DW_BC_FREE
    assert (
        _native.execute(
            _native.DwCall(
                abi_version=_native.DW_ABI_VERSION,
                core=_native.DW_CORE_SCALAR,
                rheology=_native.DW_RHEO_SCALAR,
                direction=_native.DW_FWD,
                grid=g_bc_mismatch,
            )
        )
        == -1
    )

    # 6. Null / too-short state, model, profiles, work buffers rejected across cores.
    for core, rheo in (
        (_native.DW_CORE_SCALAR, _native.DW_RHEO_SCALAR),
        (_native.DW_CORE_STAGGERED_SCALAR, _native.DW_RHEO_ACOUSTIC),
        (_native.DW_CORE_ELASTIC, _native.DW_RHEO_ELASTIC),
    ):
        call_empty = _native.DwCall(
            abi_version=_native.DW_ABI_VERSION,
            core=core,
            rheology=rheo,
            direction=_native.DW_FWD,
            grid=_base_grid(),
            n_state=0,
            n_model=0,
            n_profiles=0,
        )
        assert _native.execute(call_empty) == -1

    # 7. Undersized INT8 / BF16 storage slot buffers rejected.
    for codec in (_native.DW_COMPRESS_INT8, _native.DW_COMPRESS_BF16):
        slot = (_native.DwStorageSlot * 1)()
        slot[0].active = 1
        slot[0].compress = codec
        slot[0].shot_bytes_uncomp = 4  # far smaller than 16x16 float32
        slot[0].shot_bytes_comp = 1
        call_small = _native.DwCall(
            abi_version=_native.DW_ABI_VERSION,
            core=_native.DW_CORE_SCALAR,
            rheology=_native.DW_RHEO_SCALAR,
            direction=_native.DW_FWD,
            grid=_base_grid(),
            storage_mode=_native.DW_STORAGE_DEVICE,
            storage_compression=codec,
            n_storage=1,
            storage=ctypes.cast(slot, ctypes.POINTER(_native.DwStorageSlot)),
        )
        assert _native.execute(call_small) == -1

    # 8. Negative n_per_shot in DwSurveyChannel rejected for sources & receivers.
    bad_ch = (_native.DwSurveyChannel * 1)()
    bad_ch[0].n_per_shot = -1
    call_neg_src = _native.DwCall(
        abi_version=_native.DW_ABI_VERSION,
        core=_native.DW_CORE_SCALAR,
        rheology=_native.DW_RHEO_SCALAR,
        direction=_native.DW_FWD,
        grid=_base_grid(),
        n_sources=1,
        sources=ctypes.cast(bad_ch, ctypes.POINTER(_native.DwSurveyChannel)),
    )
    call_neg_rec = _native.DwCall(
        abi_version=_native.DW_ABI_VERSION,
        core=_native.DW_CORE_SCALAR,
        rheology=_native.DW_RHEO_SCALAR,
        direction=_native.DW_FWD,
        grid=_base_grid(),
        n_receivers=1,
        receivers=ctypes.cast(bad_ch, ctypes.POINTER(_native.DwSurveyChannel)),
    )
    assert _native.execute(call_neg_src) == -1
    assert _native.op_apply(_native.DW_OP_SCATTER_ADD, call_neg_src) == -1
    assert _native.op_apply(_native.DW_OP_GATHER, call_neg_rec) == -1


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("prop", ["viscoacoustic", "viscoelastic"])
@pytest.mark.parametrize("n_mech", [1, 3])
def test_visco_ar_gradient_multishot_and_1d_matches_eager(
    device: str, prop: str, n_mech: int
) -> None:
    """Exercise compiled gar (ar_is_1d=0 & 1, multi-shot) vs eager on CPU & CUDA.

    Covers both spatially varying Q (``ar_is_1d=0``, hitting CUDA
    ``dw_block_atomic_add_c`` / CPU ``gar_loc``) and spatially uniform Q
    (``ar_is_1d=1``) with ``n_shots=3`` and ``nt=10`` so ``q`` / ``q_k`` / ``q_s``
    gradients are strictly non-zero and match eager to ``1e-11``.
    """
    torch.manual_seed(7700 + n_mech + len(prop))
    shape = (12, 12)
    n_shots, nt = 3, 10
    sl = torch.tensor([[[6, 6]], [[5, 7]], [[7, 5]]], device=device)
    rl = torch.tensor([[[6, 8]], [[6, 5]], [[5, 6]]], device=device)
    src0 = torch.randn(n_shots, 1, nt, dtype=torch.float64, device=device)
    q_kw: dict[str, object] = (
        {"q_freq": 10.0}
        if n_mech == 1
        else {"q_n_mechanisms": n_mech, "q_band": (5.0, 30.0)}
    )

    for uniform_q in (False, True):
        if prop == "viscoacoustic":
            v0 = (1500.0 + 150.0 * torch.rand(shape, dtype=torch.float64)).to(device)
            r0 = (2000.0 + 150.0 * torch.rand(shape, dtype=torch.float64)).to(device)
            q0 = (
                torch.full(shape, 30.0, dtype=torch.float64, device=device)
                if uniform_q
                else (20.0 + 25.0 * torch.rand(shape, dtype=torch.float64)).to(device)
            )
            res: dict[str, list[torch.Tensor]] = {}
            for bk in ("compiled", "eager"):
                v = v0.clone().requires_grad_(True)
                r = r0.clone().requires_grad_(True)
                q = q0.clone().requires_grad_(True)
                s = src0.clone().requires_grad_(True)
                out = deepwave.viscoacoustic(
                    v,
                    r,
                    q,
                    10.0,
                    0.0005,
                    source_amplitudes_pressure_rate=s,
                    source_locations_pressure_rate=sl,
                    receiver_locations_p=rl,
                    pml_width=2,
                    pml_freq=10.0,
                    accuracy=4,
                    backend=bk,
                    **q_kw,  # type: ignore[arg-type]
                )
                gs = torch.autograd.grad(
                    out.receiver_amplitudes_p.pow(2).sum(), (v, r, q, s)
                )
                res[bk] = [
                    out.receiver_amplitudes_p.detach(),
                    *(g.detach() for g in gs),
                ]
        else:
            la0 = (2.0e9 + 3e8 * torch.rand(shape, dtype=torch.float64)).to(device)
            mu0 = (1.0e9 + 2e8 * torch.rand(shape, dtype=torch.float64)).to(device)
            b0 = (4.5e-4 + 5e-5 * torch.rand(shape, dtype=torch.float64)).to(device)
            qk0 = (
                torch.full(shape, 32.0, dtype=torch.float64, device=device)
                if uniform_q
                else (22.0 + 20.0 * torch.rand(shape, dtype=torch.float64)).to(device)
            )
            qs0 = (
                torch.full(shape, 24.0, dtype=torch.float64, device=device)
                if uniform_q
                else (18.0 + 18.0 * torch.rand(shape, dtype=torch.float64)).to(device)
            )
            res = {}
            for bk in ("compiled", "eager"):
                la = la0.clone().requires_grad_(True)
                mu = mu0.clone().requires_grad_(True)
                b = b0.clone().requires_grad_(True)
                qk = qk0.clone().requires_grad_(True)
                qs = qs0.clone().requires_grad_(True)
                s = src0.clone().requires_grad_(True)
                out = deepwave.viscoelastic(
                    la,
                    mu,
                    b,
                    qk,
                    qs,
                    10.0,
                    0.0005,
                    source_amplitudes_pressure_rate=s,
                    source_locations_pressure_rate=sl,
                    receiver_locations_p=rl,
                    pml_width=2,
                    pml_freq=10.0,
                    accuracy=4,
                    backend=bk,
                    **q_kw,  # type: ignore[arg-type]
                )
                gs = torch.autograd.grad(
                    out.receiver_amplitudes_p.pow(2).sum(), (la, mu, b, qk, qs, s)
                )
                res[bk] = [
                    out.receiver_amplitudes_p.detach(),
                    *(g.detach() for g in gs),
                ]

        for idx, (gc, ge) in enumerate(zip(res["compiled"], res["eager"], strict=True)):
            assert_strict_parity(
                gc,
                ge,
                rtol=1e-11,
                require_nonzero=True,
                label=f"gar/{prop}/{device}/L={n_mech}/uni={uniform_q}/t[{idx}]",
            )


@pytest.mark.gpu
def test_cuda_graph_capture_visco_l3_and_floating_hicks() -> None:
    """CUDAGraph capture succeeds with zero host sync for GSLS L>=2 and Hicks floats."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    dev = torch.device("cuda")
    sh = (16, 16)
    sl = torch.tensor([[[6, 6]]], dtype=torch.long, device=dev)
    rl = torch.tensor([[[6, 8]]], dtype=torch.long, device=dev)
    src = torch.ones((1, 1, 6), dtype=torch.float32, device=dev)

    # 1. viscoacoustic(L=3) & viscoelastic(L=3) zero-sync CUDAGraph capture
    v = torch.full(sh, 1800.0, dtype=torch.float32, device=dev)
    rho = torch.full(sh, 2000.0, dtype=torch.float32, device=dev)
    q = torch.full(sh, 25.0, dtype=torch.float32, device=dev)
    la = torch.full(sh, 2.0e9, dtype=torch.float32, device=dev)
    mu = torch.full(sh, 1.0e9, dtype=torch.float32, device=dev)
    bu = torch.full(sh, 5.0e-4, dtype=torch.float32, device=dev)

    def _run_va() -> torch.Tensor:
        return deepwave.viscoacoustic(
            v,
            rho,
            q,
            10.0,
            0.0005,
            q_n_mechanisms=3,
            q_band=(5.0, 40.0),
            source_amplitudes_pressure_rate=src,
            source_locations_pressure_rate=sl,
            receiver_locations_p=rl,
            pml_width=2,
            pml_freq=10.0,
            max_vel=2000.0,
            check_inputs=False,
            check_output_finite=False,
        ).receiver_amplitudes_p

    def _run_ve() -> torch.Tensor:
        return deepwave.viscoelastic(
            la,
            mu,
            bu,
            q,
            q,
            10.0,
            0.0005,
            q_n_mechanisms=3,
            q_band=(5.0, 40.0),
            source_amplitudes_pressure_rate=src,
            source_locations_pressure_rate=sl,
            receiver_locations_p=rl,
            pml_width=2,
            pml_freq=10.0,
            max_vel=3500.0,
            check_inputs=False,
            check_output_finite=False,
        ).receiver_amplitudes_p

    # 2. elastic with pre-constructed floating-point Hicks interpolators:
    #    zero-sync CUDAGraph capture & replay via Hicks._prepare_device_cache.
    sl_f = torch.tensor([[[6.25, 6.4]]], dtype=torch.float32, device=dev)
    rl_f = torch.tensor([[[6.3, 8.15]]], dtype=torch.float32, device=dev)
    h_src = deepwave.Hicks(sl_f, dtype=torch.float32)
    h_rec = deepwave.Hicks(rl_f, dtype=torch.float32)

    def _run_hicks() -> torch.Tensor:
        return deepwave.elastic(
            la,
            mu,
            bu,
            10.0,
            0.0005,
            source_amplitudes_pressure_rate=src,
            source_locations_pressure_rate=h_src,
            receiver_locations_p=h_rec,
            pml_width=2,
            pml_freq=10.0,
            max_vel=3500.0,
            check_inputs=False,
            check_output_finite=False,
        ).receiver_amplitudes_p

    for fn in (_run_va, _run_ve, _run_hicks):
        ref = fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = fn()
        g.replay()
        torch.cuda.synchronize()
        assert torch.allclose(out, ref, rtol=1e-5, atol=1e-6)


def test_torch_compile_continuation_list_aux_and_checkpoint_autograd_grad() -> None:
    """Fullgraph compile continuation, list-metadata aux, and autograd.grad ckpt."""
    v0 = torch.full((10, 10), 1500.0, dtype=torch.float64)
    src = torch.ones((1, 1, 8), dtype=torch.float64)
    sl = torch.tensor([[[5, 5]]])
    rl = torch.tensor([[[5, 6]]])

    # 1. List-constructed metadata in AuxiliaryState coerces cleanly to tuples
    out_warm = deepwave.scalar(
        v0,
        10.0,
        0.0005,
        source_amplitudes=src[..., :4],
        source_locations=sl,
        receiver_locations=rl,
        pml_width=2,
        pml_freq=10.0,
    )
    aux_list = deepwave.AuxiliaryState(
        _tensors=dict(out_warm.auxiliary_state.items()),
        pml_width=[2, 2, 2, 2],  # type: ignore[arg-type]
        boundary=["pml", "pml", "pml", "pml"],  # type: ignore[arg-type]
        grid_spacing=[10.0, 10.0],  # type: ignore[arg-type]
        origin=[0, 0],  # type: ignore[arg-type]
        shape=[10, 10],  # type: ignore[arg-type]
    )
    assert isinstance(aux_list.pml_width, tuple)
    assert isinstance(aux_list.boundary, tuple)
    assert isinstance(aux_list.origin, tuple)

    # 2. torch.compile(fullgraph=True) multi-segment continuation (o1 -> o2)
    def _two_seg(v_t: torch.Tensor) -> torch.Tensor:
        o1 = deepwave.scalar(
            v_t,
            10.0,
            0.0005,
            source_amplitudes=src[..., :4],
            source_locations=sl,
            receiver_locations=rl,
            pml_width=2,
            pml_freq=10.0,
            max_vel=2000.0,
            check_inputs=False,
            check_output_finite=False,
        )
        o2 = deepwave.scalar(
            v_t,
            10.0,
            0.0005,
            source_amplitudes=src[..., 4:],
            source_locations=sl,
            receiver_locations=rl,
            pml_width=2,
            pml_freq=10.0,
            max_vel=2000.0,
            initial_state=o1,
            check_inputs=False,
            check_output_finite=False,
        )
        return torch.cat([o1.receiver_amplitudes, o2.receiver_amplitudes], dim=-1)

    compiled_two = torch.compile(_two_seg, fullgraph=True)
    v_c = v0.clone().requires_grad_(True)
    v_e = v0.clone().requires_grad_(True)
    r_c = compiled_two(v_c)
    r_e = _two_seg(v_e)
    (g_c,) = torch.autograd.grad(r_c.pow(2).sum(), (v_c,))
    (g_e,) = torch.autograd.grad(r_e.pow(2).sum(), (v_e,))
    assert torch.allclose(r_c, r_e, rtol=1e-12, atol=1e-12)
    assert torch.allclose(g_c, g_e, rtol=1e-12, atol=1e-12)

    # 3. checkpoint_segments=2 and survey(..., checkpoint_segments=2) + autograd.grad
    v_direct = v0.clone().requires_grad_(True)
    out_direct = deepwave.scalar(
        v_direct,
        10.0,
        0.0005,
        source_amplitudes=src,
        source_locations=sl,
        receiver_locations=rl,
        pml_width=2,
        pml_freq=10.0,
    )
    (g_direct,) = torch.autograd.grad(
        out_direct.receiver_amplitudes.pow(2).sum(), (v_direct,)
    )

    v_ckpt = v0.clone().requires_grad_(True)
    out_ckpt = deepwave.scalar(
        v_ckpt,
        10.0,
        0.0005,
        source_amplitudes=src,
        source_locations=sl,
        receiver_locations=rl,
        pml_width=2,
        pml_freq=10.0,
        checkpoint_segments=2,
    )
    (g_ckpt,) = torch.autograd.grad(
        out_ckpt.receiver_amplitudes.pow(2).sum(), (v_ckpt,)
    )
    assert torch.allclose(g_ckpt, g_direct, rtol=1e-11, atol=1e-11)

    v_surv = v0.clone().requires_grad_(True)
    out_surv = deepwave.survey(
        deepwave.scalar,
        v_surv,
        10.0,
        0.0005,
        source_amplitudes=src,
        source_locations=sl,
        receiver_locations=rl,
        pml_width=2,
        pml_freq=10.0,
        checkpoint_segments=2,
        devices=["cpu"],
    )
    (g_surv,) = torch.autograd.grad(
        out_surv.receiver_amplitudes.pow(2).sum(), (v_surv,)
    )
    assert torch.allclose(g_surv, g_direct, rtol=1e-11, atol=1e-11)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_check_inputs_false_initial_state_zero_sync_cuda_graph() -> None:
    """``initial_state=out`` with ``check_inputs=False`` is zero-sync & graphable."""
    import warnings

    dev = torch.device("cuda")
    v = torch.full((10, 12), 1500.0, device=dev, requires_grad=True)
    sa = torch.randn(1, 1, 8, device=dev, requires_grad=True)
    sl = torch.tensor([[[5, 5]]], device=dev)
    rl = torch.tensor([[[3, 4], [7, 8]]], device=dev)
    o_init = deepwave.scalar(
        v.detach(),
        10.0,
        0.001,
        source_amplitudes=sa.detach(),
        source_locations=sl,
        receiver_locations=rl,
        pml_width=3,
        pml_freq=10.0,
        max_vel=2500.0,
    ).detach()

    def step() -> torch.Tensor:
        return deepwave.scalar(
            v,
            10.0,
            0.001,
            source_amplitudes=sa,
            source_locations=sl,
            receiver_locations=rl,
            initial_state=o_init,
            pml_width=3,
            pml_freq=10.0,
            max_vel=2500.0,
            check_inputs=False,
            check_output_finite=False,
        ).receiver_amplitudes

    step()
    torch.cuda.current_stream().synchronize()
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Synchronization debug mode",
            category=UserWarning,
        )
        torch.cuda.set_sync_debug_mode("error")
    try:
        out = step()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert torch.isfinite(out).all()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        captured = step()
    g.replay()
    torch.cuda.current_stream().synchronize()
    assert torch.allclose(captured, out, rtol=1e-6, atol=1e-6)


def test_c_abi_rejects_1d_2d3d_rheologies_direction_mismatch_and_null_slots() -> None:
    """Direct C ABI rejects 1-D VTI/PM/visco, mismatched op dirs, and NULL slots."""
    import ctypes

    def _grid(ndim: int = 2, pml: bool = True) -> _native.DwGrid:
        g = _native.DwGrid(
            ndim=ndim,
            accuracy=4,
            dtype=_native.DW_F32,
            is_cuda=0,
            device_id=0,
            n_threads=1,
            is_mpml=0,
            n_mech=1,
            ar_is_1d=0,
            has_bc=0,
            n_shots=1,
            nt=1,
            start_t=1,
            step_ratio=1,
            dt=0.001,
        )
        dims = [1, 1, 16] if ndim == 1 else ([1, 16, 16] if ndim == 2 else [16, 16, 16])
        g.dims[:] = dims
        for a in range(3):
            if a < 3 - ndim:
                g.pml_lo[a] = g.pml_b_lo[a] = 0
                g.pml_hi[a] = g.pml_b_hi[a] = 1
            elif pml:
                g.pml_lo[a] = g.pml_b_lo[a] = 6
                g.pml_hi[a] = g.pml_b_hi[a] = 10
            else:
                g.pml_lo[a] = g.pml_b_lo[a] = 2
                g.pml_hi[a] = g.pml_b_hi[a] = 14
            g.slab_hi_beg[a] = dims[a]
            g.slab_shift[a] = 0
            g.slab_len[a] = dims[a]
            g.rd[a] = 0.2 if a >= 3 - ndim else 0.0
            g.rd2[a] = 0.04 if a >= 3 - ndim else 0.0
        return g

    buf = torch.zeros((1, 16, 16), dtype=torch.float32)
    prof = torch.zeros((16,), dtype=torch.float32)
    ptr = ctypes.c_void_p(buf.data_ptr())
    pptr = ctypes.c_void_p(prof.data_ptr())

    def _ptrs(n: int, val: ctypes.c_void_p, null_idx: int = -1) -> ctypes.Array:
        arr = (ctypes.c_void_p * n)()
        for i in range(n):
            arr[i] = ctypes.c_void_p(0) if i == null_idx else val
        return arr

    # 1. 1-D rejected cleanly for 2-D/3-D-only rheologies (prevents SIGSEGV / UB).
    for core, rheo in (
        (_native.DW_CORE_STAGGERED_SCALAR, _native.DW_RHEO_ACOUSTIC_VTI),
        (_native.DW_CORE_ELASTIC, _native.DW_RHEO_ELASTIC_VTI),
        (_native.DW_CORE_ELASTIC, _native.DW_RHEO_ELASTIC_PM),
        (_native.DW_CORE_ELASTIC, _native.DW_RHEO_VISCOELASTIC),
    ):
        call_1d = _native.DwCall(
            abi_version=_native.DW_ABI_VERSION,
            core=core,
            rheology=rheo,
            direction=_native.DW_FWD,
            grid=_grid(ndim=1),
            n_state=28,
            state=_ptrs(28, ptr),
            n_model=18,
            model=_ptrs(18, ptr),
            n_profiles=12,
            profiles=_ptrs(12, pptr),
        )
        assert _native.execute(call_1d) == -1

    # 2. Mismatched direction on LAPLACIAN_CPML / LAPLACIAN_CPML_ADJ rejected.
    st14 = _ptrs(14, ptr)
    p9 = _ptrs(9, pptr)
    w2 = _ptrs(2, ptr)
    assert (
        _native.op_apply(
            _native.DW_OP_LAPLACIAN_CPML,
            _native.DwCall(
                abi_version=_native.DW_ABI_VERSION,
                core=_native.DW_CORE_SCALAR,
                rheology=_native.DW_RHEO_SCALAR,
                direction=_native.DW_BWD,
                grid=_grid(2),
                n_state=14,
                state=_ptrs(14, ptr, null_idx=0),
                n_profiles=9,
                profiles=p9,
                n_work=2,
                work=w2,
            ),
        )
        == -1
    )
    assert (
        _native.op_apply(
            _native.DW_OP_LAPLACIAN_CPML_ADJ,
            _native.DwCall(
                abi_version=_native.DW_ABI_VERSION,
                core=_native.DW_CORE_SCALAR,
                rheology=_native.DW_RHEO_SCALAR,
                direction=_native.DW_FWD,
                grid=_grid(2),
                n_state=14,
                state=st14,
                n_profiles=9,
                profiles=p9,
                n_work=0,
            ),
        )
        == -1
    )

    # 3. NULL PML aux in DW_OP_LAPLACIAN_CPML and DW_CORE_SCALAR rejected.
    assert (
        _native.op_apply(
            _native.DW_OP_LAPLACIAN_CPML,
            _native.DwCall(
                abi_version=_native.DW_ABI_VERSION,
                core=_native.DW_CORE_SCALAR,
                rheology=_native.DW_RHEO_SCALAR,
                direction=_native.DW_FWD,
                grid=_grid(2, pml=True),
                n_state=14,
                state=_ptrs(14, ptr, null_idx=6),
                n_profiles=9,
                profiles=p9,
            ),
        )
        == -1
    )
    assert (
        _native.execute(
            _native.DwCall(
                abi_version=_native.DW_ABI_VERSION,
                core=_native.DW_CORE_SCALAR,
                rheology=_native.DW_RHEO_SCALAR,
                direction=_native.DW_FWD,
                grid=_grid(2, pml=True),
                n_state=14,
                state=_ptrs(14, ptr, null_idx=6),
                n_model=1,
                model=_ptrs(1, ptr),
                n_profiles=9,
                profiles=p9,
            )
        )
        == -1
    )

    # 4. Forward Born with missing work[] rejected across all 3 cores.
    for core, rheo, ns, nm, np_ in (
        (_native.DW_CORE_SCALAR, _native.DW_RHEO_SCALAR_BORN, 28, 2, 9),
        (_native.DW_CORE_STAGGERED_SCALAR, _native.DW_RHEO_ACOUSTIC_BORN, 24, 8, 12),
        (_native.DW_CORE_ELASTIC, _native.DW_RHEO_ELASTIC_BORN, 54, 16, 12),
    ):
        assert (
            _native.execute(
                _native.DwCall(
                    abi_version=_native.DW_ABI_VERSION,
                    core=core,
                    rheology=rheo,
                    direction=_native.DW_FWD,
                    grid=_grid(2),
                    n_state=ns,
                    state=_ptrs(ns, ptr),
                    n_model=nm,
                    model=_ptrs(nm, ptr),
                    n_profiles=np_,
                    profiles=_ptrs(np_, pptr),
                    n_work=0,
                )
            )
            == -1
        )

    # 5. NULL active work[k] in acoustic/elastic backward rejected.
    assert (
        _native.execute(
            _native.DwCall(
                abi_version=_native.DW_ABI_VERSION,
                core=_native.DW_CORE_STAGGERED_SCALAR,
                rheology=_native.DW_RHEO_ACOUSTIC,
                direction=_native.DW_BWD,
                grid=_grid(2),
                n_state=12,
                state=_ptrs(12, ptr),
                n_model=4,
                model=_ptrs(4, ptr),
                n_profiles=12,
                profiles=_ptrs(12, pptr),
                n_work=4,
                work=_ptrs(4, ptr, null_idx=2),
            )
        )
        == -1
    )
    assert (
        _native.execute(
            _native.DwCall(
                abi_version=_native.DW_ABI_VERSION,
                core=_native.DW_CORE_ELASTIC,
                rheology=_native.DW_RHEO_ELASTIC,
                direction=_native.DW_BWD,
                grid=_grid(2),
                n_state=27,
                state=_ptrs(27, ptr),
                n_model=8,
                model=_ptrs(8, ptr),
                n_profiles=12,
                profiles=_ptrs(12, pptr),
                n_work=9,
                work=_ptrs(9, ptr, null_idx=6),
            )
        )
        == -1
    )

    # 6. NULL shear state / model slots in DW_CORE_ELASTIC & DW_OP_ELASTIC_* rejected.
    assert (
        _native.execute(
            _native.DwCall(
                abi_version=_native.DW_ABI_VERSION,
                core=_native.DW_CORE_ELASTIC,
                rheology=_native.DW_RHEO_ELASTIC,
                direction=_native.DW_FWD,
                grid=_grid(2),
                n_state=27,
                state=_ptrs(27, ptr, null_idx=8),
                n_model=8,
                model=_ptrs(8, ptr),
                n_profiles=12,
                profiles=_ptrs(12, pptr),
            )
        )
        == -1
    )
    assert (
        _native.execute(
            _native.DwCall(
                abi_version=_native.DW_ABI_VERSION,
                core=_native.DW_CORE_ELASTIC,
                rheology=_native.DW_RHEO_ELASTIC,
                direction=_native.DW_FWD,
                grid=_grid(2),
                n_state=27,
                state=_ptrs(27, ptr),
                n_model=8,
                model=_ptrs(8, ptr, null_idx=4),
                n_profiles=12,
                profiles=_ptrs(12, pptr),
            )
        )
        == -1
    )
    assert (
        _native.op_apply(
            _native.DW_OP_ELASTIC_STRESS_DIV,
            _native.DwCall(
                abi_version=_native.DW_ABI_VERSION,
                core=_native.DW_CORE_ELASTIC,
                rheology=_native.DW_RHEO_ELASTIC,
                direction=_native.DW_BWD,
                grid=_grid(2),
                n_state=27,
                state=_ptrs(27, ptr, null_idx=8),
                n_work=9,
                work=_ptrs(9, ptr),
            ),
        )
        == -1
    )
    assert (
        _native.op_apply(
            _native.DW_OP_ELASTIC_STRAIN_RATE,
            _native.DwCall(
                abi_version=_native.DW_ABI_VERSION,
                core=_native.DW_CORE_ELASTIC,
                rheology=_native.DW_RHEO_ELASTIC,
                direction=_native.DW_BWD,
                grid=_grid(2),
                n_state=27,
                state=_ptrs(27, ptr),
                n_work=9,
                work=_ptrs(9, ptr, null_idx=6),
            ),
        )
        == -1
    )
