"""Bounded native sanitizer paths; scientific accuracy is qualified separately."""

import argparse
import hashlib
import json
import platform
import sys
import tempfile
import time
from pathlib import Path

# Reuse the deterministic survey fixture used by the checkpoint benchmarks.
# ruff: noqa: SLF001

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

import deepwave
from benchmarks import checkpoint_reentrancy as cp
from deepwave._engine.native import dll


def main() -> None:
    """Run the bounded native-path matrix and report its provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Optional JSON result path")
    args = parser.parse_args()
    installed = Path(deepwave.__file__).parent
    native = Path(dll._name).resolve()
    if not native.is_file():
        raise RuntimeError(f"Native library missing: {native}")
    identity = {
        "native_sha256": hashlib.sha256(native.read_bytes()).hexdigest(),
        "native": str(native),
        "python": sys.executable,
        "python_version": sys.version,
        "torch": torch.__version__,
        "platform": platform.platform(),
        "command": sys.argv,
    }
    torch.set_num_threads(1)
    cp._DT = 0.0002
    cases = []
    for family in cp.PROPAGATORS:
        for ndim in (2, 3):
            for dtype in ("float32", "float64"):
                for accuracy in (2, 4, 6, 8):
                    modes = ("device", "cpu", "disk") if accuracy == 8 else ("device",)
                    for storage in modes:
                        cases.append(
                            {
                                "family": family,
                                "ndim": ndim,
                                "dtype": dtype,
                                "accuracy": accuracy,
                                "storage": storage,
                                "compression": False,
                                "bf16": False,
                                "pm": False,
                                "mpml": 0,
                                "mask": "all",
                                "shots": 1,
                            }
                        )
                        if family in ("scalar", "elastic"):
                            cases.append({**cases[-1], "compression": True})
                    if family == "elastic_vti":
                        common = {
                            "family": family,
                            "ndim": ndim,
                            "dtype": dtype,
                            "accuracy": accuracy,
                            "storage": "device",
                            "compression": False,
                            "bf16": False,
                            "pm": False,
                        }
                        cases.append({**common, "mpml": 0.2, "mask": "all", "shots": 1})
                        cases.extend(
                            {
                                **common,
                                "mpml": mpml,
                                "mask": "buoyancy_only",
                                "shots": 2,
                            }
                            for mpml in (0, 0.2)
                        )
    # 1-D coverage for all 1-D-capable propagators
    cases.extend(
        {
            "family": family,
            "ndim": 1,
            "dtype": dtype,
            "accuracy": 4,
            "storage": "device",
            "compression": False,
            "bf16": False,
            "pm": False,
            "mpml": 0,
            "mask": "all",
            "shots": 1,
        }
        for family in (
            "scalar",
            "scalar_born",
            "acoustic",
            "acoustic_born",
            "elastic",
            "elastic_born",
        )
        for dtype in ("float32", "float64")
    )
    # Parameter-modified free surface (surface_method="pm") in 2-D and 3-D
    cases.extend(
        {
            "family": "elastic",
            "ndim": ndim,
            "dtype": dtype,
            "accuracy": 4,
            "storage": "device",
            "compression": False,
            "bf16": False,
            "pm": True,
            "mpml": 0,
            "mask": "all",
            "shots": 1,
        }
        for ndim in (2, 3)
        for dtype in ("float32", "float64")
    )
    # bfloat16 snapshot storage across core families and modes
    cases.extend(
        {
            "family": family,
            "ndim": ndim,
            "dtype": dtype,
            "accuracy": 4,
            "storage": "device",
            "compression": False,
            "bf16": True,
            "pm": False,
            "mpml": 0,
            "mask": "all",
            "shots": 1,
        }
        for family in ("scalar", "acoustic", "elastic", "viscoelastic")
        for ndim in (2, 3)
        for dtype in ("float32", "float64")
    )
    cases.extend(
        {
            "family": family,
            "ndim": 2,
            "dtype": "float32",
            "accuracy": 4,
            "storage": storage,
            "compression": False,
            "bf16": True,
            "pm": False,
            "mpml": 0,
            "mask": "all",
            "shots": 1,
        }
        for family in ("scalar", "elastic")
        for storage in ("cpu", "disk")
    )
    # Extended native paths: compact PML slabs (n=24, acc=8), negative dt,
    # step_ratio > 1, high-mechanism GSLS (L=9), and non-PML boundary conditions.
    extended_cases: list[dict[str, object]] = [
        # Compact PML slabs active (n=24 at accuracy=8 exceeds 6*pad+1)
        *(
            {
                "family": family,
                "ndim": 2,
                "dtype": "float32",
                "accuracy": 8,
                "storage": "device",
                "compression": False,
                "bf16": False,
                "pm": False,
                "mpml": 0,
                "mask": "all",
                "shots": 1,
                "n": 24,
            }
            for family in ("scalar", "acoustic", "elastic", "viscoelastic")
        ),
        # Negative dt (time reversal)
        *(
            {
                "family": family,
                "ndim": 2,
                "dtype": "float64",
                "accuracy": 4,
                "storage": "device",
                "compression": False,
                "bf16": False,
                "pm": False,
                "mpml": 0,
                "mask": "all",
                "shots": 1,
                "neg_dt": True,
            }
            for family in ("scalar", "acoustic", "elastic", "viscoelastic")
        ),
        # CFL sub-stepping (step_ratio > 1)
        *(
            {
                "family": family,
                "ndim": 2,
                "dtype": "float32",
                "accuracy": 4,
                "storage": "device",
                "compression": False,
                "bf16": False,
                "pm": False,
                "mpml": 0,
                "mask": "all",
                "shots": 1,
                "step_ratio_gt1": True,
            }
            for family in ("scalar", "acoustic", "elastic")
        ),
        # High-mechanism GSLS (L=9)
        *(
            {
                "family": family,
                "ndim": 2,
                "dtype": "float64",
                "accuracy": 4,
                "storage": "device",
                "compression": False,
                "bf16": False,
                "pm": False,
                "mpml": 0,
                "mask": "all",
                "shots": 1,
                "q_n_mechanisms": 9,
            }
            for family in ("viscoacoustic", "viscoelastic")
        ),
        # Non-PML boundary conditions (free, rigid, periodic)
        {
            "family": "scalar",
            "ndim": 2,
            "dtype": "float64",
            "accuracy": 8,
            "storage": "device",
            "compression": False,
            "bf16": False,
            "pm": False,
            "mpml": 0,
            "mask": "all",
            "shots": 1,
            "boundary": ["free", "rigid", "periodic", "periodic"],
        },
        {
            "family": "acoustic",
            "ndim": 2,
            "dtype": "float64",
            "accuracy": 8,
            "storage": "device",
            "compression": False,
            "bf16": False,
            "pm": False,
            "mpml": 0,
            "mask": "all",
            "shots": 1,
            "boundary": ["free", "rigid", "pml", "pml"],
        },
        {
            "family": "elastic",
            "ndim": 2,
            "dtype": "float64",
            "accuracy": 4,
            "storage": "device",
            "compression": False,
            "bf16": False,
            "pm": False,
            "mpml": 0.15,
            "mask": "all",
            "shots": 1,
            "boundary": ["rigid", "pml", "rigid", "pml"],
        },
    ]
    cases.extend(extended_cases)
    expected_cases = 372 + len(extended_cases)
    if (
        len(cases) != expected_cases
        or len({json.dumps(c, sort_keys=True) for c in cases}) != expected_cases
    ):
        raise RuntimeError(
            f"Native path mismatch: expected {expected_cases} unique cases, "
            f"got {len(cases)}"
        )
    completed = []
    start = time.monotonic()
    for case in cases:
        cp._DTYPE = getattr(torch, case["dtype"])
        family, ndim, shots = case["family"], case["ndim"], case["shots"]
        with tempfile.TemporaryDirectory() as storage_path:
            n_grid = int(case.get("n", 8))
            dt_case = (
                -cp._DT
                if case.get("neg_dt")
                else (0.004 if case.get("step_ratio_gt1") else cp._DT)
            )
            models, sources, kwargs = cp._problem(
                family, ndim, n_grid, 16, shots, torch.device("cpu")
            )
            if case["pm"]:
                # Top vacuum layer required by surface_method="pm"
                for m in models:
                    m[:2] = 0.0
                kwargs["surface_method"] = "pm"
                kwargs["pml_width"] = [0, 3] + [3, 3] * (ndim - 1)
            if "boundary" in case:
                bc = list(case["boundary"])
                kwargs["boundary"] = bc
                kwargs["pml_width"] = [3 if b == "pml" else 0 for b in bc]
            if "q_n_mechanisms" in case:
                kwargs.pop("q_freq", None)
                kwargs["q_n_mechanisms"] = int(case["q_n_mechanisms"])
                kwargs["q_band"] = (5.0, 40.0)
            perturbations = tuple(cp._perturbations(family, (n_grid,) * ndim))
            if shots > 1:
                models = [x.unsqueeze(0).repeat(shots, *([1] * ndim)) for x in models]
                for name in (*perturbations, *(("c66",) if "c66" in kwargs else ())):
                    kwargs[name] = (
                        kwargs[name].unsqueeze(0).repeat(shots, *([1] * ndim))
                    )
            leaves = cp._leaves(models, sources, kwargs, perturbations)
            if "c66" in kwargs:
                kwargs["c66"].requires_grad_()
                leaves.append(kwargs["c66"])
            if case["mask"] == "buoyancy_only":
                for leaf in leaves:
                    leaf.requires_grad_(False)
                models[-1].requires_grad_()
                leaves = [models[-1]]
            kwargs.update(accuracy=case["accuracy"], backend="compiled")
            if case["bf16"]:
                kwargs["storage"] = deepwave.Storage(
                    mode=case["storage"],
                    path=storage_path if case["storage"] == "disk" else None,
                    dtype=torch.bfloat16,
                )
            else:
                kwargs.update(
                    storage_mode=case["storage"],
                    storage_compression=case["compression"],
                )
                if case["storage"] == "disk":
                    kwargs["storage_path"] = storage_path
            if family == "elastic_vti" or case["mpml"]:
                kwargs["mpml_fraction"] = case["mpml"]
            tick = time.monotonic()
            out = getattr(deepwave, family)(
                *models, cp._DX, dt_case, **sources, **kwargs
            )
            loss = cp._loss(out) * 1e6
            if not torch.isfinite(loss) or loss == 0:
                raise RuntimeError(f"Non-finite or zero loss: {case}")
            loss.backward()
            for leaf in leaves:
                if (
                    leaf.grad is None
                    or not torch.isfinite(leaf.grad).all()
                    or not torch.count_nonzero(leaf.grad)
                ):
                    raise RuntimeError(f"Missing, non-finite or zero gradient: {case}")
            row = {
                **case,
                "seconds": time.monotonic() - tick,
                "loss": float(loss.detach()),
                "gradient_norms": [float(x.grad.double().norm()) for x in leaves],
            }
            completed.append(row)

    # Also exercise native deepwave.ops kernels under ASan/UBSan.
    ops_u = torch.randn((1, 14, 16), dtype=torch.float64, requires_grad=True)
    ops_vs = tuple(torch.randn_like(ops_u, requires_grad=True) for _ in range(2))
    ops_s = tuple(torch.randn_like(ops_u, requires_grad=True) for _ in range(3))
    ops_p = deepwave.ops.cpml_profiles(
        (14, 16),
        5.0,
        0.001,
        1500.0,
        pml_width=3,
        accuracy=4,
        grid="scalar",
        dtype=torch.float64,
    )
    ops_pe = deepwave.ops.cpml_profiles(
        (14, 16),
        5.0,
        0.001,
        1500.0,
        pml_width=3,
        accuracy=4,
        grid="elastic",
        mpml_fraction=0.1,
        dtype=torch.float64,
    )
    z2 = (torch.zeros_like(ops_u), torch.zeros_like(ops_u))
    z4 = tuple(torch.zeros_like(ops_u) for _ in range(4))
    u_bc = deepwave.ops.apply_boundary(
        ops_u, ["free", "rigid", "periodic", "periodic"], accuracy=4, backend="compiled"
    )
    lap, _, _ = deepwave.ops.laplacian_cpml(
        u_bc,
        (5.0, 5.0),
        accuracy=4,
        pml_profiles=ops_p,
        pml_width=3,
        psi=z2,
        zeta=z2,
        backend="compiled",
    )
    ds, _ = deepwave.ops.stress_divergence_cpml(
        ops_s[:2],
        ops_s[2:],
        (5.0, 5.0),
        accuracy=4,
        pml_profiles=ops_pe,
        pml_width=3,
        mem=z4,
        mpml=True,
        backend="compiled",
    )
    en, es, _ = deepwave.ops.symmetric_strain_rate_cpml(
        ops_vs,
        (5.0, 5.0),
        accuracy=4,
        pml_profiles=ops_pe,
        pml_width=3,
        mem=z4,
        mpml=True,
        backend="compiled",
    )
    locs = torch.tensor([[[6, 7], [7, 8]]], dtype=torch.long)
    amp = torch.randn((1, 2), dtype=torch.float64, requires_grad=True)
    sc = deepwave.ops.scatter_add(
        lap + ds[0] + en[0] + es[0], amp, locs, backend="compiled"
    )
    ga = deepwave.ops.gather(sc, locs, backend="compiled")
    ga.pow(2).sum().backward()
    if ops_u.grad is None or not torch.isfinite(ops_u.grad).all():
        raise RuntimeError("deepwave.ops sanitizer check produced invalid gradient")

    result = {
        "valid": True,
        "cases": len(cases),
        "completed": completed,
        "seconds": time.monotonic() - start,
        "instrumented_identity": identity,
        "installed": str(installed),
        "n": 8,
        "nt": 16,
        "pml_width": 3,
        "purpose": "ASan/UBSan native path coverage",
        "independent_scientific_evidence": "Normal and physics workflows",
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "valid": True,
                "cases": len(cases),
                "seconds": result["seconds"],
                "identity": identity,
            }
        )
    )


if __name__ == "__main__":
    main()
