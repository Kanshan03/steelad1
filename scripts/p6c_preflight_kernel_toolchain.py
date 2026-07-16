from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch


def _version(command: list[str]) -> dict[str, Any]:
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    return {
        "command": command,
        "returncode": result.returncode,
        "stdout": result.stdout.strip(),
        "stderr": result.stderr.strip(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Record the gated P6-C kernel toolchain preflight.")
    parser.add_argument("--root", default="runs/p6c_exact_kernel_fusion")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    root.mkdir(parents=True, exist_ok=True)

    with (root / "ablation_summary.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    combined = next(row for row in rows if row["experiment"] == "c1_combined")
    c1_gain_ms = float(combined["candidate_online_improvement_ms_vs_p6a"])
    c1_gate_passed = c1_gain_ms >= 8.0

    nvcc = shutil.which("nvcc")
    cl = shutil.which("cl")
    try:
        from torch.utils.cpp_extension import CUDA_HOME
    except Exception as exc:  # pragma: no cover - environment-specific metadata
        cuda_home = None
        cpp_extension_error = f"{type(exc).__name__}: {exc}"
    else:
        cuda_home = CUDA_HOME
        cpp_extension_error = None

    payload = {
        "stage": "p6c_exact_kernel_fusion",
        "host": {
            "platform": platform.platform(),
            "os_name": os.name,
            "python_executable": sys.executable,
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "c1_gate": {
            "candidate_online_p50_gain_ms": c1_gain_ms,
            "required_gain_ms": 8.0,
            "passed": c1_gate_passed,
        },
        "toolchain_inventory": {
            "triton_importable": importlib.util.find_spec("triton") is not None,
            "nvcc_path": nvcc,
            "nvcc_version": _version([nvcc, "--version"]) if nvcc else None,
            "cl_path": cl,
            "cl_version": _version([cl]) if cl else None,
            "torch_cuda_home": cuda_home,
            "torch_cpp_extension_error": cpp_extension_error,
        },
        "c2": {
            "status": "skipped_by_c1_gate" if c1_gate_passed else "preflight_required",
            "formal_compile_probe_executed": False,
            "reason": (
                "C1 already exceeded the 8 ms stage target; the plan explicitly does not require C2/C3."
                if c1_gate_passed
                else "C1 did not reach the stop gate."
            ),
            "environment_modified": False,
        },
        "c3": {
            "status": "skipped_by_c1_gate" if c1_gate_passed else "profiling_review_required",
            "reason": "C1 met the stage stop gate; no KNN/map fusion was attempted.",
        },
    }
    (root / "preflight.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
