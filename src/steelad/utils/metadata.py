from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any


def stable_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def file_sha256(path: str | Path) -> str | None:
    path = Path(path)
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit(root: str | Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return None
    return proc.stdout.strip()


def utc_now_iso() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def runtime_metadata(cfg: Any, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    root = getattr(getattr(cfg, "project", None), "root", ".")
    if isinstance(cfg, dict):
        config_hash = stable_hash(cfg)
    elif hasattr(cfg, "model_dump"):
        config_hash = stable_hash(cfg.model_dump())
    else:
        config_hash = None
    payload: dict[str, Any] = {
        "created_at": utc_now_iso(),
        "config_hash": config_hash,
        "git_commit": git_commit(root),
    }
    try:
        import torch
        import torchvision

        payload.update(
            {
                "torch_version": torch.__version__,
                "torchvision_version": torchvision.__version__,
                "cuda_runtime": torch.version.cuda,
                "cuda_available": torch.cuda.is_available(),
                "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            }
        )
    except Exception:
        payload.update(
            {
                "torch_version": None,
                "torchvision_version": None,
                "cuda_runtime": None,
                "cuda_available": None,
                "gpu_name": None,
            }
        )
    if extra:
        payload.update(extra)
    return payload


def write_run_metadata(path: str | Path, cfg: Any, extra: dict[str, Any] | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(runtime_metadata(cfg, extra=extra), ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
