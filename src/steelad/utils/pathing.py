from __future__ import annotations

from datetime import datetime
from pathlib import Path


def timestamp_run_id(prefix: str | None = None) -> str:
    value = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{value}" if prefix else value


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_project_path(root: str | Path, value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return Path(root) / path
