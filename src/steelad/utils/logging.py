from __future__ import annotations

from pathlib import Path


def get_logger(log_path: str | Path | None = None):
    from loguru import logger

    logger.remove()
    logger.add(lambda msg: print(msg, end=""))
    if log_path:
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        logger.add(path, encoding="utf-8")
    return logger
