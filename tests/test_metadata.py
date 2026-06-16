import json
from pathlib import Path

from steelad.config import load_config
from steelad.utils.metadata import runtime_metadata, write_run_metadata


def test_write_run_metadata_contains_runtime_fields():
    cfg = load_config("configs/default.yaml", "configs/profiles/smoke.yaml")
    path = Path("runs/test_metadata/run_metadata.json")
    write_run_metadata(path, cfg, extra={"stage": "unit"})
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["stage"] == "unit"
    assert data["config_hash"]
    assert "torch_version" in data


def test_runtime_metadata_hashes_dict_config():
    data = runtime_metadata({"model_path": "a.pt", "top_k": 5})
    assert data["config_hash"]
