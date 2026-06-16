from pathlib import Path

from steelad.config import load_config
from steelad.patchcore.memory_bank import _normal_train_paths


def test_memory_bank_source_paths_only_use_normal_clean():
    cfg = load_config("configs/default.yaml", "configs/profiles/smoke.yaml")
    paths = _normal_train_paths(cfg)
    assert paths
    normal_root = Path(cfg.data.normal_clean_dir).resolve()
    assert all(normal_root in path.resolve().parents for path in paths)
    assert all("raw_unlabeled" not in str(path) for path in paths)
    assert all("test_pasted_defects" not in str(path) for path in paths)
