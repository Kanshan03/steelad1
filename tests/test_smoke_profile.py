from steelad.config import load_config


def test_smoke_profile_limits_runtime():
    cfg = load_config("configs/default.yaml", "configs/profiles/smoke.yaml")
    assert cfg.model["weights"] is None
    assert cfg.pretrain_cutpaste["max_steps_per_epoch"] == 1
    assert cfg.apc_train["max_steps_per_epoch"] == 1
    assert cfg.patchcore["memory_bank"]["max_memory_vectors"] == 64
    assert cfg.patchcore["memory_bank"]["max_source_images"] == 2
