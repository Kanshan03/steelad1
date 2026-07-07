from steelad.config import load_config


def test_runtime_defaults_keep_pytorch_full_dual_scale():
    cfg = load_config("configs/default.yaml")

    assert cfg.runtime["feature_backend"] == "pytorch"
    assert cfg.tiling["strategy"] == "full_dual_scale"
