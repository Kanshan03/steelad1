from steelad.config import load_config
from steelad.models.apc_model import APCModel
from steelad.models.backbone import build_backbone_from_config, freeze_backbone_until
from steelad.training.train_apc import build_apc_optimizer


def test_apc_optimizer_uses_backbone_and_head_lrs():
    cfg = load_config("configs/default.yaml", "configs/profiles/smoke.yaml")
    backbone = build_backbone_from_config(cfg)
    model = APCModel(backbone)
    freeze_backbone_until(model.backbone, cfg.model["freeze_until"])
    optimizer = build_apc_optimizer(model, cfg)

    lrs = sorted({group["lr"] for group in optimizer.param_groups})
    assert lrs == sorted([cfg.apc_train["lr_backbone"], cfg.apc_train["lr_heads"]])
    assert all(param.requires_grad for group in optimizer.param_groups for param in group["params"])
