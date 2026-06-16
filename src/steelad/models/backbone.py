from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2
from torchvision.models.feature_extraction import create_feature_extractor


class FeatureBackbone(nn.Module):
    def __init__(
        self,
        layers: list[str] | tuple[str, ...] = ("layer2", "layer3"),
        weights: str | None = "IMAGENET1K_V2",
    ):
        super().__init__()
        if weights and str(weights).lower() not in {"none", "null", "false"}:
            weight_obj = Wide_ResNet50_2_Weights.IMAGENET1K_V2
        else:
            weight_obj = None
        base = wide_resnet50_2(weights=weight_obj)
        self.layers = tuple(layers)
        self.extractor = create_feature_extractor(base, return_nodes={name: name for name in self.layers})

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.extractor(x)


def freeze_backbone_until(model: nn.Module, freeze_until: str = "layer2") -> None:
    freeze = True
    for name, parameter in model.named_parameters():
        if freeze_until in name:
            freeze = False
        parameter.requires_grad = not freeze


def build_backbone_from_config(cfg) -> FeatureBackbone:
    if cfg.model.get("backbone", "wide_resnet50_2") != "wide_resnet50_2":
        raise ValueError("MVP supports only wide_resnet50_2")
    return FeatureBackbone(layers=cfg.model.get("layers", ["layer2", "layer3"]), weights=cfg.model.get("weights"))


def _strip_prefix(state: dict[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
    return {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}


def load_backbone_checkpoint(backbone: FeatureBackbone, checkpoint: str | Path | None, device: str = "cpu") -> None:
    if checkpoint is None:
        return
    path = Path(checkpoint)
    if not path.exists():
        raise FileNotFoundError(path)
    payload = torch.load(path, map_location=device, weights_only=False)
    if isinstance(payload, dict) and "backbone_state_dict" in payload:
        state = payload["backbone_state_dict"]
    elif isinstance(payload, dict) and "model_state_dict" in payload:
        model_state = payload["model_state_dict"]
        stripped = _strip_prefix(model_state, "backbone.")
        state = stripped if stripped else model_state
    elif isinstance(payload, dict) and "state_dict" in payload:
        state = payload["state_dict"]
    elif isinstance(payload, dict):
        state = payload
    else:
        raise ValueError(f"Unsupported checkpoint format: {path}")
    backbone.load_state_dict(state, strict=False)
