from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from steelad.config import Config
from steelad.data.datasets import CutPasteDataset, paths_from_dir
from steelad.models.backbone import build_backbone_from_config
from steelad.training.loops import average_logs, progress
from steelad.utils.metadata import git_commit, stable_hash, utc_now_iso
from steelad.utils.seed import seed_everything


class CutPasteClassifier(nn.Module):
    def __init__(self, backbone: nn.Module, emb_dim: int = 1024):
        super().__init__()
        self.backbone = backbone
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Linear(emb_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        pooled = self.pool(feats["layer3"]).flatten(1)
        return self.head(pooled).squeeze(1)


def run(cfg: Config) -> Path:
    seed_everything(cfg.project.seed)
    device = torch.device(cfg.hardware.device if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision(cfg.hardware.matmul_precision)

    paths = paths_from_dir(cfg.data.normal_clean_dir, cfg.data.image_glob) + paths_from_dir(
        cfg.data.raw_unlabeled_dir, cfg.data.image_glob
    )
    max_images = cfg.pretrain_cutpaste.get("max_images")
    if max_images:
        paths = paths[: int(max_images)]
    if not paths:
        raise FileNotFoundError("No normal/raw images found for CutPaste pretraining")

    dataset = CutPasteDataset(paths, cfg, cfg.pretrain_cutpaste.get("cutpaste_prob", 0.75))
    loader = DataLoader(
        dataset,
        batch_size=cfg.pretrain_cutpaste.get("batch_size", 8),
        shuffle=True,
        num_workers=cfg.hardware.num_workers,
        pin_memory=cfg.hardware.pin_memory,
    )
    backbone = build_backbone_from_config(cfg)
    model = CutPasteClassifier(backbone).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.pretrain_cutpaste.get("lr", 3e-4),
        weight_decay=cfg.pretrain_cutpaste.get("weight_decay", 1e-4),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.hardware.amp and device.type == "cuda")

    max_steps = cfg.pretrain_cutpaste.get("max_steps_per_epoch")
    for epoch in range(int(cfg.pretrain_cutpaste.get("epochs", 1))):
        model.train()
        logs: list[dict[str, float]] = []
        for step, (images, labels) in enumerate(progress(loader, desc=f"cutpaste epoch {epoch + 1}", leave=False)):
            if max_steps is not None and step >= int(max_steps):
                break
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=cfg.hardware.amp and device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            logs.append({"loss": float(loss.detach().cpu())})
        print(f"cutpaste epoch={epoch + 1} {average_logs(logs)}")

    save_path = Path(cfg.pretrain_cutpaste.get("save_path", "artifacts/checkpoints/backbone_cutpaste.pt"))
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "backbone_state_dict": backbone.state_dict(),
            "model_state_dict": model.state_dict(),
            "config_hash": stable_hash(cfg.model_dump()),
            "git_commit": git_commit(cfg.project.root),
            "torch_version": torch.__version__,
            "created_at": utc_now_iso(),
        },
        save_path,
    )
    return save_path
