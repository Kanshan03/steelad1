from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from steelad.config import Config
from steelad.data.datasets import APCDataset, deterministic_train_val_split, paths_from_dir
from steelad.models.apc_model import APCModel
from steelad.models.backbone import (
    build_backbone_from_config,
    freeze_backbone_until,
    load_backbone_checkpoint,
)
from steelad.models.losses import apc_loss
from steelad.training.loops import average_logs, progress
from steelad.utils.metadata import file_sha256, git_commit, stable_hash, utc_now_iso
from steelad.utils.seed import seed_everything


def build_apc_optimizer(model: APCModel, cfg: Config) -> torch.optim.Optimizer:
    backbone_params = [param for param in model.backbone.parameters() if param.requires_grad]
    head_params = [
        param
        for name, param in model.named_parameters()
        if not name.startswith("backbone.") and param.requires_grad
    ]
    groups = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": cfg.apc_train.get("lr_backbone", 3e-5)})
    if head_params:
        groups.append({"params": head_params, "lr": cfg.apc_train.get("lr_heads", 3e-4)})
    if not groups:
        raise ValueError("No trainable parameters for APC optimizer")
    return torch.optim.AdamW(groups, weight_decay=cfg.apc_train.get("weight_decay", 1e-4))


def run(cfg: Config, init_backbone: str | Path | None = None) -> Path:
    seed_everything(cfg.project.seed)
    device = torch.device(cfg.hardware.device if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision(cfg.hardware.matmul_precision)

    normal_paths, _normal_val = deterministic_train_val_split(
        paths_from_dir(cfg.data.normal_clean_dir, cfg.data.image_glob),
        cfg.data.split.get("normal_train_ratio", 0.8),
        cfg.project.seed,
    )
    synthetic_paths, _synthetic_val = deterministic_train_val_split(
        paths_from_dir(cfg.data.pasted_defects_dir, cfg.data.image_glob),
        cfg.data.split.get("synthetic_train_ratio", 0.8),
        cfg.project.seed + 17,
    )
    max_normal = cfg.apc_train.get("max_normal_images")
    max_synthetic = cfg.apc_train.get("max_synthetic_images")
    if max_normal:
        normal_paths = normal_paths[: int(max_normal)]
    if max_synthetic:
        synthetic_paths = synthetic_paths[: int(max_synthetic)]
    if not normal_paths:
        raise FileNotFoundError("No normal images found for APC training")

    dataset = APCDataset(normal_paths, synthetic_paths, cfg)
    loader = DataLoader(
        dataset,
        batch_size=cfg.apc_train.get("batch_size", 4),
        shuffle=True,
        num_workers=cfg.hardware.num_workers,
        pin_memory=cfg.hardware.pin_memory,
    )
    backbone = build_backbone_from_config(cfg)
    load_backbone_checkpoint(backbone, init_backbone, device="cpu")
    model = APCModel(backbone).to(device)
    freeze_backbone_until(model.backbone, cfg.model.get("freeze_until", "layer2"))
    optimizer = build_apc_optimizer(model, cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.hardware.amp and device.type == "cuda")

    max_steps = cfg.apc_train.get("max_steps_per_epoch")
    for epoch in range(int(cfg.apc_train.get("epochs", 1))):
        model.train()
        logs: list[dict[str, float]] = []
        for step, (images, labels, masks, mask_valid) in enumerate(
            progress(loader, desc=f"apc epoch {epoch + 1}", leave=False)
        ):
            if max_steps is not None and step >= int(max_steps):
                break
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            mask_valid = mask_valid.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=cfg.hardware.amp and device.type == "cuda"):
                outputs = model(images)
                loss, row = apc_loss(outputs, images, labels, masks, mask_valid, cfg.apc_train.get("loss_weights", {}))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            logs.append(row)
        print(f"apc epoch={epoch + 1} {average_logs(logs)}")

    save_path = Path(cfg.apc_train.get("save_path", "artifacts/checkpoints/apc_feature_adapter.pt"))
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "backbone_state_dict": backbone.state_dict(),
            "config_hash": stable_hash(cfg.model_dump()),
            "init_backbone_hash": file_sha256(init_backbone) if init_backbone else None,
            "lr_backbone": cfg.apc_train.get("lr_backbone", 3e-5),
            "lr_heads": cfg.apc_train.get("lr_heads", 3e-4),
            "freeze_until": cfg.model.get("freeze_until", "layer2"),
            "git_commit": git_commit(cfg.project.root),
            "torch_version": torch.__version__,
            "created_at": utc_now_iso(),
        },
        save_path,
    )
    return save_path
