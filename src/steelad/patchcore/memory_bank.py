from __future__ import annotations

from pathlib import Path

import torch

from steelad.config import Config
from steelad.data.datasets import deterministic_train_val_split, paths_from_dir
from steelad.data.image_io import load_gray
from steelad.data.roi import detect_valid_roi
from steelad.data.tiling import extract_tile, generate_horizontal_tiles
from steelad.data.transforms import gray_to_tensor
from steelad.models.backbone import build_backbone_from_config, load_backbone_checkpoint
from steelad.models.feature_pool import make_patch_embeddings
from steelad.patchcore.coreset import approximate_greedy_coreset
from steelad.utils.metadata import file_sha256, git_commit, stable_hash, utc_now_iso
from steelad.utils.seed import seed_everything


def _normal_train_paths(cfg: Config) -> list[Path]:
    paths, _val_paths = deterministic_train_val_split(
        paths_from_dir(cfg.data.normal_clean_dir, cfg.data.image_glob),
        cfg.data.split.get("normal_train_ratio", 0.8),
        cfg.project.seed,
    )
    max_source_images = cfg.patchcore["memory_bank"].get("max_source_images")
    if max_source_images:
        paths = paths[: int(max_source_images)]
    return paths


@torch.inference_mode()
def _embeddings_for_image(path: Path, cfg: Config, backbone, device: torch.device) -> list[torch.Tensor]:
    gray = load_gray(path)
    h, w = gray.shape
    roi = detect_valid_roi(gray, **cfg.roi)
    out: list[torch.Tensor] = []
    for scale in cfg.tiling["scales"]:
        tile_wh = tuple(scale["tile_wh"])
        tiles = generate_horizontal_tiles(
            image_wh=(w, h),
            roi=roi,
            tile_wh=tile_wh,
            stride_xy=tuple(scale["stride_xy"]),
            scale_name=scale["name"],
        )
        for tile in tiles:
            tile_gray = extract_tile(gray, tile, tile_wh, cfg.tiling.get("pad_mode", "reflect"))
            x = gray_to_tensor(tile_gray).to(device)
            feats = backbone(x)
            emb = make_patch_embeddings(feats, normalize=cfg.model.get("normalize_embedding", True)).squeeze(0)
            sample_per_tile = int(cfg.patchcore["memory_bank"].get("patch_sample_per_tile", 256))
            if emb.shape[0] > sample_per_tile:
                idx = torch.randperm(emb.shape[0], device=emb.device)[:sample_per_tile]
                emb = emb[idx]
            out.append(emb.detach().cpu())
    return out


def load_memory_bank(path: str | Path) -> tuple[torch.Tensor, dict]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "memory" in payload:
        return payload["memory"], payload
    if isinstance(payload, torch.Tensor):
        return payload, {"memory": payload}
    raise ValueError(f"Unsupported memory bank format: {path}")


def build_memory_bank(cfg: Config, checkpoint: str | Path | None = None) -> Path:
    seed_everything(cfg.project.seed)
    device = torch.device(cfg.hardware.device if torch.cuda.is_available() else "cpu")
    backbone = build_backbone_from_config(cfg)
    load_backbone_checkpoint(backbone, checkpoint, device="cpu")
    backbone.to(device).eval()

    paths = _normal_train_paths(cfg)
    if not paths:
        raise FileNotFoundError("No normal train images found; memory bank must use normal_clean only")

    chunks: list[torch.Tensor] = []
    for path in paths:
        chunks.extend(_embeddings_for_image(path, cfg, backbone, device))
    embeddings = torch.cat(chunks, dim=0)

    mb_cfg = cfg.patchcore["memory_bank"]
    memory = approximate_greedy_coreset(
        embeddings.to(device),
        ratio=float(mb_cfg.get("coreset_ratio", 0.03)),
        max_vectors=int(mb_cfg.get("max_memory_vectors", 250000)),
        seed=cfg.project.seed,
        candidate_vectors=mb_cfg.get("greedy_candidate_vectors"),
        projection_dim=mb_cfg.get("greedy_projection_dim"),
        max_selected=mb_cfg.get("greedy_max_selected"),
    ).cpu()

    save_path = Path(mb_cfg.get("save_path", "artifacts/memory_bank/memory_bank.pt"))
    save_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "memory": memory,
        "embedding_dim": int(memory.shape[1]),
        "layers": cfg.model.get("layers", ["layer2", "layer3"]),
        "coreset_ratio": mb_cfg.get("coreset_ratio", 0.03),
        "source": mb_cfg.get("source", "normal_train_only"),
        "normal_train_count": len(paths),
        "source_image_paths": [str(path) for path in paths],
        "config_hash": stable_hash(cfg.model_dump()),
        "checkpoint_hash": file_sha256(checkpoint) if checkpoint else None,
        "torch_version": torch.__version__,
        "git_commit": git_commit(cfg.project.root),
        "created_at": utc_now_iso(),
    }
    torch.save(payload, save_path)
    return save_path
