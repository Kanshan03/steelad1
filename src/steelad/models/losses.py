from __future__ import annotations

import torch
import torch.nn.functional as F


def apc_loss(
    outputs: dict[str, torch.Tensor],
    images: torch.Tensor,
    image_labels: torch.Tensor,
    masks: torch.Tensor | None,
    mask_valid: torch.Tensor | None,
    weights: dict[str, float],
) -> tuple[torch.Tensor, dict[str, float]]:
    cls_loss = F.binary_cross_entropy_with_logits(outputs["cls_logit"], image_labels.float())
    if masks is not None and mask_valid is not None and float(mask_valid.sum().detach().cpu()) > 0:
        per_pixel = F.binary_cross_entropy_with_logits(outputs["seg_logit"], masks.float(), reduction="none")
        weights_per_sample = mask_valid.float().view(-1, 1, 1)
        seg_loss = (per_pixel * weights_per_sample).sum() / weights_per_sample.sum().clamp_min(1.0) / per_pixel.shape[-1] / per_pixel.shape[-2]
    elif masks is not None and mask_valid is None:
        seg_loss = F.binary_cross_entropy_with_logits(outputs["seg_logit"], masks.float())
    else:
        seg_loss = torch.zeros((), device=images.device)
    rec_loss = F.mse_loss(torch.sigmoid(outputs["rec"]), images)
    total = (
        weights.get("cls", 1.0) * cls_loss
        + weights.get("seg", 1.0) * seg_loss
        + weights.get("rec", 0.2) * rec_loss
    )
    return total, {
        "loss_total": float(total.detach().cpu()),
        "loss_cls": float(cls_loss.detach().cpu()),
        "loss_seg": float(seg_loss.detach().cpu()),
        "loss_rec": float(rec_loss.detach().cpu()),
    }
