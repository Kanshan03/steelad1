# SteelAD Algorithm Materials

Updated: 2026-06-17

Generated architecture diagram using real local run images:

![SteelAD system architecture with real run images](assets/steelad_system_architecture_real_images.png)

## 1. Project Goal

SteelAD is a Windows-native, recall-first candidate-region generator for 2048x512 grayscale steel strip images.

It does not classify defect types by itself. Its job is to find suspicious regions, write original-image coordinates, generate crops/masks/heatmaps/overlays, and hand crops to the external `ImageClassifier` model for defect/background and type classification.

Core design principle:

- Prefer higher proposal recall over low false positive count.
- Let the downstream classifier and human review remove false positives.
- Avoid black-background proposals and avoid merging visually separate defects into one box.

## 2. Current Architecture

```mermaid
flowchart LR
    A[2048x512 grayscale JPG] --> B[Load grayscale and detect valid steel ROI]
    B --> C[Horizontal multi-scale tiling]
    C --> D[WideResNet50-2 feature extractor]
    D --> E[APC-adapted patch embeddings]
    E --> F[PatchCore KNN against normal memory bank]
    F --> G[Patch anomaly map]
    B --> H[Photometric dark/bright contrast map]
    B --> I[Small local contrast map]
    G --> J[Fused anomaly map]
    H --> J
    I --> J
    J --> K[Quantile threshold + connected components]
    K --> L[Conservative dilation and NMS]
    B --> M[Local dark-blob grayscale/morphology supplement]
    M --> N[Supplement candidate replacement]
    L --> N
    N --> O[Raw bbox in original image coordinates]
    O --> P[Adaptive crop padding]
    P --> Q[Crops, masks, heatmaps, overlays]
    Q --> R[proposals.jsonl manifest]
    R --> S[External ImageClassifier / timm fallback]
    S --> T[classified_proposals.jsonl]
    T --> U[Review packages and boxed overlays]
```

## 3. Training And Inference Flow

```mermaid
flowchart TB
    subgraph Data
        N[normal_clean]
        R[raw_unlabeled]
        S[test_pasted_defects]
    end

    N --> IDX[Data index and deterministic split]
    R --> IDX
    S --> IDX

    N --> CP[CutPaste steel-domain pretraining]
    R --> CP
    CP --> APC[APC feature-adaptation training]
    S --> APC
    N --> APC

    APC --> CKPT[apc_feature_adapter.pt]
    N --> BANK[PatchCore normal memory bank]
    CKPT --> BANK
    BANK --> INFER[Raw unlabeled inference]
    CKPT --> INFER
    R --> INFER
    INFER --> CLS[Classifier bridge]
    CLS --> REVIEW[Review reports and overlays]
```

Important data discipline:

- `normal_clean` train split is the only source for the PatchCore memory bank.
- `raw_unlabeled` is used for unsupervised/domain pretraining and final inference, not for memory bank.
- `test_pasted_defects` is used for synthetic/APC training and weak threshold calibration, not for memory bank.

## 4. Runtime Modules

```mermaid
flowchart LR
    CLI[steelad.cli] --> DATA[steelad.data]
    CLI --> TRAIN[steelad.training]
    CLI --> PATCH[steelad.patchcore]
    CLI --> POST[steelad.postprocess]
    CLI --> INFER[steelad.infer]
    CLI --> EVAL[steelad.eval]

    DATA --> ROI[ROI detection]
    DATA --> TILE[Tiling]
    TRAIN --> CP[CutPaste]
    TRAIN --> APC[APC model/loss]
    PATCH --> KNN[Chunked torch KNN]
    PATCH --> AMAP[Anomaly maps]
    POST --> PROP[Proposal extraction]
    POST --> CROP[Crop/mask export]
    INFER --> BRIDGE[ImageClassifier bridge]
    EVAL --> REPORT[Review/report/export]
```

## 5. Candidate Generation Details

### 5.1 Main PatchCore Candidate Source

The main source uses fused anomaly maps:

1. Extract multi-scale horizontal tiles.
2. Run WideResNet50-2 feature extractor with APC-adapted weights.
3. Convert feature maps to patch embeddings.
4. Compute chunked L2 KNN distance to normal-only memory bank.
5. Upsample patch scores to image anomaly map.
6. Fuse extra grayscale anomaly maps:
   - `photometric`: local background minus image for dark defects, image minus background for bright defects.
   - `small_contrast`: morphology top-hat/black-hat for small shallow defects.
7. Threshold by global quantile.
8. Connected components, conservative dilation, ROI filtering, NMS.

### 5.2 Local Dark-Blob Supplement

Added after debugging dark defects that were only partially boxed.

Purpose:

- Complete dark defect body boxes when the heatmap only catches part of the defect.
- Avoid global large closing that merges unrelated nearby candidates.
- Avoid merging a right dark defect with a separate left heatmap response.

Method:

1. Work only inside the detected valid steel ROI.
2. Estimate local background with Gaussian blur.
3. Compute dark residual: `max(background - gray, 0)`.
4. Threshold by max of `contrast_quantile` and `min_contrast`.
5. Apply small local morphology closing.
6. Connected-component filter by area, width, height, aspect ratio, fill ratio, contrast.
7. Add as supplement proposals.
8. Suppress only base heatmap fragments mostly covered by a supplement box.
9. Keep neighboring separate responses if they are not strongly covered.

Current recall profile values:

```yaml
postprocess:
  dark_blob:
    enabled: true
    background_sigma: 31.0
    contrast_quantile: 0.99
    min_contrast: 18.0
    min_area_px: 24
    min_width_px: 4
    min_height_px: 4
    max_area_ratio: 0.05
    max_aspect_ratio: 20.0
    min_fill_ratio: 0.08
    min_mean_contrast: 18.0
    min_peak_contrast: 18.0
    morph_open_px: 0
    morph_close_px: 9
    bbox_padding_px: 0
    suppress_base_overlap_min: 0.75
```

## 6. External Classifier Bridge

The bridge first tries the provided `ImageClassifier` interface under `ImageClassifier/`.

The provided classifier artifact is `maxvit_tiny_tf_224`. The `.pyd` reports that architecture as unsupported, so the bridge uses the enabled `timm` fallback while keeping the same output schema.

Classifier behavior:

- Input crop size is configured as `[224, 224]`.
- Original coordinates are preserved in `bbox_xyxy`.
- Expanded crop coordinates are preserved in `crop_bbox_xyxy`.
- No confidence threshold is applied in the classifier bridge.
- All non-empty proposals receive top-k classifier outputs.

## 7. Manifest Contract

Each non-empty proposal row contains:

```json
{
  "image_path": "D:/.../raw_unlabeled/1018.jpg",
  "image_id": "1018",
  "valid_roi_xyxy": [250, 0, 1800, 512],
  "proposal_id": "1018_p00",
  "bbox_xyxy": [1728, 81, 1772, 155],
  "score": 1.911767122480604,
  "score_peak": 2.104711744520399,
  "score_mean": 1.4615630043877497,
  "crop_path": "D:/.../crops/1018_p00.jpg",
  "crop_bbox_xyxy": [1670, 23, 1800, 213],
  "mask_path": "D:/.../masks/1018_p00.png",
  "heatmap_path": "D:/.../heatmaps/1018.png",
  "tile_scale": "fused",
  "tile_origin_xy": null,
  "padding": 58,
  "empty": false
}
```

Coordinate semantics:

- `bbox_xyxy`: raw candidate box on the original image.
- `crop_bbox_xyxy`: expanded crop sent to the classifier.
- `valid_roi_xyxy`: steel strip ROI; black background outside this should not produce proposals.

## 8. Implemented CLI Commands

```text
verify-env
data-index
pretrain-cutpaste
train-apc
build-bank
calibrate
infer-image
infer-folder
classify-proposals
validate-manifest
review-run
export-run-manifest
classifier-report
draw-boxes
```

## 9. Suggested Prompts For Web GPT Diagram Drawing

### Prompt: System Architecture Diagram

Draw a clean technical architecture diagram for a steel strip anomaly proposal generator named SteelAD. Use these blocks and arrows:

1. Input: 2048x512 grayscale steel strip JPG.
2. ROI detection removes left/right black background.
3. Horizontal multi-scale tiling.
4. WideResNet50-2 + APC feature adapter.
5. PatchCore normal-only memory bank and chunked KNN distance.
6. Patch anomaly map.
7. Photometric dark/bright map and small contrast map fuse into anomaly map.
8. Quantile threshold, connected components, conservative dilation, NMS.
9. Local dark-blob grayscale morphology supplement, only replacing covered fragments and not merging adjacent defects.
10. Raw candidate bbox in original coordinates.
11. Adaptive crop padding.
12. Save crops/masks/heatmaps/overlays and proposals.jsonl.
13. External ImageClassifier / timm fallback produces classified_proposals.jsonl.
14. Review reports and boxed overlays.

Style: industrial computer vision pipeline, left-to-right, concise labels, no marketing text.

### Prompt: Training/Data Flow Diagram

Draw a training and inference data flow diagram:

- `normal_clean`: deterministic split into train/val. Only normal train enters PatchCore memory bank.
- `raw_unlabeled`: used for domain pretraining and final inference, not memory bank.
- `test_pasted_defects`: used for APC synthetic/anomaly training and weak calibration, not memory bank.
- CutPaste pretraining produces `backbone_cutpaste.pt`.
- APC training produces `apc_feature_adapter.pt`.
- PatchCore builds `memory_bank.pt` from normal train only.
- Inference on raw unlabeled produces proposals and crops.
- External classifier classifies crops.
- Review package summarizes candidates.

Highlight data-leakage guard: memory bank uses only confirmed normal train images.

### Prompt: Dark-Blob Supplement Diagram

Draw a focused algorithm diagram for the local dark-blob supplement:

Input valid ROI grayscale image. Gaussian blur estimates local background. Compute dark residual `max(background - gray, 0)`. Threshold by high quantile and minimum contrast. Apply small morphology close. Connected components filter by area, width, height, aspect ratio, fill ratio, and contrast. Output local dark defect body boxes. Suppress only heatmap fragments that are mostly covered by the supplement. Do not merge adjacent heatmap responses.

Show the goal: complete dark defect body boxes while keeping separate nearby defects separate.
