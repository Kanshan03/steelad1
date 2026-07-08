from steelad.config import load_config


def test_runtime_defaults_keep_pytorch_full_dual_scale():
    cfg = load_config("configs/default.yaml")

    assert cfg.runtime["feature_backend"] == "pytorch"
    assert cfg.tiling["strategy"] == "full_dual_scale"


def test_fast_candidate_profile_enables_explicit_fast_path():
    cfg = load_config("configs/default.yaml", "configs/profiles/fast_5070_candidate.yaml")

    assert cfg.runtime["mode"] == "online"
    assert cfg.runtime["feature_backend"] == "tensorrt"
    assert cfg.runtime["trt_fallback_on_error"] is True
    assert cfg.runtime["aux_map_backend"] == "torch"
    assert cfg.tiling["strategy"] == "full_dual_scale"

    knn_cfg = cfg.patchcore["knn"]
    assert knn_cfg["backend"] == "fp16_gemm_stream_top1"
    assert knn_cfg["fallback_backend"] == "normalized_gemm"
    assert knn_cfg["memory_dtype"] == "fp16"
    assert knn_cfg["chunk_query"] == 8192
    assert knn_cfg["chunk_memory"] == 2048
    assert knn_cfg["query_block"] == 8192
    assert knn_cfg["memory_block"] == 2048
    assert cfg.patchcore["anomaly_map"]["rebuild_backend"] == "gpu_fused"
    assert cfg.patchcore["memory_bank"]["max_memory_vectors"] == 250000

    dark_blob_cfg = cfg.postprocess["dark_blob"]
    assert dark_blob_cfg["enabled"] is True
    assert dark_blob_cfg["backend"] == "torch"
    assert dark_blob_cfg["backend_fallback_on_error"] is True
    assert dark_blob_cfg["trigger"]["enabled"] is True
    assert dark_blob_cfg["trigger"]["downsample_max_side"] == 512

    outputs = cfg.postprocess["outputs"]
    assert outputs["save_crops"] is False
    assert outputs["save_masks"] is False
    assert outputs["save_heatmaps"] is False
    assert outputs["save_overlay"] is False
    assert cfg.runtime["outputs"] == outputs
    assert cfg.classifier_bridge["input_mode"] == "in_memory"
    assert cfg.classifier_bridge["batch_size"] == 128


def test_risk_interval_profile_is_explicit_experiment():
    default_cfg = load_config("configs/default.yaml")
    fast_cfg = load_config("configs/default.yaml", "configs/profiles/fast_5070_candidate.yaml")
    risk_cfg = load_config(
        "configs/default.yaml",
        "configs/profiles/fast_5070_candidate_risk_interval.yaml",
    )

    assert "risk_intervals" not in default_cfg.postprocess
    assert "risk_intervals" not in fast_cfg.postprocess
    assert risk_cfg.postprocess["risk_intervals"]["enabled"] is True
    assert risk_cfg.postprocess["risk_intervals"]["expand_px"] == 384
    assert risk_cfg.postprocess["risk_intervals"]["fallback_full_on_empty"] is True
    assert risk_cfg.postprocess["risk_intervals"]["apply_to_connected_components"] is True
    assert risk_cfg.postprocess["risk_intervals"]["apply_to_dark_blob"] is True
    assert risk_cfg.patchcore["anomaly_map"]["photometric"]["enabled"] is True
    assert risk_cfg.patchcore["anomaly_map"]["small_contrast"]["enabled"] is True
    assert risk_cfg.postprocess["dark_blob"]["enabled"] is True


def test_fast_review_profile_keeps_fast_path_and_review_outputs():
    cfg = load_config("configs/default.yaml", "configs/profiles/fast_5070_review.yaml")

    assert cfg.runtime["mode"] == "review"
    assert cfg.runtime["feature_backend"] == "tensorrt"
    assert cfg.tiling["strategy"] == "full_dual_scale"
    assert cfg.patchcore["knn"]["backend"] == "fp16_gemm_stream_top1"
    assert cfg.patchcore["anomaly_map"]["rebuild_backend"] == "gpu_fused"
    assert cfg.runtime["aux_map_backend"] == "torch"
    assert cfg.postprocess["dark_blob"]["backend"] == "torch"
    assert cfg.postprocess["dark_blob"]["trigger"]["enabled"] is True

    assert cfg.postprocess["outputs"]["save_crops"] is True
    assert cfg.postprocess["outputs"]["save_masks"] is True
    assert cfg.postprocess["outputs"]["save_heatmaps"] is True
    assert cfg.postprocess["outputs"]["save_overlay"] is True
