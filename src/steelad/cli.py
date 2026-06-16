from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich import print

from steelad.config import load_config, load_yaml_dict

app = typer.Typer(no_args_is_help=True)


@app.command("verify-env")
def verify_env() -> None:
    import torch
    import torchvision

    print(f"torch={torch.__version__}")
    print(f"torchvision={torchvision.__version__}")
    print(f"cuda_runtime={torch.version.cuda}")
    print(f"cuda_available={torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise typer.Exit(code=2)
    print(f"device={torch.cuda.get_device_name(0)}")
    print(f"capability={torch.cuda.get_device_capability(0)}")


@app.command("data-index")
def data_index(
    config: Annotated[Path, typer.Option("--config")],
    profile: Annotated[Path | None, typer.Option("--profile")] = None,
    out_dir: Annotated[Path | None, typer.Option("--out-dir")] = None,
) -> None:
    cfg = load_config(config, profile)
    from steelad.data.indexer import build_data_index

    output = build_data_index(cfg, out_dir=out_dir)
    print(f"data_index={output}")


@app.command("pretrain-cutpaste")
def pretrain_cutpaste(
    config: Annotated[Path, typer.Option("--config")],
    profile: Annotated[Path | None, typer.Option("--profile")] = None,
) -> None:
    cfg = load_config(config, profile)
    from steelad.training.pretrain_cutpaste import run

    output = run(cfg)
    print(f"checkpoint={output}")


@app.command("train-apc")
def train_apc(
    config: Annotated[Path, typer.Option("--config")],
    profile: Annotated[Path | None, typer.Option("--profile")] = None,
    init_backbone: Annotated[Path | None, typer.Option("--init-backbone")] = None,
) -> None:
    cfg = load_config(config, profile)
    from steelad.training.train_apc import run

    output = run(cfg, init_backbone=init_backbone)
    print(f"checkpoint={output}")


@app.command("build-bank")
def build_bank(
    config: Annotated[Path, typer.Option("--config")],
    profile: Annotated[Path | None, typer.Option("--profile")] = None,
    checkpoint: Annotated[Path | None, typer.Option("--checkpoint")] = None,
) -> None:
    cfg = load_config(config, profile)
    from steelad.patchcore.memory_bank import build_memory_bank

    output = build_memory_bank(cfg, checkpoint=checkpoint)
    print(f"memory_bank={output}")


@app.command("calibrate")
def calibrate(
    config: Annotated[Path, typer.Option("--config")],
    profile: Annotated[Path | None, typer.Option("--profile")] = None,
    checkpoint: Annotated[Path | None, typer.Option("--checkpoint")] = None,
    memory_bank: Annotated[Path | None, typer.Option("--memory-bank")] = None,
) -> None:
    cfg = load_config(config, profile)
    from steelad.eval.metrics import calibrate_thresholds

    output = calibrate_thresholds(cfg, checkpoint=checkpoint, memory_bank=memory_bank)
    print(f"calibration={output}")


@app.command("infer-image")
def infer_image(
    config: Annotated[Path, typer.Option("--config")],
    image: Annotated[Path, typer.Option("--image")],
    out_dir: Annotated[Path, typer.Option("--out-dir")],
    profile: Annotated[Path | None, typer.Option("--profile")] = None,
    checkpoint: Annotated[Path | None, typer.Option("--checkpoint")] = None,
    memory_bank: Annotated[Path | None, typer.Option("--memory-bank")] = None,
) -> None:
    cfg = load_config(config, profile)
    from steelad.infer.engine import run_infer_image

    output = run_infer_image(cfg, checkpoint=checkpoint, memory_bank=memory_bank, image=image, out_dir=out_dir)
    print(f"manifest={output}")


@app.command("infer-folder")
def infer_folder(
    config: Annotated[Path, typer.Option("--config")],
    input_dir: Annotated[Path, typer.Option("--input-dir")],
    out_dir: Annotated[Path, typer.Option("--out-dir")],
    profile: Annotated[Path | None, typer.Option("--profile")] = None,
    checkpoint: Annotated[Path | None, typer.Option("--checkpoint")] = None,
    memory_bank: Annotated[Path | None, typer.Option("--memory-bank")] = None,
) -> None:
    cfg = load_config(config, profile)
    from steelad.infer.engine import run_infer_folder

    output = run_infer_folder(
        cfg, checkpoint=checkpoint, memory_bank=memory_bank, input_dir=input_dir, out_dir=out_dir
    )
    print(f"manifest={output}")


@app.command("classify-proposals")
def classify_proposals(
    config: Annotated[Path, typer.Option("--config")],
    classifier_config: Annotated[Path, typer.Option("--classifier-config")],
    manifest: Annotated[Path, typer.Option("--manifest")],
    output: Annotated[Path, typer.Option("--output")],
) -> None:
    cfg = load_config(config)
    from steelad.infer.classify_adapter import classify_proposals_with_external_classifier

    classifier_cfg = dict(cfg.classifier_bridge)
    classifier_cfg.update(load_yaml_dict(classifier_config))
    classify_proposals_with_external_classifier(manifest, output, classifier_cfg)
    print(f"classified_manifest={output}")


@app.command("summarize-manifest")
def summarize_manifest(manifest: Annotated[Path, typer.Option("--manifest")]) -> None:
    from steelad.eval.report import summarize_manifest as summarize

    print(summarize(manifest))


@app.command("validate-manifest")
def validate_manifest(manifest: Annotated[Path, typer.Option("--manifest")]) -> None:
    from steelad.eval.report import validate_manifest as validate

    result = validate(manifest)
    print(result)
    if not result["valid"]:
        raise typer.Exit(code=2)


@app.command("review-run")
def review_run(
    run_dir: Annotated[Path, typer.Option("--run-dir")],
    manifest: Annotated[Path | None, typer.Option("--manifest")] = None,
    top_k: Annotated[int, typer.Option("--top-k")] = 50,
    random_normals: Annotated[int, typer.Option("--random-normals")] = 50,
    false_positive_k: Annotated[int, typer.Option("--false-positive-k")] = 50,
    seed: Annotated[int, typer.Option("--seed")] = 42,
) -> None:
    from steelad.eval.report import create_review_package

    output = create_review_package(
        run_dir,
        manifest_path=manifest,
        top_k=top_k,
        random_normals=random_normals,
        false_positive_k=false_positive_k,
        seed=seed,
    )
    print(output)


@app.command("export-run-manifest")
def export_run_manifest(
    run_dir: Annotated[Path, typer.Option("--run-dir")],
    output: Annotated[Path | None, typer.Option("--output")] = None,
    include_hashes: Annotated[bool, typer.Option("--include-hashes/--no-hashes")] = True,
) -> None:
    from steelad.eval.report import export_run_manifest as export

    payload = export(run_dir, output=output, include_hashes=include_hashes)
    print({"output": str((output or run_dir / "run_manifest.json").resolve()), "files": len(payload["files"])})


@app.command("classifier-report")
def classifier_report(
    run_dir: Annotated[Path, typer.Option("--run-dir")],
    manifest: Annotated[Path | None, typer.Option("--manifest")] = None,
    top_per_class: Annotated[int, typer.Option("--top-per-class")] = 50,
) -> None:
    from steelad.eval.report import create_classifier_report

    output = create_classifier_report(
        run_dir,
        manifest_path=manifest,
        top_per_class=top_per_class,
    )
    print(output)


@app.command("draw-boxes")
def draw_boxes(
    manifest: Annotated[Path, typer.Option("--manifest")],
    out_dir: Annotated[Path, typer.Option("--out-dir")],
    max_images: Annotated[int | None, typer.Option("--max-images")] = None,
    include_background: Annotated[bool, typer.Option("--include-background/--no-background")] = True,
    expanded_bbox: Annotated[bool, typer.Option("--expanded-bbox/--raw-bbox")] = True,
    clip_to_roi: Annotated[bool, typer.Option("--clip-to-roi/--no-clip-to-roi")] = True,
    draw_roi: Annotated[bool, typer.Option("--draw-roi/--no-draw-roi")] = True,
) -> None:
    from steelad.eval.report import draw_manifest_boxes

    output = draw_manifest_boxes(
        manifest,
        out_dir,
        max_images=max_images,
        include_background=include_background,
        use_expanded_bbox=expanded_bbox,
        clip_to_roi=clip_to_roi,
        draw_roi=draw_roi,
    )
    print(output)


if __name__ == "__main__":
    app()
