from pathlib import Path

from steelad.infer.classify_adapter import _normalize_class_names_path
from steelad.infer.engine import _proposal_row
from steelad.postprocess.proposals import Proposal


def test_empty_manifest_row_schema():
    root = Path("unit")
    row = _proposal_row(root / "a.jpg", "a", [0, 0, 10, 10], None, 0, None, None, root / "h.png", 24)
    assert row["empty"] is True
    assert row["crop_path"] is None
    assert row["image_path"].endswith("a.jpg")
    assert Path(row["image_path"]).is_absolute()
    assert Path(row["heatmap_path"]).is_absolute()


def test_nonempty_manifest_row_schema():
    root = Path("unit")
    proposal = Proposal([1, 2, 3, 4], 0.8, 0.9, 0.7, 4)
    row = _proposal_row(
        root / "a.jpg",
        "a",
        [0, 0, 10, 10],
        proposal,
        2,
        root / "crop.jpg",
        root / "mask.png",
        root / "h.png",
        24,
    )
    assert row["empty"] is False
    assert row["proposal_id"] == "a_p02"
    assert row["bbox_xyxy"] == [1, 2, 3, 4]
    assert Path(row["crop_path"]).is_absolute()
    assert Path(row["mask_path"]).is_absolute()
    assert Path(row["heatmap_path"]).is_absolute()


def test_normalize_classifier_class_names_path():
    root = Path("runs/test_classifier_classes")
    root.mkdir(parents=True, exist_ok=True)
    source = root / "classes.json"
    source.write_text('{"class_names": ["a", "b"], "class_to_idx": {"a": 0, "b": 1}}', encoding="utf-8")
    normalized = _normalize_class_names_path(source, root / "out.jsonl")
    assert Path(normalized).read_text(encoding="utf-8").startswith("[")
