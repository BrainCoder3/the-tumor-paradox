"""Small CPU checks for the public code, without MRI data or saved weights."""

import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.roi import extract_roi
from src.data.splits import SliceRecord
from src.evaluation.aggregation import SlicePrediction, aggregate_patients
from src.evaluation.config import load_evaluation_config
from src.evaluation.metrics import CLASS_ORDER, classification_metrics
from src.models import build_model


def check_reference_models():
    images = torch.randn(2, 1, 33, 41)
    for model_id in ("A1", "A2", "B1", "B2"):
        model = build_model(model_id).eval()
        with torch.inference_mode():
            logits = model(images)
        assert logits.shape == (2, 3)
        assert torch.isfinite(logits).all()


def check_compact_model():
    sys.path.insert(0, str(ROOT / "extensions"))
    try:
        from train import CNN

        model = CNN().train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        images = torch.randn(3, 1, 128, 128)
        targets = torch.tensor([0, 1, 2])
        optimizer.zero_grad()
        logits = model(images)
        assert logits.shape == (3, 3)
        loss = torch.nn.functional.cross_entropy(logits, targets)
        loss.backward()
        assert torch.isfinite(loss)
        assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                   for parameter in model.parameters())
        optimizer.step()
    finally:
        sys.path.pop(0)


def check_roi():
    image = np.arange(100, dtype=np.float32).reshape(10, 10)
    mask = np.zeros((10, 10), dtype=bool)
    mask[3:6, 4:7] = True
    cropped, cropped_mask, metadata = extract_roi(image, mask, margin_percent=20)
    assert cropped.shape == (5, 5)
    assert np.count_nonzero(cropped_mask) == 9
    assert metadata.expanded_box.contains(metadata.tight_box)
    np.testing.assert_array_equal(cropped, image[2:7, 3:8])


def check_patient_aggregation():
    shape = (32, 32)
    samples = [
        SliceRecord("a1", "patient-a", CLASS_ORDER[0], shape, "test", None),
        SliceRecord("a2", "patient-a", CLASS_ORDER[0], shape, "test", None),
        SliceRecord("b1", "patient-b", CLASS_ORDER[1], shape, "test", None),
        SliceRecord("c1", "patient-c", CLASS_ORDER[2], shape, "test", None),
    ]
    predictions = [
        SlicePrediction("a1", "patient-a", 0, 0, (0.8, 0.1, 0.1), "A1", "test", None),
        SlicePrediction("a2", "patient-a", 0, 1, (0.2, 0.7, 0.1), "A1", "test", None),
        SlicePrediction("b1", "patient-b", 1, 1, (0.1, 0.8, 0.1), "A1", "test", None),
        SlicePrediction("c1", "patient-c", 2, 2, (0.1, 0.1, 0.8), "A1", "test", None),
    ]
    config = load_evaluation_config(ROOT / "configs/evaluation.json")
    patients = aggregate_patients(predictions, samples, model="A1", config=config)
    assert len(patients) == 3
    np.testing.assert_allclose(patients[0].probabilities, (0.5, 0.4, 0.1))
    metrics = classification_metrics(
        [row.true_class for row in patients], [row.predicted_class for row in patients],
    )
    assert metrics.macro_f1 == 1.0 and metrics.accuracy == 1.0


def check_published_manifest():
    codes = (ROOT / "extensions/protocol_folds.txt").read_text(encoding="ascii").strip()
    assert Counter(codes) == dict(zip("012345", (47, 38, 37, 37, 37, 37), strict=True))
    manifest = ROOT / "extensions/runs/peer_protocol/splits/local_manifest.csv"
    if manifest.is_file():
        with manifest.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == len({row["slice_id"] for row in rows}) == 3064
        patients = {}
        for row in rows:
            details = (row["split"], row["fold"], row["label"])
            assert patients.setdefault(row["patient_id"], details) == details
        for patient, code in zip(sorted(patients), codes, strict=True):
            expected = ("test", "") if code == "0" else ("development", f"fold_{code}")
            assert patients[patient][:2] == expected


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    checks = (
        ("Reference CNNs: finite logits with native shapes", check_reference_models),
        ("Compact CNN: forward and backward pass", check_compact_model),
        ("ROI: shape and annotation preserved", check_roi),
        ("Patient aggregation and classification metrics", check_patient_aggregation),
        ("Frozen fold plan: 186 development and 47 test patients", check_published_manifest),
    )
    for name, check in checks:
        check()
        print(f"PASS  {name}")
    print("All CPU checks passed.")


if __name__ == "__main__":
    main()
