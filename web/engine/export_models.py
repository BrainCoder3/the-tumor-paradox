"""Convert the fitted classifiers and compute independent PyTorch test vectors."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval
from torchvision.models.mobilenetv3 import InvertedResidual
from torchvision.ops import SqueezeExcitation

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "extensions"))

from examples import export_examples

from data import CLASS_NAMES, IMAGE_SIZE
from train import CNN, read_splits, scores_by_patient
from transfer_learning import WEIGHTS, model_parts

PUBLIC = Path(__file__).resolve().parents[1] / "public/engine"
CHECKPOINTS = (
    ("baseline", "full", "final/full.pt"),
    ("crop", "roi", "final/roi.pt"),
    ("finetuned", "roi", "progressive/roi_imagenet.pt"),
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def training_records(root):
    """Validate all inputs before replacing any public asset."""
    runs = root / "runs"
    manifest = root / "data/prepared/manifest.csv"
    manifest_sha = digest(manifest)

    def metrics(name):
        return json.loads((runs / name / "metrics.json").read_text(encoding="utf-8"))

    final, progressive = metrics("final"), metrics("progressive")
    calibration = metrics("enhancements/calibration")
    for name in ("final", "progressive"):
        if digest(runs / name / "manifest.csv") != manifest_sha:
            raise ValueError(
                f"{name}: the patient manifest differs from prepared data."
            )
    if (
        progressive["manifest_sha256"] != manifest_sha
        or calibration["method"]["manifest_sha256"] != manifest_sha
    ):
        raise ValueError("The source experiments refer to a different split.")
    if (
        "stages" not in progressive
        or final["class_names"] != progressive["class_names"]
    ):
        raise ValueError("Expected progressive fine-tuning and the same class order.")
    if final["class_names"] != list(CLASS_NAMES):
        raise ValueError("The trained and prepared class labels disagree.")
    records = {}
    for key, view, path in CHECKPOINTS:
        if key == "finetuned":
            expected = progressive["test"]["arms"]["roi_imagenet"]
            sha = progressive["checkpoint_sha256"]
        else:
            expected = final["test"][view]
            sha = calibration["models"][view]["checkpoint_sha256"]
        if digest(runs / path) != sha:
            raise ValueError(f"{key}: checkpoint differs from its recorded SHA-256.")
        records[key] = expected
    return records


class Parameters:
    """Store tensors in a single little-endian float32 buffer, with offsets in floats."""

    def __init__(self):
        self.parts = []
        self.count = 0

    def store(self, parameter):
        flat = parameter.detach().numpy().astype("<f4").ravel()
        assert np.isfinite(flat).all()
        offset = self.count
        self.parts.append(flat)
        self.count += flat.size
        return offset

    def affine(self, layer):
        return {
            "out": layer.weight.shape[0],
            "w": self.store(layer.weight),
            "b": self.store(layer.bias),
        }

    def layers(self, network):
        children = list(network.children())
        while children:
            layer = children.pop(0)
            if isinstance(layer, nn.Conv2d):
                assert layer.kernel_size[0] == layer.kernel_size[1]
                assert layer.padding[0] == layer.padding[1] == layer.kernel_size[0] // 2
                assert layer.stride[0] == layer.stride[1] and layer.dilation == (1, 1)
                assert (
                    layer.groups == 1
                    or layer.groups == layer.in_channels == layer.out_channels
                )
                bn = children.pop(0)
                assert isinstance(bn, nn.BatchNorm2d)
                activation = "linear"
                if children and isinstance(children[0], (nn.ReLU, nn.Hardswish)):
                    activation = type(children.pop(0)).__name__
                yield {
                    "op": "conv",
                    **self.affine(fuse_conv_bn_eval(layer, bn)),
                    "kernel": layer.kernel_size[0],
                    "stride": layer.stride[0],
                    "depthwise": layer.groups > 1,
                    "activation": activation,
                }
            elif isinstance(layer, nn.MaxPool2d):
                assert layer.kernel_size == layer.stride == 2
                yield {"op": "pool"}
            elif isinstance(layer, InvertedResidual):
                if layer.use_res_connect:
                    yield {"op": "save"}
                yield from self.layers(layer.block)
                if layer.use_res_connect:
                    yield {"op": "add"}
            elif isinstance(layer, SqueezeExcitation):
                assert isinstance(layer.activation, nn.ReLU)
                assert isinstance(layer.scale_activation, nn.Hardsigmoid)
                yield {
                    "op": "se",
                    "reduce": self.affine(layer.fc1),
                    "expand": self.affine(layer.fc2),
                }
            elif isinstance(layer, nn.Sequential):
                yield from self.layers(layer)
            else:
                raise TypeError(f"Unsupported layer: {layer}")


def load_model(checkpoint, transfer):
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if transfer:
        encoder, tail = model_parts(42, None, torch.device("cpu"))
        encoder.load_state_dict(weights["encoder"])
        tail.load_state_dict(weights["tail"])
        normalization = WEIGHTS.transforms()
        features, head = nn.Sequential(encoder, tail[0]), tail[-1]
        mean, std = normalization.mean, normalization.std
    else:
        network = CNN()
        network.load_state_dict(weights)
        features, head = network.features, network.classifier[-1]
        mean, std = [0.0], [1.0]
    return features.eval(), head.eval(), mean, std


def features_and_logits(model, pixels):
    features, head, mean, std = model
    x = torch.from_numpy(pixels).float().unsqueeze(1) / 255
    normalized = (x - torch.tensor(mean)[None, :, None, None]) / torch.tensor(std)[
        None, :, None, None
    ]
    maps = features(normalized)
    return maps, head(maps.mean((2, 3)))


@torch.no_grad()
def measure(model, images, rows):
    """Compute the displayed scores from all 420 slices, never the nine demonstrations."""
    predictions = {}
    labels = {}
    for first in range(0, len(rows), 16):
        batch = rows[first : first + 16]
        _, logits = features_and_logits(model, images[[int(r["index"]) for r in batch]])
        for row, probabilities in zip(batch, logits.softmax(1).numpy(), strict=True):
            patient = row["patient_id"]
            labels[patient] = int(row["label"])
            predictions.setdefault(patient, []).append(probabilities)
    predicted = [int(np.mean(predictions[p], axis=0).argmax()) for p in labels]
    scores = scores_by_patient(list(labels.values()), predicted)
    assert len(labels) == 35 and len(rows) == 420
    return {
        "macroF1": scores["macro_f1"],
        "correct": int(np.trace(scores["confusion_matrix"])),
        "patients": len(labels),
        "confusion": scores["confusion_matrix"],
    }


def reference_outputs(model, arrays, cases, key, view):
    examples = arrays[:, view].copy()
    masked = np.where(arrays[:, view + 2], 0, examples)
    pixels = np.stack((examples, masked), axis=1).reshape(-1, IMAGE_SIZE, IMAGE_SIZE)
    maps, logits = features_and_logits(model, pixels)
    target = logits.argmax(1)
    gradients = torch.autograd.grad(logits.gather(1, target[:, None]).sum(), maps)[0]
    cams = (gradients.mean((2, 3), keepdim=True) * maps).sum(1, keepdim=True).relu()
    heatmaps = F.interpolate(
        cams, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False
    )
    heatmaps /= heatmaps.amax((2, 3), keepdim=True).clamp_min(1e-20)
    heatmaps = (heatmaps * 255).round().detach().numpy().astype(np.uint8)
    probabilities = logits.softmax(1).detach().numpy()
    return [
        {
            "caseId": cases[i // 2]["id"],
            "modelId": key,
            "masked": bool(i % 2),
            "probabilities": p.tolist(),
            "predicted": int(p.argmax()),
            "grid": maps.size(-1),
            "heatmapMean": float(heatmaps[i].mean()),
        }
        for i, p in enumerate(probabilities)
    ], heatmaps


def write_model(
    root, key, view, checkpoint, rows, pixels, cases, references, maps, recorded
):
    model = load_model(checkpoint, key == "finetuned")
    features, head, mean, std = model
    arrays = np.load(root / f"data/prepared/{view}.npy", mmap_mode="r")
    scores = measure(model, arrays, rows)
    np.testing.assert_array_equal(scores["confusion"], recorded["confusion_matrix"])
    np.testing.assert_allclose(
        scores["macroF1"], recorded["macro_f1"], rtol=0, atol=1e-12
    )
    expected, heatmaps = reference_outputs(
        model, pixels, cases, key, int(view == "roi")
    )
    references.extend(expected)
    maps.append(heatmaps)
    weights = Parameters()
    layers = list(weights.layers(features))
    classifier = weights.affine(head)
    binary = PUBLIC / f"{key}.bin"
    np.concatenate(weights.parts).tofile(binary)
    print(key, scores, flush=True)
    return {
        "id": key,
        "view": view,
        "mean": mean,
        "std": std,
        "grid": expected[0]["grid"],
        "layers": layers,
        "head": classifier,
        "floats": int(weights.count),
        "checkpointSha256": digest(checkpoint),
        "weightsSha256": digest(binary),
        **scores,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path.cwd(), help="Local prepared data and runs"
    )
    parser.add_argument(
        "--reuse-cases", action="store_true", help="Reuse the bundled example images"
    )
    parser.add_argument(
        "--reference-maps", type=Path, help="Write temporary raw validation maps"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = args.root.resolve()
    manifest = root / "data/prepared/manifest.csv"
    rows = read_splits(manifest)["test"]
    records = training_records(root)

    PUBLIC.mkdir(parents=True, exist_ok=True)
    if args.reuse_cases:
        cases = json.loads((PUBLIC / "cases.json").read_text())
    else:
        cases = export_examples(root, PUBLIC, rows)
        (PUBLIC / "cases.json").write_text(
            json.dumps(cases, indent=2) + "\n", encoding="utf-8"
        )
    pixels = np.fromfile(PUBLIC / "cases.bin", dtype=np.uint8).reshape(
        len(cases), 4, IMAGE_SIZE, IMAGE_SIZE
    )

    references, maps = [], []
    models = [
        write_model(
            root,
            key,
            view,
            root / "runs" / path,
            rows,
            pixels,
            cases,
            references,
            maps,
            records[key],
        )
        for key, view, path in CHECKPOINTS
    ]
    if args.reference_maps:
        np.concatenate(maps).tofile(args.reference_maps)
    metadata = {
        "version": 1,
        "classes": CLASS_NAMES,
        "size": IMAGE_SIZE,
        "training": "progressive",
        "manifestSha256": digest(manifest),
        "casesSha256": digest(PUBLIC / "cases.bin"),
        "models": models,
    }
    for filename, payload in (
        ("models.json", metadata),
        ("reference.json", references),
    ):
        (PUBLIC / filename).write_text(
            json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
