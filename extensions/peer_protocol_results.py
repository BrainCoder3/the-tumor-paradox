"""Summarize completed reconstructed-protocol experiments and draw report figures."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from train import scores_by_patient


COLORS = {"A1": "#183952", "A2": "#58788D", "B1": "#08796E", "B2": "#A64730"}
CLASSES = ("Meningioma", "Glioma", "Pituitary")
EXPECTED_CONTENT = "5aa7dfce802eeead68878fe6fd2bec7824652bcb1a9c5209789ec5d0b29e9d01"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(figure, path):
    figure.savefig(path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(figure)


def split_figure(run, output):
    audit = read_json(run / "splits/stage_a_audit.json")
    counts = audit["independent_checks"]["class_counts"]
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), layout="constrained")
    positions = np.arange(3)
    for axis, unit in zip(axes, ("patients", "slices")):
        a = [row[f"development_{unit}"] for row in counts.values()]
        b = [row[f"test_{unit}"] for row in counts.values()]
        for values, delta, label, color in (
            (a, -0.18, "Development", "#183952"),
            (b, 0.18, "Test", "#08796E"),
        ):
            bars = axis.barh(positions + delta, values, height=0.31, label=label, color=color)
            axis.bar_label(bars, padding=3, fontsize=8)
        axis.set(
            yticks=positions, yticklabels=CLASSES, title=unit.capitalize(), xlim=(0, max(a) * 1.18)
        )
        axis.invert_yaxis()
        axis.grid(axis="x", alpha=0.2)
        axis.set_axisbelow(True)
    figure.legend(
        *axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=2, frameon=False
    )
    save(figure, output / "reconstructed_split.png")


def development_figure(summary, output):
    complete = {
        key: value for key, value in summary["development"].items() if value["complete_five_folds"]
    }
    if not complete:
        return
    figure, axis = plt.subplots(figsize=(7.2, 3.1), layout="constrained")
    for i, (key, group) in enumerate(complete.items()):
        values = [100 * row["best_val_macro_f1"] for row in group["fits"]]
        color = COLORS[group["fits"][0]["model"]]
        axis.scatter(np.full(len(values), i), values, s=27, color=color, alpha=0.65, zorder=3)
        pooled = 100 * group["pooled_oof"]["macro_f1"]
        axis.scatter(
            i, pooled, s=82, marker="D", color=color, edgecolor="white", linewidth=1, zorder=4
        )
    axis.set(
        xticks=range(len(complete)),
        xticklabels=[name.replace("_seed", " / ") for name in complete],
        ylabel="Patient macro F1 (%)",
        ylim=(0, 104),
    )
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    save(figure, output / "five_fold_results.png")


def final_figure(summary, output):
    tests = summary.get("test", {})
    if not tests:
        return
    figure, axes = plt.subplots(
        1, len(tests), figsize=(7.8, 2.9), layout="constrained", squeeze=False
    )
    for axis, (model, data) in zip(axes.ravel(), tests.items()):
        metric = data["metrics"]
        matrix = np.asarray(metric["confusion_matrix"])
        axis.imshow(matrix, cmap="Blues", vmin=0, vmax=18)
        for (i, j), count in np.ndenumerate(matrix):
            axis.text(
                j,
                i,
                str(count),
                color="white" if count > 9 else "#183952",
                ha="center",
                va="center",
            )
        axis.set(
            xticks=range(3),
            yticks=range(3),
            xticklabels=("M", "G", "P"),
            yticklabels=("M", "G", "P"),
            title=f"{model}: {metric['correct']}/47",
        )
    axes[0, 0].set_ylabel("Reference class")
    figure.supxlabel("Predicted class (Meningioma, Glioma, Pituitary)", fontsize=9)
    save(figure, output / "final_confusion.png")


def transfer_figure(run, output):
    path = run / "transfer/summary.json"
    if not path.exists():
        return
    summary = read_json(path)
    if "test" not in summary:
        return
    labels, development, test = [], [], []
    for name, record in summary["development"].items():
        labels.append(name.capitalize())
        development.append(100 * record["out_of_fold"]["macro_f1"])
        test.append(100 * summary["test"][name]["metrics"]["macro_f1"])
    figure, axis = plt.subplots(figsize=(6.5, 2.4), layout="constrained")
    position = np.arange(len(labels))
    for values, delta, color, name in (
        (development, -0.17, "#183952", "Fold 1 validation"),
        (test, 0.17, "#08796E", "Test"),
    ):
        bars = axis.barh(position + delta, values, height=0.3, color=color, label=name)
        axis.bar_label(bars, labels=[f"{v:.1f}%" for v in values], padding=3)
    axis.set(yticks=position, yticklabels=labels, xlim=(0, 108), xlabel="Patient macro F1 (%)")
    axis.invert_yaxis()
    axis.legend(frameon=False, loc="lower right")
    axis.grid(axis="x", alpha=0.25)
    axis.set_axisbelow(True)
    save(figure, output / "fully_trainable_transfer.png")


def verify_predictions(records, expected, archived):
    ids = [row["patient_id"] for row in records]
    if len(set(ids)) != len(ids) or set(ids) != set(expected):
        raise ValueError("Invalid patient coverage in native results.")
    true = np.array([row["label"] for row in records])
    np.testing.assert_array_equal(true, [expected[pid] for pid in ids])
    probs = np.array([row["probability"] for row in records], dtype=np.float64)
    if probs.shape != (len(ids), 3) or not np.all((probs >= 0) & (probs <= 1)):
        raise ValueError("Each native prediction must contain three valid probabilities.")
    np.testing.assert_allclose(probs.sum(axis=1), 1, atol=1e-6, rtol=0)
    metrics = scores_by_patient(true, probs.argmax(axis=1))
    for field in ("accuracy", "macro_f1", "balanced_accuracy", "confusion_matrix"):
        np.testing.assert_allclose(metrics[field], archived[field])


def verify(run, summary):
    from peer_protocol_train import load_manifest, sha256

    manifest = run / "splits/local_manifest.csv"
    rows = load_manifest(manifest)
    if sha256(manifest) != summary["protocol"]["manifest_sha256"]:
        raise ValueError("The native manifest changed.")
    cohort = {
        split: {row["patient_id"]: int(row["label"]) for row in rows if row["split"] == split}
        for split in ("development", "test")
    }
    for group in summary["development"].values():
        if group["complete_five_folds"]:
            verify_predictions(group["predictions"], cohort["development"], group["pooled_oof"])
    for model, record in summary.get("final", {}).items():
        if sha256(run / "final" / f"{model}.pt") != record["checkpoint_sha256"]:
            raise ValueError(f"{model}: final checkpoint digest differs from the training record.")
    for model, record in summary.get("test", {}).items():
        data = read_json(run / "test" / f"{model}_predictions.json")
        verify_predictions(data["predictions"], cohort["test"], record["metrics"])
    path = run / "result_audit.json"
    path.write_text(
        json.dumps(
            {
                "status": "passed",
                "manifest_sha256": sha256(manifest),
                "development_groups": len(summary["development"]),
                "test_models": len(summary.get("test", {})),
                "summary_sha256": hashlib.sha256((run / "summary.json").read_bytes()).hexdigest(),
            },
            indent=2,
        )
    )


def verify_cached_content(run, cache=Path("data/peer_protocol_cache"), raw=Path("data/raw")):
    if not (cache / "test/metadata.json").exists():
        print("SKIP  Native inventory check: no prepared test cache.")
        return
    sizes = {}
    for archive in raw.glob("brainTumorDataPublic_*.zip"):
        with ZipFile(archive) as zip_file:
            for member in zip_file.infolist():
                name = Path(member.filename)
                if name.suffix == ".mat" and name.stem.isdecimal():
                    key = f"Data/raw/chang/{archive.stem}/{name.name}"
                    if key in sizes:
                        raise ValueError("Duplicate MATLAB archive member.")
                    sizes[key] = member.file_size
    records = []
    for split in ("development", "test"):
        metadata = read_json(cache / split / "metadata.json")
        for entry in metadata["records"].values():
            path = entry["sample_id"]
            records.append(
                {"path": path, "size_bytes": sizes[path], "sha256": entry["source_sha256"]}
            )
    if len(records) != len(sizes) or len(records) != 3064:
        raise ValueError("Incomplete cached archive inventory.")
    serialized = json.dumps(
        sorted(records, key=lambda row: row["path"]),
        sort_keys=True,
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    if digest != EXPECTED_CONTENT:
        raise ValueError("The native MRI archive digest differs from the published source.")
    (run / "dataset_content_check.json").write_text(
        json.dumps(
            {
                "published_sha256": EXPECTED_CONTENT,
                "local_sha256": digest,
                "exact_match": digest == EXPECTED_CONTENT,
                "slices": len(records),
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/peer_protocol"))
    args = parser.parse_args()
    output = args.run / "figures"
    output.mkdir(parents=True, exist_ok=True)
    split_figure(args.run, output)
    path = args.run / "summary.json"
    if path.is_file():
        summary = read_json(path)
        if "development" in summary:
            development_figure(summary, output)
            final_figure(summary, output)
            verify(args.run, summary)
    transfer_figure(args.run, output)
    verify_cached_content(args.run)


if __name__ == "__main__":
    main()
