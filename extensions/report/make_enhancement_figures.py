"""Create figures for the extension from the local manifest and saved results."""

import csv
import json

import matplotlib.pyplot as plt
import numpy as np

from make_figures import CLASSES, NAVY, TEAL, RUST, ROOT, GRID, show_slice, save


FIGURES = ROOT / "report/figures"
ENHANCEMENTS = ROOT / "runs/enhancements"


def class_examples():
    prepared = ROOT / "data/prepared"
    with (prepared / "manifest.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    images = np.load(prepared / "full.npy", mmap_mode="r")
    masks = np.load(prepared / "masks.npy", mmap_mode="r")
    figure, axes = plt.subplots(1, 3, figsize=(6.5, 2.55))
    for label, axis, name in zip(range(3), axes, CLASSES):
        train = [row for row in rows if row["split"] == "train" and int(row["label"]) == label]
        areas = np.array([masks[int(row["index"])].mean() for row in train])
        representative = int(np.argmin(np.abs(areas - np.median(areas))))
        selected = train[representative]
        idx = int(selected["index"])
        show_slice(
            axis,
            images[idx] / 255,
            name,
            f"Slice {selected['slice_id']} · {100 * areas[representative]:.2f}% area",
            masks[idx],
        )
    figure.subplots_adjust(left=0.015, right=0.985, top=0.87, bottom=0.16, wspace=0.06)
    save(figure, FIGURES / "class_examples.png")


def geometric_baselines():
    records = json.loads(
        (ENHANCEMENTS / "shortcut_baseline/metrics.json").read_text(encoding="utf-8")
    )
    names = ["majority", "slice_count", "mask_geometry", "geometry_plus_slice_count"]
    labels = ["Training prior", "Slice count", "Mask geometry", "Geometry + count"]
    figure, axis = plt.subplots(figsize=(6.5, 2.8), layout="constrained")
    positions = np.arange(len(names))
    for key, color, shift, label in (
        ("validation", NAVY, -0.16, "Validation"),
        ("test", TEAL, 0.16, "Test"),
    ):
        numbers = [100 * records[key][name]["macro_f1"] for name in names]
        bars = axis.barh(positions + shift, numbers, height=0.27, color=color, label=label)
        axis.bar_label(bars, labels=[f"{value:.1f}%" for value in numbers], padding=4, fontsize=8)
    axis.set(yticks=positions, yticklabels=labels, xlim=(0, 100), xlabel="Patient macro F1 (%)")
    axis.invert_yaxis()
    axis.grid(axis="x", color=GRID)
    axis.set_axisbelow(True)
    axis.legend(loc="lower right")
    save(figure, FIGURES / "geometric_baselines.png")


def context_comparison():
    path = ENHANCEMENTS / "context_ablation/summary.json"
    if not path.is_file():
        return
    results = json.loads(path.read_text(encoding="utf-8"))["models"]
    figure, axes = plt.subplots(1, 2, figsize=(6.5, 2.6), layout="constrained")
    for axis, model in zip(axes, ("A1", "A2")):
        for condition, color in (("visible", NAVY), ("hidden", RUST)):
            record = results[f"{model}_{condition}"]
            history = record["history"]
            axis.plot(
                [r["epoch"] for r in history],
                [100 * r["val_macro_f1"] for r in history],
                marker="o",
                markersize=3,
                color=color,
                label=condition.capitalize(),
            )
        axis.set(
            title="Global average pooling" if model == "A1" else "Spatial pyramid pooling",
            xlabel="Epoch",
            ylim=(0, 100),
            ylabel="Validation patient macro F1 (%)",
        )
        axis.grid(axis="y")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=2)
    save(figure, FIGURES / "context_validation.png")


def regularization_comparison():
    path = ENHANCEMENTS / "regularization/metrics.json"
    if not path.is_file():
        return
    result = json.loads(path.read_text(encoding="utf-8"))
    if result["status"] != "complete":
        return
    figure, axes = plt.subplots(1, 2, figsize=(6.5, 3.0), layout="constrained")
    styles = (
        ("baseline", NAVY, "o", "Neither"),
        ("dropout", RUST, "s", "Dropout"),
        ("augmentation", TEAL, "^", "Augmentation"),
        ("dropout_augmentation", "#6C5688", "D", "Both"),
    )
    for axis, view, title in zip(axes, ("full", "roi"), ("Whole slice", "Tumor crop")):
        for policy, color, marker, label in styles:
            row = result["checkpoints"][f"{view}_{policy}"]
            history = row["history"]
            axis.plot(
                [epoch["epoch"] for epoch in history],
                [100 * epoch["val_macro_f1"] for epoch in history],
                color=color,
                marker=marker,
                markersize=3.4,
                label=label,
            )
            axis.scatter(
                row["best_epoch"],
                100 * row["best_val_macro_f1"],
                s=36,
                color=color,
                edgecolor="white",
                linewidth=0.7,
                zorder=4,
            )
        axis.set(
            title=title, xlabel="Epoch", ylim=(0, 104), ylabel="Validation patient macro F1 (%)"
        )
        axis.grid(axis="y")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=4)
    save(figure, FIGURES / "regularization_validation.png")


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    class_examples()
    geometric_baselines()
    context_comparison()
    regularization_comparison()
