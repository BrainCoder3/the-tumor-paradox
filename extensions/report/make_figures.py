"""Render the English report figures from the prepared data and final run."""

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
NAVY = "#183952"
TEAL = "#08796E"
RUST = "#A64730"
SLATE = "#4F6271"
GRID = "#DCE4E9"
CYAN = "#54EDDC"
CLASSES = ("Meningioma", "Glioma", "Pituitary tumor")
VIEWS = (("full", "Whole slice", NAVY), ("roi", "Tumor crop", TEAL))
CASE_ID = "3054"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.6,
        "text.color": NAVY,
        "axes.labelcolor": NAVY,
        "axes.edgecolor": GRID,
        "axes.titlesize": 9.5,
        "axes.titleweight": "semibold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "grid.color": GRID,
        "grid.linewidth": 0.55,
    }
)


def save(figure, path):
    figure.savefig(path, dpi=300, facecolor="white")
    plt.close(figure)


def show_slice(axis, pixels, title, inset=None, mask=None):
    axis.imshow(pixels, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    if mask is not None:
        axis.contour(mask, levels=[0.5], colors=[CYAN], linewidths=0.9)
    axis.set_title(title, pad=5)
    axis.set(xlim=(-0.5, pixels.shape[1] - 0.5), ylim=(pixels.shape[0] - 0.5, -0.5))
    axis.set_axis_off()
    if inset:
        axis.text(0.5, -0.06, inset, transform=axis.transAxes, ha="center", va="top", fontsize=8)


def draw_data_example(path, image, mask, crop):
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.63))
    fig.subplots_adjust(left=0.018, right=0.982, top=0.87, bottom=0.16, wspace=0.055)
    label = f"{100 * mask.mean():.2f}% of full image"
    show_slice(axes[0], image, "Whole MRI slice", "128 × 128 pixels")
    show_slice(axes[1], image, "Tumor annotation", label, mask)
    show_slice(axes[2], crop, "Square tumor crop", "128 × 128 pixels")
    save(fig, path)


def draw_project_roadmap(path):
    fig, axis = plt.subplots(figsize=(6.5, 2.85))
    axis.set(xlim=(0, 1), ylim=(0, 1))
    axis.axis("off")
    steps = (
        (0.17, 0.75, "Inventory", "Read 3,064 MRI slices\nCheck images and masks"),
        (0.50, 0.75, "Patient split", "163 train, 35 validation,\n35 test patients"),
        (0.83, 0.75, "Paired inputs", "Whole MRI and\nexpert-guided crop"),
        (0.83, 0.27, "Training", "Fit matched CNNs\nSelect on validation"),
        (0.50, 0.27, "Held-out test", "Average probabilities\nby patient"),
        (0.17, 0.27, "Spatial analysis", "Grad-CAM and\ncontrolled occlusion"),
    )
    for number, (x, y, heading, detail) in enumerate(steps):
        color = NAVY if number < 3 else TEAL
        patch = FancyBboxPatch(
            (x - 0.138, y - 0.150),
            0.276,
            0.30,
            boxstyle="round,pad=.008,rounding_size=.022",
            facecolor="#F5F8F9",
            edgecolor=color,
            linewidth=0.85,
        )
        axis.add_patch(patch)
        axis.text(
            x, y + 0.064, heading, ha="center", va="center", fontweight="semibold", color=color
        )
        axis.text(x, y - 0.048, detail, ha="center", va="center", color=SLATE)
        if number:
            previous_x, previous_y, _, _ = steps[number - 1]
            dx, dy = np.sign(x - previous_x), np.sign(y - previous_y)
            axis.annotate(
                "",
                xy=(x - 0.147 * dx, y - 0.157 * dy),
                xytext=(previous_x + 0.147 * dx, previous_y + 0.157 * dy),
                arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1},
            )
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.02, top=0.98)
    save(fig, path)


def draw_dataset_profile(path, summary):
    labels = ("Méningiome", "Gliome", "Tumeur hypophysaire")
    figure, axes = plt.subplots(1, 2, figsize=(6.5, 2.6), layout="constrained")
    for ax, field, title, color in zip(
        axes, ("slices", "patients"), ("MRI slices", "Unique patients"), (NAVY, TEAL)
    ):
        values = [
            sum(split[label][field] for split in summary["splits"].values()) for label in labels
        ]
        positions = range(len(values))
        bars = ax.barh(positions, values, color=color, height=0.50)
        ax.set(
            title=title, yticks=list(positions), yticklabels=CLASSES, xlim=(0, 1.24 * max(values))
        )
        ax.invert_yaxis()
        ax.bar_label(bars, labels=[f"{n:,}" for n in values], padding=4, fontsize=8)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax.set_axisbelow(True)
        ax.grid(axis="x")
        ax.tick_params(axis="y", length=0)
    save(figure, path)


def draw_learning_curves(path, metrics):
    fig, (loss_ax, f1_ax) = plt.subplots(1, 2, figsize=(6.5, 2.85), layout="constrained")
    for variant, name, color in VIEWS:
        checkpoint = metrics["checkpoints"][variant]
        history = checkpoint["history"]
        epochs = [row["epoch"] for row in history]
        f1 = [row["val_macro_f1"] for row in history]
        loss_ax.plot(
            epochs, [row["train_loss"] for row in history], color=color, lw=1.55, label=name
        )
        f1_ax.plot(epochs, f1, color=color, lw=1.55, marker=".", ms=4)
        chosen_epoch = checkpoint["best_epoch"]
        chosen_f1 = checkpoint["best_val_macro_f1"]
        f1_ax.vlines(chosen_epoch, 0, chosen_f1, color=color, ls=(0, (2, 3)), lw=0.8, alpha=0.55)
        f1_ax.scatter(
            chosen_epoch, chosen_f1, s=34, color=color, edgecolor="white", linewidth=0.8, zorder=3
        )
        xytext, align = ((7, 11), "left") if variant == "full" else ((-6, 5), "right")
        f1_ax.annotate(
            f"Epoch {chosen_epoch}",
            (chosen_epoch, chosen_f1),
            xytext=xytext,
            textcoords="offset points",
            ha=align,
            color=color,
            fontsize=8,
        )
    for axis in (loss_ax, f1_ax):
        axis.set(xlabel="Epoch", xlim=(0.6, metrics["epochs"] + 0.35), xticks=(1, 4, 8, 12, 16))
        axis.grid(axis="y")
        axis.set_axisbelow(True)
    loss_ax.set(title="Training loss", ylabel="Mean cross-entropy", ylim=(0, None))
    f1_ax.set(title="Validation performance", ylabel="Patient-level macro F1", ylim=(0, 1.09))
    fig.legend(*loss_ax.get_legend_handles_labels(), loc="outside upper center", ncol=2)
    save(fig, path)


def draw_confusion_matrices(path, metrics):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.04), layout="constrained")
    tables = [np.array(metrics["test"][variant]["confusion_matrix"]) for variant, _, _ in VIEWS]
    ramp = LinearSegmentedColormap.from_list("count", ("#F4F8FA", "#BED6DF", "#40778F", NAVY))
    maximum = max(table.max() for table in tables)
    labels = ("Meningioma", "Glioma", "Pituitary\ntumor")
    for axis, table, (_, label, _) in zip(axes, tables, VIEWS):
        axis.imshow(table, cmap=ramp, vmin=0, vmax=maximum, interpolation="nearest")
        axis.set_title(f"{label}  ·  {table.trace()}/{table.sum()} correct", pad=8)
        axis.set(xticks=range(3), yticks=range(3), xticklabels=labels, yticklabels=labels)
        axis.tick_params(length=0, pad=4)
        for spine in axis.spines.values():
            spine.set_visible(False)
        for (row, column), count in np.ndenumerate(table):
            axis.text(
                column,
                row,
                str(count),
                ha="center",
                va="center",
                fontsize=12,
                weight="semibold",
                color="white"
                if count >= 0.55 * maximum
                else (RUST if count and row != column else NAVY),
            )
    axes[0].set_ylabel("Annotated class", labelpad=7)
    fig.supxlabel("Predicted class", size=9)
    save(fig, path)


def draw_attribution(path, summary):
    fig, (cam_ax, drop_ax) = plt.subplots(
        1, 2, figsize=(6.5, 3.2), layout="constrained", gridspec_kw={"width_ratios": (1.17, 1)}
    )
    groups = [summary["by_prediction"][correctness] for correctness in ("correct", "incorrect")]
    cam_series = (
        ("cam_mass_in_mask", "Tumor mass", TEAL),
        ("uniform_mass_in_mask", "Mask area", "#A9BCC8"),
        ("cam_mass_in_controls", "Control mass", RUST),
    )
    positions = np.arange(len(groups))
    for offset, (key, label, color) in zip((-0.23, 0, 0.23), cam_series):
        values = [100 * group["patient_weighted_means"][key] for group in groups]
        bars = cam_ax.bar(positions + offset, values, width=0.2, color=color, label=label, zorder=2)
        cam_ax.bar_label(
            bars, [f"{value:.2f}" for value in values], padding=2, fontsize=7.1, color=NAVY
        )
    cam_ax.set(
        title="Grad-CAM overlap",
        ylabel="Activation or image area (%)",
        ylim=(0, 3.05),
        xticks=positions,
        xticklabels=tuple(
            f"{name}\n({group['slices']} slices)"
            for name, group in zip(("Correct", "Incorrect"), groups)
        ),
    )
    cam_ax.grid(axis="y")
    cam_ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.19),
        ncol=3,
        handlelength=1.0,
        columnspacing=0.7,
        borderaxespad=0,
        fontsize=7,
    )

    means = summary["overall"]["patient_weighted_means"]
    tumor = 100 * means["paired_tumor_probability_drop"]
    control = 100 * means["control_probability_drop"]
    contrast = 100 * means["paired_drop_advantage"]
    low, high = (
        np.array(summary["overall"]["patient_bootstrap_95_ci"]["paired_drop_advantage"]) * 100
    )
    drop_ax.axvline(0, color=SLATE, linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)
    drop_ax.scatter([tumor, control], [2, 1], s=28, color=[TEAL, RUST], zorder=3)
    drop_ax.errorbar(
        contrast,
        0,
        xerr=[[contrast - low], [high - contrast]],
        fmt="o",
        color=NAVY,
        lw=1.1,
        capsize=3,
        markersize=4,
        zorder=3,
    )
    for x, y, label in (
        (tumor, 2, f"{tumor:+.2f}"),
        (control, 1, f"{control:+.2f}"),
        (contrast, 0, f"{contrast:+.2f} [{low:+.2f}, {high:+.2f}]"),
    ):
        drop_ax.annotate(
            label, (x, y), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=7.4
        )
    drop_ax.set(
        title="Matched occlusion",
        xlabel="Drop in annotated-class probability\n(percentage points)",
        yticks=(0, 1, 2),
        yticklabels=("Difference\n(95% CI)", "Control", "Tumor"),
        xlim=(-0.67, 2.98),
        ylim=(-0.45, 2.55),
    )
    drop_ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    drop_ax.grid(axis="x")
    drop_ax.set_axisbelow(True)
    save(fig, path)


def draw_case(path, run, image, mask, index, archived, seed):
    import torch

    sys.path.insert(0, str(ROOT))
    from explain import control_masks, grad_cam
    from train import CNN

    torch.set_num_threads(2)
    model = CNN()
    model.load_state_dict(torch.load(run / "full.pt", map_location="cpu", weights_only=True))
    model.eval()
    input_tensor = torch.from_numpy(image[None, None])
    probabilities, maps, _ = grad_cam(model, input_tensor)
    heatmap = maps[0]
    prediction = int(probabilities[0].argmax().item())
    label = int(archived["label"])
    original_probability = float(probabilities[0, label])

    controls = control_masks(image, mask, np.random.default_rng([seed, index]))
    occluded = np.stack([np.where(region, np.float32(0), image) for region in [mask, *controls]])
    with torch.inference_mode():
        probabilities_after = (
            model(torch.from_numpy(occluded[:, None])).softmax(dim=1)[:, label].numpy()
        )
    cam_mass = float(heatmap[mask].sum(dtype=np.float64) / heatmap.sum(dtype=np.float64))
    np.testing.assert_allclose(
        [
            original_probability,
            cam_mass,
            original_probability - probabilities_after[0],
            original_probability - probabilities_after[1:].mean(),
        ],
        [
            float(archived[key])
            for key in (
                "true_probability",
                "cam_mass_in_mask",
                "tumor_probability_drop",
                "control_probability_drop",
            )
        ],
        atol=2e-6,
    )
    if prediction != int(archived["prediction"]) or len(controls) != int(archived["control_count"]):
        raise ValueError(
            "Regenerated prediction or control count differs from the archived explanation."
        )

    fig, axes = plt.subplots(1, 4, figsize=(6.5, 2.14), layout="constrained")
    show_slice(
        axes[0],
        image,
        "Original MRI",
        f"{CLASSES[prediction]} score {100 * original_probability:.1f}%",
        mask,
    )
    show_slice(axes[1], image, "Grad-CAM", f"{100 * cam_mass:.2f}% in mask", mask)
    display = heatmap / heatmap.max()
    axes[1].imshow(display, cmap="magma", vmin=0, vmax=1, alpha=0.72 * display)
    peak_row, peak_column = np.unravel_index(heatmap.argmax(), heatmap.shape)
    axes[1].plot(peak_column, peak_row, marker="+", ms=7, mew=1, color="white", ls="none")
    show_slice(
        axes[2],
        occluded[0],
        "Tumor occluded",
        f"{CLASSES[label]} score {100 * probabilities_after[0]:.1f}%",
    )
    show_slice(
        axes[3],
        occluded[1],
        "Control occluded",
        f"{CLASSES[label]} score {100 * probabilities_after[1]:.1f}%",
    )
    save(fig, path)
    print(
        f"Slice {CASE_ID}: original {original_probability:.6f}, tumor occlusion {probabilities_after[0]:.6f}, "
        f"first control {probabilities_after[1]:.6f}, mean of all controls {probabilities_after[1:].mean():.6f}."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=ROOT / "data/prepared")
    parser.add_argument("--run", type=Path, default=ROOT / "runs/final")
    parser.add_argument("--output", type=Path, default=ROOT / "report/figures")
    args = parser.parse_args()

    prepared, run, output = args.prepared, args.run, args.output
    manifest = prepared / "manifest.csv"
    if manifest.read_bytes() != (run / "manifest.csv").read_bytes():
        raise ValueError("The prepared and recorded run manifests differ.")
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        (row,) = [
            record
            for record in csv.DictReader(stream)
            if record["slice_id"] == CASE_ID and record["split"] == "test"
        ]
    index = int(row["index"])
    image = np.load(prepared / "full.npy", mmap_mode="r")[index].astype(np.float32) / 255
    mask = np.load(prepared / "masks.npy", mmap_mode="r")[index].astype(bool)
    crop = np.load(prepared / "roi.npy", mmap_mode="r")[index].astype(np.float32) / 255
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    explanations = run / "explanations"
    summary = json.loads((explanations / "summary.json").read_text(encoding="utf-8"))
    with (explanations / "slice_metrics.csv").open(encoding="utf-8", newline="") as stream:
        (archived,) = [record for record in csv.DictReader(stream) if record["slice_id"] == CASE_ID]

    output.mkdir(parents=True, exist_ok=True)
    draw_project_roadmap(output / "project_roadmap.png")
    dataset_summary = json.loads((prepared / "dataset_summary.json").read_text(encoding="utf-8"))
    draw_dataset_profile(output / "dataset_profile.png", dataset_summary)
    draw_data_example(output / "data_example.png", image, mask, crop)
    draw_learning_curves(output / "learning_curves.png", metrics)
    draw_confusion_matrices(output / "confusion_matrices.png", metrics)
    draw_attribution(output / "attribution_summary.png", summary)
    draw_case(
        output / "case_3054.png", run, image, mask, index, archived, summary["method"]["seed"]
    )


if __name__ == "__main__":
    main()
