"""Manually run attribution or reviewed paired occlusion on frozen models."""

from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from scripts.evaluate_independent_test import _digest, _load_frozen, _metrics
from src.data.pipeline import PreprocessingPipeline
from src.data.splits import read_verified_partitions
from src.evaluation.aggregation import SlicePrediction, aggregate_patients, validate_slice_predictions
from src.evaluation.attribution import SliceAttribution, attribution_metrics, summarize_attribution
from src.evaluation.metrics import CLASS_ORDER
from src.evaluation.phase7 import CONDITIONS, grad_cam, matched_control, paired_condition_intervals, zero_occlusion
from src.training.reproducibility import configure_determinism
from src.training.runner import _FROZEN_PREPROCESSING_SHA256

CHECKPOINT_SHA256 = "31464a83c43f6bca3f8475aab401c8af44e5e5de067939d254f689edf6d0fb6c"
RECOVERED_SHA256 = "fa04d65b620b1023110c23a6ac459d0c8bfda0393e410789553b7eb652d8ccf4"
FROZEN_WEIGHTS = {
    "A1": "8e73fe1258678ea1d74ae5607b55649cc0bcdd2d3bd66a7e9f730e309339841e",
    "A2": "89f86559adb1e758ec6afec27f4509bb98cd174c5df85b311b0c891e183d7f64",
    "B1": "e0c7450f6481b44d21e0dd315de3fa318bfd0e8465630e7d3422583e8e896861",
    "B2": "07974d37af0cd0fd890a1ee965fcf368a4e8924faa618af6df7c2650fef53d57",
}
PROPOSED_OCCLUSION = "normalized_zero_with_nearest_exact_foreground_translation_v1"
_ANALYSES = {"attribution": "native_ground_truth_grad_cam_v1", "occlusion": PROPOSED_OCCLUSION}


def load_phase7_models(project, checkpoints):
    """Verify the original export or the package recovered from four version-16 snapshots."""
    archive_sha = _digest(checkpoints)
    if archive_sha not in (CHECKPOINT_SHA256, RECOVERED_SHA256):
        raise ValueError("Unrecognized Phase 6 checkpoint archive SHA-256.")
    if _digest(project / "configs/preprocessing.json") != _FROZEN_PREPROCESSING_SHA256:
        raise ValueError("Preprocessing does not match the reviewed frozen configuration.")
    with TemporaryDirectory(prefix="phase7-checkpoints-") as staging:
        models, freeze, evaluation = _load_frozen(project.resolve(), checkpoints, archive_sha, Path(staging))
    weights = {name: entry["selected_sha256"] for name, entry in freeze["models"].items()}
    if weights != FROZEN_WEIGHTS:
        raise ValueError("Checkpoint identities differ from the saved independent evaluation.")
    for _, model, _ in models.values():
        model.requires_grad_(False)
    return models, evaluation, archive_sha


def _gate(analysis, subset, approval, development_report, development_sha, *, archive_sha):
    if analysis not in _ANALYSES or subset not in ("development", "test"):
        raise ValueError("Choose attribution/occlusion and development/test.")
    if not isinstance(approval, str) or not approval.strip():
        raise PermissionError("Record the explicit Phase 7 approval for this analysis and cohort.")
    if subset == "test":
        if development_report is None or not development_sha:
            raise PermissionError("Held-out access requires the approved development report and its digest.")
        payload = development_report.read_bytes()
        if hashlib.sha256(payload).hexdigest() != development_sha:
            raise ValueError("Development report digest differs from the reviewed copy.")
        report = json.loads(payload)
        if any(report.get(key) != value for key, value in {
            "analysis": analysis, "subset": "development", "protocol": _ANALYSES[analysis],
            "archive_sha256": archive_sha, "checkpoint_weights": FROZEN_WEIGHTS,
            "implementation_sha256": _implementation_digest(),
            "expected_slices": 2445, "expected_patients": 186,
        }.items()):
            raise ValueError("Held-out evaluation requires a completed, same-protocol development analysis.")
        if not report.get("approval", "").strip() or report["approval"].strip() == approval.strip():
            raise PermissionError("Record separate development and held-out approvals.")
        results = report.get("results", {})
        models = results.get("models", {})
        if analysis == "attribution":
            complete = set(models) == set(FROZEN_WEIGHTS) and all(
                len(model.get("slices", [])) == 2445 for model in models.values()
            )
        else:
            eligible = len(results.get("eligible_masks", []))
            complete = (set(models) == {"A1", "A2"} and eligible > 0
                        and eligible + len(results.get("excluded", [])) == 2445
                        and all(set(model.get("conditions", {})) == set(CONDITIONS)
                                and all(len(condition.get("slice_predictions", [])) == eligible
                                        for condition in model["conditions"].values())
                                for model in models.values()))
        if not complete:
            raise ValueError("Development evidence is incomplete for this analysis.")


def _implementation_digest():
    module = Path(__file__).resolve().parents[1] / "src/evaluation/phase7.py"
    return hashlib.sha256(Path(__file__).read_bytes() + module.read_bytes()).hexdigest()


def _prediction(record, label, values, model):
    return SlicePrediction(record.sample_id, record.patient_id, label, int(values.argmax()),
                           tuple(map(float, values)), model, record.split, record.fold)


def _grid(dataset, index, whole_sample):
    """Return native-space model footprint and tumor pixels aligned to model input."""
    sample = dataset[index]
    mask = whole_sample.metadata.tumor_mask
    crop = sample.metadata.crop
    region = crop.expanded_box.slices if crop else np.s_[:, :]
    if sample.image.shape[1:] != mask[region].shape:
        raise ValueError("Native ROI and mask coordinates disagree.")
    if crop and not np.array_equal(sample.metadata.tumor_mask, mask[region]):
        raise ValueError("ROI annotation differs from the corresponding uncropped mask.")
    return sample, region


def _whole_with_mask(whole, index):
    sample = whole[index]
    raw = whole.load_raw(index, include_mask=True)
    mask = raw.mask
    if mask is None or mask.shape != sample.image.shape[1:] or not mask.any():
        raise ValueError("Expected a nonempty expert mask aligned to the verified whole MRI.")
    return replace(sample, metadata=replace(sample.metadata, tumor_mask=mask))


def _rank(record):
    return hashlib.sha256(f"phase7-example-v1:{record.sample_id}".encode()).hexdigest()


def _attribution_summary(rows, records, model):
    summaries = {}
    for key, summary in summarize_attribution(rows, records, model=model).items():
        report = asdict(summary)
        report["mean_outside_tar"] = None if summary.mean_tar is None else 1 - summary.mean_tar
        summaries[key] = report
    return summaries


def _attribution(models, pipeline, subset, output):
    whole = pipeline.dataset(subset)
    views = {name: pipeline.dataset(subset, input_kind=run.input_kind, margin_percent=run.margin_percent)
             for name, (run, _, _) in models.items()}
    for dataset in views.values():
        if dataset.records != whole.records:
            raise ValueError("Whole-MRI and ROI views do not share the accepted ordered records.")
    predictions = {name: [] for name in models}
    observations = {name: [] for name in models}
    examples = {}
    for index, record in enumerate(whole.records):
        original = _whole_with_mask(whole, index)
        for name, (_, model, _) in models.items():
            dataset = views[name]
            if dataset.margin_percent is None:
                sample, region = original, np.s_[:, :]
            else:
                sample, region = _grid(dataset, index, original)
            image = torch.from_numpy(sample.image[None]).to(next(model.parameters()).device)
            values, maps = grad_cam(model, image, sample.label)
            row = _prediction(record, sample.label, values, name)
            predictions[name].append(row)
            tumor = original.metadata.tumor_mask[region]
            result = attribution_metrics(maps[sample.label], tumor, np.ones_like(tumor))
            correct = row.true_class == row.predicted_class
            obs = SliceAttribution(record.sample_id, record.patient_id, name, correct, result)
            observations[name].append(obs)
            key = name, record.tumor_class, correct
            candidate = _rank(record), index
            if result.issue is None and (key not in examples or candidate < examples[key]):
                examples[key] = candidate

    summaries = {}
    for name in models:
        rows = observations[name]
        summaries[name] = {
            "overall": _attribution_summary(rows, whole.records, name),
            "by_class": {},
            "slices": [
                {**asdict(obs), "true_class": pred.true_class, "predicted_class": pred.predicted_class,
                 "probabilities": pred.probabilities,
                 "outside_tar": None if obs.result.tar is None else 1 - obs.result.tar}
                for obs, pred in zip(rows, predictions[name], strict=True)
            ],
        }
        for label in CLASS_ORDER:
            records, selected = zip(*[(r, obs) for r, obs in zip(whole.records, rows, strict=True)
                                     if r.tumor_class == label])
            summaries[name]["by_class"][label] = _attribution_summary(selected, records, name)

    for index in sorted({value[1] for value in examples.values()}):
        _attribution_panel(index, whole, views, models, output)
    return {
        "models": summaries,
        "example_selection": [
            {"model": key[0], "class": key[1], "correct": key[2],
             "sample": whole.records[value[1]].sample_id, "figure": f"attribution-{value[1]:04d}.png"}
            for key, value in sorted(examples.items())
        ],
        "figure_note": "One hash-ranked valid slice per model/class/correctness stratum where available. "
                       "The union is shown across all four models."
    }


def _panel_image(axis, image, title):
    axis.imshow(image, cmap="gray")
    axis.set(title=title, xticks=[], yticks=[])


def _attribution_panel(index, whole, views, models, output):
    import matplotlib.pyplot as plt

    original = _whole_with_mask(whole, index)
    mask = original.metadata.tumor_mask
    fig, axes = plt.subplots(4, 5, figsize=(13, 10), layout="constrained")
    for row, (name, (_, model, _)) in zip(axes, models.items(), strict=True):
        sample, region = _grid(views[name], index, original) if name.startswith("B") else (original, np.s_[:, :])
        image = torch.from_numpy(sample.image[None]).to(next(model.parameters()).device)
        values, maps = grad_cam(model, image, sample.label, explain_prediction=True)
        predicted = int(values.argmax())
        _panel_image(row[0], original.image[0], name + " · original MRI")
        _panel_image(row[1], mask, "Expert mask")
        _panel_image(row[2], original.image[0], f"True class · {CLASS_ORDER[sample.label]}")
        _panel_image(row[3], original.image[0], f"Prediction · {CLASS_ORDER[predicted]}\n{values[predicted]:.1%}")
        row[4].set(title="True-class heatmap", xticks=[], yticks=[])
        row[4].set_facecolor("#edf2f4")
        for axis in (row[2], row[3]):
            axis.contour(mask, levels=[0.5], colors=["#53e1d3"], linewidths=0.8)
        for axis, label in ((row[2], sample.label), (row[3], predicted), (row[4], sample.label)):
            native = maps[label]
            result = attribution_metrics(native, mask[region], np.ones_like(mask[region]))
            if result.issue is not None:
                axis.set_xlabel(result.issue)
                continue
            heat = np.full(mask.shape, np.nan)
            heat[region] = native / native.max()
            axis.imshow(heat, cmap="inferno", alpha=1 if axis is row[4] else 0.55, vmin=0, vmax=1)
    fig.savefig(output / f"attribution-{index:04d}.png", dpi=180)
    plt.close(fig)


def _occlusion(models, pipeline, subset, evaluation, output):
    whole = pipeline.dataset(subset)
    models = {name: models[name][1] for name in ("A1", "A2")}
    predictions = {name: {condition: [] for condition in CONDITIONS} for name in models}
    excluded, records, eligible_masks, illustrations = [], [], [], {}
    for index, record in enumerate(whole.records):
        sample = _whole_with_mask(whole, index)
        tumor = sample.metadata.tumor_mask
        control = matched_control(tumor, sample.metadata.foreground)
        if control is None:
            excluded.append({"sample": record.sample_id, "patient": record.patient_id,
                             "class": record.tumor_class, "reason": "no_exact_foreground_translation"})
            continue
        images = zero_occlusion(sample.image, tumor, control)
        records.append(record)
        eligible_masks.append({
            "sample": record.sample_id, "patient": record.patient_id, "class": record.tumor_class,
            "mask_area_pixels": int(tumor.sum()),
            "changed_tumor_pixels": int(np.count_nonzero(sample.image[0][tumor])),
            "changed_control_pixels": int(np.count_nonzero(sample.image[0][control])),
            "translation_row_column": (np.argwhere(control)[0] - np.argwhere(tumor)[0]).tolist(),
        })
        illustrations[record.tumor_class] = min(
            illustrations.get(record.tumor_class, ("z", -1)), (_rank(record), index),
        )
        with torch.inference_mode():
            for name, model in models.items():
                logits = model(torch.from_numpy(images).to(next(model.parameters()).device))
                if logits.shape != (len(CONDITIONS), len(CLASS_ORDER)) or not torch.isfinite(logits).all():
                    raise ValueError("Nonfinite or malformed logits in a paired occlusion batch.")
                for condition, values in zip(CONDITIONS, logits.softmax(dim=1).cpu().numpy(), strict=True):
                    predictions[name][condition].append(_prediction(record, sample.label, values, name))

    summaries = {}
    if records:
        for name, conditions in predictions.items():
            patient_rows = {}
            metrics = {}
            for condition, candidates in conditions.items():
                slices = validate_slice_predictions(candidates, records, model=name, config=evaluation)
                patients = aggregate_patients(slices, records, model=name, config=evaluation)
                patient_rows[condition] = {
                    p.patient_id: (p.true_class, p.predicted_class, p.probabilities[p.true_class])
                    for p in patients
                }
                metrics[condition] = {
                    "slice": _metrics(slices), "patient": _metrics(patients),
                    "mean_true_class_probability": float(np.mean([
                        p.probabilities[p.true_class] for p in patients
                    ])),
                    "slice_predictions": [asdict(p) for p in slices],
                    "patient_predictions": [asdict(p) for p in patients],
                }

            changes = {}
            for first, second in ((1, 0), (2, 0), (1, 2)):
                a, b = CONDITIONS[first], CONDITIONS[second]
                pairs = [(pa, pb) for pa, pb in zip(metrics[a]["patient_predictions"],
                                                   metrics[b]["patient_predictions"], strict=True)]
                probability_by_class = {}
                for index, label in enumerate(CLASS_ORDER):
                    values = [x["probabilities"][index] - y["probabilities"][index]
                              for x, y in pairs if x["true_class"] == index]
                    probability_by_class[label] = {
                        "patients": len(values),
                        "mean_true_class_probability_change": float(np.mean(values)) if values else None,
                    }
                reference_correct = sum(y["predicted_class"] == y["true_class"] for x, y in pairs)
                stayed_correct = sum(x["predicted_class"] == y["true_class"] == y["predicted_class"]
                                     for x, y in pairs)
                changes[f"{a} - {b}"] = {
                    "reference_correct": reference_correct,
                    "stayed_correct": stayed_correct,
                    "correct_retention": stayed_correct / reference_correct if reference_correct else None,
                    "slice_label_changes": sum(
                        x.predicted_class != y.predicted_class for x, y in
                        zip(conditions[a], conditions[b], strict=True)
                    ),
                    "patient_label_changes": sum(x["predicted_class"] != y["predicted_class"] for x, y in pairs),
                    "became_incorrect": sum(y["predicted_class"] == y["true_class"] != x["predicted_class"]
                                           for x, y in pairs),
                    "became_correct": sum(x["predicted_class"] == x["true_class"] != y["predicted_class"]
                                         for x, y in pairs),
                    "by_class": probability_by_class,
                }
            intervals = paired_condition_intervals(patient_rows, evaluation.bootstrap)
            summaries[name] = {"conditions": metrics, "paired_patient_intervals": intervals, "changes": changes}
            _occlusion_summary_plot(name, metrics, intervals, output)
            _patient_changes_plot(name, patient_rows, output)

    _occlusion_examples(whole, illustrations, output)
    return {
        "models": summaries, "excluded": excluded, "eligible_masks": eligible_masks,
        "coverage": {
            label: {
                "expected_slices": sum(r.tumor_class == label for r in whole.records),
                "eligible_slices": sum(r.tumor_class == label for r in records),
                "expected_patients": len({r.patient_id for r in whole.records if r.tumor_class == label}),
                "eligible_patients": len({r.patient_id for r in records if r.tumor_class == label}),
            } for label in CLASS_ORDER
        },
        "example_selection": {label: whole.records[value[1]].sample_id for label, value in illustrations.items()},
    }


def _occlusion_examples(whole, illustrations, output):
    if not illustrations:
        return
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(illustrations), 3, squeeze=False, figsize=(9, 3 * len(illustrations)),
                             layout="constrained")
    for row, (label, (_, index)) in zip(axes, sorted(illustrations.items()), strict=True):
        sample = _whole_with_mask(whole, index)
        tumor = sample.metadata.tumor_mask
        control = matched_control(tumor, sample.metadata.foreground)
        images = zero_occlusion(sample.image, tumor, control)
        for axis, title, image in zip(row, CONDITIONS, images, strict=True):
            axis.imshow(image[0], cmap="gray", vmin=images[0].min(), vmax=images[0].max())
            axis.set(title=f"{label} · {title.replace('_', ' ')}", xticks=[], yticks=[])
    fig.savefig(output / "occlusion-examples.png", dpi=180)
    plt.close(fig)


def _occlusion_summary_plot(model, metrics, intervals, output):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 3, figsize=(13, 9), layout="constrained")
    for axis, condition in zip(axes[0], CONDITIONS, strict=True):
        counts = metrics[condition]["patient"]["confusion_counts"]
        axis.imshow(counts, cmap="GnBu")
        for i in range(len(CLASS_ORDER)):
            for j in range(len(CLASS_ORDER)):
                axis.text(j, i, counts[i][j], ha="center", va="center")
        axis.set(title=condition.replace("_", " "), xlabel="Predicted", ylabel="True",
                 xticks=range(3), yticks=range(3), xticklabels=CLASS_ORDER, yticklabels=CLASS_ORDER)
        axis.tick_params(axis="x", labelrotation=25)
    for axis, key, title in zip(axes[1], ("accuracy", "macro_f1", "mean_true_class_probability"),
                                ("Patient accuracy", "Patient Macro F1", "True-class probability"), strict=True):
        values = [metrics[c].get(key, metrics[c]["patient"].get(key)) for c in CONDITIONS]
        axis.bar(range(3), values, color=["#183a50", "#008984", "#5e7d94"])
        axis.set(title=title, ylim=(0, 1), xticks=range(3),
                 xticklabels=["Original", "Tumor", "Control"])
    for axis, key, title in zip(axes[2], ("accuracy", "macro_f1", "mean_true_class_probability"),
                                ("Patient accuracy", "Patient Macro F1", "True-class probability"), strict=True):
        axis.set_title(title + " · paired difference")
        if "issue" in intervals:
            axis.text(.5, .5, intervals["issue"], transform=axis.transAxes, ha="center")
            continue
        for i, (contrast, data) in enumerate(intervals.items()):
            row = data[key]
            axis.hlines(i, row["lower"], row["upper"], color="#008984")
            axis.scatter(row["observed"], i, color="#183a50")
        axis.axvline(0, color="#989898", linestyle="--")
        axis.set_yticks(range(len(intervals)), [label.replace("_", " ") for label in intervals])
    fig.savefig(output / f"occlusion-{model}.pdf")
    plt.close(fig)



def _patient_changes_plot(model, patients, output):
    import matplotlib.pyplot as plt

    fig, (axis, transitions) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    original, tumor, control = (patients[condition] for condition in CONDITIONS)
    colors = ("#183a50", "#008984", "#9d613c")
    for label, (name, color) in enumerate(zip(CLASS_ORDER, colors, strict=True)):
        ids = [pid for pid, row in original.items() if row[0] == label]
        x = [original[pid][2] - control[pid][2] for pid in ids]
        y = [original[pid][2] - tumor[pid][2] for pid in ids]
        axis.scatter(x, y, color=color, alpha=0.55, label=f"{name} (n={len(ids)})")
        if ids:
            axis.scatter(np.mean(x), np.mean(y), marker="D", s=70, color=color, edgecolors="white")
    axis.axline((0, 0), slope=1, color="#808080", linestyle="--")
    axis.set(title=f"{model} · paired change in true-class probability",
             xlabel="Drop after matched control", ylabel="Drop after tumor occlusion")
    axis.legend(frameon=False)

    states = ("Stayed correct", "Became incorrect", "Became correct", "Stayed incorrect")
    offsets = np.arange(len(states))
    for column, (condition, name, color) in enumerate(
        ((tumor, "Tumor occlusion", "#008984"), (control, "Matched control", "#5e7d94"))
    ):
        counts = {state: 0 for state in ((True, True), (True, False), (False, True), (False, False))}
        for pid, row in original.items():
            counts[row[0] == row[1], row[0] == condition[pid][1]] += 1
        bars = transitions.barh(offsets + (column - .5) * .34, counts.values(), height=.32,
                                color=color, label=name)
        transitions.bar_label(bars, padding=2, fontsize=8)
    transitions.set(title="Patient correctness transitions", xlabel="Patients",
                    yticks=offsets, yticklabels=states, xlim=(0, max(1, len(original) * 1.15)))
    transitions.invert_yaxis()
    transitions.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.18))
    fig.savefig(output / f"patient-changes-{model}.pdf")
    plt.close(fig)


def evaluate_phase7(project, checkpoints, output, *, analysis, subset, approval,
                    development_report=None, development_sha=None, device="cpu"):
    """Read verified resources and write a new result directory for one manual run."""
    project = project.resolve()
    output = output.resolve()
    if output.exists() or output.is_relative_to(project / "Data"):
        raise ValueError("Use a new report directory outside Data.")
    models, evaluation, archive_sha = load_phase7_models(project, checkpoints)
    _gate(analysis, subset, approval, development_report, development_sha, archive_sha=archive_sha)
    scope = "development" if subset == "development" else "full"
    pipeline = PreprocessingPipeline(project, verification_scope=scope)
    records = read_verified_partitions(project, pipeline.integrity).select(subset)
    if any(expected != pipeline.integrity.dataset_content_sha256 for _, _, expected in models.values()):
        raise ValueError("Dataset baseline differs from frozen training provenance.")
    expected = (2445, 186) if subset == "development" else (619, 47)
    if (len(records), len({r.patient_id for r in records})) != expected:
        raise ValueError("Phase 7 cohort differs from the accepted partition.")
    determinism = configure_determinism(next(iter(models.values()))[0].common, device=device)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    for _, model, _ in models.values():
        model.to(device)

    # Keep incomplete results separate and publish the directory only after all comparisons finish.
    with TemporaryDirectory(prefix=".phase7-", dir=output.parent) as temp:
        staging = Path(temp) / "results"
        staging.mkdir()
        if analysis == "attribution":
            result = _attribution(models, pipeline, subset, staging)
        else:
            result = _occlusion(models, pipeline, subset, evaluation, staging)
        report = {
            "analysis": analysis, "subset": subset, "protocol": _ANALYSES[analysis], "approval": approval,
            "archive_sha256": archive_sha, "implementation_sha256": _implementation_digest(),
            "development_report_sha256": development_sha, "evaluation_sha256": evaluation.sha256,
            "dataset_sha256": pipeline.integrity.dataset_content_sha256,
            "checkpoint_weights": FROZEN_WEIGHTS.copy(),
            "runtime": {"device": device, "pytorch": str(torch.__version__), "precision": "FP32",
                        "determinism": asdict(determinism)},
            "expected_slices": len(records), "expected_patients": len({r.patient_id for r in records}),
            "results": result,
        }
        (staging / "phase7-results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        if output.exists():
            raise FileExistsError(output)
        staging.rename(output)
    return report
