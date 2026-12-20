"""Temperature scaling fitted on out-of-fold patient probabilities."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from calibration import normalize_probabilities, fit_temperature, evaluate_split, draw_reliability


def unpack(records):
    patients = [row["patient_id"] for row in records]
    if len(patients) != len(set(patients)):
        raise ValueError("A patient occurs more than once in the prediction set.")
    labels = np.array([row["label"] for row in records])
    probabilities = normalize_probabilities([row["probability"] for row in records])
    return patients, labels, probabilities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/peer_protocol"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    models, exports = {}, []
    for model in ("A1", "B1"):
        fitted = summary["development"].get(f"{model}_seed{args.seed}")
        if fitted is None or not (args.run / "test" / f"{model}_predictions.json").is_file():
            continue
        if not fitted["complete_five_folds"]:
            raise ValueError("Temperature fitting requires all five held-out development folds.")
        dev_ids, dev_labels, dev_probs = unpack(fitted["predictions"])
        temperature, boundary = fit_temperature(dev_probs, dev_labels)
        # Test probabilities belong to a different, full-development fit.
        test_records = json.loads((args.run / "test" / f"{model}_predictions.json").read_text())[
            "predictions"
        ]
        test_ids, test_labels, test_probs = unpack(test_records)
        if len(dev_ids) != 186 or len(test_ids) != 47 or set(dev_ids) & set(test_ids):
            raise ValueError("Calibration patient partitions are incomplete or overlapping.")
        dev, _, _ = evaluate_split(dev_probs, dev_labels, temperature)
        test, original, calibrated = evaluate_split(test_probs, test_labels, temperature)
        models[model] = {
            "temperature": temperature,
            "bound_reached": boundary,
            "validation": dev,
            "test": test,
        }
        for patient, label, before, after in zip(
            test_ids, test_labels, original, calibrated, strict=True
        ):
            exports.append([model, patient, int(label), int(before.argmax()), *before, *after])
    output = args.run / "calibration"
    output.mkdir(parents=True, exist_ok=True)
    result = {
        "protocol": "Fit on 186 five-fold OOF patients; evaluate on 47 independent reconstructed holdout patients; full-development model differs from OOF fits.",
        "manifest_sha256": summary["protocol"]["manifest_sha256"],
        "seed": args.seed,
        "models": models,
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (output / "patient_predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "model",
                "patient_id",
                "label",
                "prediction",
                "original_p0",
                "original_p1",
                "original_p2",
                "calibrated_p0",
                "calibrated_p1",
                "calibrated_p2",
            ]
        )
        writer.writerows(exports)
    if len(models) == 2:
        draw_reliability(output / "reliability.png", {"full": models["A1"], "roi": models["B1"]})
    else:
        import matplotlib.pyplot as plt

        model, result = next(iter(models.items()))
        figure, axis = plt.subplots(figsize=(5.7, 3.4), layout="constrained")
        axis.plot([0, 1], [0, 1], linestyle="--", color="#B0B0B0", label="Ideal")
        for condition, color in (("original", "#183952"), ("calibrated", "#08796E")):
            bins = [row for row in result["test"][condition]["reliability_bins"] if row["patients"]]
            axis.scatter(
                [row["mean_confidence"] for row in bins],
                [row["accuracy"] for row in bins],
                s=[20 + 6 * row["patients"] for row in bins],
                label=condition.capitalize(),
                color=color,
            )
        axis.set(
            xlim=(0, 1),
            ylim=(0, 1),
            xlabel="Mean confidence",
            ylabel="Observed accuracy",
            title=f"{model} patient calibration",
        )
        axis.legend(frameon=False)
        figure.savefig(output / "reliability.png", dpi=300)
        plt.close(figure)
    print("Saved five-fold development-fitted calibration and independent test metrics.")


if __name__ == "__main__":
    main()
