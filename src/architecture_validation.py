"""Manual ROI feasibility assessment of verified development preprocessing views."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from .data.loader import CLASS_NAMES
from .data.roi import EmptyTumorMaskError
from .models import PRACTICAL_MINIMUM, MRIClassifier, build_model, feature_map_shape

if TYPE_CHECKING:
    from .data.dataset import PreprocessedDataset
    from .data.pipeline import PreprocessingPipeline


ASSESSMENT_FOLD = "fold_1"
ASSESSMENT_EPOCH = 0


@dataclass(frozen=True)
class _Geometry:
    sample_id: str
    tumor_class: str
    height: int
    width: int

    @property
    def shape(self) -> tuple[int, int]:
        return self.height, self.width


def _sample_training_indices(dataset: "PreprocessedDataset", seed: int) -> list[int]:
    by_patient = defaultdict(list)
    for index, record in enumerate(dataset.records):
        by_patient[record.patient_id].append(index)
    rng = np.random.default_rng(seed)
    return sorted(int(rng.choice(indices)) for indices in by_patient.values())


def _statistics(values: list[int | float]) -> dict[str, float] | None:
    if not values:
        return None
    percentiles = np.percentile(values, [0, 5, 25, 50, 75, 95, 100])
    return dict(zip(("min", "p05", "p25", "median", "p75", "p95", "max"),
                    map(float, percentiles), strict=True))


def _representative_shapes(geometry: list[_Geometry]) -> tuple[tuple[int, int], ...]:
    if not geometry:
        return ()
    by_area = sorted(geometry, key=lambda row: row.height * row.width)
    smallest = min(geometry, key=lambda row: min(row.shape))
    elongated = max(geometry, key=lambda row: max(row.shape) / min(row.shape))
    return tuple(dict.fromkeys(row.shape for row in (
        smallest, by_area[len(by_area) // 2], by_area[-1], elongated,
    )))


@torch.inference_mode()
def _check_forward(model: MRIClassifier, shape: tuple[int, int]) -> dict:
    captured = []
    handle = model.grad_cam_target.register_forward_hook(
        lambda module, inputs, output: captured.append(tuple(output.shape))
    )
    expected = (1, 128, *feature_map_shape(*shape))
    result = {"native_shape": shape, "feature_map_shape": expected[2:]}
    try:
        logits = model(torch.zeros((1, 1, *shape), dtype=torch.float32, device="cpu"))
    except (RuntimeError, ValueError) as error:
        return {**result, "passed": False, "reason": str(error)}
    finally:
        handle.remove()
    if captured != [expected] or logits.shape != (1, len(CLASS_NAMES)) or not logits.isfinite().all():
        return {**result, "passed": False, "reason": f"Target shapes {captured}, logits shape "
                                                    f"{tuple(logits.shape)}, finite {logits.isfinite().all().item()}."}
    return {**result, "passed": True}


def _summarize(dataset: "PreprocessedDataset", indices: range | list[int],
               models: tuple[MRIClassifier, MRIClassifier]) -> dict:
    geometry = []
    empty_crops = []
    patients = set()
    rotations = []
    for index in indices:
        record = dataset.records[index]
        patients.add(record.patient_id)
        try:
            sample = dataset[index]
        except EmptyTumorMaskError as error:
            empty_crops.append({"sample_id": record.sample_id, "class": record.tumor_class,
                                "reason": str(error)})
            continue
        height, width = sample.image.shape[-2:]
        geometry.append(_Geometry(record.sample_id, record.tumor_class, height, width))
        angle = sample.metadata.augmentation.rotation_degrees
        if angle:
            rotations.append(angle)

    undersized = [row for row in geometry if min(row.shape) < PRACTICAL_MINIMUM]
    class_counts = Counter(row.tumor_class for row in undersized)
    empty_counts = Counter(row["class"] for row in empty_crops)
    feature_shapes = [feature_map_shape(*row.shape) for row in geometry]
    grids = Counter(feature_shapes)
    representatives = _representative_shapes(geometry)
    return {
        "assessed_slices": len(indices),
        "assessed_patients": len(patients),
        "slices_with_geometry": len(geometry),
        "height_px": _statistics([row.height for row in geometry]),
        "width_px": _statistics([row.width for row in geometry]),
        "aspect_ratio_width_over_height": _statistics([row.width / row.height for row in geometry]),
        "feature_map_height_px": _statistics([height for height, _ in feature_shapes]),
        "feature_map_width_px": _statistics([width for _, width in feature_shapes]),
        "feature_map_shapes_and_slice_counts": dict(sorted(grids.items())),
        "nonzero_rotations_among_successful_crops": len(rotations),
        "nonzero_rotation_degrees": _statistics(rotations),
        "below_practical_minimum": len(undersized),
        "below_minimum_by_class": {name: class_counts[name] for name in CLASS_NAMES.values()},
        "below_minimum_slices": [{"sample_id": row.sample_id, "class": row.tumor_class,
                                   "native_shape": row.shape} for row in undersized],
        "empty_crop_count": len(empty_crops),
        "empty_crop_count_by_class": {name: empty_counts[name] for name in CLASS_NAMES.values()},
        "empty_crops": empty_crops,
        "practical_minimum_met_for_all_assessed_slices": bool(geometry) and not (undersized or empty_crops),
        "representative_forward_checks": {
            model.pooling_kind: [_check_forward(model, shape) for shape in representatives]
            for model in models
        },
    }


def assess_development_roi_feasibility(pipeline: "PreprocessingPipeline") -> dict:
    """Assess verified development geometry plus one augmented training slice per patient.

    Requires a pipeline initialized with development verification.
    """
    if pipeline.integrity.scope != "development":
        raise ValueError("ROI feasibility requires a development-verified pipeline.")
    if ASSESSMENT_FOLD not in pipeline.folds:
        raise ValueError(f"Expected the accepted validation-fold identifier {ASSESSMENT_FOLD!r}.")

    views = []
    for margin in pipeline.config.margins:
        development = pipeline.dataset("development", input_kind="roi", margin_percent=margin,
                                       augment=False)
        training = pipeline.dataset("train", fold=ASSESSMENT_FOLD, input_kind="roi",
                                    margin_percent=margin, epoch=ASSESSMENT_EPOCH, augment=True)
        if not development.records or any(record.split != "development" for record in development.records):
            raise ValueError("Feasibility requires a nonempty, exclusively development inventory.")
        expected_training = tuple(row for row in development.records if row.fold != ASSESSMENT_FOLD)
        if not expected_training or training.records != expected_training:
            raise ValueError("Augmentation assessment requires the accepted training complement in manifest order.")
        views.append((margin, development, training))

    # Manual CPU checks use untrained, disposable models and leave the caller's RNG intact.
    with torch.device("cpu"), torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(pipeline.config.global_seed)
        models = (build_model("B1").eval(), build_model("B2").eval())
    return {
        "verification_scope": pipeline.integrity.scope,
        "accepted_folds": pipeline.folds,
        "augmentation_excluded_fold": ASSESSMENT_FOLD,
        "augmentation_epoch": ASSESSMENT_EPOCH,
        "sampling_seed": pipeline.config.global_seed,
        "practical_minimum_px_per_axis": PRACTICAL_MINIMUM,
        "preprocessing_config_sha256": pipeline.config.sha256,
        "margins_percent_per_side": {
            margin: {
                "unaugmented": _summarize(development, range(len(development)), models),
                "sampled_augmentation": _summarize(
                    training, _sample_training_indices(training, pipeline.config.global_seed), models
                ),
            }
            for margin, development, training in views
        },
    }
