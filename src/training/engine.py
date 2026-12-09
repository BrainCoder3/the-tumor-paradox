"""One development-only epoch at a time for the approved native-shape models."""

import resource
import sys
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import chain
from math import isfinite
from time import perf_counter
from typing import Literal, Protocol

import torch
from torch import Tensor, nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from dataset_integrity import DEVELOPMENT_SCOPES

from ..data.augmentation import AugmentationParameters
from ..data.batching import MicroBatch, backward_accumulation_window, collate_native, slice_loss
from ..data.dataset import ProcessedSample
from ..data.roi import Box
from ..data.splits import SliceRecord, Subset
from ..evaluation.aggregation import PatientPrediction, SlicePrediction, aggregate_patients
from ..evaluation.config import EvaluationConfig
from ..evaluation.metrics import CLASS_ORDER, ClassificationMetrics, classification_metrics
from ..models import MRIClassifier
from .config import ResolvedRunConfig
from .reproducibility import augmentation_seed, build_loader_generator, training_order


class _Verification(Protocol):
    @property
    def scope(self) -> str: ...


class _PreprocessingSettings(Protocol):
    @property
    def global_seed(self) -> int: ...


class _SliceView(Protocol):
    @property
    def records(self) -> tuple[SliceRecord, ...]: ...

    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> ProcessedSample: ...


class EpochSource(Protocol):
    """An existing verified preprocessing session or an in-memory fixture."""

    @property
    def integrity(self) -> _Verification: ...

    @property
    def config(self) -> _PreprocessingSettings: ...

    def dataset(
        self, subset: Subset, *, fold: str | None, input_kind: Literal["whole", "roi"], margin_percent: int | None,
        epoch: int | None, augment: bool,
    ) -> _SliceView: ...


@dataclass(frozen=True)
class PreparedEpoch:
    run: ResolvedRunConfig
    epoch_index: int
    validation: bool
    ordered_records: tuple[SliceRecord, ...]
    batches: Iterable[Sequence[MicroBatch]]

    @property
    def epoch_number(self) -> int:
        return self.epoch_index + 1


@dataclass(frozen=True)
class PhaseResources:
    data_loading_seconds: float
    peak_reserved_gpu_bytes: int | None
    gpu_total_bytes: int | None
    process_lifetime_peak_rss_bytes: int | None


@dataclass(frozen=True)
class TrainEpochResult:
    """Same-pass metrics on augmented inputs while model weights are changing."""

    run: ResolvedRunConfig
    epoch_number: int
    slice_count: int
    mean_cross_entropy: float
    slice_metrics: ClassificationMetrics
    optimizer_updates: int
    micro_batch_count: int
    sample_ids: tuple[str, ...]
    patient_ids: tuple[str, ...]
    learning_rate: float
    duration_seconds: float
    peak_gpu_memory_bytes: int | None
    resources: PhaseResources | None = None


@dataclass(frozen=True)
class ValidationEpochResult:
    run: ResolvedRunConfig
    epoch_number: int
    slice_count: int
    patient_count: int
    mean_cross_entropy: float
    slice_metrics: ClassificationMetrics
    patient_metrics: ClassificationMetrics
    slice_predictions: tuple[SlicePrediction, ...]
    patient_predictions: tuple[PatientPrediction, ...]
    physical_batch_count: int
    duration_seconds: float
    peak_gpu_memory_bytes: int | None
    resources: PhaseResources | None = None


@dataclass(frozen=True)
class EpochLearningRates:
    used: float
    next_epoch: float


class EpochError(RuntimeError):
    """An epoch did not complete successfully."""


def _context(run: ResolvedRunConfig, epoch_number: int, validation: bool) -> str:
    mode = "validation" if validation else "training"
    return f"{run.spec.stage} {run.spec.model_id} {run.augmentation_id} epoch {epoch_number} {mode}"


def _check_epoch(run: ResolvedRunConfig, epoch_number: int, validation: bool) -> None:
    if run.common.verification_scope != "development":
        raise ValueError("The engine requires development verification.")
    if type(epoch_number) is not int or not 1 <= epoch_number <= run.maximum_epochs:
        raise ValueError(f"Displayed epoch must be an integer from 1 to {run.maximum_epochs}.")
    if validation and run.spec.validation_fold is None:
        raise ValueError("Validation requires an accepted held-out development fold.")


def _check_records(
    run: ResolvedRunConfig, records: tuple[SliceRecord, ...], *, validation: bool,
) -> None:
    if not records:
        raise ValueError("Expected at least one development slice.")
    eligible_folds = (run.spec.validation_fold,) if validation else run.training_folds
    assignments = {}
    seen = set()
    for row in records:
        if not isinstance(row, SliceRecord):
            raise ValueError("Expected SliceRecord metadata from the accepted development manifest.")
        if any(not isinstance(value, str) or not value.strip() for value in (row.sample_id, row.patient_id)):
            raise ValueError(f"Invalid sample or patient identifier for {row.sample_id!r}.")
        if row.sample_id in seen:
            raise ValueError(f"Duplicate expected sample {row.sample_id!r}.")
        seen.add(row.sample_id)
        if row.split != "development" or row.fold not in eligible_folds:
            raise ValueError(f"Sample {row.sample_id!r} is outside the eligible development folds.")
        if (row.tumor_class not in CLASS_ORDER or not isinstance(row.shape, tuple)
                or len(row.shape) != 2 or any(type(size) is not int or size < 1 for size in row.shape)):
            raise ValueError(f"Invalid manifest class or native shape for {row.sample_id!r}.")
        assignment = (row.tumor_class, row.fold)
        if assignment != assignments.setdefault(row.patient_id, assignment):
            raise ValueError(f"Inconsistent class or fold for patient {row.patient_id!r}.")


def prepare_epoch(
    run: ResolvedRunConfig, source: EpochSource, expected_records: Sequence[SliceRecord], *,
    epoch_number: int, validation: bool = False,
) -> PreparedEpoch:
    """Bind a lazy loader to the exact manifest subset and a displayed epoch.

    The caller supplies authoritative records in manifest order and a session
    already verified for development access. Creating the view
    passes the epoch directly to preprocessing, as when rebinding with with_epoch.
    """
    try:
        _check_epoch(run, epoch_number, validation)
        if source.integrity.scope not in DEVELOPMENT_SCOPES:
            raise ValueError("The preprocessing session requires development verification.")
        if source.config.global_seed != run.common.reproducibility.master_seed:
            raise ValueError("The preprocessing augmentation seed must match the common training seed.")

        records = tuple(expected_records)
        _check_records(run, records, validation=validation)
        epoch_index = epoch_number - 1
        view = source.dataset(
            "validation" if validation else run.training_subset,
            fold=run.spec.validation_fold, input_kind=run.input_kind, margin_percent=run.margin_percent,
            epoch=None if validation else epoch_index, augment=not validation,
        )
        if tuple(view.records) != records or len(view) != len(records):
            raise ValueError("Preprocessing view differs from the accepted manifest membership or order.")

        indices = tuple(range(len(records)))
        if not validation:
            indices = training_order(indices, run, epoch_index=epoch_index)
        settings = run.common.batching
        limit = settings.max_validation_batch_size if validation else settings.max_training_micro_batch_size
        loader = run.common.data_loader
        batches = DataLoader(
            view, sampler=indices, batch_size=limit if validation else settings.effective_batch_size,
            collate_fn=partial(collate_native, max_batch_size=limit),
            drop_last=loader.drop_last, num_workers=loader.num_workers,
            persistent_workers=loader.persistent_workers, pin_memory=loader.pin_memory,
            generator=build_loader_generator(run, epoch_index=epoch_index),
        )
        return PreparedEpoch(run, epoch_index, validation, tuple(records[index] for index in indices), batches)
    except ValueError as error:
        error.add_note(_context(run, epoch_number, validation))
        raise


def _device(model: nn.Module, run: ResolvedRunConfig, device: str | torch.device) -> torch.device:
    target = torch.device(device)
    if target.type == "cuda" and target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())
    elif target.type == "cpu":
        target = torch.device("cpu")
    elif target.type != "cuda":
        raise ValueError("Epoch execution supports CPU or CUDA.")
    if isinstance(model, MRIClassifier) and model.model_id != run.spec.model_id:
        raise ValueError("Classifier ID differs from the resolved model ID.")
    for tensor in chain(model.parameters(), model.buffers()):
        if tensor.device != target or (tensor.is_floating_point() and tensor.dtype != torch.float32):
            raise ValueError(f"Place the FP32 model on {target} before executing an epoch.")
    return target


def _start_measurement(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    return perf_counter()


def _end_measurement(start: float, device: torch.device) -> tuple[float, int | None]:
    peak = None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device)
    return perf_counter() - start, peak


def _check_batch(
    batch: MicroBatch, records: tuple[SliceRecord, ...], epoch: PreparedEpoch,
) -> None:
    images, labels = batch.images, batch.labels
    if (images.ndim != 4 or images.shape[:2] != (len(records), 1)
            or min(images.shape[2:]) < 1 or images.dtype != torch.float32):
        raise ValueError("Expected nonempty FP32 images with shape [N, 1, H, W].")
    if labels.shape != (len(records),) or labels.dtype != torch.long:
        raise ValueError("Expected one integer class label per slice.")
    run = epoch.run
    subset = "validation" if epoch.validation else run.training_subset
    sample_epoch = None if epoch.validation else epoch.epoch_index
    for metadata, label, row in zip(batch.metadata, labels.tolist(), records, strict=True):
        if metadata.sample_id != row.sample_id:
            raise ValueError(f"Expected ordered sample {row.sample_id!r}, received {metadata.sample_id!r}.")
        if ((metadata.patient_id, metadata.tumor_class, metadata.original_shape, metadata.split,
             metadata.patient_fold, metadata.subset, metadata.run_id, metadata.epoch)
                != (row.patient_id, row.tumor_class, row.shape, row.split, row.fold,
                    subset, run.augmentation_id, sample_epoch)):
            raise ValueError(f"Patient, partition, class, shape or epoch metadata mismatch for {row.sample_id!r}.")
        if label != CLASS_ORDER.index(row.tumor_class) or metadata.matlab_label != label + 1:
            raise ValueError(f"Class label mismatch for {row.sample_id!r}.")
        if epoch.validation:
            if metadata.augmentation != AugmentationParameters():
                raise ValueError(f"Validation augmentation found for {row.sample_id!r}.")
        elif metadata.augmentation.sample_seed != augmentation_seed(
            run, epoch_index=epoch.epoch_index, sample_id=row.sample_id,
        ):
            raise ValueError(f"Augmentation seed mismatch for {row.sample_id!r}.")
        crop = metadata.crop
        if run.input_kind == "whole":
            if crop is not None or images.shape[2:] != row.shape:
                raise ValueError(f"Whole image must retain its native shape for {row.sample_id!r}.")
        elif (crop is None or crop.margin_percent != run.margin_percent or crop.original_shape != row.shape
              or crop.expanded_box.shape != images.shape[2:]
              or not Box(0, 0, *row.shape).contains(crop.expanded_box)):
            raise ValueError(f"ROI dimensions or margin mismatch for {row.sample_id!r}.")


@dataclass
class _LoaderTiming:
    seconds: float = 0.0

    def batches(self, source: Iterable[Sequence[MicroBatch]]) -> Iterator[Sequence[MicroBatch]]:
        started = perf_counter()
        batches = iter(source)
        self.seconds += perf_counter() - started
        while True:
            started = perf_counter()
            try:
                batch = next(batches)
            except StopIteration:
                return
            self.seconds += perf_counter() - started
            yield batch

    def resources(self, device: torch.device) -> PhaseResources:
        reserved = capacity = None
        if device.type == "cuda":
            reserved = torch.cuda.max_memory_reserved(device)
            capacity = torch.cuda.get_device_properties(device).total_memory
        # ru_maxrss is KiB on Linux. Leave it unavailable on other platforms.
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 if sys.platform == "linux" else None
        return PhaseResources(self.seconds, reserved, capacity, peak_rss)


def _checked_windows(
    epoch: PreparedEpoch, *, validation: bool, timing: _LoaderTiming | None = None,
) -> Iterator[Sequence[MicroBatch]]:
    _check_epoch(epoch.run, epoch.epoch_number, validation)
    if epoch.validation != validation:
        raise ValueError("Prepared loader belongs to a different epoch operation.")
    records = epoch.ordered_records
    _check_records(epoch.run, records, validation=validation)
    settings = epoch.run.common.batching
    limit = settings.max_validation_batch_size if validation else settings.max_training_micro_batch_size
    window_size = limit if validation else settings.effective_batch_size
    consumed = 0
    for batches in timing.batches(epoch.batches) if timing is not None else epoch.batches:
        expected = records[consumed:consumed + window_size]
        if not expected or not batches or sum(len(batch.metadata) for batch in batches) != len(expected):
            raise ValueError(f"Wrong number of slices in window starting at offset {consumed}; "
                             f"expected {len(expected)} in manifest-derived order.")
        start = 0
        for batch in batches:
            count = len(batch.metadata)
            if not 1 <= count <= limit:
                raise ValueError(f"Physical batch at offset {consumed + start} violates the limit of {limit}.")
            _check_batch(batch, expected[start:start + count], epoch)
            start += count
        consumed += len(expected)
        yield batches
    if consumed != len(records):
        raise ValueError(f"Incomplete coverage after {consumed} of {len(records)} expected slices. "
                         f"First missing sample: {records[consumed].sample_id!r}.")


def _learning_rate(optimizer: AdamW) -> float:
    rates = {float(group["lr"]) for group in optimizer.param_groups}
    if len(rates) != 1:
        raise ValueError("The approved optimizer uses one common learning rate.")
    rate = rates.pop()
    if not isfinite(rate) or rate <= 0:
        raise ValueError("Expected a finite positive learning rate.")
    return rate


def _require_finite(tensors: Iterable[Tensor], description: str) -> None:
    checks = [torch.isfinite(tensor.detach()).all() for tensor in tensors]
    if not checks or not torch.stack(checks).all():
        raise ValueError(f"Missing or nonfinite {description}.")


def train_epoch(
    model: nn.Module, optimizer: AdamW, epoch: PreparedEpoch, *, device: str | torch.device,
) -> TrainEpochResult:
    """Run one epoch with one AdamW update per verified effective window."""
    updates = micro_batches = 0
    window = 1
    step_attempted = False
    try:
        target = _device(model, epoch.run, device)
        parameters = tuple(model.parameters())
        if not isinstance(optimizer, AdamW):
            raise ValueError("Expected the approved AdamW optimizer.")
        optimized = {id(p) for group in optimizer.param_groups for p in group["params"]}
        if optimized != {id(p) for p in parameters if p.requires_grad}:
            raise ValueError("Expected AdamW bound to this model's trainable parameters.")
        rate = _learning_rate(optimizer)
        model.train()
        started = _start_measurement(target)
        timing = _LoaderTiming() if epoch.run.spec.stage == "integration" else None
        sample_ids, patients, truth, predicted = [], {}, [], []
        loss_sum = 0.0
        with torch.enable_grad(), torch.autocast(device_type=target.type, enabled=False):
            for batches in _checked_windows(epoch, validation=False, timing=timing):
                optimizer.zero_grad(set_to_none=True)
                result = backward_accumulation_window(model, batches, collect_logits=True)
                _require_finite((p.grad for p in parameters if p.grad is not None), "accumulated gradients")
                step_attempted = True
                optimizer.step()
                updates += 1
                _require_finite(parameters, "parameters after the optimizer update")
                micro_batches += len(batches)
                loss_sum += float(result.loss_sum)
                predicted.extend(result.logits.argmax(dim=1).tolist())
                for batch in batches:
                    truth.extend(batch.labels.tolist())
                    for metadata in batch.metadata:
                        sample_ids.append(metadata.sample_id)
                        patients[metadata.patient_id] = None
                window += 1

        metrics = classification_metrics(truth, predicted)
        duration, peak = _end_measurement(started, target)
        return TrainEpochResult(
            epoch.run, epoch.epoch_number, len(sample_ids), loss_sum / len(sample_ids), metrics,
            updates, micro_batches, tuple(sample_ids), tuple(patients), rate, duration, peak,
            timing.resources(target) if timing is not None else None,
        )
    except Exception as error:
        message = (f"{_context(epoch.run, epoch.epoch_number, False)} incomplete at window {window}. "
                   f"Completed optimizer updates: {updates}.")
        if step_attempted:
            message += " The in-memory model and optimizer may contain partial epoch updates."
        if isinstance(error, torch.cuda.OutOfMemoryError):
            error.add_note(message)
            raise
        raise EpochError(f"{message} {error}") from error


def validate_epoch(
    model: nn.Module, epoch: PreparedEpoch, evaluation: EvaluationConfig, *, device: str | torch.device,
) -> ValidationEpochResult:
    """Evaluate every held-out development slice and aggregate verified patients."""
    batch_index = 0
    try:
        target = _device(model, epoch.run, device)
        model.eval()
        started = _start_measurement(target)
        timing = _LoaderTiming() if epoch.run.spec.stage == "integration" else None
        predictions = []
        loss_sum = 0.0
        records = epoch.ordered_records
        model_id = epoch.run.spec.model_id
        with torch.inference_mode(), torch.autocast(device_type=target.type, enabled=False):
            for batches in _checked_windows(epoch, validation=True, timing=timing):
                for batch in batches:
                    batch_index += 1
                    try:
                        logits, loss = slice_loss(model, batch.images.to(target), batch.labels.to(target), checked=True)
                    except ValueError as error:
                        error.add_note(f"Physical batch samples: {tuple(row.sample_id for row in batch.metadata)}")
                        raise
                    loss_sum += float(loss)
                    probabilities = logits.softmax(dim=1)
                    first_choices = probabilities.argmax(dim=1).tolist()
                    start = len(predictions)
                    for row, values, prediction in zip(
                        records[start:start + len(batch.metadata)], probabilities.tolist(), first_choices, strict=True,
                    ):
                        predictions.append(SlicePrediction(
                            row.sample_id, row.patient_id, CLASS_ORDER.index(row.tumor_class),
                            prediction, tuple(values), model_id, "development", row.fold,
                        ))

        # The aggregator validates every slice and its metadata before averaging.
        # The records returned here retain the manifest order used for inference.
        patients = aggregate_patients(predictions, records, model=model_id, config=evaluation)
        slices = classification_metrics(
            [row.true_class for row in predictions], [row.predicted_class for row in predictions],
        )
        patient_metrics = classification_metrics(
            [row.true_class for row in patients], [row.predicted_class for row in patients],
        )
        duration, peak = _end_measurement(started, target)
        return ValidationEpochResult(
            epoch.run, epoch.epoch_number, len(predictions), len(patients), loss_sum / len(predictions),
            slices, patient_metrics, tuple(predictions), patients, batch_index, duration, peak,
            timing.resources(target) if timing is not None else None,
        )
    except Exception as error:
        message = f"{_context(epoch.run, epoch.epoch_number, True)} incomplete after starting {batch_index} batches."
        if isinstance(error, torch.cuda.OutOfMemoryError):
            error.add_note(message)
            raise
        raise EpochError(f"{message} {error}") from error


def step_epoch_scheduler(
    scheduler: CosineAnnealingLR, training: TrainEpochResult, validation: ValidationEpochResult | None = None,
) -> EpochLearningRates:
    """Step after successful required epochs and the caller's selection decisions."""
    if not isinstance(training, TrainEpochResult):
        raise ValueError("Scheduling requires a successful training result.")
    run = training.run
    if run.spec.validation_fold is not None:
        if (not isinstance(validation, ValidationEpochResult) or validation.run != run
                or validation.epoch_number != training.epoch_number):
            raise ValueError("Scheduling requires successful validation for the same run and epoch.")
    elif validation is not None:
        raise ValueError("Final training schedules without a validation result.")
    if (not isinstance(scheduler, CosineAnnealingLR) or scheduler.T_max != run.t_max
            or scheduler.eta_min != run.common.scheduler.minimum_learning_rate
            or scheduler.last_epoch != training.epoch_number - 1
            or _learning_rate(scheduler.optimizer) != training.learning_rate):
        raise ValueError("Cosine scheduler state does not match the completed epoch and resolved run.")
    scheduler.step()
    return EpochLearningRates(training.learning_rate, _learning_rate(scheduler.optimizer))
