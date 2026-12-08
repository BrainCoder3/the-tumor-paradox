"""Bridge existing preprocessed slices to PyTorch without changing native shapes."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import groupby
from numbers import Integral

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .dataset import ProcessedSample, SampleMetadata
from .loader import CLASS_NAMES


EFFECTIVE_BATCH_SIZE = 16


@dataclass(frozen=True)
class MicroBatch:
    images: Tensor
    labels: Tensor
    metadata: tuple[SampleMetadata, ...]


def collate_native(
    samples: Sequence[ProcessedSample], *, max_batch_size: int | None = None,
) -> tuple[MicroBatch, ...]:
    """Stack adjacent compatible slices, optionally capping each physical batch."""
    if max_batch_size is not None and (type(max_batch_size) is not int or max_batch_size < 1):
        raise ValueError("max_batch_size must be a positive integer.")
    if not samples:
        raise ValueError("Cannot collate an empty batch of slices.")
    batches = []
    for _, run in groupby(samples, key=lambda sample: sample.image.shape):
        group = tuple(run)
        limit = len(group) if max_batch_size is None else max_batch_size
        for start in range(0, len(group), limit):
            chunk = group[start:start + limit]
            if max_batch_size is not None:
                for sample in chunk:
                    if (not isinstance(sample.label, Integral) or isinstance(sample.label, bool)
                            or not 0 <= sample.label < len(CLASS_NAMES)):
                        raise ValueError(f"{sample.metadata.sample_id!r} has an invalid zero-based label.")
                    if sample.image.dtype.name != "float32":
                        raise ValueError(f"{sample.metadata.sample_id!r} must have FP32 pixels before stacking.")
            images = torch.stack([torch.from_numpy(sample.image) for sample in chunk])
            labels = torch.tensor([sample.label for sample in chunk], dtype=torch.long)
            batches.append(MicroBatch(images, labels, tuple(sample.metadata for sample in chunk)))
    return tuple(batches)


@dataclass(frozen=True)
class AccumulationResult:
    loss_sum: Tensor
    logits: Tensor
    slice_count: int

    @property
    def mean_loss(self) -> Tensor:
        return self.loss_sum / self.slice_count


def slice_loss(
    model: nn.Module, images: Tensor, labels: Tensor, *, checked: bool,
) -> tuple[Tensor, Tensor]:
    """Return logits and summed unweighted cross-entropy for a physical batch."""
    if checked and not torch.isfinite(images).all():
        raise ValueError("Nonfinite input pixels.")
    logits = model(images)
    if checked and (not isinstance(logits, Tensor) or logits.dtype != torch.float32
                    or logits.shape != (len(labels), len(CLASS_NAMES))):
        raise ValueError("Expected FP32 logits with one column per authoritative class and one row per slice.")
    loss = F.cross_entropy(logits, labels, reduction="sum")
    if checked:
        logits_finite, loss_finite = torch.stack((torch.isfinite(logits).all(), torch.isfinite(loss))).tolist()
        if not logits_finite:
            raise ValueError("Nonfinite logits.")
        if not loss_finite:
            raise ValueError("Nonfinite cross-entropy.")
    return logits, loss


def backward_accumulation_window(
    model: nn.Module, batches: Sequence[MicroBatch], *, collect_logits: bool = False,
) -> Tensor | AccumulationResult:
    """Backpropagate summed slice losses divided by the actual window size.

    By default return the detached mean loss. Checked mode also returns detached
    logits in input order. The caller manages gradient clearing and optimizer steps.
    """
    if not batches or any(len(batch.labels) == 0 or len(batch.images) != len(batch.labels)
                          for batch in batches):
        raise ValueError("An accumulation window requires nonempty, aligned image and label batches.")
    slice_count = sum(len(batch.labels) for batch in batches)
    device = next(model.parameters()).device
    loss_sum = torch.zeros((), device=device, dtype=torch.float32 if collect_logits else None)
    observed_logits = []
    for batch in batches:
        try:
            logits, loss = slice_loss(model, batch.images.to(device), batch.labels.to(device), checked=collect_logits)
        except ValueError as error:
            if collect_logits:
                error.add_note(f"Physical batch samples: {tuple(row.sample_id for row in batch.metadata)}")
            raise
        (loss / slice_count).backward()
        loss_sum += loss.detach()
        if collect_logits:
            observed_logits.append(logits.detach())
    if collect_logits:
        if not torch.isfinite(loss_sum):
            raise ValueError("Nonfinite accumulated window loss.")
        return AccumulationResult(loss_sum, torch.cat(observed_logits), slice_count)
    return loss_sum / slice_count
