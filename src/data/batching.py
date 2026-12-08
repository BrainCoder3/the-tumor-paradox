"""Bridge existing preprocessed slices to PyTorch without changing native shapes."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import groupby

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .dataset import ProcessedSample, SampleMetadata


EFFECTIVE_BATCH_SIZE = 16


@dataclass(frozen=True)
class MicroBatch:
    images: Tensor
    labels: Tensor
    metadata: tuple[SampleMetadata, ...]


def collate_native(samples: Sequence[ProcessedSample]) -> tuple[MicroBatch, ...]:
    """Stack adjacent equally shaped slices, retaining the input order and metadata."""
    if not samples:
        raise ValueError("Cannot collate an empty batch of slices.")
    batches = []
    for _, run in groupby(samples, key=lambda sample: sample.image.shape):
        group = tuple(run)
        images = torch.stack([torch.from_numpy(sample.image) for sample in group])
        labels = torch.tensor([sample.label for sample in group], dtype=torch.long)
        batches.append(MicroBatch(images, labels, tuple(sample.metadata for sample in group)))
    return tuple(batches)


def backward_accumulation_window(model: nn.Module, batches: Sequence[MicroBatch]) -> Tensor:
    """Backpropagate mean slice cross-entropy for one complete effective window.

    The caller manages gradient clearing and optimizer steps. The returned loss is detached.
    """
    if not batches or any(len(batch.labels) == 0 or len(batch.images) != len(batch.labels)
                          for batch in batches):
        raise ValueError("An accumulation window requires nonempty, aligned image and label batches.")
    slice_count = sum(len(batch.labels) for batch in batches)
    device = next(model.parameters()).device
    loss_sum = torch.zeros((), device=device)
    for batch in batches:
        logits = model(batch.images.to(device))
        loss = F.cross_entropy(logits, batch.labels.to(device), reduction="sum")
        (loss / slice_count).backward()
        loss_sum += loss.detach()
    return loss_sum / slice_count
