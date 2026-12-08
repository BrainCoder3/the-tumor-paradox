"""Approved Phase 5 classifiers for native-sized single-channel MRI slices."""

from __future__ import annotations

from math import prod
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from .data.loader import CLASS_NAMES

if TYPE_CHECKING:
    from .data.pipeline import InputKind


BACKBONE_CHANNELS = (1, 16, 32, 64, 128)
BACKBONE_STRIDES = (2, 2, 2, 1)
PRACTICAL_MINIMUM = 9
_SPP_LEVELS = (1, 2)
_MODEL_CONFIGS: dict[str, tuple[InputKind, str]] = {
    "A1": ("whole", "aap"),
    "A2": ("whole", "spp"),
    "B1": ("roi", "aap"),
    "B2": ("roi", "spp"),
}


def feature_map_shape(height: int, width: int) -> tuple[int, int]:
    """Calculate output height and width after the four convolutional blocks."""
    stride = prod(BACKBONE_STRIDES)
    return (height + stride - 1) // stride, (width + stride - 1) // stride


def _conv_layer(in_channels: int, out_channels: int, stride: int) -> tuple[nn.Module, ...]:
    return (
        nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, dilation=1, bias=False),
        nn.GroupNorm(8, out_channels, affine=True),
        nn.ReLU(),
    )


class MRIBackbone(nn.Sequential):
    """Four blocks of two Conv2d, GroupNorm, ReLU layers each."""

    def __init__(self):
        super().__init__(*(
            nn.Sequential(*_conv_layer(in_channels, out_channels, stride),
                          *_conv_layer(out_channels, out_channels, 1))
            for in_channels, out_channels, stride in zip(
                BACKBONE_CHANNELS[:-1], BACKBONE_CHANNELS[1:], BACKBONE_STRIDES, strict=True
            )
        ))


class GlobalAveragePooling(nn.Sequential):
    def __init__(self):
        super().__init__(nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(1))


class SpatialPyramidPooling(nn.Module):
    """Concatenate global then 2 × 2 average descriptors in channel-major order."""

    def __init__(self):
        super().__init__()
        self.levels = nn.ModuleList(nn.AdaptiveAvgPool2d((size, size)) for size in _SPP_LEVELS)

    def forward(self, features: Tensor) -> Tensor:
        return torch.cat([pool(features).flatten(1) for pool in self.levels], dim=1)


class MRIClassifier(nn.Module):
    """Return raw logits in the authoritative loader class order."""

    def __init__(self, model_id: str):
        super().__init__()
        try:
            self.input_kind, self.pooling_kind = _MODEL_CONFIGS[model_id]
        except KeyError as error:
            raise ValueError(f"Unknown model {model_id!r}. Choose from {tuple(_MODEL_CONFIGS)}.") from error
        self.model_id = model_id
        self.backbone = MRIBackbone()
        channels = BACKBONE_CHANNELS[-1]
        if self.pooling_kind == "aap":
            self.pooling = GlobalAveragePooling()
            descriptor_size = channels
        else:
            self.pooling = SpatialPyramidPooling()
            descriptor_size = channels * sum(level ** 2 for level in _SPP_LEVELS)
        self.head = nn.Linear(descriptor_size, len(CLASS_NAMES))

    @property
    def grad_cam_target(self) -> nn.Module:
        """Hook this block to capture post-ReLU activations immediately before pooling."""
        return self.backbone[-1]

    def forward(self, images: Tensor) -> Tensor:
        if images.ndim == 3:
            images = images.unsqueeze(0)
        if images.ndim != 4 or images.shape[1] != 1 or any(size == 0 for size in images.shape):
            raise ValueError("Expected a nonempty MRI tensor shaped [1, H, W] or [N, 1, H, W].")
        if images.dtype != torch.float32:
            raise TypeError("Expected a float32 MRI tensor.")
        return self.head(self.pooling(self.backbone(images)))


def build_model(model_id: str) -> MRIClassifier:
    """Create an independently initialized A1, A2, B1 or B2 model."""
    return MRIClassifier(model_id)
