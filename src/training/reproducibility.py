"""Paired random streams and explicit RNG control for development runs."""

from __future__ import annotations

import hashlib
import json
import os
import random
import warnings
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Literal, TypeVar

import numpy as np
import torch

from ..data.augmentation import sample_seed
from ..models import MRIClassifier, build_model
from .config import FOLDS, _SEED_VERSION, CommonTrainingConfig, ResolvedRunConfig


SeedNamespace = Literal["initialization", "sample_order", "data_loader"]
_CUDA_WORKSPACE_KEY = "CUBLAS_WORKSPACE_CONFIG"
_established_workspace: str | None = None
_Record = TypeVar("_Record")


def _validate_epoch(epoch_index: int | None) -> None:
    if type(epoch_index) is not int or epoch_index < 0:
        raise ValueError("epoch_index must be a nonnegative integer (displayed epoch minus one).")


def derive_seed(
    master_seed: int, namespace: SeedNamespace, shared_id: str, *, epoch_index: int | None = None,
) -> int:
    """Derive a uint64 seed from a compact versioned ASCII JSON array.

    Initialization uses a null epoch. Ordering and loader seeds use the same
    zero-based epoch index as augmentation (displayed epoch e uses e - 1).
    """
    if type(master_seed) is not int or not 0 <= master_seed < 2**32:
        raise ValueError("master_seed must be an unsigned 32-bit integer.")
    if type(shared_id) is not str or shared_id not in (*FOLDS, "final"):
        raise ValueError("shared_id must be an accepted fold or 'final'.")
    if type(namespace) is not str or namespace not in ("initialization", "sample_order", "data_loader"):
        raise ValueError("Unknown training seed namespace.")
    if namespace == "initialization":
        if epoch_index is not None:
            raise ValueError("Initialization uses a fold or final identifier without an epoch.")
    else:
        _validate_epoch(epoch_index)
    payload = json.dumps(
        [_SEED_VERSION, namespace, master_seed, shared_id, epoch_index],
        ensure_ascii=True, separators=(",", ":"), allow_nan=False,
    )
    return int.from_bytes(hashlib.sha256(payload.encode("ascii")).digest()[:8], "big")


def build_matched_model(run: ResolvedRunConfig) -> MRIClassifier:
    """Create a fresh FP32 CPU model during serial setup, preserving the caller's RNG."""
    if torch.get_default_dtype() != torch.float32:
        raise ValueError("Matched initialization requires PyTorch's default dtype to be float32.")
    seed = derive_seed(run.common.reproducibility.master_seed, "initialization", run.initialization_id)
    cpu_state = torch.get_rng_state()
    try:
        # Only the CPU generator is seeded. The shared backbone is constructed
        # first, pooling draws no randomness, and matching heads have equal shapes.
        torch.default_generator.manual_seed(seed)
        with torch.device("cpu"):
            return build_model(run.spec.model_id)
    finally:
        torch.set_rng_state(cpu_state)


def training_order(
    records: Sequence[_Record], run: ResolvedRunConfig, *, epoch_index: int,
) -> tuple[_Record, ...]:
    """Permute an accepted sequence of metadata, IDs or indices without loading a dataset.

    Pass PreprocessedDataset.records or manifest-order indices. Consume the
    returned tuple before physical batching. Validation keeps manifest order.
    """
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes, bytearray)):
        raise TypeError("Pass a sequence of training metadata records, sample IDs or indices.")
    seed = derive_seed(
        run.common.reproducibility.master_seed, "sample_order", run.augmentation_id, epoch_index=epoch_index,
    )
    ordered = list(records)
    random.Random(seed).shuffle(ordered)
    return tuple(ordered)


def augmentation_seed(run: ResolvedRunConfig, *, epoch_index: int, sample_id: str) -> int:
    """Expose the existing 128-bit seed used by preprocessing's sample_parameters."""
    return sample_seed(
        run.common.reproducibility.master_seed, run.augmentation_id, epoch_index, sample_id,
    )


def build_loader_generator(run: ResolvedRunConfig, *, epoch_index: int) -> torch.Generator:
    """Return a dedicated CPU generator for a future loader bound to the given epoch."""
    seed = derive_seed(
        run.common.reproducibility.master_seed, "data_loader", run.augmentation_id, epoch_index=epoch_index,
    )
    return torch.Generator(device="cpu").manual_seed(seed)


@dataclass(frozen=True, slots=True, eq=False)
class RNGState:
    """Copied global RNG states and any named, long-lived CPU generators."""

    python: tuple
    numpy: tuple
    torch_cpu: torch.Tensor
    cuda_capabilities: tuple[tuple[int, int], ...]
    torch_cuda: tuple[torch.Tensor, ...]
    generators: tuple[tuple[str, torch.Tensor], ...]


def _named_generators(
    generators: Mapping[str, torch.Generator] | None,
) -> tuple[tuple[str, torch.Generator], ...]:
    entries = tuple(generators.items()) if generators is not None else ()
    seen = {id(torch.default_generator)}
    for name, generator in entries:
        if type(name) is not str or not name.strip():
            raise ValueError("Dedicated generators require nonempty string names.")
        if not isinstance(generator, torch.Generator) or generator.device.type != "cpu" or id(generator) in seen:
            raise ValueError(f"{name!r} must identify a distinct dedicated CPU torch.Generator.")
        seen.add(id(generator))
    return tuple(sorted(entries))


def _initialized_cuda_capabilities() -> tuple[tuple[int, int], ...]:
    if not torch.cuda.is_initialized():
        return ()
    return tuple(torch.cuda.get_device_capability(index) for index in range(torch.cuda.device_count()))


def capture_rng_state(*, generators: Mapping[str, torch.Generator] | None = None) -> RNGState:
    """Copy RNG state without initializing CUDA.

    Supply any loader generators retained across a checkpoint boundary.
    Ordering and augmentation use local, recreated streams and need no snapshot.
    """
    entries = _named_generators(generators)
    capabilities = _initialized_cuda_capabilities()
    return RNGState(
        python=random.getstate(),
        numpy=deepcopy(np.random.get_state()),
        torch_cpu=torch.get_rng_state().clone(),
        cuda_capabilities=capabilities,
        torch_cuda=tuple(torch.cuda.get_rng_state(index).clone() for index in range(len(capabilities))),
        generators=tuple((name, generator.get_state().clone()) for name, generator in entries),
    )


def restore_rng_state(state: RNGState, *, generators: Mapping[str, torch.Generator] | None = None) -> None:
    """Restore a snapshot after checking initialized devices and named generator states."""
    entries = _named_generators(generators)
    if (state.cuda_capabilities != _initialized_cuda_capabilities()
            or len(state.torch_cuda) != len(state.cuda_capabilities)):
        raise ValueError("Saved CUDA RNG state requires matching initialized device capabilities by CUDA index.")
    if tuple(name for name, _ in entries) != tuple(name for name, _ in state.generators):
        raise ValueError("Restore requires exactly the dedicated generator names present in the RNG snapshot.")

    # Validate on disposable generators before applying any saved global state.
    random.Random(0).setstate(state.python)
    np.random.RandomState(0).set_state(state.numpy)
    probe = torch.Generator(device="cpu")
    probe.set_state(state.torch_cpu)
    for _, saved in state.generators:
        probe.set_state(saved)
    for index, saved in enumerate(state.torch_cuda):
        torch.Generator(device=f"cuda:{index}").set_state(saved)

    random.setstate(state.python)
    np.random.set_state(state.numpy)
    torch.set_rng_state(state.torch_cpu)
    for index, saved in enumerate(state.torch_cuda):
        torch.cuda.set_rng_state(saved, index)
    for (_, generator), (_, saved) in zip(entries, state.generators, strict=True):
        generator.set_state(saved)


@dataclass(frozen=True, slots=True)
class _DeterminismSettings:
    cudnn_benchmark: bool
    cudnn_deterministic: bool
    deterministic_algorithms: bool | None
    warn_only: bool | None
    cuda_workspace_config: str | None


@dataclass(frozen=True, slots=True)
class DeterminismReport:
    """Requested settings, observed backend flags and warnings from explicit setup."""

    device: str
    seed: int
    requested: _DeterminismSettings
    effective: _DeterminismSettings
    cuda_initialized_before_setup: bool
    cuda_workspace_environment: str | None
    setup_warnings: tuple[str, ...]


def establish_cuda_workspace(common: CommonTrainingConfig) -> bool:
    """Remember the approved setting only if it was established before CUDA initialization."""
    global _established_workspace
    requested = common.reproducibility.cuda_workspace_config
    if not torch.cuda.is_initialized():
        os.environ[_CUDA_WORKSPACE_KEY] = requested
        _established_workspace = requested
    return _established_workspace == requested == os.environ.get(_CUDA_WORKSPACE_KEY)


def verify_cublas(common: CommonTrainingConfig, device: torch.device) -> dict:
    """Exercise FP32 GEMM and its gradients in strict mode, without real data or training."""
    if device.type != "cuda" or not establish_cuda_workspace(common):
        raise RuntimeError("Use a fresh Python process with the approved cuBLAS workspace before CUDA initialization.")
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True, warn_only=False)
        with torch.enable_grad():
            matrix = torch.linspace(-1, 1, 4096, device=device, dtype=torch.float32).reshape(64, 64)
            matrix.requires_grad_()
            first = matrix @ matrix.T
            gradient, = torch.autograd.grad(first.square().sum(), matrix)
            second = matrix @ matrix.T
            repeated, = torch.autograd.grad(second.square().sum(), matrix)
            if (not torch.isfinite(first).all().item() or not torch.isfinite(gradient).all().item()
                    or not torch.equal(first, second) or not torch.equal(gradient, repeated)):
                raise RuntimeError("The strict cuBLAS FP32 matrix multiply/backward probe failed.")
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
    return {"workspace": os.environ[_CUDA_WORKSPACE_KEY], "fp32_gemm_and_backward_repeated_equal": True}


def configure_determinism(
    common: CommonTrainingConfig, *, device: str | torch.device = "cpu",
) -> DeterminismReport:
    """Seed globals and enable best-effort determinism before model or CUDA work.

    Setup warnings are emitted and returned. PyTorch warnings from later
    operations, including CUDA adaptive average pooling backward, remain visible
    for the caller to record. Numerical results depend on the execution environment.
    """
    target = torch.device(device)
    if target.type not in ("cpu", "cuda"):
        raise ValueError("Determinism setup supports CPU or CUDA.")
    if target.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA determinism was requested, but CUDA is unavailable.")

    settings = common.reproducibility
    cuda_initialized = torch.cuda.is_initialized()
    requested_workspace = settings.cuda_workspace_config if target.type == "cuda" else None
    workspace = None
    messages = []
    if requested_workspace is not None:
        previous = os.environ.get(_CUDA_WORKSPACE_KEY)
        if not cuda_initialized and previous is not None and previous != requested_workspace:
            messages.append(f"Replacing {_CUDA_WORKSPACE_KEY}={previous!r} before CUDA initialization.")
        if establish_cuda_workspace(common):
            workspace = requested_workspace
        else:
            messages.append("CUDA was already initialized. cuBLAS workspace determinism could not be verified.")
        # This queues a seed for lazy CUDA initialization when needed.
        torch.cuda.manual_seed_all(settings.master_seed)

    random.seed(settings.master_seed)
    np.random.seed(settings.master_seed)
    torch.default_generator.manual_seed(settings.master_seed)
    torch.backends.cudnn.benchmark = settings.cudnn_benchmark
    torch.backends.cudnn.deterministic = settings.cudnn_deterministic
    try:
        torch.use_deterministic_algorithms(settings.deterministic_algorithms, warn_only=settings.deterministic_warn_only)
    except (AttributeError, TypeError):
        messages.append("This PyTorch runtime does not support best-effort deterministic-algorithm warning mode.")

    algorithms_enabled = getattr(torch, "are_deterministic_algorithms_enabled", None)
    warn_only_enabled = getattr(torch, "is_deterministic_algorithms_warn_only_enabled", None)
    report = DeterminismReport(
        device=str(target),
        seed=settings.master_seed,
        requested=_DeterminismSettings(
            settings.cudnn_benchmark, settings.cudnn_deterministic, settings.deterministic_algorithms,
            settings.deterministic_warn_only, requested_workspace,
        ),
        effective=_DeterminismSettings(
            torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic,
            algorithms_enabled() if algorithms_enabled is not None else None,
            warn_only_enabled() if warn_only_enabled is not None else None, workspace,
        ),
        cuda_initialized_before_setup=cuda_initialized,
        cuda_workspace_environment=os.environ.get(_CUDA_WORKSPACE_KEY),
        setup_warnings=tuple(messages),
    )
    for message in messages:
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    return report
