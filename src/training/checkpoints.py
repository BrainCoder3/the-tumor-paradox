"""Scientific selection and portable state dictionaries at an epoch boundary."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch import Tensor, nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from ..models import MRIClassifier
from .config import ResolvedRunConfig
from .optimization import build_optimizer, build_scheduler
from .reproducibility import RNGState, capture_rng_state, restore_rng_state


CHECKPOINT_SCHEMA = 1
Termination = Literal["early_stopping", "epoch_budget"]


@dataclass(frozen=True)
class ValidationScore:
    patient_macro_f1: float
    slice_mean_cross_entropy: float

    def __post_init__(self) -> None:
        for value, maximum in ((self.patient_macro_f1, 1), (self.slice_mean_cross_entropy, float("inf"))):
            if type(value) not in (int, float) or not isfinite(value) or not 0 <= value <= maximum:
                raise ValueError("Invalid checkpoint selection metric.")


@dataclass(frozen=True)
class Selection:
    epoch: int
    score: ValidationScore | None
    reason: str


@dataclass(frozen=True)
class TrainingProgress:
    completed_epoch: int = 0
    selected: Selection | None = None
    best_patient_macro_f1: float | None = None
    stale_epochs: int = 0
    termination: Termination | None = None


def advance_selection(
    run: ResolvedRunConfig, previous: TrainingProgress, epoch: int, score: ValidationScore | None,
) -> TrainingProgress:
    """Apply the resolved policy to one consecutive, successfully evaluated epoch."""
    if (type(epoch) is not int or epoch != previous.completed_epoch + 1
            or not 1 <= epoch <= run.maximum_epochs or previous.termination is not None):
        raise ValueError("Selection requires the next epoch within the unfinished training budget.")
    if (run.spec.validation_fold is None and score is not None
            or run.spec.validation_fold is not None and not isinstance(score, ValidationScore)):
        raise ValueError("Validation score availability differs from the resolved run.")

    selected, best_f1, stale = previous.selected, previous.best_patient_macro_f1, previous.stale_epochs
    termination = "epoch_budget" if epoch == run.maximum_epochs else None
    policy = run.early_stopping
    if policy is not None:
        assert score is not None
        if best_f1 is None or score.patient_macro_f1 > best_f1:
            best_f1, stale = score.patient_macro_f1, 0
        else:
            stale += 1
        if selected is None:
            selected = Selection(epoch, score, "first_validated_epoch")
        else:
            assert selected.score is not None
            if score.patient_macro_f1 > selected.score.patient_macro_f1:
                selected = Selection(epoch, score, "higher_patient_macro_f1")
            elif (score.patient_macro_f1 == selected.score.patient_macro_f1
                  and score.slice_mean_cross_entropy < selected.score.slice_mean_cross_entropy):
                selected = Selection(epoch, score, "lower_slice_loss_at_equal_patient_macro_f1")
        if termination is None and epoch >= run.minimum_epochs and stale >= policy.patience:
            termination = "early_stopping"
    elif epoch == run.checkpoint_epoch:
        reason = "fixed_terminal_epoch" if run.spec.stage == "integration" else "fixed_final_epoch"
        selected = Selection(epoch, score, reason)
    return TrainingProgress(epoch, selected, best_f1, stale, termination)


def _cpu_copy(value):
    """Snapshot the plain tensor and primitive containers used by the approved state dictionaries."""
    if isinstance(value, Tensor):
        return value.detach().to(device="cpu", copy=True)
    if type(value) in (str, bool, int, float, type(None)):
        return value
    if isinstance(value, dict):
        return {key: _cpu_copy(item) for key, item in value.items()}
    if type(value) in (list, tuple):
        return type(value)(_cpu_copy(item) for item in value)
    raise ValueError(f"Unsupported checkpoint state value {type(value).__name__}.")


def capture_model_state(run: ResolvedRunConfig, model: nn.Module) -> dict[str, Tensor]:
    if isinstance(model, MRIClassifier) and model.model_id != run.spec.model_id:
        raise ValueError("Checkpoint model ID differs from the resolved run.")
    state = _cpu_copy(model.state_dict())
    _check_model_state(model, state)
    return state


def _check_model_state(model: nn.Module, saved: dict[str, Tensor]) -> None:
    expected = model.state_dict()
    if not isinstance(saved, dict) or saved.keys() != expected.keys():
        raise ValueError("Incompatible checkpoint model parameter names.")
    for name, reference in expected.items():
        value = saved[name]
        if (not isinstance(value, Tensor) or value.shape != reference.shape or value.dtype != reference.dtype
                or value.layout != reference.layout or not torch.isfinite(value).all()):
            raise ValueError(f"Incompatible or nonfinite model state for {name!r}.")


def load_model_state(run: ResolvedRunConfig, model: nn.Module, saved: dict[str, Tensor]) -> None:
    """Strictly load a verified state dictionary into a fresh matching model."""
    if isinstance(model, MRIClassifier) and model.model_id != run.spec.model_id:
        raise ValueError("Checkpoint model ID differs from the resolved run.")
    _check_model_state(model, saved)
    model.load_state_dict(saved, strict=True)


def _encode_rng(state: RNGState) -> dict:
    # Encode NumPy MT19937 keys as Python integers. The checkpoint requires no NumPy pickle globals.
    algorithm, keys, position, has_gaussian, gaussian = state.numpy
    return {
        "python": state.python,
        "numpy": (str(algorithm), keys.tolist(), int(position), int(has_gaussian), float(gaussian)),
        "torch_cpu": state.torch_cpu, "cuda_capabilities": state.cuda_capabilities,
        "torch_cuda": state.torch_cuda, "generators": state.generators,
    }


def _rng_tensor(value: object) -> bool:
    return (isinstance(value, Tensor) and value.device.type == "cpu"
            and value.dtype == torch.uint8 and value.ndim == 1 and value.numel() > 0)


def decode_rng(saved: dict) -> RNGState:
    fields = {"python", "numpy", "torch_cpu", "cuda_capabilities", "torch_cuda", "generators"}
    if not isinstance(saved, dict) or saved.keys() != fields:
        raise ValueError("Missing or unsupported checkpoint RNG state.")
    try:
        algorithm, keys, position, has_gaussian, gaussian = saved["numpy"]
        if (algorithm != "MT19937" or len(keys) != 624
                or any(type(key) is not int or not 0 <= key < 2**32 for key in keys)
                or type(position) is not int or not 0 <= position <= 624
                or type(has_gaussian) is not int or has_gaussian not in (0, 1)
                or not isfinite(gaussian) or not isinstance(saved["python"], tuple)):
            raise ValueError("Malformed NumPy or Python RNG state.")
        capabilities, cuda, named = saved["cuda_capabilities"], saved["torch_cuda"], saved["generators"]
        if (not all(isinstance(value, tuple) for value in (capabilities, cuda, named))
                or len(capabilities) != len(cuda)
                or any(len(pair) != 2 or any(type(n) is not int or n < 0 for n in pair) for pair in capabilities)
                or not all(_rng_tensor(value) for value in (saved["torch_cpu"], *cuda))
                or any(type(name) is not str or not name.strip() or not _rng_tensor(value) for name, value in named)
                or tuple(name for name, _ in named) != tuple(sorted({name for name, _ in named}))):
            raise ValueError("Malformed PyTorch RNG state.")
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"Invalid checkpoint RNG state. {error}") from error
    numpy = (algorithm, np.asarray(keys, dtype=np.uint32), position, has_gaussian, gaussian)
    return RNGState(saved["python"], numpy, saved["torch_cpu"], capabilities, cuda, named)


def _group_names(model: nn.Module, optimizer: AdamW) -> list[list[str]]:
    names = {id(parameter): name for name, parameter in model.named_parameters() if parameter.requires_grad}
    try:
        groups = [[names[id(parameter)] for parameter in group["params"]] for group in optimizer.param_groups]
    except KeyError as error:
        raise ValueError("Optimizer is bound to an incompatible model.") from error
    flattened = [name for group in groups for name in group]
    if len(flattened) != len(names) or set(flattened) != set(names.values()):
        raise ValueError("Optimizer groups must cover every trainable parameter exactly once.")
    return groups


def check_scheduler_state(
    run: ResolvedRunConfig, saved: dict, epoch: int, rate: float, groups: int,
) -> None:
    """Check the post-step boundary without advancing or reimplementing cosine decay."""
    if (not isinstance(saved, dict) or type(saved.get("last_epoch")) is not int or saved["last_epoch"] != epoch
            or saved.get("T_max") != run.t_max or saved.get("eta_min") != run.common.scheduler.minimum_learning_rate
            or saved.get("base_lrs") != [run.common.optimizer.learning_rate] * groups
            or saved.get("_last_lr") != [rate] * groups or saved.get("_step_count") != epoch + 1
            or type(rate) not in (int, float) or not isfinite(rate) or rate <= 0):
        raise ValueError("Incompatible cosine scheduler or missing post-epoch scheduler step.")


def capture_training_state(
    run: ResolvedRunConfig, model: nn.Module, optimizer: AdamW, scheduler: CosineAnnealingLR,
    *, completed_epoch: int, next_rate: float, generators: Mapping[str, torch.Generator] | None = None,
) -> dict:
    """Return CPU state snapshots after the caller has stepped the scheduler once."""
    if (not isinstance(optimizer, AdamW) or not isinstance(scheduler, CosineAnnealingLR)
            or scheduler.optimizer is not optimizer):
        raise ValueError("Recovery requires the run's AdamW optimizer and bound cosine scheduler.")
    scheduler_state = _cpu_copy(scheduler.state_dict())
    check_scheduler_state(run, scheduler_state, completed_epoch, next_rate, len(optimizer.param_groups))
    if any(group["lr"] != next_rate for group in optimizer.param_groups):
        raise ValueError("Optimizer learning rates differ from the post-epoch scheduler state.")
    optimizer_state = _cpu_copy(optimizer.state_dict())
    group_names = _group_names(model, optimizer)
    _check_optimizer_state(model, build_optimizer(run, model), optimizer_state, group_names, next_rate)
    return {
        "model": capture_model_state(run, model), "optimizer": optimizer_state,
        "optimizer_groups": group_names, "scheduler": scheduler_state,
        "rng": _encode_rng(capture_rng_state(generators=generators)), "learning_rate": next_rate,
    }


def _check_optimizer_state(
    model: nn.Module, optimizer: AdamW, saved: dict, saved_names: list[list[str]], rate: float,
) -> None:
    fresh = optimizer.state_dict()
    if (not isinstance(saved, dict) or saved.keys() != fresh.keys() or not isinstance(saved["state"], dict)
            or not isinstance(saved["param_groups"], list) or len(saved["param_groups"]) != len(fresh["param_groups"])
            or saved_names != _group_names(model, optimizer)):
        raise ValueError("Incompatible AdamW state or parameter grouping.")
    for group, reference in zip(saved["param_groups"], fresh["param_groups"], strict=True):
        reference.setdefault("initial_lr", reference["lr"])
        if (not isinstance(group, dict) or group.keys() != reference.keys()
                or group.get("params") != reference["params"] or group.get("lr") != rate
                or any(group[key] != reference[key] for key in reference if key != "lr")):
            raise ValueError("Incompatible AdamW parameter groups or settings.")
    _check_moments(saved, saved_names, dict(model.named_parameters()))


def _check_moments(saved: dict, group_names: list[list[str]], model_state: Mapping[str, Tensor]) -> None:
    ids, bound_names = set(), set()
    if not isinstance(group_names, list) or len(group_names) != len(saved["param_groups"]):
        raise ValueError("Missing or incompatible AdamW parameter bindings.")
    for group, names in zip(saved["param_groups"], group_names, strict=True):
        if (type(names) is not list or type(group.get("params")) is not list
                or len(names) != len(group["params"])):
            raise ValueError("Invalid saved AdamW parameter group.")
        for parameter_id, name in zip(group["params"], names, strict=True):
            if (type(parameter_id) is not int or parameter_id < 0 or parameter_id in ids or type(name) is not str
                    or name not in model_state or name in bound_names):
                raise ValueError("Invalid or duplicate AdamW parameter binding.")
            ids.add(parameter_id)
            bound_names.add(name)
            if parameter_id not in saved["state"]:
                raise ValueError(f"Missing AdamW moments for {name!r}.")
            value = saved["state"][parameter_id]
            if not isinstance(value, dict) or value.keys() != {"step", "exp_avg", "exp_avg_sq"}:
                raise ValueError(f"Invalid AdamW moments for {name!r}.")
            parameter = model_state[name]
            for key, tensor in value.items():
                if not isinstance(tensor, Tensor) or not torch.isfinite(tensor).all():
                    raise ValueError(f"Invalid AdamW {key} for {name!r}.")
                if key == "step":
                    if (tensor.ndim != 0 or tensor.dtype not in (torch.float32, torch.float64)
                            or tensor.item() < 1 or not float(tensor).is_integer()):
                        raise ValueError(f"Invalid AdamW update count for {name!r}.")
                elif (tensor.shape != parameter.shape or tensor.dtype != parameter.dtype
                      or tensor.layout != parameter.layout):
                    raise ValueError(f"Incompatible AdamW {key} for {name!r}.")
    if not ids or saved["state"].keys() != ids:
        raise ValueError("AdamW state is missing or has unexpected parameters.")


def verify_training_state(run: ResolvedRunConfig, saved: dict, *, completed_epoch: int) -> None:
    """Check a serialized epoch against its own parameter bindings before offering recovery."""
    model, optimizer, rate = saved["model"], saved["optimizer"], saved["learning_rate"]
    if (not isinstance(model, dict) or not model
            or any(not isinstance(value, Tensor) or not torch.isfinite(value).all() for value in model.values())):
        raise ValueError("Missing or invalid recovery model tensors.")
    if (not isinstance(optimizer, dict) or optimizer.keys() != {"param_groups", "state"}
            or not isinstance(optimizer["state"], dict) or not isinstance(optimizer["param_groups"], list)
            or not optimizer["param_groups"]
            or any(not isinstance(group, dict) or group.get("lr") != rate for group in optimizer["param_groups"])):
        raise ValueError("Recovery AdamW state disagrees with the committed learning rate.")
    _check_moments(optimizer, saved["optimizer_groups"], model)
    check_scheduler_state(run, saved["scheduler"], completed_epoch, rate, len(optimizer["param_groups"]))
    decode_rng(saved["rng"])


def restore_training_state(
    run: ResolvedRunConfig, model: nn.Module, saved: dict, *, completed_epoch: int,
    generators: Mapping[str, torch.Generator] | None = None,
) -> tuple[AdamW, CosineAnnealingLR]:
    """Restore a fresh model on its target device, then restore RNG last."""
    optimizer = build_optimizer(run, model)
    scheduler = build_scheduler(run, optimizer)
    rate = saved["learning_rate"]
    check_scheduler_state(run, saved["scheduler"], completed_epoch, rate, len(optimizer.param_groups))
    if saved["scheduler"].keys() != scheduler.state_dict().keys():
        raise ValueError("Incompatible cosine scheduler state fields.")
    _check_optimizer_state(model, optimizer, saved["optimizer"], saved["optimizer_groups"], rate)
    rng = decode_rng(saved["rng"])
    load_model_state(run, model, saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    scheduler.load_state_dict(saved["scheduler"])
    restore_rng_state(rng, generators=generators)
    return optimizer, scheduler


def read_checkpoint(path: Path) -> dict:
    """Load a verified, trusted local state file. Integrity digests are not authentication."""
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError(f"Cannot load weights-only checkpoint {path.name}.") from error
    if not isinstance(payload, dict) or type(payload.get("schema")) is not int or payload["schema"] != CHECKPOINT_SCHEMA:
        raise ValueError("Unsupported checkpoint schema.")
    return payload
