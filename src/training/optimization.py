"""Factories for the approved AdamW and cosine-scheduling policy."""

from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from .config import ResolvedRunConfig


def build_optimizer(run: ResolvedRunConfig, model: nn.Module) -> AdamW:
    """Create fresh AdamW state, with deterministic and disjoint parameter groups."""
    decay_by_id: dict[int, bool] = {}
    for module_name, module in model.named_modules():
        for name, parameter in module.named_parameters(recurse=False, remove_duplicate=False):
            if not parameter.requires_grad:
                continue
            if name == "bias" and parameter is getattr(module, "bias", None):
                decay = False
            elif (name == "weight" and isinstance(module, (nn.Conv2d, nn.Linear, nn.GroupNorm))
                  and parameter is module.weight):
                decay = not isinstance(module, nn.GroupNorm)
            else:
                raise ValueError(f"No approved weight-decay policy for {module_name or '<root>'}.{name}.")

            if decay_by_id.setdefault(id(parameter), decay) != decay:
                raise ValueError("A shared trainable parameter has conflicting weight-decay assignments.")

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise ValueError("AdamW requires at least one trainable parameter.")
    if {id(parameter) for parameter in trainable} != decay_by_id.keys():
        raise ValueError("Weight-decay classification must cover every trainable parameter.")

    settings = run.common.optimizer
    groups = [
        {"params": [p for p in trainable if decay_by_id[id(p)]], "weight_decay": settings.weight_decay},
        {"params": [p for p in trainable if not decay_by_id[id(p)]], "weight_decay": settings.no_decay_weight},
    ]
    return AdamW(
        groups, lr=settings.learning_rate, betas=(settings.beta1, settings.beta2),
        eps=settings.epsilon, weight_decay=settings.weight_decay, amsgrad=settings.amsgrad,
    )


def build_scheduler(run: ResolvedRunConfig, optimizer: AdamW) -> CosineAnnealingLR:
    """Construct the schedule for a fresh optimizer. Step after each completed epoch.

    Epoch 1 uses the initial LR. Its post-epoch step sets the LR for epoch 2.
    The post-epoch step at T_max reaches eta_min. Restore saved state after
    constructing the optimizer and scheduler when resuming.
    """
    initial_lr = run.common.optimizer.learning_rate
    if not isinstance(optimizer, AdamW) or any(
        group["lr"] != initial_lr or group.get("initial_lr", initial_lr) != initial_lr
        for group in optimizer.param_groups
    ):
        raise ValueError(f"Cosine scheduling requires a fresh AdamW optimizer with initial LR {initial_lr}.")
    return CosineAnnealingLR(optimizer, T_max=run.t_max, eta_min=run.common.scheduler.minimum_learning_rate)
