"""Frozen AdamW, scheduler arithmetic, accumulation, and clipping."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from .config import TrainingRunConfiguration


_NORM_TYPES = (
    nn.LayerNorm,
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.GroupNorm,
    nn.InstanceNorm1d,
    nn.InstanceNorm2d,
    nn.InstanceNorm3d,
)


@dataclass(frozen=True)
class AdamWConstruction:
    optimizer: torch.optim.AdamW
    decay_parameter_names: tuple[str, ...]
    no_decay_parameter_names: tuple[str, ...]


def _normalisation_parameter_names(model: nn.Module) -> set[str]:
    names: set[str] = set()
    for module_name, module in model.named_modules():
        if isinstance(module, _NORM_TYPES):
            for local_name, _ in module.named_parameters(recurse=False):
                names.add(f"{module_name}.{local_name}" if module_name else local_name)
    return names


def build_frozen_adamw(model: nn.Module, config: TrainingRunConfiguration) -> AdamWConstruction:
    config.validate()
    norm_names = _normalisation_parameter_names(model)
    decay, no_decay = [], []
    decay_names, no_decay_names = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.endswith(".bias") or name in norm_names:
            no_decay.append(parameter)
            no_decay_names.append(name)
        else:
            decay.append(parameter)
            decay_names.append(name)
    if not decay and not no_decay:
        raise ValueError("model has no trainable parameters")
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": 0.01},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=config.learning_rate,
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    return AdamWConstruction(
        optimizer, tuple(decay_names), tuple(no_decay_names)
    )


@dataclass(frozen=True)
class PlannedSteps:
    optimizer_steps_per_epoch: int
    total_planned_optimizer_steps: int
    warmup_steps: int


def calculate_planned_steps(
    number_of_train_batches: int,
    gradient_accumulation_steps: int,
    epoch_ceiling: int,
) -> PlannedSteps:
    if min(number_of_train_batches, gradient_accumulation_steps, epoch_ceiling) <= 0:
        raise ValueError("step arithmetic inputs must be positive")
    per_epoch = math.ceil(number_of_train_batches / gradient_accumulation_steps)
    total = per_epoch * epoch_ceiling
    return PlannedSteps(per_epoch, total, math.floor(0.06 * total))


def build_linear_decay_scheduler(
    optimizer: torch.optim.Optimizer, planned: PlannedSteps
) -> torch.optim.lr_scheduler.LambdaLR:
    if planned.total_planned_optimizer_steps <= 0:
        raise ValueError("total planned optimizer steps must be positive")

    def multiplier(step: int) -> float:
        if planned.warmup_steps > 0 and step < planned.warmup_steps:
            return step / planned.warmup_steps
        remaining = planned.total_planned_optimizer_steps - step
        denominator = max(1, planned.total_planned_optimizer_steps - planned.warmup_steps)
        return max(0.0, remaining / denominator)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def backward_and_maybe_step(
    *,
    loss,
    model: nn.Module,
    optimizer,
    scheduler,
    gradient_accumulation_steps: int,
    microbatch_number: int,
    is_last_microbatch: bool,
) -> bool:
    """Execute one synthetic-testable lifecycle; caller supplies TRAIN loss only."""
    if gradient_accumulation_steps <= 0 or microbatch_number <= 0:
        raise ValueError("accumulation and microbatch numbers must be positive")
    (loss / gradient_accumulation_steps).backward()
    boundary = microbatch_number % gradient_accumulation_steps == 0 or is_last_microbatch
    if not boundary:
        return False
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, norm_type=2.0)
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return True
