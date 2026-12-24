"""Training prerequisites only; this module contains no training loop."""

from __future__ import annotations

import random
from collections.abc import Iterable
from dataclasses import dataclass

import torch

from .losses import (
    TwoClassWeightedCrossEntropyLoss,
    build_main_classification_loss,
    count_authorised_train_labels,
)


@dataclass(frozen=True)
class RequiredTrainingConfiguration:
    """All unresolved choices are mandatory and deliberately have no defaults."""

    seed: int
    learning_rate: float
    batch_size: int
    epochs: int
    optimizer_name: str
    weight_decay: float
    warmup: float
    checkpoint_selection_rule: str
    early_stopping_rule: str


def prepare_main_classification_loss(
    authorised_train_examples: Iterable[object],
) -> TwoClassWeightedCrossEntropyLoss:
    """Prepare the explicit frozen main loss without executing any training."""
    counts = count_authorised_train_labels(authorised_train_examples)
    return build_main_classification_loss(counts)


def set_reproducibility_seed(seed: int) -> None:
    """Apply an explicitly supplied G1 seed; never select one here."""
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be an explicitly supplied non-negative integer")
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def resolve_device(requested: str) -> torch.device:
    """Resolve an explicit device without silently selecting training hardware."""
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    raise RuntimeError(f"Requested device {requested!r} is unavailable or unsupported")
