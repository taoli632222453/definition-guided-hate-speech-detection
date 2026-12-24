"""Frozen main binary-classification loss and TRAIN-only class weighting."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch
from torch import nn


NUM_BINARY_CLASSES = 2
FROZEN_LABELS = (0, 1)
FROZEN_LABEL_MAPPING = {0: "non-hate", 1: "hate"}
FORMAL_LOSS_REDUCTION = "mean"


@dataclass(frozen=True)
class BinaryClassCounts:
    """Immutable counts for one complete authorised TRAIN population."""

    class_0: int
    class_1: int

    def __post_init__(self) -> None:
        if type(self.class_0) is not int or type(self.class_1) is not int:
            raise TypeError("Binary class counts must be integers")
        if self.class_0 < 0 or self.class_1 < 0:
            raise ValueError("Binary class counts must not be negative")
        if self.class_0 + self.class_1 == 0:
            raise ValueError("The authorised TRAIN population must not be empty")
        if self.class_0 == 0 or self.class_1 == 0:
            raise ValueError(
                "Both binary classes must occur in the authorised TRAIN population"
            )

    @property
    def total(self) -> int:
        return self.class_0 + self.class_1


def count_authorised_train_labels(examples: Iterable[object]) -> BinaryClassCounts:
    """Count immutable examples, rejecting every non-TRAIN split and invalid label."""
    class_0 = 0
    class_1 = 0
    for example in examples:
        split = getattr(example, "split", None)
        if split != "train":
            raise ValueError(
                "Class weights may be estimated only from authorised TRAIN examples"
            )
        label = getattr(example, "label", None)
        if type(label) is not int or label not in FROZEN_LABELS:
            raise ValueError("Binary labels must be exact integers in {0,1}")
        if label == 0:
            class_0 += 1
        else:
            class_1 += 1
    return BinaryClassCounts(class_0=class_0, class_1=class_1)


def compute_class_weights(counts: BinaryClassCounts) -> tuple[float, float]:
    """Return weights in frozen [non-hate 0, hate 1] order."""
    if not isinstance(counts, BinaryClassCounts):
        raise TypeError("counts must be BinaryClassCounts")
    total = counts.total
    return (
        total / (NUM_BINARY_CLASSES * counts.class_0),
        total / (NUM_BINARY_CLASSES * counts.class_1),
    )


class TwoClassWeightedCrossEntropyLoss(nn.Module):
    """Validated two-logit facade over the frozen weighted CrossEntropyLoss."""

    def __init__(self, class_weights: Sequence[float]) -> None:
        super().__init__()
        if len(class_weights) != NUM_BINARY_CLASSES:
            raise ValueError("class_weights must contain exactly [w0, w1]")
        weight = torch.tensor(tuple(class_weights), dtype=torch.float32)
        if not torch.isfinite(weight).all() or not torch.all(weight > 0):
            raise ValueError("class_weights must be finite and strictly positive")
        self.loss = nn.CrossEntropyLoss(
            weight=weight,
            reduction=FORMAL_LOSS_REDUCTION,
        )

    @property
    def weight(self) -> torch.Tensor:
        return self.loss.weight

    @property
    def reduction(self) -> str:
        return self.loss.reduction

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 2 or logits.shape[1] != NUM_BINARY_CLASSES:
            raise ValueError("Formal main-loss logits must have shape [batch_size, 2]")
        if labels.ndim != 1 or labels.shape[0] != logits.shape[0]:
            raise ValueError("Labels must have shape [batch_size]")
        if labels.dtype not in (torch.int64, torch.long):
            raise ValueError("Labels must be integer class indices")
        if labels.numel() and not torch.all((labels == 0) | (labels == 1)):
            raise ValueError("Binary labels must be in {0,1}")
        return self.loss(logits, labels)


def build_main_classification_loss(
    counts: BinaryClassCounts,
) -> TwoClassWeightedCrossEntropyLoss:
    """Construct the approved fixed-weight formal main loss once per condition."""
    return TwoClassWeightedCrossEntropyLoss(compute_class_weights(counts))
