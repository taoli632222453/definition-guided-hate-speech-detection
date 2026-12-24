"""Frozen BEST_ONLY checkpoint selection and early stopping state."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EpochDecision:
    improved: bool
    should_stop: bool
    best_epoch: int
    best_metric: float
    best_checkpoint_identity: str
    non_improvement_count: int


class CheckpointEarlyStoppingState:
    patience = 2
    min_delta = 0.0
    epoch_ceiling = 10

    def __init__(self) -> None:
        self.best_epoch: int | None = None
        self.best_metric: float | None = None
        self.best_checkpoint_identity: str | None = None
        self.non_improvement_count = 0
        self.last_epoch = 0
        self.history: list[dict[str, object]] = []

    def observe(self, epoch: int, validation_macro_f1: float, checkpoint_identity: str) -> EpochDecision:
        if type(epoch) is not int or not 1 <= epoch <= self.epoch_ceiling:
            raise ValueError("epoch must be in frozen range 1..10")
        if epoch != self.last_epoch + 1:
            raise ValueError("completed validation epochs must be observed sequentially")
        if not checkpoint_identity:
            raise ValueError("checkpoint identity must be non-empty")
        self.last_epoch = epoch
        improved = self.best_metric is None or validation_macro_f1 > self.best_metric + self.min_delta
        if improved:
            self.best_epoch = epoch
            self.best_metric = validation_macro_f1
            self.best_checkpoint_identity = checkpoint_identity
            self.non_improvement_count = 0
        else:
            self.non_improvement_count += 1
        should_stop = (
            self.non_improvement_count >= self.patience or epoch >= self.epoch_ceiling
        )
        self.history.append({
            "epoch": epoch,
            "validation_macro_f1": validation_macro_f1,
            "candidate_checkpoint_identity": checkpoint_identity,
            "improved": improved,
            "non_improvement_count": self.non_improvement_count,
            "should_stop": should_stop,
        })
        return EpochDecision(
            improved=improved,
            should_stop=should_stop,
            best_epoch=self.best_epoch,
            best_metric=self.best_metric,
            best_checkpoint_identity=self.best_checkpoint_identity,
            non_improvement_count=self.non_improvement_count,
        )

    def final_checkpoint_identity(self) -> str:
        if self.best_checkpoint_identity is None:
            raise RuntimeError("No completed VALIDATION result established a best checkpoint")
        return self.best_checkpoint_identity
