"""Strict configuration schema for one frozen-policy RoBERTa training run."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from trustworthy_hsd.models.roberta_baseline import (
    ROBERTA_BASE_CHECKPOINT,
    ROBERTA_BASE_REVISION,
)
from trustworthy_hsd.tokenization.roberta import (
    ROBERTA_BASE_TOKENIZER_ID,
    ROBERTA_BASE_TOKENIZER_REVISION,
)


FROZEN_EFFECTIVE_BATCH_SIZE = 32
FROZEN_EPOCH_CEILING = 10
FROZEN_LR_CANDIDATES = (1e-5, 2e-5, 3e-5)


@dataclass(frozen=True)
class TrainingRunConfiguration:
    """Every runtime/research value is explicit; there are no silent defaults."""

    run_id: str
    output_dir: Path
    backbone: str
    checkpoint: str
    revision: str
    tokenizer_identity: str
    tokenizer_revision: str
    dataset: str
    run_seed: int
    learning_rate: float
    per_device_batch_size: int
    gradient_accumulation_steps: int
    effective_batch_size: int
    epoch_ceiling: int
    optimizer_name: str
    adamw_beta1: float
    adamw_beta2: float
    adamw_epsilon: float
    weight_decay: float
    scheduler_name: str
    warmup_ratio: float
    gradient_clipping_enabled: bool
    gradient_clip_norm_type: float
    max_grad_norm: float
    precision: str
    device: str
    num_workers: int
    deterministic_execution: str

    def validate(self) -> None:
        expected = {
            "backbone": "RoBERTa",
            "checkpoint": ROBERTA_BASE_CHECKPOINT,
            "revision": ROBERTA_BASE_REVISION,
            "tokenizer_identity": ROBERTA_BASE_TOKENIZER_ID,
            "tokenizer_revision": ROBERTA_BASE_TOKENIZER_REVISION,
            "effective_batch_size": FROZEN_EFFECTIVE_BATCH_SIZE,
            "epoch_ceiling": FROZEN_EPOCH_CEILING,
            "optimizer_name": "AdamW",
            "adamw_beta1": 0.9,
            "adamw_beta2": 0.999,
            "adamw_epsilon": 1e-8,
            "weight_decay": 0.01,
            "scheduler_name": "LINEAR_DECAY_TO_ZERO",
            "warmup_ratio": 0.06,
            "gradient_clipping_enabled": True,
            "gradient_clip_norm_type": 2.0,
            "max_grad_norm": 1.0,
            "precision": "FP32",
            "deterministic_execution": "STRICT_REPRODUCIBILITY",
        }
        for field, value in expected.items():
            if getattr(self, field) != value:
                raise ValueError(f"{field} must equal frozen value {value!r}")
        if not self.run_id.strip() or not str(self.output_dir).strip():
            raise ValueError("run_id and output_dir identity must be non-empty")
        if not self.dataset.strip():
            raise ValueError("dataset must be explicitly supplied")
        if type(self.run_seed) is not int or self.run_seed < 0:
            raise ValueError("run_seed must be a non-negative integer")
        if type(self.learning_rate) not in (int, float) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be explicitly supplied and positive")
        for field in ("per_device_batch_size", "gradient_accumulation_steps"):
            value = getattr(self, field)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{field} must be an explicitly supplied positive integer")
        realised = self.per_device_batch_size * self.gradient_accumulation_steps
        if realised != FROZEN_EFFECTIVE_BATCH_SIZE:
            raise ValueError(
                "per_device_batch_size * gradient_accumulation_steps must equal "
                "frozen effective batch size 32"
            )
        if type(self.num_workers) is not int or self.num_workers < 0:
            raise ValueError("num_workers must be an explicitly supplied non-negative integer")
        if self.device not in ("cpu", "mps", "cuda"):
            raise ValueError("device must be explicitly one of: cpu, mps, cuda")

    def as_serializable_dict(self) -> dict[str, object]:
        values = asdict(self)
        values["output_dir"] = str(self.output_dir)
        return values
