"""Pure RoBERTa binary baseline with no training or auxiliary heads."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, PreTrainedModel

from trustworthy_hsd.data.frozen_dataset import FrozenDatasetError
from trustworthy_hsd.tokenization.roberta import (
    ROBERTA_BASE_TOKENIZER_ID,
    ROBERTA_BASE_TOKENIZER_REVISION,
    TokenizedTextExample,
)


ROBERTA_BASE_CHECKPOINT = ROBERTA_BASE_TOKENIZER_ID
ROBERTA_BASE_REVISION = ROBERTA_BASE_TOKENIZER_REVISION
NUM_LABELS = 2
ID2LABEL = MappingProxyType({0: "non-hate", 1: "hate"})
LABEL2ID = MappingProxyType({"non-hate": 0, "hate": 1})
FORMAL_MAX_LENGTH = 256
ROBERTA_PADDING_TOKEN_ID = 1


def validate_label_mapping(
    id2label: Mapping[int, str], label2id: Mapping[str, int]
) -> None:
    """Fail loudly unless the exact frozen binary semantics are present."""
    if dict(id2label) != dict(ID2LABEL) or dict(label2id) != dict(LABEL2ID):
        raise ValueError(
            "Expected exact binary mapping 0=non-hate and 1=hate"
        )


def validate_roberta_baseline(model: PreTrainedModel) -> None:
    """Validate identity and classification configuration after loading."""
    config = model.config
    if getattr(config, "model_type", None) != "roberta":
        raise ValueError(f"Expected model_type='roberta', got {config.model_type!r}")
    if getattr(config, "num_labels", None) != NUM_LABELS:
        raise ValueError(f"Expected num_labels=2, got {config.num_labels!r}")
    validate_label_mapping(config.id2label, config.label2id)
    if type(model).__name__ != "RobertaForSequenceClassification":
        raise ValueError(
            "Expected RobertaForSequenceClassification, "
            f"got {type(model).__name__}"
        )


def load_roberta_baseline() -> PreTrainedModel:
    """Load only the exact approved checkpoint as a two-label classifier."""
    model = AutoModelForSequenceClassification.from_pretrained(
        ROBERTA_BASE_CHECKPOINT,
        revision=ROBERTA_BASE_REVISION,
        num_labels=NUM_LABELS,
        id2label=dict(ID2LABEL),
        label2id=dict(LABEL2ID),
    )
    validate_roberta_baseline(model)
    return model


@dataclass(frozen=True)
class BaselineBatch:
    """Model tensors plus immutable identities and audit metadata."""

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor
    sample_ids: tuple[str, ...]
    datasets: tuple[str, ...]
    splits: tuple[str, ...]
    auxiliary_metadata: tuple[Mapping[str, Any], ...]

    def model_inputs(self) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.input_ids,
            "attention_mask": self.attention_mask,
            "labels": self.labels,
        }


class RoBERTaDynamicPaddingCollator:
    """Pad to the current batch maximum without fabricating token type IDs."""

    max_length = FORMAL_MAX_LENGTH
    padding_token_id = ROBERTA_PADDING_TOKEN_ID

    def __call__(self, examples: Sequence[TokenizedTextExample]) -> BaselineBatch:
        if not examples:
            raise ValueError("Cannot collate an empty batch")
        for item in examples:
            if not isinstance(item, TokenizedTextExample):
                raise TypeError("All batch items must be TokenizedTextExample objects")
            if item.token_type_ids is not None:
                raise ValueError("token_type_ids must not be supplied or fabricated")
            if len(item.input_ids) != len(item.attention_mask):
                raise ValueError("input_ids and attention_mask lengths must match")
            if len(item.input_ids) > self.max_length:
                raise ValueError(
                    f"Tokenized input length {len(item.input_ids)} exceeds frozen max_length=256"
                )
            if item.label not in (0, 1):
                raise ValueError("Labels must use the frozen binary values 0 or 1")

        padded_length = max(len(item.input_ids) for item in examples)
        input_ids = []
        attention_masks = []
        for item in examples:
            padding = padded_length - len(item.input_ids)
            input_ids.append(item.input_ids + (self.padding_token_id,) * padding)
            attention_masks.append(item.attention_mask + (0,) * padding)

        return BaselineBatch(
            input_ids=torch.tensor(input_ids, dtype=torch.long),
            attention_mask=torch.tensor(attention_masks, dtype=torch.long),
            labels=torch.tensor([item.label for item in examples], dtype=torch.long),
            sample_ids=tuple(item.sample_id for item in examples),
            datasets=tuple(item.dataset for item in examples),
            splits=tuple(item.split for item in examples),
            auxiliary_metadata=tuple(item.auxiliary_metadata for item in examples),
        )


@dataclass(frozen=True)
class ForwardVerification:
    """Structural results only; contains no logits or predicted labels."""

    batch_size: int
    padded_input_shape: tuple[int, int]
    logits_shape: tuple[int, int]
    device: str


def verify_train_forward(
    model: PreTrainedModel,
    batch: BaselineBatch,
    *,
    device: torch.device | str = "cpu",
) -> ForwardVerification:
    """Run an eval/no-grad interface check restricted to TRAIN examples."""
    if any(split != "train" for split in batch.splits):
        raise FrozenDatasetError(
            "Forward development verification permits TRAIN examples only"
        )
    resolved_device = torch.device(device)
    model.to(resolved_device)
    model.eval()
    inputs = {
        name: tensor.to(resolved_device)
        for name, tensor in batch.model_inputs().items()
    }
    with torch.no_grad():
        logits = model(**inputs).logits
    expected_shape = (len(batch.sample_ids), NUM_LABELS)
    if tuple(logits.shape) != expected_shape:
        raise RuntimeError(
            f"Expected logits shape {expected_shape}, got {tuple(logits.shape)}"
        )
    return ForwardVerification(
        batch_size=len(batch.sample_ids),
        padded_input_shape=tuple(batch.input_ids.shape),
        logits_shape=tuple(logits.shape),
        device=str(resolved_device),
    )
