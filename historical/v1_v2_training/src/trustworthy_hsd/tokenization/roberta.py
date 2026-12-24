"""Minimal tokenizer layer for the frozen RoBERTa baseline.

This module consumes only G3.4 ``TextClassificationExample`` objects. It does
not read frozen files, instantiate a model, or select a formal sequence length.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

from transformers import AutoTokenizer, PreTrainedTokenizerBase

from trustworthy_hsd.data.frozen_dataset import FrozenDatasetError
from trustworthy_hsd.data.model_input import TextClassificationExample


ROBERTA_BASE_TOKENIZER_ID = "FacebookAI/roberta-base"
ROBERTA_BASE_TOKENIZER_REVISION = "e2da8e2f811d1448a5b465c236feacd80ffbac7b"
Padding = Literal[False, "max_length"]


@dataclass(frozen=True)
class TokenizedTextExample:
    """Immutable RoBERTa inputs retaining source identity and metadata."""

    sample_id: str
    dataset: str
    split: str
    label: int
    input_ids: tuple[int, ...]
    attention_mask: tuple[int, ...]
    token_type_ids: tuple[int, ...] | None
    auxiliary_metadata: Mapping[str, Any]


class RoBERTaTokenizer:
    """Load and apply exactly the frozen RoBERTa tokenizer identity."""

    identifier = ROBERTA_BASE_TOKENIZER_ID

    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:
        if not isinstance(tokenizer, PreTrainedTokenizerBase):
            raise TypeError("tokenizer must be a Hugging Face PreTrainedTokenizerBase")
        if "RobertaTokenizer" not in type(tokenizer).__name__:
            raise ValueError(
                f"Expected a RoBERTa tokenizer, got {type(tokenizer).__name__}"
            )
        self._tokenizer = tokenizer

    @classmethod
    def from_pretrained(cls) -> "RoBERTaTokenizer":
        """Load tokenizer assets only; no AutoModel API is called."""
        return cls(AutoTokenizer.from_pretrained(
            ROBERTA_BASE_TOKENIZER_ID,
            revision=ROBERTA_BASE_TOKENIZER_REVISION,
        ))

    @property
    def tokenizer(self) -> PreTrainedTokenizerBase:
        return self._tokenizer

    def tokenize(
        self,
        example: TextClassificationExample,
        *,
        truncation: bool = False,
        max_length: int | None = None,
        padding: Padding = False,
    ) -> TokenizedTextExample:
        """Tokenize one already-authorized example without preprocessing it."""
        if not isinstance(example, TextClassificationExample):
            raise TypeError("example must be a TextClassificationExample")
        if not isinstance(example.text, str) or not example.text.strip():
            raise ValueError("example.text must be a non-empty string")
        if type(truncation) is not bool:
            raise TypeError("truncation must be a boolean")
        if max_length is not None and (type(max_length) is not int or max_length <= 0):
            raise ValueError("max_length must be a positive integer")
        if truncation and max_length is None:
            raise ValueError(
                "max_length is required when truncation is requested; "
                "G1 does not freeze a formal max_length"
            )
        if padding not in (False, "max_length"):
            raise ValueError("padding must be False or 'max_length'")
        if padding == "max_length" and max_length is None:
            raise ValueError("max_length is required for padding='max_length'")

        encoded = self._tokenizer(
            example.text,
            add_special_tokens=True,
            truncation=truncation,
            max_length=max_length,
            padding=padding,
            return_attention_mask=True,
        )
        token_type_ids = encoded.get("token_type_ids")
        return TokenizedTextExample(
            sample_id=example.sample_id,
            dataset=example.dataset,
            split=example.split,
            label=example.label,
            input_ids=tuple(encoded["input_ids"]),
            attention_mask=tuple(encoded["attention_mask"]),
            token_type_ids=(tuple(token_type_ids) if token_type_ids is not None else None),
            auxiliary_metadata=MappingProxyType(dict(example.auxiliary_metadata)),
        )


def tokenize_development_examples(
    layer: RoBERTaTokenizer,
    examples: Sequence[TextClassificationExample],
    *,
    truncation: bool = False,
    max_length: int | None = None,
    padding: Padding = False,
) -> tuple[TokenizedTextExample, ...]:
    """Tokenize a TRAIN/VALIDATION development subset while rejecting TEST."""
    for example in examples:
        if example.split not in ("train", "val"):
            raise FrozenDatasetError(
                "Development tokenization permits only TRAIN or VALIDATION examples"
            )
    return tuple(
        layer.tokenize(
            example,
            truncation=truncation,
            max_length=max_length,
            padding=padding,
        )
        for example in examples
    )
