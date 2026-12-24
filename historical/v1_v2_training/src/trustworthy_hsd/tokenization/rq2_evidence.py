"""Development-only frozen-word to RoBERTa-subword rationale alignment for RQ2."""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import torch

from trustworthy_hsd.data.frozen_dataset import FrozenDatasetError
from trustworthy_hsd.data.model_input import TextClassificationExample
from trustworthy_hsd.tokenization.roberta import RoBERTaTokenizer, TokenizedTextExample


_URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)\S+")
_MENTION_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_]+")
_WS_RE = re.compile(r"\s+")


def frozen_minimal_clean(value: str) -> str:
    """The G2 frozen minimal-clean transform, repeated here only for validation."""
    text = _WS_RE.sub(" ", value).strip()
    return _WS_RE.sub(" ", _MENTION_RE.sub("<USER>", _URL_RE.sub("<URL>", text))).strip()


@dataclass(frozen=True)
class RQ2RationaleAlignment:
    """Per-model-token metadata required for V2 loss and later word evaluation."""

    word_tokens: tuple[str, ...]
    word_indices: tuple[int | None, ...]
    rationale_targets: tuple[int, ...]
    evidence_mask: tuple[int, ...]
    rationale_eligible: bool


def _word_spans(post_tokens: Sequence[object], text_clean: str) -> tuple[tuple[str, ...], tuple[tuple[int, int], ...]]:
    if not post_tokens or any(not isinstance(token, str) or not token for token in post_tokens):
        raise ValueError("post_tokens must be non-empty frozen strings")
    original_words = tuple(post_tokens)
    words = tuple(frozen_minimal_clean(token) for token in original_words)
    if any(not word for word in words):
        raise ValueError("post_tokens must remain non-empty after frozen cleaning")
    reconstructed = " ".join(words)
    if reconstructed != text_clean:
        raise ValueError("post_tokens frozen-clean reconstruction must equal text_clean")
    starts, cursor = [], 0
    for word in words:
        starts.append((cursor, cursor + len(word)))
        cursor += len(word) + 1
    return original_words, tuple(starts)


def _eligible(label: int, metadata: Mapping[str, Any], word_count: int) -> tuple[bool, tuple[int, ...]]:
    if label not in (0, 1):
        raise ValueError("label must be binary")
    required = ("rationale_gold_majority", "rationale_mask", "rationale_status")
    if any(key not in metadata for key in required):
        raise ValueError("HateXplain rationale fields are required for RQ2 evidence alignment")
    if metadata["rationale_mask"] not in (0, 1):
        raise ValueError("rationale_mask must be binary")
    # rationale_mask is the frozen G2 attestation of valid-mask count and majority positivity.
    if label != 1 or metadata["rationale_mask"] != 1:
        # Ineligible examples remain available to the classifier, but contribute
        # no rationale/evidence supervision. Their frozen majority may be None.
        return False, (0,) * word_count
    gold_value = metadata["rationale_gold_majority"]
    if gold_value is None:
        raise ValueError("eligible rationale supervision requires rationale_gold_majority")
    gold = tuple(gold_value)
    if len(gold) != word_count or any(type(value) is not int or value not in (0, 1) for value in gold):
        raise ValueError("rationale_gold_majority must be a binary post_tokens-length sequence")
    if not any(gold):
        raise ValueError("eligible rationale supervision requires a positive rationale_gold_majority")
    return True, gold


def align_rationale_to_subwords(
    *,
    label: int,
    metadata: Mapping[str, Any],
    input_ids: Sequence[int],
    attention_mask: Sequence[int],
    offset_mapping: Sequence[Sequence[int]],
    special_token_ids: Sequence[int],
) -> RQ2RationaleAlignment:
    """Map non-special offset spans to the unique frozen cleaned word span."""
    if not (len(input_ids) == len(attention_mask) == len(offset_mapping)):
        raise ValueError("token inputs, attention mask, and offsets must have equal length")
    if "post_tokens" not in metadata:
        raise ValueError("post_tokens is required for RQ2 word/subword alignment")
    words, spans = _word_spans(metadata["post_tokens"], metadata.get("text_clean", ""))
    eligible, gold = _eligible(label, metadata, len(words))
    word_indices, targets, mask = [], [], []
    special = set(special_token_ids)
    for token_id, attended, offset in zip(input_ids, attention_mask, offset_mapping):
        start, end = int(offset[0]), int(offset[1])
        matches = [index for index, (left, right) in enumerate(spans) if start < right and end > left]
        word_index = matches[0] if len(matches) == 1 and start < end else None
        usable = int(bool(eligible and attended == 1 and token_id not in special and word_index is not None))
        word_indices.append(word_index)
        targets.append(gold[word_index] if word_index is not None else 0)
        mask.append(usable)
    return RQ2RationaleAlignment(words, tuple(word_indices), tuple(targets), tuple(mask), eligible)


def tokenize_rq2_development_example(layer: RoBERTaTokenizer, example: TextClassificationExample, *, truncation: bool = True, max_length: int = 256) -> TokenizedTextExample:
    """Tokenize TRAIN/VALIDATION only and retain immutable RQ2 alignment metadata."""
    if example.split not in ("train", "val"):
        raise FrozenDatasetError("RQ2 development tokenization permits only TRAIN or VALIDATION examples")
    if not getattr(layer.tokenizer, "is_fast", False):
        raise TypeError("RQ2 offset alignment requires the frozen fast RoBERTa tokenizer")
    encoded = layer.tokenizer(example.text, add_special_tokens=True, truncation=truncation, max_length=max_length,
                              padding=False, return_attention_mask=True, return_offsets_mapping=True)
    metadata = dict(example.auxiliary_metadata)
    metadata["text_clean"] = example.text
    alignment = align_rationale_to_subwords(label=example.label, metadata=metadata,
        input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"],
        offset_mapping=encoded["offset_mapping"], special_token_ids=layer.tokenizer.all_special_ids)
    metadata["rq2_rationale_alignment"] = alignment
    return TokenizedTextExample(example.sample_id, example.dataset, example.split, example.label,
        tuple(encoded["input_ids"]), tuple(encoded["attention_mask"]), None, MappingProxyType(metadata))


def evidence_tensors_from_metadata(metadata: Sequence[Mapping[str, Any]], sequence_length: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad stored alignment targets/masks exactly to a dynamic batch length."""
    targets, masks = [], []
    for row in metadata:
        alignment = row.get("rq2_rationale_alignment")
        if not isinstance(alignment, RQ2RationaleAlignment):
            raise ValueError("RQ2 rationale alignment metadata is required")
        if len(alignment.rationale_targets) > sequence_length:
            raise ValueError("alignment length exceeds dynamic batch length")
        padding = sequence_length - len(alignment.rationale_targets)
        targets.append(alignment.rationale_targets + (0,) * padding)
        masks.append(alignment.evidence_mask + (0,) * padding)
    return torch.tensor(targets, dtype=torch.float), torch.tensor(masks, dtype=torch.long)
