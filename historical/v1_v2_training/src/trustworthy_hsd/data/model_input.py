"""Backbone-agnostic model-input views of validated frozen records."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from trustworthy_hsd.data.frozen_dataset import (
    AccessPurpose,
    FrozenDatasetAccess,
    FrozenDatasetError,
    FrozenRecord,
)


_CORE_FROZEN_FIELDS = {
    "dataset", "sample_id", "text_raw", "text_clean", "label", "split",
}
_MODEL_INPUT_PURPOSES = {
    AccessPurpose.TRAIN: "train",
    AccessPurpose.VALIDATION: "val",
}


@dataclass(frozen=True)
class TextClassificationExample:
    """Immutable text example with only frozen, model-independent information."""

    sample_id: str
    text: str
    label: int
    dataset: str
    split: str
    auxiliary_metadata: Mapping[str, Any]

    @property
    def dimension_targets(self) -> Mapping[str, Any]:
        return MappingProxyType({name: self.auxiliary_metadata[name] for name in ("d1", "d2", "d3")})

    @property
    def dimension_masks(self) -> Mapping[str, Any]:
        return MappingProxyType({name: self.auxiliary_metadata[f"{name}_mask"] for name in ("d1", "d2", "d3")})

    @property
    def dimension_sources(self) -> Mapping[str, Any]:
        return MappingProxyType({name: self.auxiliary_metadata[f"{name}_source"] for name in ("d1", "d2", "d3")})

    @property
    def fairness_metadata(self) -> Mapping[str, Any] | None:
        values = {key: value for key, value in self.auxiliary_metadata.items() if key.startswith("group_")}
        return MappingProxyType(values) if values else None

    @property
    def rationale_evidence_metadata(self) -> Mapping[str, Any] | None:
        values = {
            key: value for key, value in self.auxiliary_metadata.items()
            if "rationale" in key or "evidence" in key
        }
        return MappingProxyType(values) if values else None


@dataclass(frozen=True)
class SafeExampleSummary:
    """Structural example summary that deliberately excludes raw text."""

    sample_id: str
    dataset: str
    split: str
    label: int
    text_length: int
    auxiliary_field_names: tuple[str, ...]
    dimension_mask_present: bool
    fairness_metadata_present: bool
    rationale_metadata_present: bool


def from_frozen_record(record: FrozenRecord) -> TextClassificationExample:
    """Adapt one record produced by the validated frozen-data access layer."""
    if not isinstance(record, FrozenRecord):
        raise TypeError("record must be a FrozenRecord from FrozenDatasetAccess")
    auxiliary = {
        key: value for key, value in record.fields.items() if key not in _CORE_FROZEN_FIELDS
    }
    return TextClassificationExample(
        sample_id=record.sample_id,
        text=record.text,
        label=record.label,
        dataset=record.dataset,
        split=record.split,
        auxiliary_metadata=MappingProxyType(auxiliary),
    )


def iter_text_examples(
    access: FrozenDatasetAccess,
    dataset: str,
    split: str,
    purpose: AccessPurpose,
) -> Iterator[TextClassificationExample]:
    """Iterate an authorized train or validation split in frozen manifest order."""
    expected_split = _MODEL_INPUT_PURPOSES.get(purpose)
    if expected_split is None:
        raise FrozenDatasetError(
            "Model-input iteration permits only TRAIN or VALIDATION purpose"
        )
    if split != expected_split:
        raise FrozenDatasetError(
            f"Purpose {purpose.name} may access only {expected_split!r}, not {split!r}"
        )
    return (from_frozen_record(record) for record in access.load(dataset, split, purpose))


def safe_example_summary(example: TextClassificationExample) -> SafeExampleSummary:
    """Return non-textual structure suitable for diagnostic output."""
    evidence = example.rationale_evidence_metadata
    return SafeExampleSummary(
        sample_id=example.sample_id,
        dataset=example.dataset,
        split=example.split,
        label=example.label,
        text_length=len(example.text),
        auxiliary_field_names=tuple(sorted(example.auxiliary_metadata)),
        dimension_mask_present=all(
            name in example.auxiliary_metadata for name in ("d1_mask", "d2_mask", "d3_mask")
        ),
        fairness_metadata_present=example.fairness_metadata is not None,
        rationale_metadata_present=evidence is not None,
    )
