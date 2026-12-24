"""Small, split-aware, read-only access layer for the frozen G2 datasets."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable

from trustworthy_hsd.validation.g2_frozen import (
    FROZEN_EXPECTATIONS,
    DatasetExpectation,
    ValidationError,
    ValidationResult,
    validate_g2_frozen,
)


class FrozenDatasetError(RuntimeError):
    """Raised when a frozen dataset cannot be accessed safely."""


class AccessPurpose(str, Enum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST_EVALUATION = "test_evaluation"


_PURPOSE_SPLIT = {
    AccessPurpose.TRAIN: "train",
    AccessPurpose.VALIDATION: "val",
    AccessPurpose.TEST_EVALUATION: "test",
}
_SPLITS = ("train", "val", "test")


def supported_datasets() -> tuple[str, ...]:
    """Return the exact frozen primary dataset names."""
    return tuple(FROZEN_EXPECTATIONS)


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


@dataclass(frozen=True)
class FrozenRecord:
    """Immutable normalized view retaining every original frozen field."""

    sample_id: str
    text: str
    label: int
    dataset: str
    split: str
    fields: Mapping[str, Any]

    @classmethod
    def from_dict(cls, record: dict[str, Any], *, split: str) -> "FrozenRecord":
        return cls(
            sample_id=record["sample_id"],
            text=record["text_clean"],
            label=record["label"],
            dataset=record["dataset"],
            split=split,
            fields=_freeze(record),
        )


@dataclass(frozen=True)
class SplitSummary:
    dataset: str
    split: str
    total: int
    binary_label_counts: Mapping[int, int]


class FrozenDatasetSplit(Sequence[FrozenRecord]):
    """An immutable collection containing one explicitly authorized split."""

    def __init__(self, dataset: str, split: str, records: Sequence[FrozenRecord]) -> None:
        self._dataset = dataset
        self._split = split
        self._records = tuple(records)
        self._by_id = MappingProxyType({record.sample_id: record for record in records})

    @property
    def dataset(self) -> str:
        return self._dataset

    @property
    def split(self) -> str:
        return self._split

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int | slice) -> FrozenRecord | tuple[FrozenRecord, ...]:
        return self._records[index]

    def __iter__(self) -> Iterator[FrozenRecord]:
        return iter(self._records)

    def get(self, sample_id: str) -> FrozenRecord:
        """Retrieve an ID only from this already-authorized split."""
        try:
            return self._by_id[sample_id]
        except KeyError as exc:
            raise KeyError(
                f"Sample ID {sample_id!r} is not present in authorized "
                f"split {self.dataset}/{self.split}"
            ) from exc

    def summary(self) -> SplitSummary:
        counts = Counter(record.label for record in self._records)
        return SplitSummary(
            self.dataset,
            self.split,
            len(self),
            MappingProxyType({0: counts[0], 1: counts[1]}),
        )


class FrozenDatasetAccess:
    """Validate a G2 package once, then expose purpose-guarded split access."""

    def __init__(
        self,
        root: str | Path,
        *,
        _expectations: Mapping[str, DatasetExpectation] = FROZEN_EXPECTATIONS,
        _validator: Callable[..., ValidationResult] = validate_g2_frozen,
    ) -> None:
        self.root = Path(root)
        self._expectations = _expectations
        try:
            _validator(self.root, expectations=_expectations)
        except ValidationError as exc:
            raise FrozenDatasetError(f"Frozen G2 integrity validation failed: {exc}") from exc

    @staticmethod
    def datasets() -> tuple[str, ...]:
        return supported_datasets()

    def load(
        self,
        dataset: str,
        split: str,
        purpose: AccessPurpose,
    ) -> FrozenDatasetSplit:
        if dataset not in self._expectations:
            raise FrozenDatasetError(
                f"Unknown dataset {dataset!r}; supported datasets: {', '.join(self.datasets())}"
            )
        if split not in _SPLITS:
            raise FrozenDatasetError(
                f"Unknown split {split!r}; expected one of: {', '.join(_SPLITS)}"
            )
        if not isinstance(purpose, AccessPurpose):
            raise FrozenDatasetError("purpose must be an AccessPurpose value")
        authorized_split = _PURPOSE_SPLIT[purpose]
        if split != authorized_split:
            raise FrozenDatasetError(
                f"Purpose {purpose.name} may access only {authorized_split!r}, "
                f"not {split!r}"
            )

        manifest_path = self.root / "splits" / f"{dataset}_{split}_ids.txt"
        if not manifest_path.is_file():
            raise FrozenDatasetError(f"Missing frozen split file: {manifest_path}")
        split_ids = [
            line.strip() for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        selected_ids = set(split_ids)
        records_by_id: dict[str, FrozenRecord] = {}
        dataset_path = self.root / "processed" / f"{dataset}.jsonl"
        with dataset_path.open(encoding="utf-8") as handle:
            for line in handle:
                raw = json.loads(line)
                sample_id = raw["sample_id"]
                if sample_id in selected_ids:
                    records_by_id[sample_id] = FrozenRecord.from_dict(raw, split=split)

        missing = selected_ids - records_by_id.keys()
        if missing:
            raise FrozenDatasetError(
                f"Frozen split ID not found in {dataset}.jsonl: {next(iter(missing))}"
            )
        return FrozenDatasetSplit(dataset, split, [records_by_id[item] for item in split_ids])
