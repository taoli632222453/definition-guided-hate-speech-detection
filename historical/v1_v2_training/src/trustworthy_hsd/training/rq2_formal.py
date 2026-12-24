"""Authority-bound RQ2 V1/V2 matched reporting-run infrastructure.

The public execution path is deliberately one variant and one reporting seed at
a time.  It constructs TRAIN and VALIDATION only and never invokes a TEST
evaluator.  Importing or planning with this module performs no model/data I/O.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import torch
from torch.utils.data import DataLoader, Dataset

from trustworthy_hsd.audit.rq2_evidence_evaluator import (
    aggregate_plausibility,
    collapse_subword_support_to_words,
    extract_hard_rationale,
    faithfulness,
    plausibility_metrics,
)
from trustworthy_hsd.data.model_input import TextClassificationExample, from_frozen_record
from trustworthy_hsd.models.definition_guided_alignment import (
    DefinitionGuidedRobertaV1,
    RQ1DefinitionGuidedAlignmentConfig,
)
from trustworthy_hsd.models.roberta_baseline import load_roberta_baseline
from trustworthy_hsd.models.rq2_evidence_v2 import DefinitionGuidedRobertaV2, RQ2EvidenceV2Config
from trustworthy_hsd.tokenization.rq2_evidence import tokenize_rq2_development_example
from trustworthy_hsd.tokenization.roberta import RoBERTaTokenizer

from .config import TrainingRunConfiguration
from .engine import TorchBestOnlyCheckpointStore, _resolve_engine_device
from .optimisation import (
    backward_and_maybe_step,
    build_frozen_adamw,
    build_linear_decay_scheduler,
    calculate_planned_steps,
)
from .reproducibility import (
    configure_strict_reproducibility,
    make_dataloader_generator,
    seed_worker_from_torch_initial_seed,
)
from .rq2_development import (
    RQ2Batch,
    RQ2DevelopmentAccess,
    RQ2DevelopmentCollator,
    RQ2DevelopmentDataLoaders,
    _macro_balanced,
    per_example_evidence_support,
)
from .run_control import CheckpointEarlyStoppingState
from .skeleton import prepare_main_classification_loss


ROOT = Path(__file__).resolve().parents[3]
PROTOCOL_PATH = ROOT / "docs/authoritative_methodology/RQ2_EVIDENCE_CHAIN_EVALUATION_PROTOCOL_V1.0.json"
FREEZE_PATH = ROOT / "docs/authoritative_methodology/RQ2_DEVELOPMENT_SELECTION_FREEZE_V1.0.json"
FROZEN_ROOT = ROOT / "data/frozen/G2_DATA_BUILD_FROZEN_V1.0"

REPORTING_SEEDS = (101, 211, 307, 401, 509)
FORMAL_VARIANTS = ("v1", "v2")
LAMBDA_ALIGN = 0.3
LAMBDA_EVI = 1.0
FORMAL_TAU = 0.2
DATASET = "hatexplain"
TRAIN_COUNT = 15350
VALIDATION_COUNT = 1922
VALIDATION_RATIONALE_ELIGIBLE_COUNT = 587
TRAIN_IDS_PATH = "data/frozen/G2_DATA_BUILD_FROZEN_V1.0/splits/hatexplain_train_ids.txt"
VALIDATION_IDS_PATH = "data/frozen/G2_DATA_BUILD_FROZEN_V1.0/splits/hatexplain_val_ids.txt"
TRAIN_IDS_SHA256 = "02f79b4e5990d7ecaf94c2b399877739d976e0d5dece31d637b3117b3eefe42d"
VALIDATION_IDS_SHA256 = "2d22366bb664203ea04a8193aaf3fdc98552d8074d112ff3433a60260e0737a7"
FREEZE_ARTIFACT_ID = "RQ2_DEVELOPMENT_SELECTION_FREEZE_V1.0"
EVIDENCE_EVALUATOR = "trustworthy_hsd.audit.rq2_evidence_evaluator"
_ATTEMPT_PATTERN = re.compile(r"[a-z0-9][a-z0-9-]{0,63}\Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_object(path: Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _authority_binding() -> dict[str, str]:
    protocol = _json_object(PROTOCOL_PATH)
    freeze = _json_object(FREEZE_PATH)
    if protocol.get("protocol_id") != "RQ2_EVIDENCE_CHAIN_EVALUATION_PROTOCOL_V1.0":
        raise ValueError("RQ2 protocol identity mismatch")
    if protocol.get("formal_comparison", {}).get("reporting_seeds") != list(REPORTING_SEEDS):
        raise ValueError("RQ2 reporting-seed authority mismatch")
    identity = freeze.get("development_identity", {})
    selection = freeze.get("deterministic_selection", {})
    isolation = freeze.get("isolation", {})
    if (
        freeze.get("artifact_id") != FREEZE_ARTIFACT_ID
        or freeze.get("status") != "DEVELOPMENT_SELECTION_FROZEN"
        or identity.get("lambda_align") != LAMBDA_ALIGN
        or selection.get("selected_lambda_evi") != LAMBDA_EVI
        or selection.get("selected_tau") != FORMAL_TAU
        or isolation.get("TEST_ACCESS") != "NONE"
        or isolation.get("reporting_seeds_executed") is not False
    ):
        raise ValueError("RQ2 development-selection freeze mismatch")
    return {
        "protocol_path": str(PROTOCOL_PATH.relative_to(ROOT)),
        "protocol_sha256": sha256_file(PROTOCOL_PATH),
        "freeze_path": str(FREEZE_PATH.relative_to(ROOT)),
        "freeze_sha256": sha256_file(FREEZE_PATH),
    }


@dataclass(frozen=True)
class FormalControls:
    dataset: str = DATASET
    learning_rate: float = 3e-5
    precision: str = "FP32"
    optimizer: str = "AdamW"
    scheduler: str = "LINEAR_DECAY_TO_ZERO"
    epoch_ceiling: int = 10
    early_stopping_patience: int = 2
    max_length: int = 256
    per_device_batch_size: int = 16
    gradient_accumulation_steps: int = 2
    effective_batch_size: int = 32
    deterministic_execution: str = "STRICT_REPRODUCIBILITY"
    checkpoint_selection: str = "BEST_VALIDATION_MACRO_F1_STRICT_IMPROVEMENT_EARLIER_EPOCH"
    classification_decision: str = "TWO_LOGIT_ARGMAX_WITH_EXPLICIT_CLASS0_TIE"

    def validate(self) -> None:
        if asdict(self) != asdict(FormalControls()):
            raise ValueError("formal non-variant controls must remain frozen")


@dataclass(frozen=True)
class FormalRunSpec:
    variant: Literal["v1", "v2"]
    seed: int
    output_root: Path
    device: str
    config: TrainingRunConfiguration
    controls: FormalControls
    authority: Mapping[str, str]
    attempt_id: str | None = None
    authorized_git_head: str | None = None

    @property
    def run_id(self) -> str:
        base = f"rq2-formal-{self.variant}-seed-{self.seed}"
        return base if self.attempt_id is None else f"{base}-attempt-{self.attempt_id}"

    @property
    def output_dir(self) -> Path:
        return Path(self.output_root) / self.run_id

    @property
    def lambda_evi(self) -> float | None:
        return None if self.variant == "v1" else LAMBDA_EVI

    def scientific_identity(self) -> dict[str, Any]:
        return {
            "rq": "RQ2",
            "variant": self.variant.upper(),
            "reporting_seed": self.seed,
            "dataset": DATASET,
            "train_ids_sha256": TRAIN_IDS_SHA256,
            "validation_ids_sha256": VALIDATION_IDS_SHA256,
            "freeze_sha256": self.authority["freeze_sha256"],
            "authorized_git_head": self.authorized_git_head,
            "lambda_align": LAMBDA_ALIGN,
            "lambda_evi": self.lambda_evi,
            "formal_tau": FORMAL_TAU,
            "controls": asdict(self.controls),
        }

    def validate(self, *, require_absent_output: bool = True) -> None:
        if self.variant not in FORMAL_VARIANTS:
            raise ValueError("formal RQ2 variant must be explicitly v1 or v2")
        if self.seed not in REPORTING_SEEDS or self.seed == 42:
            raise ValueError("formal RQ2 seed must be one of the five reporting seeds")
        if self.attempt_id is not None and not _ATTEMPT_PATTERN.fullmatch(self.attempt_id):
            raise ValueError("attempt_id must be a lowercase hyphenated identifier")
        if self.authorized_git_head is not None and not re.fullmatch(
            r"[0-9a-f]{40}", self.authorized_git_head
        ):
            raise ValueError("authorized_git_head must be a 40-character lowercase Git SHA")
        if self.attempt_id is not None and self.authorized_git_head is None:
            raise ValueError("technical retries must bind the authorized Git HEAD")
        self.controls.validate()
        self.config.validate()
        if (
            self.config.run_id != self.run_id
            or Path(self.config.output_dir) != self.output_dir
            or self.config.dataset != DATASET
            or self.config.run_seed != self.seed
            or self.config.learning_rate != self.controls.learning_rate
            or self.config.precision != self.controls.precision
            or self.config.effective_batch_size != self.controls.effective_batch_size
        ):
            raise ValueError("formal RQ2 configuration identity mismatch")
        expected = _authority_binding()
        if dict(self.authority) != expected:
            raise ValueError("formal RQ2 authority binding mismatch")
        if require_absent_output and self.output_dir.exists():
            raise FileExistsError(f"formal output already exists: {self.output_dir}")


def build_formal_run(
    *,
    variant: str,
    seed: int,
    output_root: Path,
    device: str = "cuda",
    attempt_id: str | None = None,
    authorized_git_head: str | None = None,
) -> FormalRunSpec:
    if variant not in FORMAL_VARIANTS:
        raise ValueError("formal RQ2 variant must be explicitly v1 or v2")
    if seed not in REPORTING_SEEDS or seed == 42:
        raise ValueError("formal RQ2 seed must be one of the five reporting seeds")
    controls = FormalControls()
    base = f"rq2-formal-{variant}-seed-{seed}"
    run_id = base if attempt_id is None else f"{base}-attempt-{attempt_id}"
    output_dir = Path(output_root) / run_id
    config = TrainingRunConfiguration(
        run_id, output_dir, "RoBERTa", "FacebookAI/roberta-base",
        "e2da8e2f811d1448a5b465c236feacd80ffbac7b", "FacebookAI/roberta-base",
        "e2da8e2f811d1448a5b465c236feacd80ffbac7b", DATASET, seed,
        controls.learning_rate, controls.per_device_batch_size,
        controls.gradient_accumulation_steps, controls.effective_batch_size,
        controls.epoch_ceiling, controls.optimizer, 0.9, 0.999, 1e-8, 0.01,
        controls.scheduler, 0.06, True, 2.0, 1.0, controls.precision, device, 0,
        controls.deterministic_execution,
    )
    spec = FormalRunSpec(
        variant, seed, Path(output_root), device, config, controls,
        _authority_binding(), attempt_id, authorized_git_head,
    )
    spec.validate()
    return spec


def assert_retry_identity(original: FormalRunSpec, retry: FormalRunSpec) -> None:
    original.validate(require_absent_output=False)
    retry.validate(require_absent_output=False)
    if original.attempt_id == retry.attempt_id:
        raise ValueError("retry must have a distinct operational attempt identity")
    if original.scientific_identity() != retry.scientific_identity():
        raise ValueError("technical retry changed the scientific condition")


class _FormalTokens(Dataset):
    def __init__(self, examples: Sequence[TextClassificationExample], tokenizer: RoBERTaTokenizer) -> None:
        self.examples = tuple(examples)
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int):
        return tokenize_rq2_development_example(
            self.tokenizer, self.examples[index], max_length=256
        )


def build_formal_dataloaders(
    access: RQ2DevelopmentAccess,
    tokenizer: RoBERTaTokenizer,
    spec: FormalRunSpec,
) -> RQ2DevelopmentDataLoaders:
    """Construct exactly TRAIN and VALIDATION loaders; TEST has no code path."""
    spec.validate()
    train = tuple(from_frozen_record(record) for record in access.load("train"))
    validation = tuple(from_frozen_record(record) for record in access.load("val"))
    if (len(train), len(validation)) != (TRAIN_COUNT, VALIDATION_COUNT):
        raise ValueError("frozen HateXplain TRAIN/VALIDATION count mismatch")
    common = {
        "batch_size": spec.config.per_device_batch_size,
        "num_workers": spec.config.num_workers,
        "collate_fn": RQ2DevelopmentCollator(),
        "worker_init_fn": (
            seed_worker_from_torch_initial_seed if spec.config.num_workers else None
        ),
    }
    return RQ2DevelopmentDataLoaders(
        DataLoader(
            _FormalTokens(train, tokenizer), shuffle=True,
            generator=make_dataloader_generator(spec.seed), **common,
        ),
        DataLoader(
            _FormalTokens(validation, tokenizer), shuffle=False,
            generator=make_dataloader_generator(spec.seed), **common,
        ),
        train,
        validation,
    )


def build_formal_model(spec: FormalRunSpec, tokenizer: RoBERTaTokenizer):
    spec.validate()
    v1 = DefinitionGuidedRobertaV1(
        load_roberta_baseline(), RQ1DefinitionGuidedAlignmentConfig(LAMBDA_ALIGN),
        tokenizer.tokenizer,
    )
    if spec.variant == "v1":
        return v1
    return DefinitionGuidedRobertaV2(v1, RQ2EvidenceV2Config(LAMBDA_EVI, LAMBDA_ALIGN))


def forward_formal(model, batch: RQ2Batch, spec: FormalRunSpec, loss_fn, special_ids):
    common = {
        "input_ids": batch.input_ids,
        "attention_mask": batch.attention_mask,
        "labels": batch.labels,
        "dimension_targets": batch.dimension_targets,
        "dimension_mask": batch.dimension_mask,
        "classification_loss_fn": loss_fn,
        "special_token_ids": special_ids,
    }
    if spec.variant == "v1":
        output = model(**common)
        if "evidence_loss" in output or "lambda_evi" in output:
            raise RuntimeError("formal V1 must not expose an evidence-supervision loss")
        return {**output, "evidence_score": output["token_support"].max(dim=-1).values}
    output = model(
        **common,
        rationale_targets=batch.rationale_targets,
        evidence_mask=batch.evidence_mask,
    )
    if output.get("lambda_evi") != LAMBDA_EVI or output.get("evidence_loss") is None:
        raise RuntimeError("formal V2 evidence-supervision identity mismatch")
    return output


def _classification_validation(model, loader, spec, loss_fn, tokenizer, device):
    logits, labels = [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            if any(split != "val" for split in batch.splits):
                raise ValueError("checkpoint selection accepts VALIDATION batches only")
            batch = batch.to(device)
            output = forward_formal(
                model, batch, spec, loss_fn, tokenizer.tokenizer.all_special_ids
            )
            logits.append(output["logits"].cpu())
            labels.append(batch.labels.cpu())
    macro_f1, balanced_accuracy, roc_auc = _macro_balanced(
        torch.cat(logits), torch.cat(labels)
    )
    return {
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced_accuracy,
        "roc_auc": roc_auc,
    }


def _predict_text_logits(model, spec, tokenizer, loss_fn, device, text: str) -> torch.Tensor:
    encoded = tokenizer.tokenizer(
        text, add_special_tokens=True, truncation=True, max_length=256,
        padding=False, return_attention_mask=True, return_tensors="pt",
    )
    inputs = {key: value.to(device) for key, value in encoded.items() if key in {"input_ids", "attention_mask"}}
    if spec.variant == "v1":
        output = model(
            **inputs, special_token_ids=tokenizer.tokenizer.all_special_ids,
        )
    else:
        output = model(
            **inputs, special_token_ids=tokenizer.tokenizer.all_special_ids,
        )
    return output["logits"][0].detach().cpu()


def _full_validation(model, loader, spec, loss_fn, tokenizer, device):
    logits, labels, plausibility, evidence_rows = [], [], [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            if any(split != "val" for split in batch.splits):
                raise ValueError("formal diagnostics accept VALIDATION batches only")
            batch = batch.to(device)
            output = forward_formal(
                model, batch, spec, loss_fn, tokenizer.tokenizer.all_special_ids
            )
            logits.append(output["logits"].cpu())
            labels.append(batch.labels.cpu())
            for row, metadata in enumerate(batch.auxiliary_metadata):
                alignment = metadata["rq2_rationale_alignment"]
                support, score = per_example_evidence_support(
                    output["token_support"], output["evidence_score"],
                    batch.attention_mask, row, alignment,
                )
                word = collapse_subword_support_to_words(
                    support, alignment, token_evidence_score=score
                )
                hard = extract_hard_rationale(word, tau=FORMAL_TAU)
                metric = plausibility_metrics(
                    hard,
                    rationale_gold_majority=metadata.get("rationale_gold_majority"),
                    rationale_eligible=alignment.rationale_eligible,
                )
                if metric is not None:
                    plausibility.append(metric)
                faithful = faithfulness(
                    original_logits=output["logits"][row].detach().cpu(),
                    original_words=alignment.word_tokens,
                    hard_rationale=hard,
                    predict_logits=lambda text: _predict_text_logits(
                        model, spec, tokenizer, loss_fn, device, text
                    ),
                )
                evidence_rows.append({
                    "sample_id": batch.sample_ids[row],
                    "source_id": metadata.get("source_id"),
                    "variant": spec.variant.upper(),
                    "reporting_seed": spec.seed,
                    "tau": FORMAL_TAU,
                    "rationale_eligible": alignment.rationale_eligible,
                    "token_precision": None if metric is None else metric.precision,
                    "token_recall": None if metric is None else metric.recall,
                    "token_f1": None if metric is None else metric.token_f1,
                    "iou": None if metric is None else metric.iou,
                    "comprehensiveness": faithful.comprehensiveness,
                    "sufficiency": faithful.sufficiency,
                    "faithfulness_non_applicability_reasons": list(faithful.non_applicability_reasons),
                })
    if len(plausibility) != VALIDATION_RATIONALE_ELIGIBLE_COUNT:
        raise RuntimeError("formal VALIDATION rationale-eligible count mismatch")
    macro_f1, balanced_accuracy, roc_auc = _macro_balanced(
        torch.cat(logits), torch.cat(labels)
    )
    aggregate = aggregate_plausibility(plausibility)
    applicable = [
        row for row in evidence_rows
        if row["comprehensiveness"] is not None and row["sufficiency"] is not None
    ]
    return (
        {
            "macro_f1": macro_f1,
            "balanced_accuracy": balanced_accuracy,
            "roc_auc": roc_auc,
        },
        {
            "token_precision": aggregate.precision,
            "token_recall": aggregate.recall,
            "token_f1": aggregate.token_f1,
            "iou": aggregate.iou,
        },
        {
            "representation": "PER_EXAMPLE_VALUES_NO_UNFROZEN_AGGREGATE",
            "record_count": len(evidence_rows),
            "applicable_count": len(applicable),
            "comprehensiveness_field": "comprehensiveness",
            "sufficiency_field": "sufficiency",
        },
        evidence_rows,
    )


@dataclass(frozen=True)
class FormalRunResult:
    rq: str
    run_id: str
    model_variant: str
    reporting_seed: int
    dataset_identity: Mapping[str, Any]
    implementation_git_head: str
    rq2_freeze: Mapping[str, str]
    controls: Mapping[str, Any]
    lambda_align: float
    lambda_evi: float | None
    formal_tau: float
    checkpoint_identity: str
    checkpoint_path: str
    checkpoint_sha256: str
    best_epoch: int
    classification_metrics: Mapping[str, float]
    plausibility_metrics: Mapping[str, float]
    faithfulness_metrics: Mapping[str, Any]
    evidence_records_path: str
    rationale_eligible_count: int
    training_completion_status: str
    evaluation_completion_status: str
    python_exit_status: int | None
    future_test_handoff: Mapping[str, Any]

    def validate(self) -> None:
        if self.rq != "RQ2" or self.model_variant not in {"V1", "V2"}:
            raise ValueError("formal result RQ/variant mismatch")
        expected_variant = self.model_variant.lower()
        expected_prefix = f"rq2-formal-{expected_variant}-seed-{self.reporting_seed}"
        if not self.run_id.startswith(expected_prefix) or self.reporting_seed not in REPORTING_SEEDS:
            raise ValueError("formal result run identity mismatch")
        if self.lambda_align != LAMBDA_ALIGN or self.formal_tau != FORMAL_TAU:
            raise ValueError("formal result frozen parameter mismatch")
        expected_evi = None if self.model_variant == "V1" else LAMBDA_EVI
        if self.lambda_evi != expected_evi:
            raise ValueError("formal result lambda_evi mismatch")
        if not re.fullmatch(r"[0-9a-f]{40}", self.implementation_git_head):
            raise ValueError("formal result implementation Git HEAD is invalid")
        authority = _authority_binding()
        if dict(self.rq2_freeze) != {
            "artifact_id": FREEZE_ARTIFACT_ID,
            "path": authority["freeze_path"],
            "sha256": authority["freeze_sha256"],
        }:
            raise ValueError("formal result freeze identity mismatch")
        if dict(self.controls) != asdict(FormalControls()):
            raise ValueError("formal result shared training controls mismatch")
        if (
            self.dataset_identity.get("dataset") != DATASET
            or self.dataset_identity.get("train", {}).get("sha256") != TRAIN_IDS_SHA256
            or self.dataset_identity.get("validation", {}).get("sha256") != VALIDATION_IDS_SHA256
        ):
            raise ValueError("formal result frozen-data identity mismatch")
        if not re.fullmatch(r"[0-9a-f]{64}", self.checkpoint_sha256):
            raise ValueError("formal result checkpoint SHA256 is invalid")
        if set(self.classification_metrics) != {"macro_f1", "balanced_accuracy", "roc_auc"}:
            raise ValueError("classification metric family mismatch")
        if set(self.plausibility_metrics) != {"token_precision", "token_recall", "token_f1", "iou"}:
            raise ValueError("plausibility metric family mismatch")
        if not {"comprehensiveness_field", "sufficiency_field"} <= set(self.faithfulness_metrics):
            raise ValueError("faithfulness metric family mismatch")
        metric_values = (*self.classification_metrics.values(), *self.plausibility_metrics.values())
        if any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in metric_values):
            raise ValueError("formal result metrics must be finite")
        if self.rationale_eligible_count != VALIDATION_RATIONALE_ELIGIBLE_COUNT:
            raise ValueError("formal result eligible count mismatch")
        if self.training_completion_status != "COMPLETED" or self.evaluation_completion_status != "COMPLETED":
            raise ValueError("formal result is not completed")
        if self.python_exit_status not in (None, 0):
            raise ValueError("formal result records a nonzero Python exit status")
        if (
            self.rq2_freeze.get("artifact_id") != FREEZE_ARTIFACT_ID
            or self.future_test_handoff.get("separate_authorization_required") is not True
            or self.future_test_handoff.get("test_access_during_training") != "NONE"
        ):
            raise ValueError("formal result freeze or TEST handoff mismatch")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "FormalRunResult":
        result = cls(**dict(value))
        result.validate()
        return result


def load_formal_run_result(path: Path) -> FormalRunResult:
    return FormalRunResult.from_dict(_json_object(path))


def _write_json_exclusive(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")


def _write_jsonl_exclusive(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(dict(row), sort_keys=True) + "\n")


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def _require_tracked_clean() -> None:
    if subprocess.run(["git", "diff", "--quiet"], cwd=ROOT).returncode != 0:
        raise RuntimeError("tracked worktree must be clean for formal execution")
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ROOT).returncode != 0:
        raise RuntimeError("Git index must be clean for formal execution")


class RQ2FormalRunner:
    """Execute one separately authorized TRAIN/VALIDATION-only formal run."""

    def __init__(self, spec: FormalRunSpec) -> None:
        spec.validate()
        self.spec = spec

    def execute(self, *, expected_git_head: str, python_exit_status: int | None = None) -> FormalRunResult:
        if os.environ.get("HSD_RQ2_FORMAL_EXECUTION_APPROVED") != "TRUE":
            raise RuntimeError("separate formal RQ2 execution approval is required")
        self.spec.validate()
        if self.spec.authorized_git_head != expected_git_head:
            raise RuntimeError("formal run must bind the authorized implementation Git HEAD")
        _require_tracked_clean()
        if _git_head() != expected_git_head:
            raise RuntimeError("authorized implementation Git HEAD mismatch")
        device = _resolve_engine_device(self.spec.device)
        configure_strict_reproducibility(self.spec.seed)
        tokenizer = RoBERTaTokenizer.from_pretrained()
        data = build_formal_dataloaders(
            RQ2DevelopmentAccess(FROZEN_ROOT), tokenizer, self.spec
        )
        model = build_formal_model(self.spec, tokenizer).to(device)
        loss_fn = prepare_main_classification_loss(data.train_examples).to(device)
        optimizer = build_frozen_adamw(model, self.spec.config).optimizer
        scheduler = build_linear_decay_scheduler(
            optimizer,
            calculate_planned_steps(
                len(data.train), self.spec.config.gradient_accumulation_steps,
                self.spec.config.epoch_ceiling,
            ),
        )
        state = CheckpointEarlyStoppingState()
        checkpoint_path = self.spec.output_dir / "best_checkpoint.pt"
        store = TorchBestOnlyCheckpointStore(checkpoint_path)
        self.spec.output_dir.mkdir(parents=True, exist_ok=False)
        optimizer.zero_grad(set_to_none=True)
        optimizer_steps = 0
        with (self.spec.output_dir / "training_log.jsonl").open("x", encoding="utf-8") as log:
            for epoch in range(1, self.spec.config.epoch_ceiling + 1):
                model.train()
                for number, batch in enumerate(data.train, 1):
                    if any(split != "train" for split in batch.splits):
                        raise ValueError("optimization accepts TRAIN batches only")
                    batch = batch.to(device)
                    output = forward_formal(
                        model, batch, self.spec, loss_fn,
                        tokenizer.tokenizer.all_special_ids,
                    )
                    loss = output["total_loss"]
                    if loss is None or not torch.isfinite(loss):
                        raise RuntimeError("formal RQ2 training produced non-finite loss")
                    stepped = backward_and_maybe_step(
                        loss=loss, model=model, optimizer=optimizer, scheduler=scheduler,
                        gradient_accumulation_steps=self.spec.config.gradient_accumulation_steps,
                        microbatch_number=number, is_last_microbatch=number == len(data.train),
                    )
                    optimizer_steps += int(stepped)
                metrics = _classification_validation(
                    model, data.validation, self.spec, loss_fn, tokenizer, device
                )
                identity = f"{self.spec.run_id}:epoch-{epoch}"
                decision = state.observe(epoch, metrics["macro_f1"], identity)
                if decision.improved:
                    store.save_best(model, identity)
                record = {
                    "epoch": epoch,
                    "validation_classification_metrics": metrics,
                    "checkpoint_identity": identity,
                    "checkpoint_improved": decision.improved,
                }
                log.write(json.dumps(record, sort_keys=True) + "\n")
                log.flush()
                os.fsync(log.fileno())
                if decision.should_stop:
                    break
        checkpoint_identity = state.final_checkpoint_identity()
        store.restore_best(model, checkpoint_identity)
        classification, plausibility, faithful, evidence_rows = _full_validation(
            model, data.validation, self.spec, loss_fn, tokenizer, device
        )
        evidence_path = self.spec.output_dir / "validation_evidence_records.jsonl"
        _write_jsonl_exclusive(evidence_path, evidence_rows)
        checkpoint_sha256 = sha256_file(checkpoint_path)
        authority = _authority_binding()
        result = FormalRunResult(
            rq="RQ2",
            run_id=self.spec.run_id,
            model_variant=self.spec.variant.upper(),
            reporting_seed=self.spec.seed,
            dataset_identity={
                "dataset": DATASET,
                "package_id": "G2_DATA_BUILD_FROZEN_V1.0",
                "train": {"path": TRAIN_IDS_PATH, "sha256": TRAIN_IDS_SHA256, "count": TRAIN_COUNT},
                "validation": {"path": VALIDATION_IDS_PATH, "sha256": VALIDATION_IDS_SHA256, "count": VALIDATION_COUNT},
            },
            implementation_git_head=_git_head(),
            rq2_freeze={
                "artifact_id": FREEZE_ARTIFACT_ID,
                "path": authority["freeze_path"],
                "sha256": authority["freeze_sha256"],
            },
            controls=asdict(self.spec.controls),
            lambda_align=LAMBDA_ALIGN,
            lambda_evi=self.spec.lambda_evi,
            formal_tau=FORMAL_TAU,
            checkpoint_identity=checkpoint_identity,
            checkpoint_path=str(checkpoint_path),
            checkpoint_sha256=checkpoint_sha256,
            best_epoch=int(state.best_epoch),
            classification_metrics=classification,
            plausibility_metrics=plausibility,
            faithfulness_metrics=faithful,
            evidence_records_path=str(evidence_path),
            rationale_eligible_count=VALIDATION_RATIONALE_ELIGIBLE_COUNT,
            training_completion_status="COMPLETED",
            evaluation_completion_status="COMPLETED",
            python_exit_status=python_exit_status,
            future_test_handoff={
                "run_id": self.spec.run_id,
                "model_variant": self.spec.variant.upper(),
                "reporting_seed": self.spec.seed,
                "checkpoint_identity": checkpoint_identity,
                "checkpoint_path": str(checkpoint_path),
                "checkpoint_sha256": checkpoint_sha256,
                "formal_tau": FORMAL_TAU,
                "evidence_evaluator": EVIDENCE_EVALUATOR,
                "separate_authorization_required": True,
                "test_access_during_training": "NONE",
            },
        )
        result.validate()
        _write_json_exclusive(
            self.spec.output_dir / "formal_run_result.json", result.to_dict()
        )
        return result


@dataclass(frozen=True)
class MatchedPairResult:
    rq: str
    reporting_seed: int
    pair_id: str
    v1: Mapping[str, Any]
    v2: Mapping[str, Any]
    shared_identity: Mapping[str, Any]
    completion_status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_matched_pair(results: Sequence[FormalRunResult]) -> MatchedPairResult:
    if len(results) != 2:
        raise ValueError("matched pair requires exactly two run results")
    for result in results:
        result.validate()
    by_variant = {result.model_variant: result for result in results}
    if set(by_variant) != {"V1", "V2"} or len(by_variant) != 2:
        raise ValueError("matched pair requires one V1 and one V2")
    v1, v2 = by_variant["V1"], by_variant["V2"]
    if v1.reporting_seed != v2.reporting_seed:
        raise ValueError("matched pair members must use the same reporting seed")
    shared_fields = (
        "dataset_identity", "implementation_git_head", "rq2_freeze", "controls",
        "lambda_align", "formal_tau",
    )
    if any(getattr(v1, field) != getattr(v2, field) for field in shared_fields):
        raise ValueError("matched pair non-variant scientific identity mismatch")
    def member(result: FormalRunResult) -> dict[str, Any]:
        return {
            "run_id": result.run_id,
            "checkpoint_identity": result.checkpoint_identity,
            "checkpoint_sha256": result.checkpoint_sha256,
            "classification_metrics": dict(result.classification_metrics),
            "plausibility_metrics": dict(result.plausibility_metrics),
            "faithfulness_metrics": dict(result.faithfulness_metrics),
            "training_completion_status": result.training_completion_status,
            "evaluation_completion_status": result.evaluation_completion_status,
        }
    seed = v1.reporting_seed
    return MatchedPairResult(
        "RQ2", seed, f"rq2-formal-pair-seed-{seed}", member(v1), member(v2),
        {
            "dataset_identity": dict(v1.dataset_identity),
            "implementation_git_head": v1.implementation_git_head,
            "rq2_freeze": dict(v1.rq2_freeze),
            "controls": dict(v1.controls),
            "lambda_align": LAMBDA_ALIGN,
            "formal_tau": FORMAL_TAU,
        },
        "COMPLETED",
    )


def pair_result_path(output_root: Path, seed: int) -> Path:
    if seed not in REPORTING_SEEDS:
        raise ValueError("pair seed is not an RQ2 reporting seed")
    return Path(output_root) / "pairs" / f"rq2-formal-pair-seed-{seed}.json"


def write_matched_pair(pair: MatchedPairResult, output_root: Path) -> Path:
    path = pair_result_path(output_root, pair.reporting_seed)
    _write_json_exclusive(path, pair.to_dict())
    return path


def build_five_pair_manifest(pairs: Sequence[MatchedPairResult]) -> dict[str, Any]:
    if len(pairs) != 5:
        raise ValueError("RQ2 five-pair manifest requires exactly five pairs")
    seeds = [pair.reporting_seed for pair in pairs]
    if len(set(seeds)) != 5 or set(seeds) != set(REPORTING_SEEDS):
        raise ValueError("RQ2 five-pair manifest seed set mismatch")
    for pair in pairs:
        if (
            pair.rq != "RQ2"
            or pair.completion_status != "COMPLETED"
            or pair.shared_identity.get("lambda_align") != LAMBDA_ALIGN
            or pair.shared_identity.get("formal_tau") != FORMAL_TAU
        ):
            raise ValueError("RQ2 matched-pair identity mismatch")
    return {
        "rq": "RQ2",
        "status": "FIVE_MATCHED_PAIRS_COMPLETE",
        "reporting_seeds": list(REPORTING_SEEDS),
        "expected_matched_pairs": 5,
        "expected_formal_runs": 10,
        "pairs": [
            {"seed": pair.reporting_seed, "pair_id": pair.pair_id}
            for pair in sorted(pairs, key=lambda item: item.reporting_seed)
        ],
        "statistical_conclusions_computed": False,
        "test_results_required": False,
    }


def five_pair_manifest_path(output_root: Path) -> Path:
    return Path(output_root) / "rq2-formal-five-pair-manifest.json"


def write_five_pair_manifest(pairs: Sequence[MatchedPairResult], output_root: Path) -> Path:
    path = five_pair_manifest_path(output_root)
    _write_json_exclusive(path, build_five_pair_manifest(pairs))
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, choices=FORMAL_VARIANTS)
    parser.add_argument("--seed", required=True, type=int, choices=REPORTING_SEEDS)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--attempt-id")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate-only", action="store_true")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--expected-git-head")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    spec = build_formal_run(
        variant=args.variant, seed=args.seed, output_root=args.output_root,
        device=args.device, attempt_id=args.attempt_id,
        authorized_git_head=args.expected_git_head,
    )
    print(json.dumps({
        "run_id": spec.run_id,
        "output_dir": str(spec.output_dir),
        "scientific_identity": spec.scientific_identity(),
        "training_started": False,
        "test_access": "NONE",
    }, sort_keys=True))
    if args.validate_only:
        return 0
    if not args.expected_git_head:
        raise SystemExit("--execute requires --expected-git-head")
    RQ2FormalRunner(spec).execute(expected_git_head=args.expected_git_head)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
