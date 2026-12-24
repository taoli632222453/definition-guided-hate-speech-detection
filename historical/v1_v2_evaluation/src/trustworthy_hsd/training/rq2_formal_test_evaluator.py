"""Inference-only RQ2 formal TEST adapter.

This module has no dataset loader and no training path.  A future separately
authorized caller must supply already-authorized TEST examples explicitly.
Structural validation and synthetic tests never cross that boundary.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import torch

from trustworthy_hsd.audit.rq2_evidence_evaluator import (
    EvidenceChainRecord,
    PlausibilityMetrics,
    aggregate_plausibility,
    collapse_subword_support_to_words,
    extract_hard_rationale,
    faithfulness,
    plausibility_metrics,
)
from trustworthy_hsd.data.frozen_dataset import AccessPurpose
from trustworthy_hsd.data.model_input import TextClassificationExample
from trustworthy_hsd.tokenization.rq2_evidence import align_rationale_to_subwords
from trustworthy_hsd.tokenization.roberta import RoBERTaTokenizer
from trustworthy_hsd.training.formal_test_evaluator import (
    FormalTestEvaluationError,
    classification_metrics,
    roc_auc_binary,
)
from trustworthy_hsd.training.rq2_development import per_example_evidence_support
from trustworthy_hsd.training.rq2_formal import (
    FORMAL_TAU,
    LAMBDA_ALIGN,
    LAMBDA_EVI,
    REPORTING_SEEDS,
    build_formal_model,
    build_formal_run,
    sha256_file,
)


AUTHORIZED_TRAINING_HEAD = "67df88938ca6a74c56245c1b126b00e8918b9d55"
VARIANTS = ("v1", "v2")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


@dataclass(frozen=True)
class RQ2FormalTestConfig:
    variant: str
    reporting_seed: int
    checkpoint: Path
    checkpoint_identity: str
    checkpoint_sha256: str
    formal_run_result: Path
    output_root: Path
    historical_training_git_head: str = AUTHORIZED_TRAINING_HEAD
    lambda_align: float = LAMBDA_ALIGN
    lambda_evi: float | None = None
    tau: float = FORMAL_TAU

    @property
    def run_id(self) -> str:
        return f"rq2-formal-{self.variant}-seed-{self.reporting_seed}"

    @property
    def output_identity(self) -> str:
        identity_digest = hashlib.sha256(self.checkpoint_identity.encode()).hexdigest()[:12]
        return (
            f"rq2-test-{self.variant}-seed-{self.reporting_seed}-"
            f"checkpoint-{identity_digest}-{self.checkpoint_sha256[:12]}"
        )

    @property
    def output_dir(self) -> Path:
        return Path(self.output_root) / self.output_identity

    def validate(self) -> Mapping[str, Any]:
        expected_evi = None if self.variant == "v1" else LAMBDA_EVI
        if self.variant not in VARIANTS:
            raise FormalTestEvaluationError("RQ2 formal TEST variant must be v1 or v2")
        if self.reporting_seed not in REPORTING_SEEDS:
            raise FormalTestEvaluationError("RQ2 formal TEST reporting seed mismatch")
        if self.lambda_align != LAMBDA_ALIGN or self.lambda_evi != expected_evi:
            raise FormalTestEvaluationError("RQ2 formal TEST loss identity mismatch")
        if self.tau != FORMAL_TAU:
            raise FormalTestEvaluationError("RQ2 formal TEST tau must be exactly 0.2")
        if self.historical_training_git_head != AUTHORIZED_TRAINING_HEAD:
            raise FormalTestEvaluationError("RQ2 historical training Git HEAD mismatch")
        if not _SHA256.fullmatch(self.checkpoint_sha256):
            raise FormalTestEvaluationError("RQ2 checkpoint SHA256 is required")
        if self.checkpoint_identity != f"{self.run_id}:{self.checkpoint_identity.rsplit(':', 1)[-1]}" or not re.fullmatch(
            rf"{re.escape(self.run_id)}:epoch-[1-9][0-9]*", self.checkpoint_identity
        ):
            raise FormalTestEvaluationError("RQ2 checkpoint identity mismatch")
        if not self.checkpoint.is_file() or sha256_file(self.checkpoint) != self.checkpoint_sha256:
            raise FormalTestEvaluationError("RQ2 checkpoint file or SHA256 mismatch")
        payload = json.loads(self.formal_run_result.read_text(encoding="utf-8"))
        expected = {
            "rq": "RQ2", "run_id": self.run_id,
            "model_variant": self.variant.upper(), "reporting_seed": self.reporting_seed,
            "implementation_git_head": self.historical_training_git_head,
            "lambda_align": LAMBDA_ALIGN, "lambda_evi": expected_evi,
            "formal_tau": FORMAL_TAU, "checkpoint_identity": self.checkpoint_identity,
            "checkpoint_sha256": self.checkpoint_sha256,
        }
        if any(payload.get(key) != value for key, value in expected.items()):
            raise FormalTestEvaluationError("RQ2 formal-run scientific identity mismatch")
        if Path(payload.get("checkpoint_path", "")).resolve() != self.checkpoint.resolve():
            raise FormalTestEvaluationError("RQ2 formal-run checkpoint path mismatch")
        if payload.get("training_completion_status") != "COMPLETED" or payload.get("evaluation_completion_status") != "COMPLETED":
            raise FormalTestEvaluationError("RQ2 source formal run is not complete")
        if self.output_dir.exists():
            raise FileExistsError(self.output_dir)
        return MappingProxyType(payload)


@dataclass(frozen=True)
class RQ2FormalTestResult:
    scientific_identity: Mapping[str, Any]
    classification: Mapping[str, Any]
    plausibility: Mapping[str, Any]
    faithfulness: Mapping[str, Any]
    evidence_records: tuple[Mapping[str, Any], ...]


def load_rq2_checkpoint_model(
    config: RQ2FormalTestConfig, tokenizer: RoBERTaTokenizer
) -> torch.nn.Module:
    """Construct the existing formal model and load its BEST_ONLY checkpoint."""
    config.validate()
    spec = build_formal_run(
        variant=config.variant,
        seed=config.reporting_seed,
        output_root=config.output_root / ".rq2-test-model-contract",
        device="cpu",
        authorized_git_head=config.historical_training_git_head,
    )
    model = build_formal_model(spec, tokenizer)
    payload = torch.load(config.checkpoint, map_location="cpu", weights_only=True)
    if payload.get("identity") != config.checkpoint_identity or set(payload) != {"identity", "state_dict"}:
        raise FormalTestEvaluationError("RQ2 checkpoint payload contract mismatch")
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    return model


def _tokenize_test_example(tokenizer: RoBERTaTokenizer, example: TextClassificationExample):
    if example.dataset != "hatexplain" or example.split != "test":
        raise FormalTestEvaluationError("RQ2 formal evaluator accepts HateXplain TEST examples only")
    encoded = tokenizer.tokenizer(
        example.text, add_special_tokens=True, truncation=True, max_length=256,
        padding=False, return_attention_mask=True, return_offsets_mapping=True,
    )
    metadata = dict(example.auxiliary_metadata)
    metadata["text_clean"] = example.text
    alignment = align_rationale_to_subwords(
        label=example.label, metadata=metadata, input_ids=encoded["input_ids"],
        attention_mask=encoded["attention_mask"], offset_mapping=encoded["offset_mapping"],
        special_token_ids=tokenizer.tokenizer.all_special_ids,
    )
    return encoded, metadata, alignment


def _predict_text(model, tokenizer: RoBERTaTokenizer, device: torch.device, text: str) -> torch.Tensor:
    encoded = tokenizer.tokenizer(
        text, add_special_tokens=True, truncation=True, max_length=256,
        padding=False, return_attention_mask=True, return_tensors="pt",
    )
    output = model(
        input_ids=encoded["input_ids"].to(device),
        attention_mask=encoded["attention_mask"].to(device),
        special_token_ids=tokenizer.tokenizer.all_special_ids,
    )
    return output["logits"][0].detach().cpu()


def evaluate_authorized_test_examples(
    config: RQ2FormalTestConfig,
    *,
    examples: Sequence[TextClassificationExample],
    tokenizer: RoBERTaTokenizer,
    model: torch.nn.Module,
    access_purpose: AccessPurpose,
    device: str = "cpu",
) -> RQ2FormalTestResult:
    """Evaluate explicitly supplied authorized examples; never loads a dataset."""
    config.validate()
    if os.environ.get("HSD_RQ2_FORMAL_TEST_EXECUTION_APPROVED") != "TRUE":
        raise FormalTestEvaluationError("formal RQ2 TEST execution is not authorized")
    if access_purpose is not AccessPurpose.TEST_EVALUATION:
        raise FormalTestEvaluationError("formal RQ2 TEST purpose mismatch")
    if not examples:
        raise FormalTestEvaluationError("formal RQ2 TEST examples must not be empty")
    resolved = torch.device(device)
    model.to(resolved).eval()
    labels: list[int] = []
    predictions: list[int] = []
    probabilities: list[float] = []
    plausible: list[PlausibilityMetrics] = []
    records: list[Mapping[str, Any]] = []
    with torch.inference_mode():
        for example in examples:
            encoded, metadata, alignment = _tokenize_test_example(tokenizer, example)
            input_ids = torch.tensor([encoded["input_ids"]], dtype=torch.long, device=resolved)
            attention = torch.tensor([encoded["attention_mask"]], dtype=torch.long, device=resolved)
            output = model(input_ids=input_ids, attention_mask=attention,
                           special_token_ids=tokenizer.tokenizer.all_special_ids)
            if output.get("classification_loss") is not None or output.get("alignment_loss") is not None or output.get("evidence_loss") is not None:
                raise FormalTestEvaluationError("RQ2 evaluator must not compute training losses")
            support = output["token_support"]
            score = output.get("evidence_score", support.max(dim=-1).values)
            one_support, one_score = per_example_evidence_support(support, score, attention, 0, alignment)
            word = collapse_subword_support_to_words(one_support, alignment, token_evidence_score=one_score)
            hard = extract_hard_rationale(word, tau=config.tau)
            plausible_value = plausibility_metrics(
                hard, rationale_gold_majority=metadata.get("rationale_gold_majority"),
                rationale_eligible=alignment.rationale_eligible,
            )
            if plausible_value is not None:
                plausible.append(plausible_value)
            logits = output["logits"][0].detach().cpu()
            faithful = faithfulness(
                original_logits=logits, original_words=alignment.word_tokens,
                hard_rationale=hard,
                predict_logits=lambda text: _predict_text(model, tokenizer, resolved, text),
            )
            predicted = int(logits[1] > logits[0])
            confidence = float(torch.softmax(logits, -1)[predicted])
            record = EvidenceChainRecord(
                post_id=str(metadata.get("source_id", example.sample_id)), sample_id=example.sample_id,
                text_raw=str(metadata.get("text_raw", example.text)), text_clean=example.text,
                word_evidence=word, hard_rationale=hard, gold_label=example.label,
                predicted_label=predicted, prediction_confidence=confidence,
                rationale_eligible=alignment.rationale_eligible,
                rationale_gold_majority=(tuple(metadata["rationale_gold_majority"])
                                         if alignment.rationale_eligible else None),
                plausibility=plausible_value, faithfulness_result=faithful,
                lambda_evi=config.lambda_evi,
                model_identity={"rq": "RQ2", "variant": config.variant.upper(),
                                "reporting_seed": config.reporting_seed,
                                "checkpoint_identity": config.checkpoint_identity,
                                "checkpoint_sha256": config.checkpoint_sha256},
            ).to_dict()
            records.append(record)
            labels.append(example.label); predictions.append(predicted)
            probabilities.append(float(torch.softmax(logits, -1)[1]))
    classification = classification_metrics(predictions, labels)
    classification["roc_auc"] = roc_auc_binary(labels, probabilities)
    aggregate = aggregate_plausibility(plausible)
    applicability = sum(row["comprehensiveness_when_applicable"] is not None for row in records)
    return RQ2FormalTestResult(
        scientific_identity={"rq": "RQ2", "variant": config.variant.upper(),
                             "reporting_seed": config.reporting_seed,
                             "checkpoint_identity": config.checkpoint_identity,
                             "checkpoint_sha256": config.checkpoint_sha256,
                             "historical_training_git_head": config.historical_training_git_head,
                             "lambda_align": config.lambda_align, "lambda_evi": config.lambda_evi,
                             "formal_tau": config.tau, "output_identity": config.output_identity},
        classification=classification,
        plausibility={"token_precision": aggregate.precision, "token_recall": aggregate.recall,
                      "token_f1": aggregate.token_f1, "iou": aggregate.iou,
                      "rationale_eligible_count": len(plausible)},
        faithfulness={"representation": "PER_EXAMPLE_VALUES_NO_UNFROZEN_AGGREGATE",
                      "record_count": len(records), "applicable_count": applicability,
                      "comprehensiveness_field": "comprehensiveness_when_applicable",
                      "sufficiency_field": "sufficiency_when_applicable"},
        evidence_records=tuple(records),
    )


def write_result_exclusive(config: RQ2FormalTestConfig, result: RQ2FormalTestResult) -> Mapping[str, Path]:
    """Atomically create one collision-free result directory without overwrite."""
    config.validate()
    config.output_root.mkdir(parents=True, exist_ok=True)
    staging = config.output_root / f".{config.output_identity}.staging-{os.getpid()}"
    if staging.exists() or config.output_dir.exists():
        raise FileExistsError(config.output_dir)
    staging.mkdir()
    paths = {"identity": staging / "scientific_identity.json",
             "metrics": staging / "metrics.json", "evidence": staging / "evidence_records.jsonl"}
    paths["identity"].write_text(json.dumps(dict(result.scientific_identity), indent=2, sort_keys=True) + "\n")
    paths["metrics"].write_text(json.dumps({"classification": result.classification,
                                             "plausibility": result.plausibility,
                                             "faithfulness": result.faithfulness}, indent=2, sort_keys=True) + "\n")
    with paths["evidence"].open("x", encoding="utf-8") as stream:
        for row in result.evidence_records:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    staging.rename(config.output_dir)
    return MappingProxyType({name: config.output_dir / path.name for name, path in paths.items()})


def validate_only(config: RQ2FormalTestConfig) -> Mapping[str, Any]:
    """Metadata/checksum validation only: no model load, data access, or output."""
    source = config.validate()
    return MappingProxyType({"status": "VALID", "test_access": "NONE",
                             "training_path": "ABSENT", "source_run_id": source["run_id"],
                             "output_identity": config.output_identity})
