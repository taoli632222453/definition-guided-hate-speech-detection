"""Pure, non-executing RQ2 plausibility, faithfulness, and case-audit helpers."""
from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import torch

from trustworthy_hsd.tokenization.rq2_evidence import RQ2RationaleAlignment, frozen_minimal_clean

FROZEN_TAU_CANDIDATES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)

@dataclass(frozen=True)
class EvidenceSpan:
    start_index: int; end_index: int; tokens: tuple[str, ...]

@dataclass(frozen=True)
class WordEvidence:
    word_tokens: tuple[str, ...]; evidence_scores: tuple[float | None, ...]
    d1_support: tuple[float | None, ...]; d2_support: tuple[float | None, ...]; d3_support: tuple[float | None, ...]

@dataclass(frozen=True)
class HardRationale:
    tau: float; selected_mask: tuple[bool, ...]; spans: tuple[EvidenceSpan, ...]

@dataclass(frozen=True)
class PlausibilityMetrics:
    precision: float; recall: float; token_f1: float; iou: float

@dataclass(frozen=True)
class FaithfulnessResult:
    original_predicted_label: int; original_predicted_probability: float
    comprehensiveness: float | None; sufficiency: float | None
    evidence_only_text: str; evidence_removed_text: str; non_applicability_reasons: tuple[str, ...]

def _validate_tau(tau: float) -> None:
    if tau not in FROZEN_TAU_CANDIDATES: raise ValueError("tau must be one of the frozen RQ2 candidates")

def collapse_subword_support_to_words(token_support: torch.Tensor, alignment: RQ2RationaleAlignment, *, token_evidence_score: torch.Tensor | None = None) -> WordEvidence:
    """Max-collapse mapped non-special subwords to original frozen word indices."""
    if token_support.ndim != 2 or token_support.shape[1] != 3: raise ValueError("token_support must have shape [token, D1-D3]")
    if token_support.shape[0] != len(alignment.word_indices): raise ValueError("token_support length must match rationale alignment")
    derived = token_support.max(dim=-1).values
    if token_evidence_score is not None and not torch.allclose(derived, token_evidence_score): raise ValueError("token_evidence_score must equal max over D1-D3 token_support")
    values: list[list[float]] = [[] for _ in alignment.word_tokens]; dims: list[list[list[float]]] = [[[], [], []] for _ in alignment.word_tokens]
    for index, word_index in enumerate(alignment.word_indices):
        if word_index is None: continue
        values[word_index].append(float(derived[index].detach().cpu()))
        for dimension in range(3): dims[word_index][dimension].append(float(token_support[index, dimension].detach().cpu()))
    def collapse(items: Sequence[Sequence[float]]) -> tuple[float | None, ...]: return tuple(max(item) if item else None for item in items)
    return WordEvidence(alignment.word_tokens, collapse(values), collapse([item[0] for item in dims]), collapse([item[1] for item in dims]), collapse([item[2] for item in dims]))

def extract_hard_rationale(word_evidence: WordEvidence, *, tau: float) -> HardRationale:
    """Apply the frozen >= tau rule and make maximal contiguous word spans."""
    _validate_tau(tau); selected = tuple(score is not None and score >= tau for score in word_evidence.evidence_scores)
    spans: list[EvidenceSpan] = []; start: int | None = None
    for index, chosen in enumerate((*selected, False)):
        if chosen and start is None: start = index
        elif not chosen and start is not None:
            spans.append(EvidenceSpan(start, index - 1, word_evidence.word_tokens[start:index])); start = None
    return HardRationale(tau, selected, tuple(spans))

def plausibility_metrics(hard_rationale: HardRationale, *, rationale_gold_majority: Sequence[int] | None, rationale_eligible: bool) -> PlausibilityMetrics | None:
    """Return protocol-defined per-example metrics, or None if ineligible."""
    if not rationale_eligible: return None
    if rationale_gold_majority is None: raise ValueError("eligible rationale example requires rationale_gold_majority")
    gold = tuple(rationale_gold_majority)
    if len(gold) != len(hard_rationale.selected_mask) or any(type(value) is not int or value not in (0, 1) for value in gold): raise ValueError("rationale_gold_majority must be binary and word-aligned")
    if not any(gold): raise ValueError("an eligible rationale example must contain a majority-positive word")
    predicted = {index for index, selected in enumerate(hard_rationale.selected_mask) if selected}; expected = {index for index, value in enumerate(gold) if value}
    intersection, union = len(predicted & expected), len(predicted | expected); precision = intersection / len(predicted) if predicted else 0.0; recall = intersection / len(expected)
    token_f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return PlausibilityMetrics(precision, recall, token_f1, intersection / union)

def aggregate_plausibility(metrics: Sequence[PlausibilityMetrics]) -> PlausibilityMetrics:
    """Unweighted arithmetic mean across the supplied eligible examples only."""
    if not metrics: raise ValueError("at least one eligible plausibility result is required")
    return PlausibilityMetrics(*(sum(getattr(metric, name) for metric in metrics) / len(metrics) for name in ("precision", "recall", "token_f1", "iou")))

def perturb_original_words(words: Sequence[str], hard_rationale: HardRationale) -> tuple[str, str]:
    """Construct frozen-clean evidence-only and evidence-removed word inputs."""
    original = tuple(str(word) for word in words)
    if len(original) != len(hard_rationale.selected_mask): raise ValueError("original words and hard rationale must share word indices")
    only = frozen_minimal_clean(" ".join(word for word, selected in zip(original, hard_rationale.selected_mask) if selected))
    removed = frozen_minimal_clean(" ".join(word for word, selected in zip(original, hard_rationale.selected_mask) if not selected))
    return only, removed

def _original_predicted_label(logits: torch.Tensor) -> int:
    if logits.shape != (2,) or not torch.isfinite(logits).all(): raise ValueError("classification logits must be a finite two-logit vector")
    return int(logits[1] > logits[0])

def faithfulness(*, original_logits: torch.Tensor, original_words: Sequence[str], hard_rationale: HardRationale, predict_logits: Callable[[str], torch.Tensor]) -> FaithfulnessResult:
    """Score perturbations against the original predicted class only."""
    label = _original_predicted_label(original_logits); original_probability = float(torch.softmax(original_logits, dim=-1)[label])
    only, removed = perturb_original_words(original_words, hard_rationale); reasons = []
    if not any(hard_rationale.selected_mask): reasons.append("no_hard_evidence")
    if not only: reasons.append("evidence_only_empty")
    if not removed: reasons.append("evidence_removed_empty")
    if reasons: return FaithfulnessResult(label, original_probability, None, None, only, removed, tuple(reasons))
    removed_probability = float(torch.softmax(predict_logits(removed), dim=-1)[label]); only_probability = float(torch.softmax(predict_logits(only), dim=-1)[label])
    return FaithfulnessResult(label, original_probability, original_probability - removed_probability, original_probability - only_probability, only, removed, ())

def case_audit_rank(sample_id: str) -> str:
    return hashlib.sha256(f"RQ2_CASE_AUDIT_V1.0|{sample_id}".encode("utf-8")).hexdigest()

@dataclass(frozen=True)
class EvidenceChainRecord:
    """Structured evaluator output only; it is not a registration or Evidence Lock."""
    post_id: str; sample_id: str; text_raw: str; text_clean: str; word_evidence: WordEvidence; hard_rationale: HardRationale
    gold_label: int; predicted_label: int; prediction_confidence: float; rationale_eligible: bool
    rationale_gold_majority: tuple[int, ...] | None; plausibility: PlausibilityMetrics | None
    faithfulness_result: FaithfulnessResult | None; lambda_evi: float | None; model_identity: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        data = {"post_id": self.post_id, "sample_id": self.sample_id, "text_raw": self.text_raw, "text_clean": self.text_clean, "word_evidence": asdict(self.word_evidence), "hard_rationale": asdict(self.hard_rationale), "gold_label": self.gold_label, "predicted_label": self.predicted_label, "prediction_confidence": self.prediction_confidence, "rationale_eligible": self.rationale_eligible, "rationale_gold_majority": self.rationale_gold_majority, "plausibility": asdict(self.plausibility) if self.plausibility is not None else None, "faithfulness_result": asdict(self.faithfulness_result) if self.faithfulness_result is not None else None, "lambda_evi": self.lambda_evi, "model_identity": dict(self.model_identity), "case_rank": case_audit_rank(self.sample_id)}
        hard = data.pop("hard_rationale"); data["selected_evidence_spans"] = hard["spans"]; data["tau"] = hard["tau"]
        data["word_evidence_scores"] = data.pop("word_evidence")["evidence_scores"]
        data["d1_word_support"], data["d2_word_support"], data["d3_word_support"] = self.word_evidence.d1_support, self.word_evidence.d2_support, self.word_evidence.d3_support
        data["original_words"] = self.word_evidence.word_tokens
        data["rationale_gold_majority_when_eligible"] = data.pop("rationale_gold_majority") if self.rationale_eligible else None
        if self.plausibility is not None:
            values = data.pop("plausibility"); data["token_precision_when_applicable"] = values["precision"]; data["token_recall_when_applicable"] = values["recall"]; data["token_f1_when_applicable"] = values["token_f1"]; data["iou_when_applicable"] = values["iou"]
        else: data.pop("plausibility")
        if self.faithfulness_result is not None:
            values = data.pop("faithfulness_result"); data["comprehensiveness_when_applicable"] = values["comprehensiveness"]; data["sufficiency_when_applicable"] = values["sufficiency"]; data["non_applicability_reasons"] = values["non_applicability_reasons"]
        else: data.pop("faithfulness_result"); data["non_applicability_reasons"] = ()
        return data
