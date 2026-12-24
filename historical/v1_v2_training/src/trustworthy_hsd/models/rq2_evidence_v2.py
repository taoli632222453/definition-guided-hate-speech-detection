"""Additive RQ2 V2 evidence supervision over the frozen V1 token support."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from trustworthy_hsd.models.definition_guided_alignment import DefinitionGuidedRobertaV1


@dataclass(frozen=True)
class RQ2EvidenceV2Config:
    """Runtime-only V2 configuration; selection of lambda_evi is not implied."""

    lambda_evi: float
    lambda_align: float = 0.3

    def validate(self) -> None:
        if not isinstance(self.lambda_evi, float) or self.lambda_evi <= 0:
            raise ValueError("lambda_evi must be an explicit positive float")
        if self.lambda_align != 0.3:
            raise ValueError("RQ2 V2 requires frozen lambda_align=0.3")


def masked_evidence_bce(
    evidence_score: torch.Tensor,
    rationale_targets: torch.Tensor,
    evidence_mask: torch.Tensor,
) -> torch.Tensor:
    """Mean BCE on protocol-eligible mapped subwords, or differentiable zero."""
    if evidence_score.ndim != 2 or rationale_targets.shape != evidence_score.shape or evidence_mask.shape != evidence_score.shape:
        raise ValueError("evidence score, rationale targets, and mask must share [batch, token]")
    if not torch.isfinite(evidence_score).all() or not ((evidence_score >= 0) & (evidence_score <= 1)).all():
        raise ValueError("evidence_score must be finite in [0, 1]")
    if evidence_mask.dtype == torch.bool:
        valid = evidence_mask
    else:
        if not torch.isfinite(evidence_mask).all() or not ((evidence_mask == 0) | (evidence_mask == 1)).all():
            raise ValueError("evidence_mask must be binary")
        valid = evidence_mask.bool()
    supervised = rationale_targets[valid]
    if supervised.numel() and (not torch.isfinite(supervised).all() or not ((supervised == 0) | (supervised == 1)).all()):
        raise ValueError("supervised rationale targets must be binary")
    if not bool(valid.any()):
        return evidence_score.sum() * 0.0
    safe_targets = torch.where(valid, rationale_targets.to(evidence_score.dtype), torch.zeros_like(evidence_score))
    return (F.binary_cross_entropy(evidence_score, safe_targets, reduction="none") * valid.to(evidence_score.dtype)).sum() / valid.sum()


class DefinitionGuidedRobertaV2(nn.Module):
    """V1 plus BCE supervision derived solely from its existing token_support."""

    def __init__(self, v1: DefinitionGuidedRobertaV1, config: RQ2EvidenceV2Config) -> None:
        super().__init__()
        if not isinstance(v1, DefinitionGuidedRobertaV1):
            raise TypeError("RQ2 V2 must wrap the existing DefinitionGuidedRobertaV1")
        config.validate()
        if v1.config.lambda_align != config.lambda_align:
            raise ValueError("wrapped V1 must retain frozen lambda_align=0.3")
        self.v1 = v1
        self.config = config

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        special_token_ids: Iterable[int],
        labels: torch.Tensor | None = None,
        dimension_targets: torch.Tensor | None = None,
        dimension_mask: torch.Tensor | None = None,
        rationale_targets: torch.Tensor | None = None,
        evidence_mask: torch.Tensor | None = None,
        classification_loss_fn: Callable | None = None,
    ) -> dict:
        if (rationale_targets is None) != (evidence_mask is None):
            raise ValueError("rationale_targets and evidence_mask must be supplied together")
        output = self.v1(
            input_ids=input_ids, attention_mask=attention_mask,
            special_token_ids=special_token_ids, labels=labels,
            dimension_targets=dimension_targets, dimension_mask=dimension_mask,
            classification_loss_fn=classification_loss_fn,
        )
        evidence_score = output["token_support"].max(dim=-1).values
        evidence_loss = None if rationale_targets is None else masked_evidence_bce(
            evidence_score, rationale_targets, evidence_mask
        )
        total_loss = output["classification_loss"]
        if output["alignment_loss"] is not None:
            total_loss = output["alignment_loss"] * self.config.lambda_align if total_loss is None else total_loss + self.config.lambda_align * output["alignment_loss"]
        if evidence_loss is not None:
            total_loss = evidence_loss * self.config.lambda_evi if total_loss is None else total_loss + self.config.lambda_evi * evidence_loss
        return {
            **output,
            "probabilities": torch.softmax(output["logits"], dim=-1),
            "evidence_score": evidence_score,
            "rationale_targets": rationale_targets,
            "evidence_mask": evidence_mask,
            "evidence_loss": evidence_loss,
            "total_loss": total_loss,
            "lambda_evi": self.config.lambda_evi,
        }
