"""Ordinary RoBERTa classification plus a linear rationale head.

The caller supplies a separately authorised backbone instance. This module has
no pretrained loader, tokenizer, dataset access, optimiser, or execution loop.
It is not registered as an existing RQ2 V1/V2 condition.
"""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F

EXPERIMENT_ID = 'SCI_PAPER_01_CTRL_R_V1_0'
BACKBONE = 'FacebookAI/roberta-base'
REVISION = 'e2da8e2f811d1448a5b465c236feacd80ffbac7b'
LAMBDA_CANDIDATES = (.1, .3, .5, 1.)
TRAIN_CLASS_COUNTS = (10607, 4743)

@dataclass(frozen=True)
class CtrlRConfig:
    lambda_rat: float
    experiment_id: str = EXPERIMENT_ID
    backbone: str = BACKBONE
    revision: str = REVISION
    hidden_size: int = 768
    initializer_std: float = .02
    train_class_counts: tuple[int, int] = TRAIN_CLASS_COUNTS

    def validate(self) -> None:
        if type(self.lambda_rat) is not float or self.lambda_rat not in LAMBDA_CANDIDATES:
            raise ValueError('lambda_rat must be an explicit development candidate float')
        if (self.experiment_id, self.backbone, self.revision, self.hidden_size,
            self.initializer_std, self.train_class_counts) != (
            EXPERIMENT_ID, BACKBONE, REVISION, 768, .02, TRAIN_CLASS_COUNTS):
            raise ValueError('CTRL-R scientific identity or fixed model controls mismatch')


def _binary_mask(mask: torch.Tensor) -> torch.Tensor:
    if mask.dtype == torch.bool:
        return mask
    if not torch.isfinite(mask).all() or not ((mask == 0) | (mask == 1)).all():
        raise ValueError('mask must contain exactly zero or one')
    return mask.bool()


def masked_rationale_bce(logits: torch.Tensor, targets: torch.Tensor,
                         mask: torch.Tensor) -> torch.Tensor:
    if logits.ndim != 2 or targets.shape != logits.shape or mask.shape != logits.shape:
        raise ValueError('rationale tensors must share [batch, token]')
    if targets.device != logits.device or mask.device != logits.device:
        raise ValueError('rationale tensors must share a device')
    if not torch.isfinite(logits).all():
        raise ValueError('rationale logits must be finite')
    valid = _binary_mask(mask)
    selected = targets[valid]
    if selected.numel() and (not torch.isfinite(selected).all() or
                             not ((selected == 0) | (selected == 1)).all()):
        raise ValueError('supervised rationale targets must be binary')
    if not bool(valid.any()):
        return logits.sum() * 0.
    return F.binary_cross_entropy_with_logits(logits[valid], selected.to(logits.dtype))


class CtrlRModel(nn.Module):
    """No definition inputs, prototypes, dimension targets, or aligned CLS features."""
    def __init__(self, baseline: nn.Module, config: CtrlRConfig):
        super().__init__()
        config.validate()
        if not isinstance(baseline, nn.Module) or not all(
            hasattr(baseline, name) for name in ('roberta', 'classifier', 'config')):
            raise TypeError('supply a plain RoBERTa sequence classifier instance')
        bc = baseline.config
        if (getattr(bc, 'model_type', None), getattr(bc, 'hidden_size', None),
            getattr(bc, 'num_labels', None)) != ('roberta', 768, 2):
            raise ValueError('plain RoBERTa configuration mismatch')
        if dict(bc.id2label) != {0: 'non-hate', 1: 'hate'} or dict(bc.label2id) != {'non-hate': 0, 'hate': 1}:
            raise ValueError('binary label mapping mismatch')
        c = baseline.classifier
        if not (isinstance(c.dropout, nn.Dropout) and isinstance(c.dense, nn.Linear)
                and isinstance(c.out_proj, nn.Linear)
                and (c.dense.in_features, c.dense.out_features,
                     c.out_proj.in_features, c.out_proj.out_features) == (768, 768, 768, 2)):
            raise ValueError('classification head must take CLS H, without alignment features')
        forbidden = ('definition', 'prototype', 'alignment', 'dimension')
        if any(any(tag in name.lower() for tag in forbidden)
               for name, _ in list(baseline.named_modules()) + list(baseline.named_buffers())):
            raise ValueError('baseline contains forbidden definition/dimension components')
        if any(p.dtype != torch.float32 for p in baseline.parameters()):
            raise ValueError('CTRL-R requires FP32 model parameters')
        self.config = config
        self.roberta = baseline.roberta
        self.classifier = baseline.classifier
        self.rationale_head = nn.Linear(768, 1)
        nn.init.normal_(self.rationale_head.weight, mean=0., std=.02)
        nn.init.zeros_(self.rationale_head.bias)
        counts = torch.tensor(config.train_class_counts, dtype=torch.float32)
        self.classification_loss_fn = nn.CrossEntropyLoss(weight=counts.sum() / (2 * counts))

    def forward(self, *, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                special_token_ids, labels: torch.Tensor | None = None,
                rationale_targets: torch.Tensor | None = None,
                evidence_mask: torch.Tensor | None = None,
                rationale_eligible: torch.Tensor | None = None) -> dict:
        if input_ids.ndim != 2 or not input_ids.numel() or input_ids.shape[1] > 256 or input_ids.dtype != torch.long:
            raise ValueError('input_ids must be nonempty long [batch, token] with length<=256')
        if attention_mask.shape != input_ids.shape or attention_mask.device != input_ids.device:
            raise ValueError('attention mask shape/device mismatch')
        attended = _binary_mask(attention_mask)
        specials = tuple(special_token_ids)
        if not specials or any(type(x) is not int for x in specials):
            raise ValueError('explicit integer special token IDs required')
        valid = attended.clone()
        for token_id in specials:
            valid &= input_ids != token_id
        if not bool(valid.any(dim=1).all()):
            raise ValueError('each example requires observable non-special tokens')
        batch = input_ids.shape[0]
        if labels is not None and (labels.shape != (batch,) or labels.dtype != torch.long
                                   or labels.device != input_ids.device
                                   or not ((labels == 0) | (labels == 1)).all()):
            raise ValueError('labels must be binary long [batch] on input device')
        supplied = (rationale_targets is not None, evidence_mask is not None,
                    rationale_eligible is not None)
        if any(supplied) and not all(supplied):
            raise ValueError('targets, evidence mask and eligibility are required together')
        if all(supplied):
            if labels is None:
                raise ValueError('labels required to validate positive-class rationale supervision')
            if (evidence_mask.shape != input_ids.shape or rationale_targets.shape != input_ids.shape
                    or rationale_eligible.shape != (batch,) or evidence_mask.device != input_ids.device
                    or rationale_targets.device != input_ids.device or rationale_eligible.device != input_ids.device):
                raise ValueError('supervision shape/device mismatch')
            eligible = _binary_mask(rationale_eligible)
            mask = _binary_mask(evidence_mask)
            if bool((eligible & (labels != 1)).any()):
                raise ValueError('only positive-class examples may be rationale eligible')
            if bool((mask & ~(valid & eligible[:, None])).any()):
                raise ValueError('rationale mask includes special/padding/ineligible positions')
        hidden = self.roberta(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if hidden.shape != (*input_ids.shape, 768):
            raise ValueError('encoder hidden-state dimensions mismatch')
        logits = self.classifier(hidden)
        if logits.shape != (batch, 2) or not torch.isfinite(logits).all():
            raise ValueError('classification logits invalid')
        rat_logits = self.rationale_head(hidden).squeeze(-1)
        if not torch.isfinite(rat_logits).all():
            raise ValueError('rationale logits invalid')
        cls_loss = None if labels is None else self.classification_loss_fn(logits, labels)
        rat_loss = None if rationale_targets is None else masked_rationale_bce(rat_logits, rationale_targets, evidence_mask)
        total = cls_loss
        if rat_loss is not None:
            total = self.config.lambda_rat * rat_loss if total is None else total + self.config.lambda_rat * rat_loss
        return dict(logits=logits, probabilities=torch.softmax(logits, -1),
                    rationale_logits=rat_logits, evidence_score=torch.sigmoid(rat_logits),
                    valid_token_mask=valid, classification_loss=cls_loss,
                    rationale_loss=rat_loss, total_loss=total,
                    experiment_id=self.config.experiment_id)
