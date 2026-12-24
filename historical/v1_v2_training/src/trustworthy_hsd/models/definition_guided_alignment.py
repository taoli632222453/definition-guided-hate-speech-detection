"""Frozen RQ1 V1 Definition-Guided Alignment, isolated from V0."""
from __future__ import annotations
import copy, json
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
P04_AUTHORITY_PATH = ROOT / "docs/analysis/RQ1_P04_DEFINITION_BANK_AUTHORITY_V1.0.json"
P04_AUTHORITY_ID, P04_VERSION = "RQ1_P04_DEFINITION_BANK_AUTHORITY_V1.0", "P04_DEFINITION_BANK_V1.0"
P05_AUTHORITY_ID, P05_VERSION = "RQ1_P05_DEFINITION_ALIGNMENT_PROTOCOL_AUTHORITY_V1.0", "P05_DEFINITION_ALIGNMENT_PROTOCOL_V1.0"
P05_CLARIFICATION_ID = "RQ1_P05_IMPLEMENTATION_CLARIFICATION_V1.0"
DIMENSION_ORDER = ("D1", "D2", "D3")
DIMENSION_NAMES = ("Group Targeting", "Degrading or Dehumanising Characterisation", "Exclusion, Hostility, or Harm Endorsement")
FORMAL_LAMBDA_ALIGN_VALUES = (0.1, 0.3, 0.5, 1.0)

@dataclass(frozen=True)
class DefinitionBank:
    authority_id: str; version: str; dimension_order: tuple[str, str, str]; canonical_definitions: tuple[str, str, str]

def load_frozen_definition_bank(path: Path = P04_AUTHORITY_PATH) -> DefinitionBank:
    payload = json.loads(path.read_text(encoding="utf-8")); entries = payload.get("dimension_bank")
    if payload.get("artifact_id") != P04_AUTHORITY_ID or payload.get("version") != P04_VERSION or tuple(payload.get("dimension_order", ())) != DIMENSION_ORDER or not isinstance(entries, list) or len(entries) != 3:
        raise ValueError("P04 Definition Bank identity, version, or frozen order mismatch")
    if tuple(x.get("dimension_id") for x in entries) != DIMENSION_ORDER or tuple(x.get("canonical_name") for x in entries) != DIMENSION_NAMES:
        raise ValueError("P04 Definition Bank dimension identity/order mismatch")
    definitions = tuple(x.get("canonical_definition") for x in entries)
    if any(not isinstance(x, str) or not x.strip() for x in definitions): raise ValueError("P04 canonical definitions must be non-empty")
    return DefinitionBank(P04_AUTHORITY_ID, P04_VERSION, DIMENSION_ORDER, definitions)

@dataclass(frozen=True)
class RQ1DefinitionGuidedAlignmentConfig:
    lambda_align: float
    treatment_condition: str = "V1"; backbone: str = "RoBERTa"; p04_authority_id: str = P04_AUTHORITY_ID; p04_version: str = P04_VERSION; p05_authority_id: str = P05_AUTHORITY_ID; p05_version: str = P05_VERSION; clarification_id: str = P05_CLARIFICATION_ID; dimension_order: tuple[str,str,str] = DIMENSION_ORDER; alignment_mechanism_identity: str = "P05_DEFINITION_GUIDED_ALIGNMENT_MAX_COSINE_V1.0"
    def validate(self) -> None:
        if self.lambda_align not in FORMAL_LAMBDA_ALIGN_VALUES: raise ValueError("lambda_align must be one of the frozen formal candidates")
        if (self.treatment_condition, self.backbone, self.p04_authority_id, self.p04_version, self.p05_authority_id, self.p05_version, self.clarification_id, self.dimension_order) != ("V1", "RoBERTa", P04_AUTHORITY_ID, P04_VERSION, P05_AUTHORITY_ID, P05_VERSION, P05_CLARIFICATION_ID, DIMENSION_ORDER): raise ValueError("RQ1 V1 identity mismatch")
    def as_serializable_dict(self):
        self.validate(); result = asdict(self); result["dimension_order"] = list(self.dimension_order); return result

def _validate_p03_supervision(alignment, targets, mask):
    if targets.shape != alignment.shape or mask.shape != alignment.shape or alignment.ndim != 2 or alignment.shape[1] != 3: raise ValueError("alignment, targets, and mask must share [batch, 3]")
    if mask.dtype == torch.bool: valid = mask
    else:
        if not torch.isfinite(mask).all() or not ((mask == 0) | (mask == 1)).all(): raise ValueError("numeric dimension mask values must be exactly 0 or 1")
        valid = mask.bool()
    supervised = targets[valid]
    if supervised.numel() and (not torch.isfinite(supervised).all() or not ((supervised == 0) | (supervised == 1)).all()): raise ValueError("supervised dimension targets must be finite 0 or 1")
    return valid, torch.where(valid, targets.to(alignment.dtype), torch.zeros_like(alignment))

def masked_alignment_bce(alignment, targets, mask):
    valid, safe_targets = _validate_p03_supervision(alignment, targets, mask)
    return alignment.sum() * 0.0 if not bool(valid.any()) else (F.binary_cross_entropy(alignment, safe_targets, reduction="none") * valid.to(alignment.dtype)).sum() / valid.sum()

class DefinitionGuidedRobertaV1(nn.Module):
    def __init__(self, baseline_model: nn.Module, config: RQ1DefinitionGuidedAlignmentConfig, definition_tokenizer: Callable):
        super().__init__(); config.validate()
        if not hasattr(baseline_model, "roberta") or not hasattr(baseline_model, "classifier"): raise TypeError("V1 requires accepted RoBERTa classifier")
        self.roberta = baseline_model.roberta; h = int(baseline_model.config.hidden_size); self.dropout = copy.deepcopy(baseline_model.classifier.dropout); self.dense = nn.Linear(h+3, h); self.out_proj = copy.deepcopy(baseline_model.classifier.out_proj); self.config = config; self.definition_bank = load_frozen_definition_bank()
        encoded = definition_tokenizer(list(self.definition_bank.canonical_definitions), add_special_tokens=True, truncation=True, max_length=256, padding=True, return_attention_mask=True, return_tensors="pt")
        ids, masks = encoded["input_ids"], encoded["attention_mask"]
        if tuple(ids.shape[:1]) != (3,) or tuple(masks.shape) != tuple(ids.shape): raise ValueError("P04 tokenizer output must contain ordered D1/D2/D3 inputs")
        self.register_buffer("_definition_input_ids", ids.to(torch.long), persistent=True); self.register_buffer("_definition_attention_mask", masks.to(torch.long), persistent=True)
    def forward(self, *, input_ids, attention_mask, special_token_ids: Iterable[int], labels=None, dimension_targets=None, dimension_mask=None, classification_loss_fn: Callable | None = None):
        sample_hidden = self.roberta(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state; definition_hidden = self.roberta(input_ids=self._definition_input_ids, attention_mask=self._definition_attention_mask).last_hidden_state
        z_i, p_j = sample_hidden[:,0,:], definition_hidden[:,0,:]
        ids = torch.tensor(tuple(special_token_ids), dtype=input_ids.dtype, device=input_ids.device)
        valid = attention_mask.bool() & (input_ids.unsqueeze(-1) != ids).all(-1)
        if not bool(valid.any(1).all()): raise ValueError("RQ1 alignment requires a valid non-special token")
        q = ((F.cosine_similarity(sample_hidden.unsqueeze(2), p_j[None,None,:,:], dim=-1)+1)/2).clamp(0,1)
        a_i = q.masked_fill(~valid.unsqueeze(-1), float("-inf")).max(1).values
        x = self.dropout(torch.cat((z_i,a_i),-1)); x = torch.tanh(self.dense(x)); logits = self.out_proj(self.dropout(x))
        l_cls = None if labels is None else (classification_loss_fn(logits,labels) if classification_loss_fn else (_ for _ in ()).throw(ValueError("classification_loss_fn is required")))
        if (dimension_targets is None) != (dimension_mask is None): raise ValueError("targets and mask must be supplied together")
        l_align = None if dimension_targets is None else masked_alignment_bce(a_i,dimension_targets,dimension_mask)
        total = l_cls if l_align is None or l_cls is None else l_cls + self.config.lambda_align*l_align
        return {"logits":logits,"alignment":a_i,"token_support":q,"sample_representation":z_i,"definition_prototypes":p_j,"classification_loss":l_cls,"alignment_loss":l_align,"total_loss":total,"dimension_targets":dimension_targets,"dimension_mask":dimension_mask,"dimension_order":DIMENSION_ORDER,"p04_authority_id":P04_AUTHORITY_ID,"p04_version":P04_VERSION,"p05_authority_id":P05_AUTHORITY_ID,"p05_version":P05_VERSION,"clarification_id":P05_CLARIFICATION_ID,"lambda_align":self.config.lambda_align}
