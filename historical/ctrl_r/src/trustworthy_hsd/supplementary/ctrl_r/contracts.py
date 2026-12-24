"""Pure admission/selection helpers. No data loading or scientific execution."""
from __future__ import annotations
from dataclasses import dataclass
import math
from .model import LAMBDA_CANDIDATES, BACKBONE, REVISION
TAUS = tuple(i / 10 for i in range(1, 10))
TRAIN_HASH = '02f79b4e5990d7ecaf94c2b399877739d976e0d5dece31d637b3117b3eefe42d'
VAL_HASH = '2d22366bb664203ea04a8193aaf3fdc98552d8074d112ff3433a60260e0737a7'


def validate_development_identity(*, split, count, split_sha256, class_counts):
    """Validate supplied provenance, never read IDs/examples or regenerate splits."""
    expected = {'train': (15350, TRAIN_HASH, (10607, 4743)),
                'val': (1922, VAL_HASH, (1329, 593))}
    if split not in expected:
        raise ValueError('CTRL-R development permits only train/val, never TEST')
    if type(count) is not int or any(type(c) is not int for c in class_counts) or (count, split_sha256, tuple(class_counts)) != expected[split]:
        raise ValueError('frozen count, split identity or binary class supports mismatch')
    return {'status': 'SUPPLIED_METADATA_MATCHES', 'split': split,
            'does_not_establish_record_content_validation': True}


@dataclass(frozen=True)
class DevelopmentRow:
    split: str
    seed: int
    lambda_rat: float
    tau: float
    token_f1: float
    iou: float
    macro_f1: float
    checkpoint_sha256: str
    checkpoint_identity: str


def select_validation_candidate(rows):
    """Require the complete 4x9 VAL-only table; returns no freeze/authority artifact."""
    rows = tuple(rows)
    if len(rows) != 36:
        raise ValueError('exactly 36 validation candidate rows required')
    observed = set()
    checkpoints = {}
    for r in rows:
        if not isinstance(r, DevelopmentRow) or r.split != 'val' or type(r.seed) is not int or r.seed != 42:
            raise ValueError('selection accepts only development seed42 VALIDATION rows')
        key = (r.lambda_rat, r.tau)
        if r.lambda_rat not in LAMBDA_CANDIDATES or r.tau not in TAUS or key in observed:
            raise ValueError('missing, duplicate or unsupported validation candidate')
        observed.add(key)
        if any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1
               for v in (r.token_f1, r.iou, r.macro_f1)):
            raise ValueError('validation metrics must be finite proportions')
        if (not isinstance(r.checkpoint_sha256, str) or len(r.checkpoint_sha256) != 64 or any(c not in '0123456789abcdef' for c in r.checkpoint_sha256)
                or not r.checkpoint_identity):
            raise ValueError('candidate checkpoint identity/hash required')
        binding = (r.checkpoint_sha256, r.checkpoint_identity)
        if r.lambda_rat in checkpoints and checkpoints[r.lambda_rat] != binding:
            raise ValueError('each lambda must evaluate all taus on the same selected checkpoint')
        checkpoints[r.lambda_rat] = binding
    if observed != {(l, t) for l in LAMBDA_CANDIDATES for t in TAUS}:
        raise ValueError('incomplete validation candidate grid')
    # Integer tenths avoid floating-point asymmetry in the 0.4/0.6 tie.
    return min(rows, key=lambda r: (-r.token_f1, -r.iou, -r.macro_f1,
                                    r.lambda_rat, abs(round(10*r.tau)-5), r.tau))


def checkpoint_should_replace(previous_macro_f1, candidate_macro_f1):
    if not math.isfinite(candidate_macro_f1) or not 0 <= candidate_macro_f1 <= 1:
        raise ValueError('checkpoint selection requires finite VALIDATION Macro-F1')
    if previous_macro_f1 is not None and (not math.isfinite(previous_macro_f1) or not 0 <= previous_macro_f1 <= 1):
        raise ValueError('previous VALIDATION Macro-F1 invalid')
    return previous_macro_f1 is None or candidate_macro_f1 > previous_macro_f1
