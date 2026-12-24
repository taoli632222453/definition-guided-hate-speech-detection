"""Adapters for previously constructed frozen rationale alignment objects.

No tokenizer/cleaning/eligibility reconstruction is introduced. The future real
adapter must supply the original accepted RQ2RationaleAlignment instances.
Synthetic tests use structural stand-ins, avoiding legacy eager asset imports.
"""
from __future__ import annotations
import math
import torch


def padded_rationale_tensors(alignments, labels, sequence_length):
    alignments = tuple(alignments); labels = tuple(labels)
    if not alignments or len(alignments) != len(labels) or type(sequence_length) is not int or not 1 <= sequence_length <= 256:
        raise ValueError('nonempty matching alignment/label batch and max_length<=256 required')
    targets, masks, eligible = [], [], []
    for a, label in zip(alignments, labels):
        if type(label) is not int or label not in (0, 1) or type(a.rationale_eligible) is not bool:
            raise ValueError('binary labels and boolean eligibility required')
        t, m, w = tuple(a.rationale_targets), tuple(a.evidence_mask), tuple(a.word_indices)
        if not len(t) == len(m) == len(w) or len(t) > sequence_length:
            raise ValueError('alignment lengths must match and fit batch padding')
        if not t or any(type(x) is not int or x not in (0, 1) for x in (*t, *m)):
            raise ValueError('stored alignment targets and masks must be binary')
        if any(x is not None and (type(x) is not int or x < 0) for x in w):
            raise ValueError('word mapping indices invalid')
        if a.rationale_eligible and label != 1:
            raise ValueError('negative-class example cannot be rationale eligible')
        if any(m) and (not a.rationale_eligible or any(flag and idx is None for flag, idx in zip(m, w))):
            raise ValueError('frozen mask cannot supervise ineligible/unmapped positions')
        pad = (0,) * (sequence_length - len(t))
        targets.append(t + pad); masks.append(m + pad); eligible.append(a.rationale_eligible)
    return (torch.tensor(targets, dtype=torch.float32), torch.tensor(masks, dtype=torch.long),
            torch.tensor(eligible, dtype=torch.bool))


def collapse_scores_to_words(scores, word_indices, number_of_words, valid_token_mask):
    """Max-pool observable subwords; keep unobservable words as None, not zero."""
    if not (len(scores) == len(word_indices) == len(valid_token_mask)) or type(number_of_words) is not int or number_of_words <= 0:
        raise ValueError('score/mapping/mask lengths or word count invalid')
    result = [None] * number_of_words
    for score, index, valid in zip(scores, word_indices, valid_token_mask):
        if type(valid) not in (int, bool) or valid not in (0, 1):
            raise ValueError('valid token mask must be binary')
        if type(score) not in (float, int) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('word scores must be finite proportions')
        if index is not None and (type(index) is not int or not 0 <= index < number_of_words):
            raise ValueError('word index outside original reference span')
        if valid and index is not None:
            result[index] = score if result[index] is None else max(result[index], score)
    return tuple(result)
