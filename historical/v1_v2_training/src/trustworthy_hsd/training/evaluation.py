"""Validation-only metrics under the frozen unified decision rule."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .loaders import assert_validation_batch


def predict_two_logit_argmax_with_class0_tie(logits: torch.Tensor) -> torch.Tensor:
    if logits.ndim != 2 or logits.shape[1] != 2:
        raise ValueError("decision rule requires logits shaped [batch_size, 2]")
    return (logits[:, 1] > logits[:, 0]).to(dtype=torch.long)


def binary_macro_f1(predictions: torch.Tensor, labels: torch.Tensor) -> float:
    if predictions.ndim != 1 or labels.ndim != 1 or predictions.shape != labels.shape:
        raise ValueError("predictions and labels must be equal-length vectors")
    if predictions.numel() == 0:
        raise ValueError("Macro-F1 requires at least one example")
    if not torch.all((predictions == 0) | (predictions == 1)):
        raise ValueError("predictions must be binary")
    if not torch.all((labels == 0) | (labels == 1)):
        raise ValueError("labels must be binary")
    scores = []
    for class_id in (0, 1):
        tp = int(torch.sum((predictions == class_id) & (labels == class_id)))
        fp = int(torch.sum((predictions == class_id) & (labels != class_id)))
        fn = int(torch.sum((predictions != class_id) & (labels == class_id)))
        denominator = 2 * tp + fp + fn
        scores.append(0.0 if denominator == 0 else (2 * tp) / denominator)
    return sum(scores) / 2


@dataclass(frozen=True)
class ValidationMetrics:
    validation_loss: float
    macro_f1: float
    example_count: int


def evaluate_validation(model, loader, loss_fn, device: torch.device) -> ValidationMetrics:
    """Evaluate VALIDATION only; no threshold optimization or TEST API exists."""
    model.eval()
    logits_parts = []
    label_parts = []
    with torch.no_grad():
        for batch in loader:
            assert_validation_batch(batch)
            logits = model(
                input_ids=batch.input_ids.to(device),
                attention_mask=batch.attention_mask.to(device),
            ).logits
            logits_parts.append(logits)
            label_parts.append(batch.labels.to(device))
    if not logits_parts:
        raise ValueError("VALIDATION loader must not be empty")
    logits = torch.cat(logits_parts)
    labels = torch.cat(label_parts)
    loss = loss_fn(logits, labels)
    predictions = predict_two_logit_argmax_with_class0_tie(logits)
    return ValidationMetrics(float(loss.item()), binary_macro_f1(predictions, labels), len(labels))
