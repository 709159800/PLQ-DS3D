from __future__ import annotations

from itertools import filterfalse

import torch
import torch.nn as nn
import torch.nn.functional as F


def _lovasz_grad(gt_sorted):
    count = len(gt_sorted)
    positives = gt_sorted.sum()
    intersection = positives - gt_sorted.float().cumsum(0)
    union = positives + (1 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / union
    if count > 1:
        jaccard[1:count] = jaccard[1:count] - jaccard[:-1]
    return jaccard


def _mean(values, ignore_nan=False, empty=0):
    values = iter(filterfalse(lambda value: value != value, values) if ignore_nan else values)
    try:
        count = 1
        accumulator = next(values)
    except StopIteration:
        return empty
    for count, value in enumerate(values, 2):
        accumulator += value
    return accumulator if count == 1 else accumulator / count


def lovasz_softmax_flat(probabilities, labels):
    if probabilities.numel() == 0:
        return probabilities.sum() * 0.0
    losses = []
    for class_index in labels.unique():
        foreground = (labels == class_index).type_as(probabilities)
        class_probability = probabilities[:, class_index]
        errors = (foreground - class_probability).abs()
        errors_sorted, permutation = torch.sort(errors, descending=True)
        foreground_sorted = foreground[permutation]
        losses.append(torch.dot(errors_sorted, _lovasz_grad(foreground_sorted)))
    return _mean(losses)


class CELovaszLoss(nn.Module):
    """Pointcept's CE + multiclass Lovasz objective."""

    def __init__(self, weight: torch.Tensor | None):
        super().__init__()
        if weight is None:
            self.register_buffer("weight", None)
        else:
            self.register_buffer("weight", weight.detach().float())

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits_float = logits.float()
        cross_entropy = F.cross_entropy(
            logits_float, target, weight=self.weight, label_smoothing=0.0
        )
        lovasz = lovasz_softmax_flat(
            torch.softmax(logits_float, dim=1), target
        )
        return cross_entropy + lovasz
