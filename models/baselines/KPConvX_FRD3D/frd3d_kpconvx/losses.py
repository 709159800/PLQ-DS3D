from __future__ import annotations

import torch


def _lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    count = len(gt_sorted)
    positives = gt_sorted.sum()
    intersection = positives - gt_sorted.float().cumsum(0)
    union = positives + (1.0 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / union.clamp_min(1e-12)
    if count > 1:
        jaccard = torch.cat((jaccard[:1], jaccard[1:count] - jaccard[:-1]))
    return jaccard


def lovasz_softmax_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Official-style multiclass Lovasz-Softmax over classes present in the batch."""
    probabilities = logits.softmax(dim=1)
    losses = []
    for class_id in labels.unique():
        class_index = int(class_id.item())
        foreground = (labels == class_index).type_as(probabilities)
        errors = (foreground - probabilities[:, class_index]).abs()
        errors_sorted, permutation = torch.sort(errors, descending=True)
        foreground_sorted = foreground[permutation]
        losses.append(torch.dot(errors_sorted, _lovasz_grad(foreground_sorted)))
    if not losses:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()
