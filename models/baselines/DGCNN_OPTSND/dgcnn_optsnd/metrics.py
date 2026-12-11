from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score

from .constants import CLASS_NAMES, DEFECT_INDICES, PIT_STAIN_INDICES


def confusion(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    size = len(CLASS_NAMES)
    encoded = size * target.astype(np.int64) + prediction.astype(np.int64)
    return np.bincount(encoded, minlength=size * size).reshape(size, size)


def confusion_metrics(matrix: np.ndarray) -> dict:
    true_positive = np.diag(matrix).astype(np.float64)
    actual = matrix.sum(axis=1).astype(np.float64)
    predicted = matrix.sum(axis=0).astype(np.float64)
    union = actual + predicted - true_positive
    iou = np.divide(true_positive, union, out=np.zeros_like(true_positive), where=union > 0)
    recall = np.divide(true_positive, actual, out=np.zeros_like(true_positive), where=actual > 0)
    precision = np.divide(
        true_positive, predicted, out=np.zeros_like(true_positive), where=predicted > 0
    )
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )
    scale = 100.0
    return {
        "oa": float(true_positive.sum() / max(matrix.sum(), 1) * scale),
        "macc": float(recall.mean() * scale),
        "miou": float(iou.mean() * scale),
        "defect_miou": float(iou[DEFECT_INDICES].mean() * scale),
        "pit_stain_miou": float(iou[PIT_STAIN_INDICES].mean() * scale),
        "iou_per_class": iou * scale,
        "accuracy_per_class": recall * scale,
        "precision_per_class": precision * scale,
        "recall_per_class": recall * scale,
        "f1_per_class": f1 * scale,
        "gt_ratio_per_class": actual / max(actual.sum(), 1) * scale,
        "pred_ratio_per_class": predicted / max(predicted.sum(), 1) * scale,
        "confusion": matrix,
        "confusion_normalized": np.divide(
            matrix,
            actual[:, None],
            out=np.zeros_like(matrix, dtype=np.float64),
            where=actual[:, None] > 0,
        )
        * scale,
    }


def pointwise_ap(probabilities: np.ndarray, target: np.ndarray) -> dict:
    if not np.isfinite(probabilities).all():
        raise FloatingPointError("Non-finite probabilities reached AP calculation")
    values = []
    for class_index in range(len(CLASS_NAMES)):
        truth = (target == class_index).astype(np.uint8)
        if truth.min() == truth.max():
            values.append(float("nan"))
        else:
            values.append(
                average_precision_score(truth, probabilities[:, class_index]) * 100.0
            )
    ap = np.asarray(values, dtype=np.float64)

    def safe_mean(array: np.ndarray) -> float:
        return float(np.nanmean(array)) if np.any(np.isfinite(array)) else float("nan")

    return {
        "map": safe_mean(ap),
        "defect_map": safe_mean(ap[DEFECT_INDICES]),
        "pit_stain_map": safe_mean(ap[PIT_STAIN_INDICES]),
        "ap_per_class": ap,
    }


def complete_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    probabilities: np.ndarray | None = None,
) -> dict:
    result = confusion_metrics(confusion(prediction, target))
    if probabilities is not None:
        result.update(pointwise_ap(probabilities, target))
    return result


def serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: serializable(item) for key, item in value.items()}
    return value

