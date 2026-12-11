from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score

from .constants import NUM_CLASSES


def confusion(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    encoded = NUM_CLASSES * target.astype(np.int64) + prediction.astype(np.int64)
    return np.bincount(
        encoded, minlength=NUM_CLASSES * NUM_CLASSES
    ).reshape(NUM_CLASSES, NUM_CLASSES)


def confusion_metrics(matrix: np.ndarray) -> dict:
    true_positive = np.diag(matrix).astype(np.float64)
    actual = matrix.sum(axis=1).astype(np.float64)
    predicted = matrix.sum(axis=0).astype(np.float64)
    union = actual + predicted - true_positive
    iou = np.divide(true_positive, union, out=np.zeros(2), where=union > 0)
    recall = np.divide(true_positive, actual, out=np.zeros(2), where=actual > 0)
    precision = np.divide(
        true_positive, predicted, out=np.zeros(2), where=predicted > 0
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(2),
        where=(precision + recall) > 0,
    )
    scale = 100.0
    return {
        "oa": float(true_positive.sum() / max(matrix.sum(), 1) * scale),
        "macc": float(recall.mean() * scale),
        "miou": float(iou.mean() * scale),
        "background_iou": float(iou[0] * scale),
        "defect_iou": float(iou[1] * scale),
        "iou_per_class": iou * scale,
        "accuracy_per_class": recall * scale,
        "precision_per_class": precision * scale,
        "recall_per_class": recall * scale,
        "f1_per_class": f1 * scale,
        "defect_precision": float(precision[1] * scale),
        "defect_recall": float(recall[1] * scale),
        "defect_f1": float(f1[1] * scale),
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


def complete_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    probabilities: np.ndarray | None = None,
) -> dict:
    result = confusion_metrics(confusion(prediction, target))
    if probabilities is not None:
        if not np.isfinite(probabilities).all():
            raise FloatingPointError("Non-finite probabilities reached AP calculation")
        ap = []
        for index in range(NUM_CLASSES):
            truth = (target == index).astype(np.uint8)
            ap.append(
                float("nan")
                if truth.min() == truth.max()
                else average_precision_score(truth, probabilities[:, index]) * 100.0
            )
        ap = np.asarray(ap, dtype=np.float64)
        result.update(
            {
                "ap_per_class": ap,
                "map": float(np.nanmean(ap)),
                "background_ap": float(ap[0]),
                "defect_ap": float(ap[1]),
            }
        )
    return result


def serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: serializable(item) for key, item in value.items()}
    return value
