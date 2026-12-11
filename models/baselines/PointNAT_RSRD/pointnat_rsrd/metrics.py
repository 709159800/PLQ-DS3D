from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score


def confusion(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    valid = (target >= 0) & (target < 2)
    encoded = target[valid].astype(np.int64) * 2 + prediction[valid].astype(np.int64)
    return np.bincount(encoded, minlength=4).reshape(2, 2)


def confusion_metrics(matrix: np.ndarray) -> dict:
    matrix = matrix.astype(np.float64)
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    true_positive = np.diag(matrix)
    union = support + predicted - true_positive
    iou = np.divide(
        true_positive, union, out=np.full(2, np.nan), where=union > 0
    )
    accuracy = np.divide(
        true_positive, support, out=np.full(2, np.nan), where=support > 0
    )
    precision = np.divide(
        true_positive, predicted, out=np.zeros(2), where=predicted > 0
    )
    recall = accuracy.copy()
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(2),
        where=(precision + recall) > 0,
    )
    total = matrix.sum()
    normalized = np.divide(
        matrix,
        support[:, None],
        out=np.zeros_like(matrix),
        where=support[:, None] > 0,
    ) * 100.0
    return {
        "confusion": matrix.astype(np.int64),
        "confusion_normalized": normalized,
        "oa": float(true_positive.sum() / max(total, 1) * 100.0),
        "macc": float(np.nanmean(accuracy) * 100.0),
        "miou": float(np.nanmean(iou) * 100.0),
        "background_iou": float(iou[0] * 100.0),
        "defect_iou": float(iou[1] * 100.0),
        "iou_per_class": iou * 100.0,
        "accuracy_per_class": accuracy * 100.0,
        "precision_per_class": precision * 100.0,
        "recall_per_class": recall * 100.0,
        "f1_per_class": f1 * 100.0,
        "defect_precision": float(precision[1] * 100.0),
        "defect_recall": float(recall[1] * 100.0),
        "defect_f1": float(f1[1] * 100.0),
        "gt_ratio_per_class": support / max(total, 1) * 100.0,
        "pred_ratio_per_class": predicted / max(total, 1) * 100.0,
    }


def pointwise_ap(target: np.ndarray, probabilities: np.ndarray) -> dict:
    ap = np.full(2, np.nan, dtype=np.float64)
    for class_index in range(2):
        binary = (target == class_index).astype(np.uint8)
        if binary.min() == binary.max():
            continue
        scores = np.nan_to_num(
            probabilities[:, class_index], nan=0.0, posinf=1.0, neginf=0.0
        )
        ap[class_index] = average_precision_score(binary, scores) * 100.0
    return {
        "map": float(np.nanmean(ap)) if np.any(np.isfinite(ap)) else float("nan"),
        "background_ap": float(ap[0]),
        "defect_ap": float(ap[1]),
        "ap_per_class": ap,
    }


def complete_metrics(
    prediction: np.ndarray, target: np.ndarray, probabilities: np.ndarray
) -> dict:
    result = confusion_metrics(confusion(prediction, target))
    result.update(pointwise_ap(target, probabilities))
    return result


def serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: serializable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [serializable(item) for item in value]
    return value
