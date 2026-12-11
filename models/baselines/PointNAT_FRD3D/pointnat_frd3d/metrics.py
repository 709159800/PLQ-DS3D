from __future__ import annotations

import numpy as np

from .constants import CLASS_NAMES, DEFECT_INDICES


def confusion(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    size = len(CLASS_NAMES)
    encoded = size * target.astype(np.int64) + prediction.astype(np.int64)
    return np.bincount(encoded, minlength=size * size).reshape(size, size)


def confusion_metrics(matrix: np.ndarray) -> dict:
    tp = np.diag(matrix).astype(np.float64)
    actual = matrix.sum(axis=1).astype(np.float64)
    predicted = matrix.sum(axis=0).astype(np.float64)
    union = actual + predicted - tp
    iou = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0)
    recall = np.divide(tp, actual, out=np.zeros_like(tp), where=actual > 0)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) > 0)
    return {
        "oa": float(tp.sum() / max(matrix.sum(), 1) * 100),
        "macc": float(recall.mean() * 100),
        "miou": float(iou.mean() * 100),
        "defect_miou": float(iou[DEFECT_INDICES].mean() * 100),
        "iou_per_class": iou * 100,
        "precision_per_class": precision * 100,
        "recall_per_class": recall * 100,
        "f1_per_class": f1 * 100,
        "gt_ratio_per_class": actual / max(actual.sum(), 1) * 100,
        "pred_ratio_per_class": predicted / max(predicted.sum(), 1) * 100,
    }

