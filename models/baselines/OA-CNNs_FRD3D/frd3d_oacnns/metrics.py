from __future__ import annotations

import numpy as np

from .constants import DEFECT_INDICES, NUM_CLASSES


def confusion(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    encoded = NUM_CLASSES * target.astype(np.int64) + prediction.astype(np.int64)
    return np.bincount(encoded, minlength=NUM_CLASSES**2).reshape(NUM_CLASSES, NUM_CLASSES)


def confusion_metrics(hist: np.ndarray) -> dict:
    tp = np.diag(hist).astype(np.float64)
    actual = hist.sum(axis=1).astype(np.float64)
    predicted = hist.sum(axis=0).astype(np.float64)
    union = actual + predicted - tp
    iou = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0) * 100.0
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0) * 100.0
    recall = np.divide(tp, actual, out=np.zeros_like(tp), where=actual > 0) * 100.0
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) > 0)
    return {
        "oa": float(tp.sum() / max(hist.sum(), 1) * 100.0),
        "macc": float(np.mean(recall)),
        "miou": float(np.mean(iou)),
        "defect_miou": float(np.mean(iou[DEFECT_INDICES])),
        "macro_f1": float(np.mean(f1)),
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
