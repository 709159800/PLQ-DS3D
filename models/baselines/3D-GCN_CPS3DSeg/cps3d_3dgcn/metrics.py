from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score


def confusion(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    encoded = 2 * target.astype(np.int64) + prediction.astype(np.int64)
    return np.bincount(encoded, minlength=4).reshape(2, 2)


def confusion_metrics(hist: np.ndarray) -> dict:
    tp = np.diag(hist).astype(np.float64)
    actual = hist.sum(1).astype(np.float64)
    predicted = hist.sum(0).astype(np.float64)
    union = actual + predicted - tp
    ious = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0) * 100
    accs = np.divide(tp, actual, out=np.zeros_like(tp), where=actual > 0) * 100
    precision = float(tp[1] / predicted[1] * 100 if predicted[1] else 0)
    recall = float(tp[1] / actual[1] * 100 if actual[1] else 0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    return {
        "oa": float(tp.sum() / max(hist.sum(), 1) * 100),
        "macc": float(accs.mean()),
        "miou": float(ious.mean()),
        "iou_background": float(ious[0]),
        "iou_defect": float(ious[1]),
        "acc_background": float(accs[0]),
        "acc_defect": float(accs[1]),
        "precision_defect": precision,
        "recall_defect": recall,
        "f1_defect": f1,
        "ious": ious,
        "accs": accs,
    }


def average_precisions(probabilities: np.ndarray, target: np.ndarray) -> np.ndarray:
    result = []
    for index in range(2):
        truth = (target == index).astype(np.uint8)
        if truth.min() == truth.max():
            result.append(float("nan"))
        else:
            result.append(
                average_precision_score(truth, probabilities[:, index]) * 100
            )
    return np.asarray(result, dtype=np.float64)
