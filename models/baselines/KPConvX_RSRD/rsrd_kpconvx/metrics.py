from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score


def confusion(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    encoded = 2 * target.astype(np.int64) + pred.astype(np.int64)
    return np.bincount(encoded, minlength=4).reshape(2, 2)


def confusion_metrics(hist: np.ndarray) -> dict:
    tp = np.diag(hist).astype(np.float64)
    actual = hist.sum(axis=1).astype(np.float64)
    predicted = hist.sum(axis=0).astype(np.float64)
    union = actual + predicted - tp
    iou = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0) * 100.0
    accuracy = np.divide(
        tp, actual, out=np.zeros_like(tp), where=actual > 0
    ) * 100.0
    precision_defect = float(
        tp[1] / predicted[1] * 100.0 if predicted[1] > 0 else 0.0
    )
    recall_defect = float(
        tp[1] / actual[1] * 100.0 if actual[1] > 0 else 0.0
    )
    f1_defect = (
        2.0
        * precision_defect
        * recall_defect
        / (precision_defect + recall_defect)
        if precision_defect + recall_defect > 0
        else 0.0
    )
    return {
        "oa": float(tp.sum() / max(hist.sum(), 1) * 100.0),
        "macc": float(np.mean(accuracy)),
        "miou": float(np.mean(iou)),
        "iou_background": float(iou[0]),
        "iou_defect": float(iou[1]),
        "acc_background": float(accuracy[0]),
        "acc_defect": float(accuracy[1]),
        "precision_defect": precision_defect,
        "recall_defect": recall_defect,
        "f1_defect": f1_defect,
        "ious": iou,
        "accs": accuracy,
    }


def defect_ap(probability: np.ndarray, target: np.ndarray) -> float:
    if target.min() == target.max():
        return float("nan")
    return float(
        average_precision_score(
            (target == 1).astype(np.uint8), probability.astype(np.float64)
        )
        * 100.0
    )
