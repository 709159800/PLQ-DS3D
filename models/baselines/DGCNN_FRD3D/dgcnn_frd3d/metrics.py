from __future__ import annotations

import numpy as np

from .constants import DEFECT_INDICES, NUM_CLASSES


def confusion(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    encoded = target.astype(np.int64) * NUM_CLASSES + prediction.astype(np.int64)
    return np.bincount(encoded, minlength=NUM_CLASSES**2).reshape(NUM_CLASSES, NUM_CLASSES)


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
    return {
        "oa": float(true_positive.sum() / max(matrix.sum(), 1) * 100.0),
        "macc": float(recall.mean() * 100.0),
        "miou": float(iou.mean() * 100.0),
        "defect_miou": float(iou[DEFECT_INDICES].mean() * 100.0),
        "macro_f1": float(f1.mean() * 100.0),
        "iou_per_class": iou * 100.0,
        "accuracy_per_class": recall * 100.0,
        "precision_per_class": precision * 100.0,
        "recall_per_class": recall * 100.0,
        "f1_per_class": f1 * 100.0,
        "gt_ratio_per_class": actual / max(actual.sum(), 1) * 100.0,
        "pred_ratio_per_class": predicted / max(predicted.sum(), 1) * 100.0,
        "confusion": matrix,
        "confusion_normalized": np.divide(
            matrix,
            actual[:, None],
            out=np.zeros_like(matrix, dtype=np.float64),
            where=actual[:, None] > 0,
        ) * 100.0,
    }


class StreamingAP:
    """Bounded-memory point AP matching the other FRD3D experiments."""

    def __init__(self, bins: int = 4096):
        self.bins = int(bins)
        self.positive = np.zeros((NUM_CLASSES, bins), dtype=np.int64)
        self.negative = np.zeros((NUM_CLASSES, bins), dtype=np.int64)

    def update(self, probabilities: np.ndarray, target: np.ndarray) -> None:
        if not np.isfinite(probabilities).all():
            raise FloatingPointError("Non-finite probabilities reached AP calculation")
        bin_index = np.minimum(
            (probabilities * (self.bins - 1)).astype(np.int64), self.bins - 1
        )
        for class_index in range(NUM_CLASSES):
            positive = target == class_index
            self.positive[class_index] += np.bincount(
                bin_index[positive, class_index], minlength=self.bins
            )
            self.negative[class_index] += np.bincount(
                bin_index[~positive, class_index], minlength=self.bins
            )

    def merge(self, other: "StreamingAP") -> None:
        self.positive += other.positive
        self.negative += other.negative

    def compute(self) -> dict:
        values = np.zeros(NUM_CLASSES, dtype=np.float64)
        for class_index in range(NUM_CLASSES):
            positive = self.positive[class_index, ::-1]
            negative = self.negative[class_index, ::-1]
            true_positive = np.cumsum(positive, dtype=np.float64)
            false_positive = np.cumsum(negative, dtype=np.float64)
            total = max(float(positive.sum()), 1.0)
            recall = true_positive / total
            precision = np.divide(
                true_positive,
                true_positive + false_positive,
                out=np.zeros_like(true_positive),
                where=(true_positive + false_positive) > 0,
            )
            delta = np.diff(np.concatenate(([0.0], recall)))
            values[class_index] = float(np.sum(delta * precision) * 100.0)
        return {
            "map": float(values.mean()),
            "defect_map": float(values[DEFECT_INDICES].mean()),
            "ap_per_class": values,
            "ap_bins": self.bins,
        }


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

