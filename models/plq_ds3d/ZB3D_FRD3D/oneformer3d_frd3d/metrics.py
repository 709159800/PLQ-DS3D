from __future__ import annotations

from typing import Dict, Iterable

import numpy as np


class StreamingAP:
    """Memory-bounded AP approximation over complete raw point clouds."""

    def __init__(self, classes: int, bins: int = 4096) -> None:
        self.classes = int(classes)
        self.bins = int(bins)
        self.positive = np.zeros((self.classes, self.bins), dtype=np.int64)
        self.negative = np.zeros((self.classes, self.bins), dtype=np.int64)

    def update(self, truth: np.ndarray, probabilities: np.ndarray) -> None:
        truth = np.asarray(truth, dtype=np.int64)
        probabilities = np.nan_to_num(
            np.asarray(probabilities, dtype=np.float32),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        )
        bins = np.clip(
            (probabilities * (self.bins - 1)).astype(np.int64),
            0,
            self.bins - 1,
        )
        for class_id in range(self.classes):
            positive = truth == class_id
            self.positive[class_id] += np.bincount(
                bins[positive, class_id], minlength=self.bins
            )
            self.negative[class_id] += np.bincount(
                bins[~positive, class_id], minlength=self.bins
            )

    def compute(self) -> np.ndarray:
        result = np.zeros(self.classes, dtype=np.float64)
        for class_id in range(self.classes):
            positive = self.positive[class_id, ::-1]
            negative = self.negative[class_id, ::-1]
            total_positive = float(positive.sum())
            if total_positive <= 0:
                continue
            tp = np.cumsum(positive, dtype=np.float64)
            fp = np.cumsum(negative, dtype=np.float64)
            recall = tp / total_positive
            precision = np.divide(
                tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0
            )
            delta_recall = np.diff(np.concatenate(([0.0], recall)))
            result[class_id] = float(np.sum(delta_recall * precision) * 100.0)
        return result


class MetricAccumulator:
    def __init__(self, class_names: Iterable[str], ap_bins: int = 4096) -> None:
        self.class_names = list(class_names)
        self.classes = len(self.class_names)
        self.confusion = np.zeros((self.classes, self.classes), dtype=np.int64)
        self.ap = StreamingAP(self.classes, ap_bins)

    def update(self, truth: np.ndarray, probabilities: np.ndarray) -> None:
        truth = np.asarray(truth, dtype=np.int64)
        probabilities = np.nan_to_num(
            np.asarray(probabilities, dtype=np.float32),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        )
        valid = (truth >= 0) & (truth < self.classes)
        truth = truth[valid]
        probabilities = probabilities[valid]
        prediction = probabilities.argmax(1)
        encoded = truth * self.classes + prediction
        self.confusion += np.bincount(
            encoded, minlength=self.classes * self.classes
        ).reshape(self.classes, self.classes)
        self.ap.update(truth, probabilities)

    def compute(self) -> Dict[str, object]:
        matrix = self.confusion
        tp = np.diag(matrix).astype(np.float64)
        support = matrix.sum(1).astype(np.float64)
        predicted = matrix.sum(0).astype(np.float64)
        union = support + predicted - tp
        iou = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0) * 100.0
        precision = np.divide(
            tp, predicted, out=np.zeros_like(tp), where=predicted > 0
        ) * 100.0
        recall = np.divide(
            tp, support, out=np.zeros_like(tp), where=support > 0
        ) * 100.0
        f1 = np.divide(
            2.0 * precision * recall,
            precision + recall,
            out=np.zeros_like(tp),
            where=(precision + recall) > 0,
        )
        ap = self.ap.compute()
        defect_tp = matrix[1:, 1:].sum()
        defect_fn = matrix[1:, 0].sum()
        defect_fp = matrix[0, 1:].sum()
        defect_precision = 100.0 * defect_tp / max(defect_tp + defect_fp, 1)
        defect_recall = 100.0 * defect_tp / max(defect_tp + defect_fn, 1)
        defect_f1 = 2.0 * defect_precision * defect_recall / max(
            defect_precision + defect_recall, 1e-12
        )
        return {
            "oa": float(100.0 * tp.sum() / max(matrix.sum(), 1)),
            "macc": float(recall.mean()),
            "miou": float(iou.mean()),
            "defect_miou": float(iou[1:].mean()),
            "map": float(ap.mean()),
            "defect_map": float(ap[1:].mean()),
            "macro_f1": float(f1.mean()),
            "defect_precision": float(defect_precision),
            "defect_recall": float(defect_recall),
            "defect_f1": float(defect_f1),
            "iou_per_class": iou.tolist(),
            "precision_per_class": precision.tolist(),
            "recall_per_class": recall.tolist(),
            "f1_per_class": f1.tolist(),
            "ap_per_class": ap.tolist(),
            "gt_ratio_per_class": (
                support / max(support.sum(), 1.0) * 100.0
            ).tolist(),
            "pred_ratio_per_class": (
                predicted / max(predicted.sum(), 1.0) * 100.0
            ).tolist(),
            "confusion_matrix": matrix.tolist(),
        }


def serializable(value):
    if isinstance(value, dict):
        return {key: serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [serializable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value

