from __future__ import annotations

from typing import Iterable

import numpy as np


class StreamingAP:
    def __init__(self, classes: int, bins: int = 4096) -> None:
        self.classes = int(classes)
        self.bins = int(bins)
        self.positive = np.zeros((classes, bins), dtype=np.int64)
        self.negative = np.zeros((classes, bins), dtype=np.int64)

    def update(self, truth: np.ndarray, probabilities: np.ndarray) -> None:
        truth = np.asarray(truth, dtype=np.int64)
        probability = np.nan_to_num(np.asarray(probabilities, dtype=np.float32))
        bins = np.clip((probability * (self.bins - 1)).astype(np.int64), 0, self.bins - 1)
        for class_id in range(self.classes):
            positive = truth == class_id
            self.positive[class_id] += np.bincount(bins[positive, class_id], minlength=self.bins)
            self.negative[class_id] += np.bincount(bins[~positive, class_id], minlength=self.bins)

    def compute(self) -> np.ndarray:
        result = np.zeros(self.classes, dtype=np.float64)
        for class_id in range(self.classes):
            positive = self.positive[class_id, ::-1]
            negative = self.negative[class_id, ::-1]
            total = float(positive.sum())
            if total <= 0:
                continue
            tp = np.cumsum(positive, dtype=np.float64)
            fp = np.cumsum(negative, dtype=np.float64)
            recall = tp / total
            precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
            result[class_id] = np.sum(np.diff(np.r_[0.0, recall]) * precision) * 100.0
        return result


class MetricAccumulator:
    def __init__(self, class_names: Iterable[str]) -> None:
        self.class_names = tuple(class_names)
        classes = len(self.class_names)
        self.matrix = np.zeros((classes, classes), dtype=np.int64)
        self.ap = StreamingAP(classes)

    def update(self, truth: np.ndarray, probabilities: np.ndarray) -> None:
        truth = np.asarray(truth, dtype=np.int64)
        probabilities = np.asarray(probabilities, dtype=np.float32)
        valid = (truth >= 0) & (truth < len(self.class_names))
        truth = truth[valid]
        probabilities = probabilities[valid]
        prediction = probabilities.argmax(1)
        classes = len(self.class_names)
        self.matrix += np.bincount(
            truth * classes + prediction, minlength=classes * classes
        ).reshape(classes, classes)
        self.ap.update(truth, probabilities)

    def compute(self) -> dict:
        matrix = self.matrix
        tp = np.diag(matrix).astype(np.float64)
        actual = matrix.sum(1).astype(np.float64)
        predicted = matrix.sum(0).astype(np.float64)
        union = actual + predicted - tp
        iou = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0) * 100.0
        precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0) * 100.0
        recall = np.divide(tp, actual, out=np.zeros_like(tp), where=actual > 0) * 100.0
        f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) > 0)
        ap = self.ap.compute()
        defect_tp = matrix[1:, 1:].sum()
        defect_fn = matrix[1:, 0].sum()
        defect_fp = matrix[0, 1:].sum()
        union_precision = 100.0 * defect_tp / max(defect_tp + defect_fp, 1)
        union_recall = 100.0 * defect_tp / max(defect_tp + defect_fn, 1)
        union_f1 = 2 * union_precision * union_recall / max(union_precision + union_recall, 1e-12)
        return {
            "oa": float(100.0 * tp.sum() / max(matrix.sum(), 1)),
            "macc": float(recall.mean()),
            "miou": float(iou.mean()),
            "defect_miou": float(iou[1:].mean()),
            "map": float(ap.mean()),
            "defect_map": float(ap[1:].mean()),
            "macro_f1": float(f1.mean()),
            "union_defect_precision": float(union_precision),
            "union_defect_recall": float(union_recall),
            "union_defect_f1": float(union_f1),
            "iou_per_class": iou.tolist(),
            "ap_per_class": ap.tolist(),
            "precision_per_class": precision.tolist(),
            "recall_per_class": recall.tolist(),
            "f1_per_class": f1.tolist(),
            "gt_ratio_per_class": (actual / max(actual.sum(), 1.0) * 100.0).tolist(),
            "pred_ratio_per_class": (predicted / max(predicted.sum(), 1.0) * 100.0).tolist(),
            "confusion_matrix": matrix.tolist(),
        }
