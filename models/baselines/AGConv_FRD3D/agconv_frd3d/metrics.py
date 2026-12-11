from __future__ import annotations

import numpy as np


DEFECT_INDICES = np.asarray([1, 2, 3, 4], dtype=np.int64)


class StreamingAP:
    def __init__(self, classes: int = 5, bins: int = 4096):
        self.classes = classes
        self.bins = bins
        self.positive = np.zeros((classes, bins), dtype=np.int64)
        self.negative = np.zeros((classes, bins), dtype=np.int64)

    def update(self, probabilities: np.ndarray, targets: np.ndarray):
        probabilities = np.nan_to_num(
            np.asarray(probabilities, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0
        )
        targets = np.asarray(targets, dtype=np.int64)
        indices = np.minimum(
            (probabilities * (self.bins - 1)).astype(np.int64), self.bins - 1
        )
        for class_id in range(self.classes):
            positive = targets == class_id
            self.positive[class_id] += np.bincount(
                indices[positive, class_id], minlength=self.bins
            )
            self.negative[class_id] += np.bincount(
                indices[~positive, class_id], minlength=self.bins
            )

    def compute(self) -> np.ndarray:
        result = np.zeros(self.classes, dtype=np.float64)
        for class_id in range(self.classes):
            positives = self.positive[class_id, ::-1]
            negatives = self.negative[class_id, ::-1]
            tp = np.cumsum(positives, dtype=np.float64)
            fp = np.cumsum(negatives, dtype=np.float64)
            total = float(positives.sum())
            if total <= 0:
                continue
            recall = tp / total
            precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
            delta = np.diff(np.concatenate(([0.0], recall)))
            result[class_id] = np.sum(delta * precision) * 100.0
        return result


class MetricAccumulator:
    def __init__(self, class_names, ap_bins: int = 4096):
        self.class_names = list(class_names)
        self.classes = len(self.class_names)
        self.confusion = np.zeros((self.classes, self.classes), dtype=np.int64)
        self.ap = StreamingAP(self.classes, ap_bins)

    def update(self, truth: np.ndarray, probabilities: np.ndarray):
        truth = np.asarray(truth, dtype=np.int64)
        probabilities = np.nan_to_num(
            np.asarray(probabilities, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0
        )
        prediction = probabilities.argmax(axis=1)
        valid = (truth >= 0) & (truth < self.classes)
        encoded = truth[valid] * self.classes + prediction[valid]
        self.confusion += np.bincount(
            encoded, minlength=self.classes * self.classes
        ).reshape(self.classes, self.classes)
        self.ap.update(probabilities[valid], truth[valid])

    def compute(self):
        matrix = self.confusion
        tp = np.diag(matrix).astype(np.float64)
        support = matrix.sum(axis=1).astype(np.float64)
        predicted = matrix.sum(axis=0).astype(np.float64)
        union = support + predicted - tp
        iou = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0) * 100.0
        precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0) * 100.0
        recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0) * 100.0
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
        defect_f1 = (
            2.0 * defect_precision * defect_recall / max(defect_precision + defect_recall, 1e-12)
        )
        return {
            "oa": float(100.0 * tp.sum() / max(matrix.sum(), 1)),
            "macc": float(recall.mean()),
            "miou": float(iou.mean()),
            "defect_miou": float(iou[DEFECT_INDICES].mean()),
            "map": float(ap.mean()),
            "defect_map": float(ap[DEFECT_INDICES].mean()),
            "macro_f1": float(f1.mean()),
            "defect_precision": float(defect_precision),
            "defect_recall": float(defect_recall),
            "defect_f1": float(defect_f1),
            "iou_per_class": iou,
            "precision_per_class": precision,
            "recall_per_class": recall,
            "f1_per_class": f1,
            "ap_per_class": ap,
            "confusion": matrix.copy(),
            "class_names": list(self.class_names),
        }


def confusion_matrix(truth, prediction, num_classes=5):
    truth = np.asarray(truth, dtype=np.int64)
    prediction = np.asarray(prediction, dtype=np.int64)
    valid = (truth >= 0) & (truth < num_classes)
    encoded = truth[valid] * num_classes + prediction[valid]
    return np.bincount(encoded, minlength=num_classes * num_classes).reshape(num_classes, num_classes)


def metrics_from_arrays(truth, probabilities, class_names):
    accumulator = MetricAccumulator(class_names)
    accumulator.update(truth, probabilities)
    return accumulator.compute()


def serializable(value):
    if isinstance(value, dict):
        return {key: serializable(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value

