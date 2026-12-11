from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score

from .constants import CLASSES, DEFECT_INDICES, PIT_STAIN_INDICES


def confusion(pred: np.ndarray, target: np.ndarray, num_classes: int = 6) -> np.ndarray:
    encoded = num_classes * target.astype(np.int64) + pred.astype(np.int64)
    return np.bincount(encoded, minlength=num_classes**2).reshape(num_classes, num_classes)


def confusion_metrics(hist: np.ndarray) -> dict:
    tp = np.diag(hist).astype(np.float64)
    actual = hist.sum(axis=1).astype(np.float64)
    predicted = hist.sum(axis=0).astype(np.float64)
    union = actual + predicted - tp
    ious = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0) * 100.0
    accs = np.divide(tp, actual, out=np.zeros_like(tp), where=actual > 0) * 100.0
    return {
        "oa": float(tp.sum() / max(hist.sum(), 1) * 100.0),
        "macc": float(np.mean(accs)),
        "miou": float(np.mean(ious)),
        "defect_miou": float(np.mean(ious[DEFECT_INDICES])),
        "pit_stain_miou": float(np.mean(ious[PIT_STAIN_INDICES])),
        "ious": ious,
        "accs": accs,
    }


def pointwise_ap(probabilities: np.ndarray, target: np.ndarray) -> dict:
    if probabilities.ndim != 2 or probabilities.shape[1] != len(CLASSES):
        raise ValueError(
            "probabilities must have shape [N, "
            f"{len(CLASSES)}], got {probabilities.shape}"
        )
    if not np.isfinite(probabilities).all():
        bad_rows, bad_classes = np.where(~np.isfinite(probabilities))
        first_row = int(bad_rows[0])
        first_class = int(bad_classes[0])
        raise FloatingPointError(
            "Non-finite probability passed to pointwise AP at "
            f"row={first_row}, class={first_class} "
            f"({CLASSES[first_class]}), value="
            f"{probabilities[first_row, first_class]!r}"
        )
    aps = []
    for class_index in range(len(CLASSES)):
        truth = (target == class_index).astype(np.uint8)
        if truth.min() == truth.max():
            aps.append(float("nan"))
        else:
            aps.append(
                average_precision_score(truth, probabilities[:, class_index]) * 100.0
            )
    aps_array = np.asarray(aps, dtype=np.float64)
    def safe_nanmean(values: np.ndarray) -> float:
        return float(np.nanmean(values)) if np.any(np.isfinite(values)) else float("nan")

    return {
        "map": safe_nanmean(aps_array),
        "defect_map": safe_nanmean(aps_array[DEFECT_INDICES]),
        "pit_stain_map": safe_nanmean(aps_array[PIT_STAIN_INDICES]),
        "aps": aps_array,
    }
