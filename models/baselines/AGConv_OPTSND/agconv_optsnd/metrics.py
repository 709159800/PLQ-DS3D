import numpy as np
from sklearn.metrics import average_precision_score


def confusion_matrix(truth, prediction, num_classes=6):
    truth = np.asarray(truth, dtype=np.int64)
    prediction = np.asarray(prediction, dtype=np.int64)
    valid = (truth >= 0) & (truth < num_classes)
    encoded = truth[valid] * num_classes + prediction[valid]
    return np.bincount(encoded, minlength=num_classes * num_classes).reshape(num_classes, num_classes)


def metrics_from_arrays(truth, probabilities, class_names):
    truth = np.asarray(truth, dtype=np.int64)
    probabilities = np.nan_to_num(np.asarray(probabilities, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    prediction = probabilities.argmax(axis=1)
    matrix = confusion_matrix(truth, prediction, len(class_names))
    tp = np.diag(matrix).astype(np.float64)
    support = matrix.sum(axis=1).astype(np.float64)
    predicted = matrix.sum(axis=0).astype(np.float64)
    iou = 100.0 * tp / np.maximum(support + predicted - tp, 1.0)
    acc = 100.0 * tp / np.maximum(support, 1.0)
    ap = np.zeros(len(class_names), dtype=np.float64)
    for index in range(len(class_names)):
        target = (truth == index).astype(np.uint8)
        ap[index] = 100.0 * average_precision_score(target, probabilities[:, index]) if target.any() else 0.0
    return {
        "oa": float(100.0 * tp.sum() / max(matrix.sum(), 1)),
        "macc": float(acc.mean()),
        "miou": float(iou.mean()),
        "defect_miou": float(iou[1:].mean()),
        "pit_stain_miou": float(iou[[2, 3]].mean()),
        "map": float(ap.mean()),
        "defect_map": float(ap[1:].mean()),
        "pit_stain_map": float(ap[[2, 3]].mean()),
        "iou_per_class": iou,
        "acc_per_class": acc,
        "ap_per_class": ap,
        "confusion": matrix,
        "class_names": list(class_names),
    }


def serializable(metrics):
    output = {}
    for key, value in metrics.items():
        output[key] = value.tolist() if isinstance(value, np.ndarray) else value
    return output
