from __future__ import annotations

import csv
import importlib.util
import json
import math
import random
import sys
import time
import types
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from .data import CLASS_NAMES
from .model import semantic_mask_loss


COLORS = np.asarray(
    [
        [170, 170, 170],
        [230, 25, 75],
    ],
    dtype=np.uint8,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def move_batch(batch: List[Dict[str, object]], device: torch.device):
    moved = []
    for sample in batch:
        moved.append(
            {
                **sample,
                "points": sample["points"].to(device, non_blocking=True),
                "labels": sample["labels"].to(device, non_blocking=True),
            }
        )
    return moved


def update_confusion(
    confusion: np.ndarray,
    truth: np.ndarray,
    prediction: np.ndarray,
    classes: int = len(CLASS_NAMES),
) -> None:
    encoded = truth.astype(np.int64) * classes + prediction.astype(np.int64)
    confusion += np.bincount(encoded, minlength=classes * classes).reshape(
        classes, classes
    )


def metrics_from_confusion(confusion: np.ndarray) -> Dict[str, object]:
    confusion = confusion.astype(np.float64)
    true_count = confusion.sum(1)
    pred_count = confusion.sum(0)
    correct = np.diag(confusion)
    union = true_count + pred_count - correct
    iou = np.divide(correct, union, out=np.zeros_like(correct), where=union > 0)
    precision = np.divide(
        correct, pred_count, out=np.zeros_like(correct), where=pred_count > 0
    )
    recall = np.divide(
        correct, true_count, out=np.zeros_like(correct), where=true_count > 0
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(correct),
        where=(precision + recall) > 0,
    )
    total = confusion.sum()
    return {
        "oa": float(correct.sum() / total * 100.0) if total else 0.0,
        "macc": float(recall.mean() * 100.0),
        "miou": float(iou.mean() * 100.0),
        "background_iou": float(iou[0] * 100.0),
        "defect_iou": float(iou[1] * 100.0),
        "defect_miou": float(iou[1] * 100.0),
        "defect_precision": float(precision[1] * 100.0),
        "defect_recall": float(recall[1] * 100.0),
        "defect_f1": float(f1[1] * 100.0),
        "iou_per_class": (iou * 100.0).tolist(),
        "precision_per_class": (precision * 100.0).tolist(),
        "recall_per_class": (recall * 100.0).tolist(),
        "f1_per_class": (f1 * 100.0).tolist(),
        "gt_ratio_per_class": (
            true_count / max(true_count.sum(), 1.0) * 100.0
        ).tolist(),
        "pred_ratio_per_class": (
            pred_count / max(pred_count.sum(), 1.0) * 100.0
        ).tolist(),
        "confusion_matrix": confusion.astype(np.int64).tolist(),
    }


def calculate_ap(
    labels: np.ndarray, probabilities: np.ndarray
) -> Tuple[List[float], float, float]:
    ap = []
    for class_index in range(probabilities.shape[1]):
        truth = labels == class_index
        score = np.nan_to_num(
            probabilities[:, class_index].astype(np.float32),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        )
        ap.append(
            float(average_precision_score(truth, score) * 100.0)
            if truth.any()
            else 0.0
        )
    return ap, float(np.mean(ap)), float(ap[1])


@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
    precision: str,
    collect_ap: bool = True,
    output_dir: Optional[Path] = None,
    write_ply_files: bool = False,
    description: str = "Val complete raw point clouds",
) -> Dict[str, object]:
    model.eval()
    confusion = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    label_parts, probability_parts = [], []
    sample_rows = []
    losses = []
    start = time.perf_counter()
    total_samples = len(loader.dataset)
    for batch_index, batch in enumerate(loader, start=1):
        moved = move_batch(batch, device)
        amp_enabled = precision in {"bf16", "fp16"}
        amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        with torch.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
            outputs = model(moved)
            loss = semantic_mask_loss(outputs)
        losses.append(float(loss.detach().cpu()))
        for sample, logits, inverse in zip(batch, outputs["masks"], outputs["inverses"]):
            raw_logits = logits.transpose(0, 1)[inverse]
            probabilities = raw_logits.sigmoid().float().cpu().numpy()
            prediction = probabilities.argmax(1).astype(np.uint8)
            truth = sample["labels"].numpy().astype(np.uint8)
            update_confusion(confusion, truth, prediction)
            sample_confusion = np.zeros_like(confusion)
            update_confusion(sample_confusion, truth, prediction)
            sample_metrics = metrics_from_confusion(sample_confusion)
            sample_rows.append(
                {
                    "sample_id": sample["sample_id"],
                    "points": int(len(truth)),
                    "defect_points": int((truth == 1).sum()),
                    "oa": sample_metrics["oa"],
                    "macc": sample_metrics["macc"],
                    "miou": sample_metrics["miou"],
                    "background_iou": sample_metrics["background_iou"],
                    "defect_iou": sample_metrics["defect_iou"],
                    "defect_precision": sample_metrics["defect_precision"],
                    "defect_recall": sample_metrics["defect_recall"],
                    "defect_f1": sample_metrics["defect_f1"],
                }
            )
            if collect_ap:
                label_parts.append(truth)
                probability_parts.append(probabilities.astype(np.float16))
            if write_ply_files and output_dir is not None:
                write_prediction_ply(
                    output_dir / "ply" / f"{sample['sample_id']}.ply",
                    sample["raw_xyz"].numpy(),
                    truth,
                    prediction,
                    probabilities[:, 1],
                )
        print(
            f"\r{description}: {batch_index}/{total_samples} "
            f"({100.0 * batch_index / total_samples:5.1f}%)",
            end="",
            flush=True,
        )
    print()
    metrics = metrics_from_confusion(confusion)
    metrics["loss"] = float(np.mean(losses)) if losses else 0.0
    metrics["elapsed_seconds"] = time.perf_counter() - start
    if collect_ap:
        labels = np.concatenate(label_parts)
        probabilities = np.concatenate(probability_parts)
        ap, mean_ap, defect_ap = calculate_ap(labels, probabilities)
        metrics.update(
            {
                "ap_per_class": ap,
                "map": mean_ap,
                "defect_ap": defect_ap,
                "defect_map": defect_ap,
            }
        )
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "sample_metrics.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(sample_rows[0]))
            writer.writeheader()
            writer.writerows(sample_rows)
    return metrics


def print_metrics(prefix: str, metrics: Dict[str, object]) -> None:
    print(
        f"{prefix} loss {metrics['loss']:.4f} OA {metrics['oa']:.2f} "
        f"mAcc {metrics['macc']:.2f} mIoU {metrics['miou']:.2f} "
        f"background_IoU {metrics['background_iou']:.2f} "
        f"defect_IoU {metrics['defect_iou']:.2f} "
        f"defect_F1 {metrics['defect_f1']:.2f}"
    )
    if "map" in metrics:
        print(
            f"{prefix} mAP {metrics['map']:.2f} "
            f"defect_AP {metrics['defect_ap']:.2f}"
        )
    for key, label in [
        ("iou_per_class", "IoU"),
        ("ap_per_class", "AP"),
        ("precision_per_class", "Precision"),
        ("recall_per_class", "Recall"),
        ("f1_per_class", "F1"),
        ("gt_ratio_per_class", "GT ratio"),
        ("pred_ratio_per_class", "Pred ratio"),
    ]:
        if key in metrics:
            values = " ".join(f"{value:6.2f}" for value in metrics[key])
            print(f"{prefix} {label} per class: [{values}]")


def write_prediction_ply(
    path: Path,
    points: np.ndarray,
    truth: np.ndarray,
    prediction: np.ndarray,
    defect_probability: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    colors = COLORS[prediction]
    vertex = np.empty(
        len(points),
        dtype=[
            ("x", "f4"),
            ("y", "f4"),
            ("z", "f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
            ("gt_label", "u1"),
            ("pred_label", "u1"),
            ("correct", "u1"),
            ("defect_probability", "f4"),
        ],
    )
    for index, name in enumerate(("x", "y", "z")):
        vertex[name] = points[:, index]
    vertex["red"], vertex["green"], vertex["blue"] = colors.T
    vertex["gt_label"] = truth
    vertex["pred_label"] = prediction
    vertex["correct"] = (truth == prediction).astype(np.uint8)
    vertex["defect_probability"] = defect_probability.astype(np.float32)
    header = "\n".join(
        [
            "ply",
            "format binary_little_endian 1.0",
            f"element vertex {len(vertex)}",
            "property float x",
            "property float y",
            "property float z",
            "property uchar red",
            "property uchar green",
            "property uchar blue",
            "property uchar gt_label",
            "property uchar pred_label",
            "property uchar correct",
            "property float defect_probability",
            "end_header",
            "",
        ]
    ).encode("ascii")
    with path.open("wb") as handle:
        handle.write(header)
        handle.write(vertex.tobytes())


def save_metrics(metrics: Dict[str, object], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    rows = []
    for index, class_name in enumerate(CLASS_NAMES):
        rows.append(
            {
                "class": class_name,
                "iou": metrics["iou_per_class"][index],
                "ap": metrics.get(
                    "ap_per_class", [math.nan] * len(CLASS_NAMES)
                )[index],
                "precision": metrics["precision_per_class"][index],
                "recall": metrics["recall_per_class"][index],
                "f1": metrics["f1_per_class"][index],
                "gt_ratio": metrics["gt_ratio_per_class"][index],
                "pred_ratio": metrics["pred_ratio_per_class"][index],
            }
        )
    with (output_dir / "per_class_metrics.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_plots(metrics, output_dir)


def save_plots(metrics: Dict[str, object], output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    confusion = np.asarray(metrics["confusion_matrix"], dtype=np.float64)
    normalized = confusion / np.maximum(confusion.sum(1, keepdims=True), 1)
    figure, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    class_count = len(CLASS_NAMES)
    axis.set_xticks(range(class_count), CLASS_NAMES, rotation=35, ha="right")
    axis.set_yticks(range(class_count), CLASS_NAMES)
    axis.set_xlabel("Prediction")
    axis.set_ylabel("Ground truth")
    axis.set_title("Normalized confusion matrix")
    for row in range(class_count):
        for column in range(class_count):
            axis.text(
                column,
                row,
                f"{normalized[row, column] * 100:.1f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if normalized[row, column] > 0.5 else "black",
            )
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(output_dir / "confusion_matrix.png", dpi=180)
    plt.close(figure)

    series = [("IoU", metrics["iou_per_class"])]
    if "ap_per_class" in metrics:
        series.append(("AP", metrics["ap_per_class"]))
    x = np.arange(class_count)
    width = 0.8 / len(series)
    figure, axis = plt.subplots(figsize=(10, 5))
    for index, (name, values) in enumerate(series):
        axis.bar(x + (index - (len(series) - 1) / 2) * width, values, width, label=name)
    axis.set_xticks(x, CLASS_NAMES)
    axis.set_ylim(0, 100)
    axis.set_ylabel("Percent")
    axis.set_title("Per-class semantic metrics")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "per_class_metrics.png", dpi=180)
    plt.close(figure)


def save_training_curves(history_path: Path, output_path: Path) -> None:
    if not history_path.is_file():
        return
    rows = [
        json.loads(line)
        for line in history_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in rows]
    losses = [row["train_loss"] for row in rows]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, losses, color="#4c78a8")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Train loss")
    axes[0].grid(alpha=0.25)
    metric_rows = [row for row in rows if row.get("metrics")]
    if metric_rows:
        metric_epochs = [row["epoch"] for row in metric_rows]
        for key, label, color in [
            ("miou", "mIoU", "#4c78a8"),
            ("defect_miou", "Defect mIoU", "#f58518"),
            ("map", "mAP", "#54a24b"),
        ]:
            axes[1].plot(
                metric_epochs,
                [row["metrics"][key] for row in metric_rows],
                label=label,
                color=color,
            )
        axes[1].legend()
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation metric (%)")
    axes[1].set_ylim(0, 100)
    axes[1].grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def load_pretrained_backbone(model, checkpoint_path: Path) -> Dict[str, object]:
    if not checkpoint_path.is_file():
        return {"loaded": 0, "available": False, "path": str(checkpoint_path)}
    # The official MMEngine checkpoint serializes training-history objects in
    # addition to the state_dict.  Only this inert container is required to
    # read the trusted official file; the training code does not depend on
    # MMEngine itself.
    if "mmengine" not in sys.modules and importlib.util.find_spec("mmengine") is None:
        mmengine_module = types.ModuleType("mmengine")
        logging_module = types.ModuleType("mmengine.logging")
        history_module = types.ModuleType("mmengine.logging.history_buffer")

        class HistoryBuffer:
            @staticmethod
            def min(values):
                return np.min(values)

            @staticmethod
            def max(values):
                return np.max(values)

            @staticmethod
            def current(values):
                return values[-1]

            @staticmethod
            def mean(values):
                return np.mean(values)

        HistoryBuffer.__module__ = "mmengine.logging.history_buffer"
        history_module.HistoryBuffer = HistoryBuffer
        logging_module.history_buffer = history_module
        mmengine_module.logging = logging_module
        sys.modules.setdefault("mmengine", mmengine_module)
        sys.modules.setdefault("mmengine.logging", logging_module)
        sys.modules.setdefault("mmengine.logging.history_buffer", history_module)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    source = checkpoint.get("state_dict", checkpoint.get("model", checkpoint))
    target = model.state_dict()
    normalized_source = {}
    for raw_key, value in source.items():
        key = raw_key
        for prefix in ("module.", "model."):
            if key.startswith(prefix):
                key = key[len(prefix) :]
        normalized_source[key] = value
    # The released checkpoint has the post-fix SpConv HWIO layout.  Current
    # SpConv training parameters use ODHWI.  Detect this from a convolution
    # whose input/output channel counts differ, then invert the official fix
    # for every 5-D sparse-convolution kernel.
    inverse_spconv_layout = any(
        key in target
        and value.ndim == 5
        and tuple(value.shape) != tuple(target[key].shape)
        and tuple(value.permute(4, 0, 1, 2, 3).shape) == tuple(target[key].shape)
        for key, value in normalized_source.items()
        if key.startswith("unet.")
    )
    loaded = {}
    skipped = []
    permuted = 0
    for key, value in normalized_source.items():
        if not (key.startswith("unet.") or key.startswith("output_layer.")):
            continue
        if inverse_spconv_layout and key.startswith("unet.") and value.ndim == 5:
            value = value.permute(4, 0, 1, 2, 3).contiguous()
            permuted += 1
        if key in target and target[key].shape == value.shape:
            loaded[key] = value
        else:
            skipped.append(key)
    result = model.load_state_dict(loaded, strict=False)
    return {
        "loaded": len(loaded),
        "available": True,
        "path": str(checkpoint_path),
        "skipped": len(skipped),
        "spconv_kernels_permuted": permuted,
        "missing_after_partial_load": len(result.missing_keys),
    }

