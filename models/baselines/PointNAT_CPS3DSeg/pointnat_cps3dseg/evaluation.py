from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from .constants import CLASS_NAMES, COLORS, NUM_CLASSES
from .data import (
    deterministic_tiles,
    load_points,
    normalize_xyz,
    prepare_eval_tile,
)
from .metrics import complete_metrics, confusion, confusion_metrics, serializable


def write_binary_ply(
    path: Path,
    xyz: np.ndarray,
    rgb: np.ndarray,
    scalar_label: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
            ("scalar_label", "<f4"),
        ]
    )
    vertices = np.empty(len(xyz), dtype=dtype)
    for column, name in enumerate(("x", "y", "z")):
        vertices[name] = xyz[:, column]
    vertices["red"], vertices["green"], vertices["blue"] = np.asarray(
        rgb, dtype=np.uint8
    ).T
    vertices["scalar_label"] = scalar_label.astype(np.float32)
    header = "\n".join(
        [
            "ply",
            "format binary_little_endian 1.0",
            f"element vertex {len(xyz)}",
            "property float x",
            "property float y",
            "property float z",
            "property uchar red",
            "property uchar green",
            "property uchar blue",
            "property float scalar_label",
            "end_header",
            "",
        ]
    )
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        vertices.tofile(stream)


@torch.inference_mode()
def predict_complete_cloud(
    model,
    sample_path: Path,
    device: torch.device,
    point_count: int = 24_000,
    overlap: float = 0.5,
    tile_batch_size: int = 8,
) -> dict:
    xyz, target = load_points(sample_path)
    normalized = normalize_xyz(xyz)
    tiles = deterministic_tiles(normalized, point_count=point_count, overlap=overlap)
    logit_sum = torch.zeros((len(xyz), NUM_CLASSES), device=device)
    logit_count = torch.zeros((len(xyz), 1), device=device)

    model.eval()
    for start in range(0, len(tiles), tile_batch_size):
        current = tiles[start : start + tile_batch_size]
        prepared = [
            prepare_eval_tile(normalized, tile, point_count=point_count)
            for tile in current
        ]
        positions = torch.stack([item[0] for item in prepared]).to(
            device, non_blocking=True
        )
        features = torch.stack([item[1] for item in prepared]).to(
            device, non_blocking=True
        )
        batch_logits = model(positions, features).float()
        if not torch.isfinite(batch_logits).all():
            raise FloatingPointError(f"Non-finite logits while evaluating {sample_path}")
        for batch_index, (_, _, raw_indices, valid_count) in enumerate(prepared):
            logits = batch_logits[
                batch_index, :, :valid_count
            ].transpose(0, 1).contiguous()
            raw_index = torch.from_numpy(
                raw_indices.astype(np.int64, copy=False)
            ).to(device)
            logit_sum.index_add_(0, raw_index, logits)
            logit_count.index_add_(
                0, raw_index, torch.ones((valid_count, 1), device=device)
            )

    if torch.any(logit_count == 0):
        missing = int((logit_count == 0).sum().item())
        raise RuntimeError(f"Incomplete raw-point coverage for {sample_path}: {missing}")
    probabilities = torch.softmax(logit_sum / logit_count, dim=1).cpu().numpy()
    prediction = probabilities.argmax(axis=1).astype(np.uint8)
    return {
        "xyz": xyz,
        "target": target.astype(np.uint8, copy=False),
        "prediction": prediction,
        "probabilities": probabilities.astype(np.float32, copy=False),
        "tiles": len(tiles),
    }


def evaluate_paths(
    model,
    paths: list[Path],
    device: torch.device,
    description: str,
    point_count: int = 24_000,
    overlap: float = 0.5,
    tile_batch_size: int = 8,
    output_dir: Path | None = None,
    save_ply: bool = False,
    save_probabilities: bool = False,
) -> dict:
    started = time.perf_counter()
    matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    probability_parts: list[np.ndarray] = []
    target_parts: list[np.ndarray] = []
    sample_rows: list[dict] = []

    for sample_path in tqdm(paths, desc=description, dynamic_ncols=True):
        result = predict_complete_cloud(
            model,
            sample_path,
            device,
            point_count=point_count,
            overlap=overlap,
            tile_batch_size=tile_batch_size,
        )
        target = result["target"]
        prediction = result["prediction"]
        probabilities = result["probabilities"]
        sample_matrix = confusion(prediction, target)
        sample_metric = confusion_metrics(sample_matrix)
        matrix += sample_matrix
        probability_parts.append(probabilities)
        target_parts.append(target)
        sample_rows.append(
            {
                "sample_id": sample_path.stem,
                "points": len(target),
                "tiles": result["tiles"],
                "oa": sample_metric["oa"],
                "macc": sample_metric["macc"],
                "miou": sample_metric["miou"],
                "background_iou": sample_metric["background_iou"],
                "defect_iou": sample_metric["defect_iou"],
                "defect_precision": sample_metric["defect_precision"],
                "defect_recall": sample_metric["defect_recall"],
                "defect_f1": sample_metric["defect_f1"],
            }
        )
        if output_dir is not None:
            if save_probabilities:
                probability_dir = output_dir / "probabilities"
                probability_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    probability_dir / f"{sample_path.stem}.npz",
                    probabilities=probabilities,
                    prediction=prediction,
                    ground_truth=target,
                )
            if save_ply:
                neutral_rgb = np.full((len(target), 3), 170, dtype=np.uint8)
                error = (prediction != target).astype(np.uint8)
                error_rgb = np.where(
                    error[:, None] == 1,
                    np.asarray([230, 40, 40], dtype=np.uint8),
                    np.asarray([55, 180, 75], dtype=np.uint8),
                )
                outputs = (
                    ("raw_with_gt_scalar", neutral_rgb, target),
                    ("raw_with_pred_scalar", neutral_rgb, prediction),
                    ("gt_label_color", COLORS[target], target),
                    ("pred_label_color", COLORS[prediction], prediction),
                    ("error_color", error_rgb, error),
                )
                for folder, rgb, scalar in outputs:
                    write_binary_ply(
                        output_dir / folder / f"{sample_path.stem}.ply",
                        result["xyz"],
                        rgb,
                        scalar,
                    )

    probabilities = np.concatenate(probability_parts, axis=0)
    targets = np.concatenate(target_parts, axis=0)
    metrics = complete_metrics(probabilities.argmax(axis=1), targets, probabilities)
    metrics["sample_rows"] = sample_rows
    metrics["evaluation_seconds"] = float(time.perf_counter() - started)
    return metrics


def save_evaluation_outputs(output_dir: Path, metrics: dict, metadata: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(metadata)
    payload["metrics"] = serializable(
        {key: value for key, value in metrics.items() if key != "sample_rows"}
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "oa",
                "macc",
                "miou",
                "background_iou",
                "defect_iou",
                "map",
                "background_ap",
                "defect_ap",
                "defect_precision",
                "defect_recall",
                "defect_f1",
                "evaluation_seconds",
            ]
        )
        writer.writerow(
            [
                metrics["oa"],
                metrics["macc"],
                metrics["miou"],
                metrics["background_iou"],
                metrics["defect_iou"],
                metrics["map"],
                metrics["background_ap"],
                metrics["defect_ap"],
                metrics["defect_precision"],
                metrics["defect_recall"],
                metrics["defect_f1"],
                metrics["evaluation_seconds"],
            ]
        )
    with (output_dir / "per_class_metrics.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "class_id",
                "class_name",
                "iou",
                "accuracy",
                "ap",
                "precision",
                "recall",
                "f1",
                "gt_ratio",
                "pred_ratio",
            ]
        )
        for index, name in enumerate(CLASS_NAMES):
            writer.writerow(
                [
                    index,
                    name,
                    metrics["iou_per_class"][index],
                    metrics["accuracy_per_class"][index],
                    metrics["ap_per_class"][index],
                    metrics["precision_per_class"][index],
                    metrics["recall_per_class"][index],
                    metrics["f1_per_class"][index],
                    metrics["gt_ratio_per_class"][index],
                    metrics["pred_ratio_per_class"][index],
                ]
            )
    with (output_dir / "per_sample_metrics.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as stream:
        fields = list(metrics["sample_rows"][0].keys()) if metrics["sample_rows"] else []
        writer = csv.DictWriter(stream, fieldnames=fields)
        if fields:
            writer.writeheader()
            writer.writerows(metrics["sample_rows"])
    np.savetxt(output_dir / "confusion_matrix.csv", metrics["confusion"], fmt="%d", delimiter=",")
    np.savetxt(
        output_dir / "confusion_matrix_normalized.csv",
        metrics["confusion_normalized"],
        fmt="%.6f",
        delimiter=",",
    )

    positions = np.arange(NUM_CLASSES)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].bar(positions, metrics["iou_per_class"], color="#4c78a8")
    axes[0].set_title(f"IoU per class (mIoU={metrics['miou']:.2f}%)")
    axes[1].bar(positions, metrics["ap_per_class"], color="#f58518")
    axes[1].set_title(f"AP per class (mAP={metrics['map']:.2f}%)")
    for axis in axes:
        axis.set_xticks(positions, CLASS_NAMES)
        axis.set_ylim(0, 100)
        axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "iou_ap_per_class.png", dpi=180)
    plt.close(figure)

    for normalized in (False, True):
        values = metrics["confusion_normalized"] if normalized else metrics["confusion"]
        figure, axis = plt.subplots(figsize=(6.8, 5.8))
        image = axis.imshow(
            values,
            cmap="Blues",
            vmin=0 if normalized else None,
            vmax=100 if normalized else None,
        )
        axis.set_xticks(positions, CLASS_NAMES)
        axis.set_yticks(positions, CLASS_NAMES)
        axis.set_xlabel("Prediction")
        axis.set_ylabel("Ground truth")
        axis.set_title(
            "Row-normalized confusion matrix (%)" if normalized else "Confusion matrix"
        )
        if normalized:
            for row in range(NUM_CLASSES):
                for column in range(NUM_CLASSES):
                    axis.text(
                        column,
                        row,
                        f"{values[row, column]:.1f}",
                        ha="center",
                        va="center",
                    )
        figure.colorbar(image, ax=axis)
        figure.tight_layout()
        filename = (
            "confusion_matrix_normalized.png" if normalized else "confusion_matrix.png"
        )
        figure.savefig(output_dir / filename, dpi=180)
        plt.close(figure)
