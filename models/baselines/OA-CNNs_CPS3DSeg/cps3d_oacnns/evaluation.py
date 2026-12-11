from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .constants import CLASSES, COLORS
from .data import (
    file_sha256,
    load_raw_cloud,
    normalize_xyz,
    read_split,
    voxelize_cloud,
)
from .metrics import confusion, confusion_metrics, defect_ap


@torch.inference_mode()
def predict_full_cloud(
    model,
    data_root: Path,
    sample_id: str,
    voxel_size: float,
    device: torch.device,
):
    xyz, target = load_raw_cloud(data_root, sample_id)
    coord = normalize_xyz(xyz)
    grid, feature, _, inverse = voxelize_cloud(coord, target, voxel_size)
    with torch.autocast(
        device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        logits = model(
            {
                "grid_coord": torch.from_numpy(grid).to(device, non_blocking=True),
                "feat": torch.from_numpy(feature).to(device, non_blocking=True),
                "offset": torch.tensor([len(grid)], dtype=torch.long, device=device),
            }
        )
    voxel_probability = torch.softmax(logits.float(), dim=1).cpu().numpy()
    probabilities = voxel_probability[inverse].astype(np.float32, copy=False)
    prediction = probabilities.argmax(axis=1).astype(np.uint8, copy=False)
    return xyz, target, prediction, probabilities, len(grid)


def evaluate_split(
    model,
    data_root: Path,
    split_file: str,
    voxel_size: float,
    device: torch.device,
    description: str,
    limit: int = 0,
    out_dir: Path | None = None,
    save_ply: bool = False,
    save_probabilities: bool = False,
) -> dict:
    sample_ids = read_split(data_root, split_file)
    if limit > 0:
        sample_ids = sample_ids[:limit]
    model.eval()
    total_hist = np.zeros((2, 2), dtype=np.int64)
    all_probability: list[np.ndarray] = []
    all_target: list[np.ndarray] = []
    sample_rows: list[dict] = []
    manifest_rows: list[dict] = []
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    for sample_id in tqdm(sample_ids, desc=description, dynamic_ncols=True):
        xyz, target, prediction, probabilities, voxel_count = predict_full_cloud(
            model, data_root, sample_id, voxel_size, device
        )
        hist = confusion(prediction, target)
        total_hist += hist
        metrics = confusion_metrics(hist)
        sample_ap = defect_ap(probabilities[:, 1], target)
        all_probability.append(probabilities[:, 1])
        all_target.append(target.astype(np.uint8, copy=False))
        sample_rows.append(
            {
                "sample_id": sample_id,
                "points": len(target),
                "voxels": voxel_count,
                "oa": metrics["oa"],
                "miou": metrics["miou"],
                "iou_background": metrics["iou_background"],
                "iou_defect": metrics["iou_defect"],
                "precision_defect": metrics["precision_defect"],
                "recall_defect": metrics["recall_defect"],
                "f1_defect": metrics["f1_defect"],
                "ap_defect": sample_ap,
            }
        )
        if out_dir is not None:
            source_path = data_root / "raw" / f"{sample_id}.npy"
            manifest_rows.append(
                {
                    "sample_id": sample_id,
                    "relative_file": f"raw/{sample_id}.npy",
                    "points": len(target),
                    "sha256": file_sha256(source_path),
                }
            )
            if save_probabilities:
                probability_dir = out_dir / "probabilities"
                probability_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    probability_dir / f"{sample_id}.npz",
                    defect_probability=probabilities[:, 1],
                    prediction=prediction,
                    target=target.astype(np.uint8, copy=False),
                )
            if save_ply:
                neutral = np.full((len(xyz), 3), 180, dtype=np.uint8)
                probability = probabilities[:, 1]
                probability_rgb = np.stack(
                    [
                        np.clip(255.0 * probability, 0, 255),
                        np.zeros_like(probability),
                        np.clip(255.0 * (1.0 - probability), 0, 255),
                    ],
                    axis=1,
                ).astype(np.uint8)
                write_result_ply(
                    out_dir / "raw_with_gt_scalar" / f"{sample_id}.ply",
                    xyz,
                    neutral,
                    target,
                    probability,
                )
                write_result_ply(
                    out_dir / "raw_with_pred_scalar" / f"{sample_id}.ply",
                    xyz,
                    neutral,
                    prediction,
                    probability,
                )
                write_result_ply(
                    out_dir / "gt_label_color" / f"{sample_id}.ply",
                    xyz,
                    COLORS[target],
                    target,
                    probability,
                )
                write_result_ply(
                    out_dir / "pred_label_color" / f"{sample_id}.ply",
                    xyz,
                    COLORS[prediction],
                    prediction,
                    probability,
                )
                write_result_ply(
                    out_dir / "defect_probability" / f"{sample_id}.ply",
                    xyz,
                    probability_rgb,
                    prediction,
                    probability,
                )

    target_concat = np.concatenate(all_target)
    probability_concat = np.concatenate(all_probability)
    total_metrics = confusion_metrics(total_hist)
    total_metrics["ap_defect"] = defect_ap(probability_concat, target_concat)
    total_metrics["hist"] = total_hist
    total_metrics["sample_rows"] = sample_rows
    total_metrics["manifest_rows"] = manifest_rows
    total_metrics["samples"] = len(sample_ids)
    total_metrics["points"] = int(total_hist.sum())
    return total_metrics


def write_result_ply(
    path: Path,
    xyz: np.ndarray,
    rgb: np.ndarray,
    scalar_label: np.ndarray,
    defect_probability: np.ndarray,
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
            ("defect_probability", "<f4"),
        ]
    )
    vertices = np.empty(len(xyz), dtype=dtype)
    vertices["x"], vertices["y"], vertices["z"] = xyz.astype(np.float32).T
    vertices["red"], vertices["green"], vertices["blue"] = (
        np.clip(rgb, 0, 255).astype(np.uint8).T
    )
    vertices["scalar_label"] = scalar_label.astype(np.float32)
    vertices["defect_probability"] = defect_probability.astype(np.float32)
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
            "property float defect_probability",
            "end_header",
            "",
        ]
    )
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        vertices.tofile(stream)


def serializable_metrics(metrics: dict) -> dict:
    keys = (
        "oa",
        "macc",
        "miou",
        "iou_background",
        "iou_defect",
        "acc_background",
        "acc_defect",
        "precision_defect",
        "recall_defect",
        "f1_defect",
        "ap_defect",
        "samples",
        "points",
    )
    result = {key: metrics[key] for key in keys}
    result["classes"] = list(CLASSES)
    return result


def save_evaluation_outputs(
    out_dir: Path, metrics: dict, metadata: dict
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    overall = serializable_metrics(metrics)
    for filename in ("overall_metrics.json", "summary.json"):
        (out_dir / filename).write_text(
            json.dumps(overall, indent=2) + "\n", encoding="utf-8"
        )
    np.savetxt(
        out_dir / "confusion_matrix.csv",
        metrics["hist"],
        delimiter=",",
        fmt="%d",
        header="background,defect",
        comments="",
    )
    rows = metrics["sample_rows"]
    with (out_dir / "per_sample_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with (out_dir / "evaluation_manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["sample_id", "relative_file", "points", "sha256"],
        )
        writer.writeheader()
        writer.writerows(metrics["manifest_rows"])
    (out_dir / "evaluation_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hist = metrics["hist"].astype(np.float64)
    normalized = np.divide(
        hist,
        hist.sum(axis=1, keepdims=True),
        out=np.zeros_like(hist),
        where=hist.sum(axis=1, keepdims=True) > 0,
    )
    figure, axis = plt.subplots(figsize=(6.5, 5.5))
    image = axis.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    axis.set_xticks(range(2), CLASSES)
    axis.set_yticks(range(2), CLASSES)
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("Ground-truth class")
    axis.set_title("Normalized confusion matrix")
    for row in range(2):
        for column in range(2):
            value = normalized[row, column]
            axis.text(
                column,
                row,
                f"{value * 100:.2f}",
                ha="center",
                va="center",
                color="white" if value > 0.5 else "black",
            )
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(out_dir / "confusion_matrix.png", dpi=180)
    plt.close(figure)

    labels = ("Background IoU", "Defect IoU", "Defect AP")
    values = (
        metrics["iou_background"],
        metrics["iou_defect"],
        metrics["ap_defect"],
    )
    figure, axis = plt.subplots(figsize=(7.5, 4.8))
    bars = axis.bar(labels, values, color=("#6baed6", "#fb6a4a", "#74c476"))
    axis.set_ylim(0, 100)
    axis.set_ylabel("Percent")
    axis.set_title("CPS3D-Seg fixed-test metrics")
    axis.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, values):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            min(value + 1.0, 98.0),
            f"{value:.2f}",
            ha="center",
        )
    figure.tight_layout()
    figure.savefig(out_dir / "iou_ap_summary.png", dpi=180)
    plt.close(figure)
