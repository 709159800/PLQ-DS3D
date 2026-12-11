from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .constants import CLASSES, COLORS
from .data import align_xyz, load_cloud, read_split
from .metrics import average_precisions, confusion, confusion_metrics


def rows_from_split(split_root: Path, split_file: str, limit: int = 0):
    paths = read_split(split_root, split_file)
    if limit:
        paths = paths[:limit]
    return [{"sample_id": Path(path).stem, "relative_path": path} for path in paths]


def read_pcd_rgb(path: Path, expected_points: int) -> np.ndarray:
    header = {}
    with path.open("rb") as stream:
        while True:
            parts = stream.readline().decode("ascii").strip().split()
            if not parts:
                continue
            if parts[0] in {"FIELDS", "SIZE", "TYPE", "COUNT", "POINTS", "DATA"}:
                header[parts[0]] = parts[1:]
            if parts[0] == "DATA":
                if parts[1].lower() != "binary":
                    raise ValueError(f"Expected binary PCD: {path}")
                offset = stream.tell()
                break
    dtype_map = {
        ("F", 4): "<f4", ("U", 1): "u1", ("U", 2): "<u2",
        ("I", 2): "<i2", ("I", 4): "<i4", ("U", 4): "<u4",
    }
    dtype = np.dtype(
        [
            (name, dtype_map[(kind, int(size))])
            for name, size, kind in zip(header["FIELDS"], header["SIZE"], header["TYPE"])
        ]
    )
    points = np.memmap(
        path, dtype=dtype, mode="r", offset=offset,
        shape=(int(header["POINTS"][0]),)
    )
    if len(points) != expected_points:
        raise ValueError(f"PCD/cache point mismatch: {path}")
    if not {"r", "g", "b"}.issubset(points.dtype.names):
        return np.full((expected_points, 3), 160, dtype=np.uint8)
    return np.column_stack((points["r"], points["g"], points["b"])).astype(np.uint8)


@torch.inference_mode()
def predict_full_cloud(model, data_root: Path, relative_path: str, device: torch.device):
    xyz, target = load_cloud(data_root, relative_path)
    coord = align_xyz(xyz)
    inputs = torch.from_numpy(coord).unsqueeze(0).to(device)
    probabilities = torch.softmax(model(inputs)[0], 1).cpu().numpy()
    prediction = probabilities.argmax(1).astype(np.uint8)
    return xyz, target, prediction, probabilities


def write_binary_ply(
    path: Path, xyz: np.ndarray, rgb: np.ndarray, gt: np.ndarray,
    prediction: np.ndarray, defect_probability: np.ndarray
):
    path.parent.mkdir(parents=True, exist_ok=True)
    dtype = np.dtype(
        [
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("red", "u1"), ("green", "u1"), ("blue", "u1"),
            ("gt_label", "<f4"), ("pred_label", "<f4"),
            ("defect_probability", "<f4"), ("error_flag", "<f4"),
        ]
    )
    vertices = np.empty(len(xyz), dtype=dtype)
    vertices["x"], vertices["y"], vertices["z"] = xyz.T
    vertices["red"], vertices["green"], vertices["blue"] = rgb.T
    vertices["gt_label"] = gt
    vertices["pred_label"] = prediction
    vertices["defect_probability"] = defect_probability
    vertices["error_flag"] = (prediction != gt).astype(np.float32)
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(xyz)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "property float gt_label\nproperty float pred_label\n"
        "property float defect_probability\nproperty float error_flag\nend_header\n"
    ).encode("ascii")
    with path.open("wb") as stream:
        stream.write(header)
        vertices.tofile(stream)


def evaluate_rows(
    model, data_root: Path, source_pcd_root: Path, rows: list[dict],
    device: torch.device, description: str, out_dir: Path | None = None,
    save_artifacts: bool = False
):
    model.eval()
    hist_total = np.zeros((2, 2), dtype=np.int64)
    probability_parts, target_parts, sample_rows = [], [], []
    for row in tqdm(rows, desc=description, dynamic_ncols=True):
        xyz, target, prediction, probabilities = predict_full_cloud(
            model, data_root, row["relative_path"], device
        )
        hist = confusion(prediction, target)
        hist_total += hist
        metrics = confusion_metrics(hist)
        aps = average_precisions(probabilities, target)
        probability_parts.append(probabilities)
        target_parts.append(target.astype(np.uint8, copy=False))
        sample_rows.append(
            {
                "sample_id": row["sample_id"],
                "points": len(target),
                "oa": metrics["oa"],
                "miou": metrics["miou"],
                "iou_defect": metrics["iou_defect"],
                "f1_defect": metrics["f1_defect"],
                "ap_defect": aps[1],
            }
        )
        if out_dir is not None and save_artifacts:
            probability_dir = out_dir / "probabilities"
            probability_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                probability_dir / f"{row['sample_id']}.npz",
                probabilities=probabilities,
                prediction=prediction,
                target=target.astype(np.uint8),
            )
            source_split = "test" if row["relative_path"].startswith("test/") else "train"
            pcd_path = source_pcd_root / source_split / f"{row['sample_id']}.pcd"
            rgb = read_pcd_rgb(pcd_path, len(target))
            for directory, colors in (
                ("rgb_with_scalars", rgb),
                ("gt_label_color", COLORS[target]),
                ("pred_label_color", COLORS[prediction]),
            ):
                write_binary_ply(
                    out_dir / directory / f"{row['sample_id']}.ply",
                    xyz, colors, target, prediction, probabilities[:, 1]
                )
    metrics = confusion_metrics(hist_total)
    probabilities = np.concatenate(probability_parts)
    targets = np.concatenate(target_parts)
    aps = average_precisions(probabilities, targets)
    metrics.update(
        {
            "ap_background": float(aps[0]),
            "ap_defect": float(aps[1]),
            "map": float(np.nanmean(aps)),
            "hist": hist_total,
            "sample_rows": sample_rows,
            "samples": len(rows),
            "points": int(hist_total.sum()),
        }
    )
    return metrics


def serializable_metrics(metrics: dict) -> dict:
    keys = (
        "oa", "macc", "miou", "iou_background", "iou_defect",
        "acc_background", "acc_defect", "precision_defect",
        "recall_defect", "f1_defect", "ap_background", "ap_defect",
        "map", "samples", "points",
    )
    return {**{key: metrics[key] for key in keys if key in metrics}, "classes": list(CLASSES)}


def save_evaluation_outputs(out_dir: Path, metrics: dict, metadata: dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps({**serializable_metrics(metrics), **metadata}, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "overall_metrics.json").write_text(
        json.dumps(serializable_metrics(metrics), indent=2) + "\n", encoding="utf-8"
    )
    with (out_dir / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["gt/pred", *CLASSES])
        writer.writerow([CLASSES[0], *metrics["hist"][0].tolist()])
        writer.writerow([CLASSES[1], *metrics["hist"][1].tolist()])
    with (out_dir / "per_sample_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics["sample_rows"][0]))
        writer.writeheader()
        writer.writerows(metrics["sample_rows"])
    with (out_dir / "per_class_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["index", "class", "iou", "accuracy", "ap"])
        writer.writeheader()
        for index, name in enumerate(CLASSES):
            writer.writerow(
                {
                    "index": index, "class": name,
                    "iou": metrics["ious"][index], "accuracy": metrics["accs"][index],
                    "ap": metrics[("ap_background", "ap_defect")[index]],
                }
            )
    (out_dir / "evaluation_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axis = plt.subplots(figsize=(6.4, 5.4))
    image = axis.imshow(metrics["hist"], cmap="Blues")
    axis.set_xticks(range(2), CLASSES)
    axis.set_yticks(range(2), CLASSES)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Ground truth")
    axis.set_title("RSRD confusion matrix")
    for row in range(2):
        for column in range(2):
            axis.text(column, row, f"{metrics['hist'][row, column]:,}", ha="center", va="center")
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(out_dir / "confusion_matrix.png", dpi=180)
    plt.close(figure)
    values = (
        metrics["precision_defect"], metrics["recall_defect"],
        metrics["f1_defect"], metrics["ap_defect"]
    )
    figure, axis = plt.subplots(figsize=(7.2, 4.8))
    bars = axis.bar(("Precision", "Recall", "F1", "AP"), values, color="#d64b4b")
    axis.set_ylim(0, 100)
    axis.grid(axis="y", alpha=0.25)
    axis.bar_label(bars, fmt="%.2f")
    figure.tight_layout()
    figure.savefig(out_dir / "defect_metrics.png", dpi=180)
    plt.close(figure)
