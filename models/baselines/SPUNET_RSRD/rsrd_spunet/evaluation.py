from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from tqdm import tqdm

from .constants import CLASSES, COLORS
from .data import (
    align_xyz,
    file_sha256,
    load_cloud,
    read_split,
    voxelize_cloud,
)
from .metrics import confusion, confusion_metrics


def read_manifest(data_root: Path) -> dict[str, dict[str, str]]:
    manifest_path = data_root / "metadata" / "manifest.csv"
    with manifest_path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return {row["sample_id"]: row for row in rows}


def read_pcd_rgb(path: Path, expected_points: int) -> np.ndarray:
    header: dict[str, list[str]] = {}
    with path.open("rb") as stream:
        while True:
            line = stream.readline()
            if not line:
                raise ValueError(f"PCD DATA header not found: {path}")
            parts = line.decode("ascii").strip().split()
            if parts and parts[0] in {
                "FIELDS",
                "SIZE",
                "TYPE",
                "COUNT",
                "POINTS",
                "DATA",
            }:
                header[parts[0]] = parts[1:]
            if parts and parts[0] == "DATA":
                if parts[1].lower() != "binary":
                    raise ValueError(f"Expected binary PCD: {path}")
                offset = stream.tell()
                break
    fields = header["FIELDS"]
    sizes = [int(value) for value in header["SIZE"]]
    types = header["TYPE"]
    dtype_map = {
        ("F", 4): "<f4",
        ("U", 1): "u1",
        ("U", 2): "<u2",
        ("I", 2): "<i2",
    }
    dtype = np.dtype(
        [
            (name, dtype_map[(kind, size)])
            for name, size, kind in zip(fields, sizes, types)
        ]
    )
    point_count = int(header["POINTS"][0])
    points = np.memmap(
        path, dtype=dtype, mode="r", offset=offset, shape=(point_count,)
    )
    if len(points) != expected_points:
        raise ValueError(f"PCD/cache point mismatch: {path}")
    if not {"r", "g", "b"}.issubset(points.dtype.names):
        return np.full((expected_points, 3), 160, dtype=np.uint8)
    return np.column_stack((points["r"], points["g"], points["b"])).astype(
        np.uint8
    )


@torch.inference_mode()
def predict_full_cloud(
    model,
    data_root: Path,
    relative_path: str,
    voxel_size: float,
    device: torch.device,
):
    xyz, target = load_cloud(data_root, relative_path)
    coord = align_xyz(xyz)
    grid, feature, _, inverse = voxelize_cloud(coord, target, voxel_size)
    logits = model(
        {
            "grid_coord": torch.from_numpy(grid).to(device, non_blocking=True),
            "feat": torch.from_numpy(feature).to(device, non_blocking=True),
            "offset": torch.tensor([len(grid)], dtype=torch.long, device=device),
        }
    )
    voxel_probability = torch.softmax(logits, dim=1).cpu().numpy()
    probabilities = voxel_probability[inverse].astype(np.float32, copy=False)
    prediction = probabilities.argmax(axis=1).astype(np.uint8, copy=False)
    return xyz, target, prediction, probabilities, len(grid)


def _average_precisions(probability: np.ndarray, target: np.ndarray):
    if target.min() == target.max():
        return np.asarray([np.nan, np.nan], dtype=np.float64)
    return np.asarray(
        [
            100.0
            * average_precision_score(
                (target == 0).astype(np.uint8), 1.0 - probability
            ),
            100.0
            * average_precision_score(
                (target == 1).astype(np.uint8), probability
            ),
        ],
        dtype=np.float64,
    )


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
    relative_paths = read_split(data_root, split_file)
    if limit > 0:
        relative_paths = relative_paths[:limit]
    model.eval()
    total_hist = np.zeros((2, 2), dtype=np.int64)
    all_probability: list[np.ndarray] = []
    all_target: list[np.ndarray] = []
    sample_rows: list[dict] = []
    manifest = read_manifest(data_root)
    selected_manifest: list[dict] = []
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    for relative_path in tqdm(
        relative_paths, desc=description, dynamic_ncols=True
    ):
        sample_id = Path(relative_path).stem
        xyz, target, prediction, probabilities, voxel_count = predict_full_cloud(
            model, data_root, relative_path, voxel_size, device
        )
        hist = confusion(prediction, target)
        total_hist += hist
        metrics = confusion_metrics(hist)
        sample_aps = _average_precisions(probabilities[:, 1], target)
        all_probability.append(probabilities[:, 1])
        all_target.append(target.astype(np.uint8, copy=False))
        sample_rows.append(
            {
                "sample_id": sample_id,
                "points": len(target),
                "voxels": voxel_count,
                "oa": metrics["oa"],
                "macc": metrics["macc"],
                "miou": metrics["miou"],
                "iou_background": metrics["iou_background"],
                "iou_defect": metrics["iou_defect"],
                "precision_defect": metrics["precision_defect"],
                "recall_defect": metrics["recall_defect"],
                "f1_defect": metrics["f1_defect"],
                "ap_background": sample_aps[0],
                "ap_defect": sample_aps[1],
            }
        )
        selected_manifest.append(manifest[sample_id])
        if out_dir is not None:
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
                project_root = data_root.parents[1]
                pcd_path = project_root / manifest[sample_id]["source_pcd"]
                rgb = read_pcd_rgb(pcd_path, len(target))
                write_binary_ply(
                    out_dir / "rgb_with_scalars" / f"{sample_id}.ply",
                    xyz,
                    rgb,
                    target,
                    prediction,
                    probabilities[:, 1],
                )
                write_binary_ply(
                    out_dir / "gt_label_color" / f"{sample_id}.ply",
                    xyz,
                    COLORS[target],
                    target,
                    prediction,
                    probabilities[:, 1],
                )
                write_binary_ply(
                    out_dir / "pred_label_color" / f"{sample_id}.ply",
                    xyz,
                    COLORS[prediction],
                    target,
                    prediction,
                    probabilities[:, 1],
                )

    target_concat = np.concatenate(all_target)
    probability_concat = np.concatenate(all_probability)
    aps = _average_precisions(probability_concat, target_concat)
    total_metrics = confusion_metrics(total_hist)
    total_metrics.update(
        {
            "ap_background": float(aps[0]),
            "ap_defect": float(aps[1]),
            "map": float(np.mean(aps)),
            "hist": total_hist,
            "sample_rows": sample_rows,
            "manifest_rows": selected_manifest,
            "samples": len(relative_paths),
            "points": int(total_hist.sum()),
        }
    )
    return total_metrics


def write_binary_ply(
    path: Path,
    xyz: np.ndarray,
    rgb: np.ndarray,
    gt: np.ndarray,
    prediction: np.ndarray,
    probability: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(xyz)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "property float gt_label\nproperty float pred_label\n"
        "property float defect_probability\n"
        "end_header\n"
    ).encode("ascii")
    vertex_dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
            ("gt_label", "<f4"),
            ("pred_label", "<f4"),
            ("defect_probability", "<f4"),
        ]
    )
    vertices = np.empty(len(xyz), dtype=vertex_dtype)
    vertices["x"], vertices["y"], vertices["z"] = xyz.T
    vertices["red"], vertices["green"], vertices["blue"] = rgb.T
    vertices["gt_label"] = gt
    vertices["pred_label"] = prediction
    vertices["defect_probability"] = probability
    with path.open("wb") as stream:
        stream.write(header)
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
        "ap_background",
        "ap_defect",
        "map",
        "samples",
        "points",
    )
    result = {key: metrics[key] for key in keys if key in metrics}
    result["classes"] = list(CLASSES)
    return result


def save_evaluation_outputs(
    out_dir: Path, metrics: dict, metadata: dict
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {**serializable_metrics(metrics), **metadata}
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    with (out_dir / "confusion_matrix.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["gt/pred", "Background", "BumpPothole"])
        writer.writerow(["Background", *metrics["hist"][0].tolist()])
        writer.writerow(["BumpPothole", *metrics["hist"][1].tolist()])
    rows = metrics["sample_rows"]
    with (out_dir / "per_sample.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    manifest_rows = metrics["manifest_rows"]
    with (out_dir / "evaluation_manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(manifest_rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(manifest_rows)
    (out_dir / "evaluation_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
