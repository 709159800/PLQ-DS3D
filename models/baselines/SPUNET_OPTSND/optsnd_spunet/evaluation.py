from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .constants import CLASSES, COLORS
from .data import file_sha256, full_resolution_fragments, load_points, read_split
from .metrics import confusion, confusion_metrics, pointwise_ap


def write_binary_ply(
    path: Path,
    xyz: np.ndarray,
    normals: np.ndarray,
    rgb: np.ndarray,
    scalar_label: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("nx", "<f4"),
            ("ny", "<f4"),
            ("nz", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
            ("scalar_label", "<f4"),
        ]
    )
    vertices = np.empty(len(xyz), dtype=dtype)
    for index, name in enumerate(("x", "y", "z")):
        vertices[name] = xyz[:, index]
    for index, name in enumerate(("nx", "ny", "nz")):
        vertices[name] = normals[:, index]
    vertices["red"], vertices["green"], vertices["blue"] = (
        np.clip(rgb, 0, 255).astype(np.uint8).T
    )
    vertices["scalar_label"] = scalar_label.astype(np.float32)
    header = "\n".join(
        [
            "ply",
            "format binary_little_endian 1.0",
            f"element vertex {len(xyz)}",
            "property float x",
            "property float y",
            "property float z",
            "property float nx",
            "property float ny",
            "property float nz",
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
def predict_full_resolution(
    model,
    sample_path: Path,
    voxel_size: float,
    device: torch.device,
    max_votes: int = 0,
):
    xyz, normals, target = load_points(sample_path)
    grid, fragments, voxel_count = full_resolution_fragments(xyz, voxel_size)
    if max_votes > 0:
        fragments = fragments[:max_votes]
    logit_sum = torch.zeros((len(xyz), len(CLASSES)), device=device)
    logit_count = torch.zeros((len(xyz), 1), device=device)
    for indices in fragments:
        fragment_grid = grid[indices].copy()
        fragment_grid -= fragment_grid.min(axis=0, keepdims=True)
        index_tensor = torch.from_numpy(indices.astype(np.int64, copy=False)).to(
            device, non_blocking=True
        )
        input_dict = {
            "grid_coord": torch.from_numpy(fragment_grid).to(device, non_blocking=True),
            "feat": torch.from_numpy(
                normals[indices].astype(np.float32, copy=False)
            ).to(device, non_blocking=True),
            "offset": torch.tensor([len(indices)], dtype=torch.long, device=device),
        }
        logits = model(input_dict)
        logit_sum.index_add_(0, index_tensor, logits)
        logit_count.index_add_(
            0,
            index_tensor,
            torch.ones((len(indices), 1), dtype=torch.float32, device=device),
        )
    if torch.any(logit_count == 0):
        raise RuntimeError(
            "Full-resolution coverage was truncated; use max_votes=0 for formal results"
        )
    probabilities = torch.softmax(logit_sum / logit_count, dim=1).cpu().numpy()
    prediction = probabilities.argmax(axis=1).astype(np.uint8)
    return (
        xyz,
        normals,
        target,
        prediction,
        probabilities.astype(np.float32, copy=False),
        len(fragments),
        voxel_count,
    )


def evaluate_paths(
    model,
    data_root: Path,
    rows: list[dict],
    voxel_size: float,
    device: torch.device,
    description: str,
    out_dir: Path | None = None,
    max_votes: int = 0,
    verify_hashes: bool = False,
    save_ply: bool = False,
    save_probabilities: bool = False,
) -> dict:
    model.eval()
    total_hist = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    probability_parts: list[np.ndarray] = []
    target_parts: list[np.ndarray] = []
    sample_rows = []
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    for row in tqdm(rows, desc=description, dynamic_ncols=True):
        sample_path = data_root / row["relative_npz"]
        if verify_hashes and file_sha256(sample_path) != row["sha256"]:
            raise RuntimeError(f"SHA256 mismatch: {sample_path}")
        result = predict_full_resolution(
            model, sample_path, voxel_size, device, max_votes=max_votes
        )
        xyz, normals, target, pred, probabilities, votes, voxels = result
        hist = confusion(pred, target)
        total_hist += hist
        sample_metrics = confusion_metrics(hist)
        probability_parts.append(probabilities)
        target_parts.append(target.astype(np.uint8, copy=False))
        sample_id = row["sample_id"]
        sample_rows.append(
            {
                "sample_id": sample_id,
                "points": len(target),
                "voxels": voxels,
                "votes": votes,
                "oa": sample_metrics["oa"],
                "macc": sample_metrics["macc"],
                "miou": sample_metrics["miou"],
                "defect_miou": sample_metrics["defect_miou"],
                "pit_stain_miou": sample_metrics["pit_stain_miou"],
                "ious": " ".join(f"{value:.6f}" for value in sample_metrics["ious"]),
            }
        )
        if out_dir is not None and save_probabilities:
            probability_dir = out_dir / "probabilities"
            probability_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                probability_dir / f"{sample_id}.npz",
                probabilities=probabilities,
                prediction=pred,
                target=target.astype(np.uint8, copy=False),
            )
        if out_dir is not None and save_ply:
            normal_rgb = np.clip((normals + 1.0) * 127.5, 0, 255)
            write_binary_ply(
                out_dir / "raw_with_gt_scalar" / f"{sample_id}.ply",
                xyz,
                normals,
                normal_rgb,
                target,
            )
            write_binary_ply(
                out_dir / "raw_with_pred_scalar" / f"{sample_id}.ply",
                xyz,
                normals,
                normal_rgb,
                pred,
            )
            write_binary_ply(
                out_dir / "gt_label_color" / f"{sample_id}.ply",
                xyz,
                normals,
                COLORS[target],
                target,
            )
            write_binary_ply(
                out_dir / "pred_label_color" / f"{sample_id}.ply",
                xyz,
                normals,
                COLORS[pred],
                pred,
            )

    metrics = confusion_metrics(total_hist)
    ranking = pointwise_ap(
        np.concatenate(probability_parts, axis=0), np.concatenate(target_parts, axis=0)
    )
    metrics.update(ranking)
    metrics["hist"] = total_hist
    metrics["sample_rows"] = sample_rows
    return metrics


def rows_from_split(
    data_root: Path,
    split_root: Path,
    split_file: str,
    limit: int = 0,
) -> list[dict]:
    relatives = read_split(split_root, split_file)
    if limit > 0:
        relatives = relatives[:limit]
    return [
        {
            "sample_id": Path(relative).stem,
            "relative_npz": relative,
        }
        for relative in relatives
    ]


def rows_from_manifest(
    manifest_path: Path, sample_id: str = "", limit: int = 0
) -> list[dict]:
    with manifest_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if sample_id:
        rows = [row for row in rows if row["sample_id"] == sample_id]
        if not rows:
            raise ValueError(f"sample_id not found: {sample_id}")
    if limit > 0:
        rows = rows[:limit]
    return rows


def serializable_metrics(metrics: dict) -> dict:
    keys = (
        "oa",
        "macc",
        "miou",
        "defect_miou",
        "pit_stain_miou",
        "map",
        "defect_map",
        "pit_stain_map",
    )
    result = {key: float(metrics[key]) for key in keys}
    result.update(
        {
            "ious": metrics["ious"].tolist(),
            "accs": metrics["accs"].tolist(),
            "aps": metrics["aps"].tolist(),
            "classes": list(CLASSES),
        }
    )
    return result


def save_evaluation_outputs(
    out_dir: Path, metrics: dict, metadata: dict
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    overall = serializable_metrics(metrics)
    (out_dir / "overall_metrics.json").write_text(
        json.dumps(overall, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "pit_stain_metrics.json").write_text(
        json.dumps(
            {
                "pit_iou": overall["ious"][2],
                "stain_iou": overall["ious"][3],
                "pit_ap": overall["aps"][2],
                "stain_ap": overall["aps"][3],
                "pit_stain_miou": overall["pit_stain_miou"],
                "pit_stain_map": overall["pit_stain_map"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    np.savetxt(
        out_dir / "confusion_matrix.csv",
        metrics["hist"],
        delimiter=",",
        fmt="%d",
        header=",".join(CLASSES),
        comments="",
    )
    rows = metrics["sample_rows"]
    with (out_dir / "per_sample_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with (out_dir / "per_class_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["index", "class", "iou", "accuracy", "ap"]
        )
        writer.writeheader()
        for index, class_name in enumerate(CLASSES):
            writer.writerow(
                {
                    "index": index,
                    "class": class_name,
                    "iou": metrics["ious"][index],
                    "accuracy": metrics["accs"][index],
                    "ap": metrics["aps"][index],
                }
            )
    (out_dir / "evaluation_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
