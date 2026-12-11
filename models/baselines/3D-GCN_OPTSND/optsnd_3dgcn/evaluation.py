from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .constants import CLASSES, COLORS
from .data import dense_eval_blocks, file_sha256, load_points, read_split
from .metrics import confusion, confusion_metrics, pointwise_ap


def rows_from_split(data_root, split_root, split_file, limit=0):
    relatives = read_split(Path(split_root), split_file)
    if limit > 0:
        relatives = relatives[:limit]
    return [{"sample_id": Path(r).stem, "relative_npz": r} for r in relatives]


def rows_from_manifest(path: Path, sample_id="", limit=0):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if sample_id:
        rows = [row for row in rows if row["sample_id"] == sample_id]
    if limit > 0:
        rows = rows[:limit]
    return rows


@torch.inference_mode()
def predict_full_resolution(
    model, sample_path, voxel_size, device, point_count, core_points, batch_size
):
    xyz, normals, target = load_points(sample_path)
    blocks, voxel_count, votes = dense_eval_blocks(
        xyz, voxel_size, point_count, core_points
    )
    logit_sum = torch.zeros((len(xyz), len(CLASSES)), device=device)
    logit_count = torch.zeros((len(xyz), 1), device=device)
    for start in range(0, len(blocks), batch_size):
        group = blocks[start : start + batch_size]
        inputs = torch.from_numpy(
            np.stack([item[0] for item in group])
        ).to(device)
        logits = model(inputs)
        for batch_index, (_, raw_indices, local_core) in enumerate(group):
            raw = torch.from_numpy(raw_indices).to(device)
            local = torch.from_numpy(local_core).to(device)
            values = logits[batch_index].index_select(0, local)
            logit_sum.index_add_(0, raw, values)
            logit_count.index_add_(
                0, raw, torch.ones((len(raw), 1), device=device)
            )
    if torch.any(logit_count == 0):
        raise RuntimeError("Incomplete original-point coverage")
    probabilities = torch.softmax(logit_sum / logit_count, dim=1).cpu().numpy()
    prediction = probabilities.argmax(1).astype(np.uint8)
    return xyz, normals, target, prediction, probabilities, len(blocks), votes, voxel_count


def write_binary_ply(path, xyz, normals, rgb, scalar_name, scalar):
    path.parent.mkdir(parents=True, exist_ok=True)
    dtype = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
        (scalar_name, "<f4"),
    ])
    vertices = np.empty(len(xyz), dtype=dtype)
    for i, name in enumerate(("x", "y", "z")):
        vertices[name] = xyz[:, i]
    for i, name in enumerate(("nx", "ny", "nz")):
        vertices[name] = normals[:, i]
    vertices["red"], vertices["green"], vertices["blue"] = np.asarray(rgb, np.uint8).T
    vertices[scalar_name] = scalar.astype(np.float32)
    fields = [
        "ply", "format binary_little_endian 1.0", f"element vertex {len(xyz)}",
        "property float x", "property float y", "property float z",
        "property float nx", "property float ny", "property float nz",
        "property uchar red", "property uchar green", "property uchar blue",
        f"property float {scalar_name}", "end_header", "",
    ]
    with path.open("wb") as stream:
        stream.write("\n".join(fields).encode("ascii"))
        vertices.tofile(stream)


def evaluate_paths(
    model, data_root, rows, voxel_size, device, description,
    out_dir=None, verify_hashes=False, save_ply=False,
    save_probabilities=False, point_count=8192, core_points=6144,
    batch_size=8,
):
    model.eval()
    total_hist = np.zeros((6, 6), dtype=np.int64)
    probability_parts, target_parts, sample_rows = [], [], []
    for row in tqdm(rows, desc=description, dynamic_ncols=True):
        sample_path = Path(data_root) / row["relative_npz"]
        if verify_hashes and file_sha256(sample_path) != row["sha256"]:
            raise RuntimeError(f"SHA256 mismatch: {sample_path}")
        result = predict_full_resolution(
            model, sample_path, voxel_size, device,
            point_count, core_points, batch_size,
        )
        xyz, normals, target, pred, probabilities, blocks, votes, voxels = result
        hist = confusion(pred, target)
        total_hist += hist
        sample = confusion_metrics(hist)
        probability_parts.append(probabilities)
        target_parts.append(target.astype(np.uint8, copy=False))
        sample_id = row["sample_id"]
        sample_rows.append({
            "sample_id": sample_id, "points": len(target), "voxels": voxels,
            "blocks": blocks, "voxel_votes": votes, "oa": sample["oa"],
            "macc": sample["macc"], "miou": sample["miou"],
            "defect_miou": sample["defect_miou"],
            "pit_stain_miou": sample["pit_stain_miou"],
        })
        if out_dir is not None and save_probabilities:
            directory = Path(out_dir) / "probabilities"
            directory.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                directory / f"{sample_id}.npz", probabilities=probabilities,
                prediction=pred, target=target.astype(np.uint8),
            )
        if out_dir is not None and save_ply:
            normal_rgb = np.clip((normals + 1) * 127.5, 0, 255).astype(np.uint8)
            write_binary_ply(Path(out_dir) / "gt_label_color" / f"{sample_id}.ply",
                             xyz, normals, COLORS[target], "gt_label", target)
            write_binary_ply(Path(out_dir) / "pred_label_color" / f"{sample_id}.ply",
                             xyz, normals, COLORS[pred], "pred_label", pred)
            write_binary_ply(Path(out_dir) / "raw_with_probability" / f"{sample_id}.ply",
                             xyz, normals, normal_rgb, "max_probability",
                             probabilities.max(1))
    metrics = confusion_metrics(total_hist)
    metrics.update(pointwise_ap(np.concatenate(probability_parts), np.concatenate(target_parts)))
    metrics.update(hist=total_hist, sample_rows=sample_rows)
    return metrics


def serializable_metrics(metrics):
    result = {
        key: float(metrics[key]) for key in (
            "oa", "macc", "miou", "defect_miou", "pit_stain_miou",
            "map", "defect_map", "pit_stain_map",
        )
    }
    result.update(ious=metrics["ious"].tolist(), accs=metrics["accs"].tolist(),
                  aps=metrics["aps"].tolist(), classes=list(CLASSES))
    return result


def save_evaluation_outputs(out_dir, metrics, metadata):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    overall = serializable_metrics(metrics)
    (out_dir / "overall_metrics.json").write_text(
        json.dumps(overall, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "summary.json").write_text(
        json.dumps({**overall, **metadata}, indent=2) + "\n", encoding="utf-8"
    )
    np.savetxt(out_dir / "confusion_matrix.csv", metrics["hist"], delimiter=",",
               fmt="%d", header=",".join(CLASSES), comments="")
    with (out_dir / "per_sample_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics["sample_rows"][0]))
        writer.writeheader(); writer.writerows(metrics["sample_rows"])
    with (out_dir / "per_class_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["index", "class", "iou", "accuracy", "ap"])
        writer.writeheader()
        for i, name in enumerate(CLASSES):
            writer.writerow({"index": i, "class": name, "iou": metrics["ious"][i],
                             "accuracy": metrics["accs"][i], "ap": metrics["aps"][i]})
    (out_dir / "evaluation_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hist = metrics["hist"].astype(float)
    norm = hist / np.maximum(hist.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(6), CLASSES, rotation=30); ax.set_yticks(range(6), CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Ground truth")
    ax.set_title("OPT-SND normalized confusion matrix")
    fig.colorbar(image, ax=ax); fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=180); plt.close(fig)
    x = np.arange(6); width = 0.36
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width / 2, metrics["ious"], width, label="IoU")
    ax.bar(x + width / 2, metrics["aps"], width, label="AP")
    ax.set_xticks(x, CLASSES); ax.set_ylim(0, 100); ax.legend(); ax.grid(axis="y", alpha=.25)
    fig.tight_layout(); fig.savefig(out_dir / "per_class_iou_ap.png", dpi=180); plt.close(fig)
