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

from ply import write_ply
from s3dis_base import S3DISCustomBatch

from .config import CLASS_NAMES
from .metrics import MetricAccumulator, serializable


CLASS_COLORS = np.asarray(
    [[160, 160, 160], [230, 25, 75], [255, 165, 0], [0, 130, 255], [40, 200, 80]],
    dtype=np.uint8,
)


def _full_cloud_probabilities(model, dataset, cloud_index, config, device, progress_desc):
    array = dataset._load_array(cloud_index)
    count = len(array)
    probability_sum = np.zeros((count, len(CLASS_NAMES)), dtype=np.float32)
    probability_count = np.zeros(count, dtype=np.uint16)
    uncovered = np.ones(count, dtype=bool)
    remaining = count
    cursor = 0
    progress = tqdm(total=count, desc=progress_desc, unit="vx", dynamic_ncols=True, leave=False)
    model.eval()
    with torch.inference_mode():
        while remaining > 0:
            specs = []
            newly_covered = 0
            for _ in range(int(config.batch_num)):
                if remaining <= 0:
                    break
                while cursor < count and not uncovered[cursor]:
                    cursor += 1
                if cursor >= count:
                    candidates = np.flatnonzero(uncovered)
                    if not candidates.size:
                        break
                    cursor = int(candidates[0])
                center_index = cursor
                center = np.asarray(array[center_index, :3], dtype=np.float32).copy()
                indices = dataset.query_sphere(cloud_index, center)
                fresh = uncovered[indices]
                newly_covered += int(fresh.sum())
                uncovered[indices] = False
                remaining -= int(fresh.sum())
                specs.append((cloud_index, center, center_index, indices))
            if not specs:
                raise RuntimeError(f"Unable to cover full cloud {dataset.files[cloud_index]}")
            input_list = dataset.build_batch(specs, augment=False)
            batch = S3DISCustomBatch([input_list])
            batch.to(device)
            logits = model(batch, config)
            probabilities = torch.softmax(logits, dim=1).cpu().numpy()
            lengths = batch.lengths[0].cpu().numpy()
            indices = batch.input_inds.cpu().numpy()
            offset = 0
            for length in lengths:
                local_indices = indices[offset : offset + int(length)]
                np.add.at(probability_sum, local_indices, probabilities[offset : offset + int(length)])
                np.add.at(probability_count, local_indices, 1)
                offset += int(length)
            progress.update(newly_covered)
    progress.close()
    if np.any(probability_count == 0):
        raise RuntimeError(f"Full-cloud evaluation left {(probability_count == 0).sum()} voxels uncovered")
    return probability_sum / probability_count[:, None]


def _save_cloud_ply(path, raw, truth, prediction, probabilities):
    rgb = CLASS_COLORS[prediction]
    write_ply(
        str(path),
        [
            np.asarray(raw[:, :3], dtype=np.float32),
            rgb,
            truth.astype(np.int32),
            prediction.astype(np.int32),
            probabilities.astype(np.float32),
        ],
        [
            "x", "y", "z", "red", "green", "blue", "ground_truth", "prediction",
            *[f"prob_{name.lower()}" for name in CLASS_NAMES],
        ],
    )


def evaluate_full_split(
    model,
    dataset,
    config,
    device,
    raw_root,
    inverse_root,
    output_ply_dir=None,
    raw_chunk=1_000_000,
):
    started = time.perf_counter()
    accumulator = MetricAccumulator(CLASS_NAMES)
    per_cloud = []
    raw_root = Path(raw_root)
    inverse_root = Path(inverse_root)
    if output_ply_dir:
        output_ply_dir = Path(output_ply_dir)
        output_ply_dir.mkdir(parents=True, exist_ok=True)
    for cloud_index, relative in enumerate(dataset.relative_files):
        voxel_probabilities = _full_cloud_probabilities(
            model,
            dataset,
            cloud_index,
            config,
            device,
            f"Full {cloud_index + 1}/{len(dataset.files)} {Path(relative).stem}",
        )
        raw = np.load(raw_root / relative, allow_pickle=False, mmap_mode="r")
        inverse = np.load(inverse_root / relative, allow_pickle=False, mmap_mode="r")
        cloud_accumulator = MetricAccumulator(CLASS_NAMES)
        full_probabilities = None
        if output_ply_dir:
            full_probabilities = np.empty((len(raw), len(CLASS_NAMES)), dtype=np.float32)
        for start in range(0, len(raw), int(raw_chunk)):
            stop = min(start + int(raw_chunk), len(raw))
            probabilities = voxel_probabilities[np.asarray(inverse[start:stop], dtype=np.int64)]
            truth = np.asarray(np.rint(raw[start:stop, 4]), dtype=np.int64)
            accumulator.update(truth, probabilities)
            cloud_accumulator.update(truth, probabilities)
            if full_probabilities is not None:
                full_probabilities[start:stop] = probabilities
        cloud_metrics = cloud_accumulator.compute()
        per_cloud.append(
            {
                "cloud": relative,
                "points": int(len(raw)),
                "miou": cloud_metrics["miou"],
                "defect_miou": cloud_metrics["defect_miou"],
                "map": cloud_metrics["map"],
            }
        )
        if full_probabilities is not None:
            prediction = full_probabilities.argmax(axis=1).astype(np.int32)
            truth = np.asarray(np.rint(raw[:, 4]), dtype=np.int32)
            filename = Path(relative).with_suffix("").as_posix().replace("/", "__") + ".ply"
            _save_cloud_ply(output_ply_dir / filename, raw, truth, prediction, full_probabilities)
    metrics = accumulator.compute()
    metrics["evaluation_seconds"] = float(time.perf_counter() - started)
    metrics["complete_raw_clouds"] = len(dataset.files)
    return metrics, per_cloud


def save_metric_artifacts(output_dir, metrics, per_cloud, metadata):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(metadata)
    payload["metrics"] = serializable(metrics)
    (output_dir / "metrics_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (output_dir / "per_class_metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["class_id", "class_name", "iou", "precision", "recall", "f1", "ap"])
        for class_id, name in enumerate(CLASS_NAMES):
            writer.writerow(
                [
                    class_id,
                    name,
                    metrics["iou_per_class"][class_id],
                    metrics["precision_per_class"][class_id],
                    metrics["recall_per_class"][class_id],
                    metrics["f1_per_class"][class_id],
                    metrics["ap_per_class"][class_id],
                ]
            )
    with (output_dir / "per_cloud_metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["cloud", "points", "miou", "defect_miou", "map"])
        writer.writeheader()
        writer.writerows(per_cloud)
    np.savetxt(output_dir / "confusion_matrix.csv", metrics["confusion"], fmt="%d", delimiter=",")
    positions = np.arange(len(CLASS_NAMES))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(positions, metrics["iou_per_class"], color="#3572A5")
    axes[0].set_title(f"IoU per class (mIoU={metrics['miou']:.2f}%)")
    axes[1].bar(positions, metrics["ap_per_class"], color="#e1812c")
    axes[1].set_title(f"AP per class (mAP={metrics['map']:.2f}%)")
    for axis in axes:
        axis.set_xticks(positions, CLASS_NAMES, rotation=25, ha="right")
        axis.set_ylim(0, 100)
        axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "iou_ap_per_class.png", dpi=180)
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(metrics["confusion"], cmap="Blues")
    axis.set_xticks(positions, CLASS_NAMES, rotation=25, ha="right")
    axis.set_yticks(positions, CLASS_NAMES)
    axis.set_xlabel("Prediction")
    axis.set_ylabel("Ground truth")
    axis.set_title("FRD3D confusion matrix")
    fig.colorbar(image, ax=axis)
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=180)
    plt.close(fig)

