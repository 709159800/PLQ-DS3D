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
from PIL import Image
from tqdm import tqdm

from .constants import (
    BLOCK_SIZE,
    CLASS_NAMES,
    COLORS,
    LUMINANCE_P1,
    LUMINANCE_P99,
    NUM_CLASSES,
    POINTS_PER_BLOCK,
    VOXEL_SIZE,
)
from .data import atomic_save_npy, atomic_save_npz, build_cloud_block_index, make_features
from .metrics import StreamingAP, confusion, confusion_metrics, serializable


def fnv_hash(discrete: np.ndarray) -> np.ndarray:
    value = discrete.copy()
    value -= value.min(axis=0)
    value = value.astype(np.uint64, copy=False)
    result = np.full(len(value), np.uint64(14695981039346656037), dtype=np.uint64)
    for column in range(value.shape[1]):
        result *= np.uint64(1099511628211)
        result = np.bitwise_xor(result, value[:, column])
    return result


def build_eval_cache(
    raw_path: Path,
    relative: str,
    cache_root: Path,
    force: bool = False,
) -> tuple[Path, Path, Path]:
    voxel_path = cache_root / "voxel" / relative
    inverse_path = cache_root / "inverse" / relative
    meta_path = (cache_root / "meta" / relative).with_suffix(".npz")
    if voxel_path.is_file() and inverse_path.is_file() and meta_path.is_file() and not force:
        return voxel_path, inverse_path, meta_path

    raw = np.load(raw_path, allow_pickle=False, mmap_mode="r")
    if raw.ndim != 2 or raw.shape[1] != 5:
        raise ValueError(f"Expected raw [N,5] array in {raw_path}, got {raw.shape}")
    xyz = np.asarray(raw[:, :3], dtype=np.float32)
    minimum = xyz.min(axis=0).astype(np.float32)
    maximum = xyz.max(axis=0).astype(np.float32)
    discrete = np.floor((xyz - minimum) / np.float32(VOXEL_SIZE)).astype(np.int32)
    key = fnv_hash(discrete)
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    _, group_sorted, counts = np.unique(
        sorted_key, return_inverse=True, return_counts=True
    )
    starts = np.cumsum(np.insert(counts, 0, 0))[:-1]
    representative = order[starts]
    inverse = np.empty(len(raw), dtype=np.int32)
    inverse[order] = group_sorted.astype(np.int32, copy=False)
    voxel = np.asarray(raw[representative], dtype=np.float32).copy()
    voxel[:, 3] = np.clip(
        (voxel[:, 3] - LUMINANCE_P1) / (LUMINANCE_P99 - LUMINANCE_P1), 0.0, 1.0
    )
    atomic_save_npy(voxel_path, voxel)
    atomic_save_npy(inverse_path, inverse)
    atomic_save_npz(
        meta_path,
        raw_points=np.asarray([len(raw)], dtype=np.int64),
        voxels=np.asarray([len(voxel)], dtype=np.int64),
        minimum=minimum,
        maximum=maximum,
    )
    build_cloud_block_index(
        voxel_path,
        relative,
        cache_root / "block_index" / "order",
        cache_root / "block_index" / "meta",
        BLOCK_SIZE,
        force=True,
    )
    return voxel_path, inverse_path, meta_path


def eval_tiles(
    voxel_path: Path,
    relative: str,
    cache_root: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[tuple[int, np.ndarray]]]:
    voxel = np.load(voxel_path, allow_pickle=False, mmap_mode="r")
    order_path = cache_root / "block_index" / "order" / relative
    block_meta = (cache_root / "block_index" / "meta" / relative).with_suffix(".npz")
    if not order_path.is_file() or not block_meta.is_file():
        build_cloud_block_index(
            voxel_path,
            relative,
            cache_root / "block_index" / "order",
            cache_root / "block_index" / "meta",
            BLOCK_SIZE,
        )
    order = np.load(order_path, allow_pickle=False, mmap_mode="r")
    with np.load(block_meta, allow_pickle=False) as meta:
        codes = meta["codes"].astype(np.int64)
        starts = meta["starts"].astype(np.int64)
        counts = meta["counts"].astype(np.int64)
        minimum = meta["minimum"].astype(np.float32)
        maximum = meta["maximum"].astype(np.float32)
    tiles: list[tuple[int, np.ndarray]] = []
    for code, start, count in zip(codes, starts, counts):
        indices = np.asarray(order[int(start) : int(start + count)], dtype=np.int64)
        # Deterministically mix scan order so every 6144-point tile samples the whole
        # 2 mm block while the union of all tiles still covers every voxel exactly once.
        seed = int(np.uint64(code) ^ np.uint64(len(indices)) ^ np.uint64(0x9E3779B97F4A7C15))
        indices = indices[np.random.default_rng(seed).permutation(len(indices))]
        for offset in range(0, len(indices), POINTS_PER_BLOCK):
            tiles.append((int(code), indices[offset : offset + POINTS_PER_BLOCK]))
    return voxel, minimum, maximum, codes, tiles


@torch.inference_mode()
def predict_complete_cloud(
    model,
    raw_path: Path,
    relative: str,
    cache_root: Path,
    device: torch.device,
    eval_batch_size: int,
) -> dict:
    voxel_path, inverse_path, _ = build_eval_cache(raw_path, relative, cache_root)
    voxel, minimum, maximum, _, tiles = eval_tiles(voxel_path, relative, cache_root)
    probability = np.zeros((len(voxel), NUM_CLASSES), dtype=np.float32)
    covered = np.zeros(len(voxel), dtype=np.uint8)
    model.eval()
    for start in range(0, len(tiles), eval_batch_size):
        batch = tiles[start : start + eval_batch_size]
        feature_parts = []
        original_counts = []
        for code, indices in batch:
            original_count = len(indices)
            if original_count < POINTS_PER_BLOCK:
                model_indices = np.resize(indices, POINTS_PER_BLOCK)
            else:
                model_indices = indices
            sampled = np.asarray(voxel[model_indices], dtype=np.float32)
            feature_parts.append(make_features(sampled, minimum, maximum, code, BLOCK_SIZE).T)
            original_counts.append(original_count)
        tensor = torch.from_numpy(np.stack(feature_parts)).to(device, non_blocking=True)
        logits = model(tensor).float()
        if not torch.isfinite(logits).all():
            raise FloatingPointError(f"Non-finite logits while evaluating {raw_path}")
        batch_probability = torch.softmax(logits, dim=1).transpose(1, 2).cpu().numpy()
        for item, (_, indices) in enumerate(batch):
            valid = original_counts[item]
            probability[indices] = batch_probability[item, :valid]
            covered[indices] += 1
        del tensor, logits, batch_probability
    if np.any(covered != 1):
        raise RuntimeError(
            f"Incomplete voxel coverage for {raw_path}: "
            f"missing={(covered == 0).sum()}, repeated={(covered > 1).sum()}"
        )
    return {
        "voxel_probability": probability,
        "inverse_path": inverse_path,
        "voxels": len(voxel),
        "tiles": len(tiles),
    }


def update_raw_metrics(
    raw: np.ndarray,
    inverse: np.ndarray,
    voxel_probability: np.ndarray,
    ap: StreamingAP,
    return_prediction: bool,
    chunk_size: int = 1_000_000,
) -> tuple[np.ndarray, np.ndarray | None]:
    matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    full_prediction = np.empty(len(raw), dtype=np.uint8) if return_prediction else None
    for start in range(0, len(raw), chunk_size):
        stop = min(start + chunk_size, len(raw))
        target = np.asarray(raw[start:stop, 4], dtype=np.uint8)
        probabilities = voxel_probability[np.asarray(inverse[start:stop], dtype=np.int64)]
        prediction = probabilities.argmax(axis=1).astype(np.uint8)
        matrix += confusion(prediction, target)
        ap.update(probabilities, target)
        if full_prediction is not None:
            full_prediction[start:stop] = prediction
    return matrix, full_prediction


def write_prediction_ply(path: Path, raw: np.ndarray, prediction: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dtype = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
        ("gt_label", "u1"), ("pred_label", "u1"),
    ])
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(raw)}\nproperty float x\nproperty float y\n"
        "property float z\nproperty float intensity\nproperty uchar red\n"
        "property uchar green\nproperty uchar blue\nproperty uchar gt_label\n"
        "property uchar pred_label\nend_header\n"
    ).encode("ascii")
    with path.open("wb") as stream:
        stream.write(header)
        for start in range(0, len(raw), 1_000_000):
            stop = min(start + 1_000_000, len(raw))
            output = np.empty(stop - start, dtype=dtype)
            output["x"] = raw[start:stop, 0]
            output["y"] = raw[start:stop, 1]
            output["z"] = raw[start:stop, 2]
            output["intensity"] = raw[start:stop, 3]
            color = COLORS[prediction[start:stop]]
            output["red"], output["green"], output["blue"] = color.T
            output["gt_label"] = raw[start:stop, 4].astype(np.uint8)
            output["pred_label"] = prediction[start:stop]
            output.tofile(stream)


def write_comparison_png(path: Path, raw: np.ndarray, prediction: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(raw[:, 0], dtype=np.float32)
    y = np.asarray(raw[:, 1], dtype=np.float32)
    columns = np.rint((x - x.min()) / 0.005).astype(np.int32)
    rows = np.rint((y - y.min()) / 0.005).astype(np.int32)
    height, width = int(rows.max()) + 1, int(columns.max()) + 1
    valid = (rows >= 0) & (columns >= 0) & (rows < height) & (columns < width)
    rows, columns = rows[valid], columns[valid]
    luminance = np.zeros((height, width), dtype=np.float32)
    luminance[rows, columns] = np.asarray(raw[valid, 3], dtype=np.float32)
    positive = luminance[luminance > 0]
    top = max(float(np.percentile(positive, 99)) if positive.size else 1.0, 1.0)
    gray = np.clip(luminance / top * 255.0, 0, 255).astype(np.uint8)
    image = np.repeat(gray[:, :, None], 3, axis=2)
    ground_truth = np.zeros_like(image)
    predicted = np.zeros_like(image)
    target = np.asarray(raw[valid, 4], dtype=np.uint8)
    ground_truth[rows, columns] = COLORS[target]
    predicted[rows, columns] = COLORS[prediction[valid]]
    error = image.copy()
    wrong = target != prediction[valid]
    error[rows[wrong], columns[wrong]] = np.asarray([255, 0, 255], dtype=np.uint8)
    Image.fromarray(np.concatenate((image, ground_truth, predicted, error), axis=1)).save(path)


def evaluate_paths(
    model,
    raw_paths: list[Path],
    relative_paths: list[str],
    cache_root: str | Path,
    device: torch.device,
    description: str,
    eval_batch_size: int = 1,
    output_dir: Path | None = None,
) -> dict:
    cache_root = Path(cache_root)
    total_matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    total_ap = StreamingAP()
    sample_rows = []
    started_all = time.perf_counter()
    for raw_path, relative in tqdm(
        list(zip(raw_paths, relative_paths)), desc=description, dynamic_ncols=True
    ):
        started = time.perf_counter()
        result = predict_complete_cloud(
            model, raw_path, relative, cache_root, device, eval_batch_size
        )
        raw = np.load(raw_path, allow_pickle=False, mmap_mode="r")
        inverse = np.load(result["inverse_path"], allow_pickle=False, mmap_mode="r")
        sample_ap = StreamingAP()
        sample_matrix, prediction = update_raw_metrics(
            raw,
            inverse,
            result["voxel_probability"],
            sample_ap,
            return_prediction=output_dir is not None,
        )
        total_matrix += sample_matrix
        total_ap.merge(sample_ap)
        sample_metrics = confusion_metrics(sample_matrix)
        sample_ranking = sample_ap.compute()
        sample_id = relative.replace("\\", "__").replace("/", "__").removesuffix(".npy")
        sample_rows.append({
            "sample_id": sample_id,
            "raw_points": int(len(raw)),
            "voxels": int(result["voxels"]),
            "tiles": int(result["tiles"]),
            "oa": sample_metrics["oa"],
            "macc": sample_metrics["macc"],
            "miou": sample_metrics["miou"],
            "defect_miou": sample_metrics["defect_miou"],
            "map": sample_ranking["map"],
            "defect_map": sample_ranking["defect_map"],
            "seconds": float(time.perf_counter() - started),
        })
        if output_dir is not None and prediction is not None:
            write_prediction_ply(output_dir / "prediction_ply" / f"{sample_id}.ply", raw, prediction)
            write_comparison_png(output_dir / "comparison_png" / f"{sample_id}.png", raw, prediction)
    metrics = confusion_metrics(total_matrix)
    metrics.update(total_ap.compute())
    metrics["sample_rows"] = sample_rows
    metrics["evaluation_seconds"] = float(time.perf_counter() - started_all)
    return metrics


def save_evaluation_outputs(output_dir: Path, metrics: dict, metadata: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {**metadata, "metrics": serializable(
        {key: value for key, value in metrics.items() if key != "sample_rows"}
    )}
    (output_dir / "metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (output_dir / "per_sample_metrics.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as stream:
        fields = list(metrics["sample_rows"][0]) if metrics["sample_rows"] else []
        writer = csv.DictWriter(stream, fieldnames=fields)
        if fields:
            writer.writeheader()
            writer.writerows(metrics["sample_rows"])
    with (output_dir / "per_class_metrics.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["class_id", "class_name", "iou", "ap", "precision", "recall", "f1", "gt_ratio", "pred_ratio"])
        for class_index, class_name in enumerate(CLASS_NAMES):
            writer.writerow([
                class_index, class_name, metrics["iou_per_class"][class_index],
                metrics["ap_per_class"][class_index], metrics["precision_per_class"][class_index],
                metrics["recall_per_class"][class_index], metrics["f1_per_class"][class_index],
                metrics["gt_ratio_per_class"][class_index], metrics["pred_ratio_per_class"][class_index],
            ])
    np.savetxt(output_dir / "confusion_matrix.csv", metrics["confusion"], fmt="%d", delimiter=",")
    positions = np.arange(NUM_CLASSES)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].bar(positions, metrics["iou_per_class"], color="#4c78a8")
    axes[0].set_title(f"IoU per class (mIoU={metrics['miou']:.2f}%)")
    axes[1].bar(positions, metrics["ap_per_class"], color="#f58518")
    axes[1].set_title(f"AP per class (mAP={metrics['map']:.2f}%)")
    for axis in axes:
        axis.set_xticks(positions, CLASS_NAMES, rotation=20)
        axis.set_ylim(0, 100)
        axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "iou_ap_per_class.png", dpi=180)
    plt.close(figure)
