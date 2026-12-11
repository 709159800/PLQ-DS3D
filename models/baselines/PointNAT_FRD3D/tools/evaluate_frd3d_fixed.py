from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pointnat_frd3d.constants import (  # noqa: E402
    CLASS_NAMES,
    COLORS,
    DATA_ROOT,
    DEFECT_INDICES,
    POINT_COUNT,
    SPLIT_ROOT,
)
from pointnat_frd3d.data import align_xyz, read_split  # noqa: E402
from pointnat_frd3d.metrics import confusion, confusion_metrics  # noqa: E402
from pointnat_frd3d.model import PointNATSemanticSeg, parameter_count  # noqa: E402
from pointnat_frd3d.reporting import format_duration  # noqa: E402


class StreamingAP:
    """Accumulate per-class AP without retaining all raw-point scores."""

    def __init__(self, classes: int, bins: int = 4096):
        self.classes = int(classes)
        self.bins = int(bins)
        self.positive = np.zeros((self.classes, self.bins), dtype=np.int64)
        self.negative = np.zeros((self.classes, self.bins), dtype=np.int64)

    def update(self, probability: np.ndarray, target: np.ndarray) -> None:
        probability = np.asarray(probability, dtype=np.float32)
        target = np.asarray(target, dtype=np.int64)
        bins = np.minimum(
            (np.clip(probability, 0.0, 1.0) * (self.bins - 1)).astype(np.int64),
            self.bins - 1,
        )
        for class_id in range(self.classes):
            positive = target == class_id
            self.positive[class_id] += np.bincount(
                bins[positive, class_id], minlength=self.bins
            )
            self.negative[class_id] += np.bincount(
                bins[~positive, class_id], minlength=self.bins
            )

    def compute(self) -> np.ndarray:
        ap = np.zeros(self.classes, dtype=np.float64)
        for class_id in range(self.classes):
            positive = self.positive[class_id, ::-1]
            negative = self.negative[class_id, ::-1]
            true_positive = np.cumsum(positive, dtype=np.float64)
            false_positive = np.cumsum(negative, dtype=np.float64)
            recall = true_positive / max(float(positive.sum()), 1.0)
            precision = np.divide(
                true_positive,
                true_positive + false_positive,
                out=np.zeros_like(true_positive),
                where=(true_positive + false_positive) > 0,
            )
            ap[class_id] = (
                np.sum(np.diff(np.concatenate(([0.0], recall))) * precision) * 100.0
            )
        return ap


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def spatial_blocks(coordinates: np.ndarray, max_points: int = POINT_COUNT):
    """Return deterministic, spatially ordered blocks used during validation."""

    order = np.lexsort(
        (coordinates[:, 2], coordinates[:, 1], coordinates[:, 0])
    )
    if len(order) <= max_points:
        return [np.resize(order, max_points)]
    stride = max(1, max_points // 2)
    starts = list(range(0, len(order) - max_points + 1, stride))
    final = len(order) - max_points
    if starts[-1] != final:
        starts.append(final)
    return [order[start : start + max_points] for start in starts]


def serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, dict):
        return {key: serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [serializable(item) for item in value]
    return value


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fixed FRD3D Test-152 evaluation for PointNAT"
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--data-root", default=DATA_ROOT)
    parser.add_argument("--split-root", default=SPLIT_ROOT)
    parser.add_argument(
        "--cache-root",
        default=r"__BASELINES_ROOT__/AGConv_FRD3D/data_cache/voxel001_v1",
        help="Cache base containing test/ and test_inverse/",
    )
    parser.add_argument("--eval-batch-size", type=int, default=15)
    parser.add_argument("--limit", type=int, default=0, help="Smoke-test limit; 0 evaluates all 152 clouds")
    parser.add_argument("--out-dir", default="")
    parser.add_argument(
        "--no-visuals",
        action="store_true",
        help="Skip the standard gt/pred/error PLY and comparison PNG exports",
    )
    parser.add_argument(
        "--save-probabilities",
        action="store_true",
        help="Save one compressed NPZ per cloud (uses substantial disk space)",
    )
    return parser.parse_args()


def load_model(checkpoint_path: Path, device: torch.device):
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = payload.get("model", payload)
    state = {
        key.removeprefix("module."): value
        for key, value in state.items()
    }
    model = PointNATSemanticSeg().to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, payload


@torch.inference_mode()
def evaluate_cloud(
    model,
    relative: str,
    data_root: Path,
    cache_root: Path,
    device: torch.device,
    eval_batch_size: int,
    save_path: Path | None = None,
):
    cache_path = cache_root / "test" / relative
    inverse_path = cache_root / "test_inverse" / relative
    raw_path = data_root / relative
    if not cache_path.is_file():
        raise FileNotFoundError(f"Missing test cache: {cache_path}")
    if not inverse_path.is_file():
        raise FileNotFoundError(f"Missing inverse map: {inverse_path}")
    if not raw_path.is_file():
        raise FileNotFoundError(f"Missing raw cloud: {raw_path}")

    voxel = np.load(cache_path, mmap_mode="r", allow_pickle=False)
    inverse = np.load(inverse_path, mmap_mode="r", allow_pickle=False)
    raw = np.load(raw_path, mmap_mode="r", allow_pickle=False)
    if voxel.ndim != 2 or voxel.shape[1] != 5:
        raise ValueError(f"Expected cached [V,5], got {voxel.shape}: {cache_path}")
    if raw.ndim != 2 or raw.shape[1] != 5:
        raise ValueError(f"Expected raw [N,5], got {raw.shape}: {raw_path}")
    if len(inverse) != len(raw):
        raise ValueError(f"Inverse length mismatch for {relative}: {len(inverse)} != {len(raw)}")
    if len(inverse) and (int(inverse.min()) < 0 or int(inverse.max()) >= len(voxel)):
        raise ValueError(f"Inverse map index out of range for {relative}")

    coordinates = np.asarray(voxel[:, :3], dtype=np.float32)
    feature = np.asarray(voxel[:, 3:4], dtype=np.float32)
    probability_sum = np.zeros((len(voxel), len(CLASS_NAMES)), dtype=np.float32)
    count = np.zeros(len(voxel), dtype=np.uint16)
    blocks = spatial_blocks(coordinates)

    for group_start in range(0, len(blocks), max(1, eval_batch_size)):
        group = blocks[group_start : group_start + max(1, eval_batch_size)]
        position_np = np.stack(
            [align_xyz(coordinates[indices]) for indices in group], axis=0
        )
        feature_np = np.stack(
            [feature[indices].T.copy() for indices in group], axis=0
        )
        position = torch.from_numpy(position_np).to(device, non_blocking=True)
        feature_tensor = torch.from_numpy(feature_np).to(device, non_blocking=True)
        logits = model(position, feature_tensor)
        if logits.ndim != 3 or logits.shape[1] != len(CLASS_NAMES):
            raise ValueError(f"Unexpected PointNAT logits shape: {tuple(logits.shape)}")
        if not torch.isfinite(logits).all():
            raise FloatingPointError(f"Non-finite logits while evaluating {relative}")
        probabilities = (
            torch.softmax(logits, dim=1)
            .transpose(1, 2)
            .float()
            .cpu()
            .numpy()
        )
        for indices, probability in zip(group, probabilities):
            valid_count = min(len(voxel), len(indices))
            valid_indices = indices[:valid_count]
            probability_sum[valid_indices] += probability[:valid_count]
            count[valid_indices] += 1
        del position, feature_tensor, logits, probabilities, position_np, feature_np

    if not np.isfinite(probability_sum).all() or np.any(count == 0):
        raise FloatingPointError(f"Incomplete probabilities for {relative}")
    voxel_probability = probability_sum / np.maximum(count[:, None], 1)

    matrix = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    prediction_parts = []
    probability_parts = []
    target_parts = []
    for start in range(0, len(raw), 1_000_000):
        stop = min(start + 1_000_000, len(raw))
        target = np.asarray(raw[start:stop, 4], dtype=np.int64)
        probability = voxel_probability[np.asarray(inverse[start:stop], dtype=np.int64)]
        prediction = probability.argmax(axis=1).astype(np.int64, copy=False)
        if target.size and (target.min() < 0 or target.max() >= len(CLASS_NAMES)):
            raise ValueError(f"Label outside 0..{len(CLASS_NAMES)-1}: {raw_path}")
        matrix += confusion(prediction, target)
        prediction_parts.append(prediction)
        probability_parts.append(probability)
        target_parts.append(target)

    prediction = np.concatenate(prediction_parts) if prediction_parts else np.empty(0, dtype=np.int64)
    probabilities = np.concatenate(probability_parts) if probability_parts else np.empty((0, len(CLASS_NAMES)), dtype=np.float32)
    target = np.concatenate(target_parts) if target_parts else np.empty(0, dtype=np.int64)
    cloud_metrics = confusion_metrics(matrix)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            save_path,
            probabilities=probabilities.astype(np.float32, copy=False),
            prediction=prediction,
            ground_truth=target,
        )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return matrix, probabilities, target, prediction, cloud_metrics, int(len(voxel))


def write_prediction_ply(path: Path, points: np.ndarray, labels: np.ndarray) -> None:
    """Write the same binary colored PLY layout used by the other FRD3D baselines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("intensity", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
            ("label", "u1"),
        ]
    )
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\nproperty float intensity\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "property uchar label\nend_header\n"
    ).encode("ascii")
    labels = np.asarray(labels, dtype=np.uint8)
    with path.open("wb") as stream:
        stream.write(header)
        for start in range(0, len(points), 1_000_000):
            stop = min(start + 1_000_000, len(points))
            output = np.empty(stop - start, dtype=dtype)
            output["x"] = points[start:stop, 0]
            output["y"] = points[start:stop, 1]
            output["z"] = points[start:stop, 2]
            output["intensity"] = points[start:stop, 3]
            colors = COLORS[labels[start:stop]]
            output["red"] = colors[:, 0]
            output["green"] = colors[:, 1]
            output["blue"] = colors[:, 2]
            output["label"] = labels[start:stop]
            output.tofile(stream)


def write_error_ply(path: Path, points: np.ndarray, prediction: np.ndarray) -> None:
    target = np.asarray(points[:, 4], dtype=np.uint8)
    error = (target != np.asarray(prediction, dtype=np.uint8)).astype(np.uint8)
    write_prediction_ply(path, points, error)


def write_comparison_png(path: Path, points: np.ndarray, prediction: np.ndarray) -> None:
    """Save Original | Ground truth | Prediction | Error with the shared naming convention."""
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = 3000, 2400
    rows = np.rint(np.asarray(points[:, 1]) / 0.005).astype(np.int32)
    cols = np.rint(np.asarray(points[:, 0]) / 0.005).astype(np.int32)
    valid = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    rows, cols = rows[valid], cols[valid]
    raw_luminance = np.zeros((height, width), dtype=np.float32)
    raw_luminance[rows, cols] = np.asarray(points[valid, 3], dtype=np.float32)
    if np.any(raw_luminance > 0):
        top = max(float(np.percentile(raw_luminance[raw_luminance > 0], 99)), 1.0)
    else:
        top = 1.0
    gray = np.clip(raw_luminance / top * 255.0, 0, 255).astype(np.uint8)
    intensity_rgb = np.repeat(gray[:, :, None], 3, axis=2)
    gt_rgb = np.zeros((height, width, 3), dtype=np.uint8)
    pred_rgb = np.zeros((height, width, 3), dtype=np.uint8)
    target = np.asarray(points[valid, 4], dtype=np.uint8)
    pred = np.asarray(prediction, dtype=np.uint8)[valid]
    gt_rgb[rows, cols] = COLORS[target]
    pred_rgb[rows, cols] = COLORS[pred]
    error_rgb = intensity_rgb.copy()
    wrong = target != pred
    error_rgb[rows[wrong], cols[wrong]] = np.asarray([255, 0, 255], dtype=np.uint8)
    panel = np.concatenate([intensity_rgb, gt_rgb, pred_rgb, error_rgb], axis=1)
    Image.fromarray(panel).save(path)


def save_outputs(output_dir: Path, metrics: dict, metadata: dict, rows: list[dict]):
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(metadata)
    payload["metrics"] = serializable(
        {key: value for key, value in metrics.items() if key != "confusion"}
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["oa", "macc", "miou", "defect_miou", "map", "defect_map", "evaluation_seconds"]
        )
        writer.writerow(
            [
                metrics["oa"],
                metrics["macc"],
                metrics["miou"],
                metrics["defect_miou"],
                metrics["map"],
                metrics["defect_map"],
                metrics["evaluation_seconds"],
            ]
        )
    with (output_dir / "per_class_metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["class_id", "class_name", "iou", "precision", "recall", "f1", "ap", "gt_ratio", "pred_ratio"])
        for index, name in enumerate(CLASS_NAMES):
            writer.writerow(
                [
                    index,
                    name,
                    metrics["iou_per_class"][index],
                    metrics["precision_per_class"][index],
                    metrics["recall_per_class"][index],
                    metrics["f1_per_class"][index],
                    metrics["ap_per_class"][index],
                    metrics["gt_ratio_per_class"][index],
                    metrics["pred_ratio_per_class"][index],
                ]
            )
    with (output_dir / "per_cloud_metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        fields = list(rows[0].keys()) if rows else []
        writer = csv.DictWriter(stream, fieldnames=fields)
        if fields:
            writer.writeheader()
            writer.writerows(rows)
    np.savetxt(output_dir / "confusion_matrix.csv", metrics["confusion"], fmt="%d", delimiter=",")

    # Retain the original PointNAT metric files and additionally emit the
    # shared FRD3D filenames used by PointNeXt, SPUNet, KPConvX and OA-CNNs.
    summary = {
        "protocol": "FRD3D_fixed152_v1",
        **metadata,
        "samples": len(rows),
        "seconds": metrics["evaluation_seconds"],
        "oa": metrics["oa"],
        "macc": metrics["macc"],
        "miou": metrics["miou"],
        "defect_miou": metrics["defect_miou"],
        "macro_f1": float(np.mean(metrics["f1_per_class"])),
        "map": metrics["map"],
        "defect_map": metrics["defect_map"],
        "ap_bins": 4096,
    }
    (output_dir / "test_summary.json").write_text(
        json.dumps(serializable(summary), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with (output_dir / "test_summary.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)
    with (output_dir / "per_sample_metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        fields = list(rows[0].keys()) if rows else []
        writer = csv.DictWriter(stream, fieldnames=fields)
        if fields:
            writer.writeheader()
            writer.writerows(rows)
    (output_dir / "evaluation_manifest.json").write_text(
        json.dumps(serializable(metadata), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7.2, 6.4))
    image = axis.imshow(metrics["confusion"], cmap="Blues")
    axis.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=35, ha="right")
    axis.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    axis.set_xlabel("Prediction")
    axis.set_ylabel("Ground truth")
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(output_dir / "confusion_matrix.png", dpi=180)
    plt.close(figure)


def main():
    args = parse_args()
    if args.eval_batch_size < 1:
        raise ValueError("--eval-batch-size must be positive")
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for PointNAT FRD3D fixed testing")
    if args.gpu < 0 or args.gpu >= torch.cuda.device_count():
        raise ValueError(f"GPU index {args.gpu} is unavailable; count={torch.cuda.device_count()}")
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")

    split_root = Path(args.split_root).expanduser().resolve()
    data_root = Path(args.data_root).expanduser().resolve()
    cache_root = Path(args.cache_root).expanduser().resolve()
    marker = cache_root / "test" / "cache_complete.json"
    if not marker.is_file():
        raise FileNotFoundError(
            f"Complete Test-152 cache is missing: {marker}. "
            "Build it with AGConv_FRD3D/tools/build_eval_cache.py --split test first."
        )
    marker_payload = json.loads(marker.read_text(encoding="utf-8"))
    if not marker_payload.get("complete_split", False) or int(marker_payload.get("files", 0)) != 152:
        raise RuntimeError(f"Cache marker is not a complete Test-152 cache: {marker}")

    relative = read_split(split_root, "test.txt")
    if len(relative) != 152:
        raise RuntimeError(f"Expected 152 entries in test.txt, found {len(relative)}")
    if args.limit > 0:
        relative = relative[: args.limit]

    model, checkpoint = load_model(checkpoint_path, device)
    if args.out_dir:
        output_dir = Path(args.out_dir).expanduser().resolve()
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        output_dir = (
            ROOT
            / "test_results"
            / "fixed_152"
            / f"{checkpoint_path.parent.parent.name}__{checkpoint_path.stem}__{stamp}"
        )
    probability_dir = output_dir / "probabilities" if args.save_probabilities else None
    visual_dir = None if args.no_visuals else output_dir

    started = time.perf_counter()
    matrix = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    ranking = StreamingAP(len(CLASS_NAMES))
    rows = []
    for item in tqdm(relative, desc=f"PointNAT FRD3D fixed Test-{len(relative)}", dynamic_ncols=True):
        # Keep the category subdirectory in the optional output path so that
        # identically named files from different categories cannot overwrite
        # one another.
        save_path = (
            probability_dir / Path(item).with_suffix(".npz")
            if probability_dir is not None
            else None
        )
        sample_matrix, probabilities, target, prediction, sample_metrics, voxel_count = evaluate_cloud(
            model,
            item,
            data_root,
            cache_root,
            device,
            args.eval_batch_size,
            save_path=save_path,
        )
        matrix += sample_matrix
        ranking.update(probabilities, target)
        sample_id = Path(item).stem
        raw_points = int(len(target))
        rows.append(
            {
                "relative_path": item,
                "sample_id": sample_id,
                "raw_points": raw_points,
                "cached_voxels": voxel_count,
                "oa": sample_metrics["oa"],
                "macc": sample_metrics["macc"],
                "miou": sample_metrics["miou"],
                "defect_miou": sample_metrics["defect_miou"],
            }
        )
        if visual_dir is not None:
            raw = np.load(data_root / item, mmap_mode="r", allow_pickle=False)
            write_prediction_ply(
                visual_dir / "gt_ply" / f"{sample_id}__gt.ply",
                raw,
                target,
            )
            write_prediction_ply(
                visual_dir / "pred_ply" / f"{sample_id}__pred.ply",
                raw,
                prediction,
            )
            write_error_ply(
                visual_dir / "error_ply" / f"{sample_id}__error.ply",
                raw,
                prediction,
            )
            write_comparison_png(
                visual_dir / "compare_png" / f"{sample_id}__compare.png",
                raw,
                prediction,
            )
            del raw
        del probabilities, target, prediction

    metrics = confusion_metrics(matrix)
    ap = ranking.compute()
    metrics.update(
        {
            "ap_per_class": ap,
            "map": float(ap.mean()),
            "defect_map": float(ap[DEFECT_INDICES].mean()),
            "confusion": matrix,
            "evaluation_seconds": float(time.perf_counter() - started),
        }
    )
    metadata = {
        "model": "Official PointNAT semantic architecture adapted to FRD3D",
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "fixed_split": str(split_root / "test.txt"),
        "fixed_split_sha256": sha256(split_root / "test.txt"),
        "test_clouds": len(relative),
        "complete_test_split": len(relative) == 152,
        "cache_root": str(cache_root),
        "cache_marker": str(marker),
        "voxel_size_mm": 0.01,
        "point_count_per_block": POINT_COUNT,
        "block_overlap": 0.5,
        "inverse_mapped_to_all_raw_points": True,
        "model_parameters": parameter_count(model),
        "visuals_saved": not args.no_visuals,
    }
    save_outputs(output_dir, metrics, metadata, rows)
    print(
        f"[FRD3D] Fixed Test-{len(relative)} OA {metrics['oa']:.2f} "
        f"mAcc {metrics['macc']:.2f} mIoU {metrics['miou']:.2f} "
        f"defect_mIoU {metrics['defect_miou']:.2f} mAP {metrics['map']:.2f} "
        f"defect_mAP {metrics['defect_map']:.2f}"
    )
    print(f"[FRD3D] IoU per class: {np.round(metrics['iou_per_class'], 2)}")
    print(f"[FRD3D] AP per class: {np.round(metrics['ap_per_class'], 2)}")
    print(f"[FRD3D] Results: {output_dir}")
    print(f"[FRD3D] Evaluation time: {format_duration(metrics['evaluation_seconds'])}")


if __name__ == "__main__":
    main()
