from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frd3d_oacnns.constants import CLASS_COLORS, CLASSES, DEFECT_INDICES
from frd3d_oacnns.memory import cleanup_cuda_cache

CLASS_NAMES = list(CLASSES)


def fnv_hash_vec(array: np.ndarray) -> np.ndarray:
    array = array.copy()
    array -= array.min(axis=0)
    array = array.astype(np.uint64, copy=False)
    result = np.full(len(array), np.uint64(14695981039346656037), dtype=np.uint64)
    for column in range(array.shape[1]):
        result *= np.uint64(1099511628211)
        result = np.bitwise_xor(result, array[:, column])
    return result


def voxelize_groups(coord: np.ndarray, voxel_size: float):
    discrete = np.floor(coord / voxel_size)
    key = fnv_hash_vec(discrete)
    index_sort = np.argsort(key)
    key_sort = key[index_sort]
    _, group_sorted, count = np.unique(key_sort, return_inverse=True, return_counts=True)
    return index_sort, group_sorted, count


def normalize_luminance(values: np.ndarray, p1: float, p99: float) -> np.ndarray:
    result = (values.astype(np.float32, copy=False) - p1) / (p99 - p1)
    return np.clip(result, 0.0, 1.0).astype(np.float32, copy=False)


def confusion_from_arrays(target: np.ndarray, prediction: np.ndarray, classes: int = 5) -> np.ndarray:
    encoded = target.astype(np.int64) * classes + prediction.astype(np.int64)
    return np.bincount(encoded, minlength=classes * classes).reshape(classes, classes)


def metrics_from_confusion(hist: np.ndarray) -> dict:
    tp = np.diag(hist).astype(np.float64)
    actual = hist.sum(axis=1).astype(np.float64)
    predicted = hist.sum(axis=0).astype(np.float64)
    union = actual + predicted - tp
    iou = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0) * 100.0
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0) * 100.0
    recall = np.divide(tp, actual, out=np.zeros_like(tp), where=actual > 0) * 100.0
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros_like(tp),
        where=(precision + recall) > 0,
    )
    return {
        "oa": float(tp.sum() / max(hist.sum(), 1) * 100.0),
        "macc": float(np.mean(recall)),
        "miou": float(np.mean(iou)),
        "defect_miou": float(np.mean(iou[DEFECT_INDICES])),
        "macro_f1": float(np.mean(f1)),
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


class StreamingAP:
    def __init__(self, classes: int = 5, bins: int = 4096):
        self.classes = classes
        self.bins = bins
        self.positive = np.zeros((classes, bins), dtype=np.int64)
        self.negative = np.zeros((classes, bins), dtype=np.int64)

    def update(self, probabilities: np.ndarray, targets: np.ndarray):
        bin_index = np.minimum(
            (probabilities * (self.bins - 1)).astype(np.int64), self.bins - 1
        )
        for class_id in range(self.classes):
            positive = targets == class_id
            self.positive[class_id] += np.bincount(
                bin_index[positive, class_id], minlength=self.bins
            )
            self.negative[class_id] += np.bincount(
                bin_index[~positive, class_id], minlength=self.bins
            )

    def merge(self, other: "StreamingAP"):
        self.positive += other.positive
        self.negative += other.negative

    def compute(self) -> dict:
        aps = np.zeros(self.classes, dtype=np.float64)
        for class_id in range(self.classes):
            positives = self.positive[class_id, ::-1]
            negatives = self.negative[class_id, ::-1]
            tp = np.cumsum(positives, dtype=np.float64)
            fp = np.cumsum(negatives, dtype=np.float64)
            total = max(float(positives.sum()), 1.0)
            recall = tp / total
            precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
            delta = np.diff(np.concatenate(([0.0], recall)))
            aps[class_id] = float(np.sum(delta * precision) * 100.0)
        return {
            "aps": aps,
            "map": float(np.mean(aps)),
            "defect_map": float(np.mean(aps[DEFECT_INDICES])),
            "bins": self.bins,
        }


def voxelize_full(points: np.ndarray, voxel_size: float, p1: float, p99: float):
    xyz_raw = np.asarray(points[:, :3], dtype=np.float32)
    coord = xyz_raw.copy()
    coord -= coord.min(axis=0, keepdims=True)
    idx_sort, group_sorted, count = voxelize_groups(coord, voxel_size)
    starts = np.cumsum(np.insert(count, 0, 0))[:-1]
    representative = idx_sort[starts]
    voxel_coord = coord[representative].astype(np.float32, copy=False)
    voxel_feature = normalize_luminance(np.asarray(points[representative, 3]), p1, p99)[:, None]
    group_original = np.empty(len(points), dtype=np.int32)
    group_original[idx_sort] = group_sorted.astype(np.int32, copy=False)
    return voxel_coord, voxel_feature, group_original, representative


def spatial_blocks(coord: np.ndarray, max_points: int, tile_size: float = 1.5, stride: float = 1.25):
    x_min, y_min = coord[:, :2].min(axis=0)
    x_max, y_max = coord[:, :2].max(axis=0)
    x_starts = np.arange(x_min, max(x_min + 1e-6, x_max - tile_size) + stride, stride)
    y_starts = np.arange(y_min, max(y_min + 1e-6, y_max - tile_size) + stride, stride)
    x_starts = np.unique(np.append(x_starts, max(x_min, x_max - tile_size)))
    y_starts = np.unique(np.append(y_starts, max(y_min, y_max - tile_size)))
    y_order = np.argsort(coord[:, 1], kind="stable")
    y_sorted = coord[y_order, 1]
    blocks = []
    covered = np.zeros(len(coord), dtype=bool)
    for y0 in y_starts:
        lo = np.searchsorted(y_sorted, y0, side="left")
        hi = np.searchsorted(y_sorted, y0 + tile_size, side="right")
        band = y_order[lo:hi]
        if not band.size:
            continue
        band_x = coord[band, 0]
        for x0 in x_starts:
            indices = band[(band_x >= x0) & (band_x <= x0 + tile_size)]
            if not indices.size:
                continue
            order = np.lexsort((coord[indices, 0], coord[indices, 1]))
            indices = indices[order]
            for start in range(0, len(indices), max_points):
                part = indices[start : start + max_points]
                if part.size:
                    blocks.append(part)
                    covered[part] = True
    missing = np.flatnonzero(~covered)
    for start in range(0, len(missing), max_points):
        blocks.append(missing[start : start + max_points])
    return blocks


@torch.no_grad()
def predict_full_cloud(
    model,
    path: Path,
    voxel_size: float,
    voxel_max: int,
    p1: float,
    p99: float,
    device: torch.device,
    cache_cleanup: str = "auto",
):
    points = np.load(path, allow_pickle=False, mmap_mode="r")
    if points.ndim != 2 or points.shape[1] != 5:
        raise ValueError(f"Expected [N,5] in {path}, got {points.shape}")
    voxel_coord, voxel_feature, group_original, representative = voxelize_full(
        points, voxel_size, p1, p99
    )
    blocks = spatial_blocks(voxel_coord, voxel_max)
    probability_sum = np.zeros((len(voxel_coord), len(CLASS_NAMES)), dtype=np.float32)
    probability_count = np.zeros(len(voxel_coord), dtype=np.uint16)
    model.eval()
    for block_index, indices in enumerate(blocks, 1):
        original_count = len(indices)
        # OA-CNNs consumes unique occupied voxel coordinates.  Its model
        # pads only the empty sparse boundary when a border fragment is thin,
        # so no duplicate points are introduced here.
        indices_model = indices
        pos = voxel_coord[indices_model].copy()
        pos -= pos.min(axis=0, keepdims=True)
        grid = np.floor(pos / voxel_size).astype(np.int32)
        grid -= grid.min(axis=0, keepdims=True)
        x = voxel_feature[indices_model]
        data = {
            "grid_coord": torch.from_numpy(grid).to(device),
            "feat": torch.from_numpy(x).to(device),
            "offset": torch.tensor([len(grid)], dtype=torch.long, device=device),
        }
        try:
            logits = model(data)
        except Exception:
            unique_axes = [int(np.unique(grid[:, axis]).size) for axis in range(3)]
            print(
                f"[FRD3D] ERROR sparse block | cloud={path} | block={block_index}/{len(blocks)} | "
                f"points={len(grid)} | grid_min={grid.min(axis=0).tolist()} | "
                f"grid_max={grid.max(axis=0).tolist()} | unique_xyz={unique_axes}"
            )
            raise
        probabilities = torch.softmax(logits, dim=1).float().cpu().numpy()
        probability_sum[indices] += probabilities[:original_count]
        probability_count[indices] += 1
        del logits, data
    if np.any(probability_count == 0):
        raise RuntimeError(f"Uncovered voxels in {path}: {(probability_count == 0).sum()}")
    voxel_probabilities = probability_sum / probability_count[:, None]
    return points, voxel_probabilities, group_original, representative, len(blocks)


def update_raw_metrics(
    points: np.ndarray,
    voxel_probabilities: np.ndarray,
    group_original: np.ndarray,
    ap: StreamingAP,
    chunk_points: int = 1_000_000,
    return_prediction: bool = False,
):
    hist = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    prediction = np.empty(len(points), dtype=np.uint8) if return_prediction else None
    for start in range(0, len(points), chunk_points):
        stop = min(start + chunk_points, len(points))
        target = np.asarray(points[start:stop, 4], dtype=np.uint8)
        probabilities = voxel_probabilities[group_original[start:stop]]
        pred = probabilities.argmax(axis=1).astype(np.uint8)
        hist += confusion_from_arrays(target, pred)
        ap.update(probabilities, target)
        if prediction is not None:
            prediction[start:stop] = pred
    return hist, prediction


def write_prediction_ply(path: Path, points: np.ndarray, prediction: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    dtype = np.dtype(
        [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "<f4"),
         ("red", "u1"), ("green", "u1"), ("blue", "u1"), ("label", "u1")]
    )
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\nproperty float intensity\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar label\nend_header\n"
    ).encode("ascii")
    with path.open("wb") as stream:
        stream.write(header)
        chunk_size = 1_000_000
        for start in range(0, len(points), chunk_size):
            stop = min(start + chunk_size, len(points))
            out = np.empty(stop - start, dtype=dtype)
            out["x"] = points[start:stop, 0]
            out["y"] = points[start:stop, 1]
            out["z"] = points[start:stop, 2]
            out["intensity"] = points[start:stop, 3]
            colors = CLASS_COLORS[prediction[start:stop]]
            out["red"], out["green"], out["blue"] = colors[:, 0], colors[:, 1], colors[:, 2]
            out["label"] = prediction[start:stop]
            out.tofile(stream)


def write_error_ply(path: Path, points: np.ndarray, prediction: np.ndarray):
    target = np.asarray(points[:, 4], dtype=np.uint8)
    error = (target != prediction).astype(np.uint8)
    write_prediction_ply(path, points, error)


def write_comparison_png(path: Path, points: np.ndarray, prediction: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = 3000, 2400
    rows = np.rint(np.asarray(points[:, 1]) / 0.005).astype(np.int32)
    cols = np.rint(np.asarray(points[:, 0]) / 0.005).astype(np.int32)
    valid = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    rows, cols = rows[valid], cols[valid]
    raw_luminance = np.zeros((height, width), dtype=np.float32)
    raw_luminance[rows, cols] = np.asarray(points[valid, 3], dtype=np.float32)
    top = max(float(np.percentile(raw_luminance[raw_luminance > 0], 99)) if np.any(raw_luminance > 0) else 1.0, 1.0)
    gray = np.clip(raw_luminance / top * 255.0, 0, 255).astype(np.uint8)
    intensity_rgb = np.repeat(gray[:, :, None], 3, axis=2)
    gt_rgb = np.zeros((height, width, 3), dtype=np.uint8)
    pred_rgb = np.zeros((height, width, 3), dtype=np.uint8)
    target = np.asarray(points[valid, 4], dtype=np.uint8)
    gt_rgb[rows, cols] = CLASS_COLORS[target]
    pred_rgb[rows, cols] = CLASS_COLORS[prediction[valid]]
    error_rgb = intensity_rgb.copy()
    wrong = target != prediction[valid]
    error_rgb[rows[wrong], cols[wrong]] = np.asarray([255, 0, 255], dtype=np.uint8)
    panel = np.concatenate([intensity_rgb, gt_rgb, pred_rgb, error_rgb], axis=1)
    Image.fromarray(panel).save(path)


def evaluate_paths(
    model,
    paths: list[Path],
    sample_ids: list[str],
    voxel_size: float,
    voxel_max: int,
    p1: float,
    p99: float,
    device: torch.device,
    save_dir: Path | None = None,
    cache_cleanup: str = "auto",
):
    total_hist = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    total_ap = StreamingAP(len(CLASS_NAMES), bins=4096)
    rows = []
    start_all = time.perf_counter()
    cleanup_cuda_cache(device, "before complete-cloud evaluation", mode=cache_cleanup, force=True)
    for cloud_index, (path, sample_id) in enumerate(tqdm(list(zip(paths, sample_ids)), desc="FRD3D full clouds"), 1):
        started = time.perf_counter()
        points, voxel_probabilities, group_original, representative, blocks = predict_full_cloud(
            model, path, voxel_size, voxel_max, p1, p99, device, cache_cleanup
        )
        sample_ap = StreamingAP(len(CLASS_NAMES), bins=4096)
        hist, prediction = update_raw_metrics(
            points,
            voxel_probabilities,
            group_original,
            sample_ap,
            return_prediction=save_dir is not None,
        )
        total_hist += hist
        total_ap.merge(sample_ap)
        metrics = metrics_from_confusion(hist)
        ap_metrics = sample_ap.compute()
        elapsed = time.perf_counter() - started
        rows.append({
            "sample_id": sample_id,
            "points": int(len(points)),
            "voxels": int(len(representative)),
            "blocks": int(blocks),
            "seconds": elapsed,
            "oa": metrics["oa"],
            "macc": metrics["macc"],
            "miou": metrics["miou"],
            "defect_miou": metrics["defect_miou"],
            "map": ap_metrics["map"],
            "defect_map": ap_metrics["defect_map"],
        })
        if save_dir is not None:
            target = np.asarray(points[:, 4], dtype=np.uint8)
            write_prediction_ply(save_dir / "gt_ply" / f"{sample_id}__gt.ply", points, target)
            write_prediction_ply(save_dir / "pred_ply" / f"{sample_id}__pred.ply", points, prediction)
            write_error_ply(save_dir / "error_ply" / f"{sample_id}__error.ply", points, prediction)
            write_comparison_png(save_dir / "compare_png" / f"{sample_id}__compare.png", points, prediction)
        del points, voxel_probabilities, group_original, representative, prediction
        if cloud_index % 5 == 0:
            cleanup_cuda_cache(device, f"eval cloud {cloud_index}", mode=cache_cleanup)
        if cloud_index % 10 == 0:
            cleanup_cuda_cache(device, f"eval cloud {cloud_index} forced", mode=cache_cleanup, force=True)
    metrics = metrics_from_confusion(total_hist)
    ranking = total_ap.compute()
    cleanup_cuda_cache(device, "after complete-cloud evaluation", mode=cache_cleanup, force=True)
    return {
        "metrics": metrics,
        "ranking": ranking,
        "confusion": total_hist,
        "per_sample": rows,
        "seconds": time.perf_counter() - start_all,
    }


def json_ready(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_ready(item) for item in value]
    return value


def save_evaluation(result: dict, output: Path, metadata: dict):
    output.mkdir(parents=True, exist_ok=True)
    metrics = result["metrics"]
    ranking = result["ranking"]
    summary = {
        "protocol": "FRD3D_fixed152_v1",
        **metadata,
        "samples": len(result["per_sample"]),
        "seconds": result["seconds"],
        "oa": metrics["oa"],
        "macc": metrics["macc"],
        "miou": metrics["miou"],
        "defect_miou": metrics["defect_miou"],
        "macro_f1": metrics["macro_f1"],
        "map": ranking["map"],
        "defect_map": ranking["defect_map"],
        "ap_bins": ranking["bins"],
    }
    (output / "test_summary.json").write_text(
        json.dumps(json_ready(summary), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (output / "test_summary.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)
    per_class = []
    for class_id, name in enumerate(CLASS_NAMES):
        per_class.append({
            "class_id": class_id,
            "class_name": name,
            "iou": metrics["iou"][class_id],
            "precision": metrics["precision"][class_id],
            "recall": metrics["recall"][class_id],
            "f1": metrics["f1"][class_id],
            "ap": ranking["aps"][class_id],
        })
    with (output / "per_class_metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_class[0].keys()))
        writer.writeheader()
        writer.writerows(per_class)
    with (output / "per_sample_metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result["per_sample"][0].keys()))
        writer.writeheader()
        writer.writerows(result["per_sample"])
    np.savetxt(output / "confusion_matrix.csv", result["confusion"], fmt="%d", delimiter=",")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axis = plt.subplots(figsize=(7.2, 6.4))
    image = axis.imshow(result["confusion"], cmap="Blues")
    axis.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=35, ha="right")
    axis.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    axis.set_xlabel("Prediction")
    axis.set_ylabel("Ground truth")
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(output / "confusion_matrix.png", dpi=180)
    plt.close(figure)
    (output / "evaluation_manifest.json").write_text(
        json.dumps(json_ready(metadata), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def print_metrics(prefix: str, result: dict):
    m = result["metrics"]
    r = result["ranking"]
    print(
        f"{prefix} OA {m['oa']:.2f} mAcc {m['macc']:.2f} mIoU {m['miou']:.2f} "
        f"defect_mIoU {m['defect_miou']:.2f} mAP {r['map']:.2f} defect_mAP {r['defect_map']:.2f}"
    )
    with np.printoptions(precision=2, suppress=True):
        print(f"{prefix} IoU per class: {m['iou']}")
        print(f"{prefix} Precision per class: {m['precision']}")
        print(f"{prefix} Recall per class: {m['recall']}")
        print(f"{prefix} F1 per class: {m['f1']}")
        print(f"{prefix} AP per class: {r['aps']}")
