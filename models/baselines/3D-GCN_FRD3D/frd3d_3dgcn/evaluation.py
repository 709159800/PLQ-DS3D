from __future__ import annotations

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from .constants import CLASS_COLORS, CLASSES, DEFECT_INDICES, NUM_CLASSES
from .metrics import confusion, confusion_metrics


class StreamingAP:
    def __init__(self, classes: int = NUM_CLASSES, bins: int = 4096):
        self.classes = classes
        self.bins = bins
        self.positive = np.zeros((classes, bins), dtype=np.int64)
        self.negative = np.zeros((classes, bins), dtype=np.int64)

    def update(self, probabilities: np.ndarray, target: np.ndarray) -> None:
        indices = np.minimum((probabilities * (self.bins - 1)).astype(np.int64), self.bins - 1)
        for class_id in range(self.classes):
            positive = target == class_id
            self.positive[class_id] += np.bincount(indices[positive, class_id], minlength=self.bins)
            self.negative[class_id] += np.bincount(indices[~positive, class_id], minlength=self.bins)

    def compute(self) -> dict:
        aps = np.zeros(self.classes, dtype=np.float64)
        for class_id in range(self.classes):
            pos = self.positive[class_id, ::-1]
            neg = self.negative[class_id, ::-1]
            tp = np.cumsum(pos, dtype=np.float64)
            fp = np.cumsum(neg, dtype=np.float64)
            recall = tp / max(float(pos.sum()), 1.0)
            precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
            aps[class_id] = np.sum(np.diff(np.concatenate(([0.0], recall))) * precision) * 100.0
        return {"aps": aps, "map": float(np.mean(aps)), "defect_map": float(np.mean(aps[DEFECT_INDICES]))}


def _fnv_hash(grid: np.ndarray) -> np.ndarray:
    values = grid.astype(np.int64, copy=True)
    values -= values.min(0)
    values = values.astype(np.uint64, copy=False)
    keys = np.full(len(values), np.uint64(14695981039346656037), dtype=np.uint64)
    for column in range(values.shape[1]):
        keys *= np.uint64(1099511628211)
        keys = np.bitwise_xor(keys, values[:, column])
    return keys


def voxelize_full(points: np.ndarray, voxel_size: float):
    xyz = np.asarray(points[:, :3], dtype=np.float32)
    shifted = xyz - xyz.min(0, keepdims=True)
    grid = np.floor(shifted / voxel_size).astype(np.int32)
    keys = _fnv_hash(grid)
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    _, starts, inverse_sorted = np.unique(sorted_keys, return_index=True, return_inverse=True)
    representative = order[starts]
    inverse = np.empty(len(points), dtype=np.int32)
    inverse[order] = inverse_sorted.astype(np.int32, copy=False)
    return shifted[representative].astype(np.float32, copy=False), inverse, representative


def dense_blocks(coord: np.ndarray, point_count: int, core_points: int):
    # Primary Y then X ordering keeps each dense block spatially local on the
    # line-scan surface while deterministically covering every occupied voxel.
    ordered = np.lexsort((coord[:, 2], coord[:, 0], coord[:, 1]))
    for core_start in range(0, len(ordered), core_points):
        core_end = min(core_start + core_points, len(ordered))
        core_length = core_end - core_start
        extra = point_count - core_length
        start = max(0, core_start - extra // 2)
        stop = min(len(ordered), core_end + extra - (core_start - start))
        start = max(0, start - (point_count - (stop - start)))
        window = ordered[start:stop]
        model_indices = np.resize(window, point_count)
        xyz = coord[model_indices].copy()
        xyz -= xyz[: len(window)].mean(0, keepdims=True)
        local_core = np.arange(core_start - start, core_end - start, dtype=np.int64)
        yield xyz.astype(np.float32, copy=False), ordered[core_start:core_end], local_core


@torch.inference_mode()
def predict_full_cloud(model, path: Path, voxel_size: float, point_count: int, core_points: int, batch_size: int, device: torch.device):
    points = np.load(path, allow_pickle=False, mmap_mode="r")
    if points.ndim != 2 or points.shape[1] != 5:
        raise ValueError(f"Expected [N,5], got {points.shape}: {path}")
    voxel_coord, raw_to_voxel, representative = voxelize_full(points, voxel_size)
    probability = np.empty((len(voxel_coord), NUM_CLASSES), dtype=np.float32)
    blocks = list(dense_blocks(voxel_coord, point_count, core_points))
    model.eval()
    for start in range(0, len(blocks), batch_size):
        group = blocks[start : start + batch_size]
        xyz = torch.from_numpy(np.stack([item[0] for item in group])).to(device)
        logits = model(xyz)
        probs = torch.softmax(logits, dim=-1).float().cpu().numpy()
        for batch_index, (_, core, local) in enumerate(group):
            probability[core] = probs[batch_index, local]
    return points, probability, raw_to_voxel, representative, len(blocks)


def evaluate_paths(
    model,
    paths: list[Path],
    sample_ids: list[str],
    voxel_size: float,
    point_count: int,
    core_points: int,
    batch_size: int,
    device: torch.device,
    output_dir: Path | None = None,
    save_ply: bool = False,
    save_probabilities: bool = False,
    save_previews: bool = False,
) -> dict:
    hist = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    ap = StreamingAP()
    rows = []
    started_all = time.perf_counter()
    for path, sample_id in tqdm(list(zip(paths, sample_ids)), desc="FRD3D fixed Test-152", dynamic_ncols=True):
        started = time.perf_counter()
        points, voxel_probability, raw_to_voxel, representative, blocks = predict_full_cloud(
            model, path, voxel_size, point_count, core_points, batch_size, device
        )
        raw_probability = None
        target_all = None
        prediction_all = None
        if output_dir is not None and (save_ply or save_probabilities or save_previews):
            target_all = np.asarray(points[:, 4], dtype=np.uint8)
            raw_probability = voxel_probability[raw_to_voxel]
            prediction_all = raw_probability.argmax(1).astype(np.uint8)
            confidence = raw_probability.max(1)
            xyz = np.asarray(points[:, :3], dtype=np.float32)
            if save_probabilities:
                probability_dir = output_dir / "probabilities"
                probability_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    probability_dir / f"{sample_id}.npz",
                    probabilities=raw_probability,
                    prediction=prediction_all,
                    ground_truth=target_all,
                )
            if save_ply:
                error_rgb = np.where(
                    (prediction_all != target_all)[:, None],
                    np.asarray([230, 40, 40], dtype=np.uint8),
                    np.asarray([55, 180, 75], dtype=np.uint8),
                )
                for folder, rgb in (
                    ("gt_label_color", CLASS_COLORS[target_all]),
                    ("pred_label_color", CLASS_COLORS[prediction_all]),
                    ("error_color", error_rgb),
                ):
                    write_result_ply(
                        output_dir / folder / f"{sample_id}.ply",
                        xyz,
                        rgb,
                        target_all,
                        prediction_all,
                        confidence,
                    )
            if save_previews:
                save_projection_png(
                    output_dir / "preview_png" / f"{sample_id}.png",
                    xyz,
                    target_all,
                    prediction_all,
                )
        sample_hist = np.zeros_like(hist)
        for chunk_start in range(0, len(points), 1_000_000):
            chunk_stop = min(chunk_start + 1_000_000, len(points))
            if raw_probability is None:
                target = np.asarray(points[chunk_start:chunk_stop, 4], dtype=np.uint8)
                probabilities = voxel_probability[raw_to_voxel[chunk_start:chunk_stop]]
            else:
                target = target_all[chunk_start:chunk_stop]
                probabilities = raw_probability[chunk_start:chunk_stop]
            pred = probabilities.argmax(1).astype(np.uint8)
            sample_hist += confusion(pred, target)
            ap.update(probabilities, target)
        hist += sample_hist
        sample_metrics = confusion_metrics(sample_hist)
        rows.append({
            "sample_id": sample_id,
            "raw_points": int(len(points)),
            "occupied_voxels": int(len(representative)),
            "blocks": int(blocks),
            "seconds": time.perf_counter() - started,
            "miou": sample_metrics["miou"],
            "defect_miou": sample_metrics["defect_miou"],
        })
        del raw_probability, target_all, prediction_all
        if device.type == "cuda":
            torch.cuda.empty_cache()
    result = confusion_metrics(hist)
    result.update(ap.compute())
    result.update(hist=hist, sample_rows=rows, seconds=time.perf_counter() - started_all)
    return result


def write_result_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray, target: np.ndarray, prediction: np.ndarray, confidence: np.ndarray) -> None:
    """Write a labelled prediction PLY compatible with the other FRD3D baselines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    dtype = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
        ("gt_label", "u1"), ("pred_label", "u1"),
        ("correct", "u1"), ("confidence", "<f4"),
    ])
    vertex = np.empty(len(xyz), dtype=dtype)
    vertex["x"], vertex["y"], vertex["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    vertex["red"], vertex["green"], vertex["blue"] = np.asarray(rgb, dtype=np.uint8).T
    vertex["gt_label"] = np.asarray(target, dtype=np.uint8)
    vertex["pred_label"] = np.asarray(prediction, dtype=np.uint8)
    vertex["correct"] = (target == prediction).astype(np.uint8)
    vertex["confidence"] = np.asarray(confidence, dtype=np.float32)
    header = "\n".join([
        "ply", "format binary_little_endian 1.0", f"element vertex {len(xyz)}",
        "property float x", "property float y", "property float z",
        "property uchar red", "property uchar green", "property uchar blue",
        "property uchar gt_label", "property uchar pred_label", "property uchar correct",
        "property float confidence", "end_header", "",
    ])
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        vertex.tofile(stream)


def save_projection_png(path: Path, xyz: np.ndarray, target: np.ndarray, prediction: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    selected = np.linspace(0, len(xyz) - 1, 50_000, dtype=np.int64) if len(xyz) > 50_000 else np.arange(len(xyz))
    coord, truth, pred = xyz[selected], target[selected], prediction[selected]
    error_rgb = np.where((truth != pred)[:, None], np.asarray([230, 40, 40], dtype=np.uint8), np.asarray([55, 180, 75], dtype=np.uint8))
    panels = (("Ground truth", CLASS_COLORS[truth]), ("Prediction", CLASS_COLORS[pred]), ("Correct / Error", error_rgb))
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for axis, (title, rgb) in zip(axes, panels):
        axis.scatter(coord[:, 0], coord[:, 1], c=rgb.astype(np.float32) / 255.0, s=0.35, linewidths=0, rasterized=True)
        axis.set_title(title)
        axis.set_aspect("equal", adjustable="box")
        axis.set_axis_off()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def split_paths(data_root: Path, split_root: Path, filename: str, read_split) -> tuple[list[Path], list[str]]:
    relatives = read_split(split_root, filename)
    return [data_root / relative for relative in relatives], [Path(relative).stem for relative in relatives]
