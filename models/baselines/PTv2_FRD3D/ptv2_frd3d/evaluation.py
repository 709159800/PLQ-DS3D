from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .constants import CLASS_NAMES, TRAIN_POINT_MAX
from .data import collate_clouds, prepare_eval_fragment, read_manifest
from .metrics import MetricAccumulator


def _predict_voxel_cloud(
    model,
    cached: np.ndarray,
    device: torch.device,
    chunk_points: int,
    physical_batch: int,
    use_amp: bool,
) -> np.ndarray:
    count = len(cached)
    probabilities = np.empty((count, len(CLASS_NAMES)), dtype=np.float32)
    starts = list(range(0, count, int(chunk_points)))
    for group_start in range(0, len(starts), int(physical_batch)):
        samples = []
        ranges = []
        for start in starts[group_start : group_start + int(physical_batch)]:
            stop = min(start + int(chunk_points), count)
            samples.append(prepare_eval_fragment(cached[start:stop]))
            ranges.append((start, stop))
        batch = collate_clouds(samples)
        data = {
            "coord": batch["coord"].to(device, non_blocking=True),
            "feat": batch["feat"].to(device, non_blocking=True),
            "offset": batch["offset"].to(device, non_blocking=True),
        }
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(data)
        batch_probability = torch.softmax(logits.float(), dim=1).cpu().numpy()
        cursor = 0
        for start, stop in ranges:
            length = stop - start
            probabilities[start:stop] = batch_probability[cursor : cursor + length]
            cursor += length
        del data, logits, batch_probability, batch
    return probabilities


@torch.inference_mode()
def evaluate_complete_split(
    model,
    manifest: str | Path,
    raw_root: str | Path,
    cache_root: str | Path,
    inverse_root: str | Path,
    device: torch.device,
    chunk_points: int = TRAIN_POINT_MAX,
    physical_batch: int = 3,
    use_amp: bool = True,
    description: str = "FRD3D complete Val-151",
    limit: int = 0,
) -> dict:
    relative_files = read_manifest(manifest)
    if limit > 0:
        relative_files = relative_files[:limit]
    raw_root = Path(raw_root)
    cache_root = Path(cache_root)
    inverse_root = Path(inverse_root)
    accumulator = MetricAccumulator(CLASS_NAMES)
    started = time.perf_counter()
    model.eval()
    progress = tqdm(relative_files, desc=description, dynamic_ncols=True, unit="cloud")
    for relative in progress:
        raw_path = raw_root / relative
        cached_path = cache_root / relative
        inverse_path = inverse_root / relative
        if not raw_path.is_file() or not cached_path.is_file() or not inverse_path.is_file():
            raise FileNotFoundError(
                f"Complete-evaluation input missing: {raw_path} / {cached_path} / {inverse_path}"
            )
        raw = np.load(raw_path, mmap_mode="r", allow_pickle=False)
        cached = np.load(cached_path, mmap_mode="r", allow_pickle=False)
        inverse = np.load(inverse_path, mmap_mode="r", allow_pickle=False)
        voxel_probability = _predict_voxel_cloud(
            model,
            cached,
            device,
            chunk_points=chunk_points,
            physical_batch=physical_batch,
            use_amp=use_amp,
        )
        for start in range(0, len(raw), 1_000_000):
            stop = min(start + 1_000_000, len(raw))
            truth = np.rint(raw[start:stop, 4]).astype(np.int64, copy=False)
            raw_probability = voxel_probability[np.asarray(inverse[start:stop], dtype=np.int64)]
            accumulator.update(truth, raw_probability)
        del voxel_probability, raw, cached, inverse
    metrics = accumulator.compute()
    metrics["elapsed_seconds"] = float(time.perf_counter() - started)
    metrics["complete_raw_clouds"] = len(relative_files)
    return metrics


def print_metrics(prefix: str, metrics: dict) -> None:
    print(
        f"{prefix} OA {metrics['oa']:.2f} mAcc {metrics['macc']:.2f} "
        f"mIoU {metrics['miou']:.2f} defect_mIoU {metrics['defect_miou']:.2f} "
        f"mAP {metrics['map']:.2f} defect_mAP {metrics['defect_map']:.2f} "
        f"defect_union_F1 {metrics['union_defect_f1']:.2f}"
    )
    for key, label in (
        ("iou_per_class", "IoU"),
        ("ap_per_class", "AP"),
        ("precision_per_class", "Precision"),
        ("recall_per_class", "Recall"),
        ("f1_per_class", "F1"),
        ("gt_ratio_per_class", "GT ratio"),
        ("pred_ratio_per_class", "Pred ratio"),
    ):
        print(f"{prefix} {label} per class: {np.round(metrics[key], 2)}")
