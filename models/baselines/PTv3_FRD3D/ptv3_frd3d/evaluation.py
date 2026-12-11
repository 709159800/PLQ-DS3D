from __future__ import annotations

import gc
import time
from pathlib import Path

import numpy as np
import torch
import spconv.pytorch as spconv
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
    cloud_origin: np.ndarray,
    cleanup_interval: int,
    cleanup_threshold: float,
    cleanup_state: dict,
) -> np.ndarray:
    count = len(cached)
    probabilities = np.empty((count, len(CLASS_NAMES)), dtype=np.float32)
    starts = list(range(0, count, int(chunk_points)))
    for group_start in range(0, len(starts), int(physical_batch)):
        samples = []
        ranges = []
        for start in starts[group_start : group_start + int(physical_batch)]:
            stop = min(start + int(chunk_points), count)
            samples.append(prepare_eval_fragment(cached[start:stop], cloud_origin))
            ranges.append((start, stop))
        batch = collate_clouds(samples)
        data = {
            "coord": batch["coord"].to(device, non_blocking=True),
            "grid_coord": batch["grid_coord"].to(device, non_blocking=True),
            "feat": batch["feat"].to(device, non_blocking=True),
            "offset": batch["offset"].to(device, non_blocking=True),
        }
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(data)
        batch_probability = torch.softmax(logits.float(), dim=1).detach().cpu().numpy()
        cursor = 0
        for start, stop in ranges:
            length = stop - start
            probabilities[start:stop] = batch_probability[cursor : cursor + length]
            cursor += length
        del data, logits, batch_probability, batch
        cleanup_state["val_batches"] += 1
        if cleanup_interval > 0 and cleanup_state["val_batches"] % cleanup_interval == 0:
            total = torch.cuda.get_device_properties(device).total_memory
            reserved_before = torch.cuda.memory_reserved(device)
            if reserved_before / total >= cleanup_threshold:
                gc.collect()
                torch.cuda.empty_cache()
                cleanup_state["threshold_cleanups"] += 1
                cleanup_state["released_bytes"] += max(
                    0, reserved_before - torch.cuda.memory_reserved(device)
                )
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
    cache_cleanup_interval: int = 5,
    cache_cleanup_threshold: float = 0.75,
    cleanup_after_cloud: bool = True,
) -> dict:
    relative_files = read_manifest(manifest)
    if limit > 0:
        relative_files = relative_files[:limit]
    raw_root = Path(raw_root)
    cache_root = Path(cache_root)
    inverse_root = Path(inverse_root)
    accumulator = MetricAccumulator(CLASS_NAMES)
    cleanup_state = {
        "val_batches": 0,
        "threshold_cleanups": 0,
        "cloud_cleanups": 0,
        "released_bytes": 0,
    }
    started = time.perf_counter()
    model.eval()
    # Windows spconv 2.x needs training-mode convolution kernels even during
    # inference for several thin FRD3D spatial shapes.  Only spconv modules
    # are toggled; normalization/dropout remain in deterministic eval mode.
    for module in model.modules():
        if spconv.modules.is_spconv_module(module):
            module.train(True)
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
        cloud_origin = np.asarray(cached[:, :3]).min(axis=0).astype(np.float32)
        voxel_probability = _predict_voxel_cloud(
            model,
            cached,
            device,
            chunk_points=chunk_points,
            physical_batch=physical_batch,
            use_amp=use_amp,
            cloud_origin=cloud_origin,
            cleanup_interval=cache_cleanup_interval,
            cleanup_threshold=cache_cleanup_threshold,
            cleanup_state=cleanup_state,
        )
        for start in range(0, len(raw), 1_000_000):
            stop = min(start + 1_000_000, len(raw))
            truth = np.rint(raw[start:stop, 4]).astype(np.int64, copy=False)
            raw_probability = voxel_probability[np.asarray(inverse[start:stop], dtype=np.int64)]
            accumulator.update(truth, raw_probability)
        del voxel_probability, raw, cached, inverse
        if cleanup_after_cloud:
            # This is a safe boundary: the cloud probabilities have already
            # been accumulated on CPU and no CUDA tensor from this cloud is live.
            reserved_before = torch.cuda.memory_reserved(device)
            gc.collect()
            torch.cuda.empty_cache()
            cleanup_state["cloud_cleanups"] += 1
            cleanup_state["released_bytes"] += max(
                0, reserved_before - torch.cuda.memory_reserved(device)
            )
    metrics = accumulator.compute()
    metrics["elapsed_seconds"] = float(time.perf_counter() - started)
    metrics["complete_raw_clouds"] = len(relative_files)
    metrics["val_cuda_batches"] = int(cleanup_state["val_batches"])
    metrics["val_cuda_threshold_cleanups"] = int(cleanup_state["threshold_cleanups"])
    metrics["val_cuda_cloud_cleanups"] = int(cleanup_state["cloud_cleanups"])
    metrics["val_cuda_released_gib"] = float(cleanup_state["released_bytes"] / 2**30)
    print(
        f"[FRD3D] Val CUDA cleanup summary: batches={cleanup_state['val_batches']} "
        f"threshold_cleanups={cleanup_state['threshold_cleanups']} "
        f"cloud_boundaries={cleanup_state['cloud_cleanups']} "
        f"released={cleanup_state['released_bytes'] / 2**30:.2f} GiB"
    )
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
