from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch
from tqdm import tqdm

from .data import CLASS_NAMES
from .metrics import MetricAccumulator


def _read_manifest(path: Path) -> List[Path]:
    return [
        Path(line.strip().replace("\\", "/"))
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def _predict_voxel_cloud(
    model,
    cached: np.ndarray,
    device: torch.device,
    chunk_points: int,
    physical_batch: int,
) -> Tuple[np.ndarray, float]:
    count = len(cached)
    probabilities = np.empty((count, len(CLASS_NAMES)), dtype=np.float32)
    losses: List[float] = []
    starts = list(range(0, count, int(chunk_points)))
    with torch.inference_mode():
        for group_start in range(0, len(starts), int(physical_batch)):
            samples = []
            ranges = []
            for start in starts[group_start : group_start + int(physical_batch)]:
                stop = min(start + int(chunk_points), count)
                part = np.asarray(cached[start:stop], dtype=np.float32)
                samples.append(
                    {
                        "points": torch.from_numpy(part[:, :4].copy()).to(device),
                        "labels": torch.from_numpy(
                            part[:, 4].astype(np.int64, copy=True)
                        ).to(device),
                    }
                )
                ranges.append((start, stop))
            outputs = model(samples)
            for (start, stop), logits, inverse in zip(
                ranges, outputs["masks"], outputs["inverses"]
            ):
                raw_logits = logits.transpose(0, 1)[inverse]
                probabilities[start:stop] = (
                    raw_logits.sigmoid().float().cpu().numpy()
                )
    return probabilities, float(np.mean(losses)) if losses else 0.0


@torch.no_grad()
def evaluate_complete_split(
    model,
    manifest: Path,
    raw_root: Path,
    cache_root: Path,
    inverse_root: Path,
    device: torch.device,
    chunk_points: int = 120_000,
    physical_batch: int = 2,
    description: str = "FRD3D complete Val",
) -> Dict[str, object]:
    """Evaluate every raw point through the deterministic voxel inverse map."""

    paths = _read_manifest(Path(manifest))
    accumulator = MetricAccumulator(CLASS_NAMES)
    started = time.perf_counter()
    model.eval()
    progress = tqdm(paths, desc=description, dynamic_ncols=True, unit="cloud")
    for relative in progress:
        cached_path = Path(cache_root) / relative
        inverse_path = Path(inverse_root) / relative
        raw_path = Path(raw_root) / relative
        if not cached_path.is_file() or not inverse_path.is_file():
            raise FileNotFoundError(
                f"Complete evaluation cache missing: {cached_path} / {inverse_path}"
            )
        cached = np.load(cached_path, allow_pickle=False, mmap_mode="r")
        inverse = np.load(inverse_path, allow_pickle=False, mmap_mode="r")
        raw = np.load(raw_path, allow_pickle=False, mmap_mode="r")
        voxel_probabilities, _ = _predict_voxel_cloud(
            model,
            cached,
            device,
            chunk_points=int(chunk_points),
            physical_batch=int(physical_batch),
        )
        # Stream the complete original cloud so 780M validation points never
        # have to reside in RAM at once.
        for start in range(0, len(raw), 1_000_000):
            stop = min(start + 1_000_000, len(raw))
            raw_truth = np.asarray(np.rint(raw[start:stop, 4]), dtype=np.int64)
            raw_probability = voxel_probabilities[
                np.asarray(inverse[start:stop], dtype=np.int64)
            ]
            accumulator.update(raw_truth, raw_probability)
        del voxel_probabilities
    metrics = accumulator.compute()
    metrics["loss"] = 0.0
    metrics["elapsed_seconds"] = float(time.perf_counter() - started)
    metrics["complete_raw_clouds"] = len(paths)
    return metrics

