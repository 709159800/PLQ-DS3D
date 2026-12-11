from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

CLASS_NAMES = ["Background", "Scratch", "Pit", "Bump", "Stain"]


def percentile_from_histogram(histogram: np.ndarray, percentile: float) -> float:
    cumulative = np.cumsum(histogram, dtype=np.int64)
    if cumulative[-1] == 0:
        raise ValueError("Empty luminance histogram")
    target = percentile / 100.0 * (cumulative[-1] - 1)
    return float(np.searchsorted(cumulative, target, side="right"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        default=r"__FRD3D_ROOT__/PointCloud_NPY",
    )
    parser.add_argument(
        "--split-root",
        default=r"__BASELINES_ROOT__/PointNeXt_FRD3D/data_splits/FRD3D_fixed_v1",
    )
    parser.add_argument(
        "--metadata-root",
        default=r"__BASELINES_ROOT__/PointNeXt_FRD3D/metadata",
    )
    parser.add_argument(
        "--sampling-index-root",
        default=r"__BASELINES_ROOT__/PointNeXt_FRD3D/sampling_index",
    )
    parser.add_argument("--chunk-points", type=int, default=1_000_000)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    split_root = Path(args.split_root)
    metadata_root = Path(args.metadata_root)
    sampling_root = Path(args.sampling_index_root)
    metadata_root.mkdir(parents=True, exist_ok=True)
    sampling_root.mkdir(parents=True, exist_ok=True)
    relative_paths = [
        line.strip() for line in (split_root / "train.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    histogram = np.zeros(65536, dtype=np.int64)
    label_counts = np.zeros(len(CLASS_NAMES), dtype=np.int64)

    for relative in tqdm(relative_paths, desc="FRD3D train metadata"):
        path = data_root / relative
        points = np.load(path, allow_pickle=False, mmap_mode="r")
        if points.ndim != 2 or points.shape[1] != 5:
            raise ValueError(f"Expected [N,5] in {path}, got {points.shape}")
        index_path = sampling_root / Path(relative).with_suffix(".npz")
        index_path.parent.mkdir(parents=True, exist_ok=True)
        build_index = args.force or not index_path.is_file()
        class_indices = [[] for _ in range(1, len(CLASS_NAMES))] if build_index else None
        for start in range(0, len(points), args.chunk_points):
            stop = min(start + args.chunk_points, len(points))
            chunk = np.asarray(points[start:stop], dtype=np.float32)
            luminance = np.clip(np.rint(chunk[:, 3]), 0, 65535).astype(np.int64)
            histogram += np.bincount(luminance, minlength=65536)
            labels = chunk[:, 4].astype(np.int64, copy=False)
            if labels.size == 0 or labels.min() < 0 or labels.max() >= len(CLASS_NAMES):
                raise ValueError(f"Label outside 0..4 in {path}")
            label_counts += np.bincount(labels, minlength=len(CLASS_NAMES))
            if build_index:
                for class_id in range(1, len(CLASS_NAMES)):
                    local = np.flatnonzero(labels == class_id)
                    if local.size:
                        class_indices[class_id - 1].append((local + start).astype(np.int32))
        if build_index:
            payload = {}
            for class_id, parts in enumerate(class_indices, start=1):
                payload[f"class_{class_id}"] = (
                    np.concatenate(parts) if parts else np.empty(0, dtype=np.int32)
                )
            if any(array.size for array in payload.values()):
                np.savez_compressed(index_path, **payload)

    p1 = percentile_from_histogram(histogram, 1.0)
    p99 = percentile_from_histogram(histogram, 99.0)
    stats = {
        "source": "fixed training split only",
        "protocol": "FRD3D_fixed_v1",
        "valid_points": int(histogram.sum()),
        "p1": p1,
        "p99": p99,
        "normalization": "clip((luminance_raw-p1)/(p99-p1), 0, 1)",
    }
    (metadata_root / "luminance_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    count_dict = {name: int(value) for name, value in zip(CLASS_NAMES, label_counts)}
    ratio = label_counts[0] / np.maximum(label_counts, 1)
    weights = np.clip(np.power(ratio, 0.25), 1.0, 8.0).astype(np.float64)
    weight_dict = {name: float(value) for name, value in zip(CLASS_NAMES, weights)}
    (metadata_root / "train_label_counts.json").write_text(
        json.dumps(count_dict, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (metadata_root / "class_weights.json").write_text(
        json.dumps(
            {
                "formula": "clip((f_background/f_class)**0.25, 1, 8)",
                "weights": weight_dict,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(json.dumps({"label_counts": count_dict, "weights": weight_dict}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
