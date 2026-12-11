from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from openpoints.dataset.data_util import voxelize


def sample_seed(relative_path: str) -> int:
    digest = hashlib.sha256(f"FRD3D-cache-v1:{relative_path}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def atomic_save_npy(path: Path, array: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description="Build deterministic FRD3D train voxel cache")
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
        "--cache-root",
        default=r"__BASELINES_ROOT__/PointNeXt_FRD3D/cache/train_voxel001_v1",
    )
    parser.add_argument(
        "--cache-index-root",
        default=r"__BASELINES_ROOT__/PointNeXt_FRD3D/cache/train_voxel001_v1_indices",
    )
    parser.add_argument("--voxel-size", type=float, default=0.01)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    split_root = Path(args.split_root)
    metadata_root = Path(args.metadata_root)
    cache_root = Path(args.cache_root)
    cache_index_root = Path(args.cache_index_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_index_root.mkdir(parents=True, exist_ok=True)
    stats = json.loads((metadata_root / "luminance_stats.json").read_text(encoding="utf-8"))
    p1, p99 = float(stats["p1"]), float(stats["p99"])
    relative_paths = [
        line.strip()
        for line in (split_root / "train.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(relative_paths) != 707:
        raise RuntimeError(f"Expected 707 training paths, found {len(relative_paths)}")

    rows = []
    total_raw = 0
    total_cached = 0
    for relative in tqdm(relative_paths, desc="FRD3D voxel001 train cache", dynamic_ncols=True):
        source = data_root / relative
        target = cache_root / relative
        index_path = cache_index_root / Path(relative).with_suffix(".npz")
        if not source.is_file():
            raise FileNotFoundError(source)
        raw = np.load(source, allow_pickle=False, mmap_mode="r")
        if raw.ndim != 2 or raw.shape[1] != 5:
            raise ValueError(f"Expected [N,5] in {source}, got {raw.shape}")
        rebuild = args.force or not target.is_file() or not index_path.is_file()
        if rebuild:
            coord = np.asarray(raw[:, :3], dtype=np.float32).copy()
            coord -= coord.min(axis=0, keepdims=True)
            state = np.random.get_state()
            np.random.seed(sample_seed(relative))
            try:
                selected = voxelize(coord, float(args.voxel_size), mode=0)
            finally:
                np.random.set_state(state)
            cached = np.asarray(raw[selected], dtype=np.float32)
            cached[:, 3] = np.clip((cached[:, 3] - p1) / (p99 - p1), 0.0, 1.0)
            order = np.argsort(cached[:, 1], kind="stable")
            cached = np.ascontiguousarray(cached[order])
            atomic_save_npy(target, cached)
            index_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                f"class_{class_id}": np.flatnonzero(cached[:, 4].astype(np.int64) == class_id).astype(np.int32)
                for class_id in range(1, 5)
            }
            temporary_index = index_path.with_suffix(index_path.suffix + ".tmp")
            with temporary_index.open("wb") as stream:
                np.savez_compressed(stream, **payload)
            temporary_index.replace(index_path)
            cached_points = len(cached)
        else:
            cached_array = np.load(target, allow_pickle=False, mmap_mode="r")
            if cached_array.ndim != 2 or cached_array.shape[1] != 5:
                raise ValueError(f"Invalid cache {target}: {cached_array.shape}")
            cached_points = len(cached_array)
        total_raw += len(raw)
        total_cached += cached_points
        rows.append({
            "relative_path": relative.replace("\\", "/"),
            "raw_points": int(len(raw)),
            "cached_voxels": int(cached_points),
            "retained_percent": float(cached_points / max(len(raw), 1) * 100.0),
            "source_bytes": int(source.stat().st_size),
            "cache_bytes": int(target.stat().st_size),
        })

    with (cache_root / "cache_manifest.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "protocol": "FRD3D_train_voxel001_v1",
        "source_split": "FRD3D_fixed_v1/train.txt",
        "files": len(rows),
        "voxel_size_mm": float(args.voxel_size),
        "feature_column": "training-only P1/P99 normalized luminance",
        "luminance_p1": p1,
        "luminance_p99": p99,
        "label_column": "0=Background,1=Scratch,2=Pit,3=Bump,4=Stain",
        "sorted_by": "y coordinate",
        "raw_points": int(total_raw),
        "cached_voxels": int(total_cached),
        "retained_percent": float(total_cached / max(total_raw, 1) * 100.0),
        "cache_root": str(cache_root),
        "cache_index_root": str(cache_index_root),
    }
    (cache_root / "cache_complete.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
