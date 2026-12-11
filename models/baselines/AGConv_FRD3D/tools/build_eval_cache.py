from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agconv_frd3d.voxel import atomic_save_npy, voxel_groups


def read_paths(split_root: Path, split: str):
    return [
        line.strip().replace("\\", "/")
        for line in (split_root / f"{split}.txt").read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def main():
    parser = argparse.ArgumentParser(description="Build deterministic FRD3D validation/test voxel cache")
    parser.add_argument(
        "--data-root",
        default=r"__FRD3D_ROOT__/PointCloud_NPY",
    )
    parser.add_argument(
        "--split-root",
        default=str(ROOT / "data_splits" / "FRD3D_fixed_v1"),
    )
    parser.add_argument(
        "--metadata-root", default=str(ROOT / "metadata")
    )
    parser.add_argument("--cache-root", default=str(ROOT / "data_cache" / "voxel001_v1"))
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--voxel-size", type=float, default=0.01)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Development only; 0 builds the complete split")
    args = parser.parse_args()

    data_root = Path(args.data_root).resolve()
    split_root = Path(args.split_root).resolve()
    cache_base = Path(args.cache_root).resolve()
    cache_root = cache_base / args.split
    inverse_root = cache_base / f"{args.split}_inverse"
    stats = json.loads((Path(args.metadata_root) / "luminance_stats.json").read_text(encoding="utf-8"))
    p1, p99 = float(stats["p1"]), float(stats["p99"])
    relative_paths = read_paths(split_root, args.split)
    expected = 151 if args.split == "val" else 152
    if len(relative_paths) != expected:
        raise RuntimeError(f"Expected {expected} {args.split} files, found {len(relative_paths)}")
    if args.limit > 0:
        relative_paths = relative_paths[: args.limit]

    rows = []
    total_raw = 0
    total_voxels = 0
    for relative in tqdm(relative_paths, desc=f"FRD3D {args.split} voxel001 cache", dynamic_ncols=True):
        source = data_root / relative
        target = cache_root / relative
        inverse_path = inverse_root / relative
        if not source.is_file():
            raise FileNotFoundError(source)
        raw = np.load(source, allow_pickle=False, mmap_mode="r")
        if raw.ndim != 2 or raw.shape[1] != 5:
            raise ValueError(f"Expected [N,5] in {source}, got {raw.shape}")
        if args.force or not target.is_file() or not inverse_path.is_file():
            coord = np.asarray(raw[:, :3], dtype=np.float32).copy()
            coord -= coord.min(axis=0, keepdims=True)
            order, inverse_sorted, counts = voxel_groups(coord, float(args.voxel_size))
            starts = np.cumsum(np.insert(counts, 0, 0))[:-1]
            representative = order[starts]
            cache = np.asarray(raw[representative], dtype=np.float32)
            cache[:, 3] = np.clip((cache[:, 3] - p1) / (p99 - p1), 0.0, 1.0)
            y_order = np.argsort(cache[:, 1], kind="stable")
            cache = np.ascontiguousarray(cache[y_order])
            old_to_new = np.empty(len(y_order), dtype=np.int32)
            old_to_new[y_order] = np.arange(len(y_order), dtype=np.int32)
            inverse = np.empty(len(raw), dtype=np.int32)
            inverse[order] = old_to_new[inverse_sorted]
            atomic_save_npy(target, cache)
            atomic_save_npy(inverse_path, inverse)
        else:
            cache = np.load(target, allow_pickle=False, mmap_mode="r")
            inverse = np.load(inverse_path, allow_pickle=False, mmap_mode="r")
            if cache.ndim != 2 or cache.shape[1] != 5 or len(inverse) != len(raw):
                raise ValueError(f"Invalid existing evaluation cache for {relative}")
        total_raw += len(raw)
        total_voxels += len(cache)
        rows.append(
            {
                "relative_path": relative,
                "raw_points": int(len(raw)),
                "cached_voxels": int(len(cache)),
                "retained_percent": float(len(cache) / max(len(raw), 1) * 100.0),
            }
        )

    cache_root.mkdir(parents=True, exist_ok=True)
    manifest = cache_root / "cache_manifest.csv"
    with manifest.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "protocol": f"FRD3D_{args.split}_voxel001_v1",
        "complete_split": args.limit <= 0,
        "files": len(rows),
        "voxel_size_mm": float(args.voxel_size),
        "feature": "clip((luminance_raw-54)/(809-54),0,1)",
        "raw_points": int(total_raw),
        "cached_voxels": int(total_voxels),
        "retained_percent": float(total_voxels / max(total_raw, 1) * 100.0),
        "cache_root": str(cache_root),
        "inverse_root": str(inverse_root),
    }
    (cache_root / "cache_complete.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
