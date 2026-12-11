from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "rsrd_official90_v1"
EXPECTED_SPLITS = {"train": 496, "val": 124, "test": 90}
EXPECTED_HASHES = {
    "train": "b8bac0f252e59e691b660bf50792066b43f5beb2f87c95d0dbab43ce296569c2",
    "val": "951a6da73483049df743911665719861cd09a158e783841bff00431e95f41110",
    "test": "c153840ca8fe45a77535d8611cc67f5570133d3274787953661d3e918d251a23",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pcd_header(path: Path) -> tuple[int, tuple[str, ...]]:
    with path.open("rb") as stream:
        fields: tuple[str, ...] = ()
        points = -1
        while True:
            line = stream.readline()
            if not line:
                raise ValueError(f"Missing PCD DATA header: {path}")
            parts = line.decode("ascii").strip().split()
            if parts and parts[0] == "FIELDS":
                fields = tuple(parts[1:])
            elif parts and parts[0] == "POINTS":
                points = int(parts[1])
            elif parts and parts[0] == "DATA":
                if parts[1].lower() != "binary":
                    raise ValueError(f"Expected binary PCD: {path}")
                break
    return points, fields


def main() -> None:
    manifest_path = DATA_ROOT / "metadata" / "manifest.csv"
    with manifest_path.open("r", encoding="utf-8", newline="") as stream:
        manifest_rows = list(csv.DictReader(stream))
    by_sample = {row["sample_id"]: row for row in manifest_rows}
    if len(manifest_rows) != 710 or len(by_sample) != 710:
        raise AssertionError("Portable manifest must contain 710 unique sample IDs")

    report = {
        "protocol": "rsrd_official90_v1",
        "project_root": str(ROOT),
        "manifest_sha256": sha256_file(manifest_path),
        "splits": {},
    }
    split_ids: dict[str, set[str]] = {}
    split_frames: dict[str, set[str]] = {}

    for split, expected_count in EXPECTED_SPLITS.items():
        split_path = DATA_ROOT / "splits" / f"{split}.txt"
        digest = sha256_file(split_path)
        if digest != EXPECTED_HASHES[split]:
            raise AssertionError(f"{split} split SHA-256 mismatch: {digest}")
        relative_paths = [
            line.strip().replace("\\", "/")
            for line in split_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(relative_paths) != expected_count:
            raise AssertionError(f"{split}: expected {expected_count}, got {len(relative_paths)}")

        class_points = np.zeros(2, dtype=np.int64)
        point_counts = []
        positive_samples = 0
        frames = set()
        ids = set()
        for relative_path in relative_paths:
            cache_path = DATA_ROOT / "cache" / relative_path
            sample_id = cache_path.stem
            row = by_sample[sample_id]
            if Path(row["cache_path"]).as_posix() != cache_path.relative_to(ROOT).as_posix():
                raise AssertionError(f"Manifest cache mismatch for {sample_id}")
            pcd_path = ROOT / row["source_pcd"]
            points = np.load(cache_path, mmap_mode="r", allow_pickle=False)
            if points.ndim != 2 or points.shape[1] != 4 or points.dtype != np.float32:
                raise AssertionError(f"Invalid cache {cache_path}: {points.shape} {points.dtype}")
            if not np.isfinite(points).all():
                raise AssertionError(f"Non-finite cache values: {cache_path}")
            labels = np.asarray(points[:, 3], dtype=np.int64)
            if not np.array_equal(labels.astype(np.float32), points[:, 3]):
                raise AssertionError(f"Non-integral labels: {cache_path}")
            counts = np.bincount(labels, minlength=2)
            if len(counts) != 2:
                raise AssertionError(f"Labels outside 0/1: {cache_path}")
            pcd_points, fields = pcd_header(pcd_path)
            if pcd_points != len(points):
                raise AssertionError(f"PCD/cache point-count mismatch: {sample_id}")
            if not {"x", "y", "z", "label", "r", "g", "b"}.issubset(fields):
                raise AssertionError(f"Missing required PCD fields: {pcd_path}")
            if int(row["points"]) != len(points):
                raise AssertionError(f"Manifest point-count mismatch: {sample_id}")

            class_points += counts
            point_counts.append(len(points))
            positive_samples += int(counts[1] > 0)
            frames.add(row["source_frame"])
            ids.add(sample_id)

        split_ids[split] = ids
        split_frames[split] = frames
        report["splits"][split] = {
            "samples": len(relative_paths),
            "source_frames": len(frames),
            "positive_samples": positive_samples,
            "normal_samples": len(relative_paths) - positive_samples,
            "points": int(sum(point_counts)),
            "class_points": class_points.tolist(),
            "defect_ratio": float(class_points[1] / class_points.sum()),
            "min_points": min(point_counts),
            "median_points": int(np.median(point_counts)),
            "max_points": max(point_counts),
            "split_sha256": digest,
        }

    overlap_counts = {
        "train_val_samples": len(split_ids["train"] & split_ids["val"]),
        "train_test_samples": len(split_ids["train"] & split_ids["test"]),
        "val_test_samples": len(split_ids["val"] & split_ids["test"]),
        "train_val_source_frames": len(split_frames["train"] & split_frames["val"]),
        "train_test_source_frames": len(split_frames["train"] & split_frames["test"]),
        "val_test_source_frames": len(split_frames["val"] & split_frames["test"]),
    }
    expected_overlap = {
        "train_val_samples": 0,
        "train_test_samples": 0,
        "val_test_samples": 0,
        "train_val_source_frames": 0,
        "train_test_source_frames": 43,
        "val_test_source_frames": 13,
    }
    if overlap_counts != expected_overlap:
        raise AssertionError(f"Unexpected overlap counts: {overlap_counts}")
    report["overlap_counts"] = overlap_counts
    report["cache_files"] = len(list((DATA_ROOT / "cache").rglob("*.npy")))
    report["raw_pcd_files"] = len(list((DATA_ROOT / "raw_pcd").rglob("*.pcd")))
    report["status"] = "PASS"
    report_path = DATA_ROOT / "metadata" / "dataset_verification.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[PASS] report={report_path}")


if __name__ == "__main__":
    main()
