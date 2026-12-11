from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "cps3dseg_z_v2"
RAW_ROOT = DATA_ROOT / "raw"
SPLIT_ROOT = DATA_ROOT / "splits"
META_ROOT = DATA_ROOT / "metadata"

EXPECTED = {
    "train": {
        "samples": 910,
        "sha256": "84a4f1ef4b4748932f292f7b53e16dc77e58c1b90890e9c4664f6d75b7cbd0ed",
        "points": 75227733,
        "defect_points": 461500,
        "normal_samples": 210,
        "abnormal_samples": 700,
    },
    "val": {
        "samples": 195,
        "sha256": "c881f9a91efd3b531b49e66259b4196c348137cd5f2751ab3e8d0ce5a41221d8",
        "points": 15513338,
        "defect_points": 92433,
        "normal_samples": 45,
        "abnormal_samples": 150,
    },
    "test": {
        "samples": 195,
        "sha256": "6bf589ae2a5ca4d1d439a7f54d9f26580719001b8c05ae9e13d4fd3d2ef8759b",
        "points": 17100241,
        "defect_points": 101947,
        "normal_samples": 45,
        "abnormal_samples": 150,
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_split(name: str):
    path = SPLIT_ROOT / f"{name}.txt"
    ids = [
        line.strip()
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    return path, ids


def main():
    npy_files = sorted(RAW_ROOT.glob("*.npy"))
    if len(npy_files) != 1300:
        raise RuntimeError(f"Expected 1300 NPY files, found {len(npy_files)}")

    with (META_ROOT / "manifest.csv").open(
        newline="", encoding="utf-8-sig"
    ) as stream:
        manifest = {row["sample_id"]: row for row in csv.DictReader(stream)}
    if len(manifest) != 1300:
        raise RuntimeError(f"Expected 1300 manifest rows, found {len(manifest)}")

    split_ids = {}
    report = {
        "schema_version": 1,
        "data_root": str(DATA_ROOT),
        "npy_total": len(npy_files),
        "splits": {},
        "overlap_counts": {},
        "status": "PASS",
    }
    for split_name, expected in EXPECTED.items():
        split_path, ids = read_split(split_name)
        split_ids[split_name] = set(ids)
        if len(ids) != len(set(ids)):
            raise RuntimeError(f"Duplicate sample IDs in {split_path}")
        if len(ids) != expected["samples"]:
            raise RuntimeError(
                f"{split_name}: expected {expected['samples']} IDs, got {len(ids)}"
            )
        digest = sha256(split_path)
        if digest != expected["sha256"]:
            raise RuntimeError(
                f"{split_name}: manifest SHA256 {digest} != {expected['sha256']}"
            )

        total_points = 0
        class_counts = np.zeros(2, dtype=np.int64)
        normal_samples = abnormal_samples = 0
        for index, sample_id in enumerate(ids, 1):
            path = RAW_ROOT / f"{sample_id}.npy"
            if not path.is_file():
                raise FileNotFoundError(path)
            points = np.load(path, mmap_mode="r", allow_pickle=False)
            if points.ndim != 2 or points.shape[1] != 4:
                raise RuntimeError(f"Expected (N, 4), got {points.shape}: {path}")
            if not np.isfinite(points).all():
                raise RuntimeError(f"Non-finite values: {path}")
            labels = np.asarray(points[:, 3], dtype=np.int64)
            if labels.min(initial=0) < 0 or labels.max(initial=0) > 1:
                raise RuntimeError(f"Labels outside 0/1: {path}")
            counts = np.bincount(labels, minlength=2)
            class_counts += counts
            total_points += len(points)
            if counts[1] > 0:
                abnormal_samples += 1
            else:
                normal_samples += 1

            row = manifest.get(sample_id)
            if row is None:
                raise RuntimeError(f"Missing manifest row: {sample_id}")
            manifest_counts = np.asarray(
                json.loads(row["class_points"]), dtype=np.int64
            )
            if not np.array_equal(counts, manifest_counts):
                raise RuntimeError(f"Manifest class count mismatch: {sample_id}")
            if index % 100 == 0 or index == len(ids):
                print(f"[{split_name}] {index}/{len(ids)}")

        if total_points != expected["points"]:
            raise RuntimeError(
                f"{split_name}: expected {expected['points']} points, got {total_points}"
            )
        if int(class_counts[1]) != expected["defect_points"]:
            raise RuntimeError(
                f"{split_name}: expected {expected['defect_points']} defects, "
                f"got {int(class_counts[1])}"
            )
        if normal_samples != expected["normal_samples"]:
            raise RuntimeError(f"{split_name}: normal sample count mismatch")
        if abnormal_samples != expected["abnormal_samples"]:
            raise RuntimeError(f"{split_name}: abnormal sample count mismatch")

        report["splits"][split_name] = {
            "samples": len(ids),
            "manifest_sha256": digest,
            "points": total_points,
            "class_counts": class_counts.tolist(),
            "defect_fraction": float(class_counts[1] / class_counts.sum()),
            "normal_samples": normal_samples,
            "abnormal_samples": abnormal_samples,
        }

    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = split_ids[left] & split_ids[right]
        report["overlap_counts"][f"{left}_{right}"] = len(overlap)
        if overlap:
            raise RuntimeError(f"{left}/{right} overlap: {sorted(overlap)[:5]}")
    union = set().union(*split_ids.values())
    if len(union) != 1300:
        raise RuntimeError(f"Split union has {len(union)} samples, expected 1300")

    output = META_ROOT / "dataset_verification.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
