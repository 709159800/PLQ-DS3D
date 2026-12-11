from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def read_split(path: Path) -> list[str]:
    return [
        line.strip().replace("\\", "/")
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_split(path: Path, entries: list[str]) -> None:
    path.write_text("\n".join(entries) + "\n", encoding="utf-8")


def class_stratum(sample_id: str) -> str:
    parts = sample_id.split("_", 1)
    return parts[1] if len(parts) == 2 else sample_id


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", type=Path, required=True)
    parser.add_argument("--source_splits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    dataset_root = args.dataset_root.resolve()
    source_splits = args.source_splits.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    split_sources = {
        "train": source_splits / "train.txt",
        "val": source_splits / "val.txt",
        "test_fixed_163": source_splits / "test_unique.txt",
        "test_official_164": source_splits / "test.txt",
    }
    splits = {name: read_split(path) for name, path in split_sources.items()}

    expected_counts = {
        "train": 593,
        "val": 149,
        "test_fixed_163": 163,
        "test_official_164": 164,
    }
    actual_counts = {name: len(entries) for name, entries in splits.items()}
    if actual_counts != expected_counts:
        raise RuntimeError(f"Unexpected split counts: {actual_counts}")

    all_paths: dict[str, Path] = {}
    all_hashes: dict[str, str] = {}
    for entries in splits.values():
        for entry in entries:
            path = dataset_root / entry
            if not path.is_file():
                raise FileNotFoundError(path)
            all_paths[entry] = path
            all_hashes.setdefault(entry, sha256(path))

    train_hashes = {all_hashes[entry] for entry in splits["train"]}
    val_hashes = {all_hashes[entry] for entry in splits["val"]}
    test_hashes = {all_hashes[entry] for entry in splits["test_fixed_163"]}
    overlaps = {
        "train_val": sorted(train_hashes & val_hashes),
        "train_test": sorted(train_hashes & test_hashes),
        "val_test": sorted(val_hashes & test_hashes),
    }
    if any(overlaps.values()):
        raise RuntimeError(f"Content-level split leakage detected: {overlaps}")

    sample_ids = [Path(entry).stem for entry in splits["test_fixed_163"]]
    if len(sample_ids) != len(set(sample_ids)):
        raise RuntimeError("test sample_id values are not unique")

    write_split(output / "train.txt", splits["train"])
    write_split(output / "val.txt", splits["val"])
    write_split(output / "test_fixed_163.txt", splits["test_fixed_163"])
    write_split(output / "test_official_164.txt", splits["test_official_164"])

    manifest_path = output / "test_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as stream:
        fieldnames = [
            "index",
            "sample_id",
            "relative_npz",
            "points",
            "sha256",
            "stratum",
        ]
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for index, entry in enumerate(splits["test_fixed_163"]):
            path = all_paths[entry]
            with np.load(path, allow_pickle=False) as archive:
                points = archive["points"]
                if points.ndim != 2 or points.shape[1] != 7:
                    raise ValueError(f"Expected (N, 7) points in {path}, got {points.shape}")
                point_count = int(points.shape[0])
            sample_id = path.stem
            writer.writerow(
                {
                    "index": index,
                    "sample_id": sample_id,
                    "relative_npz": entry,
                    "points": point_count,
                    "sha256": all_hashes[entry],
                    "stratum": class_stratum(sample_id),
                }
            )

    summary = {
        "schema_version": 1,
        "dataset_root": dataset_root.as_posix(),
        "counts": actual_counts,
        "primary_test_split": "test_fixed_163.txt",
        "primary_test_sha256": sha256(output / "test_fixed_163.txt"),
        "test_manifest_sha256": sha256(manifest_path),
        "content_overlap_counts": {name: len(items) for name, items in overlaps.items()},
        "sample_id_rule": "original NPZ filename stem",
    }
    (output / "split_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
