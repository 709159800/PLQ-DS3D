from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PROJECT_ROOT.parents[1] / "DATA" / "OPT-SND"
DEFAULT_SPLIT_ROOT = PROJECT_ROOT / "data_splits" / "optsnd_fixed_v1"
RAW_TO_PAPER6 = np.asarray([0, 1, 2, 3, 4, 0, 1, 5], dtype=np.int64)
EXPECTED_COUNTS = {"train": 593, "val": 149, "test_fixed_163": 163}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_list_sha256(lines: list[str]) -> str:
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def read_split(path: Path) -> list[str]:
    return [
        line.strip().replace("\\", "/")
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--split_root", type=Path, default=DEFAULT_SPLIT_ROOT)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "metadata" / "dataset_verification.json",
    )
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    split_root = args.split_root.resolve()
    split_files = {
        "train": split_root / "train.txt",
        "val": split_root / "val.txt",
        "test_fixed_163": split_root / "test_fixed_163.txt",
    }
    splits = {name: read_split(path) for name, path in split_files.items()}

    for name, expected in EXPECTED_COUNTS.items():
        actual = len(splits[name])
        if actual != expected:
            raise RuntimeError(f"{name}: expected {expected} entries, got {actual}")
        if len(set(splits[name])) != actual:
            raise RuntimeError(f"{name}: duplicate relative paths detected")

    listed_paths = {
        name: [data_root / relpath for relpath in relpaths]
        for name, relpaths in splits.items()
    }
    missing = [
        str(path)
        for paths in listed_paths.values()
        for path in paths
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(f"Missing listed files, first entries: {missing[:5]}")

    all_npz = sorted((data_root / "sealingNail_npz").rglob("*.npz"))
    if len(all_npz) != 931:
        raise RuntimeError(f"Expected 931 NPZ files, got {len(all_npz)}")

    raw_counts = Counter()
    paper_counts = Counter()
    content_hashes: dict[str, dict[str, str]] = {}
    point_total = 0
    for split_name, paths in listed_paths.items():
        content_hashes[split_name] = {}
        for index, path in enumerate(paths, start=1):
            with np.load(path, allow_pickle=False) as archive:
                if archive.files != ["points"]:
                    raise ValueError(f"{path}: expected only key 'points', got {archive.files}")
                points = archive["points"]
            if points.ndim != 2 or points.shape[1] != 7:
                raise ValueError(f"{path}: expected [N,7], got {points.shape}")
            if points.dtype != np.float32:
                raise ValueError(f"{path}: expected float32, got {points.dtype}")
            if not np.isfinite(points[:, :6]).all():
                raise ValueError(f"{path}: XYZ or normals contain NaN/Inf")
            raw = points[:, 6].astype(np.int64, copy=False)
            if raw.size == 0 or raw.min() < 0 or raw.max() > 7:
                raise ValueError(f"{path}: raw labels outside 0..7")
            unique, counts = np.unique(raw, return_counts=True)
            raw_counts.update(dict(zip(unique.tolist(), counts.tolist())))
            mapped = RAW_TO_PAPER6[raw]
            unique, counts = np.unique(mapped, return_counts=True)
            paper_counts.update(dict(zip(unique.tolist(), counts.tolist())))
            point_total += int(len(points))
            content_hashes[split_name][path.stem] = sha256_file(path)
            if index % 100 == 0 or index == len(paths):
                print(f"[{split_name}] {index}/{len(paths)}")

    overlap = {}
    split_names = list(content_hashes)
    for left_index, left in enumerate(split_names):
        left_hashes = set(content_hashes[left].values())
        for right in split_names[left_index + 1 :]:
            count = len(left_hashes.intersection(content_hashes[right].values()))
            overlap[f"{left}_{right}"] = count
            if count:
                raise RuntimeError(f"Content overlap detected: {left} vs {right}: {count}")

    result = {
        "schema_version": 1,
        "data_root": data_root.as_posix(),
        "split_root": split_root.as_posix(),
        "npz_total": len(all_npz),
        "split_counts": {name: len(lines) for name, lines in splits.items()},
        "split_file_sha256": {
            name: sha256_file(path) for name, path in split_files.items()
        },
        "split_canonical_sha256": {
            name: canonical_list_sha256(splits[name]) for name in splits
        },
        "content_overlap_counts": overlap,
        "evaluated_points": point_total,
        "raw_label_counts": {str(key): raw_counts[key] for key in sorted(raw_counts)},
        "paper6_label_counts": {
            str(key): paper_counts[key] for key in sorted(paper_counts)
        },
        "raw_to_paper6": RAW_TO_PAPER6.tolist(),
        "status": "PASS",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
