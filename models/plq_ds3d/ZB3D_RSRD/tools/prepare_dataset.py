from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


PROJECT = Path(r"__PLQ_ROOT__/ZB3D_RSRD")
RAW_ROOT = Path(r"__PUBLIC_DATA_ROOT__/RSRD/rsrd_segmentation")
BASELINE_SPLITS = Path(r"__BASELINES_ROOT__/OneFormer3D_RSRD/data_manifests")
BASELINE_CACHE = Path(
    r"__BASELINES_ROOT__/OneFormer3D_RSRD/data/rsrd_official90_v1/cache"
)
PROCESSED_ROOT = PROJECT / "DATA" / "processed" / "rsrd_official90_v1"
MANIFEST_DIR = PROJECT / "DATA" / "data_manifests"
LANGUAGE_DIR = PROJECT / "DATA" / "language_annotations"
REPORT_DIR = PROJECT / "DATA" / "validation_reports"

CLASS_NAMES = ["Background", "BumpPothole"]
QUESTION = "What categories are present in this point cloud?"
EXPECTED_COUNTS = {"train": 496, "val": 124, "test": 90}
EXPECTED_SPLIT_HASHES = {
    "train": "B8BAC0F252E59E691B660BF50792066B43F5BEB2F87C95D0DBAB43CE296569C2",
    "val": "951A6DA73483049DF743911665719861CD09A158E783841BFF00431E95F41110",
    "test": "C153840CA8FE45A77535D8611CC67F5570133D3274787953661D3E918D251A23",
}


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def write_jsonl(path: Path, records: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(
                json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            )


def _pcd_numpy_dtype(
    fields: List[str], sizes: List[int], types: List[str], counts: List[int]
) -> np.dtype:
    base: Dict[Tuple[str, int], str] = {
        ("F", 4): "<f4",
        ("F", 8): "<f8",
        ("U", 1): "u1",
        ("U", 2): "<u2",
        ("U", 4): "<u4",
        ("I", 1): "i1",
        ("I", 2): "<i2",
        ("I", 4): "<i4",
    }
    description = []
    for name, size, kind, count in zip(fields, sizes, types, counts):
        key = (kind.upper(), int(size))
        if key not in base:
            raise ValueError(f"Unsupported PCD field type: {name} TYPE={kind} SIZE={size}")
        if int(count) == 1:
            description.append((name, base[key]))
        else:
            description.append((name, base[key], (int(count),)))
    return np.dtype(description, align=False)


def read_binary_pcd_xyz_label(path: Path) -> np.ndarray:
    """Read the RSRD binary PCD and return portable float32 [x,y,z,label]."""

    header: Dict[str, List[str]] = {}
    with path.open("rb") as handle:
        while True:
            raw_line = handle.readline()
            if not raw_line:
                raise ValueError(f"Missing DATA line in PCD: {path}")
            parts = raw_line.decode("ascii").strip().split()
            if not parts or parts[0].startswith("#"):
                continue
            key = parts[0].upper()
            header[key] = parts[1:]
            if key == "DATA":
                if not parts[1:] or parts[1].lower() != "binary":
                    raise ValueError(f"Only binary PCD is accepted: {path}")
                payload = handle.read()
                break

    fields = header.get("FIELDS", [])
    sizes = [int(value) for value in header.get("SIZE", [])]
    types = header.get("TYPE", [])
    counts = [int(value) for value in header.get("COUNT", ["1"] * len(fields))]
    points = int(header.get("POINTS", header.get("WIDTH", ["0"]))[0])
    if not {"x", "y", "z", "label"}.issubset(fields):
        raise ValueError(f"PCD is missing x/y/z/label fields: {path}")
    if not (len(fields) == len(sizes) == len(types) == len(counts)):
        raise ValueError(f"Inconsistent PCD field descriptors: {path}")
    dtype = _pcd_numpy_dtype(fields, sizes, types, counts)
    if len(payload) != points * dtype.itemsize:
        raise ValueError(
            f"PCD payload mismatch: expected={points * dtype.itemsize}, actual={len(payload)}, {path}"
        )
    structured = np.frombuffer(payload, dtype=dtype, count=points)
    output = np.column_stack(
        (structured["x"], structured["y"], structured["z"], structured["label"])
    ).astype(np.float32, copy=False)
    if output.shape != (points, 4) or not np.isfinite(output).all():
        raise ValueError(f"Invalid converted PCD array: {path} -> {output.shape}")
    return np.ascontiguousarray(output)


def _source_pcd(split: str, sample_id: str) -> Path:
    source_group = "test" if split == "test" else "train"
    return RAW_ROOT / source_group / f"{sample_id}.pcd"


def _answer(histogram: List[int]) -> Tuple[List[int], str]:
    if histogram[1] > 0:
        return [1, 1], "This point cloud contains Background and BumpPothole points."
    return [1, 0], (
        "This point cloud contains background points only; "
        "no BumpPothole defect is present."
    )


def main() -> None:
    if not RAW_ROOT.is_dir():
        raise FileNotFoundError(RAW_ROOT)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    summaries: Dict[str, dict] = {}
    all_errors: List[str] = []
    sample_sets: Dict[str, set] = {}
    frame_sets: Dict[str, set] = {}

    for split in ("train", "val", "test"):
        source_split = BASELINE_SPLITS / f"{split}.txt"
        split_copy = MANIFEST_DIR / f"{split}.txt"
        split_copy.write_bytes(source_split.read_bytes())
        split_hash = digest_file(split_copy)
        if split_hash != EXPECTED_SPLIT_HASHES[split]:
            raise RuntimeError(f"Frozen {split} split hash mismatch: {split_hash}")
        relative_paths = [
            line.strip().replace("\\", "/")
            for line in split_copy.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]
        if len(relative_paths) != EXPECTED_COUNTS[split]:
            raise RuntimeError(
                f"Frozen {split} count mismatch: {len(relative_paths)}"
            )

        manifest: List[dict] = []
        language: List[dict] = []
        points_total = defect_total = background_clouds = positive_clouds = 0
        baseline_equal = 0
        sample_ids = set()
        source_frames = set()

        for index, relative_path in enumerate(relative_paths):
            sample_id = Path(relative_path).stem
            pcd_path = _source_pcd(split, sample_id)
            cache_path = PROCESSED_ROOT / relative_path
            try:
                if not pcd_path.is_file():
                    raise FileNotFoundError(pcd_path)
                array = read_binary_pcd_xyz_label(pcd_path)
                labels = array[:, 3].astype(np.int64, copy=False)
                unique = np.unique(labels)
                if any(int(value) not in (0, 1) for value in unique):
                    raise ValueError(f"labels={unique.tolist()}")
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache_path, array, allow_pickle=False)
                baseline_path = BASELINE_CACHE / relative_path
                if baseline_path.is_file():
                    baseline = np.load(baseline_path, allow_pickle=False)
                    if not np.array_equal(array, baseline):
                        raise ValueError("generated cache differs from frozen baseline cache")
                    baseline_equal += 1
            except Exception as error:
                all_errors.append(f"{split}:{sample_id}:{error}")
                continue

            histogram = np.bincount(labels, minlength=2).astype(int).tolist()
            present = [class_id for class_id, count in enumerate(histogram) if count > 0]
            presence, answer = _answer(histogram)
            points_total += int(array.shape[0])
            defect_total += histogram[1]
            positive_clouds += int(histogram[1] > 0)
            background_clouds += int(histogram[1] == 0)
            sample_ids.add(sample_id)
            source_frame = sample_id.rsplit("-s", 1)[0]
            source_frames.add(source_frame)
            record_id = f"rsrd:{split}:{index:04d}"

            manifest.append(
                {
                    "schema_version": "zb3d-rsrd-input-v1",
                    "record_id": record_id,
                    "dataset": "RSRD",
                    "split": split,
                    "sample_index": index,
                    "sample_id": sample_id,
                    "source_relpath": pcd_path.relative_to(RAW_ROOT).as_posix(),
                    "source_abspath": str(cache_path),
                    "raw_source_abspath": str(pcd_path),
                    "processed_relpath": cache_path.relative_to(PROJECT).as_posix(),
                    "point_count": int(array.shape[0]),
                    "source_frame": source_frame,
                    "point_record": {
                        "shape": [int(array.shape[0]), 4],
                        "coordinates": {
                            "columns": [0, 1, 2],
                            "names": ["x_m", "y_m", "z_m"],
                            "meaning": "aligned metric RSRD XYZ in metres",
                        },
                        "model_feature": {
                            "names": ["centered_x", "centered_y", "centered_z"],
                            "formula": "XYZ - mean(XYZ)",
                            "dimension": 3,
                            "min_max_normalized": False,
                        },
                        "raw_label": {
                            "column": 3,
                            "mapping": "0=Background,1=BumpPothole",
                        },
                    },
                    "class_ids_present": present,
                    "class_names_present": [CLASS_NAMES[value] for value in present],
                    "class_point_counts": histogram,
                }
            )
            language.append(
                {
                    "schema_version": "zb3d-rsrd-language-v1",
                    "record_id": record_id,
                    "sample_id": sample_id,
                    "split": split,
                    "question": QUESTION,
                    "class_presence_vector_gt": presence,
                    "class_names_present_gt": [CLASS_NAMES[value] for value in present],
                    "answer_gt": answer,
                    "history_gt": [],
                }
            )

        write_jsonl(MANIFEST_DIR / f"{split}_manifest.jsonl", manifest)
        write_jsonl(LANGUAGE_DIR / f"{split}_language.jsonl", language)
        sample_sets[split] = sample_ids
        frame_sets[split] = source_frames
        summaries[split] = {
            "clouds": len(manifest),
            "background_only_clouds": background_clouds,
            "positive_clouds": positive_clouds,
            "points": points_total,
            "background_points": points_total - defect_total,
            "bump_pothole_points": defect_total,
            "bump_pothole_ratio": defect_total / max(points_total, 1),
            "split_sha256": split_hash,
            "generated_cache_equal_to_baseline": baseline_equal,
            "manifest_language_aligned": len(manifest) == len(language)
            and all(a["sample_id"] == b["sample_id"] for a, b in zip(manifest, language)),
        }

    overlap = {
        "train_val_samples": len(sample_sets["train"] & sample_sets["val"]),
        "train_test_samples": len(sample_sets["train"] & sample_sets["test"]),
        "val_test_samples": len(sample_sets["val"] & sample_sets["test"]),
        "train_val_source_frames": len(frame_sets["train"] & frame_sets["val"]),
        "train_test_source_frames": len(frame_sets["train"] & frame_sets["test"]),
        "val_test_source_frames": len(frame_sets["val"] & frame_sets["test"]),
    }
    expected_overlap = {
        "train_val_samples": 0,
        "train_test_samples": 0,
        "val_test_samples": 0,
        "train_val_source_frames": 0,
        "train_test_source_frames": 43,
        "val_test_source_frames": 13,
    }
    if overlap != expected_overlap:
        all_errors.append(f"source overlap differs from frozen protocol: {overlap}")

    report = {
        "schema_version": "zb3d-rsrd-preparation-report-v1",
        "raw_dataset_root": str(RAW_ROOT),
        "processed_root": str(PROCESSED_ROOT),
        "raw_dataset_copied": False,
        "classes": CLASS_NAMES,
        "input_contract": "aligned metric XYZ coordinates; centered XYZ model feature; label supervision",
        "splits": summaries,
        "source_overlap": overlap,
        "source_overlap_disclosure": (
            "The official fixed Test-90 has source-frame overlap with train/val; "
            "this is preserved solely for exact comparison with the frozen baseline."
        ),
        "errors": all_errors,
        "status": "PASS" if not all_errors else "FAIL",
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / "dataset_preparation_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

