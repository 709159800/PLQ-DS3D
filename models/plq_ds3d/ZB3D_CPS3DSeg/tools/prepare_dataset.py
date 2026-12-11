from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


PROJECT = Path(r"__PLQ_ROOT__/ZB3D_CPS3DSeg")
DATASET = Path(r"__PUBLIC_DATA_ROOT__/CPS3D-Seg/PointNeXt_CPS3Dseg_z")
SOURCE_SPLITS = Path(r"__BASELINES_ROOT__/OneFormer3D_CPS3DSeg/data_manifests")
MANIFEST_DIR = PROJECT / "DATA" / "data_manifests"
LANGUAGE_DIR = PROJECT / "DATA" / "language_annotations"
REPORT_DIR = PROJECT / "DATA" / "validation_reports"
CLASS_NAMES = ["Background", "Defect"]
QUESTION = "What categories are present in this point cloud?"


def digest_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def main() -> None:
    if not DATASET.is_dir():
        raise FileNotFoundError(DATASET)
    summaries: dict[str, dict] = {}
    all_errors: list[str] = []
    for split in ("train", "val", "test"):
        names = [line.strip() for line in (SOURCE_SPLITS / f"{split}.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
        manifest: list[dict] = []
        language: list[dict] = []
        points_total = defect_total = normal_clouds = abnormal_clouds = 0
        for index, sample_id in enumerate(names):
            source = DATASET / "raw" / f"{sample_id}.npy"
            if not source.is_file():
                all_errors.append(f"missing:{source}")
                continue
            array = np.load(source, mmap_mode="r", allow_pickle=False)
            if array.ndim != 2 or array.shape[1] < 4:
                all_errors.append(f"shape:{source}:{array.shape}")
                continue
            labels = np.asarray(array[:, 3], dtype=np.int64)
            unique, counts = np.unique(labels, return_counts=True)
            if any(int(value) not in (0, 1) for value in unique):
                all_errors.append(f"label:{source}:{unique.tolist()}")
                continue
            histogram = np.bincount(labels, minlength=2).astype(int).tolist()
            present = [class_id for class_id, count in enumerate(histogram) if count > 0]
            points_total += int(array.shape[0])
            defect_total += histogram[1]
            if histogram[1] > 0:
                abnormal_clouds += 1
                presence = [1, 1]
                answer = "This point cloud contains background and defect points."
            else:
                normal_clouds += 1
                presence = [1, 0]
                answer = "This point cloud contains background points only; no defect is present."
            record_id = f"cps3dseg:{split}:{index:04d}"
            manifest.append(
                {
                    "schema_version": "zb3d-cps3dseg-input-v1",
                    "record_id": record_id,
                    "dataset": "CPS3D-Seg",
                    "split": split,
                    "sample_index": index,
                    "sample_id": sample_id,
                    "source_relpath": f"raw/{sample_id}.npy",
                    "source_abspath": str(source),
                    "point_count": int(array.shape[0]),
                    "point_record": {
                        "shape": [int(array.shape[0]), int(array.shape[1])],
                        "coordinates": {"columns": [0, 1, 2], "names": ["x", "y", "z"], "meaning": "original CPS3D-Seg XYZ"},
                        "model_feature": {"names": ["centered_normalized_x", "centered_normalized_y", "centered_normalized_z"], "dimension": 3},
                        "raw_label": {"column": 3, "mapping": "0=Background,1=Defect"},
                    },
                    "raw_labels_present": [int(value) for value in unique],
                    "class_ids_present": present,
                    "class_names_present": [CLASS_NAMES[value] for value in present],
                    "class_point_counts": histogram,
                }
            )
            language.append(
                {
                    "schema_version": "zb3d-cps3dseg-language-v1",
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
        split_copy = MANIFEST_DIR / f"{split}.txt"
        split_copy.write_bytes((SOURCE_SPLITS / f"{split}.txt").read_bytes())
        summaries[split] = {
            "clouds": len(manifest),
            "normal_clouds": normal_clouds,
            "abnormal_clouds": abnormal_clouds,
            "points": points_total,
            "defect_points": defect_total,
            "split_sha256": digest_file(split_copy),
            "manifest_language_aligned": len(manifest) == len(language) and all(a["sample_id"] == b["sample_id"] for a, b in zip(manifest, language)),
        }
    report = {
        "schema_version": "zb3d-cps3dseg-preparation-report-v1",
        "dataset_root": str(DATASET),
        "dataset_copied": False,
        "classes": CLASS_NAMES,
        "splits": summaries,
        "errors": all_errors,
        "status": "PASS" if not all_errors and all(item["manifest_language_aligned"] for item in summaries.values()) else "FAIL",
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "dataset_preparation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
