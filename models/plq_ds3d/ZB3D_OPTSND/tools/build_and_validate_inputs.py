from __future__ import annotations

import csv
import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = Path(r"__PUBLIC_DATA_ROOT__/OPT-SND")
SOURCE_SPLITS = SOURCE_ROOT / "splits_v1"
OUTPUT_ROOT = PROJECT_ROOT / "DATA"

SPLITS = {
    "train": "train.txt",
    "val": "val.txt",
    "test": "test_unique.txt",
}

RAW_TO_ZB3D = np.asarray([0, 1, 2, 3, 4, 0, 1, 5], dtype=np.int64)
CLASS_NAMES = ["Background", "Burst", "Pit", "Stain", "Warpage", "Pinhole"]
QUESTION = "What categories are present in this point cloud?"
SCHEMA_VERSION = "zb3d-optsnd-input-v1"


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            stream.write("\n")
    os.replace(temporary, path)


def write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def english_join(names: list[str]) -> str:
    lowered = [name.lower() for name in names]
    if len(lowered) == 1:
        return lowered[0]
    if len(lowered) == 2:
        return f"{lowered[0]} and {lowered[1]}"
    return ", ".join(lowered[:-1]) + f", and {lowered[-1]}"


def make_answer(class_ids: list[int]) -> str:
    if class_ids == [0]:
        return "This point cloud contains only background points and no defects."
    names = [CLASS_NAMES[class_id] for class_id in class_ids]
    return f"This point cloud contains {english_join(names)} points."


def source_paths(split_file: str) -> list[tuple[str, Path]]:
    path = SOURCE_SPLITS / split_file
    if not path.is_file():
        raise FileNotFoundError(path)
    rows: list[tuple[str, Path]] = []
    seen: set[str] = set()
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        relative = raw_line.strip().replace("/", "\\")
        if not relative:
            continue
        key = relative.lower()
        if key in seen:
            raise RuntimeError(f"Duplicate path inside {path.name}: {relative}")
        seen.add(key)
        absolute = (SOURCE_ROOT / relative).resolve()
        try:
            absolute.relative_to(SOURCE_ROOT.resolve())
        except ValueError as error:
            raise RuntimeError(f"Path escapes source root: {relative}") from error
        if not absolute.is_file():
            raise FileNotFoundError(absolute)
        rows.append((relative.replace("\\", "/"), absolute))
    return rows


def inspect_cloud(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        if archive.files != ["points"]:
            raise RuntimeError(f"Unexpected NPZ keys in {path}: {archive.files}")
        points = archive["points"]
    if points.ndim != 2 or points.shape[1] != 7:
        raise RuntimeError(f"Expected [N,7] points in {path}, got {points.shape}")
    if points.shape[0] == 0:
        raise RuntimeError(f"Empty point cloud: {path}")
    if not np.isfinite(points).all():
        raise RuntimeError(f"Non-finite value in {path}")
    raw_float = points[:, 6]
    raw_labels = np.rint(raw_float).astype(np.int64)
    if not np.array_equal(raw_float, raw_labels.astype(raw_float.dtype)):
        raise RuntimeError(f"Non-integer label value in {path}")
    if raw_labels.min() < 0 or raw_labels.max() >= len(RAW_TO_ZB3D):
        raise RuntimeError(f"Out-of-range raw label in {path}")
    merged = RAW_TO_ZB3D[raw_labels]
    raw_counts = np.bincount(raw_labels, minlength=len(RAW_TO_ZB3D))
    merged_counts = np.bincount(merged, minlength=len(CLASS_NAMES))
    raw_present = np.flatnonzero(raw_counts).astype(int).tolist()
    class_ids = np.flatnonzero(merged_counts).astype(int).tolist()
    return {
        "point_count": int(points.shape[0]),
        "raw_labels_present": raw_present,
        "raw_point_counts": raw_counts.astype(int).tolist(),
        "class_ids_present": class_ids,
        "class_point_counts": merged_counts.astype(int).tolist(),
    }


def make_records(split: str, split_file: str) -> tuple[list[dict], list[dict]]:
    manifests: list[dict] = []
    languages: list[dict] = []
    paths = source_paths(split_file)
    for index, (relative, absolute) in enumerate(paths):
        info = inspect_cloud(absolute)
        class_ids = info["class_ids_present"]
        class_names = [CLASS_NAMES[class_id] for class_id in class_ids]
        presence = [int(class_id in class_ids) for class_id in range(len(CLASS_NAMES))]
        record_id = f"optsnd:{split}:{index:04d}"
        common = {
            "schema_version": SCHEMA_VERSION,
            "record_id": record_id,
            "dataset": "OPT-SND",
            "split": split,
            "sample_index": index,
            "sample_id": absolute.stem,
            "source_relpath": relative,
            "source_abspath": str(absolute),
        }
        manifests.append(
            {
                **common,
                "npz_key": "points",
                "point_count": info["point_count"],
                "point_record": {
                    "shape": [info["point_count"], 7],
                    "coordinates": {"columns": [0, 1, 2], "names": ["x", "y", "z"]},
                    "feature": {
                        "columns": [3, 4, 5],
                        "names": ["nx", "ny", "nz"],
                        "meaning": "数据集原有三维法向量",
                        "dimension": 3,
                    },
                    "raw_label": {"column": 6, "mapping": "raw_to_zb3d_6class"},
                },
                "raw_labels_present": info["raw_labels_present"],
                "raw_point_counts": info["raw_point_counts"],
                "class_ids_present": class_ids,
                "class_names_present": class_names,
                "class_point_counts": info["class_point_counts"],
            }
        )
        languages.append(
            {
                **common,
                "question": QUESTION,
                "class_ids_present_gt": class_ids,
                "class_names_present_gt": class_names,
                "class_presence_vector_gt": presence,
                "answer_gt": make_answer(class_ids),
                "history": [],
                "supervision_scope": "category presence and category answer only",
            }
        )
        if (index + 1) % 100 == 0 or index + 1 == len(paths):
            print(f"built {split}: {index + 1}/{len(paths)}")
    return manifests, languages


def independent_validate(split: str, manifests: list[dict], languages: list[dict]) -> tuple[list[dict], list[str]]:
    language_by_id = {row["record_id"]: row for row in languages}
    results: list[dict] = []
    failures: list[str] = []
    if len(language_by_id) != len(languages):
        failures.append(f"{split}: duplicate language record_id")
    for manifest in manifests:
        record_id = manifest["record_id"]
        errors: list[str] = []
        language = language_by_id.get(record_id)
        if language is None:
            errors.append("missing language record")
        else:
            path = Path(manifest["source_abspath"])
            if not path.is_file():
                errors.append("source file missing")
            if path.drive.upper() != "F:":
                errors.append("source is not on F drive")
            if "D:/" in str(path).replace("\\", "/").upper():
                errors.append("D-drive dependency detected")
            try:
                observed = inspect_cloud(path)
                ids = observed["class_ids_present"]
                names = [CLASS_NAMES[class_id] for class_id in ids]
                vector = [int(class_id in ids) for class_id in range(len(CLASS_NAMES))]
                expected_answer = make_answer(ids)
                checks = {
                    "point_count": manifest["point_count"] == observed["point_count"],
                    "manifest_class_ids": manifest["class_ids_present"] == ids,
                    "language_class_ids": language["class_ids_present_gt"] == ids,
                    "language_class_names": language["class_names_present_gt"] == names,
                    "presence_vector": language["class_presence_vector_gt"] == vector,
                    "question": language["question"] == QUESTION,
                    "answer_gt": language["answer_gt"] == expected_answer,
                    "history_empty": language["history"] == [],
                }
                errors.extend(name for name, passed in checks.items() if not passed)
            except Exception as error:  # validation report must retain the exact file failure
                errors.append(f"source read error: {error}")
        status = "PASS" if not errors else "FAIL"
        if errors:
            failures.append(f"{record_id}: {'; '.join(errors)}")
        results.append(
            {
                "record_id": record_id,
                "split": split,
                "sample_id": manifest["sample_id"],
                "status": status,
                "errors": errors,
            }
        )
    return results, failures


def main() -> None:
    if not SOURCE_ROOT.is_dir():
        raise FileNotFoundError(SOURCE_ROOT)
    manifests_by_split: dict[str, list[dict]] = {}
    languages_by_split: dict[str, list[dict]] = {}
    for split, split_file in SPLITS.items():
        manifests, languages = make_records(split, split_file)
        manifests_by_split[split] = manifests
        languages_by_split[split] = languages

    label_mapping = {
        "schema_version": SCHEMA_VERSION,
        "num_classes": len(CLASS_NAMES),
        "class_names": CLASS_NAMES,
        "background_class_id": 0,
        "raw_to_zb3d": {str(index): int(value) for index, value in enumerate(RAW_TO_ZB3D)},
        "classes": [
            {
                "class_id": class_id,
                "class_name": class_name,
                "source_raw_labels": np.flatnonzero(RAW_TO_ZB3D == class_id).astype(int).tolist(),
            }
            for class_id, class_name in enumerate(CLASS_NAMES)
        ],
    }
    dataset_schema = {
        "schema_version": SCHEMA_VERSION,
        "dataset": "OPT-SND",
        "source_root": str(SOURCE_ROOT),
        "source_data_copied": False,
        "npz_key": "points",
        "training_record": "N x 7 = [x, y, z, nx, ny, nz, raw_label]",
        "model_input": {
            "coordinates": "N x 3 = [x, y, z]",
            "feature": "N x 3 = 数据集原有三维法向量 [nx, ny, nz]",
        },
        "supervision": "N x 1 merged six-class point label",
        "language_question": QUESTION,
        "language_answer_scope": "Background and every class present in the point labels; no measurement answer GT",
        "first_turn_history": [],
    }
    metadata_dir = OUTPUT_ROOT / "metadata"
    manifests_dir = OUTPUT_ROOT / "data_manifests"
    language_dir = OUTPUT_ROOT / "language_annotations"
    validation_dir = OUTPUT_ROOT / "validation"
    write_json(metadata_dir / "label_mapping_6class.json", label_mapping)
    write_json(metadata_dir / "dataset_schema.json", dataset_schema)

    all_manifest_rows: list[dict] = []
    all_language_rows: list[dict] = []
    for split in SPLITS:
        manifests = manifests_by_split[split]
        languages = languages_by_split[split]
        write_jsonl(manifests_dir / f"{split}_manifest.jsonl", manifests)
        write_jsonl(language_dir / f"{split}_language.jsonl", languages)
        write_lines(manifests_dir / f"{split}.txt", [row["source_abspath"] for row in manifests])
        all_manifest_rows.extend(manifests)
        all_language_rows.extend(languages)
    write_jsonl(manifests_dir / "all_manifest.jsonl", all_manifest_rows)
    write_jsonl(language_dir / "all_language.jsonl", all_language_rows)

    # Human-readable manifest table.
    csv_path = manifests_dir / "all_manifest.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "record_id", "split", "sample_index", "sample_id", "source_abspath",
                "point_count", "raw_labels_present", "class_ids_present",
                "class_names_present", "class_presence_vector_gt",
            ],
        )
        writer.writeheader()
        language_lookup = {row["record_id"]: row for row in all_language_rows}
        for row in all_manifest_rows:
            language = language_lookup[row["record_id"]]
            writer.writerow(
                {
                    "record_id": row["record_id"],
                    "split": row["split"],
                    "sample_index": row["sample_index"],
                    "sample_id": row["sample_id"],
                    "source_abspath": row["source_abspath"],
                    "point_count": row["point_count"],
                    "raw_labels_present": ",".join(map(str, row["raw_labels_present"])),
                    "class_ids_present": ",".join(map(str, row["class_ids_present"])),
                    "class_names_present": ",".join(row["class_names_present"]),
                    "class_presence_vector_gt": ",".join(map(str, language["class_presence_vector_gt"])),
                }
            )

    # Re-open written JSONL and independently compare every annotation with its NPZ labels.
    validation_rows: list[dict] = []
    failures: list[str] = []
    split_path_sets: dict[str, set[str]] = {}
    for split in SPLITS:
        manifests = [json.loads(line) for line in (manifests_dir / f"{split}_manifest.jsonl").read_text(encoding="utf-8").splitlines() if line]
        languages = [json.loads(line) for line in (language_dir / f"{split}_language.jsonl").read_text(encoding="utf-8").splitlines() if line]
        rows, split_failures = independent_validate(split, manifests, languages)
        validation_rows.extend(rows)
        failures.extend(split_failures)
        split_path_sets[split] = {row["source_abspath"].lower() for row in manifests}
    split_names = list(SPLITS)
    overlaps = {}
    for left_index, left in enumerate(split_names):
        for right in split_names[left_index + 1:]:
            overlap = sorted(split_path_sets[left] & split_path_sets[right])
            overlaps[f"{left}_vs_{right}"] = overlap
            if overlap:
                failures.append(f"split overlap {left}/{right}: {len(overlap)}")

    summary: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset": "OPT-SND",
        "source_root": str(SOURCE_ROOT),
        "source_data_copied": False,
        "split_counts": {split: len(rows) for split, rows in manifests_by_split.items()},
        "total_clouds": len(all_manifest_rows),
        "total_points": int(sum(row["point_count"] for row in all_manifest_rows)),
        "class_names": CLASS_NAMES,
        "per_split": {},
    }
    for split, rows in manifests_by_split.items():
        sample_presence = Counter()
        point_counts = np.zeros(len(CLASS_NAMES), dtype=np.int64)
        for row in rows:
            sample_presence.update(row["class_ids_present"])
            point_counts += np.asarray(row["class_point_counts"], dtype=np.int64)
        summary["per_split"][split] = {
            "clouds": len(rows),
            "points": int(sum(row["point_count"] for row in rows)),
            "class_cloud_presence_counts": {
                CLASS_NAMES[class_id]: int(sample_presence[class_id])
                for class_id in range(len(CLASS_NAMES))
            },
            "class_point_counts": {
                CLASS_NAMES[class_id]: int(point_counts[class_id])
                for class_id in range(len(CLASS_NAMES))
            },
        }
    write_json(metadata_dir / "dataset_summary.json", summary)

    report = {
        "schema_version": SCHEMA_VERSION,
        "status": "PASS" if not failures else "FAIL",
        "validated_clouds": len(validation_rows),
        "passed_clouds": sum(row["status"] == "PASS" for row in validation_rows),
        "failed_clouds": sum(row["status"] == "FAIL" for row in validation_rows),
        "checks": [
            "NPZ exists and is on F drive",
            "NPZ contains finite N x 7 points",
            "raw labels are integers in [0,7]",
            "manifest class set equals mapped point-label class set",
            "language class ids/names equal mapped point-label class set",
            "six-dimensional presence vector equals mapped point-label class set",
            "Answer GT exactly matches the deterministic category template",
            "question is the fixed category question",
            "first-turn history is empty",
            "train/val/test source paths do not overlap",
            "no D-drive dependency exists in generated source paths",
        ],
        "split_overlap": {key: len(value) for key, value in overlaps.items()},
        "failures": failures,
    }
    write_json(validation_dir / "annotation_validation_report.json", report)
    with (validation_dir / "annotation_validation_records.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["record_id", "split", "sample_id", "status", "errors"]
        )
        writer.writeheader()
        for row in validation_rows:
            writer.writerow({**row, "errors": "; ".join(row["errors"])})

    readme = "# ZB3D OPT-SND input package\n\n"
    readme += f"- Schema: `{SCHEMA_VERSION}`\n"
    readme += f"- Raw source: `{SOURCE_ROOT}`\n"
    readme += "- Raw point clouds copied: **No**\n"
    readme += "- Point record: `N x 7 = [x, y, z, nx, ny, nz, raw_label]`\n"
    readme += "- Unified input: coordinates `XYZ`, Feature = 数据集原有三维法向量, supervision = merged six-class point Label\n"
    readme += f"- Splits: train={len(manifests_by_split['train'])}, val={len(manifests_by_split['val'])}, test={len(manifests_by_split['test'])}\n"
    readme += f"- Language question: `{QUESTION}`\n"
    readme += "- Answer GT: category names only, including Background when present; no measurement answer GT\n"
    readme += f"- Validation: **{report['status']}**, {report['passed_clouds']}/{report['validated_clouds']} records passed\n\n"
    readme += "Regenerate with:\n\n```powershell\n"
    readme += f"& '__BASELINES_ROOT__/shared_envs/pointcept_spconv/python.exe' '{Path(__file__).resolve()}'\n"
    readme += "```\n"
    write_lines(PROJECT_ROOT / "README_DATA.md", readme.splitlines())

    print(json.dumps(report, ensure_ascii=False, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
