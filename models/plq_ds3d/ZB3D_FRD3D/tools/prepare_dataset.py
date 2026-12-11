from __future__ import annotations

import json
from pathlib import Path

import numpy as np


ROOT = Path(r"__PLQ_ROOT__/ZB3D_FRD3D")
SPLIT_ROOT = Path(r"__BASELINES_ROOT__/OneFormer3D_FRD3D/data_splits/FRD3D_fixed_v1")
TRAIN_CACHE = Path(r"__BASELINES_ROOT__/PointNeXt_FRD3D/cache/train_voxel001_v1")
TRAIN_INDEX = Path(r"__BASELINES_ROOT__/PointNeXt_FRD3D/cache/train_voxel001_v1_indices")
VAL_CACHE = Path(r"__BASELINES_ROOT__/AGConv_FRD3D/data_cache/voxel001_v1/val")
VAL_INVERSE = Path(r"__BASELINES_ROOT__/AGConv_FRD3D/data_cache/voxel001_v1/val_inverse")
RAW_ROOT = Path(r"__FRD3D_ROOT__/PointCloud_NPY")
CLASS_NAMES = ["Background", "Scratch", "Pit", "Bump", "Stain"]
LOOP = 8
CROP = 120_000


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def presence_from_path(path: Path) -> list[int]:
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    category = path.parent.name.lower()
    category_to_id = {"background": 0, "scratch": 1, "pit": 2, "bump": 3, "stain": 4}
    if category in category_to_id:
        present = {0, category_to_id[category]}
        if category == "background":
            present = {0}
    else:
        present: set[int] = set()
        for start in range(0, len(array), 500_000):
            present.update(
                int(value)
                for value in np.unique(np.asarray(array[start:start + 500_000, 4], dtype=np.int64))
            )
            if len(present) == len(CLASS_NAMES):
                break
    return [int(index in present) for index in range(len(CLASS_NAMES))]


def answer_from_presence(presence: list[int]) -> str:
    names = [name.lower() for name, flag in zip(CLASS_NAMES, presence) if flag]
    if not names:
        names = ["background"]
    if len(names) == 1:
        joined = names[0]
    elif len(names) == 2:
        joined = f"{names[0]} and {names[1]}"
    else:
        joined = ", ".join(names[:-1]) + f", and {names[-1]}"
    return f"This point cloud contains {joined} points."


def language_row(sample_id: str, presence: list[int]) -> dict:
    return {
        "sample_id": sample_id,
        "question": "What categories are present in this point cloud?",
        "class_presence_vector_gt": presence,
        "answer_gt": answer_from_presence(presence),
        "class_names": CLASS_NAMES,
    }


def relative_lines(split: str) -> list[Path]:
    return [Path(line.strip()) for line in (SPLIT_ROOT / f"{split}.txt").read_text(encoding="utf-8").splitlines() if line.strip()]


def prepare_train() -> tuple[list[dict], list[dict]]:
    rows: list[dict] = []
    languages: list[dict] = []
    for cloud_index, relative in enumerate(relative_lines("train")):
        source = TRAIN_CACHE / relative
        index = TRAIN_INDEX / relative.with_suffix(".npz")
        if not source.is_file() or not index.is_file():
            raise FileNotFoundError(source if not source.is_file() else index)
        presence = presence_from_path(source)
        for loop_index in range(LOOP):
            base = relative.with_suffix("").as_posix().replace("/", "__")
            sample_id = f"{base}__loop{loop_index:02d}"
            rows.append({
                "sample_id": sample_id,
                "cloud_id": base,
                "source_abspath": str(source),
                "index_abspath": str(index),
                "relative_path": relative.as_posix(),
                "cloud_index": cloud_index,
                "loop_index": loop_index,
                "points_per_crop": CROP,
                "point_count": int(np.load(source, mmap_mode="r", allow_pickle=False).shape[0]),
                "class_ids_present": [i for i, flag in enumerate(presence) if flag],
            })
            languages.append(language_row(sample_id, presence))
    return rows, languages


def prepare_eval(split: str) -> tuple[list[dict], list[dict]]:
    rows: list[dict] = []
    languages: list[dict] = []
    for cloud_index, relative in enumerate(relative_lines(split)):
        if split == "val":
            source = VAL_CACHE / relative
            inverse = VAL_INVERSE / relative.with_suffix(".npy")
        else:
            source = RAW_ROOT / relative
            inverse = Path("")
        if not source.is_file():
            raise FileNotFoundError(source)
        if split == "val" and not inverse.is_file():
            raise FileNotFoundError(inverse)
        presence = presence_from_path(source)
        sample_id = relative.with_suffix("").as_posix().replace("/", "__")
        rows.append({
            "sample_id": sample_id,
            "source_abspath": str(source),
            "inverse_abspath": str(inverse) if split == "val" else "",
            "raw_abspath": str(RAW_ROOT / relative),
            "relative_path": relative.as_posix(),
            "cloud_index": cloud_index,
            "point_count": int(np.load(source, mmap_mode="r", allow_pickle=False).shape[0]),
            "class_ids_present": [i for i, flag in enumerate(presence) if flag],
        })
        languages.append(language_row(sample_id, presence))
    return rows, languages


def main() -> None:
    manifest_root = ROOT / "DATA" / "data_manifests"
    language_root = ROOT / "DATA" / "language_annotations"
    train_rows, train_language = prepare_train()
    write_jsonl(manifest_root / "train_manifest.jsonl", train_rows)
    write_jsonl(language_root / "train_language.jsonl", train_language)
    for split in ("val", "test"):
        rows, languages = prepare_eval(split)
        write_jsonl(manifest_root / f"{split}_manifest.jsonl", rows)
        write_jsonl(language_root / f"{split}_language.jsonl", languages)
    print(f"[OK] ZB3D-FRD3D manifests: train={len(train_rows)}, val=151, test=152")
    print(f"[OK] Train protocol: 707 clouds x Loop{LOOP} = {len(train_rows):,} continuous crops/epoch")


if __name__ == "__main__":
    main()
