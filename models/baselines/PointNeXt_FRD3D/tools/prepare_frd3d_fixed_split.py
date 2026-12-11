from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

SEED = 20260816
SPLITS = ("train", "val", "test")
DEFECT_COLUMNS = ("Scratch_points", "Pit_points", "Bump_points", "Stain_points")

QUOTAS = {
    ("normal", "pipe"): (119, 26, 25),
    ("normal", "head"): (21, 4, 5),
    ("scratch", "pipe"): (63, 13, 14),
    ("scratch", "head"): (7, 2, 1),
    ("pit", "pipe"): (63, 13, 14),
    ("pit", "head"): (7, 2, 1),
    ("bump", "pipe"): (63, 13, 14),
    ("bump", "head"): (7, 2, 1),
    ("stain", "pipe"): (63, 13, 14),
    ("stain", "head"): (7, 2, 1),
    ("mixed", "pipe"): (238, 51, 51),
    ("mixed", "head"): (49, 10, 11),
}


def stable_key(sample_id: str) -> str:
    return hashlib.sha256(f"{SEED}:{sample_id}".encode("utf-8")).hexdigest()


def presence_signature(row: dict[str, str]) -> str:
    return "".join("1" if int(row[name]) > 0 else "0" for name in DEFECT_COLUMNS)


def assign_simple(rows: list[dict[str, str]], quotas: tuple[int, int, int]):
    ordered = sorted(rows, key=lambda row: stable_key(row["sample_id"]))
    assigned: dict[str, str] = {}
    offset = 0
    for split, count in zip(SPLITS, quotas):
        for row in ordered[offset : offset + count]:
            assigned[row["sample_id"]] = split
        offset += count
    assert offset == len(ordered)
    return assigned


def assign_mixed(rows: list[dict[str, str]], quotas: tuple[int, int, int]):
    """Greedy deterministic multi-label assignment with exact split capacities."""
    signatures = Counter(presence_signature(row) for row in rows)
    totals = {
        name: sum(int(row[name]) > 0 for row in rows)
        for name in DEFECT_COLUMNS
    }
    capacity = dict(zip(SPLITS, quotas))
    fractions = {split: capacity[split] / len(rows) for split in SPLITS}
    targets = {
        split: {name: totals[name] * fractions[split] for name in DEFECT_COLUMNS}
        for split in SPLITS
    }
    current = {split: {name: 0 for name in DEFECT_COLUMNS} for split in SPLITS}
    assigned_count = {split: 0 for split in SPLITS}
    ordered = sorted(
        rows,
        key=lambda row: (
            signatures[presence_signature(row)],
            -sum(int(row[name]) > 0 for name in DEFECT_COLUMNS),
            stable_key(row["sample_id"]),
        ),
    )
    assigned: dict[str, str] = {}
    for row in ordered:
        present = [name for name in DEFECT_COLUMNS if int(row[name]) > 0]
        candidates = [split for split in SPLITS if assigned_count[split] < capacity[split]]
        if not candidates:
            raise RuntimeError("No split capacity remains")

        def score(split: str):
            need = sum(max(targets[split][name] - current[split][name], 0.0) for name in present)
            remaining = capacity[split] - assigned_count[split]
            return (need, remaining, -SPLITS.index(split))

        split = max(candidates, key=score)
        assigned[row["sample_id"]] = split
        assigned_count[split] += 1
        for name in present:
            current[split][name] += 1
    if tuple(assigned_count[name] for name in SPLITS) != quotas:
        raise RuntimeError(f"Mixed assignment quota mismatch: {assigned_count} != {quotas}")
    return assigned


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root",
        default=r"__FRD3D_ROOT__",
    )
    parser.add_argument(
        "--output",
        default=r"__BASELINES_ROOT__/PointNeXt_FRD3D/data_splits/FRD3D_fixed_v1",
    )
    args = parser.parse_args()
    dataset_root = Path(args.dataset_root)
    npy_root = dataset_root / "PointCloud_NPY"
    manifest_path = dataset_root / "pointcloud_manifest.csv"
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    with manifest_path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1010:
        raise RuntimeError(f"Expected 1010 samples, found {len(rows)}")

    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        category = row["category_folder"].lower()
        part = "head" if row["sample_id"].startswith("head_") else "pipe"
        row["part_type"] = part
        row["relative_npy"] = str(Path(category) / f"{row['sample_id']}.npy").replace("\\", "/")
        npy_path = npy_root / row["relative_npy"]
        if not npy_path.is_file():
            raise FileNotFoundError(npy_path)
        row["npy_bytes_actual"] = str(npy_path.stat().st_size)
        row["presence_signature"] = presence_signature(row)
        grouped[(category, part)].append(row)

    assignments: dict[str, str] = {}
    for group, quotas in QUOTAS.items():
        group_rows = grouped[group]
        if len(group_rows) != sum(quotas):
            raise RuntimeError(f"Group {group} has {len(group_rows)} rows, expected {sum(quotas)}")
        result = assign_mixed(group_rows, quotas) if group[0] == "mixed" else assign_simple(group_rows, quotas)
        assignments.update(result)
    if len(assignments) != 1010:
        raise RuntimeError(f"Assigned {len(assignments)} samples, expected 1010")

    rows = sorted(rows, key=lambda row: (SPLITS.index(assignments[row["sample_id"]]), row["relative_npy"]))
    for row in rows:
        row["split"] = assignments[row["sample_id"]]

    for split in SPLITS:
        lines = [row["relative_npy"] for row in rows if row["split"] == split]
        (output / f"{split}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fieldnames = [
        "sample_id", "split", "category_folder", "part_type", "relative_npy",
        "presence_signature", "n_valid_points", "Background_points",
        *DEFECT_COLUMNS, "npy_bytes_actual",
    ]
    with (output / "split_manifest.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "protocol": "FRD3D_fixed_v1",
        "seed": SEED,
        "dataset_root": str(dataset_root),
        "split_counts": Counter(row["split"] for row in rows),
        "category_counts": {
            split: Counter(row["category_folder"] for row in rows if row["split"] == split)
            for split in SPLITS
        },
        "part_counts": {
            split: Counter(row["part_type"] for row in rows if row["split"] == split)
            for split in SPLITS
        },
        "presence_counts": {
            split: {
                name.replace("_points", ""): sum(
                    int(row[name]) > 0 for row in rows if row["split"] == split
                )
                for name in DEFECT_COLUMNS
            }
            for split in SPLITS
        },
        "point_label_counts": {
            split: {
                name.replace("_points", ""): sum(
                    int(row[name]) for row in rows if row["split"] == split
                )
                for name in ("Background_points", *DEFECT_COLUMNS)
            }
            for split in SPLITS
        },
        "note": "File-level frozen split. Physical specimen IDs were not available.",
    }
    (output / "split_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    manifest_sha = hashlib.sha256((output / "split_manifest.csv").read_bytes()).hexdigest()
    (output / "protocol_sha256.json").write_text(
        json.dumps({"split_manifest.csv": manifest_sha}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved fixed split to: {output}")


if __name__ == "__main__":
    main()
