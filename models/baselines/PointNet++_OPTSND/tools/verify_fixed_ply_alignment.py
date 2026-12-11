from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RAW_TO_PAPER6 = np.asarray([0, 1, 2, 3, 4, 0, 1, 5], dtype=np.int64)
PLY_DTYPE = np.dtype(
    [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("nx", "<f4"),
        ("ny", "<f4"),
        ("nz", "<f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
        ("scalar_label", "<f4"),
    ]
)


def read_ply(path: Path):
    header = []
    with path.open("rb") as stream:
        while True:
            line = stream.readline()
            if not line:
                raise ValueError(f"{path}: truncated PLY header")
            text = line.decode("ascii").strip()
            header.append(text)
            if text == "end_header":
                break
        vertex_line = next(line for line in header if line.startswith("element vertex "))
        vertex_count = int(vertex_line.rsplit(" ", 1)[1])
        vertices = np.fromfile(stream, dtype=PLY_DTYPE, count=vertex_count)
    return header, vertices


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--sample_id", required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "data_splits" / "optsnd_fixed_v1" / "test_manifest.csv",
    )
    parser.add_argument(
        "--data_root",
        type=Path,
        default=ROOT.parents[1] / "DATA" / "OPT-SND",
    )
    args = parser.parse_args()

    with args.manifest.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    row = next((item for item in rows if item["sample_id"] == args.sample_id), None)
    if row is None:
        raise ValueError(f"Unknown sample_id: {args.sample_id}")

    with np.load(args.data_root / row["relative_npz"], allow_pickle=False) as archive:
        points = archive["points"].astype(np.float32, copy=False)
    xyz = points[:, :3]
    target = RAW_TO_PAPER6[points[:, 6].astype(np.int64, copy=False)]

    folders = [
        "raw_with_gt_scalar",
        "raw_with_pred_scalar",
        "gt_label_color",
        "pred_label_color",
    ]
    details = {}
    for folder in folders:
        path = args.out_dir / folder / f"{args.sample_id}.ply"
        header, vertices = read_ply(path)
        ply_xyz = np.column_stack([vertices["x"], vertices["y"], vertices["z"]])
        if len(vertices) != len(points):
            raise RuntimeError(f"{folder}: vertex count mismatch")
        if not np.array_equal(ply_xyz, xyz):
            raise RuntimeError(f"{folder}: XYZ order/value mismatch")
        if folder in {"raw_with_gt_scalar", "gt_label_color"}:
            if not np.array_equal(vertices["scalar_label"].astype(np.int64), target):
                raise RuntimeError(f"{folder}: GT scalar mismatch")
        details[folder] = {
            "path": str(path.resolve()),
            "vertices": int(len(vertices)),
            "scalar_min": float(vertices["scalar_label"].min()),
            "scalar_max": float(vertices["scalar_label"].max()),
            "header_properties": [
                line for line in header if line.startswith("property ")
            ],
        }

    report = {
        "status": "PASS",
        "sample_id": args.sample_id,
        "source_points": int(len(points)),
        "folders": details,
    }
    report_path = args.out_dir / "ply_alignment_verification.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
