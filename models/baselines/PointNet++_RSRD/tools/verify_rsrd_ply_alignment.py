from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from evaluate_rsrd_fixed import read_pcd_rgb


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "rsrd_official90_v1"
PLY_DTYPE = np.dtype(
    [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
        ("gt_label", "<f4"),
        ("pred_label", "<f4"),
        ("defect_probability", "<f4"),
    ]
)
FOLDERS = ("rgb_with_scalars", "gt_label_color", "pred_label_color")


def read_ply(path: Path) -> np.ndarray:
    with path.open("rb") as stream:
        vertex_count = None
        while True:
            line = stream.readline()
            if not line:
                raise RuntimeError(f"Missing PLY end_header: {path}")
            decoded = line.decode("ascii").strip()
            if decoded.startswith("element vertex "):
                vertex_count = int(decoded.rsplit(" ", 1)[1])
            if decoded == "end_header":
                break
        if vertex_count is None:
            raise RuntimeError(f"Missing PLY vertex count: {path}")
        vertices = np.fromfile(stream, dtype=PLY_DTYPE, count=vertex_count)
    if len(vertices) != vertex_count:
        raise RuntimeError(f"Truncated PLY: {path}")
    return vertices


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--sample-id", required=True)
    args = parser.parse_args()

    with (DATA_ROOT / "metadata" / "manifest.csv").open(
        "r", encoding="utf-8", newline=""
    ) as stream:
        rows = {row["sample_id"]: row for row in csv.DictReader(stream)}
    row = rows[args.sample_id]
    cache_path = ROOT / row["cache_path"]
    pcd_path = ROOT / row["source_pcd"]
    points = np.load(cache_path, allow_pickle=False)
    expected_xyz = points[:, :3].astype(np.float32, copy=False)
    expected_gt = points[:, 3].astype(np.float32, copy=False)
    expected_rgb = read_pcd_rgb(pcd_path, len(points))

    report = {
        "status": "PASS",
        "sample_id": args.sample_id,
        "points": len(points),
        "cache": str(cache_path),
        "pcd": str(pcd_path),
        "folders": {},
    }
    for folder in FOLDERS:
        path = args.result_dir / folder / f"{args.sample_id}.ply"
        vertices = read_ply(path)
        xyz = np.column_stack((vertices["x"], vertices["y"], vertices["z"]))
        if not np.array_equal(xyz, expected_xyz):
            raise RuntimeError(f"XYZ/order mismatch: {path}")
        if not np.array_equal(vertices["gt_label"], expected_gt):
            raise RuntimeError(f"GT scalar mismatch: {path}")
        probability = vertices["defect_probability"]
        if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
            raise RuntimeError(f"Invalid probability: {path}")
        if folder == "rgb_with_scalars":
            rgb = np.column_stack(
                (vertices["red"], vertices["green"], vertices["blue"])
            )
            if not np.array_equal(rgb, expected_rgb):
                raise RuntimeError(f"RGB/order mismatch: {path}")
        report["folders"][folder] = {
            "path": str(path),
            "vertices": len(vertices),
            "probability_min": float(probability.min()),
            "probability_max": float(probability.max()),
        }

    output = args.result_dir / "ply_alignment_verification.json"
    output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[PASS] report={output}")


if __name__ == "__main__":
    main()
