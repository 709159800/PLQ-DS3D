from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


PLY_DTYPE = np.dtype(
    [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
        ("scalar_label", "<f4"),
        ("defect_probability", "<f4"),
    ]
)
FOLDERS = [
    "raw_with_gt_scalar",
    "raw_with_pred_scalar",
    "gt_label_color",
    "pred_label_color",
    "defect_probability",
]


def read_ply(path: Path):
    header = []
    with path.open("rb") as stream:
        while True:
            line = stream.readline()
            if not line:
                raise RuntimeError(f"Missing end_header: {path}")
            decoded = line.decode("ascii").rstrip("\r\n")
            header.append(decoded)
            if decoded == "end_header":
                break
        vertex_line = next(
            item for item in header if item.startswith("element vertex ")
        )
        vertex_count = int(vertex_line.rsplit(" ", 1)[1])
        vertices = np.fromfile(stream, dtype=PLY_DTYPE, count=vertex_count)
    if len(vertices) != vertex_count:
        raise RuntimeError(f"Truncated PLY: {path}")
    xyz = np.column_stack(
        [vertices["x"], vertices["y"], vertices["z"]]
    )
    return header, vertices, xyz


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_dir", required=True)
    parser.add_argument("--sample_id", required=True)
    parser.add_argument(
        "--data_root",
        default=str(
            Path(__file__).resolve().parents[1]
            / "data"
            / "cps3dseg_z_v2"
        ),
    )
    args = parser.parse_args()

    result_dir = Path(args.result_dir)
    source = (
        Path(args.data_root) / "raw" / f"{args.sample_id}.npy"
    )
    points = np.load(source, allow_pickle=False)
    expected_xyz = points[:, :3].astype(np.float32, copy=False)
    expected_target = points[:, 3].astype(np.float32, copy=False)

    report = {
        "status": "PASS",
        "sample_id": args.sample_id,
        "source": str(source),
        "source_points": len(points),
        "folders": {},
    }
    reference_xyz = None
    for folder in FOLDERS:
        path = result_dir / folder / f"{args.sample_id}.ply"
        header, vertices, xyz = read_ply(path)
        if len(vertices) != len(points):
            raise RuntimeError(f"Point count mismatch in {path}")
        if not np.array_equal(xyz, expected_xyz):
            raise RuntimeError(f"XYZ/order mismatch in {path}")
        if reference_xyz is not None and not np.array_equal(xyz, reference_xyz):
            raise RuntimeError(f"Cross-folder XYZ mismatch in {path}")
        reference_xyz = xyz
        probability = vertices["defect_probability"]
        if not np.isfinite(probability).all():
            raise RuntimeError(f"Non-finite probability in {path}")
        if probability.min(initial=0.0) < 0.0 or probability.max(initial=0.0) > 1.0:
            raise RuntimeError(f"Probability outside [0, 1] in {path}")
        if folder in ("raw_with_gt_scalar", "gt_label_color"):
            if not np.array_equal(vertices["scalar_label"], expected_target):
                raise RuntimeError(f"GT scalar mismatch in {path}")

        report["folders"][folder] = {
            "path": str(path),
            "vertices": len(vertices),
            "scalar_min": float(vertices["scalar_label"].min(initial=0.0)),
            "scalar_max": float(vertices["scalar_label"].max(initial=0.0)),
            "probability_min": float(probability.min(initial=0.0)),
            "probability_max": float(probability.max(initial=0.0)),
            "header_properties": [
                line for line in header if line.startswith("property ")
            ],
        }

    output = result_dir / "ply_alignment_verification.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
