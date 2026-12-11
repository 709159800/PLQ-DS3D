from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("CUMM_CUDA_ARCH_LIST", "12.0")
os.environ.setdefault("CUMM_DISABLE_JIT", "1")
os.environ.setdefault("SPCONV_DISABLE_JIT", "1")

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LIBS = ROOT / "libs"
if str(LIBS) not in sys.path:
    sys.path.insert(0, str(LIBS))

from frd3d_kpconvx.data import read_split
from frd3d_kpconvx.model import FRD3DKPConvX
from frd3d_eval_core import evaluate_paths, print_metrics, save_evaluation


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description="KPConvX-L fixed FRD3D Test-152")
    parser.add_argument("--config", default=str(ROOT / "configs" / "frd3d_kpconvx_l.yaml"))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--coverage", type=int, default=1, choices=[1])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-visuals", action="store_true")
    parser.add_argument("--cache-cleanup", choices=["auto", "off"], default="auto")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    model = FRD3DKPConvX(
        input_channels=1,
        num_classes=5,
        subsample_size=float(cfg["voxel_size"]),
        neighbor_limits=tuple(cfg["model"]["neighbor_limits"]),
        layer_blocks=tuple(cfg["model"]["layer_blocks"]),
    ).to(device)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload.get("model", payload)
    model.load_state_dict({key.removeprefix("module."): value for key, value in state.items()}, strict=True)
    test_file = Path(cfg["split_root"]) / cfg["test"]["split_file"]
    if sha256(test_file).upper() != str(cfg["test"]["expected_test_sha256"]).upper():
        raise RuntimeError(f"Fixed Test-152 SHA256 mismatch: {test_file}")
    relative = read_split(Path(cfg["split_root"]), cfg["test"]["split_file"])
    if args.limit > 0:
        relative = relative[: args.limit]
    paths = [Path(cfg["data_root"]) / item for item in relative]
    ids = [path.stem for path in paths]
    stats = json.loads((Path(cfg["metadata_root"]) / "luminance_stats.json").read_text(encoding="utf-8"))
    run_name = checkpoint.parent.parent.name
    output = ROOT / "test_results" / "fixed_152" / f"{run_name}__{checkpoint.stem}__{datetime.now():%Y%m%d-%H%M%S}"
    print(f"[FRD3D] Fixed Test-152 checkpoint: {checkpoint}")
    print(f"[FRD3D] Complete raw clouds: {len(paths)} | voxel=0.01 mm | coverage=1")
    result = evaluate_paths(
        model, paths, ids, float(cfg["voxel_size"]), int(cfg["eval_voxel_max"]),
        float(stats["p1"]), float(stats["p99"]), device,
        save_dir=None if args.no_visuals else output,
        cache_cleanup=args.cache_cleanup,
    )
    metadata = {
        "dataset": "FRD3D", "protocol": "FRD3D_fixed152_v1", "split": "FRD3D_fixed_v1/test.txt",
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
        "checkpoint_epoch": int(payload.get("epoch", -1)), "voxel_size_mm": float(cfg["voxel_size"]),
        "fragment_voxels": int(cfg["eval_voxel_max"]), "core_voxels": int(cfg["eval_core_points"]),
        "coverage": 1, "visuals_saved": not args.no_visuals, "cache_cleanup": args.cache_cleanup,
    }
    save_evaluation(result, output, metadata)
    print_metrics("[FRD3D] Test", result)
    print(f"[FRD3D] Results: {output}")


if __name__ == "__main__":
    main()
