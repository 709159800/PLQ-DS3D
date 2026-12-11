from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from openpoints.models import build_model_from_cfg
from openpoints.utils import EasyConfig
from openpoints.dataset import build_dataloader_from_cfg
from frd3d_eval_core import evaluate_paths, print_metrics, save_evaluation


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Fixed FRD3D Test-152 evaluator")
    parser.add_argument("--cfg", default=str(PROJECT_ROOT / "cfgs" / "frd3d" / "pointnet2-ssg-luminance.yaml"))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--coverage", type=int, default=1, choices=[1])
    parser.add_argument("--limit", type=int, default=None, help="Smoke-test only")
    parser.add_argument("--no-visuals", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    cfg = EasyConfig()
    cfg.load(args.cfg, recursive=False)
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    model = build_model_from_cfg(cfg.model).to(device)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state_dict = payload.get("model", payload.get("state_dict", payload))
    model.load_state_dict(state_dict, strict=True)

    test_loader = build_dataloader_from_cfg(
        cfg.val_batch_size, cfg.dataset, cfg.dataloader, cfg.datatransforms,
        split="test", distributed=False,
    )
    dataset = test_loader.dataset
    paths = dataset.data_paths[: args.limit] if args.limit else dataset.data_paths
    sample_ids = dataset.sample_ids[: args.limit] if args.limit else dataset.sample_ids
    run_name = checkpoint.parent.parent.name
    output = PROJECT_ROOT / "test_results" / "fixed_152" / f"{run_name}__{checkpoint.stem}__{datetime.now():%Y%m%d-%H%M%S}"
    visual_dir = None if args.no_visuals else output
    print(f"[FRD3D] Fixed Test-152 checkpoint: {checkpoint}")
    print(f"[FRD3D] Complete raw clouds: {len(paths)} | voxel=0.01 mm | coverage={args.coverage}")
    result = evaluate_paths(
        model, paths, sample_ids,
        float(cfg.dataset.common.voxel_size), int(cfg.dataset.test.voxel_max),
        float(dataset.luminance_p1), float(dataset.luminance_p99), device,
        save_dir=visual_dir,
    )
    metadata = {
        "dataset": "FRD3D",
        "fixed_split": "FRD3D_fixed_v1/test_fixed_152.txt",
        "model": "PointNet++-SSG-Luminance",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint),
        "checkpoint_epoch": int(payload.get("epoch", -1)),
        "voxel_size_mm": float(cfg.dataset.common.voxel_size),
        "voxel_max": int(cfg.dataset.test.voxel_max),
        "coverage": args.coverage,
        "visuals_saved": not args.no_visuals,
    }
    save_evaluation(result, output, metadata)
    print_metrics("[FRD3D] Test", result)
    print(f"[FRD3D] Results: {output}")


if __name__ == "__main__":
    main()
