from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from oneformer3d_rsrd import (  # noqa: E402
    RSRDDataset,
    OneFormer3DSemantic,
    list_collate,
)
from oneformer3d_rsrd.engine import (  # noqa: E402
    evaluate,
    print_metrics,
    save_metrics,
    set_seed,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--coverage", type=int, default=1)
    args = parser.parse_args()
    if args.coverage != 1:
        raise ValueError("Fixed comparison protocol requires coverage=1.")

    checkpoint_path = Path(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    set_seed(int(config["seed"]))
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    manifest = Path(config["test_manifest"])
    if not manifest.is_absolute():
        manifest = PROJECT_ROOT / manifest
    dataset = RSRDDataset(
        config["data_root"], str(manifest), training=False, seed=int(config["seed"])
    )
    if len(dataset) != 90:
        raise RuntimeError(f"Fixed test must contain 90 clouds, got {len(dataset)}")
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=list_collate,
    )
    model = OneFormer3DSemantic(
        num_classes=int(config["num_classes"]),
        voxel_size=float(config["voxel_size"]),
        in_channels=int(config["in_channels"]),
        num_channels=int(config["num_channels"]),
        min_spatial_shape=int(config["min_spatial_shape"]),
    ).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output_dir = (
        PROJECT_ROOT
        / "test_results"
        / "fixed_90"
        / f"{checkpoint_path.parent.parent.name}-{checkpoint_path.stem}-{stamp}"
    )
    print(f"[RSRD] Checkpoint: {checkpoint_path}")
    print(f"[RSRD] Fixed Test-90: {len(dataset)} complete raw point clouds")
    metrics = evaluate(
        model,
        loader,
        device,
        config["precision"],
        collect_ap=True,
        output_dir=output_dir,
        write_ply_files=True,
        description="RSRD fixed Test-90 complete raw point clouds",
    )
    metrics["checkpoint"] = str(checkpoint_path)
    metrics["coverage"] = 1
    metrics["split"] = "fixed_test_90"
    metrics["source_frame_overlap"] = {
        "test_with_train": 43,
        "test_with_val": 13,
        "duplicate_point_cloud_samples": 0
    }
    print_metrics("[RSRD] Test", metrics)
    save_metrics(metrics, output_dir)
    (output_dir / "evaluation_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[RSRD] Results: {output_dir}")


if __name__ == "__main__":
    main()
