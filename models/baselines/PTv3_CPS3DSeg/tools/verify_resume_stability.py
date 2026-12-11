from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ptv3_cps3dseg.constants import CLASS_NAMES, CLASS_WEIGHTS, SEED  # noqa: E402
from ptv3_cps3dseg.data import (  # noqa: E402
    CPS3DSegPTv3TrainDataset,
    collate_clouds,
)
from ptv3_cps3dseg.losses import CELovaszLoss  # noqa: E402
from ptv3_cps3dseg.model import build_ptv3  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--epoch", type=int, default=8)
    parser.add_argument("--dataset-index", type=int, default=246)
    parser.add_argument(
        "--data-root", default=r"__PUBLIC_DATA_ROOT__/CPS3D-Seg/PointNeXt_CPS3Dseg_z"
    )
    parser.add_argument("--split-root", default=str(ROOT / "data_splits"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)

    dataset = CPS3DSegPTv3TrainDataset(
        args.data_root, args.split_root, loop=3, seed=SEED
    )
    dataset.set_epoch(args.epoch)
    sample = dataset[args.dataset_index]
    batch = collate_clouds([sample])
    data = {
        "coord": batch["coord"].to(device),
        "grid_coord": batch["grid_coord"].to(device),
        "feat": batch["feat"].to(device),
        "offset": batch["offset"].to(device),
    }
    target = batch["label"].to(device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build_ptv3(num_classes=len(CLASS_NAMES), in_channels=3).to(device)
    model.load_state_dict(checkpoint["model"])
    model.train()
    criterion = CELovaszLoss(
        weight=torch.as_tensor(CLASS_WEIGHTS, dtype=torch.float32, device=device)
    )
    model.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
        logits = model(data)
    if not torch.isfinite(logits).all():
        raise FloatingPointError("BF16 verification logits are non-finite")
    with torch.autocast(device_type="cuda", enabled=False):
        loss = criterion(logits, target)
    if not torch.isfinite(loss):
        raise FloatingPointError("BF16 verification loss is non-finite")
    (loss / 5.0).backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    if not torch.isfinite(grad_norm):
        raise FloatingPointError("BF16 verification gradient is non-finite")
    print(
        "[PASS] exact former failure sample under repaired path: "
        f"epoch={args.epoch} dataset_index={args.dataset_index} "
        f"sample={sample['sample_id']} points={len(target):,} "
        f"labels={torch.bincount(target, minlength=2).tolist()} "
        f"logit_absmax={float(logits.float().abs().max()):.6g} "
        f"loss={float(loss):.6g} preclip_grad_norm={float(grad_norm):.6g}; "
        "optimizer_step=False"
    )


if __name__ == "__main__":
    main()
