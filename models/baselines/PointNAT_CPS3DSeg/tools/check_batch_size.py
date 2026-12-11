from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pointnat_cps3dseg.constants import CLASS_WEIGHTS  # noqa: E402
from pointnat_cps3dseg.data import CPS3DSegPointNATTrainDataset  # noqa: E402
from pointnat_cps3dseg.model import PointNATSemanticSeg  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    dataset = CPS3DSegPointNATTrainDataset(
        r"__PUBLIC_DATA_ROOT__/CPS3D-Seg/PointNeXt_CPS3Dseg_z",
        ROOT / "data_splits",
        loop=1,
        limit=args.batch_size,
    )
    batch = next(iter(DataLoader(dataset, batch_size=args.batch_size, num_workers=0)))
    model = PointNATSemanticSeg().to(device).train()
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(CLASS_WEIGHTS, device=device)
    )
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    logits = model(
        batch["pos"].to(device),
        batch["x"].to(device),
    )
    loss = criterion(logits, batch["y"].to(device))
    loss.backward()
    torch.cuda.synchronize(device)
    print(
        f"batch={args.batch_size} status=ok loss={loss.item():.6f} "
        f"seconds={time.perf_counter() - started:.3f} "
        f"peak_allocated_gib={torch.cuda.max_memory_allocated(device) / 2**30:.3f} "
        f"peak_reserved_gib={torch.cuda.max_memory_reserved(device) / 2**30:.3f}"
    )


if __name__ == "__main__":
    main()
