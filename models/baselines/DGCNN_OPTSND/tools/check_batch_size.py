from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dgcnn_optsnd.data import OPTSNDDGCNNTrainDataset  # noqa: E402
from dgcnn_optsnd.model import DGCNNSemanticSeg  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    dataset = OPTSNDDGCNNTrainDataset(
        r"__PUBLIC_DATA_ROOT__/OPT-SND",
        ROOT / "data_splits",
        ROOT / "cache" / "train_blocks_3mm.json",
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        drop_last=True,
    )
    model = DGCNNSemanticSeg().to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    batch = next(iter(loader))
    feature = batch["feature"].to(device)
    target = batch["label"].to(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    logits = model(feature)
    loss = torch.nn.functional.cross_entropy(logits, target)
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize(device)
    result = {
        "status": "ok",
        "batch_size": args.batch_size,
        "points_per_block": feature.shape[-1],
        "input_shape": list(feature.shape),
        "output_shape": list(logits.shape),
        "loss": float(loss.item()),
        "seconds": time.perf_counter() - started,
        "allocated_gib": torch.cuda.memory_allocated(device) / 2**30,
        "reserved_gib": torch.cuda.memory_reserved(device) / 2**30,
        "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        "total_gib": torch.cuda.get_device_properties(device).total_memory / 2**30,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

