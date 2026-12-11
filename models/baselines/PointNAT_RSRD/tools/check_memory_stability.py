from __future__ import annotations

import argparse
import gc
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pointnat_rsrd.data import RSRDPointNATTrainDataset  # noqa: E402
from pointnat_rsrd.model import PointNATSemanticSeg  # noqa: E402


def gib(value: int) -> float:
    return value / 2**30


def summarize_live_cuda_tensors(limit: int = 20) -> None:
    gc.collect()
    counts: Counter[tuple] = Counter()
    bytes_by_key: Counter[tuple] = Counter()
    for obj in gc.get_objects():
        try:
            if not isinstance(obj, torch.Tensor) or not obj.is_cuda:
                continue
            key = (
                tuple(obj.shape),
                str(obj.dtype).removeprefix("torch."),
                type(obj.grad_fn).__name__ if obj.grad_fn is not None else "leaf",
            )
            counts[key] += 1
            bytes_by_key[key] += obj.numel() * obj.element_size()
        except (ReferenceError, RuntimeError):
            continue
    print("LIVE CUDA TENSORS (largest total bytes):")
    for key, total_bytes in bytes_by_key.most_common(limit):
        print(
            f"  count={counts[key]:4d} total={total_bytes / 2**20:8.2f} MiB "
            f"shape={key[0]} dtype={key[1]} grad_fn={key[2]}"
        )


def run_encoder_stages(model, position, feature, stage_count):
    positions, features = [position], [feature]
    pe = None
    for stage_index in range(stage_count):
        if stage_index == 0:
            next_position, next_feature, _ = model.encoder.encoder[stage_index](
                [positions[-1], features[-1], pe]
            )
        else:
            next_position, next_feature, _ = model.encoder.encoder[stage_index][0](
                [positions[-1], features[-1], pe]
            )
            if model.encoder.blocks[stage_index] > 1:
                delta_position, _ = model.encoder.pe_grouper[stage_index](
                    next_position, next_position, None
                )
                pe = model.encoder.pe_encoder[stage_index](delta_position)
                next_position, next_feature, _ = model.encoder.encoder[stage_index][
                    1:
                ]([next_position, next_feature, pe])
        positions.append(next_position)
        features.append(next_feature)
    return positions, features


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument(
        "--mode", choices=("forward", "grad", "backward", "train"), default="train"
    )
    parser.add_argument("--tensor-summary", action="store_true")
    parser.add_argument("--no-clip", action="store_true")
    parser.add_argument(
        "--component", choices=("full", "head", "encoder"), default="full"
    )
    parser.add_argument("--encoder-stages", type=int, default=5)
    args = parser.parse_args()

    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    dataset = RSRDPointNATTrainDataset(
        ROOT / "data" / "rsrd_official90_v1" / "cache",
        ROOT / "data_splits",
        loop=1,
        limit=args.batch_size,
    )
    batch = next(
        iter(DataLoader(dataset, batch_size=args.batch_size, num_workers=0))
    )
    position = batch["pos"].to(device)
    feature = batch["x"].to(device)
    target = batch["y"].to(device)

    model = PointNATSemanticSeg().to(device).train()
    criterion = nn.CrossEntropyLoss(label_smoothing=0.2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=1e-4)
    head_input = torch.randn(
        args.batch_size, model.decoder.out_channels, position.shape[1], device=device
    )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    baseline_allocated = None
    baseline_reserved = None
    last_loss = 0.0

    for step in range(1, args.steps + 1):
        if args.mode == "forward":
            with torch.no_grad():
                if args.component == "full":
                    logits = model(position, feature)
                    loss = criterion(logits, target)
                elif args.component == "head":
                    logits = model.head(head_input)
                    loss = criterion(logits, target)
                else:
                    encoder_positions, encoded = run_encoder_stages(
                        model, position, feature, args.encoder_stages
                    )
                    logits = encoded[-1]
                    loss = sum(t.float().mean() for t in encoded)
                last_loss = float(loss.item())
            del logits
            del loss
            if args.component == "encoder":
                del encoder_positions, encoded
        else:
            model.zero_grad(set_to_none=True)
            if args.component == "full":
                logits = model(position, feature)
                loss = criterion(logits, target)
            elif args.component == "head":
                logits = model.head(head_input)
                loss = criterion(logits, target)
            else:
                encoder_positions, encoded = run_encoder_stages(
                    model, position, feature, args.encoder_stages
                )
                logits = encoded[-1]
                loss = sum(t.float().mean() for t in encoded)
            if args.mode == "grad":
                gradients = torch.autograd.grad(
                    loss,
                    tuple(parameter for parameter in model.parameters() if parameter.requires_grad),
                    allow_unused=True,
                )
                del gradients
            else:
                loss.backward()
                if not args.no_clip:
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                if args.mode == "train":
                    optimizer.step()
            last_loss = float(loss.item())
            del logits, loss
            if args.component == "encoder":
                del encoder_positions, encoded

        if step == 5 or step % 25 == 0 or step == args.steps:
            torch.cuda.synchronize(device)
            allocated = torch.cuda.memory_allocated(device)
            reserved = torch.cuda.memory_reserved(device)
            if step == 5:
                baseline_allocated = allocated
                baseline_reserved = reserved
            print(
                f"step={step:03d} loss={last_loss:.6f} "
                f"allocated={gib(allocated):.3f} GiB "
                f"reserved={gib(reserved):.3f} GiB "
                f"peak={gib(torch.cuda.max_memory_allocated(device)):.3f} GiB"
            )
            if args.tensor_summary and (step == 5 or step == args.steps):
                summarize_live_cuda_tensors()

    assert baseline_allocated is not None
    assert baseline_reserved is not None
    allocated_growth = torch.cuda.memory_allocated(device) - baseline_allocated
    reserved_growth = torch.cuda.memory_reserved(device) - baseline_reserved
    print(
        f"RESULT mode={args.mode} steps={args.steps} "
        f"allocated_growth={allocated_growth / 2**20:.2f} MiB "
        f"reserved_growth={reserved_growth / 2**20:.2f} MiB"
    )
    if allocated_growth > 256 * 2**20:
        raise RuntimeError(
            "Live CUDA allocation grew by more than 256 MiB after warm-up"
        )


if __name__ == "__main__":
    main()
