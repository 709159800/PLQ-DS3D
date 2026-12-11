from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ptv2_frd3d.constants import (  # noqa: E402
    CLASS_NAMES,
    CLASS_WEIGHTS,
    EPOCHS,
    SEED,
    TRAIN_LOOP,
    TRAIN_POINT_MAX,
    VAL_INTERVAL,
    VOXEL_SIZE_MM,
)
from ptv2_frd3d.data import FRD3DPTv2TrainDataset, collate_clouds  # noqa: E402
from ptv2_frd3d.evaluation import evaluate_complete_split, print_metrics  # noqa: E402
from ptv2_frd3d.metrics import MetricAccumulator  # noqa: E402
from ptv2_frd3d.model import build_ptv2m2, parameter_count  # noqa: E402
from ptv2_frd3d.reporting import append_history, format_duration, save_training_curves  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "frd3d_ptv2m2.json"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--accum-steps", type=int, default=4)
    parser.add_argument("--loop", type=int, default=TRAIN_LOOP)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--val-interval", type=int, default=VAL_INTERVAL)
    parser.add_argument("--val-batch-size", type=int, default=3)
    parser.add_argument("--resume", default="")
    parser.add_argument("--run-dir", default="")
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--cache-cleanup-interval", type=int, default=5)
    parser.add_argument("--cache-cleanup-threshold", type=float, default=0.75)
    parser.add_argument("--enable-checkpointing", action="store_true")
    parser.add_argument("--disable-amp", action="store_true")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--use-class-weight", action="store_true")
    weights.add_argument("--no-class-weight", action="store_false", dest="use_class_weight")
    parser.set_defaults(use_class_weight=True)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def worker_seed(_: int) -> None:
    value = torch.initial_seed() % (2**32)
    np.random.seed(value)
    random.seed(value)


def atomic_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    epoch: int,
    epochs: int,
    accum_steps: int,
    use_amp: bool,
    cleanup_interval: int,
    cleanup_threshold: float,
) -> tuple[float, float, float, float, int, float]:
    model.train()
    accumulator = MetricAccumulator(CLASS_NAMES)
    optimizer.zero_grad(set_to_none=True)
    loss_sum = 0.0
    batches = 0
    updates = 0
    data_wait = 0.0
    compute_seconds = 0.0
    last_finished = time.perf_counter()
    progress = tqdm(loader, desc=f"Train Epoch [{epoch}/{epochs}]", dynamic_ncols=True)
    for batch_index, batch in enumerate(progress, start=1):
        data_wait += time.perf_counter() - last_finished
        group_size = min(accum_steps, len(loader) - ((batch_index - 1) // accum_steps) * accum_steps)
        started = time.perf_counter()
        data = {
            "coord": batch["coord"].to(device, non_blocking=True),
            "feat": batch["feat"].to(device, non_blocking=True),
            "offset": batch["offset"].to(device, non_blocking=True),
        }
        target = batch["label"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(data)
        if not torch.isfinite(logits).all():
            raise FloatingPointError(
                f"Non-finite model logits at batch {batch_index}; samples={batch['sample_id']}"
            )
        loss = criterion(logits.float(), target)
        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Non-finite loss at batch {batch_index}; samples={batch['sample_id']}"
            )
        (loss / float(group_size)).backward()
        should_step = batch_index % accum_steps == 0 or batch_index == len(loader)
        if should_step:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(grad_norm):
                raise FloatingPointError(
                    f"Non-finite gradient at batch {batch_index}; samples={batch['sample_id']}"
                )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            updates += 1
        probability = torch.softmax(logits.detach().float(), dim=1).cpu().numpy()
        accumulator.update(target.detach().cpu().numpy(), probability)
        loss_sum += float(loss.item())
        batches += 1
        torch.cuda.synchronize(device)
        compute_seconds += time.perf_counter() - started
        progress.set_postfix(loss=f"{loss_sum / batches:.4f}", updates=updates)
        del data, target, logits, probability, loss
        if should_step and cleanup_interval > 0 and updates % cleanup_interval == 0:
            total = torch.cuda.get_device_properties(device).total_memory
            reserved_before = torch.cuda.memory_reserved(device)
            if reserved_before / total >= cleanup_threshold:
                torch.cuda.empty_cache()
                reserved_after = torch.cuda.memory_reserved(device)
                print(
                    f"[FRD3D] CUDA cache cleanup update {updates}: reserved "
                    f"{reserved_before / 2**30:.2f} -> {reserved_after / 2**30:.2f} GiB "
                    f"(threshold={cleanup_threshold:.0%})"
                )
        last_finished = time.perf_counter()
    metrics = accumulator.compute()
    peak = torch.cuda.max_memory_allocated(device) / 2**30
    return loss_sum / max(batches, 1), metrics["miou"], data_wait, compute_seconds, updates, peak


def checkpoint_payload(model, optimizer, scheduler, epoch, best, args, config) -> dict:
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": int(epoch),
        "best": dict(best),
        "class_names": list(CLASS_NAMES),
        "class_weight": CLASS_WEIGHTS.tolist() if args.use_class_weight else None,
        "configuration": config,
    }


def main() -> int:
    args = parse_args()
    if args.batch_size < 1 or args.accum_steps < 1 or args.loop < 1:
        raise ValueError("batch-size, accum-steps and loop must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for PTv2 Mode2")
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    seed_everything(int(cfg["seed"]))
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    use_amp = not args.disable_amp
    train_dataset = FRD3DPTv2TrainDataset(
        cache_root=cfg["train_cache_root"],
        index_root=cfg["train_index_root"],
        manifest=ROOT / cfg["train_manifest"],
        points_per_crop=int(cfg["train_point_max"]),
        loop=args.loop,
        seed=int(cfg["seed"]),
        defect_center_probability=float(cfg["defect_center_probability"]),
        augment=True,
        limit=args.train_limit,
    )
    generator = torch.Generator().manual_seed(int(cfg["seed"]))
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        worker_init_fn=worker_seed,
        generator=generator,
        drop_last=False,
        collate_fn=collate_clouds,
    )
    model = build_ptv2m2(
        num_classes=len(CLASS_NAMES),
        in_channels=4,
        enable_checkpoint=args.enable_checkpointing,
    ).to(device)
    weight = torch.as_tensor(CLASS_WEIGHTS, dtype=torch.float32, device=device) if args.use_class_weight else None
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=0.0)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(cfg["learning_rate"]), weight_decay=float(cfg["weight_decay"])
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[int(args.epochs * 0.6), int(args.epochs * 0.8)],
        gamma=0.1,
    )

    weighting = "Weighted" if args.use_class_weight else "Unweighted"
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = (
        f"PTv2m2-FRD3D-Voxel001-Loop{args.loop}-P100K-"
        f"B{args.batch_size}A{args.accum_steps}-{weighting}-{timestamp}"
    )
    start_epoch = 1
    best = {"val_miou": -np.inf, "val_defect_miou": -np.inf, "val_map": -np.inf, "val_defect_f1": -np.inf}
    if args.resume:
        resume = Path(args.resume).resolve()
        checkpoint = torch.load(resume, map_location="cpu", weights_only=False)
        expected = CLASS_WEIGHTS.tolist() if args.use_class_weight else None
        if checkpoint.get("class_weight") != expected:
            raise RuntimeError("Resume class-weight setting differs from the checkpoint")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best.update(checkpoint.get("best", {}))
        run_dir = resume.parent.parent
    elif args.run_dir:
        run_dir = Path(args.run_dir).resolve()
    else:
        run_dir = ROOT / "log" / "frd3d" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = run_dir / "checkpoint"
    history_path = run_dir / "history.jsonl"
    resolved = {
        **cfg,
        "parameters": parameter_count(model),
        "epochs": args.epochs,
        "loop": args.loop,
        "physical_batch": args.batch_size,
        "accum_steps": args.accum_steps,
        "effective_batch": args.batch_size * args.accum_steps,
        "workers": args.workers,
        "val_interval": args.val_interval,
        "precision": "BF16 AMP + FP32 loss" if use_amp else "FP32",
        "class_weights": CLASS_WEIGHTS.tolist() if args.use_class_weight else None,
    }
    (run_dir / "resolved_config.json").write_text(json.dumps(resolved, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[FRD3D] Run: {run_dir}")
    print(f"[FRD3D] Model: official PT-v2m2 S3DIS topology | parameters={parameter_count(model):,}")
    print("[FRD3D] Input: metric XYZ coordinates; feature=[centered XYZ, P1/P99 luminance] (4 channels)")
    print(f"[FRD3D] Voxel={VOXEL_SIZE_MM:.2f} mm | continuous crop={TRAIN_POINT_MAX:,} | loop={args.loop}")
    print("[FRD3D] Crop centres: 50% defect-centred / 50% ordinary random centre when defects exist")
    print(f"[FRD3D] Batch: physical={args.batch_size} accumulation={args.accum_steps} effective={args.batch_size * args.accum_steps}")
    print(f"[FRD3D] Train: {train_dataset.cloud_count} x loop {args.loop} = {len(train_dataset):,} crops/epoch | optimizer updates={math.ceil(len(train_loader) / args.accum_steps)}")
    print(f"[FRD3D] Val: every {args.val_interval} epoch on all 151 complete raw clouds; fixed Test-152 not run during training")
    print(f"[FRD3D] Loss: class_weight={CLASS_WEIGHTS.tolist() if args.use_class_weight else None}")
    print(f"[FRD3D] CUDA guard: inspect every {args.cache_cleanup_interval} optimizer updates, cleanup at >= {args.cache_cleanup_threshold:.0%} reserved")

    if start_epoch > args.epochs:
        print(f"[FRD3D] Checkpoint already reached target epoch {args.epochs}.")
        return 0
    total_started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(start_epoch, args.epochs + 1):
        train_dataset.set_epoch(epoch)
        epoch_started = time.perf_counter()
        train_started = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        loss, train_miou, data_wait, gpu_compute, updates, peak_gib = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            epoch,
            args.epochs,
            args.accum_steps,
            use_amp,
            args.cache_cleanup_interval,
            args.cache_cleanup_threshold,
        )
        train_seconds = time.perf_counter() - train_started
        val_metrics = None
        val_seconds = 0.0
        if epoch % args.val_interval == 0 or epoch == args.epochs:
            val_started = time.perf_counter()
            val_metrics = evaluate_complete_split(
                model,
                manifest=ROOT / cfg["val_manifest"],
                raw_root=cfg["pointcloud_root"],
                cache_root=cfg["val_cache_root"],
                inverse_root=cfg["val_inverse_root"],
                device=device,
                chunk_points=int(cfg["inference_chunk_points"]),
                physical_batch=args.val_batch_size,
                use_amp=use_amp,
                limit=args.val_limit,
            )
            val_seconds = time.perf_counter() - val_started
            print_metrics(f"[FRD3D] Val Epoch {epoch:03d}", val_metrics)
        scheduler.step()
        epoch_seconds = time.perf_counter() - epoch_started
        average_epoch = (time.perf_counter() - total_started) / (epoch - start_epoch + 1)
        eta = average_epoch * (args.epochs - epoch)
        print(
            f"[FRD3D] Epoch {epoch:03d} loss {loss:.4f} train_mIoU {train_miou:.2f} "
            f"lr {lr:.6g} updates {updates} peak {peak_gib:.2f} GiB "
            f"data_wait {format_duration(data_wait)} gpu_compute {format_duration(gpu_compute)}"
        )
        print(
            f"[FRD3D] Epoch {epoch}/{args.epochs} timing | train {format_duration(train_seconds)} | "
            f"val {format_duration(val_seconds)} | epoch_total {format_duration(epoch_seconds)} | "
            f"avg_epoch {format_duration(average_epoch)} | ETA {format_duration(eta)}"
        )
        row = {
            "epoch": epoch,
            "lr": lr,
            "loss": loss,
            "train_miou": train_miou,
            "train_seconds": train_seconds,
            "val_seconds": val_seconds,
            "epoch_seconds": epoch_seconds,
            "data_wait_seconds": data_wait,
            "gpu_compute_seconds": gpu_compute,
            "peak_allocated_gib": peak_gib,
        }
        if val_metrics is not None:
            row.update({f"val_{key}": value for key, value in val_metrics.items() if isinstance(value, (int, float))})
        append_history(history_path, row)
        if val_metrics is not None:
            save_training_curves(history_path, run_dir / "training_curves.png")
        payload = checkpoint_payload(model, optimizer, scheduler, epoch, best, args, resolved)
        if val_metrics is not None:
            selections = (
                ("val_miou", "miou", "best_val_miou.pth"),
                ("val_defect_miou", "defect_miou", "best_val_defect_miou.pth"),
                ("val_map", "map", "best_val_map.pth"),
                ("val_defect_f1", "union_defect_f1", "best_val_defect_f1.pth"),
            )
            for best_key, metric_key, filename in selections:
                value = float(val_metrics[metric_key])
                if np.isfinite(value) and value > best[best_key]:
                    best[best_key] = value
                    payload["best"] = dict(best)
                    atomic_save(payload, checkpoint_dir / filename)
                    print(f"[FRD3D] Saved {filename}: {value:.4f}")
        payload["best"] = dict(best)
        atomic_save(payload, checkpoint_dir / "latest.pth")
        if epoch % 10 == 0:
            atomic_save(payload, checkpoint_dir / f"epoch_{epoch:04d}.pth")
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
