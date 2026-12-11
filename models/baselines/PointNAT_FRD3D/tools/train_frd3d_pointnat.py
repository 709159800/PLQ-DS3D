from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STATE_PATH = ROOT / "monitor_logs" / "training_state.json"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pointnat_frd3d.constants import CLASS_NAMES, CLASS_WEIGHTS, EPOCHS, POINT_COUNT, SEED, SPLIT_ROOT, TRAIN_LOOP
from pointnat_frd3d.data import FRD3DPointNATTrainDataset
from pointnat_frd3d.evaluation import evaluate_full_val
from pointnat_frd3d.metrics import confusion, confusion_metrics
from pointnat_frd3d.model import PointNATSemanticSeg, parameter_count
from pointnat_frd3d.reporting import format_duration


def parse_args():
    parser = argparse.ArgumentParser(description="Official PointNAT on fixed FRD3D")
    parser.add_argument("--split-root", default=SPLIT_ROOT)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=15)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--loop", type=int, default=TRAIN_LOOP)
    parser.add_argument("--resume", default="")
    parser.add_argument("--benchmark-batches", type=int, default=0)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--cache-cleanup-interval", type=int, default=5)
    parser.add_argument("--cache-threshold-percent", type=float, default=75.0)
    parser.add_argument("--no-class-weight", action="store_true")
    parser.add_argument("--state-path", default=str(DEFAULT_STATE_PATH))
    return parser.parse_args()


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def atomic_save(payload: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def write_state(path: str | Path, payload: dict):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, target)


def safe_cache_cleanup(device, batch_index, interval, threshold):
    if interval <= 0 or batch_index % interval:
        return False
    total = torch.cuda.get_device_properties(device).total_memory
    reserved = torch.cuda.memory_reserved(device)
    if reserved < total * threshold / 100.0:
        return False
    before = reserved / 2**30
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    after = torch.cuda.memory_reserved(device) / 2**30
    print(f"[FRD3D] CUDA cache cleanup batch {batch_index}: reserved {before:.2f} -> {after:.2f} GiB")
    return True


def train_epoch(model, loader, criterion, optimizer, device, epoch, epochs, cleanup_interval, threshold, max_batches=0, state_path=None):
    model.train()
    torch.cuda.reset_peak_memory_stats(device)
    matrix = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    loss_sum = 0.0
    completed = 0
    cleanups = 0
    started = time.perf_counter()
    total = min(len(loader), max_batches) if max_batches > 0 else len(loader)
    progress = tqdm(loader, total=total, desc=f"Train Epoch [{epoch}/{epochs}]", dynamic_ncols=True)
    for batch_index, batch in enumerate(progress, 1):
        if max_batches > 0 and batch_index > max_batches:
            break
        pos = batch["pos"].to(device, non_blocking=True)
        feature = batch["x"].to(device, non_blocking=True)
        target = batch["y"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(pos, feature)
        loss = criterion(logits, target)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at batch {batch_index}")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()
        prediction = logits.detach().argmax(dim=1).cpu().numpy()
        matrix += confusion(prediction.reshape(-1), target.detach().cpu().numpy().reshape(-1))
        loss_sum += float(loss.item())
        completed += 1
        progress.set_postfix(loss=f"{loss_sum / completed:.4f}")
        del batch, pos, feature, target, logits, loss, prediction
        cleanups += int(safe_cache_cleanup(device, batch_index, cleanup_interval, threshold))
        if state_path and (batch_index == 1 or batch_index % 25 == 0 or batch_index == total):
            write_state(state_path, {
                "status": "training",
                "epoch": int(epoch),
                "batch": int(batch_index),
                "total_batches": int(total),
                "average_loss": loss_sum / max(completed, 1),
                "elapsed_seconds": time.perf_counter() - started,
                "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
                "reserved_gib": torch.cuda.memory_reserved(device) / 2**30,
                "cache_cleanups": int(cleanups),
                "updated": datetime.now().isoformat(timespec="seconds"),
            })
    elapsed = time.perf_counter() - started
    stats = {
        "batches": completed,
        "samples": completed * int(loader.batch_size),
        "seconds": elapsed,
        "batches_per_second": completed / max(elapsed, 1e-9),
        "samples_per_second": completed * int(loader.batch_size) / max(elapsed, 1e-9),
        "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        "reserved_gib": torch.cuda.memory_reserved(device) / 2**30,
        "cache_cleanups": cleanups,
    }
    return loss_sum / max(completed, 1), confusion_metrics(matrix)["miou"], stats


def checkpoint(epoch, model, optimizer, scheduler, best, args, run_dir):
    return {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "best": best,
        "class_weight": None if args.no_class_weight else CLASS_WEIGHTS.tolist(),
        "configuration": {
            "model": "official PointNAT semantic architecture",
            "input": "metric XYZ coordinates + train-P1/P99 normalized luminance",
            "voxel_size_mm": 0.01,
            "point_count": POINT_COUNT,
            "loop": args.loop,
            "physical_batch": args.batch_size,
            "run_dir": str(run_dir),
        },
    }


def main():
    args = parse_args()
    if args.batch_size < 1 or args.workers < 0:
        raise ValueError("batch-size must be positive and workers cannot be negative")
    seed_all(SEED)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    dataset = FRD3DPointNATTrainDataset(args.split_root, point_count=POINT_COUNT, loop=args.loop, limit=args.train_limit)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0, drop_last=False)
    model = PointNATSemanticSeg().to(device)
    weight = None if args.no_class_weight else torch.tensor(CLASS_WEIGHTS, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=0.0 if weight is not None else 0.2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    if args.benchmark_batches > 0:
        print(f"[FRD3D] Batch benchmark: batch={args.batch_size}, real_batches={args.benchmark_batches}, points/sample={POINT_COUNT:,}")
        _, _, stats = train_epoch(model, loader, criterion, optimizer, device, 0, args.epochs, args.cache_cleanup_interval, args.cache_threshold_percent, args.benchmark_batches)
        print("[FRD3D] BENCHMARK " + json.dumps(stats, sort_keys=True))
        return

    start_epoch, best = 1, {"val_miou": -1.0, "val_defect_miou": -1.0, "val_map": -1.0}
    if args.resume:
        saved = torch.load(Path(args.resume), map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        start_epoch = int(saved["epoch"]) + 1
        best.update(saved.get("best", {}))
        run_dir = Path(args.resume).resolve().parent.parent
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = ROOT / "log" / "frd3d" / f"PointNAT-Official100-Voxel001-Loop{args.loop}-B{args.batch_size}-Weighted-{stamp}"
    checkpoint_dir = run_dir / "checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    print(f"[FRD3D] Run: {run_dir}")
    print(f"[FRD3D] Model: official PointNAT semantic architecture | parameters: {parameter_count(model):,}")
    print("[FRD3D] Input: metric XYZ coordinates; feature=train-P1/P99 normalized luminance (1 channel)")
    print(f"[FRD3D] Train: 0.01 mm cached voxels; crop={POINT_COUNT:,}; hybrid50; clouds=707; loop={args.loop}")
    print(f"[FRD3D] Batch: physical={args.batch_size}; steps/epoch={len(loader)}; samples/epoch={len(dataset):,}; FP32")
    print("[FRD3D] Split: train=707, complete val=151, fixed test=152 (test not run during training)")
    print(f"[FRD3D] CUDA cache cleanup: safe batch boundary, check every {args.cache_cleanup_interval}, trigger at {args.cache_threshold_percent:.0f}% reserved")
    write_state(args.state_path, {
        "status": "started", "epoch": start_epoch, "batch": 0,
        "total_batches": len(loader), "run_dir": str(run_dir),
        "updated": datetime.now().isoformat(timespec="seconds"),
    })

    history = run_dir / "training_metrics.csv"
    fields = ["epoch", "lr", "loss", "train_miou", "val_oa", "val_macc", "val_miou", "val_defect_miou", "val_map", "val_defect_map", "train_seconds", "val_seconds", "epoch_seconds", "avg_epoch_seconds", "eta_seconds"]
    if not history.is_file():
        with history.open("w", newline="", encoding="utf-8-sig") as stream:
            csv.DictWriter(stream, fieldnames=fields).writeheader()
    total_started = time.perf_counter()
    finished = 0
    for epoch in range(start_epoch, args.epochs + 1):
        dataset.set_epoch(epoch)
        epoch_started = time.perf_counter()
        loss, train_miou, stats = train_epoch(model, loader, criterion, optimizer, device, epoch, args.epochs, args.cache_cleanup_interval, args.cache_threshold_percent, state_path=args.state_path)
        train_seconds = time.perf_counter() - epoch_started
        write_state(args.state_path, {
            "status": "validating", "epoch": epoch, "batch": len(loader),
            "total_batches": len(loader), "train_loss": loss,
            "train_miou": train_miou, "run_dir": str(run_dir),
            "updated": datetime.now().isoformat(timespec="seconds"),
        })
        val_started = time.perf_counter()
        val = evaluate_full_val(model, args.split_root, device, limit=args.val_limit)
        val_seconds = time.perf_counter() - val_started
        scheduler.step()
        epoch_seconds = time.perf_counter() - epoch_started
        finished += 1
        average = (time.perf_counter() - total_started) / finished
        eta = average * (args.epochs - epoch)
        print(f"[FRD3D] Epoch {epoch:03d} loss {loss:.4f} train_mIoU {train_miou:.2f} val_OA {val['oa']:.2f} val_mAcc {val['macc']:.2f} val_mIoU {val['miou']:.2f} val_defect_mIoU {val['defect_miou']:.2f} val_mAP {val['map']:.2f} val_defect_mAP {val['defect_map']:.2f}")
        print(f"[FRD3D] Val IoU per class: {np.round(val['iou_per_class'], 2)}")
        print(f"[FRD3D] Val AP per class: {np.round(val['ap_per_class'], 2)}")
        print(f"[FRD3D] Epoch {epoch}/{args.epochs} timing | train {format_duration(train_seconds)} | val {format_duration(val_seconds)} | epoch_total {format_duration(epoch_seconds)} | avg_epoch {format_duration(average)} | ETA {format_duration(eta)}")
        row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "loss": loss, "train_miou": train_miou, "val_oa": val["oa"], "val_macc": val["macc"], "val_miou": val["miou"], "val_defect_miou": val["defect_miou"], "val_map": val["map"], "val_defect_map": val["defect_map"], "train_seconds": train_seconds, "val_seconds": val_seconds, "epoch_seconds": epoch_seconds, "avg_epoch_seconds": average, "eta_seconds": eta}
        with history.open("a", newline="", encoding="utf-8-sig") as stream:
            csv.DictWriter(stream, fieldnames=fields).writerow(row)
        payload = checkpoint(epoch, model, optimizer, scheduler, best, args, run_dir)
        atomic_save(payload, checkpoint_dir / "latest.pth")
        for key, filename in (("val_miou", "best_val_miou.pth"), ("val_defect_miou", "best_val_defect_miou.pth"), ("val_map", "best_val_map.pth")):
            metric = key.removeprefix("val_")
            if val[metric] > best[key]:
                best[key] = float(val[metric])
                payload["best"] = dict(best)
                atomic_save(payload, checkpoint_dir / filename)
                print(f"[FRD3D] Saved {filename}: {val[metric]:.4f} at epoch {epoch}")
        payload["best"] = dict(best)
        atomic_save(payload, checkpoint_dir / "latest.pth")
        write_state(args.state_path, {
            "status": "epoch_complete", "epoch": epoch,
            "val_miou": val["miou"], "val_defect_miou": val["defect_miou"],
            "val_map": val["map"], "best": best, "run_dir": str(run_dir),
            "latest_checkpoint": str(checkpoint_dir / "latest.pth"),
            "updated": datetime.now().isoformat(timespec="seconds"),
        })


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        write_state(DEFAULT_STATE_PATH, {
            "status": "failed",
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
            "updated": datetime.now().isoformat(timespec="seconds"),
        })
        raise
