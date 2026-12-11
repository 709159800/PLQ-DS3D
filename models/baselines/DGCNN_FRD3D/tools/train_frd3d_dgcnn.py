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
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dgcnn_frd3d.constants import (  # noqa: E402
    BLOCK_SIZE,
    CLASS_NAMES,
    CLASS_WEIGHTS,
    EPOCHS,
    K_NEIGHBORS,
    POINTS_PER_BLOCK,
    RAW_DATA_ROOT,
    SEED,
    TRAIN_VOXEL_CACHE,
    VOXEL_SIZE,
)
from dgcnn_frd3d.data import FRD3DDGCNNTrainDataset, resolve_paths  # noqa: E402
from dgcnn_frd3d.evaluation import evaluate_paths  # noqa: E402
from dgcnn_frd3d.metrics import confusion, confusion_metrics  # noqa: E402
from dgcnn_frd3d.model import DGCNNSemanticSeg, parameter_count, set_batch_norm_momentum  # noqa: E402
from dgcnn_frd3d.reporting import append_history, format_duration, save_training_curves  # noqa: E402

OFFICIAL_DECAY_UPDATES = 25_000
BASE_LEARNING_RATE = 0.001
MINIMUM_LEARNING_RATE = 0.00001


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-data-root", default=RAW_DATA_ROOT)
    parser.add_argument("--train-voxel-root", default=TRAIN_VOXEL_CACHE)
    parser.add_argument("--split-root", default=str(ROOT / "data_splits"))
    parser.add_argument(
        "--train-index-root", default=str(ROOT / "cache" / "train_voxel001_block2mm_v1")
    )
    parser.add_argument(
        "--val-cache-root", default=str(ROOT / "cache" / "val_voxel001_complete_v1")
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accum-steps", type=int, default=6)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--val-interval", type=int, default=1)
    parser.add_argument("--cache-cleanup-interval", type=int, default=100)
    parser.add_argument("--cache-threshold-percent", type=float, default=75.0)
    parser.add_argument("--resume", default="")
    parser.add_argument("--run-dir", default="")
    weight_group = parser.add_mutually_exclusive_group()
    weight_group.add_argument("--use-class-weight", action="store_true")
    weight_group.add_argument("--no-class-weight", action="store_false", dest="use_class_weight")
    parser.set_defaults(use_class_weight=True)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--max-train-steps", type=int, default=0)
    parser.add_argument("--skip-val", action="store_true")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def atomic_torch_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def official_learning_rate(global_update: int) -> float:
    return max(
        MINIMUM_LEARNING_RATE,
        BASE_LEARNING_RATE * (0.5 ** (global_update // OFFICIAL_DECAY_UPDATES)),
    )


def official_bn_momentum(global_update: int) -> float:
    bn_decay = min(0.99, 1.0 - 0.5 * (0.5 ** (global_update // OFFICIAL_DECAY_UPDATES)))
    return 1.0 - bn_decay


def apply_official_schedule(model, optimizer, global_update: int) -> tuple[float, float]:
    learning_rate = official_learning_rate(global_update)
    bn_momentum = official_bn_momentum(global_update)
    for group in optimizer.param_groups:
        group["lr"] = learning_rate
    set_batch_norm_momentum(model, bn_momentum)
    return learning_rate, bn_momentum


def maybe_release_cuda_cache(
    device: torch.device,
    batch_index: int,
    interval: int,
    threshold_percent: float,
) -> None:
    if interval < 1 or batch_index % interval != 0:
        return
    torch.cuda.synchronize(device)
    reserved_before = torch.cuda.memory_reserved(device)
    total = torch.cuda.get_device_properties(device).total_memory
    if reserved_before / max(total, 1) * 100.0 < threshold_percent:
        return
    torch.cuda.empty_cache()
    reserved_after = torch.cuda.memory_reserved(device)
    print(
        f"[FRD3D] CUDA cache cleanup batch {batch_index}: "
        f"reserved {reserved_before / 2**30:.2f} -> {reserved_after / 2**30:.2f} GiB "
        f"(threshold={threshold_percent:g}%)"
    )


def checkpoint_payload(model, optimizer, epoch: int, global_update: int, best: dict, args, run_dir: Path) -> dict:
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": int(epoch),
        "global_update": int(global_update),
        "best": dict(best),
        "class_names": list(CLASS_NAMES),
        "class_weight": CLASS_WEIGHTS.tolist() if args.use_class_weight else None,
        "label_smoothing": 0.0,
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all(),
        },
        "configuration": {
            "epochs": args.epochs,
            "voxel_size_mm": VOXEL_SIZE,
            "block_size_mm": BLOCK_SIZE,
            "points_per_block": POINTS_PER_BLOCK,
            "k": K_NEIGHBORS,
            "physical_batch": args.batch_size,
            "accum_steps": args.accum_steps,
            "effective_batch": args.batch_size * args.accum_steps,
            "eval_batch_size": args.eval_batch_size,
            "workers": args.workers,
            "precision": "FP32",
            "input": "local XYZ + normalized luminance + cloud-normalized XYZ (7D)",
            "run_dir": str(run_dir),
        },
    }


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    epoch: int,
    epochs: int,
    accum_steps: int,
    global_update: int,
    cleanup_interval: int,
    cleanup_threshold: float,
    max_steps: int = 0,
) -> tuple[float, float, int, float, float]:
    model.train()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    matrix = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    loss_sum = 0.0
    batch_count = 0
    optimizer.zero_grad(set_to_none=True)
    total_steps = min(len(loader), max_steps) if max_steps > 0 else len(loader)
    progress = tqdm(loader, total=total_steps, desc=f"Train Epoch [{epoch}/{epochs}]", dynamic_ncols=True)
    learning_rate, bn_momentum = apply_official_schedule(model, optimizer, global_update)
    for batch_index, batch in enumerate(progress, start=1):
        if batch_index > total_steps:
            break
        feature = batch["feature"].to(device, non_blocking=True)
        target = batch["label"].to(device, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True)
        logits = model(feature)
        point_loss = criterion(logits, target)
        loss = point_loss[valid].mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Non-finite training loss at batch {batch_index}; samples={batch['sample']}"
            )
        (loss / accum_steps).backward()
        should_step = batch_index % accum_steps == 0 or batch_index == total_steps
        if should_step:
            gradient_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            if not torch.isfinite(gradient_norm):
                raise FloatingPointError(f"Non-finite gradient norm at batch {batch_index}")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_update += 1
            learning_rate, bn_momentum = apply_official_schedule(model, optimizer, global_update)
            maybe_release_cuda_cache(
                device, batch_index, cleanup_interval, cleanup_threshold
            )
        prediction = logits.detach().argmax(dim=1)
        matrix += confusion(
            prediction[valid].cpu().numpy(), target[valid].detach().cpu().numpy()
        )
        loss_sum += float(loss.item())
        batch_count += 1
        progress.set_postfix(loss=f"{loss_sum / batch_count:.4f}", updates=global_update)
        del feature, target, valid, logits, point_loss, loss, prediction
    return (
        loss_sum / max(batch_count, 1),
        confusion_metrics(matrix)["miou"],
        global_update,
        learning_rate,
        bn_momentum,
    )


def restore_rng(checkpoint: dict) -> None:
    state = checkpoint.get("rng_state")
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def print_validation(epoch: int, loss: float, train_miou: float, metrics: dict) -> None:
    print(
        f"[FRD3D] Epoch {epoch:03d} loss {loss:.4f} train_mIoU {train_miou:.2f} "
        f"val_OA {metrics['oa']:.2f} val_mAcc {metrics['macc']:.2f} "
        f"val_mIoU {metrics['miou']:.2f} val_defect_mIoU {metrics['defect_miou']:.2f} "
        f"val_mAP {metrics['map']:.2f} val_defect_mAP {metrics['defect_map']:.2f}"
    )
    print(f"[FRD3D] Val IoU per class: {np.round(metrics['iou_per_class'], 2)}")
    print(f"[FRD3D] Val AP per class: {np.round(metrics['ap_per_class'], 2)}")
    print(f"[FRD3D] Val Precision per class: {np.round(metrics['precision_per_class'], 2)}")
    print(f"[FRD3D] Val Recall per class: {np.round(metrics['recall_per_class'], 2)}")
    print(f"[FRD3D] Val F1 per class: {np.round(metrics['f1_per_class'], 2)}")
    print(f"[FRD3D] Val GT ratio per class: {np.round(metrics['gt_ratio_per_class'], 4)}")
    print(f"[FRD3D] Val Pred ratio per class: {np.round(metrics['pred_ratio_per_class'], 4)}")


def main():
    args = parse_args()
    if min(args.batch_size, args.accum_steps, args.eval_batch_size, args.val_interval) < 1:
        raise ValueError("Batch, accumulation, evaluation and validation interval must be positive")
    if args.workers != 0:
        raise ValueError("DGCNN_FRD3D currently requires workers=0 for grouped mmap loading")
    seed_everything(SEED)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for DGCNN training")
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")

    train_dataset = FRD3DDGCNNTrainDataset(
        args.split_root,
        args.train_voxel_root,
        args.train_index_root,
        point_count=POINTS_PER_BLOCK,
        block_size=BLOCK_SIZE,
        seed=SEED,
        limit=args.train_limit,
    )
    val_relative, val_paths = resolve_paths(
        args.raw_data_root, args.split_root, "val.txt", limit=args.val_limit
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        drop_last=True,
    )
    model = DGCNNSemanticSeg(input_channels=7).to(device)
    weight = torch.tensor(CLASS_WEIGHTS, dtype=torch.float32, device=device) if args.use_class_weight else None
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=0.0, reduction="none")
    optimizer = torch.optim.Adam(model.parameters(), lr=BASE_LEARNING_RATE)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    weighting = "Weighted" if args.use_class_weight else "Unweighted"
    run_name = f"DGCNN-7D-Voxel001-Block2mm-N6144-K20-{weighting}-{timestamp}"
    start_epoch, global_update = 1, 0
    best = {
        "val_miou": float("-inf"),
        "val_defect_miou": float("-inf"),
        "val_map": float("-inf"),
        "val_defect_map": float("-inf"),
    }
    if args.resume:
        resume_path = Path(args.resume).resolve()
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
        expected_weight = CLASS_WEIGHTS.tolist() if args.use_class_weight else None
        if checkpoint.get("class_weight") != expected_weight:
            raise RuntimeError(
                f"Resume class weights differ: checkpoint={checkpoint.get('class_weight')}, requested={expected_weight}"
            )
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = int(checkpoint["epoch"]) + 1
        global_update = int(checkpoint.get("global_update", 0))
        best.update(checkpoint.get("best", {}))
        restore_rng(checkpoint)
        run_dir = resume_path.parent.parent
    elif args.run_dir:
        run_dir = Path(args.run_dir).resolve()
    else:
        run_dir = ROOT / "log" / "frd3d" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = run_dir / "checkpoint"
    history_path = run_dir / "training_metrics.csv"
    forward_steps = min(len(train_loader), args.max_train_steps) if args.max_train_steps > 0 else len(train_loader)
    if forward_steps < 1:
        raise RuntimeError("Training split is too small for one complete batch")
    updates_per_epoch = math.ceil(forward_steps / args.accum_steps)
    configuration = {
        "model": "Author-equivalent DGCNN semantic segmentation adapted to FRD3D",
        "parameters": parameter_count(model),
        "input": "local XYZ + normalized luminance + cloud-normalized XYZ (7 channels)",
        "classes": list(CLASS_NAMES),
        "class_weight": CLASS_WEIGHTS.tolist() if args.use_class_weight else None,
        "optimizer": "Adam(lr=0.001)",
        "scheduler": "Official exponential update schedule: lr*=0.5 every 25000 updates",
        "epochs": args.epochs,
        "voxel_size_mm": VOXEL_SIZE,
        "block_size_mm": BLOCK_SIZE,
        "points_per_block": POINTS_PER_BLOCK,
        "k": K_NEIGHBORS,
        "occupied_train_blocks": len(train_dataset),
        "forward_steps_per_epoch": forward_steps,
        "optimizer_updates_per_epoch": updates_per_epoch,
        "physical_batch": args.batch_size,
        "gradient_accumulation": args.accum_steps,
        "effective_batch": args.batch_size * args.accum_steps,
        "eval_batch_size": args.eval_batch_size,
        "workers": args.workers,
        "precision": "FP32",
        "split": {"train": len(train_dataset.relative), "val": len(val_paths), "test": 152},
    }
    (run_dir / "configuration.json").write_text(
        json.dumps(configuration, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[FRD3D] Run: {run_dir}")
    print(f"[FRD3D] Model: official semantic DGCNN | parameters={parameter_count(model):,}")
    print("[FRD3D] Input: 0.01 mm voxel representatives; 2 mm blocks; 6144 points; 7D features")
    print(f"[FRD3D] Graph: dynamic exact kNN k={K_NEIGHBORS}; bounded query chunks=512")
    print(f"[FRD3D] Batch: physical={args.batch_size} accumulation={args.accum_steps} effective={args.batch_size * args.accum_steps}")
    print(f"[FRD3D] Loss: class_weight={CLASS_WEIGHTS.tolist() if args.use_class_weight else None}")
    print(f"[FRD3D] Split: train={len(train_dataset.relative)}, val={len(val_paths)}, fixed test=152 (not run during training)")
    print(f"[FRD3D] Train blocks={len(train_dataset):,} | steps/epoch={forward_steps:,} | updates/epoch={updates_per_epoch:,}")
    if start_epoch > args.epochs:
        print(f"[FRD3D] Checkpoint already reached epoch {start_epoch - 1}; nothing to train")
        return

    total_started = time.perf_counter()
    epoch_seconds_history: list[float] = []
    for epoch in range(start_epoch, args.epochs + 1):
        train_dataset.set_epoch(epoch)
        epoch_started = time.perf_counter()
        train_started = time.perf_counter()
        loss, train_miou, global_update, learning_rate, bn_momentum = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, args.epochs,
            args.accum_steps, global_update, args.cache_cleanup_interval,
            args.cache_threshold_percent, max_steps=forward_steps,
        )
        train_seconds = time.perf_counter() - train_started
        should_validate = not args.skip_val and epoch % args.val_interval == 0
        val_started = time.perf_counter()
        if should_validate:
            torch.cuda.empty_cache()
            val_metrics = evaluate_paths(
                model, val_paths, val_relative, args.val_cache_root, device,
                "FRD3D complete Val-151", eval_batch_size=args.eval_batch_size,
            )
            print_validation(epoch, loss, train_miou, val_metrics)
        else:
            val_metrics = None
            print(f"[FRD3D] Epoch {epoch:03d} loss {loss:.4f} train_mIoU {train_miou:.2f} | validation skipped")
        val_seconds = time.perf_counter() - val_started if should_validate else 0.0
        epoch_seconds = time.perf_counter() - epoch_started
        epoch_seconds_history.append(epoch_seconds)
        average_epoch = (time.perf_counter() - total_started) / len(epoch_seconds_history)
        eta = average_epoch * (args.epochs - epoch)
        print(
            f"[FRD3D] Epoch {epoch}/{args.epochs} timing | train {format_duration(train_seconds)} | "
            f"val {format_duration(val_seconds)} | epoch_total {format_duration(epoch_seconds)} | "
            f"avg_epoch {format_duration(average_epoch)} | ETA {format_duration(eta)}"
        )
        row = {
            "epoch": epoch, "global_update": global_update, "lr": learning_rate,
            "bn_momentum": bn_momentum, "loss": loss, "train_miou": train_miou,
            "train_seconds": train_seconds, "val_seconds": val_seconds,
            "epoch_seconds": epoch_seconds, "avg_epoch_seconds": average_epoch,
            "eta_seconds": eta,
        }
        improved = []
        if val_metrics is not None:
            row.update({
                "val_oa": val_metrics["oa"], "val_macc": val_metrics["macc"],
                "val_miou": val_metrics["miou"], "val_defect_miou": val_metrics["defect_miou"],
                "val_map": val_metrics["map"], "val_defect_map": val_metrics["defect_map"],
            })
            for best_name, metric_name, filename in (
                ("val_miou", "miou", "best_val_miou.pth"),
                ("val_defect_miou", "defect_miou", "best_val_defect_miou.pth"),
                ("val_map", "map", "best_val_map.pth"),
                ("val_defect_map", "defect_map", "best_val_defect_map.pth"),
            ):
                value = float(val_metrics[metric_name])
                if np.isfinite(value) and value > best[best_name]:
                    best[best_name] = value
                    improved.append((filename, value))
        append_history(history_path, row)
        save_training_curves(history_path, run_dir / "training_curves.png")
        payload = checkpoint_payload(model, optimizer, epoch, global_update, best, args, run_dir)
        atomic_torch_save(payload, checkpoint_dir / "latest.pth")
        atomic_torch_save(payload, checkpoint_dir / f"epoch_{epoch:04d}.pth")
        for filename, value in improved:
            atomic_torch_save(payload, checkpoint_dir / filename)
            print(f"[FRD3D] Saved {filename}: {value:.4f}")


if __name__ == "__main__":
    main()

