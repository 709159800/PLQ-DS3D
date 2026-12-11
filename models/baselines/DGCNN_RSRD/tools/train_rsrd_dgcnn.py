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

from dgcnn_rsrd.constants import (  # noqa: E402
    BLOCK_SIZE_M,
    CLASS_WEIGHTS,
    CLASS_NAMES,
    EPOCHS,
    K_NEIGHBORS,
    MIN_TRAIN_BLOCK_POINTS,
    POINTS_PER_BLOCK,
    SEED,
    TRAIN_LOOP,
)
from dgcnn_rsrd.data import RSRDDGCNNTrainDataset, resolve_paths  # noqa: E402
from dgcnn_rsrd.evaluation import evaluate_paths  # noqa: E402
from dgcnn_rsrd.metrics import confusion, confusion_metrics  # noqa: E402
from dgcnn_rsrd.model import (  # noqa: E402
    DGCNNSemanticSeg,
    parameter_count,
    set_batch_norm_momentum,
)
from dgcnn_rsrd.reporting import (  # noqa: E402
    append_history,
    format_duration,
    save_training_curves,
)


OFFICIAL_DECAY_UPDATES = 10_000
BASE_LEARNING_RATE = 0.001
MINIMUM_LEARNING_RATE = 0.00001


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        default=str(ROOT / "data" / "rsrd_official90_v1" / "cache"),
    )
    parser.add_argument("--split-root", default=str(ROOT / "data_splits"))
    parser.add_argument(
        "--block-cache",
        default=str(ROOT / "cache" / "train_blocks_3m_min100.json"),
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--accum-steps", type=int, default=3)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--loop", type=int, default=TRAIN_LOOP)
    parser.add_argument("--resume", default="")
    parser.add_argument("--run-dir", default="")
    weight_group = parser.add_mutually_exclusive_group()
    weight_group.add_argument("--use-class-weight", action="store_true")
    weight_group.add_argument(
        "--no-class-weight", action="store_false", dest="use_class_weight"
    )
    parser.set_defaults(use_class_weight=True)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--max-train-steps", type=int, default=0)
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
    value = BASE_LEARNING_RATE * (0.5 ** (global_update // OFFICIAL_DECAY_UPDATES))
    return max(MINIMUM_LEARNING_RATE, value)


def official_bn_momentum(global_update: int) -> float:
    bn_decay = min(
        0.99,
        1.0 - 0.5 * (0.5 ** (global_update // OFFICIAL_DECAY_UPDATES)),
    )
    return 1.0 - bn_decay


def apply_official_schedule(model, optimizer, global_update: int) -> tuple[float, float]:
    learning_rate = official_learning_rate(global_update)
    bn_momentum = official_bn_momentum(global_update)
    for group in optimizer.param_groups:
        group["lr"] = learning_rate
    set_batch_norm_momentum(model, bn_momentum)
    return learning_rate, bn_momentum


def report_cuda_memory(device: torch.device, batch_index: int) -> None:
    torch.cuda.synchronize(device)
    allocated = torch.cuda.memory_allocated(device)
    reserved = torch.cuda.memory_reserved(device)
    peak = torch.cuda.max_memory_allocated(device)
    total = torch.cuda.get_device_properties(device).total_memory
    print(
        f"[RSRD] CUDA memory batch {batch_index}: "
        f"allocated={allocated / 2**30:.2f} GiB "
        f"reserved={reserved / 2**30:.2f} GiB "
        f"peak={peak / 2**30:.2f} GiB total={total / 2**30:.2f} GiB"
    )


def checkpoint_payload(
    model,
    optimizer,
    epoch: int,
    global_update: int,
    best: dict,
    args,
    run_dir: Path,
) -> dict:
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": int(epoch),
        "global_update": int(global_update),
        "best": dict(best),
        "class_names": list(CLASS_NAMES),
        "class_weight": (
            CLASS_WEIGHTS.tolist() if args.use_class_weight else None
        ),
        "label_smoothing": 0.0,
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all(),
        },
        "configuration": {
            "epochs": args.epochs,
            "block_size_m": BLOCK_SIZE_M,
            "minimum_train_block_points": MIN_TRAIN_BLOCK_POINTS,
            "points_per_block": POINTS_PER_BLOCK,
            "k": K_NEIGHBORS,
            "loop": args.loop,
            "physical_batch": args.batch_size,
            "accum_steps": args.accum_steps,
            "effective_batch": args.batch_size * args.accum_steps,
            "eval_batch_size": args.eval_batch_size,
            "workers": args.workers,
            "precision": "FP32",
            "input": "local XYZ + cloud-normalized XYZ",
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
    progress = tqdm(
        loader,
        total=total_steps,
        desc=f"Train Epoch [{epoch}/{epochs}]",
        dynamic_ncols=True,
    )
    learning_rate, bn_momentum = apply_official_schedule(
        model, optimizer, global_update
    )
    for batch_index, batch in enumerate(progress, start=1):
        if max_steps > 0 and batch_index > max_steps:
            break
        feature = batch["feature"].to(device, non_blocking=True)
        target = batch["label"].to(device, non_blocking=True)
        logits = model(feature)
        loss = criterion(logits, target)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at batch {batch_index}")
        (loss / accum_steps).backward()
        should_step = batch_index % accum_steps == 0 or batch_index == total_steps
        if should_step:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_update += 1
            learning_rate, bn_momentum = apply_official_schedule(
                model, optimizer, global_update
            )
        prediction = logits.detach().argmax(dim=1).cpu().numpy()
        matrix += confusion(
            prediction.reshape(-1), target.detach().cpu().numpy().reshape(-1)
        )
        loss_sum += float(loss.item())
        batch_count += 1
        progress.set_postfix(
            loss=f"{loss_sum / batch_count:.4f}", updates=global_update
        )
        del feature, target, logits, loss, prediction
        if batch_index % 100 == 0:
            report_cuda_memory(device, batch_index)
    if batch_count and batch_count % 100 != 0:
        report_cuda_memory(device, batch_count)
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


def main():
    args = parse_args()
    if min(args.batch_size, args.accum_steps, args.eval_batch_size, args.loop) < 1:
        raise ValueError(
            "batch-size, accum-steps, eval-batch-size and loop must be positive"
        )
    if args.workers != 0:
        raise ValueError(
            "DGCNN_RSRD uses workers=0 to keep the bounded eight-cloud cache deterministic"
        )
    seed_everything(SEED)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for DGCNN training")
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")

    train_dataset = RSRDDGCNNTrainDataset(
        args.data_root,
        args.split_root,
        args.block_cache,
        block_size=BLOCK_SIZE_M,
        point_count=POINTS_PER_BLOCK,
        loop=args.loop,
        minimum_points=MIN_TRAIN_BLOCK_POINTS,
        seed=SEED,
        limit=args.train_limit,
    )
    val_paths = resolve_paths(
        args.data_root, args.split_root, "val.txt", limit=args.val_limit
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        drop_last=True,
    )

    model = DGCNNSemanticSeg().to(device)
    weight = (
        torch.tensor(CLASS_WEIGHTS, dtype=torch.float32, device=device)
        if args.use_class_weight
        else None
    )
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=0.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=BASE_LEARNING_RATE)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    weighting = "Weighted" if args.use_class_weight else "Unweighted"
    run_name = (
        f"DGCNN-LocalXYZ-GlobalXYZ-6D-Official100-Block3m-Loop{args.loop}-"
        f"K20-{weighting}-{timestamp}"
    )
    start_epoch = 1
    global_update = 0
    best = {
        "val_miou": float("-inf"),
        "val_defect_iou": float("-inf"),
        "val_map": float("-inf"),
        "val_defect_ap": float("-inf"),
    }

    if args.resume:
        resume_path = Path(args.resume).resolve()
        if not resume_path.is_file():
            raise FileNotFoundError(resume_path)
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
        expected_weight = (
            CLASS_WEIGHTS.tolist() if args.use_class_weight else None
        )
        if checkpoint.get("class_weight") != expected_weight:
            raise RuntimeError(
                "Resume loss configuration differs from checkpoint: "
                f"checkpoint={checkpoint.get('class_weight')}, requested={expected_weight}"
            )
        saved_loop = checkpoint.get("configuration", {}).get("loop")
        if saved_loop is not None and int(saved_loop) != args.loop:
            raise RuntimeError(
                "Resume loop differs from checkpoint: "
                f"checkpoint={saved_loop}, requested={args.loop}"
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
        run_dir = ROOT / "log" / "rsrd" / run_name

    checkpoint_dir = run_dir / "checkpoint"
    history_path = run_dir / "training_metrics.csv"
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.max_train_steps > 0:
        forward_steps = min(len(train_loader), args.max_train_steps)
    else:
        updates_per_epoch = len(train_dataset) // (
            args.batch_size * args.accum_steps
        )
        forward_steps = updates_per_epoch * args.accum_steps
    if forward_steps < 1:
        raise RuntimeError("Training split is too small for one complete batch")
    updates_per_epoch = math.ceil(forward_steps / args.accum_steps)
    configuration = {
        "model": "Author-equivalent DGCNN semantic segmentation",
        "parameters": parameter_count(model),
        "input": "local XYZ + cloud-normalized XYZ (6 channels)",
        "classes": list(CLASS_NAMES),
        "class_weight": (
            CLASS_WEIGHTS.tolist() if args.use_class_weight else None
        ),
        "label_smoothing": 0.0,
        "optimizer": "Adam(lr=0.001)",
        "scheduler": (
            "Author-style exponential decay adapted to RSRD: "
            "lr*=0.5 every 10000 optimizer updates, "
            "minimum=1e-5"
        ),
        "epochs": args.epochs,
        "block_size_m": BLOCK_SIZE_M,
        "minimum_train_block_points": MIN_TRAIN_BLOCK_POINTS,
        "points_per_block": POINTS_PER_BLOCK,
        "k": K_NEIGHBORS,
        "loop": args.loop,
        "occupied_train_blocks": train_dataset.occupied_blocks,
        "virtual_train_blocks": len(train_dataset),
        "forward_steps_per_epoch": forward_steps,
        "optimizer_updates_per_epoch": updates_per_epoch,
        "physical_batch": args.batch_size,
        "gradient_accumulation": args.accum_steps,
        "effective_batch": args.batch_size * args.accum_steps,
        "eval_batch_size": args.eval_batch_size,
        "workers": args.workers,
        "precision": "FP32",
        "drop_last": True,
        "split": {
            "train": len(train_dataset.paths),
            "val": len(val_paths),
            "test": 90,
        },
        "fixed_test_source_overlap_disclosure": {
            "train_source_frames": 43,
            "val_source_frames": 13,
            "duplicate_cloud_samples": 0,
        },
    }
    (run_dir / "configuration.json").write_text(
        json.dumps(configuration, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"[RSRD] Run: {run_dir}")
    print(
        f"[RSRD] Model: author-equivalent DGCNN semantic segmentation | "
        f"parameters: {parameter_count(model):,}"
    )
    print("[RSRD] Input: aligned metric local XYZ + cloud-normalized XYZ (6 channels)")
    print(
        f"[RSRD] Graph: dynamic exact kNN k={K_NEIGHBORS}, "
        "bounded query chunks=512"
    )
    print("[RSRD] Precision: FP32 | TF32 disabled")
    print(
        f"[RSRD] Batch: physical={args.batch_size} accumulation={args.accum_steps} "
        f"effective={args.batch_size * args.accum_steps}"
    )
    print(
        f"[RSRD] Loss: class_weight="
        f"{CLASS_WEIGHTS.tolist() if args.use_class_weight else None}, "
        "label_smoothing=0.0"
    )
    print(
        f"[RSRD] Optimizer: Adam lr={BASE_LEARNING_RATE:g} | "
        f"lr*=0.5 every {OFFICIAL_DECAY_UPDATES:,} optimizer updates | "
        f"minimum={MINIMUM_LEARNING_RATE:g}"
    )
    print(
        f"[RSRD] Split: train={len(train_dataset.paths)}, val={len(val_paths)}, "
        "fixed test=90 (not run during training)"
    )
    print(
        f"[RSRD] Train: block={BLOCK_SIZE_M:g} m, "
        f"minimum_points={MIN_TRAIN_BLOCK_POINTS}, "
        f"occupied_blocks={train_dataset.occupied_blocks:,}, loop={args.loop}, "
        f"virtual_blocks={len(train_dataset):,}, "
        f"forward_steps/epoch={forward_steps:,}, "
        f"optimizer_updates/epoch={updates_per_epoch:,}"
    )

    if start_epoch > args.epochs:
        print(
            f"[RSRD] Checkpoint already reached epoch {start_epoch - 1}; "
            f"target is {args.epochs}. Nothing to train."
        )
        return

    total_started = time.perf_counter()
    completed_epoch_seconds: list[float] = []
    for epoch in range(start_epoch, args.epochs + 1):
        train_dataset.set_epoch(epoch)
        epoch_started = time.perf_counter()
        train_started = time.perf_counter()
        loss, train_miou, global_update, learning_rate, bn_momentum = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            epoch,
            args.epochs,
            args.accum_steps,
            global_update,
            max_steps=forward_steps,
        )
        train_seconds = time.perf_counter() - train_started

        val_started = time.perf_counter()
        val_metrics = evaluate_paths(
            model,
            val_paths,
            device,
            "Val complete raw point clouds via non-overlapping 3 m blocks",
            eval_batch_size=args.eval_batch_size,
        )
        val_seconds = time.perf_counter() - val_started
        torch.cuda.empty_cache()

        epoch_seconds = time.perf_counter() - epoch_started
        completed_epoch_seconds.append(epoch_seconds)
        average_epoch = (
            time.perf_counter() - total_started
        ) / len(completed_epoch_seconds)
        eta = average_epoch * (args.epochs - epoch)

        print(
            f"[RSRD] Epoch {epoch:03d} loss {loss:.4f} train_mIoU {train_miou:.2f} "
            f"val_OA {val_metrics['oa']:.2f} val_mAcc {val_metrics['macc']:.2f} "
            f"val_mIoU {val_metrics['miou']:.2f} "
            f"background_IoU {val_metrics['background_iou']:.2f} "
            f"defect_IoU {val_metrics['defect_iou']:.2f} "
            f"val_mAP {val_metrics['map']:.2f} "
            f"background_AP {val_metrics['background_ap']:.2f} "
            f"defect_AP {val_metrics['defect_ap']:.2f} "
            f"defect_F1 {val_metrics['defect_f1']:.2f}"
        )
        print(f"[RSRD] Val IoU per class: {np.round(val_metrics['iou_per_class'], 2)}")
        print(f"[RSRD] Val AP per class: {np.round(val_metrics['ap_per_class'], 2)}")
        print(
            f"[RSRD] Val Precision per class: "
            f"{np.round(val_metrics['precision_per_class'], 2)}"
        )
        print(
            f"[RSRD] Val Recall per class: "
            f"{np.round(val_metrics['recall_per_class'], 2)}"
        )
        print(f"[RSRD] Val F1 per class: {np.round(val_metrics['f1_per_class'], 2)}")
        print(
            f"[RSRD] Val GT ratio per class: "
            f"{np.round(val_metrics['gt_ratio_per_class'], 3)}"
        )
        print(
            f"[RSRD] Val Pred ratio per class: "
            f"{np.round(val_metrics['pred_ratio_per_class'], 3)}"
        )
        print(
            f"[RSRD] Epoch {epoch}/{args.epochs} timing | "
            f"train {format_duration(train_seconds)} | "
            f"val {format_duration(val_seconds)} | "
            f"epoch_total {format_duration(epoch_seconds)} | "
            f"avg_epoch {format_duration(average_epoch)} | "
            f"ETA {format_duration(eta)}"
        )

        row = {
            "epoch": epoch,
            "global_update": global_update,
            "lr": learning_rate,
            "bn_momentum": bn_momentum,
            "loss": loss,
            "train_miou": train_miou,
            "val_oa": val_metrics["oa"],
            "val_macc": val_metrics["macc"],
            "val_miou": val_metrics["miou"],
            "val_background_iou": val_metrics["background_iou"],
            "val_defect_iou": val_metrics["defect_iou"],
            "val_map": val_metrics["map"],
            "val_background_ap": val_metrics["background_ap"],
            "val_defect_ap": val_metrics["defect_ap"],
            "train_seconds": train_seconds,
            "val_seconds": val_seconds,
            "epoch_seconds": epoch_seconds,
            "avg_epoch_seconds": average_epoch,
            "eta_seconds": eta,
        }
        append_history(history_path, row)
        save_training_curves(history_path, run_dir / "training_curves.png")

        selections = (
            ("val_miou", "miou", "best_val_miou.pth"),
            ("val_defect_iou", "defect_iou", "best_val_defect_iou.pth"),
            ("val_map", "map", "best_val_map.pth"),
            ("val_defect_ap", "defect_ap", "best_val_defect_ap.pth"),
        )
        improved: list[tuple[str, float]] = []
        for best_name, metric_name, filename in selections:
            value = val_metrics[metric_name]
            if np.isfinite(value) and value > best[best_name]:
                best[best_name] = float(value)
                improved.append((filename, float(value)))

        payload = checkpoint_payload(
            model, optimizer, epoch, global_update, best, args, run_dir
        )
        atomic_torch_save(payload, checkpoint_dir / "latest.pth")
        for filename, value in improved:
            atomic_torch_save(payload, checkpoint_dir / filename)
            print(f"[RSRD] Saved {filename}: {value:.4f}")


if __name__ == "__main__":
    main()
