from __future__ import annotations

import argparse
import json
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

from ptv2_rsrd.constants import (  # noqa: E402
    CLASS_NAMES,
    CLASS_WEIGHTS,
    EPOCHS,
    INFERENCE_POINT_MAX,
    SEED,
    TRAIN_POINT_MAX,
    TRAIN_LOOP,
    VOXEL_SIZE,
)
from ptv2_rsrd.data import (  # noqa: E402
    RSRDPTv2TrainDataset,
    collate_clouds,
    resolve_paths,
)
from ptv2_rsrd.evaluation import evaluate_paths  # noqa: E402
from ptv2_rsrd.metrics import confusion, confusion_metrics  # noqa: E402
from ptv2_rsrd.model import build_ptv2m2, parameter_count  # noqa: E402
from ptv2_rsrd.reporting import (  # noqa: E402
    append_history,
    format_duration,
    save_training_curves,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        default=str(ROOT / "data" / "rsrd_official90_v1" / "cache"),
    )
    parser.add_argument("--split-root", default=str(ROOT / "data_splits"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--accum-steps", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--loop", type=int, default=TRAIN_LOOP)
    parser.add_argument("--resume", default="")
    parser.add_argument("--run-dir", default="")
    parser.add_argument("--disable-amp", action="store_true")
    parser.add_argument("--enable-checkpointing", action="store_true")
    weight_group = parser.add_mutually_exclusive_group()
    weight_group.add_argument("--use-class-weight", action="store_true")
    weight_group.add_argument("--no-class-weight", action="store_false", dest="use_class_weight")
    parser.set_defaults(use_class_weight=True)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--memory-report-interval", type=int, default=0)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def worker_seed(worker_id: int) -> None:
    del worker_id
    value = torch.initial_seed() % (2**32)
    np.random.seed(value)
    random.seed(value)


def atomic_torch_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def report_cuda_memory(device: torch.device, batch_index: int) -> None:
    torch.cuda.synchronize(device)
    allocated = torch.cuda.memory_allocated(device)
    reserved = torch.cuda.memory_reserved(device)
    peak = torch.cuda.max_memory_allocated(device)
    total = torch.cuda.get_device_properties(device).total_memory
    print(
        f"[RSRD] CUDA batch {batch_index}: "
        f"allocated={allocated / 2**30:.2f} GiB "
        f"reserved={reserved / 2**30:.2f} GiB "
        f"peak={peak / 2**30:.2f} GiB total={total / 2**30:.2f} GiB"
    )


def build_checkpoint(
    model,
    optimizer,
    scheduler,
    scaler,
    epoch: int,
    best: dict,
    args,
) -> dict:
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": int(epoch),
        "best": dict(best),
        "class_names": list(CLASS_NAMES),
        "class_weight": CLASS_WEIGHTS.tolist() if args.use_class_weight else None,
        "label_smoothing": 0.0,
        "configuration": {
            "model": "PT-v2m2",
            "epochs": args.epochs,
            "loop": args.loop,
            "voxel_size_m": VOXEL_SIZE,
            "train_point_max": TRAIN_POINT_MAX,
            "inference_fragment_point_max": INFERENCE_POINT_MAX,
            "physical_batch": args.batch_size,
            "accum_steps": args.accum_steps,
            "effective_batch": args.batch_size * args.accum_steps,
            "workers": args.workers,
            "amp_fp16": not args.disable_amp,
            "input": "centered metric XYZ",
        },
    }


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler,
    device,
    epoch: int,
    epochs: int,
    accum_steps: int,
    use_amp: bool,
    memory_report_interval: int,
) -> tuple[float, float]:
    model.train()
    torch.cuda.reset_peak_memory_stats(device)
    matrix = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    loss_sum = 0.0
    batch_count = 0
    optimizer.zero_grad(set_to_none=True)
    group_size = accum_steps
    progress = tqdm(loader, desc=f"Train Epoch [{epoch}/{epochs}]", dynamic_ncols=True)
    for batch_index, batch in enumerate(progress, start=1):
        if (batch_index - 1) % accum_steps == 0:
            group_size = min(accum_steps, len(loader) - batch_index + 1)
        data = {
            "coord": batch["coord"].to(device, non_blocking=True),
            "feat": batch["feat"].to(device, non_blocking=True),
            "offset": batch["offset"].to(device, non_blocking=True),
        }
        target = batch["label"].to(device, non_blocking=True)
        with torch.autocast(
            device_type="cuda", dtype=torch.float16, enabled=use_amp
        ):
            logits = model(data)
            loss = criterion(logits, target)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at batch {batch_index}")
        scaler.scale(loss / group_size).backward()
        should_step = (
            batch_index % accum_steps == 0 or batch_index == len(loader)
        )
        if should_step:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        prediction = logits.detach().argmax(dim=1).cpu().numpy()
        matrix += confusion(prediction, target.detach().cpu().numpy())
        loss_sum += float(loss.item())
        batch_count += 1
        progress.set_postfix(loss=f"{loss_sum / batch_count:.4f}")
        if memory_report_interval > 0 and batch_index % memory_report_interval == 0:
            report_cuda_memory(device, batch_index)
        del data, target, logits, loss, prediction
    return loss_sum / max(batch_count, 1), confusion_metrics(matrix)["miou"]


def main():
    args = parse_args()
    if args.batch_size < 1 or args.accum_steps < 1:
        raise ValueError("batch-size and accum-steps must be positive")
    seed_everything(SEED)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for PTv2 Mode2")
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    use_amp = not args.disable_amp

    train_dataset = RSRDPTv2TrainDataset(
        args.data_root,
        args.split_root,
        loop=args.loop,
        seed=SEED,
        limit=args.train_limit,
    )
    val_paths = resolve_paths(
        args.data_root, args.split_root, "val.txt", limit=args.val_limit
    )
    generator = torch.Generator().manual_seed(SEED)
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
        in_channels=3,
        enable_checkpoint=args.enable_checkpointing,
    ).to(device)
    weight = (
        torch.as_tensor(CLASS_WEIGHTS, dtype=torch.float32, device=device)
        if args.use_class_weight
        else None
    )
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[int(args.epochs * 0.6), int(args.epochs * 0.8)], gamma=0.1
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    weighting = "Weighted" if args.use_class_weight else "Unweighted"
    run_name = f"PTv2m2-XYZ-OfficialUpdates100-Loop{args.loop}-{weighting}-{timestamp}"
    start_epoch = 1
    best = {
        "val_miou": float("-inf"),
        "val_defect_iou": float("-inf"),
        "val_map": float("-inf"),
        "val_defect_f1": float("-inf"),
    }

    if args.resume:
        resume_path = Path(args.resume).resolve()
        if not resume_path.is_file():
            raise FileNotFoundError(resume_path)
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
        expected_weight = CLASS_WEIGHTS.tolist() if args.use_class_weight else None
        if checkpoint.get("class_weight") != expected_weight:
            raise RuntimeError(
                "Resume loss configuration differs from checkpoint: "
                f"checkpoint={checkpoint.get('class_weight')}, requested={expected_weight}"
            )
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        if checkpoint.get("scaler"):
            scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best.update(checkpoint.get("best", {}))
        run_dir = resume_path.parent.parent
    elif args.run_dir:
        run_dir = Path(args.run_dir).resolve()
    else:
        run_dir = ROOT / "log" / "rsrd" / run_name

    checkpoint_dir = run_dir / "checkpoint"
    history_path = run_dir / "training_metrics.csv"
    run_dir.mkdir(parents=True, exist_ok=True)
    configuration = {
        "model": "Official Point Transformer V2 Mode2 (PT-v2m2)",
        "parameters": parameter_count(model),
        "input": "centered metric XYZ",
        "classes": list(CLASS_NAMES),
        "class_weight": CLASS_WEIGHTS.tolist() if args.use_class_weight else None,
        "label_smoothing": 0.0,
        "optimizer": "AdamW(lr=0.0025, weight_decay=0.05)",
        "scheduler": f"MultiStepLR(milestones={[int(args.epochs*0.6), int(args.epochs*0.8)]}, gamma=0.1)",
        "epochs": args.epochs,
        "loop": args.loop,
        "voxel_size_m": VOXEL_SIZE,
        "train_point_max": TRAIN_POINT_MAX,
        "inference_fragment_point_max": INFERENCE_POINT_MAX,
        "physical_batch": args.batch_size,
        "gradient_accumulation": args.accum_steps,
        "effective_batch": args.batch_size * args.accum_steps,
        "workers": args.workers,
        "amp_fp16": use_amp,
        "split": {
            "train": len(train_dataset.paths),
            "val": len(val_paths),
            "test": 90,
        },
    }
    (run_dir / "configuration.json").write_text(
        json.dumps(configuration, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"[RSRD] Run: {run_dir}")
    print(
        f"[RSRD] Model: PT-v2m2 official Mode2 | parameters: {parameter_count(model):,}"
    )
    print("[RSRD] Input: aligned metric XYZ coordinates; features=centered XYZ")
    train_point_policy = (
        "complete voxel cloud"
        if TRAIN_POINT_MAX <= 0
        else f"maximum {TRAIN_POINT_MAX:,} voxel points"
    )
    print(f"[RSRD] Train cloud policy: {train_point_policy}")
    inference_policy = (
        "no crop; complete voxel cloud"
        if INFERENCE_POINT_MAX <= 0
        else f"overlapping {INFERENCE_POINT_MAX:,}-point fragments"
    )
    print(f"[RSRD] Val policy: {inference_policy}; inverse-map to all raw points")
    print(f"[RSRD] Precision: {'FP16 AMP' if use_amp else 'FP32'}")
    print("[RSRD] KNN: exact hybrid cKDTree (large) / PointOps CUDA (small)")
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
        f"[RSRD] Split: train={len(train_dataset.paths)}, val={len(val_paths)}, "
        "fixed test=90 (not run during training)"
    )
    print(
        f"[RSRD] Train samples/epoch: {len(train_dataset.paths)} x loop {args.loop} "
        f"= {len(train_dataset):,}; optimizer updates~"
        f"{int(np.ceil(len(train_loader) / args.accum_steps))}"
    )

    if start_epoch > args.epochs:
        print(
            f"[RSRD] Checkpoint already reached epoch {start_epoch - 1}; "
            f"target is {args.epochs}. Nothing to train."
        )
        return

    total_started = time.perf_counter()
    for epoch in range(start_epoch, args.epochs + 1):
        train_dataset.set_epoch(epoch)
        epoch_started = time.perf_counter()
        train_started = time.perf_counter()
        learning_rate = optimizer.param_groups[0]["lr"]
        loss, train_miou = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            epoch,
            args.epochs,
            args.accum_steps,
            use_amp,
            args.memory_report_interval,
        )
        train_seconds = time.perf_counter() - train_started

        val_started = time.perf_counter()
        val_metrics = evaluate_paths(
            model,
            val_paths,
            device,
            "Val complete original point clouds",
            voxel_size=VOXEL_SIZE,
            use_amp=use_amp,
        )
        val_seconds = time.perf_counter() - val_started
        torch.cuda.empty_cache()
        scheduler.step()

        epoch_seconds = time.perf_counter() - epoch_started
        average_epoch = (time.perf_counter() - total_started) / (epoch - start_epoch + 1)
        eta = average_epoch * (args.epochs - epoch)

        print(
            f"[RSRD] Epoch {epoch:03d} loss {loss:.4f} train_mIoU {train_miou:.2f} "
            f"val_OA {val_metrics['oa']:.2f} val_mAcc {val_metrics['macc']:.2f} "
            f"val_mIoU {val_metrics['miou']:.2f} "
            f"val_background_IoU {val_metrics['background_iou']:.2f} "
            f"val_defect_IoU {val_metrics['defect_iou']:.2f} "
            f"val_mAP {val_metrics['map']:.2f} "
            f"val_defect_AP {val_metrics['defect_ap']:.2f} "
            f"val_defect_F1 {val_metrics['defect_f1']:.2f}"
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
            "lr": learning_rate,
            "loss": loss,
            "train_miou": train_miou,
            "val_oa": val_metrics["oa"],
            "val_macc": val_metrics["macc"],
            "val_miou": val_metrics["miou"],
            "val_defect_iou": val_metrics["defect_iou"],
            "val_map": val_metrics["map"],
            "val_defect_ap": val_metrics["defect_ap"],
            "val_defect_f1": val_metrics["defect_f1"],
            "train_seconds": train_seconds,
            "val_seconds": val_seconds,
            "epoch_seconds": epoch_seconds,
            "avg_epoch_seconds": average_epoch,
            "eta_seconds": eta,
        }
        append_history(history_path, row)
        save_training_curves(history_path, run_dir / "training_curves.png")

        payload = build_checkpoint(
            model, optimizer, scheduler, scaler, epoch, best, args
        )
        atomic_torch_save(payload, checkpoint_dir / "latest.pth")
        selections = (
            ("val_miou", "miou", "best_val_miou.pth"),
            ("val_defect_iou", "defect_iou", "best_val_defect_iou.pth"),
            ("val_map", "map", "best_val_map.pth"),
            ("val_defect_f1", "defect_f1", "best_val_defect_f1.pth"),
        )
        for best_name, metric_name, filename in selections:
            value = val_metrics[metric_name]
            if np.isfinite(value) and value > best[best_name]:
                best[best_name] = float(value)
                payload["best"] = dict(best)
                atomic_torch_save(payload, checkpoint_dir / filename)
                print(f"[RSRD] Saved {filename}: {value:.4f}")
        if epoch % 10 == 0:
            payload["best"] = dict(best)
            atomic_torch_save(payload, checkpoint_dir / f"epoch_{epoch:04d}.pth")
        payload["best"] = dict(best)
        atomic_torch_save(payload, checkpoint_dir / "latest.pth")


if __name__ == "__main__":
    main()
