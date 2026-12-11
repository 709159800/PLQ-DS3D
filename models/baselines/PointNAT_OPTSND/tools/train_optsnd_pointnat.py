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

from pointnat_optsnd.constants import (  # noqa: E402
    CLASS_NAMES,
    CLASS_WEIGHTS,
    EPOCHS,
    SEED,
    TRAIN_LOOP,
    VOXEL_MAX,
    VOXEL_SIZE,
)
from pointnat_optsnd.data import OPTSNDPointNATTrainDataset, resolve_paths  # noqa: E402
from pointnat_optsnd.evaluation import evaluate_paths  # noqa: E402
from pointnat_optsnd.metrics import confusion, confusion_metrics  # noqa: E402
from pointnat_optsnd.model import PointNATSemanticSeg, parameter_count  # noqa: E402
from pointnat_optsnd.reporting import (  # noqa: E402
    append_history,
    format_duration,
    save_training_curves,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=r"__PUBLIC_DATA_ROOT__/OPT-SND")
    parser.add_argument("--split-root", default=str(ROOT / "data_splits"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--accum-steps", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--loop", type=int, default=TRAIN_LOOP)
    parser.add_argument("--resume", default="")
    parser.add_argument("--run-dir", default="")
    weight_group = parser.add_mutually_exclusive_group()
    weight_group.add_argument("--use-class-weight", action="store_true")
    weight_group.add_argument(
        "--no-class-weight",
        action="store_false",
        dest="use_class_weight",
        help=argparse.SUPPRESS,
    )
    parser.set_defaults(use_class_weight=True)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def worker_seed(worker_id: int) -> None:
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
    released = False
    if reserved >= int(total * 0.70) and reserved - allocated >= 4 * 2**30:
        torch.cuda.empty_cache()
        reserved = torch.cuda.memory_reserved(device)
        released = True
    print(
        f"[OPTSND] CUDA memory batch {batch_index}: "
        f"allocated={allocated / 2**30:.2f} GiB "
        f"reserved={reserved / 2**30:.2f} GiB "
        f"peak={peak / 2**30:.2f} GiB total={total / 2**30:.2f} GiB"
        f"{' | cache released' if released else ''}"
    )


def build_checkpoint(
    model,
    optimizer,
    scheduler,
    epoch: int,
    best: dict,
    args,
    run_dir: Path,
) -> dict:
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": int(epoch),
        "best": dict(best),
        "class_names": list(CLASS_NAMES),
        "class_weight": CLASS_WEIGHTS.tolist() if args.use_class_weight else None,
        "label_smoothing": 0.0 if args.use_class_weight else 0.2,
        "configuration": {
            "epochs": args.epochs,
            "loop": args.loop,
            "voxel_size": VOXEL_SIZE,
            "voxel_max": VOXEL_MAX,
            "physical_batch": args.batch_size,
            "accum_steps": args.accum_steps,
            "effective_batch": args.batch_size * args.accum_steps,
            "workers": args.workers,
            "knn_backend": os.environ.get("POINTNAT_KNN_BACKEND", "pointops"),
            "cuda_allocator": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""),
            "input": "aligned XYZ coordinates + [nx, ny, nz, local_z]",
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
) -> tuple[float, float]:
    model.train()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    matrix = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    loss_sum = 0.0
    batch_count = 0
    optimizer.zero_grad(set_to_none=True)
    progress = tqdm(loader, desc=f"Train Epoch [{epoch}/{epochs}]", dynamic_ncols=True)
    for batch_index, batch in enumerate(progress, start=1):
        pos = batch["pos"].to(device, non_blocking=True)
        feature = batch["x"].to(device, non_blocking=True)
        target = batch["y"].to(device, non_blocking=True)
        logits = model(pos, feature)
        loss = criterion(logits, target)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at batch {batch_index}")
        (loss / accum_steps).backward()
        should_step = batch_index % accum_steps == 0 or batch_index == len(loader)
        if should_step:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        prediction = logits.detach().argmax(dim=1).cpu().numpy()
        matrix += confusion(prediction.reshape(-1), target.detach().cpu().numpy().reshape(-1))
        loss_sum += float(loss.item())
        batch_count += 1
        progress.set_postfix(loss=f"{loss_sum / batch_count:.4f}")
        del pos, feature, target, logits, loss, prediction
        if batch_index % 25 == 0:
            report_cuda_memory(device, batch_index)
    if batch_count and batch_count % 25 != 0:
        report_cuda_memory(device, batch_count)
    return loss_sum / max(batch_count, 1), confusion_metrics(matrix)["miou"]


def main():
    args = parse_args()
    if args.batch_size < 1 or args.accum_steps < 1:
        raise ValueError("batch-size and accum-steps must be positive")
    seed_everything(SEED)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the official PointNAT operators")
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")

    train_dataset = OPTSNDPointNATTrainDataset(
        args.data_root,
        args.split_root,
        voxel_size=VOXEL_SIZE,
        voxel_max=VOXEL_MAX,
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
    )

    model = PointNATSemanticSeg().to(device)
    weight = (
        torch.tensor(CLASS_WEIGHTS, dtype=torch.float32, device=device)
        if args.use_class_weight
        else None
    )
    criterion = nn.CrossEntropyLoss(
        weight=weight,
        label_smoothing=0.0 if args.use_class_weight else 0.2,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-5
    )

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    weighting = "Weighted" if args.use_class_weight else "Unweighted"
    run_name = (
        f"PointNAT-XYZNormalZ-Official100-Loop{args.loop}-{weighting}-{timestamp}"
    )
    start_epoch = 1
    best = {
        "val_miou": float("-inf"),
        "val_defect_miou": float("-inf"),
        "val_pit_stain_miou": float("-inf"),
        "val_map": float("-inf"),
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
        start_epoch = int(checkpoint["epoch"]) + 1
        best.update(checkpoint.get("best", {}))
        run_dir = resume_path.parent.parent
    elif args.run_dir:
        run_dir = Path(args.run_dir).resolve()
    else:
        run_dir = ROOT / "log" / "optsnd" / run_name

    checkpoint_dir = run_dir / "checkpoint"
    history_path = run_dir / "training_metrics.csv"
    run_dir.mkdir(parents=True, exist_ok=True)
    configuration = {
        "model": "Official PointNAT semantic architecture",
        "parameters": parameter_count(model),
        "input": "aligned XYZ + normal XYZ + local_z",
        "classes": list(CLASS_NAMES),
        "class_weight": CLASS_WEIGHTS.tolist() if args.use_class_weight else None,
        "label_smoothing": 0.0 if args.use_class_weight else 0.2,
        "optimizer": "AdamW(lr=0.01, weight_decay=1e-4)",
        "scheduler": "CosineAnnealingLR(eta_min=1e-5)",
        "epochs": args.epochs,
        "loop": args.loop,
        "voxel_size": VOXEL_SIZE,
        "voxel_max": VOXEL_MAX,
        "physical_batch": args.batch_size,
        "gradient_accumulation": args.accum_steps,
        "effective_batch": args.batch_size * args.accum_steps,
        "workers": args.workers,
        "knn_backend": os.environ.get("POINTNAT_KNN_BACKEND", "pointops"),
        "cuda_allocator": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""),
        "split": {
            "train": len(train_dataset.paths),
            "val": len(val_paths),
            "test": 163,
        },
    }
    (run_dir / "configuration.json").write_text(
        json.dumps(configuration, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"[OPTSND] Run: {run_dir}")
    print(
        f"[OPTSND] Model: PointNAT official semantic architecture | "
        f"parameters: {parameter_count(model):,}"
    )
    print("[OPTSND] Input: aligned XYZ coordinates; features=[nx,ny,nz,local_z]")
    print("[OPTSND] Precision: FP32")
    print("[OPTSND] KNN: exact PointOps CUDA (bounded-memory exhaustive search)")
    print(
        f"[OPTSND] Batch: physical={args.batch_size} accumulation={args.accum_steps} "
        f"effective={args.batch_size * args.accum_steps}"
    )
    print(
        f"[OPTSND] Loss: class_weight="
        f"{CLASS_WEIGHTS.tolist() if args.use_class_weight else None}, "
        f"label_smoothing={0.0 if args.use_class_weight else 0.2}"
    )
    print(
        f"[OPTSND] Split: train={len(train_dataset.paths)}, val={len(val_paths)}, "
        "fixed test=163 (not run during training)"
    )
    print(
        f"[OPTSND] Train samples/epoch: {len(train_dataset.paths)} x loop {args.loop} "
        f"= {len(train_dataset):,}"
    )

    if start_epoch > args.epochs:
        print(
            f"[OPTSND] Checkpoint already reached epoch {start_epoch - 1}; "
            f"target is {args.epochs}. Nothing to train."
        )
        return

    total_started = time.perf_counter()
    completed_epoch_seconds: list[float] = []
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
            device,
            epoch,
            args.epochs,
            args.accum_steps,
        )
        train_seconds = time.perf_counter() - train_started

        val_started = time.perf_counter()
        val_metrics = evaluate_paths(
            model,
            val_paths,
            device,
            "Val complete original point clouds",
            voxel_size=VOXEL_SIZE,
            point_count=VOXEL_MAX,
            overlap=0.5,
        )
        val_seconds = time.perf_counter() - val_started
        torch.cuda.empty_cache()
        scheduler.step()

        epoch_seconds = time.perf_counter() - epoch_started
        completed_epoch_seconds.append(epoch_seconds)
        average_epoch = (
            time.perf_counter() - total_started
        ) / len(completed_epoch_seconds)
        eta = average_epoch * (args.epochs - epoch)

        print(
            f"[OPTSND] Epoch {epoch:03d} loss {loss:.4f} train_mIoU {train_miou:.2f} "
            f"val_OA {val_metrics['oa']:.2f} val_mAcc {val_metrics['macc']:.2f} "
            f"val_mIoU {val_metrics['miou']:.2f} "
            f"val_defect_mIoU {val_metrics['defect_miou']:.2f} "
            f"val_PitStain_mIoU {val_metrics['pit_stain_miou']:.2f} "
            f"val_mAP {val_metrics['map']:.2f} "
            f"val_defect_mAP {val_metrics['defect_map']:.2f} "
            f"val_PitStain_mAP {val_metrics['pit_stain_map']:.2f}"
        )
        print(f"[OPTSND] Val IoU per class: {np.round(val_metrics['iou_per_class'], 2)}")
        print(f"[OPTSND] Val AP per class: {np.round(val_metrics['ap_per_class'], 2)}")
        print(
            f"[OPTSND] Val Precision per class: "
            f"{np.round(val_metrics['precision_per_class'], 2)}"
        )
        print(
            f"[OPTSND] Val Recall per class: "
            f"{np.round(val_metrics['recall_per_class'], 2)}"
        )
        print(f"[OPTSND] Val F1 per class: {np.round(val_metrics['f1_per_class'], 2)}")
        print(
            f"[OPTSND] Val GT ratio per class: "
            f"{np.round(val_metrics['gt_ratio_per_class'], 3)}"
        )
        print(
            f"[OPTSND] Val Pred ratio per class: "
            f"{np.round(val_metrics['pred_ratio_per_class'], 3)}"
        )
        print(
            f"[OPTSND] Epoch {epoch}/{args.epochs} timing | "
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
            "val_defect_miou": val_metrics["defect_miou"],
            "val_pit_stain_miou": val_metrics["pit_stain_miou"],
            "val_map": val_metrics["map"],
            "val_defect_map": val_metrics["defect_map"],
            "val_pit_stain_map": val_metrics["pit_stain_map"],
            "train_seconds": train_seconds,
            "val_seconds": val_seconds,
            "epoch_seconds": epoch_seconds,
            "avg_epoch_seconds": average_epoch,
            "eta_seconds": eta,
        }
        append_history(history_path, row)
        save_training_curves(history_path, run_dir / "training_curves.png")

        payload = build_checkpoint(
            model, optimizer, scheduler, epoch, best, args, run_dir
        )
        atomic_torch_save(payload, checkpoint_dir / "latest.pth")
        selections = (
            ("val_miou", "miou", "best_val_miou.pth"),
            ("val_defect_miou", "defect_miou", "best_val_defect_miou.pth"),
            (
                "val_pit_stain_miou",
                "pit_stain_miou",
                "best_val_pit_stain_miou.pth",
            ),
            ("val_map", "map", "best_val_map.pth"),
        )
        for best_name, metric_name, filename in selections:
            value = val_metrics[metric_name]
            if np.isfinite(value) and value > best[best_name]:
                best[best_name] = float(value)
                payload["best"] = dict(best)
                atomic_torch_save(payload, checkpoint_dir / filename)
                print(f"[OPTSND] Saved {filename}: {value:.4f}")

        payload["best"] = dict(best)
        atomic_torch_save(payload, checkpoint_dir / "latest.pth")


if __name__ == "__main__":
    main()
