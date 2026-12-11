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
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ptv3_optsnd.constants import (  # noqa: E402
    CLASS_NAMES,
    CLASS_WEIGHTS,
    EPOCHS,
    POINT_MAX,
    SEED,
    TRAIN_LOOP,
    TRAIN_SAMPLE_RATE,
    VOXEL_SIZE,
)
from ptv3_optsnd.data import (  # noqa: E402
    OPTSNDPTv3TrainDataset,
    collate_clouds,
    resolve_paths,
)
from ptv3_optsnd.evaluation import evaluate_paths  # noqa: E402
from ptv3_optsnd.losses import CELovaszLoss  # noqa: E402
from ptv3_optsnd.metrics import confusion, confusion_metrics  # noqa: E402
from ptv3_optsnd.model import build_ptv3, parameter_count  # noqa: E402
from ptv3_optsnd.reporting import (  # noqa: E402
    append_history,
    format_duration,
    save_training_curves,
)


BASE_MAX_LR = 0.002
BLOCK_MAX_LR = 0.0002
GRAD_CLIP_NORM = 1.0


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=r"__PUBLIC_DATA_ROOT__/OPT-SND")
    parser.add_argument("--split-root", default=str(ROOT / "data_splits"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accum-steps", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--loop", type=int, default=TRAIN_LOOP)
    parser.add_argument("--resume", default="")
    parser.add_argument(
        "--safe-resume",
        action="store_true",
        help=(
            "Load model/best metrics from --resume, but reset optimizer, scaler, "
            "and OneCycleLR using the safer learning-rate schedule."
        ),
    )
    parser.add_argument("--run-dir", default="")
    parser.add_argument("--disable-amp", action="store_true")
    weight_group = parser.add_mutually_exclusive_group()
    weight_group.add_argument("--use-class-weight", action="store_true")
    weight_group.add_argument("--no-class-weight", action="store_false", dest="use_class_weight")
    parser.set_defaults(use_class_weight=True)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--memory-report-interval", type=int, default=0)
    parser.add_argument("--base-max-lr", type=float, default=BASE_MAX_LR)
    parser.add_argument("--block-max-lr", type=float, default=BLOCK_MAX_LR)
    parser.add_argument(
        "--freeze-bn-stats",
        action="store_true",
        help="Keep BatchNorm running mean/variance fixed while affine parameters train.",
    )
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
        f"[OPTSND] CUDA batch {batch_index}: "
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
            "model": "PT-v3m1-RPE",
            "epochs": args.epochs,
            "loop": args.loop,
            "voxel_size_mm": VOXEL_SIZE,
            "sample_rate": TRAIN_SAMPLE_RATE,
            "point_max": POINT_MAX,
            "physical_batch": args.batch_size,
            "accum_steps": args.accum_steps,
            "effective_batch": args.batch_size * args.accum_steps,
            "workers": args.workers,
            "amp_bf16": not args.disable_amp,
            "gradient_clip_norm": GRAD_CLIP_NORM,
            "safe_resume": bool(args.safe_resume),
            "base_max_lr": args.base_max_lr,
            "block_max_lr": args.block_max_lr,
            "freeze_bn_stats": bool(args.freeze_bn_stats),
            "input": "centered XYZ + source normal XYZ",
        },
    }


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scheduler,
    scaler,
    device,
    epoch: int,
    epochs: int,
    accum_steps: int,
    use_amp: bool,
    memory_report_interval: int,
    freeze_bn_stats: bool,
) -> tuple[float, float]:
    model.train()
    if freeze_bn_stats:
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()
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
        sample_ids = batch.get("sample_id", [])
        data = {
            "coord": batch["coord"].to(device, non_blocking=True),
            "grid_coord": batch["grid_coord"].to(device, non_blocking=True),
            "feat": batch["feat"].to(device, non_blocking=True),
            "offset": batch["offset"].to(device, non_blocking=True),
        }
        target = batch["label"].to(device, non_blocking=True)
        if not torch.isfinite(data["coord"]).all() or not torch.isfinite(data["feat"]).all():
            raise FloatingPointError(
                f"Non-finite training input at batch {batch_index}; samples={sample_ids}"
            )
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, enabled=use_amp
        ):
            logits = model(data)
        if not torch.isfinite(logits).all():
            raise FloatingPointError(
                f"Non-finite model logits at batch {batch_index}; samples={sample_ids}"
            )
        # Always reduce CE and Lovasz in FP32 even when the backbone uses BF16 AMP.
        with torch.autocast(device_type="cuda", enabled=False):
            loss = criterion(logits.float(), target)
        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Non-finite training loss at batch {batch_index}; samples={sample_ids}"
            )
        scaler.scale(loss / group_size).backward()
        should_step = (
            batch_index % accum_steps == 0 or batch_index == len(loader)
        )
        if should_step:
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=GRAD_CLIP_NORM
            )
            if not torch.isfinite(grad_norm):
                optimizer.zero_grad(set_to_none=True)
                raise FloatingPointError(
                    f"Non-finite gradient norm at batch {batch_index}; "
                    f"samples={sample_ids}"
                )
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= previous_scale:
                scheduler.step()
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
        raise RuntimeError("CUDA is required for PTv3")
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    use_amp = not args.disable_amp

    train_dataset = OPTSNDPTv3TrainDataset(
        args.data_root,
        args.split_root,
        voxel_size=VOXEL_SIZE,
        sample_rate=TRAIN_SAMPLE_RATE,
        point_max=POINT_MAX,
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

    model = build_ptv3(
        num_classes=len(CLASS_NAMES),
        in_channels=6,
    ).to(device)
    weight = (
        torch.as_tensor(CLASS_WEIGHTS, dtype=torch.float32, device=device)
        if args.use_class_weight
        else None
    )
    criterion = CELovaszLoss(weight=weight)
    base_parameters = []
    block_parameters = []
    for name, parameter in model.named_parameters():
        (block_parameters if "block" in name else base_parameters).append(parameter)
    optimizer = torch.optim.AdamW(
        [
            {"params": base_parameters, "lr": args.base_max_lr},
            {"params": block_parameters, "lr": args.block_max_lr},
        ],
        weight_decay=0.05,
    )
    updates_per_epoch = int(np.ceil(len(train_loader) / args.accum_steps))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[args.base_max_lr, args.block_max_lr],
        total_steps=args.epochs * updates_per_epoch,
        pct_start=0.05,
        anneal_strategy="cos",
        div_factor=10.0,
        final_div_factor=1000.0,
    )
    # BF16 has FP32-like exponent range and does not require gradient scaling.
    scaler = torch.amp.GradScaler("cuda", enabled=False)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    weighting = "Weighted" if args.use_class_weight else "Unweighted"
    run_name = (
        f"PTv3m1-RPE128-XYZNormal-Official100-Loop{args.loop}-"
        f"{weighting}-{timestamp}"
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
        start_epoch = int(checkpoint["epoch"]) + 1
        best.update(checkpoint.get("best", {}))
        if args.safe_resume:
            remaining_epochs = max(args.epochs - int(checkpoint["epoch"]), 1)
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=[args.base_max_lr, args.block_max_lr],
                total_steps=remaining_epochs * updates_per_epoch,
                pct_start=0.05,
                anneal_strategy="cos",
                div_factor=10.0,
                final_div_factor=1000.0,
            )
            run_dir = ROOT / "log" / "optsnd" / (
                f"PTv3m1-RPE128-XYZNormal-Official100-Loop{args.loop}-"
                f"{weighting}-SafeResumeE{int(checkpoint['epoch']):03d}-{timestamp}"
            )
        else:
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            run_dir = resume_path.parent.parent
    elif args.run_dir:
        run_dir = Path(args.run_dir).resolve()
    else:
        run_dir = ROOT / "log" / "optsnd" / run_name

    checkpoint_dir = run_dir / "checkpoint"
    history_path = run_dir / "training_metrics.csv"
    run_dir.mkdir(parents=True, exist_ok=True)
    configuration = {
        "model": "Official Point Transformer V3 Mode1 RPE (PT-v3m1)",
        "parameters": parameter_count(model),
        "input": "centered XYZ + source normal XYZ",
        "classes": list(CLASS_NAMES),
        "class_weight": CLASS_WEIGHTS.tolist() if args.use_class_weight else None,
        "label_smoothing": 0.0,
        "objective": "weighted CrossEntropy + unweighted multiclass Lovasz",
        "optimizer": (
            f"AdamW(base_lr={args.base_max_lr}, block_lr={args.block_max_lr}, "
            "weight_decay=0.05)"
        ),
        "scheduler": (
            f"OneCycleLR(max_lr=[{args.base_max_lr},{args.block_max_lr}], pct_start=0.05, "
            f"safe_resume={args.safe_resume})"
        ),
        "epochs": args.epochs,
        "loop": args.loop,
        "voxel_size_mm": VOXEL_SIZE,
        "train_sample_rate": TRAIN_SAMPLE_RATE,
        "point_max": POINT_MAX,
        "physical_batch": args.batch_size,
        "gradient_accumulation": args.accum_steps,
        "effective_batch": args.batch_size * args.accum_steps,
        "workers": args.workers,
        "amp_bf16": use_amp,
        "gradient_clip_norm": GRAD_CLIP_NORM,
        "safe_resume": bool(args.safe_resume),
        "freeze_bn_stats": bool(args.freeze_bn_stats),
        "attention": {
            "flash": False,
            "rpe": True,
            "patch_size": 128,
            "upcast_attention": True,
            "upcast_softmax": True,
        },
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
        f"[OPTSND] Model: PT-v3m1 official RPE128 | parameters: {parameter_count(model):,}"
    )
    print("[OPTSND] Input: metric XYZ coordinates; features=centered XYZ + source normals")
    print(f"[OPTSND] Precision: {'BF16 AMP' if use_amp else 'FP32'}")
    print(
        f"[OPTSND] Stability: max_lr=[{args.base_max_lr},{args.block_max_lr}], "
        f"gradient_clip_norm={GRAD_CLIP_NORM}, safe_resume={args.safe_resume}, "
        f"freeze_bn_stats={args.freeze_bn_stats}"
    )
    print(
        "[OPTSND] Attention: serialized z/z-trans/hilbert/hilbert-trans | "
        "RPE=True Flash=False patch=128"
    )
    print(
        f"[OPTSND] Batch: physical={args.batch_size} accumulation={args.accum_steps} "
        f"effective={args.batch_size * args.accum_steps}"
    )
    print(
        f"[OPTSND] Loss: class_weight="
        f"{CLASS_WEIGHTS.tolist() if args.use_class_weight else None}, "
        "CE + Lovasz, label_smoothing=0.0"
    )
    print(
        f"[OPTSND] Split: train={len(train_dataset.paths)}, val={len(val_paths)}, "
        "fixed test=163 (not run during training)"
    )
    print(
        f"[OPTSND] Train samples/epoch: {len(train_dataset.paths)} x loop {args.loop} "
        f"= {len(train_dataset):,}; optimizer updates~"
        f"{int(np.ceil(len(train_loader) / args.accum_steps))}"
    )

    if start_epoch > args.epochs:
        print(
            f"[OPTSND] Checkpoint already reached epoch {start_epoch - 1}; "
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
            scheduler,
            scaler,
            device,
            epoch,
            args.epochs,
            args.accum_steps,
            use_amp,
            args.memory_report_interval,
            args.freeze_bn_stats,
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
        epoch_seconds = time.perf_counter() - epoch_started
        average_epoch = (time.perf_counter() - total_started) / (epoch - start_epoch + 1)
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
            model, optimizer, scheduler, scaler, epoch, best, args
        )
        atomic_torch_save(payload, checkpoint_dir / "latest.pth")
        selections = (
            ("val_miou", "miou", "best_val_miou.pth"),
            ("val_defect_miou", "defect_miou", "best_val_defect_miou.pth"),
            ("val_pit_stain_miou", "pit_stain_miou", "best_val_pit_stain_miou.pth"),
            ("val_map", "map", "best_val_map.pth"),
        )
        for best_name, metric_name, filename in selections:
            value = val_metrics[metric_name]
            if np.isfinite(value) and value > best[best_name]:
                best[best_name] = float(value)
                payload["best"] = dict(best)
                atomic_torch_save(payload, checkpoint_dir / filename)
                print(f"[OPTSND] Saved {filename}: {value:.4f}")
        if epoch % 10 == 0:
            payload["best"] = dict(best)
            atomic_torch_save(payload, checkpoint_dir / f"epoch_{epoch:04d}.pth")
        payload["best"] = dict(best)
        atomic_torch_save(payload, checkpoint_dir / "latest.pth")


if __name__ == "__main__":
    main()
