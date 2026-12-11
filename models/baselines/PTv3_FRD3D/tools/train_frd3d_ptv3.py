from __future__ import annotations

import argparse
import gc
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

from ptv3_frd3d.constants import (  # noqa: E402
    CLASS_NAMES,
    CLASS_WEIGHTS,
    EPOCHS,
    SEED,
    TRAIN_LOOP,
    TRAIN_POINT_MAX,
    VAL_INTERVAL,
    VOXEL_SIZE_MM,
)
from ptv3_frd3d.data import FRD3DPTv3TrainDataset, collate_clouds  # noqa: E402
from ptv3_frd3d.evaluation import evaluate_complete_split, print_metrics  # noqa: E402
from ptv3_frd3d.metrics import MetricAccumulator  # noqa: E402
from ptv3_frd3d.model import build_ptv3, parameter_count  # noqa: E402
from ptv3_frd3d.reporting import append_history, format_duration, save_training_curves  # noqa: E402


GRAD_CLIP_NORM = 1.0
DEFAULT_MAX_NONFINITE_SKIPS = 5
DEFAULT_MAX_NONFINITE_SKIP_RATE = 0.02
DEFAULT_RESUME_LR_SCALE = 0.2
DEFAULT_NONFINITE_RETRIES = 2
# These ceilings are deliberately generous for the metric-coordinate FRD3D
# run (healthy historical checkpoints reached ~1.8e10 in a deep BN variance),
# while still catching a genuine runaway long before float32 overflow.
MAX_RUNNING_MEAN_ABS = 1.0e8
MAX_RUNNING_VAR = 1.0e12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "frd3d_ptv3m1_rpe128.json"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accum-steps", type=int, default=3)
    parser.add_argument("--loop", type=int, default=TRAIN_LOOP)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--val-interval", type=int, default=VAL_INTERVAL)
    parser.add_argument("--val-batch-size", type=int, default=8)
    parser.add_argument("--resume", default="")
    parser.add_argument("--run-dir", default="")
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--cache-cleanup-interval", type=int, default=5)
    parser.add_argument("--cache-cleanup-threshold", type=float, default=0.75)
    parser.add_argument("--val-cache-cleanup-interval", type=int, default=5)
    parser.add_argument("--val-cache-cleanup-threshold", type=float, default=0.75)
    parser.add_argument("--disable-amp", action="store_true")
    parser.add_argument("--skip-validation", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--max-nonfinite-skips", type=int, default=DEFAULT_MAX_NONFINITE_SKIPS)
    parser.add_argument("--max-nonfinite-skip-rate", type=float, default=DEFAULT_MAX_NONFINITE_SKIP_RATE)
    parser.add_argument("--resume-lr-scale", type=float, default=DEFAULT_RESUME_LR_SCALE)
    parser.add_argument(
        "--scheduler",
        choices=("onecycle", "multistep"),
        default="onecycle",
        help="LR schedule: OneCycle steps per optimizer update; MultiStep steps per epoch.",
    )
    parser.add_argument(
        "--nonfinite-retries", type=int, default=DEFAULT_NONFINITE_RETRIES
    )
    parser.add_argument(
        "--reset-norm-stats",
        action="store_true",
        help="Reset BatchNorm running statistics after loading a model checkpoint.",
    )
    parser.add_argument(
        "--freeze-bn",
        action="store_true",
        help="Freeze BatchNorm running statistics during training (affine weights remain trainable).",
    )
    parser.add_argument(
        "--reset-optimizer",
        action="store_true",
        help="Keep resumed model weights but reinitialize optimizer and scheduler state.",
    )
    parser.add_argument(
        "--preserve-resume-epoch",
        action="store_true",
        help="When changing scheduler, keep training from checkpoint epoch + 1 instead of restarting at epoch 1.",
    )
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


def scale_optimizer_scheduler_lr(optimizer, scheduler, scale: float) -> tuple[list[float], list[float]]:
    before = [float(group["lr"]) for group in optimizer.param_groups]
    for group in optimizer.param_groups:
        for key in ("lr", "initial_lr", "max_lr", "min_lr"):
            if key in group:
                group[key] *= scale
    if hasattr(scheduler, "_last_lr"):
        scheduler._last_lr = [float(value) * scale for value in scheduler._last_lr]
    after = [float(group["lr"]) for group in optimizer.param_groups]
    return before, after


def snapshot_norm_buffers(model) -> dict[str, torch.Tensor]:
    """Copy BatchNorm running buffers so a failed forward can be rolled back."""
    suffixes = ("running_mean", "running_var", "num_batches_tracked")
    return {
        name: buffer.detach().clone()
        for name, buffer in model.named_buffers()
        if name.endswith(suffixes)
    }


@torch.no_grad()
def restore_norm_buffers(model, snapshot: dict[str, torch.Tensor]) -> None:
    buffers = dict(model.named_buffers())
    for name, value in snapshot.items():
        if name in buffers:
            buffers[name].copy_(value)


@torch.no_grad()
def reset_norm_buffers(model) -> None:
    """Reset BatchNorm state when reusing a checkpoint with polluted statistics."""
    count = 0
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.running_mean.zero_()
            module.running_var.fill_(1.0)
            module.num_batches_tracked.zero_()
            count += 1
    if count:
        print(f"[FRD3D] Reset BatchNorm running statistics in {count} modules")


def freeze_norm_stats(model) -> None:
    """Keep BatchNorm affine parameters trainable but stop running-stat drift."""
    count = 0
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()
            count += 1
    if count:
        print(f"[FRD3D] Frozen BatchNorm running statistics in {count} modules")


@torch.no_grad()
def norm_buffers_are_safe(model) -> bool:
    for name, buffer in model.named_buffers():
        if name.endswith("running_mean"):
            if not torch.isfinite(buffer).all() or buffer.abs().max() > MAX_RUNNING_MEAN_ABS:
                return False
        elif name.endswith("running_var"):
            if (
                not torch.isfinite(buffer).all()
                or buffer.min() < 0
                or buffer.max() > MAX_RUNNING_VAR
            ):
                return False
    return True


@torch.no_grad()
def finite_model_parameters(model) -> bool:
    return all(torch.isfinite(parameter).all() for parameter in model.parameters())


@torch.no_grad()
def finite_optimizer_state(optimizer) -> bool:
    for state in optimizer.state.values():
        for value in state.values():
            if torch.is_tensor(value) and value.is_floating_point() and not torch.isfinite(value).all():
                return False
    return True


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scheduler,
    device,
    epoch: int,
    epochs: int,
    accum_steps: int,
    use_amp: bool,
    cleanup_interval: int,
    cleanup_threshold: float,
    max_nonfinite_skips: int,
    max_nonfinite_skip_rate: float,
    nonfinite_retries: int,
    scheduler_step_per_update: bool,
    freeze_bn: bool,
) -> tuple[float, float, float, float, int, float, int]:
    model.train()
    if freeze_bn:
        freeze_norm_stats(model)
    accumulator = MetricAccumulator(CLASS_NAMES)
    optimizer.zero_grad(set_to_none=True)
    loss_sum = 0.0
    batches = 0
    updates = 0
    nonfinite_skips = 0
    valid_in_group = 0
    group_norm_snapshot: dict[str, torch.Tensor] = {}
    allowed_nonfinite_skips = max(
        max_nonfinite_skips, int(math.ceil(len(loader) * max_nonfinite_skip_rate))
    )
    data_wait = 0.0
    compute_seconds = 0.0
    last_finished = time.perf_counter()
    progress = tqdm(loader, desc=f"Train Epoch [{epoch}/{epochs}]", dynamic_ncols=True)

    def discard_group(batch_index: int, sample_ids, reason: str) -> None:
        nonlocal nonfinite_skips, valid_in_group, group_norm_snapshot
        nonfinite_skips += 1
        optimizer.zero_grad(set_to_none=True)
        valid_in_group = 0
        if group_norm_snapshot:
            restore_norm_buffers(model, group_norm_snapshot)
        print(
            f"[FRD3D] WARNING: discarded batch/group {batch_index} because of {reason}; "
            f"samples={sample_ids}; epoch_skips={nonfinite_skips}/{allowed_nonfinite_skips}"
        )
        if nonfinite_skips > allowed_nonfinite_skips:
            raise FloatingPointError(
                f"Exceeded non-finite skip limit at batch {batch_index}; samples={sample_ids}"
            )

    for batch_index, batch in enumerate(progress, start=1):
        data_wait += time.perf_counter() - last_finished
        started = time.perf_counter()
        if (batch_index - 1) % accum_steps == 0:
            group_size = min(accum_steps, len(loader) - batch_index + 1)
            valid_in_group = 0
            group_norm_snapshot = snapshot_norm_buffers(model)
        data = {
            "coord": batch["coord"].to(device, non_blocking=True),
            "grid_coord": batch["grid_coord"].to(device, non_blocking=True),
            "feat": batch["feat"].to(device, non_blocking=True),
            "offset": batch["offset"].to(device, non_blocking=True),
        }
        target = batch["label"].to(device, non_blocking=True)
        sample_ids = batch.get("sample_id", [])
        if not torch.isfinite(data["coord"]).all() or not torch.isfinite(data["feat"]).all():
            discard_group(batch_index, sample_ids, "non-finite input")
            del data, target
            torch.cuda.empty_cache()
            last_finished = time.perf_counter()
            continue

        logits = None
        loss = None
        failure_kind = "unknown"
        for attempt in range(1, nonfinite_retries + 2):
            attempt_norm_snapshot = snapshot_norm_buffers(model)
            with torch.autocast(
                device_type="cuda", dtype=torch.bfloat16, enabled=use_amp
            ):
                candidate_logits = model(data)
            if torch.isfinite(candidate_logits).all():
                with torch.autocast(device_type="cuda", enabled=False):
                    candidate_loss = criterion(candidate_logits.float(), target)
                if torch.isfinite(candidate_loss):
                    logits = candidate_logits
                    loss = candidate_loss
                    break
                failure_kind = "non-finite loss"
                del candidate_logits, candidate_loss
            else:
                failure_kind = "non-finite logits"
                del candidate_logits
            restore_norm_buffers(model, attempt_norm_snapshot)
            if attempt <= nonfinite_retries:
                torch.cuda.empty_cache()

        if logits is None or loss is None:
            discard_group(batch_index, sample_ids, f"{failure_kind} after {nonfinite_retries + 1} attempts")
            del data, target
            torch.cuda.empty_cache()
            last_finished = time.perf_counter()
            continue

        (loss / float(group_size)).backward()
        valid_in_group += 1
        should_step = batch_index % accum_steps == 0 or batch_index == len(loader)
        if should_step:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            if not torch.isfinite(grad_norm):
                discard_group(batch_index, sample_ids, "non-finite gradient")
            elif not norm_buffers_are_safe(model):
                discard_group(batch_index, sample_ids, "unsafe normalization statistics")
            elif valid_in_group > 0:
                optimizer.step()
                if not finite_model_parameters(model) or not finite_optimizer_state(optimizer):
                    raise FloatingPointError(
                        "optimizer.step produced non-finite model parameters or optimizer state "
                        f"at batch {batch_index}; samples={sample_ids}"
                    )
                if scheduler_step_per_update:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                updates += 1
                valid_in_group = 0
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
                gc.collect()
        last_finished = time.perf_counter()
    metrics = accumulator.compute()
    peak = torch.cuda.max_memory_allocated(device) / 2**30
    return loss_sum / max(batches, 1), metrics["miou"], data_wait, compute_seconds, updates, peak, nonfinite_skips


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
    if not 0.0 < args.resume_lr_scale <= 1.0:
        raise ValueError("resume-lr-scale must be in (0, 1]")
    if args.max_nonfinite_skip_rate < 0.0 or args.max_nonfinite_skips < 0:
        raise ValueError("non-finite skip limits must be non-negative")
    if args.nonfinite_retries < 0:
        raise ValueError("nonfinite-retries must be non-negative")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for PT-v3m1 RPE128")
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    seed_everything(int(cfg["seed"]))
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    use_amp = not args.disable_amp
    train_dataset = FRD3DPTv3TrainDataset(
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
    model = build_ptv3(num_classes=len(CLASS_NAMES), in_channels=4).to(device)
    weight = torch.as_tensor(CLASS_WEIGHTS, dtype=torch.float32, device=device) if args.use_class_weight else None
    criterion = nn.CrossEntropyLoss(weight=weight)
    regular, blocks = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (blocks if "block" in name else regular).append(parameter)
    optimizer = torch.optim.AdamW(
        [
            {"params": regular, "lr": float(cfg["learning_rate"])},
            {"params": blocks, "lr": float(cfg["block_learning_rate"])},
        ],
        weight_decay=float(cfg["weight_decay"]),
    )
    updates_per_epoch = math.ceil(len(train_loader) / args.accum_steps)
    if args.scheduler == "onecycle":
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=[float(cfg["learning_rate"]), float(cfg["block_learning_rate"])],
            total_steps=args.epochs * updates_per_epoch,
            pct_start=0.05,
            anneal_strategy="cos",
            div_factor=10.0,
            final_div_factor=1000.0,
        )
        scheduler_step_per_update = True
        scheduler_description = (
            f"OneCycleLR(max_lr=[{float(cfg['learning_rate']):g},"
            f"{float(cfg['block_learning_rate']):g}], pct_start=0.05, "
            f"total_steps={args.epochs * updates_per_epoch})"
        )
    else:
        milestones = [max(1, int(args.epochs * 0.6)), max(1, int(args.epochs * 0.8))]
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=milestones, gamma=0.1
        )
        scheduler_step_per_update = False
        scheduler_description = (
            f"MultiStepLR(milestones={milestones}, gamma=0.1, step=epoch)"
        )

    weighting = "Weighted" if args.use_class_weight else "Unweighted"
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = (
        f"PTv3m1-RPE128-FRD3D-Voxel001-Loop{args.loop}-P100K-"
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
        if args.reset_norm_stats:
            reset_norm_buffers(model)
        checkpoint_scheduler = str(
            checkpoint.get("configuration", {}).get("scheduler_description", "")
            or checkpoint.get("configuration", {}).get("scheduler", "")
        )
        scheduler_matches = (
            (args.scheduler == "onecycle" and "OneCycleLR" in checkpoint_scheduler)
            or (args.scheduler == "multistep" and "MultiStepLR" in checkpoint_scheduler)
        )
        if scheduler_matches and not args.reset_optimizer:
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
        elif scheduler_matches:
            print(
                "[FRD3D] Resume: keeping model weights but resetting optimizer/scheduler state"
            )
        else:
            # A schedule stepped per optimizer update is not interchangeable
            # with an epoch-stepped schedule. Keep the finite learned weights,
            # but use the freshly constructed optimizer/schedule instead of
            # silently inheriting an inconsistent scheduler state.
            print(
                "[FRD3D] Scheduler transition: checkpoint uses "
                f"{checkpoint_scheduler or 'unknown'}, requested {args.scheduler}; "
                "keeping model weights and resetting optimizer/schedule"
            )
            if args.preserve_resume_epoch:
                start_epoch = int(checkpoint["epoch"]) + 1
            else:
                start_epoch = 1
        if args.resume_lr_scale < 1.0:
            before_lrs, after_lrs = scale_optimizer_scheduler_lr(optimizer, scheduler, args.resume_lr_scale)
            print(
                "[FRD3D] Resume stability LR scale: "
                f"scale={args.resume_lr_scale:.3f}, lr={before_lrs} -> {after_lrs}"
            )
        if scheduler_matches:
            start_epoch = int(checkpoint["epoch"]) + 1
        best.update(checkpoint.get("best", {}))
        run_dir = Path(args.run_dir).resolve() if args.run_dir else resume.parent.parent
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
        "val_batch_size": args.val_batch_size,
        "val_cache_cleanup_interval": args.val_cache_cleanup_interval,
        "val_cache_cleanup_threshold": args.val_cache_cleanup_threshold,
        "precision": "BF16 AMP + FP32 loss" if use_amp else "FP32",
        "class_weights": CLASS_WEIGHTS.tolist() if args.use_class_weight else None,
        "gradient_clip_norm": GRAD_CLIP_NORM,
        "max_nonfinite_skips": args.max_nonfinite_skips,
        "max_nonfinite_skip_rate": args.max_nonfinite_skip_rate,
        "resume_lr_scale": args.resume_lr_scale,
        "scheduler_mode": args.scheduler,
        "scheduler_description": scheduler_description,
        "scheduler_step_per_update": scheduler_step_per_update,
        "nonfinite_retries": args.nonfinite_retries,
        "max_running_mean_abs": MAX_RUNNING_MEAN_ABS,
        "max_running_var": MAX_RUNNING_VAR,
        "reset_norm_stats": args.reset_norm_stats,
        "freeze_bn": args.freeze_bn,
        "reset_optimizer": args.reset_optimizer,
        "preserve_resume_epoch": args.preserve_resume_epoch,
    }
    (run_dir / "resolved_config.json").write_text(json.dumps(resolved, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[FRD3D] Run: {run_dir}")
    print(f"[FRD3D] Model: official PT-v3m1 RPE128 topology | parameters={parameter_count(model):,}")
    print("[FRD3D] Input: metric XYZ coordinates; feature=[centered XYZ, P1/P99 luminance] (4 channels)")
    print(f"[FRD3D] Voxel={VOXEL_SIZE_MM:.2f} mm | continuous crop={TRAIN_POINT_MAX:,} | loop={args.loop}")
    print("[FRD3D] Crop centres: 50% defect-centred / 50% ordinary random centre when defects exist")
    print(f"[FRD3D] Batch: physical={args.batch_size} accumulation={args.accum_steps} effective={args.batch_size * args.accum_steps}")
    print(f"[FRD3D] Train: {train_dataset.cloud_count} x loop {args.loop} = {len(train_dataset):,} crops/epoch | optimizer updates={math.ceil(len(train_loader) / args.accum_steps)}")
    print(f"[FRD3D] Val: every {args.val_interval} epoch on all 151 complete raw clouds; fixed Test-152 not run during training")
    print(f"[FRD3D] Attention: serialized PTv3 RPE=True Flash=False patch=128")
    print(f"[FRD3D] Loss: weighted Cross Entropy | class_weight={CLASS_WEIGHTS.tolist() if args.use_class_weight else None}")
    print(
        f"[FRD3D] Stability: grad_clip={GRAD_CLIP_NORM:g}, "
        f"max_nonfinite_skips={args.max_nonfinite_skips}, "
        f"max_nonfinite_skip_rate={args.max_nonfinite_skip_rate:.3g}, "
        f"resume_lr_scale={args.resume_lr_scale:g}, "
        f"nonfinite_retries={args.nonfinite_retries}"
    )
    print(
        f"[FRD3D] BatchNorm: freeze_running_stats={args.freeze_bn} | "
        f"reset_optimizer={args.reset_optimizer}"
    )
    print(
        f"[FRD3D] Scheduler: {scheduler_description} | "
        f"step_per_update={scheduler_step_per_update}"
    )
    print(f"[FRD3D] CUDA guard: inspect every {args.cache_cleanup_interval} optimizer updates, cleanup at >= {args.cache_cleanup_threshold:.0%} reserved")
    print(
        f"[FRD3D] Val CUDA guard: inspect every {args.val_cache_cleanup_interval} Val batches, "
        f"cleanup at >= {args.val_cache_cleanup_threshold:.0%} reserved; "
        "force cleanup after each complete cloud"
    )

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
        loss, train_miou, data_wait, gpu_compute, updates, peak_gib, nonfinite_skips = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scheduler,
            device,
            epoch,
            args.epochs,
            args.accum_steps,
            use_amp,
            args.cache_cleanup_interval,
            args.cache_cleanup_threshold,
            args.max_nonfinite_skips,
            args.max_nonfinite_skip_rate,
            args.nonfinite_retries,
            scheduler_step_per_update,
            args.freeze_bn,
        )
        train_seconds = time.perf_counter() - train_started
        val_metrics = None
        val_seconds = 0.0
        if not args.skip_validation and (epoch % args.val_interval == 0 or epoch == args.epochs):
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
                cache_cleanup_interval=args.val_cache_cleanup_interval,
                cache_cleanup_threshold=args.val_cache_cleanup_threshold,
                cleanup_after_cloud=True,
            )
            val_seconds = time.perf_counter() - val_started
            print_metrics(f"[FRD3D] Val Epoch {epoch:03d}", val_metrics)
        if not scheduler_step_per_update:
            scheduler.step()
        epoch_seconds = time.perf_counter() - epoch_started
        average_epoch = (time.perf_counter() - total_started) / (epoch - start_epoch + 1)
        eta = average_epoch * (args.epochs - epoch)
        print(
            f"[FRD3D] Epoch {epoch:03d} loss {loss:.4f} train_mIoU {train_miou:.2f} "
            f"lr {lr:.6g} updates {updates} peak {peak_gib:.2f} GiB "
            f"skips {nonfinite_skips} data_wait {format_duration(data_wait)} "
            f"gpu_compute {format_duration(gpu_compute)}"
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
            "nonfinite_skips": nonfinite_skips,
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
