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
import torch.nn.functional as F
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from openpoints.dataset import build_dataloader_from_cfg, get_features_by_keys
from openpoints.models import build_model_from_cfg
from openpoints.utils import EasyConfig
from frd3d_eval_core import evaluate_paths, print_metrics


def parse_args():
    parser = argparse.ArgumentParser(description="PointNeXt-S training on fixed FRD3D")
    parser.add_argument("--cfg", default=str(PROJECT_ROOT / "cfgs" / "frd3d" / "pointnext-s.yaml"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--loop", type=int, default=None)
    parser.add_argument("--accum-steps", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--class-weight-mode", choices=["mild", "none"], default=None)
    parser.add_argument("--sampling-mode", choices=["hybrid50", "official_random"], default=None)
    parser.add_argument("--val-limit", type=int, default=None, help="Smoke-test only; normal training leaves this unset")
    return parser.parse_args()


def seed_everything(seed: int, deterministic: bool):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def format_hms(seconds: float) -> str:
    seconds = max(int(round(seconds)), 0)
    return f"{seconds // 3600:02d}:{(seconds % 3600) // 60:02d}:{seconds % 60:02d}"


def confusion_metrics(hist: np.ndarray):
    tp = np.diag(hist).astype(np.float64)
    actual = hist.sum(axis=1).astype(np.float64)
    predicted = hist.sum(axis=0).astype(np.float64)
    union = actual + predicted - tp
    iou = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0) * 100.0
    return float(np.mean(iou)), float(tp.sum() / max(hist.sum(), 1) * 100.0), iou


def load_class_weights(cfg, device, mode: str):
    if mode == "none":
        return None
    payload = json.loads((Path(cfg.dataset.common.metadata_root) / "class_weights.json").read_text(encoding="utf-8"))
    values = [payload["weights"][name] for name in cfg.class_names]
    return torch.tensor(values, dtype=torch.float32, device=device)


def save_checkpoint(path: Path, model, optimizer, scheduler, epoch: int, state: dict, config_snapshot: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "state": state,
        # Keep only the plain configuration captured before DataLoader
        # construction. OpenPoints injects a runtime Compose transform into
        # cfg.dataset.*, which is neither JSON data nor needed for resuming.
        "cfg": config_snapshot,
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all(),
        },
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def restore_checkpoint(path: Path, model, optimizer, scheduler):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    scheduler.load_state_dict(payload["scheduler"])
    rng = payload.get("rng")
    if rng:
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        torch.cuda.set_rng_state_all(rng["cuda"])
    return int(payload["epoch"]), dict(payload.get("state", {}))


def train_one_epoch(model, loader, optimizer, weights, cfg, device, epoch: int):
    model.train()
    hist = np.zeros((cfg.num_classes, cfg.num_classes), dtype=np.int64)
    loss_sum = 0.0
    point_sum = 0
    accumulation_steps = int(cfg.accumulation_steps)
    if accumulation_steps < 1:
        raise ValueError(f"accumulation_steps must be >= 1, got {accumulation_steps}")
    # Only complete accumulation groups are used. For the default setup this
    # consumes 10,600 samples and performs 1,325 optimizer updates, exactly as
    # physical batch 8 with drop_last=True did.
    usable_microbatches = (len(loader) // accumulation_steps) * accumulation_steps
    if usable_microbatches == 0:
        raise RuntimeError("Not enough microbatches for one optimizer update")
    progress = tqdm(
        total=usable_microbatches,
        desc=f"Train Epoch [{epoch}/{cfg.epochs}]",
        dynamic_ncols=True,
    )
    optimizer.zero_grad(set_to_none=True)
    data_wait_seconds = 0.0
    gpu_events = []
    iterator = iter(loader)
    for batch_index in range(usable_microbatches):
        wait_start = time.perf_counter()
        data = next(iterator)
        data_wait_seconds += time.perf_counter() - wait_start
        gpu_start = torch.cuda.Event(enable_timing=True)
        gpu_end = torch.cuda.Event(enable_timing=True)
        gpu_start.record()
        pos = data["pos"].to(device, non_blocking=True)
        target = data["y"].long().to(device, non_blocking=True)
        feature_data = {"pos": pos, "x": data["x"].to(device, non_blocking=True)}
        feature_data["x"] = get_features_by_keys(feature_data, cfg.feature_keys)
        logits = model(feature_data)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite model logits")
        raw_loss = F.cross_entropy(
            logits,
            target,
            weight=weights,
            label_smoothing=float(cfg.label_smoothing),
        )
        if not torch.isfinite(raw_loss):
            raise FloatingPointError("Non-finite training loss")
        (raw_loss / accumulation_steps).backward()
        if (batch_index + 1) % accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.grad_norm_clip))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            pred = logits.argmax(dim=1)
            encoded = target.reshape(-1) * cfg.num_classes + pred.reshape(-1)
            hist += torch.bincount(encoded, minlength=cfg.num_classes ** 2).reshape(cfg.num_classes, cfg.num_classes).cpu().numpy()
        gpu_end.record()
        gpu_events.append((gpu_start, gpu_end))
        batch_points = int(target.numel())
        loss_sum += float(raw_loss.item()) * batch_points
        point_sum += batch_points
        progress.update(1)
        progress.set_postfix(
            loss=f"{loss_sum / max(point_sum, 1):.4f}",
            updates=(batch_index + 1) // accumulation_steps,
        )
    progress.close()
    torch.cuda.synchronize(device)
    gpu_compute_seconds = sum(start.elapsed_time(end) for start, end in gpu_events) / 1000.0
    miou, oa, iou = confusion_metrics(hist)
    return (
        loss_sum / max(point_sum, 1), miou, oa, iou,
        data_wait_seconds, gpu_compute_seconds,
    )


def main():
    args = parse_args()
    cfg = EasyConfig()
    cfg.load(args.cfg, recursive=False)
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.workers is not None:
        cfg.dataloader.num_workers = args.workers
    if args.loop is not None:
        cfg.dataset.train.loop = args.loop
    if args.accum_steps is not None:
        cfg.accumulation_steps = args.accum_steps
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.class_weight_mode is not None:
        cfg.class_weight_mode = args.class_weight_mode
    if args.sampling_mode is not None:
        cfg.dataset.train.sampling_mode = args.sampling_mode
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for PointNeXt training")
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    seed_everything(int(cfg.seed), bool(cfg.deterministic))

    model = build_model_from_cfg(cfg.model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.lr), weight_decay=float(cfg.weight_decay))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(cfg.epochs), eta_min=float(cfg.min_lr)
    )
    weights = load_class_weights(cfg, device, cfg.class_weight_mode)
    # Capture this before build_dataloader_from_cfg mutates split configs by
    # attaching runtime transform objects.
    config_snapshot = cfg.dict()
    train_loader = build_dataloader_from_cfg(
        cfg.batch_size, cfg.dataset, cfg.dataloader, cfg.datatransforms,
        split="train", distributed=False,
    )
    val_loader = build_dataloader_from_cfg(
        cfg.val_batch_size, cfg.dataset, cfg.dataloader, cfg.datatransforms,
        split="val", distributed=False,
    )
    val_dataset = val_loader.dataset

    run_name = (
        f"PointNeXt-S-Voxel001-Cached-B{cfg.batch_size}A{cfg.accumulation_steps}-"
        f"Hybrid50-Weighted-{datetime.now():%Y%m%d-%H%M%S}"
    )
    run_dir = Path(cfg.root_dir) / run_name
    state = {
        "best_val_miou": -1.0,
        "best_val_defect_miou": -1.0,
        "best_val_map": -1.0,
        "best_epochs": {},
        "tracked_seconds": 0.0,
        "tracked_epochs": 0,
    }
    start_epoch = 1
    if args.resume:
        checkpoint = Path(args.resume)
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        run_dir = checkpoint.parent.parent
        completed, restored = restore_checkpoint(checkpoint, model, optimizer, scheduler)
        state.update(restored)
        start_epoch = completed + 1
        print(f"[FRD3D] Resumed exact state from epoch {completed}: {checkpoint}")
    checkpoint_dir = run_dir / "checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "resolved_config.json").write_text(
        json.dumps(config_snapshot, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    params = sum(parameter.numel() for parameter in model.parameters())
    total_microbatches = len(train_loader)
    usable_microbatches = (
        total_microbatches // int(cfg.accumulation_steps)
    ) * int(cfg.accumulation_steps)
    optimizer_updates = usable_microbatches // int(cfg.accumulation_steps)
    effective_samples = usable_microbatches * int(cfg.batch_size)
    print(f"[FRD3D] Run: {run_dir}")
    print(f"[FRD3D] Model: official PointNeXt-S | parameters={params:,}")
    print("[FRD3D] Input: metric XYZ coordinates; feature=training-P1/P99 normalized luminance (1 channel)")
    print(
        f"[FRD3D] Train source: deterministic 0.01 mm pre-voxel cache="
        f"{getattr(train_loader.dataset, 'using_train_cache', False)}; "
        "crop centre and augmentations remain stochastic each epoch"
    )
    print(f"[FRD3D] Voxel=0.01 mm | train crop={cfg.dataset.train.voxel_max:,} points | loop={cfg.dataset.train.loop}")
    print(f"[FRD3D] Split: train=707, val=151, fixed test=152 (test is not run during training)")
    print(
        f"[FRD3D] Train samples/epoch={effective_samples:,} | "
        f"microbatches/epoch={usable_microbatches:,} | "
        f"optimizer updates/epoch={optimizer_updates:,}"
    )
    print(
        f"[FRD3D] Batch: physical={cfg.batch_size} "
        f"accumulation={cfg.accumulation_steps} "
        f"effective={int(cfg.batch_size) * int(cfg.accumulation_steps)} | "
        f"FP32 workers={cfg.dataloader.num_workers} "
        f"persistent_workers={bool(cfg.dataloader.get('persistent_workers', False))} "
        f"class_weight={cfg.class_weight_mode}"
    )
    print(f"[FRD3D] Val every epoch on all {len(val_dataset.data_paths)} complete raw point clouds")

    total_remaining_epochs = max(int(cfg.epochs) - start_epoch + 1, 0)
    for epoch in range(start_epoch, int(cfg.epochs) + 1):
        epoch_start = time.perf_counter()
        train_start = time.perf_counter()
        loss, train_miou, train_oa, train_iou, data_wait_seconds, gpu_compute_seconds = train_one_epoch(
            model, train_loader, optimizer, weights, cfg, device, epoch
        )
        train_seconds = time.perf_counter() - train_start
        val_seconds = 0.0
        result = None
        if epoch % int(cfg.val_freq) == 0:
            val_start = time.perf_counter()
            paths = val_dataset.data_paths[: args.val_limit] if args.val_limit else val_dataset.data_paths
            sample_ids = val_dataset.sample_ids[: args.val_limit] if args.val_limit else val_dataset.sample_ids
            result = evaluate_paths(
                model, paths, sample_ids,
                float(cfg.dataset.common.voxel_size), int(cfg.dataset.val.voxel_max),
                float(val_dataset.luminance_p1), float(val_dataset.luminance_p99), device,
            )
            val_seconds = time.perf_counter() - val_start
            print_metrics(f"[FRD3D] Epoch {epoch:03d} Val", result)
        scheduler.step()
        epoch_seconds = time.perf_counter() - epoch_start
        state["tracked_seconds"] = float(state.get("tracked_seconds", 0.0)) + epoch_seconds
        state["tracked_epochs"] = int(state.get("tracked_epochs", 0)) + 1
        average = state["tracked_seconds"] / max(state["tracked_epochs"], 1)
        eta = average * max(int(cfg.epochs) - epoch, 0)
        with np.printoptions(precision=2, suppress=True):
            print(f"[FRD3D] Epoch {epoch:03d} loss {loss:.4f} train_OA {train_oa:.2f} train_mIoU {train_miou:.2f}")
            print(f"[FRD3D] Train IoU per class: {train_iou}")
        print(
            f"[FRD3D] Epoch {epoch}/{cfg.epochs} timing | train {format_hms(train_seconds)} | "
            f"val {format_hms(val_seconds)} | epoch_total {format_hms(epoch_seconds)} | "
            f"avg_epoch {format_hms(average)} | ETA {format_hms(eta)}"
        )
        print(
            f"[FRD3D] Train pipeline | data_wait {format_hms(data_wait_seconds)} "
            f"({data_wait_seconds / max(train_seconds, 1e-9) * 100.0:.1f}%) | "
            f"GPU_step {format_hms(gpu_compute_seconds)} "
            f"({gpu_compute_seconds / max(train_seconds, 1e-9) * 100.0:.1f}%)"
        )
        if result is not None:
            metrics, ranking = result["metrics"], result["ranking"]
            candidates = [
                ("best_val_miou", metrics["miou"], "best_val_miou.pth"),
                ("best_val_defect_miou", metrics["defect_miou"], "best_val_defect_miou.pth"),
                ("best_val_map", ranking["map"], "best_val_map.pth"),
            ]
            for key, value, filename in candidates:
                if value > float(state.get(key, -1.0)):
                    state[key] = float(value)
                    state["best_epochs"][key] = epoch
                    save_checkpoint(checkpoint_dir / filename, model, optimizer, scheduler, epoch, state, config_snapshot)
                    print(f"[FRD3D] Saved {filename}: {value:.4f} at epoch {epoch}")
        save_checkpoint(checkpoint_dir / "latest.pth", model, optimizer, scheduler, epoch, state, config_snapshot)
        if epoch % 10 == 0 or epoch == int(cfg.epochs):
            save_checkpoint(checkpoint_dir / f"epoch_{epoch:04d}.pth", model, optimizer, scheduler, epoch, state, config_snapshot)
        print(f"[FRD3D] Saved checkpoint: {checkpoint_dir / 'latest.pth'}")

    print(f"[FRD3D] Training complete. Best epochs: {state['best_epochs']}")


if __name__ == "__main__":
    main()
