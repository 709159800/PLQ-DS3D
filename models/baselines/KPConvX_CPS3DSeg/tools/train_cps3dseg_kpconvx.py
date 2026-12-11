from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("CUMM_CUDA_ARCH_LIST", "12.0")
os.environ.setdefault("CUMM_DISABLE_JIT", "1")
os.environ.setdefault("SPCONV_DISABLE_JIT", "1")

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "libs"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cps3d_kpconvx.constants import CLASS_WEIGHTS, EXPECTED_HASHES
from cps3d_kpconvx.data import (
    CPS3DTrainDataset,
    build_voxel_cache,
    file_sha256,
    sparse_collate,
)
from cps3d_kpconvx.evaluation import evaluate_split, serializable_metrics
from cps3d_kpconvx.metrics import confusion_metrics
from cps3d_kpconvx.memory import cleanup_cuda_cache
from cps3d_kpconvx.model import CPS3DKPConvX


def parse_args():
    parser = argparse.ArgumentParser("KPConvX-L CPS3D-Seg training")
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "cps3dseg_kpconvx_l_z.yaml"),
    )
    parser.add_argument("--resume", default="")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument(
        "--workers",
        type=int,
        default=-1,
        help="DataLoader workers; -1 uses the YAML value",
    )
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--run-name", default="")
    parser.add_argument(
        "--stop-after-epoch",
        type=int,
        default=0,
        help="Verification-only early stop; the configured schedule remains 100 epochs",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False


def format_duration(seconds: float) -> str:
    seconds = max(0, int(round(float(seconds))))
    days, seconds = divmod(seconds, 24 * 60 * 60)
    hours, seconds = divmod(seconds, 60 * 60)
    minutes, seconds = divmod(seconds, 60)
    if days:
        return f"{days}d {hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def move_batch(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True)
        for key, value in batch.items()
    }


def update_confusion_gpu(
    histogram: torch.Tensor,
    prediction: torch.Tensor,
    target: torch.Tensor,
    num_classes: int = 2,
) -> None:
    valid = (target >= 0) & (target < num_classes)
    indices = target[valid] * num_classes + prediction[valid]
    histogram += torch.bincount(
        indices, minlength=num_classes * num_classes
    )


def restore_timing_state(
    checkpoint: dict | None, csv_path: Path
) -> tuple[float, int]:
    if checkpoint is not None:
        timing = checkpoint.get("timing", {})
        tracked_epochs = int(timing.get("tracked_epochs", 0))
        if tracked_epochs > 0:
            return (
                float(timing.get("tracked_training_seconds", 0.0)),
                tracked_epochs,
            )
    if csv_path.is_file():
        with csv_path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        seconds = [
            float(row["seconds"])
            for row in rows
            if row.get("seconds") not in (None, "")
        ]
        return float(sum(seconds)), len(seconds)
    return 0.0, 0


def save_checkpoint(
    path: Path,
    model,
    optimizer,
    scheduler,
    epoch: int,
    best: dict,
    metrics: dict | None,
    cfg: dict,
    timing: dict,
    include_training_state: bool,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "model": model.state_dict(),
        "best": best,
        "metrics": serializable_metrics(metrics) if metrics else {},
        "config": cfg,
        "timing": timing,
        "input_semantics": {
            "coord": "mean normalized XYZ per occupied 0.0025 voxel",
            "feat": "mean normalized z per occupied voxel",
            "in_channels": 1,
        },
    }
    if include_training_state:
        payload.update(
            {
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "rng_state": {
                    "python": random.getstate(),
                    "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all(),
                },
            }
        )
    torch.save(payload, path)


def load_resume(path: Path, model, optimizer, scheduler) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint)
    model.load_state_dict(
        {key.removeprefix("module."): value for key, value in state.items()},
        strict=True,
    )
    if "optimizer" not in checkpoint or "scheduler" not in checkpoint:
        raise RuntimeError(
            "Exact resume requires latest.pth with optimizer and scheduler state"
        )
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    rng_state = checkpoint.get("rng_state")
    if not rng_state:
        raise RuntimeError("Exact resume requires RNG state in latest.pth")
    random.setstate(rng_state["python"])
    np.random.set_state(rng_state["numpy"])
    torch.set_rng_state(rng_state["torch"])
    torch.cuda.set_rng_state_all(rng_state["cuda"])
    return checkpoint


def append_metrics(path: Path, row: dict) -> None:
    exists = path.is_file()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def plot_curves(csv_path: Path, output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with csv_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        return
    epochs = [int(row["epoch"]) for row in rows]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, [float(row["loss"]) for row in rows])
    axes[0].set_title("Training loss")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(alpha=0.25)
    for key, label in (
        ("train_miou_voxel", "Train voxel mIoU"),
        ("val_miou_raw", "Val raw mIoU"),
        ("val_iou_defect_raw", "Val defect IoU"),
        ("val_f1_defect_raw", "Val defect F1"),
    ):
        axes[1].plot(
            epochs, [float(row[key]) for row in rows], label=label
        )
    axes[1].set_title("CPS3D-Seg metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Percent")
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main():
    args = parse_args()
    config_path = Path(args.config).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data_root = Path(cfg["data_root"])
    for name in ("train.txt", "val.txt", "test.txt"):
        path = data_root / "splits" / name
        actual = file_sha256(path)
        if actual != EXPECTED_HASHES[name]:
            raise RuntimeError(f"Fixed protocol split is missing or changed: {path}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for official KPConvX-L")
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    set_seed(int(cfg["seed"]))
    workers = (
        int(args.workers)
        if args.workers >= 0
        else int(cfg.get("num_workers", 0))
    )
    cache_enabled = bool(cfg.get("cache", {}).get("enabled", True))
    cache_info = None
    if cache_enabled:
        cache_info = build_voxel_cache(
            data_root=data_root,
            voxel_size=float(cfg["voxel_size"]),
        )

    if args.resume:
        resume_path = Path(args.resume).resolve()
        if not resume_path.is_file():
            raise FileNotFoundError(resume_path)
        run_dir = resume_path.parent.parent
    else:
        resume_path = None
        suffix = args.run_name or datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = Path(cfg["output_root"]) / f"KPConvX-L-Z-{suffix}"
    checkpoint_dir = run_dir / "checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, run_dir / config_path.name)
    (run_dir / "resolved_config.json").write_text(
        json.dumps(
            {
                **cfg,
                "resolved_model_name": "KPConvX-L-Z",
                "input_semantics": {
                    "coord": "mean normalized XYZ per occupied voxel",
                    "feat": "mean normalized z",
                    "in_channels": 1,
                },
                "effective_num_workers": workers,
                "voxel_cache": cache_info,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    train_dataset = CPS3DTrainDataset(
        data_root=data_root,
        voxel_size=float(cfg["voxel_size"]),
        seed=int(cfg["seed"]),
        limit=args.train_limit,
        max_points=int(cfg["training_cloud"]["max_voxel_points"]),
        defect_center_probability=float(
            cfg["training_cloud"]["defect_center_probability"]
        ),
        use_voxel_cache=cache_enabled,
    )
    model = CPS3DKPConvX(
        input_channels=int(cfg["in_channels"]),
        num_classes=int(cfg["num_classes"]),
        subsample_size=float(cfg["voxel_size"]),
        neighbor_limits=tuple(cfg["model"]["neighbor_limits"]),
        layer_blocks=tuple(cfg["model"]["layer_blocks"]),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["optimizer"]["lr"]),
        weight_decay=float(cfg["optimizer"]["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(cfg["epochs"]),
        eta_min=float(cfg["scheduler"]["eta_min"]),
    )
    class_weight = torch.tensor(
        CLASS_WEIGHTS, dtype=torch.float32, device=device
    )

    start_epoch = 1
    resume_checkpoint = None
    best = {"val_miou": float("-inf"), "val_iou_defect": float("-inf")}
    if resume_path is not None:
        resume_checkpoint = load_resume(
            resume_path, model, optimizer, scheduler
        )
        saved_cfg = resume_checkpoint.get("config", {})
        for key in ("epochs", "voxel_size", "num_classes", "in_channels"):
            if saved_cfg.get(key) != cfg.get(key):
                raise RuntimeError(
                    f"Resume config mismatch for {key}: "
                    f"{saved_cfg.get(key)} != {cfg.get(key)}"
                )
        start_epoch = int(resume_checkpoint["epoch"]) + 1
        best.update(resume_checkpoint.get("best", {}))

    parameter_count = sum(p.numel() for p in model.parameters())
    val_count = args.val_limit if args.val_limit > 0 else 195
    print(f"[CPS3D] Run: {run_dir}")
    print(
        f"[CPS3D] Model: KPConvX-L-Z | parameters: {parameter_count:,}"
    )
    print(
        "[CPS3D] Input: mean normalized XYZ per 0.0025 voxel; "
        "mean normalized z feature (1 channel)"
    )
    print(
        f"[CPS3D] Weighted CE: {class_weight.tolist()}, "
        "label_smoothing=0.0"
    )
    print(
        f"[CPS3D] Split: train={len(train_dataset)}, val={val_count}, "
        "fixed test=195 (not run during training)"
    )
    if train_dataset.max_points > 0:
        print(
            "[CPS3D] Train cloud: spatial crop max="
            f"{train_dataset.max_points:,} occupied voxels"
        )
    else:
        print("[CPS3D] Train cloud: complete occupied-voxel cloud; no crop")
    print(
        f"[CPS3D] Val: full original clouds every "
        f"{int(cfg['validation']['every_epochs'])} epochs; "
        f"workers={workers}; voxel_cache={'ON' if cache_enabled else 'OFF'}"
    )

    metrics_csv = run_dir / "training_metrics.csv"
    tracked_seconds, tracked_epochs = restore_timing_state(
        resume_checkpoint, metrics_csv
    )
    total_epochs = int(cfg["epochs"])
    validation_interval = int(cfg["validation"]["every_epochs"])
    latest_metrics = (
        resume_checkpoint.get("metrics") if resume_checkpoint else None
    )
    for epoch in range(start_epoch, total_epochs + 1):
        epoch_start = time.perf_counter()
        train_dataset.set_epoch(epoch)
        generator = torch.Generator().manual_seed(int(cfg["seed"]) + epoch)
        loader_kwargs = {
            "dataset": train_dataset,
            "batch_size": int(cfg["batch_size"]),
            "shuffle": True,
            "num_workers": workers,
            "collate_fn": sparse_collate,
            "pin_memory": True,
            "drop_last": False,
            "generator": generator,
        }
        if workers > 0:
            loader_kwargs["prefetch_factor"] = 2
        train_loader = DataLoader(**loader_kwargs)
        torch.cuda.reset_peak_memory_stats(device)
        train_start = time.perf_counter()
        model.train()
        running_loss_gpu = torch.zeros((), dtype=torch.float32, device=device)
        train_hist_gpu = torch.zeros(4, dtype=torch.int64, device=device)
        progress = tqdm(
            train_loader,
            desc=f"Train Epoch [{epoch}/{total_epochs}]",
            dynamic_ncols=True,
        )
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(progress, start=1):
            batch = move_batch(batch, device)
            with torch.autocast(
                device_type="cuda", dtype=torch.bfloat16
            ):
                logits = model(batch)
                loss = F.cross_entropy(
                    logits,
                    batch["segment"],
                    weight=class_weight,
                    label_smoothing=0.0,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(cfg["optimizer"]["grad_clip"])
            )
            optimizer.step()
            running_loss_gpu += loss.detach().float()
            prediction = logits.detach().argmax(dim=1)
            update_confusion_gpu(
                train_hist_gpu,
                prediction,
                batch["segment"],
            )
            if step % 10 == 0 or step == len(train_loader):
                progress.set_postfix(
                    loss=f"{running_loss_gpu.item() / step:.4f}"
                )
            optimizer.zero_grad(set_to_none=True)
            del prediction, logits, loss, batch
            if step % 5 == 0:
                cleanup_cuda_cache(
                    device,
                    f"train batch {step}",
                    force=step % 10 == 0,
                )
        scheduler.step()
        train_seconds = time.perf_counter() - train_start
        running_loss = float(running_loss_gpu.item())
        train_hist = train_hist_gpu.reshape(2, 2).cpu().numpy()
        train_metrics = confusion_metrics(train_hist)
        train_steps = len(train_loader)
        del running_loss_gpu, train_hist_gpu, progress, train_loader

        should_validate = (
            epoch % validation_interval == 0 or epoch == total_epochs
        )
        val_metrics = None
        val_seconds = 0.0
        if should_validate:
            cleanup_cuda_cache(device, "before full validation", force=True)
            val_start = time.perf_counter()
            val_metrics = evaluate_split(
                model=model,
                data_root=data_root,
                split_file=cfg["validation"]["split_file"],
                voxel_size=float(cfg["voxel_size"]),
                device=device,
                description="Val full original points",
                limit=args.val_limit,
                use_voxel_cache=cache_enabled,
                cache_cleanup=lambda label, force=False: cleanup_cuda_cache(
                    device, label, force=force
                ),
            )
            val_seconds = time.perf_counter() - val_start
            latest_metrics = val_metrics
            cleanup_cuda_cache(device, "after full validation", force=True)
        epoch_seconds = time.perf_counter() - epoch_start
        tracked_seconds += epoch_seconds
        tracked_epochs += 1
        average_seconds = tracked_seconds / tracked_epochs
        eta_seconds = average_seconds * max(0, total_epochs - epoch)
        timing = {
            "tracked_training_seconds": tracked_seconds,
            "tracked_epochs": tracked_epochs,
        }
        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "loss": running_loss / max(train_steps, 1),
            "train_miou_voxel": train_metrics["miou"],
            "val_miou_raw": (
                val_metrics["miou"] if val_metrics else float("nan")
            ),
            "val_iou_background_raw": (
                val_metrics["iou_background"]
                if val_metrics
                else float("nan")
            ),
            "val_iou_defect_raw": (
                val_metrics["iou_defect"]
                if val_metrics
                else float("nan")
            ),
            "val_precision_defect_raw": (
                val_metrics["precision_defect"]
                if val_metrics
                else float("nan")
            ),
            "val_recall_defect_raw": (
                val_metrics["recall_defect"]
                if val_metrics
                else float("nan")
            ),
            "val_f1_defect_raw": (
                val_metrics["f1_defect"]
                if val_metrics
                else float("nan")
            ),
            "val_ap_defect_raw": (
                val_metrics["ap_defect"]
                if val_metrics
                else float("nan")
            ),
            "seconds": epoch_seconds,
            "peak_gpu_memory_mb": torch.cuda.max_memory_allocated(device)
            / (1024**2),
        }
        append_metrics(metrics_csv, row)
        if val_metrics:
            print(
                f"[CPS3D] Epoch {epoch:03d} loss {row['loss']:.4f} "
                f"train_voxel_mIoU {row['train_miou_voxel']:.2f} "
                f"val_raw_mIoU {row['val_miou_raw']:.2f} "
                f"val_defect_IoU {row['val_iou_defect_raw']:.2f} "
                f"val_defect_F1 {row['val_f1_defect_raw']:.2f} "
                f"val_defect_AP {row['val_ap_defect_raw']:.2f}"
            )
        else:
            print(
                f"[CPS3D] Epoch {epoch:03d} loss {row['loss']:.4f} "
                f"train_voxel_mIoU {row['train_miou_voxel']:.2f} | "
                f"Val skipped (runs every {validation_interval} epochs)"
            )
        print(
            f"[CPS3D] Epoch {epoch}/{total_epochs} timing | "
            f"train {format_duration(train_seconds)} | "
            f"val {format_duration(val_seconds)} | "
            f"epoch_total {format_duration(epoch_seconds)} | "
            f"avg_epoch {format_duration(average_seconds)} | "
            f"ETA {format_duration(eta_seconds)}"
        )

        if val_metrics:
            candidates = {
                "val_miou": ("miou", "best_val_miou.pth"),
                "val_iou_defect": (
                    "iou_defect",
                    "best_val_iou_defect.pth",
                ),
            }
            for best_name, (metric_name, filename) in candidates.items():
                if val_metrics[metric_name] > best[best_name]:
                    best[best_name] = float(val_metrics[metric_name])
                    save_checkpoint(
                        checkpoint_dir / filename,
                        model,
                        optimizer,
                        scheduler,
                        epoch,
                        best,
                        val_metrics,
                        cfg,
                        timing,
                        include_training_state=False,
                    )
                    print(
                        f"[CPS3D] Saved {filename}: "
                        f"{best[best_name]:.4f}"
                    )
        save_checkpoint(
            checkpoint_dir / "latest.pth",
            model,
            optimizer,
            scheduler,
            epoch,
            best,
            latest_metrics,
            cfg,
            timing,
            include_training_state=True,
        )
        plot_curves(metrics_csv, run_dir / "training_curves.png")
        if args.stop_after_epoch and epoch >= args.stop_after_epoch:
            print(f"[CPS3D] Verification stop after epoch {epoch}")
            break

    print(f"[CPS3D] Training stopped/completed: {run_dir}")
    print("[CPS3D] Test was not run automatically. Select a Val checkpoint first.")


if __name__ == "__main__":
    main()
