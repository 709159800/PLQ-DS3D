from __future__ import annotations

import argparse
import gc
import json
import math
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

from oneformer3d_frd3d import (  # noqa: E402
    CLASS_NAMES,
    FRD3DTrainDataset,
    OneFormer3DSemantic,
    evaluate_complete_split,
    list_collate,
    semantic_mask_loss,
)
from oneformer3d_frd3d.engine import (  # noqa: E402
    format_duration,
    load_pretrained_backbone,
    save_training_curves,
    set_seed,
)
from oneformer3d_frd3d.metrics import MetricAccumulator, serializable  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train OneFormer3D on fixed FRD3D")
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "frd3d_oneformer3d_semantic.json"),
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--accum-steps", type=int)
    parser.add_argument("--resume", default="")
    parser.add_argument("--no-class-weight", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    return parser.parse_args()


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def save_checkpoint(
    path: Path,
    model,
    optimizer,
    scheduler,
    epoch: int,
    best: dict,
    run_dir: Path,
    config: dict,
    best_epoch: dict | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": int(epoch),
            "best": best,
            "best_epoch": best_epoch or {},
            "run_dir": str(run_dir),
            "config": config,
        },
        temporary,
    )
    temporary.replace(path)


def train_metrics_from_confusion(confusion: torch.Tensor) -> dict:
    matrix = confusion.detach().cpu().numpy().astype(np.int64)
    accumulator = MetricAccumulator(CLASS_NAMES)
    accumulator.confusion[:] = matrix
    metrics = accumulator.compute()
    # Training AP is intentionally not reported: sampled training chunks do
    # not represent the complete fixed cloud distribution.
    for key in ("map", "defect_map", "ap_per_class"):
        metrics.pop(key, None)
    return metrics


def print_metrics(prefix: str, metrics: dict) -> None:
    print(
        f"{prefix} OA {metrics['oa']:.2f} mAcc {metrics['macc']:.2f} "
        f"mIoU {metrics['miou']:.2f} defect_mIoU {metrics['defect_miou']:.2f} "
        f"mAP {metrics.get('map', float('nan')):.2f} "
        f"defect_mAP {metrics.get('defect_map', float('nan')):.2f}"
    )
    for key, name in (
        ("iou_per_class", "IoU"),
        ("ap_per_class", "AP"),
        ("precision_per_class", "Precision"),
        ("recall_per_class", "Recall"),
        ("f1_per_class", "F1"),
        ("gt_ratio_per_class", "GT ratio"),
        ("pred_ratio_per_class", "Pred ratio"),
    ):
        if key in metrics:
            values = " ".join(f"{float(value):6.2f}" for value in metrics[key])
            print(f"{prefix} {name} per class: [{values}]")


def cleanup_cuda_cache(
    device: torch.device,
    reason: str,
    threshold_percent: float,
    inactive_gib: float,
    force: bool = False,
) -> bool:
    """Release only this process's unused CUDA allocator blocks."""

    allocated = torch.cuda.memory_allocated(device)
    reserved = torch.cuda.memory_reserved(device)
    total = torch.cuda.get_device_properties(device).total_memory
    inactive = max(reserved - allocated, 0)
    should_cleanup = (
        force
        or reserved / max(total, 1) * 100.0 >= float(threshold_percent)
        or inactive / 2**30 >= float(inactive_gib)
    )
    if not should_cleanup:
        return False
    before = reserved / 2**30
    allocated_gib = allocated / 2**30
    gc.collect()
    torch.cuda.empty_cache()
    after = torch.cuda.memory_reserved(device) / 2**30
    print(
        f"\n[FRD3D] CUDA cache cleanup {reason}: "
        f"allocated={allocated_gib:.2f} GiB | reserved {before:.2f} -> {after:.2f} GiB"
    )
    return True


def main() -> int:
    args = parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.workers is not None:
        config["workers"] = int(args.workers)
    if args.batch_size is not None:
        config["batch_size"] = int(args.batch_size)
    if args.accum_steps is not None:
        config["accum_steps"] = int(args.accum_steps)
    config["effective_batch"] = int(config["batch_size"]) * int(
        config["accum_steps"]
    )
    if args.no_class_weight:
        config["class_weight_enabled"] = False

    set_seed(int(config["seed"]))
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    train_set = FRD3DTrainDataset(
        cache_root=config["train_cache_root"],
        index_root=config["train_index_root"],
        manifest=resolve_path(config["train_manifest"]),
        points_per_loop=int(config["points_per_loop"]),
        loop=int(config["loop"]),
        seed=int(config["seed"]),
        augment=True,
    )
    train_loader = DataLoader(
        train_set,
        batch_size=int(config["batch_size"]),
        shuffle=True,
        num_workers=int(config["workers"]),
        pin_memory=True,
        persistent_workers=int(config["workers"]) > 0,
        drop_last=False,
        collate_fn=list_collate,
    )
    model = OneFormer3DSemantic(
        num_classes=int(config["num_classes"]),
        voxel_size=float(config["voxel_size_mm"]),
        input_channels=4,
        num_channels=int(config["num_channels"]),
        min_spatial_shape=int(config["min_spatial_shape"]),
    ).to(device)
    class_weights = None
    if config["class_weight_enabled"]:
        class_weights = torch.tensor(
            config["class_weights"], dtype=torch.float32, device=device
        )

    if args.preflight:
        train_set.set_epoch(1)
        batch = [train_set[index] for index in range(int(config["batch_size"]))]
        for sample in batch:
            sample["points"] = sample["points"].to(device)
            sample["labels"] = sample["labels"].to(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        outputs = model(batch)
        loss = semantic_mask_loss(outputs, class_weights=class_weights)
        (loss / int(config["accum_steps"])).backward()
        print(
            f"[PREFLIGHT] points={[len(s['points']) for s in batch]} "
            f"voxels={outputs['voxel_counts']} loss={float(loss):.4f} "
            f"peak_reserved={torch.cuda.max_memory_reserved(device) / 2**30:.2f} GiB"
        )
        return 0

    checkpoint = None
    resume_path = Path(args.resume) if args.resume else None
    if resume_path:
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
        run_dir = Path(checkpoint["run_dir"])
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        weight_tag = "Weighted" if config["class_weight_enabled"] else "Unweighted"
        run_dir = (
            ROOT
            / "log"
            / "frd3d"
            / (
                "OneFormer3D-FRD3D-Voxel001-Loop8-P120K-"
                f"B{config['batch_size']}A{config['accum_steps']}-{weight_tag}-{stamp}"
            )
        )
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "resolved_config.json").write_text(
            json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda epoch: max(
            0.0, 1.0 - epoch / float(config["epochs"])
        )
        ** float(config["scheduler_power"]),
    )
    best = {"miou": -1.0, "defect_miou": -1.0, "map": -1.0}
    best_epoch = {"miou": 0, "defect_miou": 0, "map": 0}
    start_epoch = 1
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        best.update(checkpoint.get("best", {}))
        best_epoch.update(checkpoint.get("best_epoch", {}))
        start_epoch = int(checkpoint["epoch"]) + 1
        print(f"[FRD3D] Resumed {resume_path} -> epoch {start_epoch}")
    else:
        preload = load_pretrained_backbone(model, Path(config["pretrained"]))
        print(f"[FRD3D] Official pretrained backbone: {preload}")

    parameters = sum(parameter.numel() for parameter in model.parameters())
    microbatches = math.ceil(len(train_set) / int(config["batch_size"]))
    updates = math.ceil(microbatches / int(config["accum_steps"]))
    print(f"[FRD3D] Run: {run_dir}")
    print(f"[FRD3D] Model: official OneFormer3D semantic query | params={parameters:,}")
    print("[FRD3D] Input: metric XYZ; feature=[P1/P99 luminance, centered XYZ]")
    print(
        f"[FRD3D] Train: {train_set.cloud_count} clouds x loop {config['loop']} "
        f"= {len(train_set):,} continuous 120K-voxel crops/epoch"
    )
    print(
        f"[FRD3D] Batch: physical={config['batch_size']} "
        f"accumulation={config['accum_steps']} effective={config['effective_batch']} "
        f"optimizer_updates/epoch={updates}"
    )
    print(
        f"[FRD3D] Split: train=707 val=151 fixed_test=152; "
        f"complete raw Val every {config['val_interval']} epochs"
    )

    accum_steps = int(config["accum_steps"])
    cache_interval = int(config["cache_cleanup_interval"])
    cache_threshold = float(config["cache_threshold_percent"])
    cache_inactive_gib = float(config.get("cache_inactive_gib", 3.0))
    history_path = run_dir / "history.jsonl"
    epoch_durations: list[float] = []
    for epoch in range(start_epoch, int(config["epochs"]) + 1):
        epoch_started = time.perf_counter()
        train_set.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        confusion = torch.zeros(
            (len(CLASS_NAMES), len(CLASS_NAMES)), dtype=torch.int64, device=device
        )
        progress = tqdm(
            train_loader,
            desc=f"Train Epoch [{epoch}/{config['epochs']}]",
            dynamic_ncols=True,
        )
        micro_count = 0
        update_count = 0
        for micro_index, batch in enumerate(progress, start=1):
            cleanup_due = False
            moved = []
            for sample in batch:
                moved.append(
                    {
                        **sample,
                        "points": sample["points"].to(device, non_blocking=True),
                        "labels": sample["labels"].to(device, non_blocking=True),
                    }
                )
            outputs = model(moved)
            loss = semantic_mask_loss(outputs, class_weights=class_weights)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite loss at epoch={epoch}, microbatch={micro_index}"
                )
            (loss / accum_steps).backward()
            running_loss += float(loss.detach().cpu())
            micro_count += 1
            with torch.no_grad():
                for logits, truth in zip(outputs["masks"], outputs["voxel_labels"]):
                    prediction = logits.transpose(0, 1).sigmoid().argmax(1)
                    encoded = truth.long() * len(CLASS_NAMES) + prediction.long()
                    confusion += torch.bincount(
                        encoded, minlength=len(CLASS_NAMES) ** 2
                    ).reshape(len(CLASS_NAMES), len(CLASS_NAMES))
                del prediction, encoded, logits, truth
            end_group = micro_count == accum_steps or micro_index == len(train_loader)
            if end_group:
                # The last partial group is rescaled so it has the same mean
                # gradient definition as all complete accumulation groups.
                if micro_count < accum_steps:
                    correction = accum_steps / float(micro_count)
                    for parameter in model.parameters():
                        if parameter.grad is not None:
                            parameter.grad.mul_(correction)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                micro_count = 0
                update_count += 1
                cleanup_due = update_count % cache_interval == 0
            progress.set_postfix(
                loss=f"{running_loss / micro_index:.4f}", updates=update_count
            )
            # These tensors must be released before empty_cache; otherwise
            # they remain live allocations and cannot be returned.
            del moved, outputs, loss, batch
            if cleanup_due:
                cleanup_cuda_cache(
                    device,
                    reason=f"batch/update {update_count}",
                    threshold_percent=cache_threshold,
                    inactive_gib=cache_inactive_gib,
                    force=False,
                )
        train_seconds = time.perf_counter() - epoch_started
        scheduler.step()
        train_metrics = train_metrics_from_confusion(confusion)
        del confusion
        print_metrics(f"[FRD3D] Epoch {epoch:03d} Train", train_metrics)

        val_seconds = 0.0
        val_metrics = None
        should_validate = (
            epoch % int(config["val_interval"]) == 0
            or epoch == int(config["epochs"])
        )
        if should_validate:
            cleanup_cuda_cache(
                device,
                reason=f"before Val epoch {epoch}",
                threshold_percent=cache_threshold,
                inactive_gib=cache_inactive_gib,
                force=True,
            )
            val_started = time.perf_counter()
            val_metrics = evaluate_complete_split(
                model=model,
                manifest=resolve_path(config["val_manifest"]),
                raw_root=Path(config["pointcloud_root"]),
                cache_root=Path(config["val_cache_root"]),
                inverse_root=Path(config["val_inverse_root"]),
                device=device,
                chunk_points=int(config["points_per_loop"]),
                physical_batch=int(config["batch_size"]),
                description="FRD3D complete Val-151",
            )
            val_seconds = time.perf_counter() - val_started
            print_metrics(f"[FRD3D] Epoch {epoch:03d} Val", val_metrics)
            cleanup_cuda_cache(
                device,
                reason=f"after Val epoch {epoch}",
                threshold_percent=cache_threshold,
                inactive_gib=cache_inactive_gib,
                force=True,
            )
            for key, filename in (
                ("miou", "best_val_miou.pth"),
                ("defect_miou", "best_val_defect_miou.pth"),
                ("map", "best_val_map.pth"),
            ):
                if float(val_metrics[key]) > float(best[key]):
                    best[key] = float(val_metrics[key])
                    best_epoch[key] = epoch
                    save_checkpoint(
                        run_dir / "checkpoint" / filename,
                        model,
                        optimizer,
                        scheduler,
                        epoch,
                        best,
                        run_dir,
                        config,
                        best_epoch,
                    )
                    print(
                        f"[FRD3D] Saved {filename}: {val_metrics[key]:.4f} "
                        f"at epoch {epoch}"
                    )

        epoch_seconds = time.perf_counter() - epoch_started
        epoch_durations.append(epoch_seconds)
        eta = float(np.mean(epoch_durations)) * (int(config["epochs"]) - epoch)
        print(
            f"[FRD3D] Epoch {epoch}/{config['epochs']} timing | "
            f"train {format_duration(train_seconds)} | val {format_duration(val_seconds)} | "
            f"epoch_total {format_duration(epoch_seconds)} | "
            f"avg_epoch {format_duration(float(np.mean(epoch_durations)))} | "
            f"ETA {format_duration(eta)}"
        )
        save_checkpoint(
            run_dir / "checkpoint" / "latest.pth",
            model,
            optimizer,
            scheduler,
            epoch,
            best,
            run_dir,
            config,
            best_epoch,
        )
        with history_path.open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(
                    {
                        "epoch": epoch,
                        "train_loss": running_loss / max(len(train_loader), 1),
                        "lr": optimizer.param_groups[0]["lr"],
                        "train_metrics": serializable(train_metrics),
                        "metrics": serializable(val_metrics),
                        "train_seconds": train_seconds,
                        "val_seconds": val_seconds,
                        "epoch_seconds": epoch_seconds,
                        "optimizer_updates": update_count,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
        if should_validate:
            save_training_curves(history_path, run_dir / "training_curves.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
