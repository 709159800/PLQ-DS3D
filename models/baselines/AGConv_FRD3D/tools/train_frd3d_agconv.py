from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agconv_core"))
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.architectures import Net
from agconv_frd3d.config import CLASS_NAMES, FRD3DConfig
from agconv_frd3d.dataset import FRD3DSphereDataset, S3DISCollate
from agconv_frd3d.evaluation import evaluate_full_split
from agconv_frd3d.metrics import MetricAccumulator, confusion_matrix, serializable


def parse_args():
    parser = argparse.ArgumentParser(description="Train official AGConv/AdaptConv on fixed FRD3D")
    parser.add_argument(
        "--data-root",
        default=r"__FRD3D_ROOT__/PointCloud_NPY",
    )
    parser.add_argument(
        "--split-root",
        default=str(ROOT / "data_splits" / "FRD3D_fixed_v1"),
    )
    parser.add_argument(
        "--train-cache-root",
        default=r"__BASELINES_ROOT__/PointNeXt_FRD3D/cache/train_voxel001_v1",
    )
    parser.add_argument(
        "--train-index-root",
        default=r"__BASELINES_ROOT__/PointNeXt_FRD3D/cache/train_voxel001_v1_indices",
    )
    parser.add_argument("--eval-cache-root", default=str(ROOT / "data_cache" / "voxel001_v1"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--resume", default="")
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--full-val-interval", type=int, default=10)
    parser.add_argument("--batch-num", type=int, default=3)
    parser.add_argument("--cache-cleanup-interval", type=int, default=1)
    parser.add_argument("--cache-threshold-percent", type=float, default=75.0)
    parser.add_argument("--benchmark-batches", type=int, default=0)
    parser.add_argument("--sampling-mode", choices=["hybrid50", "official_potential"], default="hybrid50")
    weight_group = parser.add_mutually_exclusive_group()
    weight_group.add_argument("--class-weight", dest="weighted", action="store_true")
    weight_group.add_argument("--no-class-weight", dest="weighted", action="store_false")
    parser.set_defaults(weighted=True)
    return parser.parse_args()


def duration(seconds):
    seconds = max(int(round(seconds)), 0)
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng(state):
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def dataset_state(dataset):
    return {
        "potentials": dataset.potential_state(),
        "rng": dataset.rng.bit_generator.state,
        "defect_class_cursor": int(dataset.defect_class_cursor),
    }


def restore_dataset_state(dataset, state):
    if not state:
        return
    dataset.restore_potential_state(state.get("potentials"))
    if state.get("rng"):
        dataset.rng.bit_generator.state = state["rng"]
    dataset.defect_class_cursor = int(state.get("defect_class_cursor", 0))


def load_or_calibrate_neighbors(dataset, samples=4):
    calibration_path = ROOT / "data_cache" / "calibration" / "neighbors_voxel001_radius090.json"
    if calibration_path.is_file():
        payload = json.loads(calibration_path.read_text(encoding="utf-8"))
        limits = [int(value) for value in payload["neighbor_limits"]]
        if len(limits) == dataset.config.num_layers:
            dataset.neighborhood_limits = limits
            print(f"[FRD3D] Loaded official 90% neighbor limits: {limits}")
            return limits
    saved_state = dataset_state(dataset)
    dataset.neighborhood_limits = []
    layer_counts = [[] for _ in range(dataset.config.num_layers)]
    print(f"[FRD3D] Calibrating neighbor limits from {samples} real local-sphere batches...")
    for batch_index in range(samples):
        input_list = dataset[batch_index]
        layers = dataset.config.num_layers
        points = input_list[:layers]
        neighbors = input_list[layers : 2 * layers]
        for layer, (layer_points, matrix) in enumerate(zip(points, neighbors)):
            valid = np.sum(matrix < len(layer_points), axis=1)
            layer_counts[layer].append(valid)
    limits = []
    for counts in layer_counts:
        merged = np.concatenate(counts)
        limits.append(max(1, int(np.percentile(merged, 90))))
    dataset.neighborhood_limits = limits
    restore_dataset_state(dataset, saved_state)
    calibration_path.parent.mkdir(parents=True, exist_ok=True)
    calibration_path.write_text(
        json.dumps(
            {
                "protocol": "official untouched_ratio=0.90",
                "voxel_size_mm": 0.01,
                "radius_mm": 0.90,
                "samples": samples,
                "neighbor_limits": limits,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[FRD3D] Calibrated official 90% neighbor limits: {limits}")
    return limits


def run_train_epoch(
    model,
    loader,
    optimizer,
    config,
    device,
    epoch,
    cache_cleanup_interval=1,
    cache_threshold_percent=75.0,
    max_batches=0,
):
    model.train()
    total_loss = 0.0
    total_points = 0
    batches_done = 0
    started = time.perf_counter()
    cleanup_count = 0
    matrix = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    total_batches = min(config.epoch_steps, max_batches) if max_batches > 0 else config.epoch_steps
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    bar = tqdm(loader, total=total_batches, desc=f"Train Epoch [{epoch}/{config.max_epoch}]", unit="batch", dynamic_ncols=True)
    for batch_index, batch in enumerate(bar, start=1):
        batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch, config)
        loss = model.loss(logits, batch.labels)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite AGConv FRD3D training loss")
        loss.backward()
        if config.grad_clip_norm > 0:
            torch.nn.utils.clip_grad_value_(model.parameters(), config.grad_clip_norm)
        optimizer.step()
        prediction = logits.argmax(dim=1).detach().cpu().numpy()
        truth = batch.labels.detach().cpu().numpy()
        matrix += confusion_matrix(truth, prediction, len(CLASS_NAMES))
        total_loss += float(loss.detach()) * truth.size
        total_points += truth.size
        batches_done += 1
        bar.set_postfix(loss=f"{total_loss / max(total_points, 1):.4f}")
        del batch, logits, loss, prediction, truth
        if (
            device.type == "cuda"
            and cache_cleanup_interval > 0
            and batch_index % cache_cleanup_interval == 0
        ):
            torch.cuda.synchronize(device)
            reserved_before = torch.cuda.memory_reserved(device)
            total_memory = torch.cuda.get_device_properties(device).total_memory
            if reserved_before >= total_memory * (cache_threshold_percent / 100.0):
                torch.cuda.empty_cache()
                cleanup_count += 1
                reserved_after = torch.cuda.memory_reserved(device)
                print(
                    f"[FRD3D] CUDA cache cleanup batch {batch_index}: "
                    f"reserved {reserved_before / 2**30:.2f} -> {reserved_after / 2**30:.2f} GiB "
                    f"(threshold={cache_threshold_percent:.0f}%)"
                )
        if max_batches > 0 and batch_index >= max_batches:
            break
    tp = np.diag(matrix).astype(np.float64)
    union = matrix.sum(0) + matrix.sum(1) - tp
    iou = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0) * 100.0
    elapsed = time.perf_counter() - started
    peak_gib = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
    stats = {
        "batches": batches_done,
        "seconds": elapsed,
        "batches_per_second": batches_done / max(elapsed, 1e-9),
        "spheres_per_second": batches_done * int(config.batch_num) / max(elapsed, 1e-9),
        "peak_allocated_gib": peak_gib,
        "cache_cleanups": cleanup_count,
    }
    return total_loss / max(total_points, 1), float(iou.mean()), stats


def run_online_validation(model, loader, config, device):
    model.eval()
    accumulator = MetricAccumulator(CLASS_NAMES)
    with torch.inference_mode():
        bar = tqdm(loader, total=config.validation_size, desc="Online Val sampled spheres", unit="batch", dynamic_ncols=True)
        for batch in bar:
            batch.to(device)
            probabilities = torch.softmax(model(batch, config), dim=1).cpu().numpy()
            accumulator.update(batch.labels.cpu().numpy(), probabilities)
    return accumulator.compute()


def checkpoint_payload(
    epoch,
    model,
    optimizer,
    best,
    config,
    timing,
    weighted,
    train_dataset,
    val_dataset,
    run_dir,
    online_candidates,
    full_evaluated_epochs,
    sampling_mode,
):
    return {
        "epoch": int(epoch),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "best": dict(best),
        "timing": dict(timing),
        "weighted": bool(weighted),
        "sampling_mode": sampling_mode,
        "rng_state": rng_state(),
        "train_dataset_state": dataset_state(train_dataset),
        "val_dataset_state": dataset_state(val_dataset),
        "run_dir": str(run_dir),
        "online_candidates": list(online_candidates),
        "full_evaluated_epochs": sorted(int(item) for item in full_evaluated_epochs),
        "config": {
            "model": "official AGConv/AdaptConv semantic architecture",
            "classes": CLASS_NAMES,
            "input": "metric local XYZ graph coordinates + [1, train-P1/P99 normalized luminance]",
            "voxel_size_mm": 0.01,
            "in_radius_mm": 0.90,
            "batch_num": int(config.batch_num),
            "epoch_steps": int(config.epoch_steps),
            "validation_size": int(config.validation_size),
            "full_val_interval": 10,
        },
    }


def update_best_from_full(metrics, epoch, model, optimizer, state_kwargs, checkpoint_dir, best):
    candidates = {
        "val_miou": (metrics["miou"], "best_val_miou.pth"),
        "val_defect_miou": (metrics["defect_miou"], "best_val_defect_miou.pth"),
        "val_map": (metrics["map"], "best_val_map.pth"),
        "val_defect_map": (metrics["defect_map"], "best_val_defect_map.pth"),
    }
    for key, (value, filename) in candidates.items():
        if float(value) > float(best.get(key, -1.0)):
            best[key] = float(value)
            payload = checkpoint_payload(epoch, model, optimizer, best=best, **state_kwargs)
            payload["full_val_metrics"] = serializable(metrics)
            torch.save(payload, checkpoint_dir / filename)
            print(f"[FRD3D] Saved {filename}: {value:.4f} at epoch {epoch}")


def update_online_candidates(epoch, score, payload, checkpoint_dir, candidates):
    filename = f"online_candidate_epoch_{epoch:04d}.pth"
    item = {"epoch": int(epoch), "score": float(score), "filename": filename}
    ranked = sorted(list(candidates) + [item], key=lambda value: value["score"], reverse=True)
    kept = ranked[:3]
    if any(value["epoch"] == epoch for value in kept):
        torch.save(payload, checkpoint_dir / filename)
    kept_names = {value["filename"] for value in kept}
    for value in ranked[3:]:
        path = checkpoint_dir / value["filename"]
        if value["filename"] not in kept_names and path.is_file():
            path.unlink()
    return kept


def main():
    args = parse_args()
    if args.workers != 0:
        raise ValueError("FRD3D potential state is deterministic with Workers=0; use the default -Workers 0")
    seed = 20260817
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    config = FRD3DConfig(weighted=args.weighted)
    config.input_threads = 0
    config.max_epoch = int(args.max_epochs)
    if args.batch_num < 1:
        raise ValueError("--batch-num must be at least 1")
    if args.cache_cleanup_interval < 0:
        raise ValueError("--cache-cleanup-interval cannot be negative")
    if not 0.0 < args.cache_threshold_percent <= 100.0:
        raise ValueError("--cache-threshold-percent must be in (0, 100]")
    config.batch_num = int(args.batch_num)
    # Hold the amount of training data per epoch constant while changing the
    # logical sphere batch.  This makes speed comparisons scientifically fair.
    config.epoch_steps = (3000 + config.batch_num - 1) // config.batch_num
    config.lr_decays = {i: 0.1 ** (1 / 50) for i in range(1, config.max_epoch)}
    split_root = Path(args.split_root).resolve()
    eval_cache_base = Path(args.eval_cache_root).resolve()
    val_cache_root = eval_cache_base / "val"
    val_inverse_root = eval_cache_base / "val_inverse"
    if not (val_cache_root / "cache_complete.json").is_file():
        raise FileNotFoundError(
            f"Complete Val-151 cache is missing: {val_cache_root}. Run tools/build_eval_cache.py first."
        )

    train_dataset = FRD3DSphereDataset(
        config,
        split_root,
        "train.txt",
        "training",
        args.train_cache_root,
        index_root=args.train_index_root,
        sampling_mode=args.sampling_mode,
    )
    limits = load_or_calibrate_neighbors(train_dataset)
    val_dataset = FRD3DSphereDataset(
        config,
        split_root,
        "val.txt",
        "validation",
        val_cache_root,
        sampling_mode="official_potential",
    )
    val_dataset.neighborhood_limits = list(limits)
    train_loader = DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=S3DISCollate,
        num_workers=0,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=S3DISCollate,
        num_workers=0,
        pin_memory=True,
    )

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu")
    model = Net(config, np.arange(len(CLASS_NAMES), dtype=np.int32), np.asarray([], dtype=np.int32)).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.learning_rate,
        momentum=config.momentum,
        weight_decay=config.weight_decay,
    )
    if args.benchmark_batches > 0:
        print(
            f"[FRD3D] Batch benchmark: batch_num={config.batch_num}, "
            f"batches={args.benchmark_batches}, cleanup_interval={args.cache_cleanup_interval}, "
            f"threshold={args.cache_threshold_percent:.0f}%"
        )
        _, _, stats = run_train_epoch(
            model,
            train_loader,
            optimizer,
            config,
            device,
            0,
            cache_cleanup_interval=args.cache_cleanup_interval,
            cache_threshold_percent=args.cache_threshold_percent,
            max_batches=args.benchmark_batches,
        )
        print("[FRD3D] BENCHMARK " + json.dumps(stats, ensure_ascii=False, sort_keys=True))
        return
    start_epoch = 1
    best = {"val_miou": -1.0, "val_defect_miou": -1.0, "val_map": -1.0, "val_defect_map": -1.0}
    timing = {"completed_epochs": 0, "total_seconds": 0.0}
    online_candidates = []
    full_evaluated_epochs = set()
    resumed_weighted = None
    if args.resume:
        resume_path = Path(args.resume).resolve()
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        resumed_weighted = bool(saved.get("weighted", False))
        weight_transition = resumed_weighted != bool(args.weighted)
        result = model.load_state_dict(
            {key.removeprefix("module."): value for key, value in saved["model"].items()},
            strict=not weight_transition,
        )
        if weight_transition:
            unexpected = set(result.unexpected_keys)
            missing = set(result.missing_keys) - {"criterion.weight"}
            if missing or unexpected:
                raise RuntimeError(f"Checkpoint mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}")
            print(
                f"[FRD3D] Loss-weight transition: {'weighted' if resumed_weighted else 'unweighted'} -> "
                f"{'weighted' if args.weighted else 'unweighted'}"
            )
        optimizer.load_state_dict(saved["optimizer"])
        start_epoch = int(saved["epoch"]) + 1
        if not weight_transition:
            best.update(saved.get("best", {}))
        timing.update(saved.get("timing", {}))
        online_candidates = list(saved.get("online_candidates", []))
        full_evaluated_epochs = set(saved.get("full_evaluated_epochs", []))
        restore_rng(saved.get("rng_state"))
        restore_dataset_state(train_dataset, saved.get("train_dataset_state"))
        restore_dataset_state(val_dataset, saved.get("val_dataset_state"))
        run_dir = Path(saved.get("run_dir", resume_path.parent.parent))
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        mode = "Weighted" if args.weighted else "Unweighted"
        run_dir = ROOT / "log" / "frd3d" / f"AGConv-Official200-Voxel001-Hybrid50-{mode}-{stamp}"

    checkpoint_dir = run_dir / "checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "data_root": str(Path(args.data_root).resolve()),
        "split_root": str(split_root),
        "protocol": "FRD3D_fixed_v1",
        "train": len(train_dataset.files),
        "val": len(val_dataset.files),
        "fixed_test": 152,
        "test_during_training": False,
        "voxel_size_mm": 0.01,
        "in_radius_mm": 0.90,
        "sampling_mode": args.sampling_mode,
        "class_weight": config.class_w or None,
        "online_val_every_epoch_batches": 200,
        "full_val_interval": int(args.full_val_interval),
        "full_val_clouds": 151,
        "workers": 0,
        "batch_num": int(config.batch_num),
        "epoch_steps": int(config.epoch_steps),
        "target_spheres_per_epoch": 3000,
        "cache_cleanup_interval": int(args.cache_cleanup_interval),
        "cache_threshold_percent": float(args.cache_threshold_percent),
        "neighbor_limits": limits,
    }
    (run_dir / "run_config.json").write_text(
        json.dumps(run_config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[FRD3D] Run: {run_dir}")
    print(f"[FRD3D] Model: official AGConv/AdaptConv semantic architecture | parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("[FRD3D] Input: metric local XYZ graph coordinates; features=[1, normalized luminance]")
    print("[FRD3D] Luminance: clip((I-54)/(809-54),0,1), statistics from fixed train split only")
    print(
        f"[FRD3D] Sampling: {args.sampling_mode}; radius=0.90 mm; "
        f"target batch={config.batch_num} local spheres; "
        f"steps/epoch={config.epoch_steps}; spheres/epoch={config.batch_num * config.epoch_steps}"
    )
    print(
        f"[FRD3D] CUDA cache cleanup: every {args.cache_cleanup_interval} safe batch boundary; "
        f"trigger at reserved >= {args.cache_threshold_percent:.0f}%"
    )
    print(f"[FRD3D] Loss class_weight={config.class_w or None}")
    print("[FRD3D] Split: train=707, val=151, fixed test=152 (test is never run during training)")
    print(
        f"[FRD3D] Validation: Online 200 batches every epoch; "
        f"Full Val-151 every {args.full_val_interval} epochs"
    )

    csv_path = run_dir / "training_metrics.csv"
    columns = [
        "epoch", "lr", "loss", "train_miou", "online_val_oa", "online_val_macc",
        "online_val_miou", "online_val_defect_miou", "online_val_map", "online_val_defect_map",
        "full_val_oa", "full_val_macc", "full_val_miou", "full_val_defect_miou",
        "full_val_map", "full_val_defect_map", "train_seconds", "val_seconds",
        "epoch_seconds", "avg_epoch_seconds", "eta_seconds",
    ]
    if not csv_path.is_file():
        with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
            csv.DictWriter(stream, fieldnames=columns).writeheader()

    for epoch in range(start_epoch, config.max_epoch + 1):
        epoch_started = time.perf_counter()
        train_started = time.perf_counter()
        loss, train_miou, train_stats = run_train_epoch(
            model,
            train_loader,
            optimizer,
            config,
            device,
            epoch,
            cache_cleanup_interval=args.cache_cleanup_interval,
            cache_threshold_percent=args.cache_threshold_percent,
        )
        train_seconds = time.perf_counter() - train_started
        val_started = time.perf_counter()
        online = run_online_validation(model, val_loader, config, device)
        full = None
        if epoch % int(args.full_val_interval) == 0:
            full, _ = evaluate_full_split(
                model,
                val_dataset,
                config,
                device,
                args.data_root,
                val_inverse_root,
            )
            full_evaluated_epochs.add(epoch)
        val_seconds = time.perf_counter() - val_started
        epoch_seconds = time.perf_counter() - epoch_started
        timing["completed_epochs"] = int(timing.get("completed_epochs", 0)) + 1
        timing["total_seconds"] = float(timing.get("total_seconds", 0.0)) + epoch_seconds
        avg_epoch = timing["total_seconds"] / max(timing["completed_epochs"], 1)
        eta = avg_epoch * max(config.max_epoch - epoch, 0)

        print(
            f"[FRD3D] Epoch {epoch:03d} loss {loss:.4f} train_mIoU {train_miou:.2f} "
            f"online_val_OA {online['oa']:.2f} online_val_mAcc {online['macc']:.2f} "
            f"online_val_mIoU {online['miou']:.2f} online_val_defect_mIoU {online['defect_miou']:.2f} "
            f"online_val_mAP {online['map']:.2f}"
        )
        print(f"[FRD3D] Online Val IoU per class: {np.round(online['iou_per_class'], 2)}")
        print(f"[FRD3D] Online Val AP per class: {np.round(online['ap_per_class'], 2)}")
        print(f"[FRD3D] Online Val P/R/F1 per class: {np.round(online['precision_per_class'], 2)} / {np.round(online['recall_per_class'], 2)} / {np.round(online['f1_per_class'], 2)}")
        print(f"[FRD3D] Online Val union defect P/R/F1: {online['defect_precision']:.2f}/{online['defect_recall']:.2f}/{online['defect_f1']:.2f}")
        if full:
            print(
                f"[FRD3D] Full Val-151 OA {full['oa']:.2f} mAcc {full['macc']:.2f} "
                f"mIoU {full['miou']:.2f} defect_mIoU {full['defect_miou']:.2f} "
                f"mAP {full['map']:.2f} defect_mAP {full['defect_map']:.2f}"
            )
            print(f"[FRD3D] Full Val IoU per class: {np.round(full['iou_per_class'], 2)}")
            print(f"[FRD3D] Full Val AP per class: {np.round(full['ap_per_class'], 2)}")
            print(f"[FRD3D] Full Val P/R/F1 per class: {np.round(full['precision_per_class'], 2)} / {np.round(full['recall_per_class'], 2)} / {np.round(full['f1_per_class'], 2)}")
        print(
            f"[FRD3D] Epoch {epoch}/{config.max_epoch} timing | train {duration(train_seconds)} | "
            f"val {duration(val_seconds)} | epoch_total {duration(epoch_seconds)} | "
            f"avg_epoch {duration(avg_epoch)} | ETA {duration(eta)}"
        )

        if epoch in config.lr_decays:
            for group in optimizer.param_groups:
                group["lr"] *= config.lr_decays[epoch]
        state_kwargs = {
            "config": config,
            "weighted": args.weighted,
            "train_dataset": train_dataset,
            "val_dataset": val_dataset,
            "run_dir": run_dir,
            "online_candidates": online_candidates,
            "full_evaluated_epochs": full_evaluated_epochs,
            "sampling_mode": args.sampling_mode,
            "timing": timing,
        }
        if full:
            update_best_from_full(full, epoch, model, optimizer, state_kwargs, checkpoint_dir, best)
        payload = checkpoint_payload(epoch, model, optimizer, best=best, **state_kwargs)
        payload["online_val_metrics"] = serializable(online)
        if full:
            payload["full_val_metrics"] = serializable(full)
        online_candidates = update_online_candidates(
            epoch, online["miou"], payload, checkpoint_dir, online_candidates
        )
        payload["online_candidates"] = list(online_candidates)
        torch.save(payload, checkpoint_dir / "latest.pth")
        if epoch % config.checkpoint_gap == 0:
            torch.save(payload, checkpoint_dir / f"epoch_{epoch:04d}.pth")

        full_values = full or {}
        with csv_path.open("a", encoding="utf-8-sig", newline="") as stream:
            csv.DictWriter(stream, fieldnames=columns).writerow(
                {
                    "epoch": epoch,
                    "lr": optimizer.param_groups[0]["lr"],
                    "loss": loss,
                    "train_miou": train_miou,
                    "online_val_oa": online["oa"],
                    "online_val_macc": online["macc"],
                    "online_val_miou": online["miou"],
                    "online_val_defect_miou": online["defect_miou"],
                    "online_val_map": online["map"],
                    "online_val_defect_map": online["defect_map"],
                    "full_val_oa": full_values.get("oa", ""),
                    "full_val_macc": full_values.get("macc", ""),
                    "full_val_miou": full_values.get("miou", ""),
                    "full_val_defect_miou": full_values.get("defect_miou", ""),
                    "full_val_map": full_values.get("map", ""),
                    "full_val_defect_map": full_values.get("defect_map", ""),
                    "train_seconds": train_seconds,
                    "val_seconds": val_seconds,
                    "epoch_seconds": epoch_seconds,
                    "avg_epoch_seconds": avg_epoch,
                    "eta_seconds": eta,
                }
            )

    candidate_epochs = [item for item in online_candidates if int(item["epoch"]) not in full_evaluated_epochs]
    if candidate_epochs:
        print(f"[FRD3D] Final complete Val-151 audit for {len(candidate_epochs)} online top-3 candidates")
    for item in candidate_epochs:
        candidate_path = checkpoint_dir / item["filename"]
        saved = torch.load(candidate_path, map_location="cpu", weights_only=False)
        model.load_state_dict({key.removeprefix("module."): value for key, value in saved["model"].items()})
        optimizer.load_state_dict(saved["optimizer"])
        model.to(device)
        metrics, _ = evaluate_full_split(
            model, val_dataset, config, device, args.data_root, val_inverse_root
        )
        audit_targets = {
            "val_miou": (metrics["miou"], "best_val_miou.pth"),
            "val_defect_miou": (metrics["defect_miou"], "best_val_defect_miou.pth"),
            "val_map": (metrics["map"], "best_val_map.pth"),
            "val_defect_map": (metrics["defect_map"], "best_val_defect_map.pth"),
        }
        for key, (value, filename) in audit_targets.items():
            if float(value) > float(best.get(key, -1.0)):
                best[key] = float(value)
                audited_payload = dict(saved)
                audited_payload["best"] = dict(best)
                audited_payload["full_val_metrics"] = serializable(metrics)
                torch.save(audited_payload, checkpoint_dir / filename)
                print(f"[FRD3D] Final audit saved {filename}: {value:.4f} at epoch {item['epoch']}")
    print(f"[FRD3D] Training complete: {run_dir}")
    print(f"[FRD3D] Best complete Val-151: {best}")


if __name__ == "__main__":
    main()
