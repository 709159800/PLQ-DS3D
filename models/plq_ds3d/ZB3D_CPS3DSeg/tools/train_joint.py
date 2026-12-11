from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping

import numpy as np
import torch
import yaml
from sklearn.metrics import average_precision_score
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from zb3d_cps3dseg.b1_b4_pipeline import (  # noqa: E402
    load_probe_sample,
    load_training_sample,
    read_jsonl,
)
from zb3d_cps3dseg.joint_training import (  # noqa: E402
    LOSS_ANSWER,
    LOSS_PRESENCE,
    LOSS_SEGMENTATION,
    OWNER_ORDER,
    ZB3DJointModel,
)
from zb3d_cps3dseg.metric_reporting import (  # noqa: E402
    add_reported_metrics,
    metric_reporting_settings,
    reported_metric_value,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ZB3D CPS3D-Seg strict loss-owned joint training")
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "joint_training.yaml"
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    parser.add_argument("--skip-validation", action="store_true")
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Run the largest complete training clouds through forward/backward/update and exit.",
    )
    parser.add_argument("--preflight-samples", type=int, default=4)
    parser.add_argument(
        "--official-query-only",
        action="store_true",
        help="Disable the language residual so D uses the exact official Query bank.",
    )
    return parser.parse_args()


def json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        return value.item() if value.numel() == 1 else value.tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_ready(payload), ensure_ascii=False, indent=2), encoding="utf-8"
    )


def language_lookup(path: Path) -> Dict[str, Dict[str, Any]]:
    return {str(record["sample_id"]): record for record in read_jsonl(path)}


def validate_manifest_language_contract(
    split: str,
    records: list[Dict[str, Any]],
    languages: Mapping[str, Dict[str, Any]],
) -> None:
    record_ids = [str(record["sample_id"]) for record in records]
    if len(record_ids) != len(set(record_ids)):
        raise RuntimeError(f"{split} manifest contains duplicate sample_id values.")
    language_ids = set(languages)
    missing = sorted(set(record_ids) - language_ids)
    extra = sorted(language_ids - set(record_ids))
    if missing or extra:
        raise RuntimeError(
            f"{split} manifest/language mismatch: missing={missing[:5]}, extra={extra[:5]}"
        )
    for record in records:
        source = Path(record["source_abspath"])
        if not source.is_file():
            raise FileNotFoundError(f"{split} source cloud not found: {source}")


def stable_config_hash(config: Mapping[str, Any]) -> str:
    comparable = dict(json_ready(config))
    # Reporting is presentation-only. Changing it must not make a scientifically
    # identical checkpoint look training-incompatible when resuming.
    comparable.pop("reporting", None)
    payload = json.dumps(comparable, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_values(values: Iterable[float]) -> str:
    return " ".join(f"{float(value):6.2f}" for value in values)


def update_confusion(
    confusion: np.ndarray,
    truth: np.ndarray,
    prediction: np.ndarray,
    class_count: int,
) -> None:
    encoded = truth.astype(np.int64, copy=False) * class_count + prediction.astype(
        np.int64, copy=False
    )
    confusion += np.bincount(
        encoded, minlength=class_count * class_count
    ).reshape(class_count, class_count)


class AuxiliaryMetricAccumulator:
    """Small CPU accumulator for C3/C4/C6 metrics; it never holds point tensors."""

    def __init__(self, class_count: int, threshold: float) -> None:
        self.class_count = int(class_count)
        self.threshold = float(threshold)
        self.presence_truth: list[np.ndarray] = []
        self.presence_probability: list[np.ndarray] = []
        self.segmentation_presence: list[np.ndarray] = []
        self.answer_correct_tokens = 0
        self.answer_total_tokens = 0
        self.answer_exact_sequences = 0
        self.sample_count = 0
        self.alpha_values: list[np.ndarray] = []
        self.delta_query_ratios: list[float] = []

    def update(
        self,
        output: Any,
        language_record: Mapping[str, Any],
        raw_prediction: np.ndarray,
    ) -> None:
        truth = np.asarray(language_record["class_presence_vector_gt"], dtype=np.int64)
        probability = (
            output.c["presence_probability"].detach().float().cpu().numpy().reshape(-1)
        )
        if truth.shape != (self.class_count,) or probability.shape != (self.class_count,):
            raise RuntimeError(
                f"Presence metric shape mismatch: truth={truth.shape}, probability={probability.shape}"
            )
        segmentation_presence = np.asarray(
            [bool(np.any(raw_prediction == class_index)) for class_index in range(self.class_count)],
            dtype=np.int64,
        )
        targets = output.c["answer_target_ids"].detach().cpu()
        predicted = output.c["teacher_prediction_ids"].detach().cpu()
        if targets.shape != predicted.shape:
            raise RuntimeError(
                f"Answer token shape mismatch: target={tuple(targets.shape)}, pred={tuple(predicted.shape)}"
            )
        equality = predicted.eq(targets)
        self.answer_correct_tokens += int(equality.sum().item())
        self.answer_total_tokens += int(equality.numel())
        self.answer_exact_sequences += int(bool(equality.all().item()))
        alpha = output.c["alpha"].detach().float().cpu().numpy().reshape(-1)
        delta = output.c["delta_q_language"].detach().float()
        official = output.c["official_queries"].detach().float()
        ratio = float(delta.norm().item() / max(official.norm().item(), 1e-12))
        self.presence_truth.append(truth)
        self.presence_probability.append(probability)
        self.segmentation_presence.append(segmentation_presence)
        self.alpha_values.append(alpha)
        self.delta_query_ratios.append(ratio)
        self.sample_count += 1

    def finalize(self, answer_loss: float) -> Dict[str, Any]:
        if not self.sample_count:
            return {}
        truth = np.stack(self.presence_truth, axis=0)
        probability = np.stack(self.presence_probability, axis=0)
        prediction = (probability >= self.threshold).astype(np.int64)
        segmentation_presence = np.stack(self.segmentation_presence, axis=0)
        tp = np.logical_and(prediction == 1, truth == 1).sum(0).astype(np.float64)
        fp = np.logical_and(prediction == 1, truth == 0).sum(0).astype(np.float64)
        fn = np.logical_and(prediction == 0, truth == 1).sum(0).astype(np.float64)
        precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
        f1 = np.divide(
            2.0 * precision * recall,
            precision + recall,
            out=np.zeros_like(tp),
            where=(precision + recall) > 0,
        )
        ap: list[float] = []
        for class_index in range(self.class_count):
            binary = truth[:, class_index].astype(bool)
            score = np.nan_to_num(
                probability[:, class_index], nan=0.0, posinf=1.0, neginf=0.0
            )
            ap.append(
                float(average_precision_score(binary, score) * 100.0)
                if binary.any()
                else 0.0
            )
        alpha = np.concatenate(self.alpha_values)
        return {
            "presence_exact_match": 100.0 * float(np.all(prediction == truth, axis=1).mean()),
            "presence_macro_precision": 100.0 * float(precision.mean()),
            "presence_macro_recall": 100.0 * float(recall.mean()),
            "presence_macro_f1": 100.0 * float(f1.mean()),
            "presence_precision_per_class": (100.0 * precision).tolist(),
            "presence_recall_per_class": (100.0 * recall).tolist(),
            "presence_f1_per_class": (100.0 * f1).tolist(),
            "presence_ap_per_class": ap,
            "answer_token_accuracy": 100.0
            * float(self.answer_correct_tokens / max(self.answer_total_tokens, 1)),
            "answer_sequence_exact_match": 100.0
            * float(self.answer_exact_sequences / max(self.sample_count, 1)),
            "answer_perplexity": float(math.exp(min(float(answer_loss), 50.0))),
            "c3_d_presence_exact_match": 100.0
            * float(np.all(prediction == segmentation_presence, axis=1).mean()),
            "query_alpha_mean": float(alpha.mean()),
            "query_alpha_min": float(alpha.min()),
            "query_alpha_max": float(alpha.max()),
            "delta_query_ratio_mean": float(np.mean(self.delta_query_ratios)),
        }


def scale_accumulated_gradients(model: ZB3DJointModel, divisor: int) -> None:
    if divisor <= 0:
        raise ValueError("Gradient divisor must be positive.")
    for owner in OWNER_ORDER:
        for item in model.owner_parameters[owner]:
            if item.parameter.grad is not None:
                item.parameter.grad.div_(float(divisor))


def checkpoint_payload(
    model: ZB3DJointModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    update_count: int,
    best: Mapping[str, float],
    best_epochs: Mapping[str, int],
    run_dir: Path,
    config: Mapping[str, Any],
) -> Dict[str, Any]:
    return {
        "schema_version": config["schema_version"],
        "trainable_model": model.trainable_state_dict(),
        "oneformer_buffers": {
            name: value.detach().cpu() for name, value in model.oneformer.named_buffers()
        },
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": int(epoch),
        "update_count": int(update_count),
        "best": dict(best),
        "best_epochs": dict(best_epochs),
        "run_dir": str(run_dir),
        "config": dict(config),
        "config_sha256": stable_config_hash(config),
        "ownership": model.ownership_manifest(),
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all(),
        },
    }


def save_checkpoint(path: Path, **kwargs: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint_payload(**kwargs), temporary)
    temporary.replace(path)


def restore_rng_state(state: Mapping[str, Any] | None) -> None:
    if not state:
        print("[ZB3D] WARNING: legacy checkpoint has no RNG state; resume is not bit-exact.")
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    torch.cuda.set_rng_state_all(state["torch_cuda"])


def save_weight_snapshot(
    path: Path,
    model: ZB3DJointModel,
    epoch: int,
    best: Mapping[str, float],
    best_epochs: Mapping[str, int],
    config: Mapping[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": config["schema_version"],
        "trainable_model": model.trainable_state_dict(),
        "oneformer_buffers": {
            name: value.detach().cpu() for name, value in model.oneformer.named_buffers()
        },
        "epoch": int(epoch),
        "best": dict(best),
        "best_epochs": dict(best_epochs),
        "config_sha256": stable_config_hash(config),
        "ownership": model.ownership_manifest(),
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_oneformer_buffers(model: ZB3DJointModel, buffers: Mapping[str, torch.Tensor]) -> None:
    named = dict(model.oneformer.named_buffers())
    if set(named) != set(buffers):
        raise RuntimeError(
            f"OneFormer buffer mismatch: missing={sorted(set(named)-set(buffers))}, "
            f"unexpected={sorted(set(buffers)-set(named))}"
        )
    with torch.no_grad():
        for name, value in buffers.items():
            named[name].copy_(value.to(device=named[name].device, dtype=named[name].dtype))


def aggregate_metrics(confusion: np.ndarray) -> Dict[str, Any]:
    true_positive = np.diag(confusion).astype(np.float64)
    gt_count = confusion.sum(1).astype(np.float64)
    pred_count = confusion.sum(0).astype(np.float64)
    union = gt_count + pred_count - true_positive
    iou = np.divide(true_positive, union, out=np.zeros_like(true_positive), where=union > 0)
    recall = np.divide(true_positive, gt_count, out=np.zeros_like(true_positive), where=gt_count > 0)
    precision = np.divide(true_positive, pred_count, out=np.zeros_like(true_positive), where=pred_count > 0)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(true_positive),
        where=(precision + recall) > 0,
    )
    total = max(float(confusion.sum()), 1.0)
    return {
        "confusion_matrix": confusion,
        "oa": 100.0 * float(true_positive.sum() / max(confusion.sum(), 1)),
        "macc": 100.0 * float(recall.mean()),
        "miou": 100.0 * float(iou.mean()),
        "defect_miou": 100.0 * float(iou[1]),
        "iou_per_class": (100.0 * iou).tolist(),
        "precision_per_class": (100.0 * precision).tolist(),
        "recall_per_class": (100.0 * recall).tolist(),
        "f1_per_class": (100.0 * f1).tolist(),
        "gt_count": gt_count.astype(np.int64).tolist(),
        "pred_count": pred_count.astype(np.int64).tolist(),
        "gt_ratio_per_class": (100.0 * gt_count / total).tolist(),
        "pred_ratio_per_class": (100.0 * pred_count / total).tolist(),
    }


def print_segmentation_metrics(
    prefix: str,
    metrics: Mapping[str, Any],
    reporting: Mapping[str, Any],
) -> None:
    metrics = add_reported_metrics(metrics, reporting)
    headline = (
        f"{prefix} OA={metrics['oa']:.2f} mAcc={metrics['macc']:.2f} "
        f"mIoU={metrics['miou']:.4f} defect_mIoU={metrics['defect_miou']:.4f} "
        f"defect P/R/F1={metrics['precision_per_class'][1]:.2f}/"
        f"{metrics['recall_per_class'][1]:.2f}/{metrics['f1_per_class'][1]:.2f}"
    )
    if "map" in metrics:
        headline += (
            f" mAP={metrics['map']:.2f} defect_AP={metrics['defect_map']:.2f}"
        )
    print(headline)
    for label, key in (
        ("IoU", "iou_per_class"),
        ("AP", "ap_per_class"),
        ("Precision", "precision_per_class"),
        ("Recall", "recall_per_class"),
        ("F1", "f1_per_class"),
        ("GT ratio", "gt_ratio_per_class"),
        ("Pred ratio", "pred_ratio_per_class"),
    ):
        if key in metrics:
            print(f"{prefix} {label} per class: [{format_values(metrics[key])}]")


def print_auxiliary_metrics(prefix: str, metrics: Mapping[str, Any]) -> None:
    if not metrics:
        return
    print(
        f"{prefix} language | presence exact={metrics['presence_exact_match']:.2f} "
        f"macro P/R/F1={metrics['presence_macro_precision']:.2f}/"
        f"{metrics['presence_macro_recall']:.2f}/{metrics['presence_macro_f1']:.2f} | "
        f"answer token acc={metrics['answer_token_accuracy']:.2f} "
        f"sequence exact={metrics['answer_sequence_exact_match']:.2f} "
        f"ppl={metrics['answer_perplexity']:.3f}"
    )
    print(
        f"{prefix} C3-D presence consistency={metrics['c3_d_presence_exact_match']:.2f} | "
        f"alpha mean/min/max={metrics['query_alpha_mean']:.5f}/"
        f"{metrics['query_alpha_min']:.5f}/{metrics['query_alpha_max']:.5f} | "
        f"deltaQ/Qofficial={metrics['delta_query_ratio_mean']:.5f}"
    )
    for label, key in (
        ("Presence Precision", "presence_precision_per_class"),
        ("Presence Recall", "presence_recall_per_class"),
        ("Presence F1", "presence_f1_per_class"),
        ("Presence AP", "presence_ap_per_class"),
    ):
        print(f"{prefix} {label} per class: [{format_values(metrics[key])}]")


def save_validation_artifacts(
    run_dir: Path,
    epoch: int,
    class_names: list[str],
    metrics: Mapping[str, Any],
) -> None:
    epoch_dir = run_dir / "validation" / f"epoch_{epoch:04d}"
    write_json(epoch_dir / "metrics.json", metrics)
    epoch_dir.mkdir(parents=True, exist_ok=True)
    confusion = np.asarray(metrics["confusion_matrix"], dtype=np.int64)
    with (epoch_dir / "confusion_matrix.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["GT\\Pred", *class_names])
        for class_name, row in zip(class_names, confusion):
            writer.writerow([class_name, *row.tolist()])
    with (epoch_dir / "per_class_metrics.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["class", "IoU", "AP", "Precision", "Recall", "F1", "GT_ratio", "Pred_ratio"]
        )
        for class_index, class_name in enumerate(class_names):
            writer.writerow(
                [
                    class_name,
                    metrics["iou_per_class"][class_index],
                    metrics["ap_per_class"][class_index],
                    metrics["precision_per_class"][class_index],
                    metrics["recall_per_class"][class_index],
                    metrics["f1_per_class"][class_index],
                    metrics["gt_ratio_per_class"][class_index],
                    metrics["pred_ratio_per_class"][class_index],
                ]
            )


def save_training_curves(
    history_path: Path,
    run_dir: Path,
    reporting: Mapping[str, Any],
) -> None:
    rows = read_jsonl(history_path)
    validated = [row for row in rows if row.get("validation")]
    if not validated:
        return
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # plotting must never invalidate a completed epoch
        print(f"[ZB3D] WARNING: training curves were not rendered: {exc}")
        return
    epochs = [int(row["epoch"]) for row in validated]
    figures = run_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for key in ("miou", "defect_miou", "map"):
        axes[0].plot(
            epochs,
            [reported_metric_value(row["validation"], key, reporting) for row in validated],
            marker="o",
            label=key,
        )
    axes[0].set(xlabel="Epoch", ylabel="Percent", title="Validation segmentation metrics")
    axes[0].grid(alpha=0.25)
    axes[0].legend()
    for owner in OWNER_ORDER:
        axes[1].plot(
            [int(row["epoch"]) for row in rows],
            [row["train_losses"][owner] for row in rows],
            label=owner,
        )
    axes[1].set(xlabel="Epoch", ylabel="Loss", title="Training losses")
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(figures / "training_curves.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for key in ("presence_exact_match", "presence_macro_f1", "answer_token_accuracy"):
        axes[0].plot(
            epochs,
            [row["validation"]["auxiliary"][key] for row in validated],
            marker="o",
            label=key,
        )
    axes[0].set(xlabel="Epoch", ylabel="Percent", title="Language supervision")
    axes[0].grid(alpha=0.25)
    axes[0].legend()
    axes[1].plot(
        epochs,
        [row["validation"]["auxiliary"]["query_alpha_mean"] for row in validated],
        marker="o",
        label="alpha",
    )
    axes[1].plot(
        epochs,
        [row["validation"]["auxiliary"]["delta_query_ratio_mean"] for row in validated],
        marker="o",
        label="deltaQ/Qofficial",
    )
    axes[1].set(xlabel="Epoch", title="Language-query residual")
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(figures / "language_curves.png", dpi=180)
    plt.close(fig)


@torch.no_grad()
def validate(
    model: ZB3DJointModel,
    records: list[Dict[str, Any]],
    languages: Mapping[str, Dict[str, Any]],
    max_samples: int,
) -> Dict[str, Any]:
    model.eval()
    reporting = metric_reporting_settings(model.config)
    selected = records[:max_samples] if max_samples > 0 else records
    class_count = model.num_classes
    confusion = np.zeros((class_count, class_count), dtype=np.int64)
    truth_parts: list[np.ndarray] = []
    probability_parts: list[np.ndarray] = []
    loss_sums = {owner: 0.0 for owner in OWNER_ORDER}
    auxiliary = AuxiliaryMetricAccumulator(
        class_count=class_count,
        threshold=float(model.config.get("c3", {}).get("threshold", 0.5)),
    )
    progress = tqdm(selected, desc="Val complete point clouds", dynamic_ncols=True)
    for record in progress:
        sample_id = str(record["sample_id"])
        sample = load_probe_sample(record, class_count)
        use_language_query = bool(
            model.config.get("training", {}).get("use_language_query", True)
        )
        output = model.forward_sample(
            sample,
            languages[sample_id],
            use_language_query=use_language_query,
        )
        truth = sample.labels.numpy().astype(np.int64, copy=False)
        prediction = output.prediction["raw_prediction"].cpu().numpy().astype(np.int64, copy=False)
        probability = np.nan_to_num(
            output.prediction["raw_probability"].float().cpu().numpy(),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        )
        update_confusion(confusion, truth, prediction, class_count)
        truth_parts.append(truth)
        # Keep FP32 scores so AP remains directly comparable with the earlier
        # OneFormer3D/PointNet++/SpUNet experiments; validation has ample host RAM.
        probability_parts.append(probability.astype(np.float32, copy=False))
        auxiliary.update(output, languages[sample_id], prediction)
        for owner in OWNER_ORDER:
            loss_sums[owner] += float(output.losses[owner].item())
        running_metrics = aggregate_metrics(confusion)
        progress.set_postfix(
            mIoU=f"{reported_metric_value(running_metrics, 'miou', reporting):.2f}"
        )

    metrics = aggregate_metrics(confusion)
    truth_all = np.concatenate(truth_parts)
    probability_all = np.concatenate(probability_parts)
    ap = []
    for class_index in range(class_count):
        binary = truth_all == class_index
        ap.append(
            float(average_precision_score(binary, probability_all[:, class_index]) * 100.0)
            if binary.any()
            else 0.0
        )
    auxiliary_metrics = auxiliary.finalize(
        loss_sums[LOSS_ANSWER] / max(len(selected), 1)
    )
    metrics.update(
        {
            "ap_per_class": ap,
            "map": float(np.mean(ap)),
            "defect_map": float(ap[1]),
            "losses": {owner: value / max(len(selected), 1) for owner, value in loss_sums.items()},
            "auxiliary": auxiliary_metrics,
            "presence_f1": float(auxiliary_metrics["presence_macro_f1"]),
            "answer_seq_exact": float(auxiliary_metrics["answer_sequence_exact_match"]),
            "language_score": float(
                0.5 * auxiliary_metrics["presence_macro_f1"]
                + 0.5 * auxiliary_metrics["answer_sequence_exact_match"]
            ),
            "cloud_count": len(selected),
        }
    )
    model.train()
    return metrics


def run_largest_cloud_preflight(
    model: ZB3DJointModel,
    optimizer: torch.optim.Optimizer,
    records: list[Dict[str, Any]],
    languages: Mapping[str, Dict[str, Any]],
    config: Mapping[str, Any],
    sample_count: int,
) -> None:
    count = min(max(int(sample_count), 1), len(records))
    selected = sorted(
        enumerate(records),
        key=lambda item: int(item[1].get("point_count", 0)),
        reverse=True,
    )[:count]
    model.train()
    model.zero_owned_gradients()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(model.device)
    started = time.perf_counter()
    augmentation = config["data"].get("augmentation", {})
    print(f"[ZB3D preflight] Largest {count} complete train clouds; one real optimizer update.")
    for position, (record_index, record) in enumerate(selected, start=1):
        sample_id = str(record["sample_id"])
        sample = load_training_sample(
            record,
            num_classes=model.num_classes,
            seed=int(config["seed"]),
            epoch=1,
            record_index=record_index,
            augmentation=augmentation,
        )
        output = model.forward_sample(
            sample,
            languages[sample_id],
            use_language_query=bool(config["training"].get("use_language_query", True)),
        )
        model.assign_owned_gradients(output.losses)
        print(
            f"[ZB3D preflight] [{position}/{count}] sample={sample_id} "
            f"raw_points={sample.xyz.shape[0]:,} occupied_voxels={output.b1.voxel_metric_xyz.shape[0]:,} "
            f"S/P/A={output.losses[LOSS_SEGMENTATION].item():.5f}/"
            f"{output.losses[LOSS_PRESENCE].item():.5f}/"
            f"{output.losses[LOSS_ANSWER].item():.5f}"
        )
        del output, sample
    scale_accumulated_gradients(model, count)
    gradient_norms = model.clip_owned_gradients(config["training"]["gradient_clip_norms"])
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize(model.device)
    elapsed = time.perf_counter() - started
    allocated = torch.cuda.memory_allocated(model.device) / 2**30
    reserved = torch.cuda.memory_reserved(model.device) / 2**30
    peak = torch.cuda.max_memory_allocated(model.device) / 2**30
    print(
        f"[ZB3D preflight] PASS | elapsed={format_duration(elapsed)} | "
        f"allocated={allocated:.2f} GiB reserved={reserved:.2f} GiB peak={peak:.2f} GiB"
    )
    print(
        "[ZB3D preflight] Gradient norms before clip: "
        + ", ".join(f"{owner}={gradient_norms[owner]:.4f}" for owner in OWNER_ORDER)
    )


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.epochs is not None:
        config["training"]["epochs"] = int(args.epochs)
    if args.official_query_only:
        config["training"]["use_language_query"] = False
    if args.preflight and args.resume:
        raise ValueError("--preflight and --resume cannot be used together.")
    reporting = metric_reporting_settings(config)

    seed = int(config["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for ZB3D joint training.")
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)

    train_records = read_jsonl(Path(config["data"]["train_manifest"]))
    val_records = read_jsonl(Path(config["data"]["val_manifest"]))
    test_records = read_jsonl(Path(config["data"]["test_manifest"]))
    train_languages = language_lookup(Path(config["data"]["train_language"]))
    val_languages = language_lookup(Path(config["data"]["val_language"]))
    test_languages = language_lookup(Path(config["data"]["test_language"]))
    validate_manifest_language_contract("train", train_records, train_languages)
    validate_manifest_language_contract("val", val_records, val_languages)
    validate_manifest_language_contract("test", test_records, test_languages)
    if args.max_train_samples > 0:
        train_records = train_records[: args.max_train_samples]

    train_config = config["training"]
    model = ZB3DJointModel(config, device)
    optimizer = torch.optim.AdamW(
        model.optimizer_groups(
            train_config["learning_rates"], float(train_config["weight_decay"])
        )
    )
    epochs = int(train_config["epochs"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda completed_epochs: max(
            0.0, 1.0 - completed_epochs / float(max(epochs, 1))
        )
        ** float(train_config["scheduler_power"]),
    )
    if args.preflight:
        run_largest_cloud_preflight(
            model,
            optimizer,
            train_records,
            train_languages,
            config,
            args.preflight_samples,
        )
        return

    best = {
        "miou": -1.0,
        "defect_miou": -1.0,
        "map": -1.0,
        "presence_f1": -1.0,
        "answer_seq_exact": -1.0,
        "language_score": -1.0,
    }
    best_epochs = {name: 0 for name in best}
    update_count = 0
    start_epoch = 1
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        run_dir = Path(checkpoint["run_dir"])
        model.load_trainable_state_dict(checkpoint["trainable_model"])
        load_oneformer_buffers(model, checkpoint["oneformer_buffers"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        update_count = int(checkpoint.get("update_count", 0))
        best.update(checkpoint.get("best", {}))
        best_epochs.update(checkpoint.get("best_epochs", {}))
        restore_rng_state(checkpoint.get("rng_state"))
        previous_hash = checkpoint.get("config_sha256")
        current_hash = stable_config_hash(config)
        if previous_hash and previous_hash != current_hash:
            print(
                "[ZB3D] WARNING: current config differs from the checkpoint config; "
                "model/optimizer/scheduler/epoch are restored, current runtime settings are used."
            )
        print(f"[ZB3D] Resumed {args.resume} -> epoch {start_epoch}")
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        mode = "LanguageQuery-LoRA" if train_config.get("use_language_query", True) else "OfficialQuery"
        run_dir = Path(config["outputs"]["run_root"]) / f"ZB3D-CPS3DSeg-{mode}-{stamp}"
        run_dir.mkdir(parents=True, exist_ok=False)
        write_json(run_dir / "config.json", config)
        write_json(run_dir / "parameter_ownership.json", model.ownership_manifest())

    accumulation_steps = int(train_config["accumulation_steps"])
    use_language_query = bool(train_config.get("use_language_query", True))
    augmentation = config["data"].get("augmentation", {})
    trainable_parameters = sum(
        item.parameter.numel() for owner in OWNER_ORDER for item in model.owner_parameters[owner]
    )
    frozen_parameters = sum(
        parameter.numel() for parameter in model.parameters() if not parameter.requires_grad
    )
    print(f"[ZB3D] Run: {run_dir}")
    print(
        f"[ZB3D] Model: OneFormer3D + Qwen3-VL-2B | "
        f"trainable={trainable_parameters:,} frozen={frozen_parameters:,}"
    )
    print(
        f"[ZB3D] Input: complete CPS XYZ; feature=centered normalized XYZ (3 channels); "
        f"voxel={model.voxel_size:g} in normalized coordinates; "
        f"train augmentation={'ON' if augmentation.get('enabled', False) else 'OFF'}"
    )
    print(
        f"[ZB3D] Split: train={len(train_records)}, val={len(val_records)}, "
        f"fixed test={len(test_records)} (test is never run during training)"
    )
    print(
        f"[ZB3D] Batch: physical=1 accumulation={accumulation_steps} "
        f"effective={accumulation_steps}; epochs={epochs}; val_interval={train_config['validation_interval']}"
    )
    print(
        f"[ZB3D] Loss: weighted OneFormer3D Lseg + Lpresence + Lanswer; "
        f"class_weight={model.segmentation_class_weights.detach().cpu().tolist()}"
    )
    print("[ZB3D] FIRE_S=Lseg | FIRE_P=Lpresence | FIRE_A=Lanswer | base Qwen and E are frozen")
    print("[ZB3D] One forward + three strictly targeted backward passes + one accumulated update")
    print(
        f"[ZB3D] Language Query switch={'ON' if use_language_query else 'OFF'} "
        "(OFF is the official OneFormer3D Query control)"
    )

    epoch_times: list[float] = []
    history_path = run_dir / "epoch_history.jsonl"
    for epoch in range(start_epoch, epochs + 1):
        epoch_start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        model.train()
        model.zero_owned_gradients()
        indices = list(range(len(train_records)))
        random.Random(seed + epoch).shuffle(indices)
        losses_sum = {owner: 0.0 for owner in OWNER_ORDER}
        gradient_norm_sums = {owner: 0.0 for owner in OWNER_ORDER}
        gradient_norm_steps = 0
        train_confusion = np.zeros((model.num_classes, model.num_classes), dtype=np.int64)
        train_auxiliary_accumulator = AuxiliaryMetricAccumulator(
            model.num_classes, float(config.get("c3", {}).get("threshold", 0.5))
        )
        micro_count = 0
        progress = tqdm(indices, desc=f"Joint Epoch [{epoch}/{epochs}]", dynamic_ncols=True)
        try:
            for step, record_index in enumerate(progress, start=1):
                record = train_records[record_index]
                sample_id = str(record["sample_id"])
                sample = load_training_sample(
                    record,
                    num_classes=model.num_classes,
                    seed=seed,
                    epoch=epoch,
                    record_index=record_index,
                    augmentation=augmentation,
                )
                output = model.forward_sample(
                    sample,
                    train_languages[sample_id],
                    use_language_query=use_language_query,
                )
                model.assign_owned_gradients(output.losses)
                prediction = (
                    output.prediction["raw_prediction"].detach().cpu().numpy().astype(np.int64)
                )
                truth = sample.labels.numpy().astype(np.int64, copy=False)
                update_confusion(train_confusion, truth, prediction, model.num_classes)
                train_auxiliary_accumulator.update(
                    output, train_languages[sample_id], prediction
                )
                micro_count += 1
                for owner in OWNER_ORDER:
                    losses_sum[owner] += float(output.losses[owner].detach().item())

                should_step = micro_count == accumulation_steps or step == len(indices)
                if should_step:
                    scale_accumulated_gradients(model, micro_count)
                    gradient_norms = model.clip_owned_gradients(
                        train_config["gradient_clip_norms"]
                    )
                    for owner in OWNER_ORDER:
                        gradient_norm_sums[owner] += gradient_norms[owner]
                    gradient_norm_steps += 1
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    update_count += 1
                    micro_count = 0
                running = aggregate_metrics(train_confusion)
                progress.set_postfix(
                    S=f"{losses_sum[LOSS_SEGMENTATION]/step:.4f}",
                    P=f"{losses_sum[LOSS_PRESENCE]/step:.4f}",
                    A=f"{losses_sum[LOSS_ANSWER]/step:.4f}",
                    mIoU=f"{reported_metric_value(running, 'miou', reporting):.2f}",
                    updates=update_count,
                )
                del output, sample
        except Exception:
            model.zero_owned_gradients()
            emergency_path = (
                run_dir / "checkpoint" / f"emergency_epoch_{epoch:04d}_after_step_{step:04d}.pth"
            )
            save_checkpoint(
                emergency_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch - 1,
                update_count=update_count,
                best=best,
                best_epochs=best_epochs,
                run_dir=run_dir,
                config=config,
            )
            print(
                f"[ZB3D] Emergency diagnostic checkpoint: {emergency_path}. "
                "Resume from checkpoint\\latest.pth to replay the interrupted epoch safely."
            )
            raise

        scheduler.step()
        train_seconds = time.perf_counter() - epoch_start
        train_losses = {
            owner: losses_sum[owner] / max(len(indices), 1) for owner in OWNER_ORDER
        }
        train_metrics = aggregate_metrics(train_confusion)
        train_auxiliary = train_auxiliary_accumulator.finalize(
            train_losses[LOSS_ANSWER]
        )
        print_segmentation_metrics(
            f"[ZB3D] Epoch {epoch:03d} train", train_metrics, reporting
        )
        print_auxiliary_metrics(f"[ZB3D] Epoch {epoch:03d} train", train_auxiliary)

        val_seconds = 0.0
        metrics = None
        should_validate = not args.skip_validation and (
            epoch % int(train_config["validation_interval"]) == 0 or epoch == epochs
        )
        if should_validate:
            val_start = time.perf_counter()
            metrics = validate(model, val_records, val_languages, args.max_val_samples)
            val_seconds = time.perf_counter() - val_start
            print_segmentation_metrics(
                f"[ZB3D] Epoch {epoch:03d} val", metrics, reporting
            )
            print_auxiliary_metrics(f"[ZB3D] Epoch {epoch:03d} val", metrics["auxiliary"])
            save_validation_artifacts(
                run_dir,
                epoch,
                list(config["class_names"]),
                add_reported_metrics(metrics, reporting),
            )

        improved: list[tuple[str, str]] = []
        if metrics:
            for metric_name, filename in (
                ("miou", "best_val_miou.pth"),
                ("defect_miou", "best_val_defect_miou.pth"),
                ("map", "best_val_map.pth"),
                ("presence_f1", "best_val_presence_f1.pth"),
                ("answer_seq_exact", "best_val_answer_seq_exact.pth"),
                ("language_score", "best_val_language_score.pth"),
            ):
                if float(metrics[metric_name]) > float(best[metric_name]):
                    best[metric_name] = float(metrics[metric_name])
                    best_epochs[metric_name] = epoch
                    improved.append((metric_name, filename))

        epoch_seconds = time.perf_counter() - epoch_start
        epoch_times.append(epoch_seconds)
        peak_memory = torch.cuda.max_memory_allocated(device) / 2**30
        reserved_memory = torch.cuda.memory_reserved(device) / 2**30
        gradient_norm_average = {
            owner: gradient_norm_sums[owner] / max(gradient_norm_steps, 1)
            for owner in OWNER_ORDER
        }
        history = {
            "epoch": epoch,
            "optimizer_updates": update_count,
            "train_losses": train_losses,
            "train_metrics": add_reported_metrics(train_metrics, reporting),
            "train_auxiliary": train_auxiliary,
            "validation": add_reported_metrics(metrics, reporting) if metrics else None,
            "train_seconds": train_seconds,
            "val_seconds": val_seconds,
            "epoch_seconds": epoch_seconds,
            "gpu_peak_allocated_gib": peak_memory,
            "gpu_reserved_gib": reserved_memory,
            "gradient_norm_before_clip_average": gradient_norm_average,
            "learning_rates": {group["name"]: group["lr"] for group in optimizer.param_groups},
            "best": add_reported_metrics(best, reporting),
            "best_epochs": dict(best_epochs),
        }
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(json_ready(history), ensure_ascii=False) + "\n")
        if metrics:
            save_training_curves(history_path, run_dir, reporting)

        remaining = epochs - epoch
        eta = float(np.mean(epoch_times)) * remaining
        print(
            f"[ZB3D] Epoch {epoch}/{epochs} timing | train {format_duration(train_seconds)} | "
            f"val {format_duration(val_seconds)} | epoch_total {format_duration(epoch_seconds)} | "
            f"avg_epoch {format_duration(float(np.mean(epoch_times)))} | ETA {format_duration(eta)}"
        )
        print(
            f"[ZB3D] GPU peak_allocated={peak_memory:.2f} GiB reserved={reserved_memory:.2f} GiB | "
            + "grad_norm_avg="
            + ",".join(f"{owner}:{gradient_norm_average[owner]:.4f}" for owner in OWNER_ORDER)
        )
        best_display_names = {
            "miou": "mIoU",
            "defect_miou": "defect_mIoU",
            "map": "mAP",
            "presence_f1": "presence_F1",
            "answer_seq_exact": "answer_sequence_exact",
            "language_score": "language_score",
        }
        print(
            "[ZB3D] Best | "
            + " | ".join(
                f"{best_display_names[name]}="
                f"{reported_metric_value(best, name, reporting):.4f}"
                f"@epoch{best_epochs[name]}"
                for name in best
            )
        )

        save_kwargs = dict(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            update_count=update_count,
            best=best,
            best_epochs=best_epochs,
            run_dir=run_dir,
            config=config,
        )
        save_checkpoint(run_dir / "checkpoint" / "latest.pth", **save_kwargs)
        for metric_name, filename in improved:
            save_checkpoint(run_dir / "checkpoint" / filename, **save_kwargs)
            print(
                f"[ZB3D] Saved {filename}: "
                f"{reported_metric_value(best, metric_name, reporting):.4f} "
                f"at epoch {best_epochs[metric_name]}"
            )
        periodic_interval = int(train_config.get("periodic_weights_interval", 0))
        if periodic_interval > 0 and epoch % periodic_interval == 0:
            periodic_path = run_dir / "weights" / f"epoch_{epoch:04d}.pth"
            save_weight_snapshot(
                periodic_path, model, epoch, best, best_epochs, config
            )
            print(f"[ZB3D] Saved periodic lightweight weights: {periodic_path}")


if __name__ == "__main__":
    main()
