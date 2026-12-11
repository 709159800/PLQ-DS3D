from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .constants import CLASS_NAMES, DATA_ROOT, DEFECT_INDICES, POINT_COUNT, VAL_CACHE_ROOT, VAL_INVERSE_ROOT
from .data import align_xyz, read_split
from .metrics import confusion, confusion_metrics


class StreamingAP:
    def __init__(self, classes: int = 5, bins: int = 4096):
        self.classes = classes
        self.bins = bins
        self.positive = np.zeros((classes, bins), dtype=np.int64)
        self.negative = np.zeros((classes, bins), dtype=np.int64)

    def update(self, probability: np.ndarray, target: np.ndarray):
        bins = np.minimum((probability * (self.bins - 1)).astype(np.int64), self.bins - 1)
        for class_id in range(self.classes):
            positive = target == class_id
            self.positive[class_id] += np.bincount(bins[positive, class_id], minlength=self.bins)
            self.negative[class_id] += np.bincount(bins[~positive, class_id], minlength=self.bins)

    def compute(self):
        ap = np.zeros(self.classes, dtype=np.float64)
        for class_id in range(self.classes):
            pos = self.positive[class_id, ::-1]
            neg = self.negative[class_id, ::-1]
            tp = np.cumsum(pos, dtype=np.float64)
            fp = np.cumsum(neg, dtype=np.float64)
            recall = tp / max(float(pos.sum()), 1.0)
            precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
            ap[class_id] = np.sum(np.diff(np.concatenate(([0.0], recall))) * precision) * 100
        return ap


def spatial_blocks(coord: np.ndarray, max_points: int = POINT_COUNT):
    # Match the established PointNAT validation policy: spatially order the
    # complete voxel cloud, then use fixed 24k windows with 50% overlap.  Every
    # window is full length, so no duplicate-point padding enters exact KNN.
    order = np.lexsort((coord[:, 2], coord[:, 1], coord[:, 0]))
    if len(order) <= max_points:
        return [np.resize(order, max_points)]
    stride = max(1, max_points // 2)
    starts = list(range(0, len(order) - max_points + 1, stride))
    final = len(order) - max_points
    if starts[-1] != final:
        starts.append(final)
    return [order[start : start + max_points] for start in starts]


@torch.inference_mode()
def evaluate_full_val(
    model,
    split_root: str | Path,
    device: torch.device,
    limit: int = 0,
    eval_batch_size: int = 15,
):
    relative = read_split(split_root, "val.txt")
    if limit > 0:
        relative = relative[:limit]
    matrix = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    ranking = StreamingAP(len(CLASS_NAMES))
    model.eval()
    for item in tqdm(relative, desc="Val complete raw clouds", dynamic_ncols=True):
        voxel = np.load(Path(VAL_CACHE_ROOT) / item, mmap_mode="r", allow_pickle=False)
        inverse = np.load(Path(VAL_INVERSE_ROOT) / item, mmap_mode="r", allow_pickle=False)
        raw = np.load(Path(DATA_ROOT) / item, mmap_mode="r", allow_pickle=False)
        coord = np.asarray(voxel[:, :3], dtype=np.float32)
        feature = np.asarray(voxel[:, 3:4], dtype=np.float32)
        probability_sum = np.zeros((len(voxel), len(CLASS_NAMES)), dtype=np.float32)
        count = np.zeros(len(voxel), dtype=np.uint16)
        blocks = spatial_blocks(coord)
        for group_start in range(0, len(blocks), eval_batch_size):
            group = blocks[group_start : group_start + eval_batch_size]
            pos_np = np.stack([align_xyz(coord[indices]) for indices in group], axis=0)
            x_np = np.stack([feature[indices].T.copy() for indices in group], axis=0)
            pos = torch.from_numpy(pos_np).to(device)
            x = torch.from_numpy(x_np).to(device)
            probabilities = torch.softmax(model(pos, x), dim=1).transpose(1, 2).float().cpu().numpy()
            for indices, probability in zip(group, probabilities):
                original = min(len(voxel), len(indices))
                valid_indices = indices[:original]
                probability_sum[valid_indices] += probability[:original]
                count[valid_indices] += 1
            del pos, x, probabilities, pos_np, x_np
        if not np.isfinite(probability_sum).all() or np.any(count == 0):
            raise FloatingPointError(f"Invalid complete-cloud probabilities: {item}")
        voxel_probability = probability_sum / np.maximum(count[:, None], 1)
        for start in range(0, len(raw), 1_000_000):
            stop = min(start + 1_000_000, len(raw))
            target = np.asarray(raw[start:stop, 4], dtype=np.int64)
            probability = voxel_probability[np.asarray(inverse[start:stop], dtype=np.int64)]
            prediction = probability.argmax(axis=1)
            matrix += confusion(prediction, target)
            ranking.update(probability, target)
        del probability_sum, count, voxel_probability
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    metrics = confusion_metrics(matrix)
    ap = ranking.compute()
    metrics.update(
        {
            "ap_per_class": ap,
            "map": float(ap.mean()),
            "defect_map": float(ap[DEFECT_INDICES].mean()),
        }
    )
    return metrics
