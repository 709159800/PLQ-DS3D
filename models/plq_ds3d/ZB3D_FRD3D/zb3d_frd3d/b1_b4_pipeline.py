from __future__ import annotations

import csv
import hashlib
import html
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


DEFAULT_CLASS_NAMES = ["Background", "Scratch", "Pit", "Bump", "Stain"]
LABEL_COLOURS = np.asarray(
    [
        [80, 145, 205],
        [224, 84, 72],
    ],
    dtype=np.uint8,
)


@dataclass
class ProbeSample:
    record: Dict[str, Any]
    source_path: Path
    raw_xyz: torch.Tensor
    xyz: torch.Tensor
    luminance: torch.Tensor
    labels: torch.Tensor
    raw_labels: torch.Tensor


@dataclass
class B1Result:
    origin_xyz: torch.Tensor
    xyz_mean: torch.Tensor
    point_raw_features: torch.Tensor
    voxel_coordinates: torch.Tensor
    point_to_voxel: torch.Tensor
    points_per_voxel: torch.Tensor
    voxel_features: torch.Tensor
    voxel_metric_xyz: torch.Tensor
    voxel_labels: torch.Tensor


@dataclass
class B2Result:
    sparse_tensor: Any
    sparse_coordinates: torch.Tensor
    sparse_features: torch.Tensor
    spatial_shape: List[int]
    batch_size: int


@dataclass
class B3Result:
    final_coordinates: torch.Tensor
    final_features: torch.Tensor
    stages: List[Dict[str, torch.Tensor]]


@dataclass
class B4Result:
    anchor_indices: torch.Tensor
    anchor_xyz: torch.Tensor
    anchor_features: torch.Tensor
    neighbor_indices: torch.Tensor
    neighbor_xyz: torch.Tensor
    neighbor_features: torch.Tensor
    relative_xyz: torch.Tensor
    distances_mm: torch.Tensor
    local_input: torch.Tensor
    local_embedding: torch.Tensor
    attention_weights: torch.Tensor
    tokens: torch.Tensor
    valid_mask: torch.Tensor


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def select_manifest_record(
    records: Sequence[Dict[str, Any]],
    sample_id: str = "",
    selection: str = "max_class_diversity",
) -> Dict[str, Any]:
    if sample_id:
        matches = [record for record in records if record.get("sample_id") == sample_id]
        if not matches:
            raise KeyError(f"Sample id not found in manifest: {sample_id}")
        return matches[0]
    if not records:
        raise ValueError("Manifest contains no records.")
    if selection == "max_class_diversity":
        # Prefer the most class-diverse sample, then the smaller sample so the
        # first observable run remains quick and easy to inspect.
        return sorted(
            records,
            key=lambda item: (
                -len(item.get("class_ids_present", [])),
                int(item.get("point_count", 0)),
                str(item.get("sample_id", "")),
            ),
        )[0]
    if selection == "largest":
        return max(records, key=lambda item: int(item.get("point_count", 0)))
    return records[0]


def probe_sample_from_array(record: Dict[str, Any], source_path: Path, array: np.ndarray, num_classes: int) -> ProbeSample:
    """Create the FRD3D point contract: metric XYZ + P1/P99 luminance + label."""
    if array.ndim != 2 or array.shape[1] < 5:
        raise ValueError(f"Expected N x 5 [x,y,z,luminance,label], got {array.shape} from {source_path}")
    if not np.isfinite(array[:, :5]).all():
        raise FloatingPointError(f"Non-finite XYZ/luminance/label input in {source_path}")
    raw_xyz = array[:, :3].astype(np.float32, copy=False)
    luminance = array[:, 3:4].astype(np.float32, copy=False)
    labels = array[:, 4].astype(np.int64, copy=False)
    if labels.min(initial=0) < 0 or labels.max(initial=0) >= num_classes:
        raise ValueError(f"Label outside 0..{num_classes - 1}: {source_path}")
    return ProbeSample(
        record=record,
        source_path=source_path,
        raw_xyz=torch.from_numpy(raw_xyz.copy()),
        xyz=torch.from_numpy(raw_xyz.copy()),
        luminance=torch.from_numpy(luminance.copy()),
        labels=torch.from_numpy(labels.copy()),
        raw_labels=torch.from_numpy(labels.copy()),
    )


def load_probe_sample(record: Dict[str, Any], num_classes: int = 5) -> ProbeSample:
    source_path = Path(record["source_abspath"])
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    array = np.asarray(np.load(source_path, mmap_mode="r", allow_pickle=False), dtype=np.float32)
    return probe_sample_from_array(record, source_path, array, num_classes)


def augment_training_sample(
    sample: ProbeSample,
    *,
    seed: int,
    epoch: int,
    record_index: int,
    x_flip_probability: float = 0.5,
    y_flip_probability: float = 0.5,
    scale_min: float = 0.9,
    scale_max: float = 1.1,
    translation_std: float = 0.005,
) -> ProbeSample:
    """Apply the OneFormer3D-FRD3D metric-space augmentation.

    The random stream is a pure function of ``seed``, ``epoch`` and the stable
    manifest index, so an interrupted epoch can be reproduced exactly.  Labels
    and source files are never modified.  Validation/test callers continue to
    use :func:`load_probe_sample` directly and therefore remain augmentation-free.
    """

    if not 0.0 <= x_flip_probability <= 1.0:
        raise ValueError("x_flip_probability must be in [0, 1].")
    if not 0.0 <= y_flip_probability <= 1.0:
        raise ValueError("y_flip_probability must be in [0, 1].")
    if not 0.0 < scale_min <= scale_max:
        raise ValueError("Expected 0 < scale_min <= scale_max.")
    if translation_std < 0.0:
        raise ValueError("translation_std must be non-negative.")

    rng = np.random.default_rng(int(seed) + int(epoch) * 1_000_003 + int(record_index))
    xyz = sample.xyz.numpy().astype(np.float32, copy=True)
    if rng.random() < float(x_flip_probability):
        xyz[:, 0] *= -1.0
    if rng.random() < float(y_flip_probability):
        xyz[:, 1] *= -1.0
    xyz *= np.float32(rng.uniform(float(scale_min), float(scale_max)))
    if translation_std > 0.0:
        xyz += rng.normal(0.0, float(translation_std), size=(1, 3)).astype(np.float32)
    return ProbeSample(
        record=sample.record,
        source_path=sample.source_path,
        raw_xyz=sample.raw_xyz,
        xyz=torch.from_numpy(xyz),
        luminance=sample.luminance,
        labels=sample.labels,
        raw_labels=sample.raw_labels,
    )


def load_training_sample(
    record: Dict[str, Any],
    *,
    num_classes: int,
    seed: int,
    epoch: int,
    record_index: int,
    augmentation: Optional[Dict[str, Any]] = None,
) -> ProbeSample:
    """Load one deterministic continuous 120k-voxel stripe from the shared cache."""

    source_path = Path(record["source_abspath"])
    array = np.load(source_path, mmap_mode="r", allow_pickle=False)
    count = int(array.shape[0])
    take = min(int(record.get("points_per_crop", 120_000)), count)
    loop_index = int(record.get("loop_index", 0))
    cloud_index = int(record.get("cloud_index", record_index))
    rng = np.random.default_rng(int(seed) + int(epoch) * 10_000_019 + cloud_index * 101 + loop_index)
    center = int(rng.integers(0, count))
    if rng.random() < 0.5 and record.get("index_abspath"):
        with np.load(Path(record["index_abspath"]), allow_pickle=False) as index_data:
            available = [index_data[key] for key in index_data.files if index_data[key].size > 0]
            if available:
                pool = available[int(rng.integers(0, len(available)))]
                center = int(pool[int(rng.integers(0, len(pool)))])
    start = max(0, min(center - take // 2, count - take))
    selected = np.asarray(array[start:start + take], dtype=np.float32).copy()
    sample_record = dict(record)
    sample_record.update({"crop_start": start, "crop_stop": start + take})
    sample = probe_sample_from_array(sample_record, source_path, selected, num_classes)
    settings = dict(augmentation or {})
    if not bool(settings.pop("enabled", True)):
        return sample
    return augment_training_sample(
        sample,
        seed=seed,
        epoch=epoch,
        record_index=record_index,
        **settings,
    )


def run_b1_voxelization(
    sample: ProbeSample,
    voxel_size: float,
    num_classes: int,
) -> B1Result:
    xyz = sample.xyz.float()
    labels = sample.labels.long()
    origin = xyz.amin(dim=0)
    xyz_mean = xyz.mean(dim=0)
    voxel_coordinates_all = torch.floor((xyz - origin) / voxel_size).to(torch.int32)
    unique_coordinates, inverse = torch.unique(
        voxel_coordinates_all, dim=0, sorted=True, return_inverse=True
    )
    voxel_count = unique_coordinates.shape[0]
    counts = torch.bincount(inverse, minlength=voxel_count).float()

    point_raw_features = torch.cat((sample.luminance.float(), xyz - xyz_mean), dim=1)
    voxel_features = torch.zeros((voxel_count, 4), dtype=torch.float32)
    voxel_features.index_add_(0, inverse, point_raw_features)
    voxel_features /= counts[:, None]

    voxel_metric_xyz = torch.zeros((voxel_count, 3), dtype=torch.float32)
    voxel_metric_xyz.index_add_(0, inverse, xyz)
    voxel_metric_xyz /= counts[:, None]

    encoded = inverse.long() * num_classes + labels
    class_count = torch.bincount(
        encoded, minlength=voxel_count * num_classes
    ).reshape(voxel_count, num_classes)
    # Match the FRD3D baseline: exact ties prefer the higher defect id.
    tie_priority = torch.arange(num_classes, dtype=class_count.dtype)
    voxel_labels = (class_count * 10 + tie_priority).argmax(dim=1)

    return B1Result(
        origin_xyz=origin,
        xyz_mean=xyz_mean,
        point_raw_features=point_raw_features,
        voxel_coordinates=unique_coordinates,
        point_to_voxel=inverse,
        points_per_voxel=counts.to(torch.int64),
        voxel_features=voxel_features,
        voxel_metric_xyz=voxel_metric_xyz,
        voxel_labels=voxel_labels,
    )


def import_oneformer_project(project_root: Path):
    project_text = str(project_root)
    if project_text not in sys.path:
        sys.path.insert(0, project_text)
    from oneformer3d_frd3d import model as model_module  # type: ignore

    return model_module


def build_b2_sparse_tensor(
    b1: B1Result,
    model_module: Any,
    device: torch.device,
    min_spatial_shape: int,
) -> B2Result:
    voxel_coordinates = b1.voxel_coordinates.to(device=device, dtype=torch.int32)
    batch_column = torch.zeros(
        (voxel_coordinates.shape[0], 1), device=device, dtype=torch.int32
    )
    sparse_coordinates = torch.cat((batch_column, voxel_coordinates), dim=1)
    sparse_features = b1.voxel_features.to(device=device, dtype=torch.float32)
    spatial_shape_tensor = (
        sparse_coordinates[:, 1:].amax(0).clamp_min(min_spatial_shape - 1) + 1
    )
    spatial_shape = [int(value) for value in spatial_shape_tensor.tolist()]
    sparse = model_module.spconv.SparseConvTensor(
        sparse_features,
        sparse_coordinates,
        spatial_shape,
        1,
    )
    return B2Result(
        sparse_tensor=sparse,
        sparse_coordinates=sparse_coordinates,
        sparse_features=sparse_features,
        spatial_shape=spatial_shape,
        batch_size=1,
    )


def build_b2_sparse_batch(
    b1_items: Sequence[B1Result],
    model_module: Any,
    device: torch.device,
    min_spatial_shape: int,
) -> B2Result:
    """Build one genuine SpConv batch from independently voxelised clouds.

    The leading coordinate column is the sample id inside the physical batch.
    This is the only representation accepted by V2; concatenating features
    while leaving this column at zero would incorrectly merge different clouds.
    """
    if not b1_items:
        raise ValueError("B2 physical batch cannot be empty.")
    coordinate_parts: List[torch.Tensor] = []
    feature_parts: List[torch.Tensor] = []
    for batch_index, b1 in enumerate(b1_items):
        coordinates = b1.voxel_coordinates.to(device=device, dtype=torch.int32)
        batch_column = torch.full(
            (coordinates.shape[0], 1),
            int(batch_index),
            device=device,
            dtype=torch.int32,
        )
        coordinate_parts.append(torch.cat((batch_column, coordinates), dim=1))
        feature_parts.append(b1.voxel_features.to(device=device, dtype=torch.float32))
    sparse_coordinates = torch.cat(coordinate_parts, dim=0)
    sparse_features = torch.cat(feature_parts, dim=0)
    spatial_shape_tensor = (
        sparse_coordinates[:, 1:].amax(0).clamp_min(min_spatial_shape - 1) + 1
    )
    spatial_shape = [int(value) for value in spatial_shape_tensor.tolist()]
    sparse = model_module.spconv.SparseConvTensor(
        sparse_features,
        sparse_coordinates,
        spatial_shape,
        len(b1_items),
    )
    return B2Result(
        sparse_tensor=sparse,
        sparse_coordinates=sparse_coordinates,
        sparse_features=sparse_features,
        spatial_shape=spatial_shape,
        batch_size=len(b1_items),
    )


def load_oneformer_model(
    model_module: Any,
    checkpoint_path: Path,
    device: torch.device,
    num_classes: int,
    voxel_size: float,
    min_spatial_shape: int,
):
    model = model_module.OneFormer3DSemantic(
        num_classes=num_classes,
        voxel_size=voxel_size,
        input_channels=4,
        num_channels=64,
        min_spatial_shape=min_spatial_shape,
    ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    result = model.load_state_dict(state, strict=True)
    model.eval()
    metadata = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_best": checkpoint.get("best"),
        "missing_keys": list(result.missing_keys),
        "unexpected_keys": list(result.unexpected_keys),
    }
    return model, metadata


def _coordinate_key(indices: torch.Tensor, spatial_shape: Sequence[int]) -> torch.Tensor:
    key = indices[:, 0].long()
    for axis, extent in enumerate(spatial_shape, start=1):
        key = key * int(extent) + indices[:, axis].long()
    return key


def run_b3_encoder(model: nn.Module, b2: B2Result) -> B3Result:
    expected_indices = b2.sparse_tensor.indices.clone()
    sparse = model.input_conv(b2.sparse_tensor)
    sparse, returned_blocks = model.unet(sparse)
    sparse = model.output_layer(sparse)

    ordered_features = sparse.features
    if not torch.equal(sparse.indices, expected_indices):
        expected_keys = _coordinate_key(expected_indices, b2.spatial_shape)
        output_keys = _coordinate_key(sparse.indices, b2.spatial_shape)
        sorted_keys, order = output_keys.sort()
        positions = torch.searchsorted(sorted_keys, expected_keys)
        if positions.numel() != expected_keys.numel():
            raise RuntimeError("B3 active-site count differs from B2 input.")
        if not torch.equal(sorted_keys[positions], expected_keys):
            raise RuntimeError("B3 active sites differ from B2 occupied coordinates.")
        ordered_features = sparse.features[order[positions]]

    # SpConvUNet collects blocks from deepest to finest.  Reverse them so the
    # observable report follows S1 (finest) -> S5 (deepest).
    stages: List[Dict[str, torch.Tensor]] = []
    for stage_index, block in enumerate(reversed(returned_blocks), start=1):
        stages.append(
            {
                "name": torch.tensor(stage_index),
                "coordinates": block.indices,
                "features": block.features,
            }
        )
    return B3Result(
        final_coordinates=expected_indices,
        final_features=ordered_features,
        stages=stages,
    )


def deterministic_farthest_point_sampling(points: torch.Tensor, count: int) -> torch.Tensor:
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"Expected V x 3 points, got {tuple(points.shape)}")
    total = points.shape[0]
    if total == 0:
        raise ValueError("Cannot sample anchors from an empty point set.")
    selected_count = min(int(count), total)
    centroid = points.mean(dim=0, keepdim=True)
    farthest = ((points - centroid) ** 2).sum(dim=1).argmax()
    selected = torch.empty(selected_count, dtype=torch.long, device=points.device)
    minimum_distance = torch.full(
        (total,), float("inf"), dtype=points.dtype, device=points.device
    )
    for index in range(selected_count):
        selected[index] = farthest
        anchor = points[farthest].unsqueeze(0)
        distance = ((points - anchor) ** 2).sum(dim=1)
        minimum_distance = torch.minimum(minimum_distance, distance)
        farthest = minimum_distance.argmax()
    return selected


class CoordinatePreservingTokenPool(nn.Module):
    """B4: aggregate local sparse features without discarding metric XYZ."""

    def __init__(
        self,
        input_dim: int = 64,
        token_dim: int = 256,
        anchor_count: int = 1024,
        neighbor_count: int = 32,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.token_dim = int(token_dim)
        self.anchor_count = int(anchor_count)
        self.neighbor_count = int(neighbor_count)
        self.local_mlp = nn.Sequential(
            nn.Linear(self.input_dim + 4, self.token_dim),
            nn.GELU(),
            nn.LayerNorm(self.token_dim),
            nn.Linear(self.token_dim, self.token_dim),
            nn.GELU(),
        )
        self.attention = nn.Sequential(
            nn.Linear(self.token_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.anchor_projection = nn.Linear(self.input_dim, self.token_dim)
        self.output_norm = nn.LayerNorm(self.token_dim)

    def forward(self, metric_xyz: torch.Tensor, features: torch.Tensor) -> B4Result:
        if metric_xyz.shape[0] != features.shape[0]:
            raise ValueError("B4 XYZ/feature row count mismatch.")
        if features.shape[1] != self.input_dim:
            raise ValueError(
                f"B4 expected {self.input_dim} feature channels, got {features.shape[1]}"
            )
        anchor_indices_valid = deterministic_farthest_point_sampling(
            metric_xyz, self.anchor_count
        )
        valid_count = anchor_indices_valid.shape[0]
        if valid_count < self.anchor_count:
            padding = anchor_indices_valid.new_zeros(self.anchor_count - valid_count)
            anchor_indices = torch.cat((anchor_indices_valid, padding), dim=0)
        else:
            anchor_indices = anchor_indices_valid
        valid_mask = torch.arange(
            self.anchor_count, device=metric_xyz.device
        ) < valid_count

        anchor_xyz = metric_xyz[anchor_indices]
        anchor_features = features[anchor_indices]
        distances_all = torch.cdist(anchor_xyz.float(), metric_xyz.float())
        k = min(self.neighbor_count, metric_xyz.shape[0])
        distances_mm, neighbor_indices = torch.topk(
            distances_all, k=k, dim=1, largest=False, sorted=True
        )
        if k < self.neighbor_count:
            index_pad = neighbor_indices[:, -1:].expand(-1, self.neighbor_count - k)
            distance_pad = distances_mm[:, -1:].expand(-1, self.neighbor_count - k)
            neighbor_indices = torch.cat((neighbor_indices, index_pad), dim=1)
            distances_mm = torch.cat((distances_mm, distance_pad), dim=1)

        neighbor_xyz = metric_xyz[neighbor_indices]
        neighbor_features = features[neighbor_indices]
        relative_xyz = neighbor_xyz - anchor_xyz[:, None, :]
        # Normalise local geometry by each neighbourhood radius for stable MLP
        # inputs, while retaining the unnormalised millimetre values in output.
        radius = distances_mm[:, -1:].clamp_min(1e-6)
        relative_normalized = relative_xyz / radius[:, :, None]
        distance_normalized = distances_mm / radius
        local_input = torch.cat(
            (neighbor_features, relative_normalized, distance_normalized[:, :, None]),
            dim=2,
        )
        local_embedding = self.local_mlp(local_input)
        attention_logits = self.attention(local_embedding).squeeze(-1)
        attention_weights = torch.softmax(attention_logits, dim=1)
        pooled = torch.sum(attention_weights[:, :, None] * local_embedding, dim=1)
        tokens = self.output_norm(pooled + self.anchor_projection(anchor_features))
        tokens = tokens * valid_mask[:, None]

        return B4Result(
            anchor_indices=anchor_indices,
            anchor_xyz=anchor_xyz,
            anchor_features=anchor_features,
            neighbor_indices=neighbor_indices,
            neighbor_xyz=neighbor_xyz,
            neighbor_features=neighbor_features,
            relative_xyz=relative_xyz,
            distances_mm=distances_mm,
            local_input=local_input,
            local_embedding=local_embedding,
            attention_weights=attention_weights,
            tokens=tokens,
            valid_mask=valid_mask,
        )


def tensor_statistics(tensor: torch.Tensor) -> Dict[str, Any]:
    detached = tensor.detach()
    result: Dict[str, Any] = {
        "shape": list(detached.shape),
        "dtype": str(detached.dtype).replace("torch.", ""),
        "device": str(detached.device),
        "nan_count": int(torch.isnan(detached).sum().item())
        if detached.is_floating_point()
        else 0,
        "inf_count": int(torch.isinf(detached).sum().item())
        if detached.is_floating_point()
        else 0,
    }
    if detached.numel():
        values = detached.float()
        result.update(
            {
                "min": float(values.min().item()),
                "max": float(values.max().item()),
                "mean": float(values.mean().item()),
                "std": float(values.std(unbiased=False).item()),
            }
        )
    return result


def json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.detach().cpu().item()
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    return value


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_ready(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def write_csv(path: Path, headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(rows)


def write_ascii_ply(path: Path, xyz: np.ndarray, colours: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    xyz = np.asarray(xyz, dtype=np.float32)
    colours = np.asarray(colours, dtype=np.uint8)
    if xyz.shape != colours.shape or xyz.shape[1] != 3:
        raise ValueError(f"PLY XYZ/colour mismatch: {xyz.shape}, {colours.shape}")
    with path.open("w", encoding="ascii", newline="\n") as handle:
        handle.write("ply\nformat ascii 1.0\n")
        handle.write(f"element vertex {xyz.shape[0]}\n")
        handle.write("property float x\nproperty float y\nproperty float z\n")
        handle.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        handle.write("end_header\n")
        for point, colour in zip(xyz, colours):
            handle.write(
                f"{point[0]:.7g} {point[1]:.7g} {point[2]:.7g} "
                f"{int(colour[0])} {int(colour[1])} {int(colour[2])}\n"
            )


def pca_colours(features: np.ndarray) -> np.ndarray:
    from sklearn.decomposition import PCA

    features = np.asarray(features, dtype=np.float32)
    projected = PCA(n_components=3, random_state=42).fit_transform(features)
    low = np.percentile(projected, 1, axis=0)
    high = np.percentile(projected, 99, axis=0)
    scaled = (projected - low) / np.maximum(high - low, 1e-6)
    return np.clip(scaled * 255.0, 0, 255).astype(np.uint8)


def save_top_view(
    path: Path,
    xyz: np.ndarray,
    colours: np.ndarray,
    title: str,
    point_size: float = 2.0,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(9, 7), dpi=160)
    axis.scatter(xyz[:, 0], xyz[:, 1], c=colours / 255.0, s=point_size, linewidths=0)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("X (mm)")
    axis.set_ylabel("Y (mm)")
    axis.set_title(title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_html_report(path: Path, run_summary: Dict[str, Any]) -> None:
    stage_rows = []
    for stage_name, summary in run_summary.get("stages", {}).items():
        status = summary.get("status", "NOT RUN")
        details = html.escape(json.dumps(json_ready(summary), ensure_ascii=False, indent=2))
        stage_rows.append(
            f"<section><h2>{html.escape(stage_name)} — {html.escape(status)}</h2>"
            f"<pre>{details}</pre></section>"
        )
    images = []
    for relative in run_summary.get("images", []):
        images.append(
            f"<figure><img src='{html.escape(relative)}' alt='{html.escape(relative)}'>"
            f"<figcaption>{html.escape(relative)}</figcaption></figure>"
        )
    file_links = []
    for artifact in sorted(
        (item for item in path.parent.rglob("*") if item.is_file()),
        key=lambda item: str(item).lower(),
    ):
        if artifact == path:
            continue
        relative = artifact.relative_to(path.parent).as_posix()
        file_links.append(
            f"<li><a href='{html.escape(relative)}'>{html.escape(relative)}</a> "
            f"({artifact.stat().st_size / 1024:.1f} KiB)</li>"
        )
    csv_previews = []
    for csv_path in sorted(path.parent.rglob("*.csv"), key=lambda item: str(item).lower()):
        lines = csv_path.read_text(encoding="utf-8-sig").splitlines()[:6]
        relative = csv_path.relative_to(path.parent).as_posix()
        csv_previews.append(
            f"<section><h3>{html.escape(relative)}</h3>"
            f"<pre>{html.escape(chr(10).join(lines))}</pre></section>"
        )
    document = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>ZB3D B1-B4 Probe</title>
<style>
body{{font-family:Segoe UI,Microsoft YaHei,sans-serif;margin:32px;background:#f5f8fc;color:#17253a}}
h1{{color:#1f5f91}} section{{background:white;border:1px solid #cdd9e8;border-radius:10px;padding:18px;margin:18px 0}}
pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#eef4fb;padding:14px;border-radius:8px}}
.gallery{{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:16px}}
figure{{background:white;padding:12px;border-radius:10px;border:1px solid #cdd9e8}} img{{width:100%;height:auto}}
</style></head><body>
<h1>ZB3D FRD3D：B1–B4可观测通路报告</h1>
<p><b>总体状态：</b>{html.escape(str(run_summary.get('status', 'UNKNOWN')))}</p>
<p><b>样本：</b>{html.escape(str(run_summary.get('sample_id', '')))}</p>
<p><b>源文件：</b>{html.escape(str(run_summary.get('source_path', '')))}</p>
{''.join(stage_rows)}
<h2>可视化</h2><div class="gallery">{''.join(images)}</div>
<h2>真实CSV前六行</h2>{''.join(csv_previews)}
<h2>全部审计文件</h2><ul>{''.join(file_links)}</ul>
</body></html>"""
    path.write_text(document, encoding="utf-8")


def assert_finite(name: str, tensor: torch.Tensor) -> None:
    if tensor.is_floating_point() and not torch.isfinite(tensor).all():
        raise FloatingPointError(f"{name} contains NaN or Inf.")


def label_histogram(labels: torch.Tensor, class_names: Sequence[str]) -> Dict[str, int]:
    counts = torch.bincount(labels.long().cpu(), minlength=len(class_names))
    return {name: int(counts[index].item()) for index, name in enumerate(class_names)}


def neighbour_attention_plot(path: Path, weights: np.ndarray) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(10, 4), dpi=160)
    axis.bar(np.arange(weights.shape[0]), weights, color="#5b78d1")
    axis.set_xlabel("Neighbour rank")
    axis.set_ylabel("Attention weight")
    axis.set_title("B4 anchor 0 neighbourhood attention")
    axis.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def human_duration_seconds(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.2f}s"
    minutes, seconds = divmod(seconds, 60)
    return f"{int(minutes)}m {seconds:.1f}s"

