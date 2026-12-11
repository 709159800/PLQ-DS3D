from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


DEFAULT_CLASS_NAMES = ["Background", "Defect"]


@dataclass
class InstanceRecord:
    instance_id: int
    class_id: int
    class_name: str
    point_count: int
    mean_confidence: float
    min_confidence: float
    max_confidence: float
    centroid_xyz_mm: List[float]
    point_indices: List[int]


@dataclass
class MeasurementRecord:
    instance_id: int
    class_id: int
    class_name: str
    point_count: int
    mean_confidence: float
    centroid_xyz_mm: List[float]
    length_mm: float
    width_mm: float
    area_mm2: float
    max_depth_mm: float
    max_height_mm: float
    mean_signed_distance_mm: float
    depression_volume_mm3: float
    protrusion_volume_mm3: float
    dominant_relief: str
    reference_ring_points: int
    plane_coefficients_z_ax_by_c: List[float]
    plane_rmse_mm: float


def _finite(name: str, value: np.ndarray) -> None:
    if not np.isfinite(value).all():
        raise FloatingPointError(f"Non-finite array in {name}: shape={value.shape}")


def validate_d_output(
    raw_xyz: np.ndarray,
    raw_prediction: np.ndarray,
    raw_probability: np.ndarray,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
) -> Dict[str, Any]:
    xyz = np.asarray(raw_xyz, dtype=np.float32)
    prediction = np.asarray(raw_prediction, dtype=np.int64)
    probability = np.asarray(raw_probability, dtype=np.float32)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"raw_xyz must be [N,3], got {xyz.shape}")
    if prediction.shape != (xyz.shape[0],):
        raise ValueError(f"raw_prediction must be [N], got {prediction.shape}")
    if probability.shape != (xyz.shape[0], len(class_names)):
        raise ValueError(
            f"raw_probability must be [N,{len(class_names)}], got {probability.shape}"
        )
    _finite("raw_xyz", xyz)
    _finite("raw_probability", probability)
    if prediction.size and (prediction.min() < 0 or prediction.max() >= len(class_names)):
        raise ValueError("raw_prediction contains an out-of-range class id")
    if probability.size and (probability.min() < 0.0 or probability.max() > 1.0 + 1e-5):
        raise ValueError("raw_probability is outside [0,1]")
    row_sum = probability.sum(axis=1)
    return {
        "status": "PASS",
        "raw_xyz_shape": list(xyz.shape),
        "raw_prediction_shape": list(prediction.shape),
        "raw_probability_shape": list(probability.shape),
        "class_count": len(class_names),
        "probability_min": float(probability.min(initial=0.0)),
        "probability_max": float(probability.max(initial=0.0)),
        "probability_row_sum_mean": float(row_sum.mean()) if row_sum.size else 0.0,
        "note": "OneFormer3D semantic masks use independent sigmoid scores; rows need not sum to 1.",
    }


def build_class_inventory(
    prediction: np.ndarray,
    probability: np.ndarray,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
) -> List[Dict[str, Any]]:
    prediction = np.asarray(prediction, dtype=np.int64)
    probability = np.asarray(probability, dtype=np.float32)
    total = max(int(prediction.size), 1)
    inventory: List[Dict[str, Any]] = []
    for class_id, class_name in enumerate(class_names):
        mask = prediction == class_id
        count = int(mask.sum())
        scores = probability[mask, class_id]
        inventory.append(
            {
                "class_id": class_id,
                "class_name": str(class_name),
                "point_count": count,
                "point_ratio_percent": 100.0 * count / total,
                "mean_class_probability": float(scores.mean()) if scores.size else 0.0,
                "present": bool(count > 0),
            }
        )
    return inventory


def _component_labels(xy: np.ndarray, radius: float) -> Tuple[int, np.ndarray]:
    count = int(xy.shape[0])
    if count == 0:
        return 0, np.empty(0, dtype=np.int32)
    pairs = cKDTree(xy).query_pairs(float(radius), output_type="ndarray")
    if pairs.size:
        rows = np.concatenate((pairs[:, 0], pairs[:, 1], np.arange(count)))
        cols = np.concatenate((pairs[:, 1], pairs[:, 0], np.arange(count)))
    else:
        rows = np.arange(count)
        cols = np.arange(count)
    graph = coo_matrix(
        (np.ones(rows.shape[0], dtype=np.uint8), (rows, cols)),
        shape=(count, count),
    )
    return connected_components(graph, directed=False, return_labels=True)


def extract_class_instances(
    xyz: np.ndarray,
    prediction: np.ndarray,
    probability: np.ndarray,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    radius_mm: float = 0.09,
    min_points: int = 5,
) -> Tuple[np.ndarray, List[InstanceRecord], Dict[str, Any]]:
    xyz = np.asarray(xyz, dtype=np.float32)
    prediction = np.asarray(prediction, dtype=np.int64)
    probability = np.asarray(probability, dtype=np.float32)
    instance_id_per_point = np.zeros(prediction.shape[0], dtype=np.int32)
    records: List[InstanceRecord] = []
    discarded_components: List[Dict[str, int]] = []
    next_id = 1
    for class_id, class_name in enumerate(class_names):
        if class_id == 0:
            continue
        class_indices = np.flatnonzero(prediction == class_id)
        if class_indices.size == 0:
            continue
        component_count, component_labels = _component_labels(
            xyz[class_indices, :2], radius_mm
        )
        component_sizes = np.bincount(component_labels, minlength=component_count)
        order = sorted(range(component_count), key=lambda item: (-int(component_sizes[item]), item))
        for component_id in order:
            local = np.flatnonzero(component_labels == component_id)
            global_indices = class_indices[local]
            if global_indices.size < int(min_points):
                discarded_components.append(
                    {
                        "class_id": int(class_id),
                        "component_points": int(global_indices.size),
                    }
                )
                continue
            scores = probability[global_indices, class_id]
            instance_id_per_point[global_indices] = next_id
            records.append(
                InstanceRecord(
                    instance_id=next_id,
                    class_id=int(class_id),
                    class_name=str(class_name),
                    point_count=int(global_indices.size),
                    mean_confidence=float(scores.mean()),
                    min_confidence=float(scores.min()),
                    max_confidence=float(scores.max()),
                    centroid_xyz_mm=xyz[global_indices].mean(axis=0).astype(float).tolist(),
                    point_indices=global_indices.astype(int).tolist(),
                )
            )
            next_id += 1
    audit = {
        "radius_mm": float(radius_mm),
        "min_points": int(min_points),
        "instance_count": len(records),
        "assigned_defect_points": int((instance_id_per_point > 0).sum()),
        "unassigned_small_component_points": int(
            ((prediction > 0) & (instance_id_per_point == 0)).sum()
        ),
        "discarded_components": discarded_components,
    }
    return instance_id_per_point, records, audit


def _robust_plane(xyz: np.ndarray, iterations: int = 8) -> Tuple[np.ndarray, float]:
    if xyz.shape[0] < 3:
        raise ValueError("At least three reference points are required to fit a plane")
    design = np.column_stack((xyz[:, 0], xyz[:, 1], np.ones(xyz.shape[0])))
    target = xyz[:, 2]
    weights = np.ones(xyz.shape[0], dtype=np.float64)
    beta = np.zeros(3, dtype=np.float64)
    for _ in range(int(iterations)):
        root = np.sqrt(weights)
        beta = np.linalg.lstsq(design * root[:, None], target * root, rcond=None)[0]
        residual = target - design @ beta
        median = np.median(residual)
        scale = 1.4826 * np.median(np.abs(residual - median)) + 1e-9
        normalized = np.abs(residual - median) / (1.345 * scale)
        weights = np.where(normalized <= 1.0, 1.0, 1.0 / np.maximum(normalized, 1e-9))
    residual = target - design @ beta
    rmse = float(np.sqrt(np.mean(np.square(residual))))
    return beta, rmse


def estimate_global_cell_area(xyz: np.ndarray, sample_limit: int = 20000) -> Dict[str, float]:
    xyz = np.asarray(xyz, dtype=np.float32)
    if xyz.shape[0] < 2:
        return {"median_nearest_xy_mm": 0.0, "cell_area_mm2": 0.0}
    if xyz.shape[0] > int(sample_limit):
        indices = np.linspace(0, xyz.shape[0] - 1, int(sample_limit), dtype=np.int64)
        xy = xyz[indices, :2]
    else:
        xy = xyz[:, :2]
    distance, _ = cKDTree(xy).query(xy, k=2)
    nearest = distance[:, 1]
    nearest = nearest[np.isfinite(nearest) & (nearest > 1e-9)]
    pitch = float(np.median(nearest)) if nearest.size else 0.0
    return {"median_nearest_xy_mm": pitch, "cell_area_mm2": pitch * pitch}


def _oriented_spans(xy: np.ndarray) -> Tuple[float, float]:
    if xy.shape[0] <= 1:
        return 0.0, 0.0
    centred = xy - xy.mean(axis=0, keepdims=True)
    covariance = centred.T @ centred / max(xy.shape[0] - 1, 1)
    _, vectors = np.linalg.eigh(covariance)
    projection = centred @ vectors
    spans = np.ptp(projection, axis=0)
    return float(max(spans)), float(min(spans))


def measure_instances(
    xyz: np.ndarray,
    prediction: np.ndarray,
    instances: Sequence[InstanceRecord],
    coordinate_scale: Sequence[float] = (1.0, 1.0, 1.0),
    ring_inner_mm: float = 0.06,
    ring_outer_mm: float = 0.35,
    min_ring_points: int = 80,
) -> Tuple[List[MeasurementRecord], Dict[str, Any]]:
    scale = np.asarray(coordinate_scale, dtype=np.float64)
    if scale.shape != (3,) or np.any(scale <= 0):
        raise ValueError("coordinate_scale must contain three positive values")
    metric_xyz = np.asarray(xyz, dtype=np.float64) * scale[None, :]
    prediction = np.asarray(prediction, dtype=np.int64)
    background_indices = np.flatnonzero(prediction == 0)
    background = metric_xyz[background_indices]
    if background.shape[0] < min_ring_points:
        raise ValueError("Insufficient predicted Background points for local plane fitting")
    cell = estimate_global_cell_area(metric_xyz)
    cell_area = max(float(cell["cell_area_mm2"]), 1e-12)
    measurements: List[MeasurementRecord] = []
    for record in instances:
        indices = np.asarray(record.point_indices, dtype=np.int64)
        points = metric_xyz[indices]
        xy = points[:, :2]
        low = xy.min(axis=0) - float(ring_outer_mm)
        high = xy.max(axis=0) + float(ring_outer_mm)
        box_mask = np.all((background[:, :2] >= low) & (background[:, :2] <= high), axis=1)
        candidates = background[box_mask]
        if candidates.shape[0]:
            distance, _ = cKDTree(xy).query(candidates[:, :2], k=1)
            ring = candidates[
                (distance >= float(ring_inner_mm)) & (distance <= float(ring_outer_mm))
            ]
        else:
            ring = candidates
        if ring.shape[0] < int(min_ring_points):
            centre = xy.mean(axis=0)
            distance = np.linalg.norm(background[:, :2] - centre[None, :], axis=1)
            nearest = np.argsort(distance)[: max(int(min_ring_points), 3)]
            ring = background[nearest]
        plane, rmse = _robust_plane(ring)
        reference_z = plane[0] * points[:, 0] + plane[1] * points[:, 1] + plane[2]
        signed = (points[:, 2] - reference_z) / math.sqrt(
            plane[0] * plane[0] + plane[1] * plane[1] + 1.0
        )
        depression = np.clip(-signed, 0.0, None)
        protrusion = np.clip(signed, 0.0, None)
        length, width = _oriented_spans(xy)
        depth = float(depression.max(initial=0.0))
        height = float(protrusion.max(initial=0.0))
        dominant = "depression" if depression.sum() >= protrusion.sum() else "protrusion"
        measurements.append(
            MeasurementRecord(
                instance_id=record.instance_id,
                class_id=record.class_id,
                class_name=record.class_name,
                point_count=record.point_count,
                mean_confidence=record.mean_confidence,
                centroid_xyz_mm=(points.mean(axis=0)).astype(float).tolist(),
                length_mm=length,
                width_mm=width,
                area_mm2=float(record.point_count * cell_area),
                max_depth_mm=depth,
                max_height_mm=height,
                mean_signed_distance_mm=float(signed.mean()),
                depression_volume_mm3=float(depression.sum() * cell_area),
                protrusion_volume_mm3=float(protrusion.sum() * cell_area),
                dominant_relief=dominant,
                reference_ring_points=int(ring.shape[0]),
                plane_coefficients_z_ax_by_c=plane.astype(float).tolist(),
                plane_rmse_mm=rmse,
            )
        )
    audit = {
        "coordinate_scale_xyz": scale.astype(float).tolist(),
        "calibration_status": "PROVISIONAL_theta_cal_x",
        "ring_inner_mm": float(ring_inner_mm),
        "ring_outer_mm": float(ring_outer_mm),
        "min_ring_points": int(min_ring_points),
        **cell,
    }
    return measurements, audit


def build_evidence(
    cloud_id: str,
    class_inventory: Sequence[Dict[str, Any]],
    measurements: Sequence[MeasurementRecord],
    metrics: Optional[Dict[str, Any]],
    d_summary: Dict[str, Any],
    c3_output: Optional[Dict[str, Any]],
    c4_output: Optional[Dict[str, Any]],
    files: Dict[str, str],
    metrology_audit: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "schema_version": "zb3d-evidence-v1",
        "cloud_id": cloud_id,
        "authority": {
            "segmentation": "D/E1/E2",
            "instances": "E3 deterministic geometry",
            "measurements": "E4 deterministic metrology",
            "c3_c4_role": "auxiliary; cannot override segmentation or measurements",
        },
        "segmentation": {
            "mode": d_summary.get("mode"),
            "class_inventory": list(class_inventory),
            "metrics_available": bool(metrics),
            "metrics": metrics,
        },
        "instances": [asdict(item) for item in measurements],
        "metrology": metrology_audit,
        "semantic_auxiliary": {
            "c3_presence": c3_output,
            "c4_scene_answer": c4_output,
            "warning": "Current C structure probe is not jointly trained; D/E facts remain authoritative.",
        },
        "files": files,
    }


def compact_evidence_for_prompt(evidence: Dict[str, Any]) -> Dict[str, Any]:
    inventory = [
        {
            "class_id": item["class_id"],
            "class_name": item["class_name"],
            "point_count": item["point_count"],
            "ratio_percent": round(float(item["point_ratio_percent"]), 6),
        }
        for item in evidence["segmentation"]["class_inventory"]
    ]
    instances = []
    for item in evidence["instances"]:
        instances.append(
            {
                "instance_id": item["instance_id"],
                "class_name": item["class_name"],
                "point_count": item["point_count"],
                "confidence": round(float(item["mean_confidence"]), 6),
                "length_mm": round(float(item["length_mm"]), 6),
                "width_mm": round(float(item["width_mm"]), 6),
                "area_mm2": round(float(item["area_mm2"]), 6),
                "max_depth_mm": round(float(item["max_depth_mm"]), 6),
                "max_height_mm": round(float(item["max_height_mm"]), 6),
                "depression_volume_mm3": round(float(item["depression_volume_mm3"]), 6),
                "protrusion_volume_mm3": round(float(item["protrusion_volume_mm3"]), 6),
                "dominant_relief": item["dominant_relief"],
            }
        )
    return {
        "cloud_id": evidence["cloud_id"],
        "class_inventory": inventory,
        "instances": instances,
        "calibration_status": evidence["metrology"].get("calibration_status"),
        "coordinate_unit": evidence["metrology"].get("coordinate_unit", "mm"),
    }


def _format_instance(item: Dict[str, Any], unit: str = "mm") -> str:
    volume_key = (
        "depression_volume_mm3"
        if item.get("dominant_relief") == "depression"
        else "protrusion_volume_mm3"
    )
    return (
        f"instance {item['instance_id']} ({item['class_name']}) with depth "
        f"{float(item['max_depth_mm']):.6f} {unit}, height {float(item['max_height_mm']):.6f} {unit}, "
        f"length {float(item['length_mm']):.6f} {unit}, width {float(item['width_mm']):.6f} {unit}, "
        f"area {float(item['area_mm2']):.6f} {unit}^2, and "
        f"{item.get('dominant_relief', 'signed')} volume {float(item[volume_key]):.6f} {unit}^3"
    )


def reference_answer(
    question: str,
    evidence: Dict[str, Any],
    focus_instance_id: Optional[int] = None,
) -> Tuple[str, Optional[int], List[str]]:
    q = question.lower()
    unit = str(evidence.get("metrology", {}).get("coordinate_unit", "mm"))
    inventory = evidence["segmentation"]["class_inventory"]
    instances = list(evidence["instances"])
    present = [item["class_name"] for item in inventory if item["point_count"] > 0]
    defects = [name for name in present if name.lower() != "background"]
    by_id = {int(item["instance_id"]): item for item in instances}
    explicit = None
    for instance_id in by_id:
        if f"instance {instance_id}" in q or f"defect {instance_id}" in q:
            explicit = instance_id
            break
    selected_id = explicit if explicit is not None else focus_instance_id
    if "categor" in q or "defects are present" in q or "what defects" in q:
        if defects:
            sentence = "Background is present. The detected defect categories are " + ", ".join(defects) + "."
        else:
            sentence = "Only Background is present; no defect category is detected."
        return sentence, selected_id, [name for name in defects]
    if "how many" in q and ("instance" in q or "defect" in q):
        sentence = f"There are {len(instances)} detected defect instances."
        return sentence, selected_id, [str(len(instances))]
    if "deepest" in q or ("maximum" in q and "depth" in q):
        if not instances:
            return "No defect instance is available for depth comparison.", None, ["No defect"]
        item = max(instances, key=lambda value: float(value["max_depth_mm"]))
        sentence = "The deepest detected defect is " + _format_instance(item, unit) + "."
        required = [
            item["class_name"],
            f"{float(item['max_depth_mm']):.6f}",
        ]
        if "volume" in q:
            volume_key = (
                "depression_volume_mm3"
                if item.get("dominant_relief") == "depression"
                else "protrusion_volume_mm3"
            )
            required.append(f"{float(item[volume_key]):.6f}")
        return sentence, int(item["instance_id"]), required
    if selected_id in by_id and any(
        token in q for token in ("its", "it ", "size", "dimension", "volume", "length", "width", "area", "depth")
    ):
        item = by_id[int(selected_id)]
        if "volume" in q:
            volume_key = (
                "depression_volume_mm3"
                if item.get("dominant_relief") == "depression"
                else "protrusion_volume_mm3"
            )
            value = float(item[volume_key])
            sentence = f"Its {item['dominant_relief']} volume is {value:.6f} {unit}^3."
            required = [f"{value:.6f}"]
        elif "length" in q or "width" in q:
            sentence = (
                f"Its length is {float(item['length_mm']):.6f} {unit} and its width is "
                f"{float(item['width_mm']):.6f} {unit}."
            )
            required = [
                f"{float(item['length_mm']):.6f}",
                f"{float(item['width_mm']):.6f}",
            ]
        elif "area" in q:
            sentence = f"Its segmented area is {float(item['area_mm2']):.6f} {unit}^2."
            required = [f"{float(item['area_mm2']):.6f}"]
        elif "depth" in q:
            sentence = f"Its maximum depth is {float(item['max_depth_mm']):.6f} {unit}."
            required = [f"{float(item['max_depth_mm']):.6f}"]
        else:
            sentence = "The referenced defect is " + _format_instance(item, unit) + "."
            required = [item["class_name"]]
        return sentence, int(selected_id), required
    if instances:
        summaries = "; ".join(_format_instance(item, unit) for item in instances)
        sentence = f"The cloud contains {len(instances)} defect instances: {summaries}."
    else:
        sentence = "No defect instance is detected in this point cloud."
    return sentence, selected_id, [str(len(instances))]


class GroundedQASession:
    """E6-E8: Qwen language generation with an evidence-only numerical guard."""

    def __init__(
        self,
        evidence: Dict[str, Any],
        hcls: np.ndarray,
        qwen_runtime: Optional[Any],
        device: Optional[Any],
        hcls_scale: float = 0.05,
        max_history_turns: int = 12,
        max_new_tokens: int = 96,
    ) -> None:
        self.evidence = evidence
        self.hcls = np.asarray(hcls, dtype=np.float32)
        expected_classes = len(
            evidence.get("segmentation", {}).get("class_inventory", [])
        ) or len(DEFAULT_CLASS_NAMES)
        if self.hcls.shape != (1, expected_classes, 2048):
            raise ValueError(
                f"Hcls must be [1,{expected_classes},2048], got {self.hcls.shape}"
            )
        _finite("Hcls", self.hcls)
        self.runtime = qwen_runtime
        self.device = device
        self.hcls_scale = float(hcls_scale)
        self.max_history_turns = int(max_history_turns)
        self.max_new_tokens = int(max_new_tokens)
        self.history: List[Dict[str, Any]] = []
        self.focus_instance_id: Optional[int] = None

    def _messages(self, question: str, reference: str) -> List[Dict[str, str]]:
        compact = compact_evidence_for_prompt(self.evidence)
        system = (
            "You are the ZB3D English inspection assistant. Answer only from the supplied "
            "structured evidence. Never invent a category or number. The deterministic reference "
            "sentence contains the exact facts that must be preserved. Be concise. Soft 3D "
            "scene tokens corresponding to the configured Background and Defect categories are "
            "prepended to the text."
        )
        messages: List[Dict[str, str]] = [{"role": "system", "content": system}]
        for item in self.history[-self.max_history_turns :]:
            messages.append({"role": "user", "content": item["question"]})
            messages.append({"role": "assistant", "content": item["answer"]})
        user = (
            "STRUCTURED_EVIDENCE_JSON:\n"
            + json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
            + "\nDETERMINISTIC_REFERENCE:\n"
            + reference
            + "\nCURRENT_QUESTION:\n"
            + question
        )
        messages.append({"role": "user", "content": user})
        return messages

    def _qwen_generate(self, messages: Sequence[Dict[str, str]]) -> Tuple[str, List[int]]:
        if self.runtime is None:
            return "", []
        import torch
        import torch.nn.functional as torch_f

        tokenizer = self.runtime.tokenizer
        try:
            prompt = tokenizer.apply_chat_template(
                list(messages), tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt = tokenizer.apply_chat_template(
                list(messages), tokenize=False, add_generation_prompt=True
            )
        encoded = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
        input_ids = encoded.input_ids.to(self.device)
        text_embeddings = self.runtime.model.get_input_embeddings()(input_ids)
        hcls = torch.as_tensor(self.hcls, device=self.device, dtype=torch.float32)
        hcls = torch_f.layer_norm(hcls, (hcls.shape[-1],))
        hcls = (self.hcls_scale * hcls).to(dtype=self.runtime.dtype)
        prefix = torch.cat((hcls, text_embeddings.to(self.runtime.dtype)), dim=1)
        attention_mask = torch.ones(prefix.shape[:2], dtype=torch.long, device=self.device)
        generated: List[int] = []
        eos_ids = tokenizer.eos_token_id
        if isinstance(eos_ids, int):
            eos_ids = {eos_ids}
        else:
            eos_ids = {int(value) for value in (eos_ids or [])}
        with torch.inference_mode():
            output = self.runtime.model.model.language_model(
                inputs_embeds=prefix,
                attention_mask=attention_mask,
                use_cache=True,
            )
            for _ in range(self.max_new_tokens):
                logits = self.runtime.model.lm_head(output.last_hidden_state[:, -1]).float()
                next_id = int(logits.argmax(dim=-1).item())
                if next_id in eos_ids:
                    break
                generated.append(next_id)
                token = torch.tensor([[next_id]], dtype=torch.long, device=self.device)
                attention_mask = torch.cat(
                    (attention_mask, torch.ones((1, 1), dtype=torch.long, device=self.device)), dim=1
                )
                output = self.runtime.model.model.language_model(
                    input_ids=token,
                    attention_mask=attention_mask,
                    past_key_values=output.past_key_values,
                    use_cache=True,
                )
        text = tokenizer.decode(
            generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
        ).strip()
        return text, generated

    def ask(self, question: str) -> Dict[str, Any]:
        reference, focus, required = reference_answer(
            question, self.evidence, self.focus_instance_id
        )
        messages = self._messages(question, reference)
        raw, token_ids = self._qwen_generate(messages)
        normalized = raw.lower()
        missing = [value for value in required if value and value.lower() not in normalized]
        if raw and not missing:
            answer = raw
            grounding_status = "QWEN_VERIFIED_AGAINST_EVIDENCE"
        else:
            answer = reference
            grounding_status = (
                "DETERMINISTIC_EVIDENCE_GUARD_FALLBACK"
                if self.runtime is not None
                else "DETERMINISTIC_SKIP_QWEN"
            )
        self.focus_instance_id = focus
        record = {
            "turn": len(self.history) + 1,
            "question": question,
            "raw_qwen_answer": raw,
            "answer": answer,
            "grounding_status": grounding_status,
            "missing_required_facts_in_raw_qwen": missing,
            "focus_instance_id": focus,
            "generated_token_ids": token_ids,
        }
        self.history.append(record)
        return record

