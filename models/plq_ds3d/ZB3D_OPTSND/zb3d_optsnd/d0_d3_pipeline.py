from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class D0Output:
    q_official: torch.Tensor
    delta_q_language: torch.Tensor
    delta_q_language_normalized: torch.Tensor
    alpha_input: torch.Tensor
    alpha_effective: torch.Tensor
    applied_residual: torch.Tensor
    q0: torch.Tensor
    use_language_query: bool
    official_identity_max_abs_error: float


@dataclass
class DDecoderOutput:
    sources: List[torch.Tensor]
    mask_features: List[torch.Tensor]
    query_layers: List[List[torch.Tensor]]
    layer_masks: List[List[torch.Tensor]]
    attention_masks: List[Optional[List[torch.Tensor]]]

    @property
    def final_queries(self) -> List[torch.Tensor]:
        return self.query_layers[-1]

    @property
    def final_masks(self) -> List[torch.Tensor]:
        return self.layer_masks[-1]

    @property
    def aux_masks(self) -> List[List[torch.Tensor]]:
        return self.layer_masks[:-1]


class LanguageResidualQueryInitializer(nn.Module):
    """D0: the one and only place where language changes official queries."""

    def __init__(self, alpha_max: float = 0.10) -> None:
        super().__init__()
        if not 0.0 <= float(alpha_max) <= 1.0:
            raise ValueError("alpha_max must be in [0, 1].")
        self.alpha_max = float(alpha_max)

    def forward(
        self,
        q_official: torch.Tensor,
        delta_q_language: Optional[torch.Tensor],
        alpha: Optional[torch.Tensor],
        use_language_query: bool,
    ) -> D0Output:
        if q_official.ndim == 2:
            q_official = q_official.unsqueeze(0)
        if q_official.ndim != 3:
            raise ValueError(f"q_official must be [B,Q,D], got {tuple(q_official.shape)}")

        if use_language_query:
            if delta_q_language is None or alpha is None:
                raise ValueError("Language mode requires delta_q_language and alpha.")
            if delta_q_language.ndim == 2:
                delta_q_language = delta_q_language.unsqueeze(0)
            if alpha.ndim == 2:
                alpha = alpha.unsqueeze(-1)
            if delta_q_language.shape != q_official.shape:
                raise ValueError(
                    "D0 query shape mismatch: "
                    f"official={tuple(q_official.shape)}, language={tuple(delta_q_language.shape)}"
                )
            if alpha.shape != (*q_official.shape[:2], 1):
                raise ValueError(
                    f"D0 alpha must be [B,Q,1], got {tuple(alpha.shape)}"
                )
            delta_normalized = F.layer_norm(
                delta_q_language.float(),
                normalized_shape=(delta_q_language.shape[-1],),
            )
            alpha_effective = alpha.float().clamp(0.0, self.alpha_max)
            applied_residual = alpha_effective * delta_normalized
            q0 = q_official.float() + applied_residual
        else:
            # Strict official ablation: do not even require a C artifact.
            delta_q_language = torch.zeros_like(q_official)
            delta_normalized = torch.zeros_like(q_official)
            alpha = torch.zeros((*q_official.shape[:2], 1), device=q_official.device)
            alpha_effective = torch.zeros_like(alpha)
            applied_residual = torch.zeros_like(q_official)
            q0 = q_official

        for name, value in {
            "q_official": q_official,
            "delta_q_language": delta_q_language,
            "alpha_effective": alpha_effective,
            "q0": q0,
        }.items():
            if value.is_floating_point() and not torch.isfinite(value).all():
                raise FloatingPointError(f"Non-finite D0 tensor: {name}")
        identity_error = float((q0 - q_official).abs().max().item()) if not use_language_query else 0.0
        return D0Output(
            q_official=q_official,
            delta_q_language=delta_q_language,
            delta_q_language_normalized=delta_normalized,
            alpha_input=alpha,
            alpha_effective=alpha_effective,
            applied_residual=applied_residual,
            q0=q0,
            use_language_query=bool(use_language_query),
            official_identity_max_abs_error=identity_error,
        )


class ObservableOfficialSemanticDecoder(nn.Module):
    """D1-D3: execute the loaded official decoder while exposing every stage."""

    def __init__(self, official_decoder: nn.Module) -> None:
        super().__init__()
        self.decoder = official_decoder

    def forward(
        self,
        features: Sequence[torch.Tensor],
        q0: torch.Tensor,
    ) -> DDecoderOutput:
        if q0.ndim != 3 or q0.shape[0] != len(features):
            raise ValueError(
                f"q0 must be [B,Q,D] for B={len(features)}, got {tuple(q0.shape)}"
            )
        sources = [self.decoder.input_proj(item) for item in features]
        mask_features = [self.decoder.x_mask(item) for item in features]
        queries = [q0[index] for index in range(q0.shape[0])]
        query_layers: List[List[torch.Tensor]] = [[item for item in queries]]
        layer_masks: List[List[torch.Tensor]] = []
        attention_masks: List[Optional[List[torch.Tensor]]] = []

        masks, attention = self.decoder._forward_head(queries, mask_features)
        layer_masks.append(masks)
        attention_masks.append(attention)
        for cross, self_attention, ffn in zip(
            self.decoder.cross_attn_layers,
            self.decoder.self_attn_layers,
            self.decoder.ffn_layers,
        ):
            queries = cross(sources, queries, attention)
            queries = self_attention(queries)
            queries = ffn(queries)
            query_layers.append([item for item in queries])
            masks, attention = self.decoder._forward_head(queries, mask_features)
            layer_masks.append(masks)
            attention_masks.append(attention)

        for stage_index, masks_for_stage in enumerate(layer_masks):
            for batch_index, item in enumerate(masks_for_stage):
                if not torch.isfinite(item).all():
                    raise FloatingPointError(
                        f"Non-finite D mask logits at stage={stage_index}, batch={batch_index}"
                    )
        return DDecoderOutput(
            sources=sources,
            mask_features=mask_features,
            query_layers=query_layers,
            layer_masks=layer_masks,
            attention_masks=attention_masks,
        )


def semantic_predictions(
    final_mask_logits: torch.Tensor,
    point_to_voxel: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Official inference: sigmoid six semantic masks, then argmax per row."""
    if final_mask_logits.ndim != 2:
        raise ValueError("final_mask_logits must be [C,V].")
    voxel_logits = final_mask_logits.transpose(0, 1).contiguous()
    voxel_probability = voxel_logits.sigmoid()
    voxel_prediction = voxel_probability.argmax(dim=1)
    point_to_voxel = point_to_voxel.long().to(voxel_logits.device)
    raw_logits = voxel_logits[point_to_voxel]
    raw_probability = voxel_probability[point_to_voxel]
    raw_prediction = raw_probability.argmax(dim=1)
    return {
        "voxel_logits": voxel_logits,
        "voxel_probability": voxel_probability,
        "voxel_prediction": voxel_prediction,
        "raw_logits": raw_logits,
        "raw_probability": raw_probability,
        "raw_prediction": raw_prediction,
    }


def confusion_and_metrics(
    truth: torch.Tensor,
    prediction: torch.Tensor,
    num_classes: int,
) -> Dict[str, Any]:
    truth_np = truth.detach().cpu().numpy().astype(np.int64, copy=False)
    pred_np = prediction.detach().cpu().numpy().astype(np.int64, copy=False)
    encoded = truth_np * num_classes + pred_np
    confusion = np.bincount(encoded, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes
    )
    true_positive = np.diag(confusion).astype(np.float64)
    gt_count = confusion.sum(axis=1).astype(np.float64)
    pred_count = confusion.sum(axis=0).astype(np.float64)
    union = gt_count + pred_count - true_positive
    iou = np.divide(true_positive, union, out=np.zeros_like(true_positive), where=union > 0)
    recall = np.divide(true_positive, gt_count, out=np.zeros_like(true_positive), where=gt_count > 0)
    precision = np.divide(true_positive, pred_count, out=np.zeros_like(true_positive), where=pred_count > 0)
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros_like(true_positive),
        where=(precision + recall) > 0,
    )
    oa = float(true_positive.sum() / max(confusion.sum(), 1))
    return {
        "confusion": confusion,
        "oa": 100.0 * oa,
        "macc": 100.0 * float(recall.mean()),
        "miou": 100.0 * float(iou.mean()),
        "defect_miou": 100.0 * float(iou[1:].mean()),
        "pit_stain_miou": 100.0 * float(iou[2:4].mean()),
        "iou_per_class": (100.0 * iou).tolist(),
        "precision_per_class": (100.0 * precision).tolist(),
        "recall_per_class": (100.0 * recall).tolist(),
        "f1_per_class": (100.0 * f1).tolist(),
        "gt_count": gt_count.astype(np.int64).tolist(),
        "pred_count": pred_count.astype(np.int64).tolist(),
    }

