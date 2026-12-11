from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .b1_b4_pipeline import (
    CoordinatePreservingTokenPool,
    ProbeSample,
    B4Result,
    build_b2_sparse_batch,
    build_b2_sparse_tensor,
    deterministic_farthest_point_sampling,
    import_oneformer_project,
    load_oneformer_model,
    run_b1_voxelization,
    run_b3_encoder,
)
from .c1_c6_pipeline import ZB3DCModule, load_qwen_runtime
from .d0_d3_pipeline import (
    LanguageResidualQueryInitializer,
    ObservableOfficialSemanticDecoder,
    semantic_predictions,
)


LOSS_SEGMENTATION = "Lseg"
LOSS_PRESENCE = "Lpresence"
LOSS_ANSWER = "Lanswer"
OWNER_ORDER = (LOSS_SEGMENTATION, LOSS_PRESENCE, LOSS_ANSWER)


@dataclass(frozen=True)
class NamedParameterRef:
    name: str
    parameter: nn.Parameter


@dataclass
class JointForwardOutput:
    losses: Dict[str, torch.Tensor]
    b1: Any
    b3: Any
    b4: Any
    c: Dict[str, Any]
    d0: Any
    decoded: Any
    prediction: Dict[str, torch.Tensor]


@dataclass
class JointBatchForwardOutput:
    losses: Dict[str, torch.Tensor]
    b1_items: List[Any]
    b3: Any
    b4_items: List[B4Result]
    c: Dict[str, Any]
    d0: Any
    decoded: Any
    predictions: List[Dict[str, torch.Tensor]]


@dataclass
class ValidationEncodedChunk:
    """CPU-resident B/D contract for one sequential full-cloud Val chunk."""

    final_features: torch.Tensor
    point_to_voxel: torch.Tensor
    voxel_labels: torch.Tensor
    anchor_xyz: torch.Tensor
    tokens: torch.Tensor
    valid_mask: torch.Tensor


@dataclass
class FullCloudLanguageOutput:
    """One language state and one Query bank aggregated from every Val chunk."""

    c: Dict[str, Any]
    d0: Any
    candidate_anchor_count: int
    selected_anchor_count: int


def _module_parameters(prefix: str, module: nn.Module) -> List[NamedParameterRef]:
    return [
        NamedParameterRef(f"{prefix}.{name}", parameter)
        for name, parameter in module.named_parameters()
    ]


def _direct_parameter(name: str, parameter: nn.Parameter) -> List[NamedParameterRef]:
    return [NamedParameterRef(name, parameter)]


def _deduplicate(items: Iterable[NamedParameterRef]) -> List[NamedParameterRef]:
    output: List[NamedParameterRef] = []
    seen: set[int] = set()
    for item in items:
        identity = id(item.parameter)
        if identity in seen:
            continue
        seen.add(identity)
        output.append(item)
    return output


def _tensor_norm(tensors: Iterable[torch.Tensor]) -> float:
    total = 0.0
    for tensor in tensors:
        total += float(tensor.detach().float().square().sum().item())
    return math.sqrt(total)


class ZB3DJointModel(nn.Module):
    """Single-process B1-D3 training graph with strict one-loss ownership.

    E1-E9 is deliberately downstream and non-differentiable.  The joint model
    produces the complete raw-point segmentation contract consumed by E.
    """

    def __init__(self, config: Mapping[str, Any], device: torch.device) -> None:
        super().__init__()
        self.config = dict(config)
        self.device = device
        self.class_names = list(config["class_names"])
        self.num_classes = len(self.class_names)
        self.voxel_size = float(config["oneformer"]["voxel_size"])
        self.min_spatial_shape = int(config["oneformer"]["min_spatial_shape"])

        self.model_module = import_oneformer_project(Path(config["oneformer"]["project_root"]))
        self.oneformer, self.oneformer_checkpoint_metadata = load_oneformer_model(
            model_module=self.model_module,
            checkpoint_path=Path(config["oneformer"]["checkpoint"]),
            device=device,
            num_classes=self.num_classes,
            voxel_size=self.voxel_size,
            min_spatial_shape=self.min_spatial_shape,
        )

        b4_config = config.get("b4", {})
        self.b4 = CoordinatePreservingTokenPool(
            input_dim=int(b4_config.get("input_dim", 64)),
            token_dim=int(b4_config.get("token_dim", 256)),
            anchor_count=int(b4_config.get("anchor_count", 1024)),
            neighbor_count=int(b4_config.get("neighbor_count", 32)),
        ).to(device)

        qwen_runtime = load_qwen_runtime(dict(config), device)
        initial_official_query = self.oneformer.decoder.query.weight.detach().float().unsqueeze(0)
        self.c = ZB3DCModule(
            dict(config), qwen_runtime, initial_official_query, device
        )
        self.d0 = LanguageResidualQueryInitializer(
            alpha_max=float(config.get("c6", {}).get("alpha_max", 0.10))
        ).to(device)
        configured_weights = config.get("training", {}).get("class_weights")
        if configured_weights is None:
            configured_weights = [1.0] * self.num_classes
        if len(configured_weights) != self.num_classes:
            raise ValueError(
                f"Expected {self.num_classes} class weights, got {len(configured_weights)}"
            )
        self.register_buffer(
            "segmentation_class_weights",
            torch.tensor(configured_weights, dtype=torch.float32, device=device),
            persistent=True,
        )

        self.parameter_subgroups: Dict[str, Dict[str, Any]] = {}
        self.owner_parameters: Dict[str, List[NamedParameterRef]] = {}
        self._configure_parameter_ownership()

    def _register_subgroup(
        self,
        subgroup: str,
        owner: str,
        parameters: Iterable[NamedParameterRef],
    ) -> None:
        items = _deduplicate(parameters)
        if not items:
            raise RuntimeError(f"Parameter subgroup is empty: {subgroup}")
        self.parameter_subgroups[subgroup] = {"owner": owner, "parameters": items}

    def _configure_parameter_ownership(self) -> None:
        # Start from an explicit frozen state.  Every flame-labelled parameter
        # below is then enabled exactly once.
        for parameter in self.parameters():
            parameter.requires_grad_(False)

        self._register_subgroup(
            "S_B3_sparse_encoder",
            LOSS_SEGMENTATION,
            [
                *_module_parameters("oneformer.input_conv", self.oneformer.input_conv),
                *_module_parameters("oneformer.unet", self.oneformer.unet),
                *_module_parameters("oneformer.output_layer", self.oneformer.output_layer),
            ],
        )
        decoder = self.oneformer.decoder
        self._register_subgroup(
            "S_D_query_decoder_masks",
            LOSS_SEGMENTATION,
            [
                *_module_parameters("oneformer.decoder.input_proj", decoder.input_proj),
                *_module_parameters("oneformer.decoder.query", decoder.query),
                *_module_parameters("oneformer.decoder.cross_attn_layers", decoder.cross_attn_layers),
                *_module_parameters("oneformer.decoder.self_attn_layers", decoder.self_attn_layers),
                *_module_parameters("oneformer.decoder.ffn_layers", decoder.ffn_layers),
                *_module_parameters("oneformer.decoder.out_norm", decoder.out_norm),
                *_module_parameters("oneformer.decoder.x_mask", decoder.x_mask),
            ],
        )
        self._register_subgroup(
            "S_C6_language_query_fusion",
            LOSS_SEGMENTATION,
            _module_parameters("c.c6", self.c.c6),
        )

        self._register_subgroup(
            "P_B4_3d_token_pool",
            LOSS_PRESENCE,
            _module_parameters("b4", self.b4),
        )
        self._register_subgroup(
            "P_class_tokens_and_C3",
            LOSS_PRESENCE,
            [
                *_direct_parameter("c.class_slots", self.c.class_slots),
                *_module_parameters("c.c3", self.c.c3),
            ],
        )

        self._register_subgroup(
            "A_C1_point_to_vl",
            LOSS_ANSWER,
            _module_parameters("c.c1", self.c.c1),
        )
        lora_parameters = [
            NamedParameterRef(f"c.qwen.{name}", parameter)
            for name, parameter in self.c.qwen.named_parameters()
            if "lora_" in name
        ]
        self._register_subgroup(
            "A_Qwen_text_LoRA",
            LOSS_ANSWER,
            lora_parameters,
        )

        seen: Dict[int, Tuple[str, str]] = {}
        owners: Dict[str, List[NamedParameterRef]] = {owner: [] for owner in OWNER_ORDER}
        for subgroup, payload in self.parameter_subgroups.items():
            owner = str(payload["owner"])
            for item in payload["parameters"]:
                identity = id(item.parameter)
                if identity in seen:
                    previous = seen[identity]
                    raise RuntimeError(
                        f"Parameter ownership overlap: {item.name} belongs to {previous} and "
                        f"({owner}, {subgroup})"
                    )
                seen[identity] = (owner, subgroup)
                item.parameter.requires_grad_(True)
                owners[owner].append(item)
        self.owner_parameters = {owner: _deduplicate(items) for owner, items in owners.items()}

        # Compatibility-only OneFormer heads are not used by fixed semantic
        # queries and must remain frozen rather than appearing as missing grads.
        for module in (decoder.out_cls, decoder.out_score):
            for parameter in module.parameters():
                parameter.requires_grad_(False)

    def ownership_manifest(self) -> Dict[str, Any]:
        subgroups: Dict[str, Any] = {}
        for name, payload in self.parameter_subgroups.items():
            items = payload["parameters"]
            subgroups[name] = {
                "owner": payload["owner"],
                "symbol": {
                    LOSS_SEGMENTATION: "FIRE_S",
                    LOSS_PRESENCE: "FIRE_P",
                    LOSS_ANSWER: "FIRE_A",
                }[payload["owner"]],
                "parameter_tensor_count": len(items),
                "parameter_count": sum(item.parameter.numel() for item in items),
                "parameter_names": [item.name for item in items],
            }
        all_parameters = list(self.parameters())
        return {
            "policy": "one_loss_owner_per_trainable_parameter",
            "subgroups": subgroups,
            "owner_parameter_counts": {
                owner: sum(item.parameter.numel() for item in self.owner_parameters[owner])
                for owner in OWNER_ORDER
            },
            "trainable_parameter_count": sum(
                parameter.numel() for parameter in all_parameters if parameter.requires_grad
            ),
            "frozen_parameter_count": sum(
                parameter.numel() for parameter in all_parameters if not parameter.requires_grad
            ),
            "frozen_contracts": [
                "B1 voxelisation and B2 sparse-index construction have no trainable parameters",
                "Qwen3-VL base, embeddings, vision tower and lm_head are frozen",
                "OneFormer decoder out_cls/out_score compatibility heads are frozen and unused",
                "E1-E9 is deterministic/inference-only and never enters autograd",
            ],
        }

    def optimizer_groups(self, learning_rates: Mapping[str, float], weight_decay: float) -> List[Dict[str, Any]]:
        groups: List[Dict[str, Any]] = []
        for subgroup, payload in self.parameter_subgroups.items():
            if subgroup not in learning_rates:
                raise KeyError(f"Missing learning rate for subgroup: {subgroup}")
            groups.append(
                {
                    "params": [item.parameter for item in payload["parameters"]],
                    "lr": float(learning_rates[subgroup]),
                    "weight_decay": float(weight_decay),
                    "name": subgroup,
                    "loss_owner": payload["owner"],
                }
            )
        return groups

    def forward_sample(
        self,
        sample: ProbeSample,
        language_record: Mapping[str, Any],
        use_language_query: bool = True,
    ) -> JointForwardOutput:
        b1 = run_b1_voxelization(sample, self.voxel_size, self.num_classes)
        b2 = build_b2_sparse_tensor(
            b1, self.model_module, self.device, self.min_spatial_shape
        )
        b3 = run_b3_encoder(self.oneformer, b2)

        # Gradient boundary 1: B4 sees the current B3 representation, while
        # presence/answer supervision cannot modify the segmentation encoder.
        b4 = self.b4(
            b1.voxel_metric_xyz.to(self.device),
            b3.final_features.detach(),
        )

        q_official = self.oneformer.decoder.query.weight.unsqueeze(0)
        presence_gt = torch.tensor(
            language_record["class_presence_vector_gt"],
            device=self.device,
            dtype=torch.float32,
        )
        c_output = self.c(
            b4.tokens,
            b4.anchor_xyz,
            b4.valid_mask,
            question=str(language_record["question"]),
            answer_gt=str(language_record["answer_gt"]),
            presence_gt=presence_gt,
            official_queries=q_official,
            # Gradient boundaries 2/3: segmentation owns C6/D, not C1/C3/Qwen.
            detach_query_inputs=True,
        )
        d0 = self.d0(
            q_official,
            c_output["delta_q_language"],
            c_output["alpha"],
            use_language_query=bool(use_language_query),
        )
        decoded = ObservableOfficialSemanticDecoder(self.oneformer.decoder)(
            [b3.final_features], d0.q0
        )
        segmentation_outputs = {
            "masks": decoded.final_masks,
            "aux_masks": decoded.aux_masks,
            "voxel_labels": [b1.voxel_labels.to(self.device)],
        }
        loss_segmentation = self.model_module.semantic_mask_loss(
            segmentation_outputs,
            class_weights=self.segmentation_class_weights,
        )
        prediction = semantic_predictions(
            decoded.final_masks[0], b1.point_to_voxel.to(self.device)
        )
        losses = {
            LOSS_SEGMENTATION: loss_segmentation.float(),
            LOSS_PRESENCE: c_output["loss_presence"].float(),
            LOSS_ANSWER: c_output["loss_answer"].float(),
        }
        for name, loss in losses.items():
            if loss.ndim != 0 or not torch.isfinite(loss):
                raise FloatingPointError(f"Invalid joint loss {name}: {loss}")
        return JointForwardOutput(
            losses=losses,
            b1=b1,
            b3=b3,
            b4=b4,
            c=c_output,
            d0=d0,
            decoded=decoded,
            prediction=prediction,
        )

    def forward_batch(
        self,
        samples: Sequence[ProbeSample],
        language_records: Sequence[Mapping[str, Any]],
        use_language_query: bool = True,
    ) -> JointBatchForwardOutput:
        """V2 genuine physical batch across B2/B3, C/Qwen and D.

        B4 neighbourhood construction remains per cloud because neighbourhoods
        must never cross sample boundaries; its fixed-size outputs are stacked
        before the batched language path.
        """
        if not samples or len(samples) != len(language_records):
            raise ValueError("Physical batch requires equally sized non-empty sample/language lists.")
        b1_items = [
            run_b1_voxelization(sample, self.voxel_size, self.num_classes)
            for sample in samples
        ]
        b2 = build_b2_sparse_batch(
            b1_items, self.model_module, self.device, self.min_spatial_shape
        )
        b3 = run_b3_encoder(self.oneformer, b2)
        b4_items: List[B4Result] = []
        feature_items: List[torch.Tensor] = []
        for batch_index, b1 in enumerate(b1_items):
            selector = b3.final_coordinates[:, 0].long() == int(batch_index)
            features = b3.final_features[selector]
            if features.shape[0] != b1.voxel_metric_xyz.shape[0]:
                raise RuntimeError(
                    f"B3 split mismatch for batch {batch_index}: "
                    f"features={features.shape[0]}, voxels={b1.voxel_metric_xyz.shape[0]}"
                )
            feature_items.append(features)
            b4_items.append(
                self.b4(
                    b1.voxel_metric_xyz.to(self.device),
                    features.detach(),
                )
            )

        b4_tokens = torch.stack([item.tokens for item in b4_items], dim=0)
        anchor_xyz = torch.stack([item.anchor_xyz for item in b4_items], dim=0)
        valid_mask = torch.stack([item.valid_mask for item in b4_items], dim=0)
        q_official = self.oneformer.decoder.query.weight.unsqueeze(0).expand(
            len(samples), -1, -1
        )
        presence_gt = torch.tensor(
            [record["class_presence_vector_gt"] for record in language_records],
            device=self.device,
            dtype=torch.float32,
        )
        c_output = self.c(
            b4_tokens,
            anchor_xyz,
            valid_mask,
            question=[str(record["question"]) for record in language_records],
            answer_gt=[str(record["answer_gt"]) for record in language_records],
            presence_gt=presence_gt,
            official_queries=q_official,
            detach_query_inputs=True,
        )
        d0 = self.d0(
            q_official,
            c_output["delta_q_language"],
            c_output["alpha"],
            use_language_query=bool(use_language_query),
        )
        decoded = ObservableOfficialSemanticDecoder(self.oneformer.decoder)(
            feature_items, d0.q0
        )
        segmentation_outputs = {
            "masks": decoded.final_masks,
            "aux_masks": decoded.aux_masks,
            "voxel_labels": [item.voxel_labels.to(self.device) for item in b1_items],
        }
        loss_segmentation = self.model_module.semantic_mask_loss(
            segmentation_outputs,
            class_weights=self.segmentation_class_weights,
        )
        predictions = [
            semantic_predictions(mask, b1.point_to_voxel.to(self.device))
            for mask, b1 in zip(decoded.final_masks, b1_items)
        ]
        losses = {
            LOSS_SEGMENTATION: loss_segmentation.float(),
            LOSS_PRESENCE: c_output["loss_presence"].float(),
            LOSS_ANSWER: c_output["loss_answer"].float(),
        }
        for name, loss in losses.items():
            if loss.ndim != 0 or not torch.isfinite(loss):
                raise FloatingPointError(f"Invalid batched joint loss {name}: {loss}")
        return JointBatchForwardOutput(
            losses=losses,
            b1_items=b1_items,
            b3=b3,
            b4_items=b4_items,
            c=c_output,
            d0=d0,
            decoded=decoded,
            predictions=predictions,
        )

    def forward_segmentation_with_query(
        self,
        sample: ProbeSample,
        q0: torch.Tensor,
    ) -> Dict[str, Any]:
        """Run an FRD3D validation chunk with one cloud-level language Query.

        C/Qwen is intentionally executed once per complete cloud; every
        sequential voxel chunk then shares that same semantic constraint.
        """
        b1 = run_b1_voxelization(sample, self.voxel_size, self.num_classes)
        b2 = build_b2_sparse_tensor(b1, self.model_module, self.device, self.min_spatial_shape)
        b3 = run_b3_encoder(self.oneformer, b2)
        decoded = ObservableOfficialSemanticDecoder(self.oneformer.decoder)(
            [b3.final_features], q0
        )
        prediction = semantic_predictions(
            decoded.final_masks[0], b1.point_to_voxel.to(self.device)
        )
        return {"b1": b1, "b3": b3, "decoded": decoded, "prediction": prediction}

    def encode_validation_chunk(self, sample: ProbeSample) -> ValidationEncodedChunk:
        """Encode one Val chunk once and spill its reusable tensors to CPU.

        Complete-cloud language aggregation needs evidence from every chunk before
        D can decode with one global Query.  Keeping the encoded representation on
        CPU avoids a second sparse-encoder pass without retaining a full cloud on
        the GPU.
        """
        b1 = run_b1_voxelization(sample, self.voxel_size, self.num_classes)
        b2 = build_b2_sparse_tensor(
            b1, self.model_module, self.device, self.min_spatial_shape
        )
        b3 = run_b3_encoder(self.oneformer, b2)
        b4 = self.b4(
            b1.voxel_metric_xyz.to(self.device),
            b3.final_features.detach(),
        )
        return ValidationEncodedChunk(
            final_features=b3.final_features.detach().float().cpu(),
            point_to_voxel=b1.point_to_voxel.detach().long().cpu(),
            voxel_labels=b1.voxel_labels.detach().long().cpu(),
            anchor_xyz=b4.anchor_xyz.detach().float().cpu(),
            tokens=b4.tokens.detach().float().cpu(),
            valid_mask=b4.valid_mask.detach().bool().cpu(),
        )

    def forward_complete_cloud_language(
        self,
        chunks: Sequence[ValidationEncodedChunk],
        language_record: Mapping[str, Any],
        use_language_query: bool = True,
    ) -> FullCloudLanguageOutput:
        """Aggregate all chunk anchors, then execute C once for the complete cloud.

        Every valid B4 anchor from every sequential chunk is a candidate.  A
        deterministic global farthest-point selection restores the official B4
        anchor budget, so C1/Qwen sees spatial evidence spanning the whole cloud
        rather than the former first-120k prefix.
        """
        if not chunks:
            raise ValueError("Complete-cloud language aggregation requires at least one chunk.")
        xyz_items = [item.anchor_xyz[item.valid_mask] for item in chunks]
        token_items = [item.tokens[item.valid_mask] for item in chunks]
        candidate_xyz = torch.cat(xyz_items, dim=0).to(self.device)
        candidate_tokens = torch.cat(token_items, dim=0).to(self.device)
        selected = deterministic_farthest_point_sampling(
            candidate_xyz, self.b4.anchor_count
        )
        anchor_xyz = candidate_xyz.index_select(0, selected)
        tokens = candidate_tokens.index_select(0, selected)
        valid_count = int(selected.numel())
        if valid_count < self.b4.anchor_count:
            pad_count = self.b4.anchor_count - valid_count
            anchor_xyz = torch.cat(
                (anchor_xyz, anchor_xyz.new_zeros((pad_count, 3))), dim=0
            )
            tokens = torch.cat(
                (tokens, tokens.new_zeros((pad_count, tokens.shape[-1]))), dim=0
            )
        valid_mask = torch.arange(
            self.b4.anchor_count, device=self.device
        ) < valid_count
        q_official = self.oneformer.decoder.query.weight.unsqueeze(0)
        presence_gt = torch.tensor(
            language_record["class_presence_vector_gt"],
            device=self.device,
            dtype=torch.float32,
        )
        c_output = self.c(
            tokens,
            anchor_xyz,
            valid_mask,
            question=str(language_record["question"]),
            answer_gt=str(language_record["answer_gt"]),
            presence_gt=presence_gt,
            official_queries=q_official,
            detach_query_inputs=True,
        )
        d0 = self.d0(
            q_official,
            c_output["delta_q_language"],
            c_output["alpha"],
            use_language_query=bool(use_language_query),
        )
        return FullCloudLanguageOutput(
            c=c_output,
            d0=d0,
            candidate_anchor_count=int(candidate_xyz.shape[0]),
            selected_anchor_count=valid_count,
        )

    def decode_validation_chunk(
        self,
        chunk: ValidationEncodedChunk,
        q0: torch.Tensor,
    ) -> Dict[str, Any]:
        """Decode a cached B3 chunk with the complete-cloud language Query."""
        final_features = chunk.final_features.to(self.device)
        point_to_voxel = chunk.point_to_voxel.to(self.device)
        voxel_labels = chunk.voxel_labels.to(self.device)
        decoded = ObservableOfficialSemanticDecoder(self.oneformer.decoder)(
            [final_features], q0
        )
        segmentation_outputs = {
            "masks": decoded.final_masks,
            "aux_masks": decoded.aux_masks,
            "voxel_labels": [voxel_labels],
        }
        loss_segmentation = self.model_module.semantic_mask_loss(
            segmentation_outputs,
            class_weights=self.segmentation_class_weights,
        ).float()
        prediction = semantic_predictions(decoded.final_masks[0], point_to_voxel)
        return {
            "decoded": decoded,
            "prediction": prediction,
            "loss_segmentation": loss_segmentation,
        }

    def assign_owned_gradients(
        self,
        losses: Mapping[str, torch.Tensor],
        accumulation_scale: float = 1.0,
    ) -> Dict[str, Any]:
        """Backpropagate each loss only into its disjoint parameter owner set."""
        report: Dict[str, Any] = {}
        for owner_index, owner in enumerate(OWNER_ORDER):
            items = self.owner_parameters[owner]
            parameters = [item.parameter for item in items]
            gradients = torch.autograd.grad(
                losses[owner] * float(accumulation_scale),
                parameters,
                retain_graph=owner_index < len(OWNER_ORDER) - 1,
                allow_unused=True,
            )
            missing: List[str] = []
            finite_gradients: List[torch.Tensor] = []
            nonzero_tensor_count = 0
            for item, gradient in zip(items, gradients):
                if gradient is None:
                    missing.append(item.name)
                    continue
                if not torch.isfinite(gradient).all():
                    raise FloatingPointError(
                        f"Non-finite gradient: owner={owner}, parameter={item.name}"
                    )
                detached_gradient = gradient.detach()
                if item.parameter.grad is None:
                    item.parameter.grad = detached_gradient.clone()
                else:
                    item.parameter.grad.add_(detached_gradient)
                finite_gradients.append(detached_gradient)
                if bool(torch.count_nonzero(detached_gradient).item()):
                    nonzero_tensor_count += 1
            report[owner] = {
                "loss": float(losses[owner].detach().item()),
                "target_parameter_tensor_count": len(items),
                "gradient_tensor_count": len(finite_gradients),
                "nonzero_gradient_tensor_count": nonzero_tensor_count,
                "missing_gradient_parameter_names": missing,
                "gradient_l2_norm_before_clip": _tensor_norm(finite_gradients),
            }
        return report

    def clip_owned_gradients(self, max_norms: Mapping[str, float]) -> Dict[str, float]:
        output: Dict[str, float] = {}
        for owner in OWNER_ORDER:
            parameters = [item.parameter for item in self.owner_parameters[owner]]
            norm = torch.nn.utils.clip_grad_norm_(parameters, float(max_norms[owner]))
            output[owner] = float(norm.detach().item() if isinstance(norm, torch.Tensor) else norm)
        return output

    def zero_owned_gradients(self, set_to_none: bool = True) -> None:
        for owner in OWNER_ORDER:
            for item in self.owner_parameters[owner]:
                if set_to_none:
                    item.parameter.grad = None
                elif item.parameter.grad is not None:
                    item.parameter.grad.zero_()

    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        trainable_ids = {
            id(item.parameter)
            for owner in OWNER_ORDER
            for item in self.owner_parameters[owner]
        }
        return {
            name: parameter.detach().cpu()
            for name, parameter in self.named_parameters()
            if id(parameter) in trainable_ids
        }

    def load_trainable_state_dict(self, state: Mapping[str, torch.Tensor]) -> None:
        named = dict(self.named_parameters())
        expected = set(self.trainable_state_dict())
        supplied = set(state)
        if expected != supplied:
            raise RuntimeError(
                f"Trainable checkpoint mismatch: missing={sorted(expected-supplied)}, "
                f"unexpected={sorted(supplied-expected)}"
            )
        with torch.no_grad():
            for name, value in state.items():
                named[name].copy_(value.to(device=named[name].device, dtype=named[name].dtype))


def snapshot_parameters(groups: Mapping[str, Sequence[NamedParameterRef]]) -> Dict[str, Dict[str, torch.Tensor]]:
    return {
        owner: {item.name: item.parameter.detach().float().cpu().clone() for item in items}
        for owner, items in groups.items()
    }


def parameter_update_report(
    before: Mapping[str, Mapping[str, torch.Tensor]],
    groups: Mapping[str, Sequence[NamedParameterRef]],
) -> Dict[str, Any]:
    report: Dict[str, Any] = {}
    for owner, items in groups.items():
        deltas: List[torch.Tensor] = []
        changed = 0
        maximum = 0.0
        for item in items:
            delta = item.parameter.detach().float().cpu() - before[owner][item.name]
            deltas.append(delta)
            current_max = float(delta.abs().max().item()) if delta.numel() else 0.0
            maximum = max(maximum, current_max)
            if current_max > 0.0:
                changed += 1
        report[owner] = {
            "parameter_tensor_count": len(items),
            "changed_parameter_tensor_count": changed,
            "update_l2_norm": _tensor_norm(deltas),
            "update_max_abs": maximum,
        }
    return report

