from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


ZB3D_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_DEPS = ZB3D_ROOT / "runtime_deps"
if RUNTIME_DEPS.is_dir() and str(RUNTIME_DEPS) not in sys.path:
    sys.path.insert(0, str(RUNTIME_DEPS))


DEFAULT_CLASS_NAMES = ["Background", "Defect"]


@dataclass
class C1Output:
    e3d: torch.Tensor
    normalized_anchor_xyz: torch.Tensor
    position_embedding: torch.Tensor
    positioned_tokens: torch.Tensor
    resampler_attention: torch.Tensor


@dataclass
class QwenRuntime:
    model: nn.Module
    tokenizer: Any
    dtype: torch.dtype
    lora_enabled: bool
    lora_module_names: List[str]
    trainable_parameter_count: int
    frozen_parameter_count: int


def torch_dtype_from_name(name: str) -> torch.dtype:
    normalized = str(name).strip().lower()
    if normalized in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if normalized in {"fp16", "float16", "half"}:
        return torch.float16
    if normalized in {"fp32", "float32", "float"}:
        return torch.float32
    raise ValueError(f"Unsupported dtype: {name}")


def finite_or_raise(name: str, tensor: torch.Tensor) -> None:
    if tensor.is_floating_point() and not torch.isfinite(tensor).all():
        raise FloatingPointError(f"Non-finite values in {name}: shape={tuple(tensor.shape)}")


def tensor_summary(tensor: torch.Tensor) -> Dict[str, Any]:
    value = tensor.detach()
    result: Dict[str, Any] = {
        "shape": list(value.shape),
        "dtype": str(value.dtype).replace("torch.", ""),
        "device": str(value.device),
        "nan_count": int(torch.isnan(value).sum().item()) if value.is_floating_point() else 0,
        "inf_count": int(torch.isinf(value).sum().item()) if value.is_floating_point() else 0,
    }
    if value.numel():
        numeric = value.float()
        result.update(
            min=float(numeric.min().item()),
            max=float(numeric.max().item()),
            mean=float(numeric.mean().item()),
            std=float(numeric.std(unbiased=False).item()),
        )
    return result


class PointToVLAdapter(nn.Module):
    """C1: coordinate-aware 1024x256 B4 tokens -> 64x2048 Qwen tokens."""

    def __init__(
        self,
        input_dim: int = 256,
        qwen_dim: int = 2048,
        output_tokens: int = 64,
        num_heads: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.qwen_dim = int(qwen_dim)
        self.output_tokens = int(output_tokens)
        self.position_mlp = nn.Sequential(
            nn.Linear(3, input_dim),
            nn.GELU(),
            nn.Linear(input_dim, input_dim),
        )
        self.input_norm = nn.LayerNorm(input_dim)
        self.resampler_queries = nn.Parameter(torch.empty(output_tokens, input_dim))
        nn.init.normal_(self.resampler_queries, mean=0.0, std=0.02)
        self.cross_attention = nn.MultiheadAttention(
            input_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.resampler_norm = nn.LayerNorm(input_dim)
        self.to_qwen = nn.Sequential(
            nn.Linear(input_dim, qwen_dim),
            nn.LayerNorm(qwen_dim),
        )

    def forward(
        self,
        tokens: torch.Tensor,
        anchor_xyz: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> C1Output:
        if tokens.ndim == 2:
            tokens = tokens.unsqueeze(0)
        if anchor_xyz.ndim == 2:
            anchor_xyz = anchor_xyz.unsqueeze(0)
        if valid_mask.ndim == 1:
            valid_mask = valid_mask.unsqueeze(0)
        if tokens.shape[:2] != anchor_xyz.shape[:2] or tokens.shape[:2] != valid_mask.shape:
            raise ValueError(
                f"C1 row mismatch: tokens={tuple(tokens.shape)}, xyz={tuple(anchor_xyz.shape)}, "
                f"mask={tuple(valid_mask.shape)}"
            )
        if tokens.shape[-1] != self.input_dim or anchor_xyz.shape[-1] != 3:
            raise ValueError("C1 feature dimension contract violated.")
        valid_mask = valid_mask.bool()
        valid_float = valid_mask.unsqueeze(-1).to(anchor_xyz.dtype)
        count = valid_float.sum(dim=1, keepdim=True).clamp_min(1.0)
        centre = (anchor_xyz * valid_float).sum(dim=1, keepdim=True) / count
        centred = anchor_xyz - centre
        radius = torch.linalg.vector_norm(centred, dim=-1)
        scale = radius.masked_fill(~valid_mask, 0.0).amax(dim=1, keepdim=True).clamp_min(1e-6)
        normalized_xyz = centred / scale.unsqueeze(-1)
        normalized_xyz = normalized_xyz * valid_float
        position_embedding = self.position_mlp(normalized_xyz)
        positioned_tokens = self.input_norm(tokens + position_embedding)

        queries = self.resampler_queries.unsqueeze(0).expand(tokens.shape[0], -1, -1)
        pooled, attention = self.cross_attention(
            queries,
            positioned_tokens,
            positioned_tokens,
            key_padding_mask=~valid_mask,
            need_weights=True,
            average_attn_weights=False,
        )
        pooled = self.resampler_norm(pooled + queries)
        e3d = self.to_qwen(pooled)
        attention = attention.mean(dim=1)
        finite_or_raise("C1 E3D", e3d)
        finite_or_raise("C1 resampler attention", attention)
        return C1Output(
            e3d=e3d,
            normalized_anchor_xyz=normalized_xyz,
            position_embedding=position_embedding,
            positioned_tokens=positioned_tokens,
            resampler_attention=attention,
        )


class CategoryPresenceHead(nn.Module):
    """C3: one shared MLP applied to every configured category slot."""

    def __init__(self, hidden_dim: int = 2048, inner_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, inner_dim),
            nn.GELU(),
            nn.Linear(inner_dim, 1),
        )

    def forward(self, hcls: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.net(hcls.float()).squeeze(-1)
        return logits, torch.sigmoid(logits)


class SceneConditionedQueryFusion(nn.Module):
    """C6: produce a pure language residual; D0 is the only fusion location."""

    def __init__(
        self,
        language_dim: int = 2048,
        query_dim: int = 256,
        gate_hidden_dim: int = 128,
        initial_gate: float = 0.02,
        alpha_max: float = 0.10,
    ) -> None:
        super().__init__()
        if not 0.0 < float(alpha_max) <= 1.0:
            raise ValueError("alpha_max must be in (0, 1].")
        if not 0.0 <= float(initial_gate) < float(alpha_max):
            raise ValueError("initial_gate must be in [0, alpha_max).")
        self.alpha_max = float(alpha_max)
        self.language_projection = nn.Sequential(
            nn.Linear(language_dim, 512),
            nn.GELU(),
            nn.Linear(512, query_dim),
        )
        self.gate = nn.Sequential(
            nn.Linear(query_dim * 2 + 1, gate_hidden_dim),
            nn.GELU(),
            nn.Linear(gate_hidden_dim, 1),
        )
        # Parameterise the *effective* gate directly in [0, alpha_max].  D0 no
        # longer has to truncate an unconstrained sigmoid, so the gate keeps a
        # useful gradient throughout training.  `initial_gate` is expressed in
        # effective units (0.02 means an actual initial residual scale of 0.02).
        initial_probability = float(initial_gate) / self.alpha_max
        initial_probability = min(max(initial_probability, 1e-5), 1.0 - 1e-5)
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(
            self.gate[-1].bias,
            math.log(initial_probability / (1.0 - initial_probability)),
        )
        self.output_norm = nn.LayerNorm(query_dim)

    def forward(
        self,
        hcls: torch.Tensor,
        presence_probability: torch.Tensor,
        official_queries: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        glang = self.language_projection(hcls.float())
        # C6 returns the pure projected residual.  Normalization and addition to
        # Q_official happen only once, inside D0.
        delta_q_language = glang
        delta_for_gate = self.output_norm(delta_q_language)
        gate_input = torch.cat(
            (
                official_queries.float(),
                delta_for_gate,
                presence_probability.float().unsqueeze(-1),
            ),
            dim=-1,
        )
        alpha = self.alpha_max * torch.sigmoid(self.gate(gate_input))
        finite_or_raise("C6 delta_q_language", delta_q_language)
        finite_or_raise("C6 alpha", alpha)
        return delta_q_language, glang, alpha


def _text_layer_regex(layer_start: int, layer_end: int, targets: Sequence[str]) -> str:
    if layer_start < 0 or layer_end < layer_start:
        raise ValueError("Invalid LoRA layer range.")
    layers = "|".join(str(index) for index in range(layer_start, layer_end + 1))
    modules = "|".join(str(name) for name in targets)
    return rf"model\.language_model\.layers\.({layers})\.self_attn\.({modules})"


def load_qwen_runtime(config: Dict[str, Any], device: torch.device) -> QwenRuntime:
    from peft import LoraConfig, inject_adapter_in_model
    from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

    qwen_config = config["qwen"]
    model_path = Path(qwen_config["model_path"])
    if not (model_path / "model.safetensors").is_file():
        raise FileNotFoundError(model_path / "model.safetensors")
    dtype = torch_dtype_from_name(qwen_config.get("dtype", "bfloat16"))
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True,
        use_fast=True,
    )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(model_path),
        dtype=dtype,
        local_files_only=True,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    lora_config = qwen_config.get("lora", {})
    enabled = bool(lora_config.get("enabled", True))
    lora_module_names: List[str] = []
    if enabled:
        target_names = list(lora_config.get("target_modules", ["q_proj", "v_proj"]))
        layer_start = int(lora_config.get("layer_start", 0))
        layer_end = int(lora_config.get("layer_end", 27))
        target_regex = _text_layer_regex(layer_start, layer_end, target_names)
        adapter_config = LoraConfig(
            r=int(lora_config.get("rank", 16)),
            lora_alpha=int(lora_config.get("alpha", 32)),
            lora_dropout=float(lora_config.get("dropout", 0.05)),
            bias=str(lora_config.get("bias", "none")),
            target_modules=target_regex,
            inference_mode=False,
            init_lora_weights=True,
        )
        model = inject_adapter_in_model(adapter_config, model, adapter_name="zb3d")
        for name, module in model.named_modules():
            if hasattr(module, "lora_A") and "zb3d" in getattr(module, "lora_A"):
                lora_module_names.append(name)
        expected = (layer_end - layer_start + 1) * len(target_names)
        if len(lora_module_names) != expected:
            raise RuntimeError(
                f"LoRA injection mismatch: expected {expected}, found {len(lora_module_names)}"
            )
        for name, parameter in model.named_parameters():
            parameter.requires_grad_("lora_" in name)

    # ZB3D uses only the text tower.  Keeping the unused vision tower on CPU
    # saves GPU memory while C2 and future E6 share one language-model instance.
    model.model.language_model.to(device)
    model.lm_head.to(device)
    model.tie_weights()
    model.eval()
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    frozen = sum(parameter.numel() for parameter in model.parameters() if not parameter.requires_grad)
    return QwenRuntime(
        model=model,
        tokenizer=tokenizer,
        dtype=dtype,
        lora_enabled=enabled,
        lora_module_names=sorted(lora_module_names),
        trainable_parameter_count=int(trainable),
        frozen_parameter_count=int(frozen),
    )


def load_official_queries(
    checkpoint_path: Path,
    device: torch.device,
    num_classes: int = 2,
) -> torch.Tensor:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    key = "decoder.query.weight"
    if key not in state:
        matches = [name for name in state if name.endswith(key)]
        if len(matches) != 1:
            raise KeyError(f"Cannot uniquely locate {key} in {checkpoint_path}")
        key = matches[0]
    query = state[key].detach().float()
    if query.shape != (int(num_classes), 256):
        raise ValueError(
            f"Official Query shape must be [{num_classes},256], got {tuple(query.shape)}"
        )
    return query.unsqueeze(0).to(device)


class ZB3DCModule(nn.Module):
    """Observable C1-C6 module.  D and E remain explicit downstream contracts."""

    def __init__(
        self,
        config: Dict[str, Any],
        qwen_runtime: QwenRuntime,
        official_queries: torch.Tensor,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.config = config
        self.qwen_runtime = qwen_runtime
        self.qwen = qwen_runtime.model
        self.tokenizer = qwen_runtime.tokenizer
        self.device = device
        class_names = config.get("class_names", DEFAULT_CLASS_NAMES)
        self.class_names = list(class_names)
        if len(self.class_names) < 2:
            raise ValueError("ZB3D FRD3D requires Background plus at least one defect class.")
        self.num_classes = len(self.class_names)
        c1_config = config.get("c1", {})
        self.c1 = PointToVLAdapter(
            input_dim=int(c1_config.get("input_dim", 256)),
            qwen_dim=int(c1_config.get("qwen_dim", 2048)),
            output_tokens=int(c1_config.get("output_tokens", 64)),
            num_heads=int(c1_config.get("num_heads", 8)),
            dropout=float(c1_config.get("dropout", 0.0)),
        ).to(device)
        self.class_slots = nn.Parameter(torch.empty(self.num_classes, 2048, device=device))
        nn.init.normal_(self.class_slots, mean=0.0, std=0.02)
        self.c3 = CategoryPresenceHead().to(device)
        c6_config = config.get("c6", {})
        self.c6 = SceneConditionedQueryFusion(
            initial_gate=float(c6_config.get("initial_gate", 0.02)),
            alpha_max=float(c6_config.get("alpha_max", 0.10)),
        ).to(device)
        self.register_buffer("official_queries", official_queries.float(), persistent=True)

    def _prompt_ids(self, question: str) -> Tuple[str, torch.Tensor]:
        system_prompt = self.config.get("c2", {}).get(
            "system_prompt",
            "You are the fixed ZB3D 3D scene encoder. Identify which configured categories are present.",
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        encoded = self.tokenizer(
            prompt_text,
            add_special_tokens=False,
            return_tensors="pt",
        )
        return prompt_text, encoded.input_ids.to(self.device)

    def _embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.qwen.get_input_embeddings()(token_ids)

    def forward(
        self,
        b4_tokens: torch.Tensor,
        anchor_xyz: torch.Tensor,
        valid_mask: torch.Tensor,
        question: Union[str, Sequence[str]],
        answer_gt: Union[str, Sequence[str]],
        presence_gt: torch.Tensor,
        official_queries: Optional[torch.Tensor] = None,
        detach_query_inputs: bool = False,
    ) -> Dict[str, Any]:
        c1 = self.c1(b4_tokens.float(), anchor_xyz.float(), valid_mask.bool())
        e3d = c1.e3d.to(dtype=self.qwen_runtime.dtype)
        batch_size = int(e3d.shape[0])
        questions = [str(question)] if isinstance(question, str) else [str(item) for item in question]
        answers = [str(answer_gt)] if isinstance(answer_gt, str) else [str(item) for item in answer_gt]
        if len(questions) != batch_size or len(answers) != batch_size:
            raise ValueError(
                f"C2 text batch mismatch: B={batch_size}, questions={len(questions)}, answers={len(answers)}"
            )

        prompt_items = [self._prompt_ids(item) for item in questions]
        prompt_texts = [item[0] for item in prompt_items]
        prompt_id_items = [item[1] for item in prompt_items]
        eos_id = int(self.tokenizer.eos_token_id)
        answer_target_items: List[torch.Tensor] = []
        for answer in answers:
            ids = self.tokenizer(
                answer,
                add_special_tokens=False,
                return_tensors="pt",
            ).input_ids.to(self.device)
            answer_target_items.append(
                torch.cat(
                    (ids, torch.full((1, 1), eos_id, device=self.device, dtype=torch.long)),
                    dim=1,
                ).squeeze(0)
            )

        slots = self.class_slots.to(dtype=self.qwen_runtime.dtype)
        sequences: List[torch.Tensor] = []
        slot_ranges: List[Tuple[int, int]] = []
        prediction_positions: List[torch.Tensor] = []
        target_lengths = [int(item.numel()) for item in answer_target_items]
        max_targets = max(target_lengths)
        answer_targets = torch.full(
            (batch_size, max_targets), -100, device=self.device, dtype=torch.long
        )
        for batch_index in range(batch_size):
            prompt_embed = self._embed(prompt_id_items[batch_index]).squeeze(0)
            target = answer_target_items[batch_index]
            answer_targets[batch_index, : target.numel()] = target
            answer_input_ids = target[:-1]
            if answer_input_ids.numel():
                answer_embed = self._embed(answer_input_ids.unsqueeze(0)).squeeze(0)
            else:
                answer_embed = torch.empty(
                    (0, e3d.shape[-1]), device=self.device, dtype=self.qwen_runtime.dtype
                )
            slot_start_item = int(e3d.shape[1] + prompt_embed.shape[0])
            slot_end_item = slot_start_item + self.num_classes
            sequence = torch.cat(
                (e3d[batch_index], prompt_embed, slots, answer_embed), dim=0
            )
            sequences.append(sequence)
            slot_ranges.append((slot_start_item, slot_end_item))
            prediction_positions.append(
                torch.arange(
                    slot_end_item - 1,
                    slot_end_item - 1 + target.numel(),
                    device=self.device,
                )
            )

        max_sequence = max(int(item.shape[0]) for item in sequences)
        x_c2 = torch.zeros(
            (batch_size, max_sequence, e3d.shape[-1]),
            device=self.device,
            dtype=self.qwen_runtime.dtype,
        )
        attention_mask = torch.zeros(
            (batch_size, max_sequence), dtype=torch.long, device=self.device
        )
        for batch_index, sequence in enumerate(sequences):
            length = int(sequence.shape[0])
            x_c2[batch_index, :length] = sequence
            attention_mask[batch_index, :length] = 1
        language_output = self.qwen.model.language_model(
            inputs_embeds=x_c2,
            attention_mask=attention_mask,
            use_cache=False,
        )
        hidden = language_output.last_hidden_state
        hcls = torch.stack(
            [hidden[index, start:stop] for index, (start, stop) in enumerate(slot_ranges)],
            dim=0,
        )
        hans = hidden.new_zeros((batch_size, max_targets, hidden.shape[-1]))
        for batch_index, positions in enumerate(prediction_positions):
            hans[batch_index, : positions.numel()] = hidden[batch_index].index_select(0, positions)
        answer_logits = self.qwen.lm_head(hans)
        answer_token_loss = F.cross_entropy(
            answer_logits.float().reshape(-1, answer_logits.shape[-1]),
            answer_targets.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).reshape(batch_size, max_targets)
        answer_valid = answer_targets.ne(-100)
        loss_answer = (
            (answer_token_loss * answer_valid).sum(dim=1)
            / answer_valid.sum(dim=1).clamp_min(1)
        ).mean()
        presence_logits, presence_probability = self.c3(hcls)
        presence_gt = presence_gt.to(device=self.device, dtype=torch.float32).reshape(
            batch_size, self.num_classes
        )
        loss_presence = F.binary_cross_entropy_with_logits(presence_logits, presence_gt)
        q_official = self.official_queries if official_queries is None else official_queries
        if q_official.ndim == 2:
            q_official = q_official.unsqueeze(0)
        q_official = q_official.expand(hcls.shape[0], -1, -1)
        hcls_for_query = hcls.detach() if detach_query_inputs else hcls
        presence_for_query = (
            presence_probability.detach() if detach_query_inputs else presence_probability
        )
        delta_q_language, glang, alpha = self.c6(
            hcls_for_query,
            presence_for_query,
            q_official,
        )
        teacher_prediction_ids = answer_logits.argmax(dim=-1)
        return {
            "c1": c1,
            "prompt_text": prompt_texts[0] if batch_size == 1 else prompt_texts,
            "prompt_ids": prompt_id_items[0] if batch_size == 1 else prompt_id_items,
            "answer_target_ids": answer_targets,
            "teacher_prediction_ids": teacher_prediction_ids,
            "x_c2": x_c2,
            "attention_mask": attention_mask,
            "slot_start": slot_ranges[0][0] if batch_size == 1 else [item[0] for item in slot_ranges],
            "slot_end": slot_ranges[0][1] if batch_size == 1 else [item[1] for item in slot_ranges],
            "hcls": hcls,
            "hans": hans,
            "presence_logits": presence_logits,
            "presence_probability": presence_probability,
            "answer_logits": answer_logits,
            "loss_presence": loss_presence,
            "loss_answer": loss_answer,
            "official_queries": q_official,
            "query_inputs_detached": bool(detach_query_inputs),
            "glang": glang,
            "alpha": alpha,
            "delta_q_language": delta_q_language,
        }

    @torch.no_grad()
    def generate_scene_answer(
        self,
        e3d: torch.Tensor,
        question: str,
        max_new_tokens: int = 32,
        min_new_tokens: int = 8,
    ) -> Tuple[str, List[int]]:
        _, prompt_ids = self._prompt_ids(question)
        prompt_embeds = self._embed(prompt_ids)
        slots = self.class_slots.unsqueeze(0).to(dtype=self.qwen_runtime.dtype)
        prefix = torch.cat((e3d.to(self.qwen_runtime.dtype), prompt_embeds, slots), dim=1)
        attention_mask = torch.ones(prefix.shape[:2], dtype=torch.long, device=self.device)
        output = self.qwen.model.language_model(
            inputs_embeds=prefix,
            attention_mask=attention_mask,
            use_cache=True,
        )
        generated: List[int] = []
        eos_id = int(self.tokenizer.eos_token_id)
        min_new_tokens = max(0, min(int(min_new_tokens), int(max_new_tokens)))
        for step in range(int(max_new_tokens)):
            logits = self.qwen.lm_head(output.last_hidden_state[:, -1]).float()
            # An untrained 3D adapter commonly makes EOS the first-token argmax.
            # Masking EOS for a short, explicit minimum lets the structure probe
            # expose the raw language interface without pretending it is accurate.
            if step < min_new_tokens:
                logits[:, eos_id] = torch.finfo(logits.dtype).min
            next_id = int(logits.argmax(dim=-1).item())
            if next_id == eos_id:
                break
            generated.append(next_id)
            next_tensor = torch.tensor([[next_id]], device=self.device, dtype=torch.long)
            attention_mask = torch.cat(
                (attention_mask, torch.ones((1, 1), dtype=torch.long, device=self.device)),
                dim=1,
            )
            output = self.qwen.model.language_model(
                input_ids=next_tensor,
                attention_mask=attention_mask,
                past_key_values=output.past_key_values,
                use_cache=True,
            )
        text = self.tokenizer.decode(
            generated,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ).strip()
        return text, generated


def gradient_report(module: nn.Module) -> Dict[str, Any]:
    groups = {
        "C1": ("c1.",),
        "C2_class_slots": ("class_slots",),
        "C3": ("c3.",),
        "C6": ("c6.",),
        "Qwen_LoRA": ("qwen.",),
    }
    report: Dict[str, Any] = {}
    for group, prefixes in groups.items():
        entries = []
        squared_norm = 0.0
        for name, parameter in module.named_parameters():
            if not any(name == prefix or name.startswith(prefix) for prefix in prefixes):
                continue
            if group == "Qwen_LoRA" and "lora_" not in name:
                continue
            if parameter.grad is None:
                continue
            grad = parameter.grad.detach().float()
            norm = float(torch.linalg.vector_norm(grad).item())
            squared_norm += norm * norm
            entries.append({"name": name, "shape": list(parameter.shape), "grad_norm": norm})
        report[group] = {
            "gradient_tensor_count": len(entries),
            "total_grad_norm": math.sqrt(squared_norm),
            "first_three": entries[:3],
        }
    return report

