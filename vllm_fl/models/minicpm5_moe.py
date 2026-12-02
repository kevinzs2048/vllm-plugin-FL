# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniCPM5 MoE adapted from the existing checkpoint implementation.

Reuses upstream vLLM attention, fused MoE, and quantized Linear kernels.
The checkpoint uses GQA with head-interleaved query/output gates, no QK
normalization, full RoPE, and FP32 sigmoid/noaux_tc routing,
matching the team SGLang implementation.

FL_MINICPM5_CPU_DECODE_GRAPH=1 optionally captures only the single-token
CPU forward with torch.compile(backend="eager"). This removes module/control
dispatch while retaining the original ATen and TLE Raw arithmetic, rather than
Inductor's BF16 fusion. It requires quantized, single-sequence, non-speculative
execution with vLLM enforce_eager=True. G32 leaves must support workers=0 so
each call resolves the current phase thread count inside the operator.
"""

import copy
import os
import platform
from collections.abc import Iterable
from itertools import islice

import torch
import torch.nn.functional as F
from torch import nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.fused_moe import fused_moe_make_expert_params_mapping
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.deepseek_v2 import DeepseekV2MLP, DeepseekV2MoE
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    LocalArgmaxMixin,
    SupportsEagle,
    SupportsEagle3,
    SupportsLoRA,
    SupportsPP,
    SupportsQuant,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    extract_layer_index,
    is_pp_missing_parameter,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)
from vllm.sequence import IntermediateTensors


class MiniCPM5Attention(nn.Module):
    def __init__(self, vllm_config: VllmConfig, prefix: str):
        super().__init__()
        c = vllm_config.model_config.hf_config
        tp = get_tensor_model_parallel_world_size()
        if c.num_attention_heads % tp:
            raise ValueError("num_attention_heads must be divisible by TP size")
        if c.num_key_value_heads >= tp:
            if c.num_key_value_heads % tp:
                raise ValueError("num_key_value_heads must be divisible by TP size")
        elif tp % c.num_key_value_heads:
            raise ValueError("TP size must be divisible by num_key_value_heads")
        self.num_heads = c.num_attention_heads // tp
        self.num_kv_heads = max(1, c.num_key_value_heads // tp)
        self.head_dim = c.head_dim
        self.gated = c.use_gated_attention
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.qkv_proj = QKVParallelLinear(
            c.hidden_size,
            self.head_dim,
            c.num_attention_heads * (2 if self.gated else 1),
            c.num_key_value_heads,
            bias=c.attention_bias,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            c.num_attention_heads * self.head_dim,
            c.hidden_size,
            bias=c.attention_bias,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.o_proj",
        )
        rope_parameters = getattr(c, "rope_parameters", None) or {
            "rope_type": "default",
            "rope_theta": c.rope_theta,
        }
        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=c.max_position_embeddings,
            rope_parameters=rope_parameters,
        )
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.head_dim**-0.5,
            num_kv_heads=self.num_kv_heads,
            cache_config=vllm_config.cache_config,
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.attn",
        )
        from vllm.platforms import current_platform

        if current_platform.is_cpu():
            from vllm_fl.attention.cpu import enable_inline_cpu_kv_update

            enable_inline_cpu_kv_update(self.attn)

    def forward(self, positions, hidden_states):
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split(
            [self.q_size * (2 if self.gated else 1), self.kv_size, self.kv_size],
            dim=-1,
        )
        gate = None
        if self.gated:
            # HF reference: [token, head, 2 * head_dim], then split last axis.
            q, gate = q.reshape(-1, self.num_heads, 2 * self.head_dim).chunk(2, -1)
            q = q.reshape(-1, self.q_size)
            gate = gate.reshape(-1, self.q_size)
        q, k = self.rotary_emb(positions, q, k)
        out = self.attn(q, k, v)
        if gate is not None:
            out = out * gate.sigmoid()
        return self.o_proj(out)[0]


class MiniCPM5Gate(nn.Module):
    def __init__(
        self,
        weight: nn.Parameter,
        correction_bias: nn.Parameter,
        stable_max_rows: int = 0,
    ):
        super().__init__()
        self.weight = weight
        self.e_score_correction_bias = correction_bias
        self.stable_max_rows = stable_max_rows
        self.ordered_projection = None

    def prepare_cpu_weight(self) -> int:
        """Keep the canonical parameter in the FP32 dtype used by routing.

        This preserves parameter identity and reloads; there is no stale
        secondary weight cache. The return value is the extra resident bytes.
        """
        if self.weight.device.type != "cpu" or self.weight.dtype not in (
            torch.float16,
            torch.bfloat16,
        ):
            return 0
        old_bytes = self.weight.numel() * self.weight.element_size()
        self.weight.data = self.weight.data.float()
        return self.weight.numel() * self.weight.element_size() - old_bytes

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, None]:
        x, weight = hidden_states.float(), self.weight.float()
        if (
            self.ordered_projection is not None
            and x.shape[0] == 1
            and x.is_contiguous()
        ):
            return self.ordered_projection(x, weight), None
        if 1 < x.shape[0] <= self.stable_max_rows:
            # FP32 GEMM and GEMV can differ by a few ULPs. Routing weights can
            # turn those into BF16 rounding differences and diverging KV states
            # during speculative verification. Keep small W4 batches on the
            # same per-row FP32 reduction as ordinary single-token decoding.
            return torch.cat([F.linear(row, weight) for row in x.split(1)], 0), None
        return F.linear(x, weight), None


class MiniCPM5DecoderLayer(nn.Module):
    def __init__(self, vllm_config: VllmConfig, prefix: str):
        super().__init__()
        c = vllm_config.model_config.hf_config
        self.self_attn = MiniCPM5Attention(vllm_config, f"{prefix}.self_attn")
        layer = extract_layer_index(prefix)
        if layer < c.first_k_dense_replace:
            self.mlp = DeepseekV2MLP(
                c.hidden_size,
                c.intermediate_size,
                c.hidden_act,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.mlp",
            )
        else:
            # HF MiniCPM5 router hard-codes these semantics, while config's
            # inherited topk_method default is "greedy". Do not mutate config.
            moe_config = copy.copy(c)
            moe_config.topk_method = "noaux_tc"
            moe_config.scoring_func = "sigmoid"
            moe_config.moe_router_dtype = "float32"
            self.mlp = DeepseekV2MoE(
                moe_config,
                vllm_config.parallel_config,
                quant_config=vllm_config.quant_config,
                prefix=f"{prefix}.mlp",
            )
            if self.mlp.is_fusion_moe_shared_experts_enabled:
                raise NotImplementedError(
                    "MiniCPM5-15B-A2.5B does not support ROCm AITER shared "
                    "expert fusion yet. Set "
                    "VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=0 to disable it."
                )
            gate = self.mlp.gate
            self.mlp.gate = MiniCPM5Gate(
                gate.weight,
                gate.e_score_correction_bias,
                stable_max_rows=16 if vllm_config.quant_config is not None else 0,
            )
            self.mlp.experts.gate = self.mlp.gate
        self.input_layernorm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)

    def forward(self, positions, hidden_states, residual):
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions, hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        return self.mlp(hidden_states), residual


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": {0: "b"},
        "positions": {0: "b"},
        "intermediate_tensors": {0: "b"},
        "inputs_embeds": {0: "b"},
    },
)
class MiniCPM5Model(nn.Module, EagleModelMixin):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        if vllm_config.parallel_config.world_size != 1:
            raise NotImplementedError(
                "The MiniCPM5 Arm v0.24 port currently requires TP=PP=1"
            )
        self.config = config
        self.quant_config = vllm_config.quant_config
        self.vocab_size = config.vocab_size

        pp_group = get_pp_group()
        if pp_group.is_first_rank or (
            config.tie_word_embeddings and pp_group.is_last_rank
        ):
            self.embed_tokens = VocabParallelEmbedding(
                self.vocab_size, config.hidden_size, quant_config=self.quant_config
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: MiniCPM5DecoderLayer(vllm_config=vllm_config, prefix=prefix),
            prefix=f"{prefix}.layers",
        )
        if pp_group.is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        pp_group = get_pp_group()
        aux_hidden_states: list[torch.Tensor] = []
        if pp_group.is_first_rank:
            hidden_states = (
                inputs_embeds
                if inputs_embeds is not None
                else self.embed_input_ids(input_ids)
            )
            residual = None
            self._maybe_add_hidden_state(
                aux_hidden_states, self.start_layer, hidden_states, residual
            )
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]

        for layer_idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer),
            start=self.start_layer,
        ):
            hidden_states, residual = layer(positions, hidden_states, residual)
            self._maybe_add_hidden_state(
                aux_hidden_states, layer_idx + 1, hidden_states, residual
            )

        if not pp_group.is_last_rank:
            return IntermediateTensors(
                {
                    "hidden_states": hidden_states,
                    "residual": residual,
                }
            )

        hidden_states, _ = self.norm(hidden_states, residual)
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked: list[tuple[str, str, str | int]] = [
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]
        expert_mapping = fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.n_routed_experts,
            num_redundant_experts=0,
        )
        params = dict(self.named_parameters())
        loaded = set()
        for name, weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue
            if ".experts." in name:
                for param_name, weight_name, expert_id, shard_id in expert_mapping:
                    if weight_name not in name:
                        continue
                    mapped = name.replace(weight_name, param_name)
                    if is_pp_missing_parameter(mapped, self):
                        break
                    param = params[mapped]
                    param.weight_loader(
                        param, weight, mapped, shard_id=shard_id, expert_id=expert_id
                    )
                    loaded.add(mapped)
                    break
                else:
                    raise KeyError(f"Unmapped expert tensor: {name}")
                continue
            for param_name, weight_name, dense_shard_id in stacked:
                if weight_name not in name:
                    continue
                mapped = name.replace(weight_name, param_name)
                if is_pp_missing_parameter(mapped, self):
                    break
                param = params[mapped]
                param.weight_loader(param, weight, dense_shard_id)
                loaded.add(mapped)
                break
            else:
                if is_pp_missing_parameter(name, self):
                    continue
                if name.endswith(".bias") and name not in params:
                    continue
                param = params[name]
                getattr(param, "weight_loader", default_weight_loader)(param, weight)
                loaded.add(name)
        return loaded


class MiniCPM5MoEForCausalLM(
    LocalArgmaxMixin,
    nn.Module,
    SupportsLoRA,
    SupportsPP,
    SupportsEagle,
    SupportsEagle3,
    SupportsQuant,
):
    # The custom loader maps expert projections separately from dense projections.
    hf_to_vllm_mapper = WeightsMapper()
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }
    embedding_modules = {
        "embed_tokens": "input_embeddings",
        "lm_head": "output_embeddings",
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        if vllm_config.parallel_config.enable_eplb:
            raise NotImplementedError(
                "MiniCPM5-15B-A2.5B does not support EPLB. "
                "Omit --enable-eplb to use expert parallelism."
            )
        config = vllm_config.model_config.hf_config
        self.config = config
        from vllm import _custom_ops
        from vllm.platforms import current_platform

        self._prepare_cpu_router_weights = (
            current_platform.is_cpu() and vllm_config.model_config.enforce_eager
        )

        self._stable_lm_head_rows = (
            16
            if vllm_config.quant_config is not None and _custom_ops._supports_onednn
            else 0
        )
        self.model = MiniCPM5Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )

        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=vllm_config.quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
            if config.tie_word_embeddings:
                self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
            self.logits_processor = LogitsProcessor(
                config.vocab_size, scale=getattr(config, "logit_scale", 1.0)
            )
        else:
            self.lm_head = PPMissingLayer()
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )
        self._cpu_decode_graph = None
        self._head_thread_policy = None
        decode_graph = os.environ.get("FL_MINICPM5_CPU_DECODE_GRAPH", "0")
        if decode_graph not in {"0", "1"}:
            raise ValueError("FL_MINICPM5_CPU_DECODE_GRAPH must be 0 or 1")
        if decode_graph == "1":
            if (
                not current_platform.is_cpu()
                or not vllm_config.model_config.enforce_eager
                or vllm_config.quant_config is None
                or vllm_config.speculative_config is not None
                or vllm_config.scheduler_config.max_num_seqs != 1
            ):
                raise ValueError(
                    "CPU decode graph requires quantized CPU, eager vLLM, "
                    "one sequence and no speculative decoding"
                )
            head_threads = int(os.environ.get("FL_ARM_DECODE_LINEAR_THREADS", "0"))
            if head_threads:
                if not 1 <= head_threads <= 64:
                    raise ValueError("FL_ARM_DECODE_LINEAR_THREADS must be in [1,64] when active")
                if os.environ.get("VLLM_CPU_OMP_THREADS_BIND") != "nobind":
                    raise ValueError("Decode head threads require an unbound CPU phase worker")
                self._head_thread_policy = (int(os.environ["FL_CPU_DECODE_THREADS"]), head_threads)
            # Capture module/control overhead without Inductor's BF16 fusion
            # changes. Parameters stay live graph inputs; weights are not copied.
            from vllm_fl.ops.minicpm5_cpu_layers import make_layer_backend

            backend = make_layer_backend(vllm_config)
            self._cpu_decode_graph = torch.compile(
                self._forward_model, backend=backend, fullgraph=True, dynamic=False
            )

        if os.environ.get("FL_MINICPM5_CPU_ORDERED_ROUTER") == "1":
            if (
                self._cpu_decode_graph is None
                or platform.system() != "Linux"
                or platform.machine() != "aarch64"
                or config.hidden_size != 2048
                or config.n_routed_experts != 160
            ):
                raise ValueError(
                    "Ordered router requires the Linux Arm MiniCPM5-15B CPU decode graph"
                )
            from vllm_fl.ops.arm_operator_backend import flaggems_ops

            project = flaggems_ops("w4a8_g32").router_gemv_ordered
            for layer in self.model.layers:
                gate = getattr(getattr(layer, "mlp", None), "gate", None)
                if isinstance(gate, MiniCPM5Gate):
                    gate.ordered_projection = project

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        if (
            self._cpu_decode_graph is not None
            and input_ids is not None
            and input_ids.numel() == 1
            and inputs_embeds is None
        ):
            return self._cpu_decode_graph(
                input_ids, positions, intermediate_tensors, inputs_embeds
            )
        return self._forward_model(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )

    def _forward_model(
        self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None
    ):
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        if getattr(self, "_head_thread_policy", None) and hidden_states.shape[0] == 1:
            body_threads, head_threads = self._head_thread_policy
            if body_threads != head_threads and torch.get_num_threads() == body_threads:
                torch._C.set_num_threads(head_threads)
                try:
                    return self._compute_logits(hidden_states)
                finally:
                    torch._C.set_num_threads(body_threads)
        return self._compute_logits(hidden_states)

    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self._compute_logits(hidden_states)

    def _compute_logits(self, hidden_states):
        if 1 < hidden_states.shape[0] <= self._stable_lm_head_rows:
            # The Arm oneDNN BF16 head can choose different reductions for
            # GEMV and GEMM. Preserve decode's logits for speculative checking;
            # close candidates can otherwise round to different greedy tokens.
            return torch.cat(
                [
                    self.logits_processor(self.lm_head, row)
                    for row in hidden_states.split(1)
                ],
                dim=0,
            )
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stream = None
        if (getattr(self.config, "quantization_config", None) or {}).get(
            "quant_method"
        ) == "compressed-tensors":
            from vllm_fl.quantization.streamed_experts import StreamedExperts

            stream = StreamedExperts(self)
            weights = stream.weights(weights)
        loaded = AutoWeightsLoader(self).load_weights(weights)
        if stream is not None:
            loaded.update(stream.loaded_names)
            self.streamed_loading_report = stream.report
        if self._prepare_cpu_router_weights:
            gates = (
                getattr(getattr(layer, "mlp", None), "gate", None)
                for layer in self.model.layers
            )
            self.cpu_router_preparation_extra_bytes = sum(
                gate.prepare_cpu_weight()
                for gate in gates
                if isinstance(gate, MiniCPM5Gate)
            )
        return loaded

    def get_expert_mapping(self):
        return fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.n_routed_experts,
            num_redundant_experts=0,
        )
