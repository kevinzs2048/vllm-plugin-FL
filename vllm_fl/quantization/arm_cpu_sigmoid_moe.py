# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Arm W4A8 G32 expert backend preserving FP32 sigmoid/bias routing.

vLLM 0.24's CPU INT4 backend only implements softmax routing. Do not feed
MiniCPM5 logits into that path: expert IDs and uncorrected sigmoid weights
must both match the model contract. The runner owns final routed scaling.
"""

import torch
from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
from vllm.model_executor.layers.fused_moe.experts.cpu_int4_moe import CPUExpertsInt4


class ArmSigmoidW4A8Experts(CPUExpertsInt4):
    @staticmethod
    def _supports_quant_scheme(weight_key, activation_key):
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            kInt4W4A8StaticGroup32Sym,
        )

        return weight_key == kInt4W4A8StaticGroup32Sym and activation_key is None

    @staticmethod
    def _supports_routing_method(routing_method, weight_key, activation_key):
        return routing_method == RoutingMethodType.DeepSeekV3

    def apply(
        self,
        hidden_states,
        w1,
        w2,
        router_logits,
        activation,
        global_num_experts,
        expert_map,
        a1q_scale,
        apply_router_weight_on_input,
        num_expert_group=None,
        e_score_correction_bias=None,
        routed_scaling_factor=None,
        topk_group=None,
    ):
        from vllm.model_executor.layers.fused_moe.cpu_fused_moe import select_experts
        from vllm_fl.ops.arm_operator_backend import flaggems_ops

        if (
            expert_map is not None
            or apply_router_weight_on_input
            or self.quant_config.block_shape[1] != 32
            or self._activation_kind(activation) != 2
            or router_logits.dtype != torch.float32
            or num_expert_group is None
            or topk_group is None
            or e_score_correction_bias is None
        ):
            raise ValueError("Unsupported Arm sigmoid W4A8 routing contract")
        gates, ids = select_experts(
            hidden_states=hidden_states,
            router_logits=router_logits,
            top_k=self.moe_config.experts_per_token,
            use_grouped_topk=True,
            renormalize=True,
            topk_group=topk_group,
            num_expert_group=num_expert_group,
            scoring_func="sigmoid",
            routed_scaling_factor=routed_scaling_factor or 1.0,
            e_score_correction_bias=e_score_correction_bias,
        )
        x = hidden_states.float().contiguous()
        ids = ids.long().contiguous()
        gates = gates.float().contiguous()
        h = self.moe_config.hidden_dim
        inter = self.moe_config.intermediate_size_per_partition
        if x.shape[0] == 1:
            result = flaggems_ops("w4a8_g32").moe_decode(
                x, ids, gates, w1, w2, h, inter, 32
            )
        else:
            # Functional baseline for prefill/verification. The same selected
            # routing tensors enter vLLM's native INT4 arithmetic, not its router.
            result = torch.ops._C.dynamic_4bit_int_moe(
                x, ids, gates, w1, w2, h, inter, 2 * inter, 32, False, 2
            )
        return result.to(hidden_states.dtype)


def install_arm_sigmoid_w4a8():
    from vllm.model_executor.layers.fused_moe.oracle import w4a8_int8 as oracle

    original = oracle.backend_to_kernel_cls
    if getattr(original, "_fl_arm_sigmoid_w4a8", False):
        return False

    def backend_to_kernel_cls(backend):
        classes = original(backend)
        if backend == oracle.W4A8Int8MoeBackend.CPU_INT4:
            from vllm.config import get_current_vllm_config_or_none

            config = get_current_vllm_config_or_none()
            if (
                config is not None
                and config.model_config.hf_config.model_type == "minicpm5_moe"
            ):
                return [ArmSigmoidW4A8Experts, *classes]
        return classes

    backend_to_kernel_cls._fl_arm_sigmoid_w4a8 = True
    oracle.backend_to_kernel_cls = backend_to_kernel_cls
    return True
