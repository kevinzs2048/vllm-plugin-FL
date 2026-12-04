"""MR-V100 small-batch, symmetric group-32 W4 routed experts."""
import os
from functools import partial, wraps
from pathlib import Path

import torch


SINGLE_TOKEN_TILES = {1024: (32, 64, 2), 2048: (64, 32, 4)}
BATCHED_TILE = (32, 32, 2)


def install_gemv():
    from flag_gems.fused.qwen4_w4a16_expert_dot import qwen4_expert_dot
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
        TritonWNA16Experts, _resize_cache,
    )
    original = TritonWNA16Experts.apply
    if getattr(original, "_qwen4_g32_decode", False):
        return

    enable_b2 = os.environ.get("VLLM_FL_QWEN4_MOE_B2") == "1"
    if enable_b2:
        from flag_gems.fused.qwen4_w4a16_expert_direct import qwen4_expert_direct

    enable_word = os.environ.get("VLLM_FL_QWEN4_MOE_WORD") == "1"
    if enable_word:
        from flag_gems.fused.qwen4_w4a16_expert_word import qwen4_expert_word

    single_project = qwen4_expert_dot
    bitcode = os.environ.get("VLLM_FL_QWEN4_MR100_STAGED_BC")
    if bitcode:
        from flag_gems.runtime.backend._iluvatar.fused.qwen4_w4a16_staged import qwen4_expert_staged

        single_project = partial(qwen4_expert_staged, bitcode=str(Path(bitcode).resolve(strict=True)))

    if os.environ.get("VLLM_FL_MR100_NATIVE") == "1":
        from mr100_native import make_project

        single_project = make_project(qwen4_expert_dot)

    use_layout_graphs = os.environ.get("MR_LAYOUT_COLD_GRAPH") == "1"
    if use_layout_graphs:
        from vllm_fl.patches import qwen4_expert_layout

    @wraps(original)
    def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids,
              activation, global_num_experts, expert_map, a1q_scale, a2_scale,
              workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input):
        tokens = hidden_states.shape[0]
        quant = self.quant_config
        if not (
            1 <= tokens <= 4 and hidden_states.shape == (tokens, 2048) and hidden_states.dtype == torch.bfloat16
            and w1.shape == (256, 1024, 1024) and w2.shape == (256, 2048, 256)
            and w1.dtype == w2.dtype == torch.uint8
            and topk_ids.shape == topk_weights.shape == (tokens, 8)
            and hidden_states.is_contiguous() and topk_ids.is_contiguous() and topk_weights.is_contiguous()
            and self.adjust_N_for_activation(1024, activation) == 512
            and quant.use_int4_w4a16 and self.block_shape[-1] == 32
            and self.quant_dtype is None and quant.w1_zp is None and quant.w2_zp is None
            and expert_map is None and a1q_scale is None and a2_scale is None
            and not apply_router_weight_on_input and global_num_experts in (-1, 256)
            and self.w1_scale.shape == (256, 1024, 64)
            and self.w2_scale.shape == (256, 2048, 16)
        ):
            return original(self, output, hidden_states, w1, w2, topk_weights, topk_ids,
                            activation, global_num_experts, expert_map, a1q_scale, a2_scale,
                            workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input)
        gate_tile = SINGLE_TOKEN_TILES[1024] if tokens == 1 else BATCHED_TILE
        down_tile = SINGLE_TOKEN_TILES[2048] if tokens == 1 else BATCHED_TILE
        intermediate = _resize_cache(workspace2, (tokens * 8, 1024))
        active = _resize_cache(workspace13, (tokens * 8, self.adjust_N_for_activation(1024, activation)))
        final = _resize_cache(workspace2, (tokens, 8, 2048))
        gate_project = single_project if tokens == 1 else qwen4_expert_dot
        if enable_b2 and tokens == 2 and self.w1_scale.dtype == torch.bfloat16:
            gate_project = qwen4_expert_direct
            gate_tile = (2, 32, 2)
        down_project = single_project if tokens == 1 else qwen4_expert_dot
        if (enable_word and tokens == 2 and w1.is_contiguous() and w2.is_contiguous()
                and self.w1_scale.dtype == self.w2_scale.dtype == torch.bfloat16
                and self.w1_scale.stride(-1) == self.w2_scale.stride(-1) == 1):
            gate_project = down_project = qwen4_expert_word
            gate_tile, down_tile = (4, 256, 4), (8, 64, 2)
        if use_layout_graphs and tokens == 1:
            gate_project = qwen4_expert_layout.wrap(gate_project)
            down_project = qwen4_expert_layout.wrap(down_project)
        gate_project(hidden_states, w1, intermediate, self.w1_scale, topk_ids,
                         topk_weights, 8, False, *gate_tile)
        self.activation(activation, active, intermediate)
        down_project(active, w2, final, self.w2_scale, topk_ids,
                         topk_weights, 1, True, *down_tile)
        self.moe_sum(final, output)

    apply._qwen4_g32_decode = True
    TritonWNA16Experts.apply = apply
    if use_layout_graphs:
        qwen4_expert_layout.install()
