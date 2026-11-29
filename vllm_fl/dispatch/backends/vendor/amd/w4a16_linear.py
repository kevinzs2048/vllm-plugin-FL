# Copyright (c) 2026 BAAI. All rights reserved.

"""FlagGems W4A16 (uint4b8, grouped) linear kernel for vLLM's mixed-precision
linear layer on AMD.

vLLM's ROCm candidates are either HIP (``_rocm_C`` -- absent from the empty
build) or vLLM's own Triton GEMM.  This kernel keeps the compressed-tensors
checkpoint layout (``[N, K//8]`` int32, ``[N, K//G]`` scales) and runs the
FlagGems ``w4a16_gemm`` Triton kernel.
"""

from __future__ import annotations

import torch

from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import (
    MPLinearKernel,
    MPLinearLayerConfig,
)
from vllm.model_executor.parameter import BasevLLMParameter, permute_param_layout_
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types

_SUPPORTED_GROUPS = (32, 64, 128)


# Under torch.compile the GEMM is one opaque op: Dynamo cannot trace the
# FlagGems launcher (logger calls, autotuner).
_w4a16_lib = torch.library.Library("vllm_fl_w4a16", "DEF")
_w4a16_lib.define(
    "linear(Tensor x, Tensor w_q, Tensor w_s, int group_size, Tensor? bias) -> Tensor"
)


@torch.library.impl(_w4a16_lib, "linear", "CompositeExplicitAutograd")
def _w4a16_linear_impl(x, w_q, w_s, group_size, bias):
    from flag_gems.fused.w4a16_gemm import w4a16_gemm

    return w4a16_gemm(x, w_q, w_s, group_size, bias)


@torch.library.register_fake("vllm_fl_w4a16::linear")
def _w4a16_linear_fake(x, w_q, w_s, group_size, bias):
    return x.new_empty((x.shape[0], w_q.shape[0]))


class FlagGemsW4A16LinearKernel(MPLinearKernel):
    SUPPORTED_QUANT_TYPES = [scalar_types.uint4b8]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @classmethod
    def can_implement(cls, c: MPLinearLayerConfig) -> tuple[bool, str | None]:
        if not current_platform.is_rocm():
            return False, "FlagGems W4A16 kernel is enabled for AMD ROCm only"
        if c.weight_type not in cls.SUPPORTED_QUANT_TYPES:
            return False, f"quant type {c.weight_type} not supported"
        if c.act_type not in (torch.float16, torch.bfloat16):
            return False, "only fp16/bf16 activations"
        if c.zero_points:
            return False, "asymmetric (zero-point) weights not supported"
        if getattr(c, "has_g_idx", False):
            return False, "act-order (g_idx) not supported"
        K, N = c.partition_weight_shape
        if c.group_size not in _SUPPORTED_GROUPS:
            return False, f"group size {c.group_size} not in {_SUPPORTED_GROUPS}"
        if K % c.group_size or K % 8:
            return False, f"K={K} not divisible by group size / pack factor"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        def w_q_layout(x: BasevLLMParameter) -> BasevLLMParameter:
            # checkpoint: [N, K//8] int32, K packed (input_dim=1, output_dim=0)
            permute_param_layout_(x, input_dim=1, output_dim=0, packed_dim=1)
            x.data = x.data.contiguous()
            return x

        act_dtype = self.config.act_type

        def w_s_layout(x: BasevLLMParameter) -> BasevLLMParameter:
            permute_param_layout_(x, input_dim=1, output_dim=0)
            # convert once here instead of a cast kernel on every forward
            x.data = x.data.to(act_dtype).contiguous()
            return x

        self._transform_param(layer, self.w_q_name, w_q_layout)
        self._transform_param(layer, self.w_s_name, w_s_layout)

    def apply_weights(
        self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        from flag_gems.fused.w4a16_gemm import w4a16_gemm

        c = self.config
        w_q, w_s = self._get_weight_params(layer)[:2]
        x_2d = x.reshape(-1, x.shape[-1])
        if x_2d.stride(-1) != 1:
            x_2d = x_2d.contiguous()
        if w_s.dtype != x.dtype:  # only if act dtype differs from config
            w_s = w_s.to(x.dtype)
        if torch.compiler.is_compiling():
            y = torch.ops.vllm_fl_w4a16.linear(x_2d, w_q, w_s, c.group_size, bias)
        else:
            y = w4a16_gemm(x_2d, w_q, w_s, c.group_size, bias)
        return y.reshape(x.shape[:-1] + (c.partition_weight_shape[1],))


def register_first_for_rocm() -> None:
    """Put the FlagGems kernel at the head of vLLM's ROCm candidate list."""
    import vllm.model_executor.kernels.linear as L
    from vllm.platforms import PlatformEnum, current_platform

    # The FL platform registers as PlatformEnum.OOT; cover ROCM as well.
    for key in {getattr(current_platform, "_enum", PlatformEnum.OOT), PlatformEnum.ROCM}:
        lst = L._POSSIBLE_KERNELS.setdefault(key, [])
        if FlagGemsW4A16LinearKernel not in lst:
            lst.insert(0, FlagGemsW4A16LinearKernel)
