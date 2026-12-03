# Copyright (c) 2026 BAAI. All rights reserved.

"""FlagGems W4A16 (uint4b8) and W8A16 (uint8b128), grouped, linear kernel for
vLLM's mixed-precision linear layer on AMD.

vLLM's ROCm candidates are either HIP (``_rocm_C`` -- absent from the empty
build) or vLLM's own Triton GEMM.  This kernel keeps the compressed-tensors
checkpoint layout (``[N, K//8]`` int32, ``[N, K//G]`` scales) and runs the
FlagGems ``w4a16_gemm`` Triton kernel.  8-bit checkpoints (``[N, K//4]``
int32, +128 bias) are unpacked once at load time to signed int8 ``[N, K]``
(same bytes) and run the FlagGems ``w8a16_gemm`` kernel.
"""

from __future__ import annotations

import os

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

    y = _w4a16_prefill_bf16(x, w_q, w_s, group_size, bias)
    return y if y is not None else w4a16_gemm(x, w_q, w_s, group_size, bias)


@torch.library.register_fake("vllm_fl_w4a16::linear")
def _w4a16_linear_fake(x, w_q, w_s, group_size, bias):
    return x.new_empty((x.shape[0], w_q.shape[0]))


# Prefill (M >= _W8A16_BF16_MIN_M): run W8A16 projections as a BF16 GEMM on a copy dequantized
# once (same values the K-loop dequant produces: bf16(int8 * scale) -> outputs bit-identical).
# gfx1151 M=8000: 12288x2048 19.8 -> 15.9 ms, 9216x2048 14.8 -> 12.2, 2048x4096 6.6 -> 5.1
# (~/qwen4-fl/t4/opt/bench_w8a16_bf16copy.txt); narrow N (GDN ba, N=64) stays on the int8 kernel.
# Costs one BF16 copy per eligible layer (~2.6 GB on Qwen4 W4A16); decode keeps the int8 GEMV.
_W8A16_BF16 = os.environ.get("VLLM_FL_W8A16_PREFILL_BF16", "1") == "1"
_W8A16_BF16_MIN_M = int(os.environ.get("VLLM_FL_W8A16_PREFILL_BF16_MIN_M", "512"))
_W8A16_BF16_CACHE: dict = {}


def _w8a16_prefill_bf16(x, w, w_s, group_size, bias):
    if not (_W8A16_BF16 and x.shape[0] >= _W8A16_BF16_MIN_M and w.shape[0] >= 256
            and x.dtype in (torch.bfloat16, torch.float16)):
        return None
    ent = _W8A16_BF16_CACHE.get(w.data_ptr())
    if ent is None or ent[1] is not w:
        with torch.no_grad():
            wd = (w.float() * w_s.float().repeat_interleave(group_size, dim=1)).to(x.dtype).contiguous()
        ent = _W8A16_BF16_CACHE[w.data_ptr()] = (wd, w)
    from flag_gems.ops.linear import _linear_dot
    M, K = x.shape
    return _linear_dot(x, ent[0], bias, M, w.shape[0], K, x.device)


_W4A16_BF16_CACHE: dict = {}
_W4A16_BF16 = os.environ.get("VLLM_FL_W4A16_PREFILL_BF16", "1") == "1"
# measured at M=2048/8000 only (1.18-1.33x); pp512 was -1% with the copy at M=512
_W4A16_BF16_MIN_M = int(os.environ.get("VLLM_FL_W4A16_PREFILL_BF16_MIN_M", "1024"))


def _w4a16_prefill_bf16(x, w_q, w_s, group_size, bias):
    """Prefill W4A16 dense linears (Qwen4 shared experts) as a BF16 GEMM on a copy dequantized
    once through the same prefill kernel: w4a16_gemm(I_K) = dequant(W)^T, so the copy holds
    exactly the bf16 values that kernel multiplies (outputs equal up to accumulation order)."""
    if not (_W4A16_BF16 and x.shape[0] >= _W4A16_BF16_MIN_M and w_q.shape[0] >= 256
            and x.dtype in (torch.bfloat16, torch.float16)):
        return None
    ent = _W4A16_BF16_CACHE.get(w_q.data_ptr())
    if ent is None or ent[1] is not w_q:
        from flag_gems.fused.w4a16_gemm import w4a16_gemm
        K = x.shape[1]
        with torch.no_grad():
            eye = torch.eye(K, dtype=x.dtype, device=x.device)
            wd = w4a16_gemm(eye, w_q, w_s, group_size).t().contiguous()   # [N, K]
        ent = _W4A16_BF16_CACHE[w_q.data_ptr()] = (wd, w_q)
    from flag_gems.ops.linear import _linear_dot
    M, K = x.shape
    return _linear_dot(x, ent[0], bias, M, ent[0].shape[0], K, x.device)


_w8a16_lib = torch.library.Library("vllm_fl_w8a16", "DEF")
_w8a16_lib.define(
    "linear(Tensor x, Tensor w, Tensor w_s, int group_size, Tensor? bias) -> Tensor"
)


@torch.library.impl(_w8a16_lib, "linear", "CompositeExplicitAutograd")
def _w8a16_linear_impl(x, w, w_s, group_size, bias):
    from flag_gems.fused.w8a16_gemm import w8a16_gemm

    y = _w8a16_prefill_bf16(x, w, w_s, group_size, bias)
    return y if y is not None else w8a16_gemm(x, w, w_s, group_size, bias)


@torch.library.register_fake("vllm_fl_w8a16::linear")
def _w8a16_linear_fake(x, w, w_s, group_size, bias):
    return x.new_empty((x.shape[0], w.shape[0]))


class FlagGemsW4A16LinearKernel(MPLinearKernel):
    SUPPORTED_QUANT_TYPES = [scalar_types.uint4b8, scalar_types.uint8b128]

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
        pack = 32 // c.weight_type.size_bits
        if K % c.group_size or K % pack:
            return False, f"K={K} not divisible by group size / pack factor"
        return True, None

    def _is_8bit(self) -> bool:
        return self.config.weight_type.size_bits == 8

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        eight_bit = self._is_8bit()

        def w_q_layout(x: BasevLLMParameter) -> BasevLLMParameter:
            # checkpoint: [N, K//pack] int32, K packed (input_dim=1, output_dim=0)
            permute_param_layout_(x, input_dim=1, output_dim=0, packed_dim=1)
            if eight_bit:
                from flag_gems.fused.w8a16_gemm import unpack_uint8b128

                x.data = unpack_uint8b128(x.data)  # [N, K] int8
            else:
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
        if self._is_8bit():
            if torch.compiler.is_compiling():
                y = torch.ops.vllm_fl_w8a16.linear(x_2d, w_q, w_s, c.group_size, bias)
            else:
                from flag_gems.fused.w8a16_gemm import w8a16_gemm

                y = _w8a16_prefill_bf16(x_2d, w_q, w_s, c.group_size, bias)
                if y is None:
                    y = w8a16_gemm(x_2d, w_q, w_s, c.group_size, bias)
        elif torch.compiler.is_compiling():
            y = torch.ops.vllm_fl_w4a16.linear(x_2d, w_q, w_s, c.group_size, bias)
        else:
            y = _w4a16_prefill_bf16(x_2d, w_q, w_s, c.group_size, bias)
            if y is None:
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
