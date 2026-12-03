# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""FlagGems scaled-mm adapter for dynamic-token/per-channel W8A8."""

from __future__ import annotations

import torch

from vllm.model_executor.kernels.linear import (
    Int8ScaledMMLinearKernel,
    Int8ScaledMMLinearLayerConfig,
)
from vllm.model_executor.layers.quantization.utils import replace_parameter

from vllm_fl.dispatch import CachedOp
from vllm_fl.utils import (
    is_oot_enabled,
    use_flaggems_op,
)

FLAGGEMS_W8A8_LINEAR_OP = "w8a8_dynamic_per_token_linear"

_dynamic_per_token_quant_int8 = CachedOp("dynamic_per_token_quant_int8")
# FLAGGEMS_W8A8_FUSEDQ=0 restores the separate quant kernel for small shapes (A/B)
_FUSED_QUANT_GEMV = __import__("os").environ.get("FLAGGEMS_W8A8_FUSEDQ", "1") != "0"


def _w8a8_linear_eager(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    from flag_gems.fused.w8a8_gemm import GEMV_MAX_M, w8a8_dynamic_gemv, w8a8_scaled_mm

    if (_FUSED_QUANT_GEMV and x_2d.shape[0] <= 2
            and weight.shape[0] * weight.shape[1] <= (4 << 20)):
        # small shapes only: cold-weight bench 512x2048 10.1 -> 8.4 us, 2048x512 10.0 -> 8.3,
        # 1024x2048 15.1 -> 13.5; large shapes gain nothing (each program recomputes the absmax)
        # decode: quant fused into the GEMV (one launch instead of quant + GEMV; bit-identical)
        return w8a8_dynamic_gemv(x_2d, weight, weight_scale, bias, out_dtype=x_2d.dtype)
    x_q, x_scale = _dynamic_per_token_quant_int8(x_2d)
    return w8a8_scaled_mm(
        x_q, weight, x_scale, weight_scale, bias=bias, out_dtype=x_2d.dtype
    )


# Under torch.compile the quant + GEMM pair is one opaque op: Dynamo cannot
# trace the Triton launchers (FlagGems-vllm libentry, FlagGems autotuner).
_w8a8_lib = torch.library.Library("vllm_fl_w8a8", "DEF")
_w8a8_lib.define(
    "linear(Tensor x, Tensor weight, Tensor weight_scale, Tensor? bias) -> Tensor"
)


@torch.library.impl(_w8a8_lib, "linear", "CompositeExplicitAutograd")
def _w8a8_linear_impl(x, weight, weight_scale, bias):
    return _w8a8_linear_eager(x, weight, weight_scale, bias)


@torch.library.register_fake("vllm_fl_w8a8::linear")
def _w8a8_linear_fake(x, weight, weight_scale, bias):
    return x.new_empty((x.shape[0], weight.shape[0]))


class FLW8A8DynamicLinearKernel(Int8ScaledMMLinearKernel):
    """Use FlagGems scaled-mm with the vLLM dynamic-W8A8 contract.

    Runtime operands are ``A=[M,K] int8``, ``B=[K,N] int8``,
    ``scale_a=[M,1] fp32`` and ``scale_b=[N] fp32``.
    """

    @classmethod
    def is_supported(
        cls,
        compute_capability: int | None = None,
    ) -> tuple[bool, str | None]:
        del compute_capability
        if not is_oot_enabled():
            return False, "FL W8A8 kernels are disabled"
        if not use_flaggems_op(FLAGGEMS_W8A8_LINEAR_OP):
            return False, "FlagGems W8A8 linear is disabled by policy"
        return True, None

    @classmethod
    def can_implement(
        cls,
        config: Int8ScaledMMLinearLayerConfig,
    ) -> tuple[bool, str | None]:
        if not config.is_channelwise:
            return False, "requires per-channel weights"
        if config.is_static_input_scheme:
            return False, "requires dynamic input quantization"
        if not config.input_symmetric:
            return False, "requires symmetric INT8 activations"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        w_q_name, w_s_name, i_s_name, i_zp_name, azp_adj_name = self.layer_param_names
        weight = getattr(layer, w_q_name)
        weight_scale = getattr(layer, w_s_name)
        if weight.ndim != 2 or weight.dtype != torch.int8:
            raise ValueError("FL W8A8 expects checkpoint weight as 2D int8")
        if weight_scale.numel() != weight.shape[0]:
            raise ValueError("FL W8A8 requires one scale per output channel")

        # FlagGems w8a8_scaled_mm consumes the checkpoint [N, K] layout (K
        # contiguous: each weight row is streamed once by the decode GEMV).
        # flag_gems.scaled_mm is FP8-only since FlagGems #6614, so the int8
        # GEMM lives in flag_gems.fused.w8a8_gemm. Keep scales as [N].
        replace_parameter(
            layer,
            w_q_name,
            torch.nn.Parameter(weight.data.contiguous(), requires_grad=False),
        )
        replace_parameter(
            layer,
            w_s_name,
            torch.nn.Parameter(
                weight_scale.reshape(-1).to(torch.float32).contiguous(),
                requires_grad=False,
            ),
        )
        setattr(layer, i_s_name, None)
        setattr(layer, i_zp_name, None)
        setattr(layer, azp_adj_name, None)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        weight, weight_scale, _, _, _ = self._get_layer_params(layer)
        original_shape = x.shape
        x_2d = x.reshape(-1, original_shape[-1]).contiguous()
        if torch.compiler.is_compiling():
            output = torch.ops.vllm_fl_w8a8.linear(x_2d, weight, weight_scale, bias)
        else:
            output = _w8a8_linear_eager(x_2d, weight, weight_scale, bias)
        return output.reshape(*original_shape[:-1], weight.shape[0])


def register_fl_w8a8_linear_kernel(registry: dict) -> bool:
    """Prepend FlagGems while retaining native INT8 kernels as fallback."""
    from vllm.platforms import PlatformEnum

    # PlatformFL always selects through the OOT registry. On NVIDIA that list
    # has already inherited CUDA's native Cutlass/Triton candidates, so
    # prepending here keeps them available as ordered fallbacks.
    candidates = registry.setdefault(PlatformEnum.OOT, [])
    if FLW8A8DynamicLinearKernel not in candidates:
        candidates.insert(0, FLW8A8DynamicLinearKernel)
    return True


__all__ = [
    "FLAGGEMS_W8A8_LINEAR_OP",
    "FLW8A8DynamicLinearKernel",
    "register_fl_w8a8_linear_kernel",
]
