"""Single-device Qwen4Exp symmetric groupwise linear weights on MR-V100."""

import logging
import os
from functools import wraps

import torch
from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import (
    MPLinearKernel,
)
from vllm.model_executor.layers.quantization.compressed_tensors import (
    compressed_tensors,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
    compressed_tensors_wNa16,
)
from vllm.model_executor.layers.quantization.utils import replace_parameter
from vllm.scalar_type import scalar_types


class GroupedBF16Linear(MPLinearKernel):
    @classmethod
    def get_min_capability(cls):
        return 71

    @classmethod
    def can_implement(cls, config):
        supported = (
            (config.weight_type, config.group_size)
            in ((scalar_types.uint4b8, 32), (scalar_types.uint8b128, 128))
            and config.act_type == torch.bfloat16
            and not config.zero_points
        )
        return (
            supported,
            None if supported else "requires symmetric g32 INT4 or g128 INT8",
        )

    def process_weights_after_loading(self, layer):
        packed, scales, _ = self._get_weight_params(layer)
        k, n = self.config.partition_weight_shape
        bits = self.config.weight_type.size_bits
        pack = 32 // bits
        group = self.config.group_size
        if packed.shape != (n, k // pack) or scales.shape != (n, k // group):
            raise ValueError(
                f"Unexpected packed linear layout {packed.shape}, {scales.shape}, K={k}, N={n}"
            )
        weight = torch.empty((n, k), dtype=torch.bfloat16, device=packed.device)
        shifts = torch.arange(pack, dtype=torch.int32, device=packed.device) * bits
        # Limit loader scratch space without changing the multiply or BF16 rounding.
        for row in range(0, n, 64):
            codes = (packed[row : row + 64, :, None] >> shifts) & ((1 << bits) - 1)
            centered = (
                codes.reshape(-1, k // group, group).float()
                - self.config.weight_type.bias
            )
            weight[row : row + 64].copy_(
                (centered * scales[row : row + 64, :, None].float()).reshape(-1, k)
            )
        replace_parameter(
            layer, self.w_q_name, torch.nn.Parameter(weight, requires_grad=False)
        )

    def apply_weights(self, layer, x, bias=None):
        return torch.nn.functional.linear(x, getattr(layer, self.w_q_name), bias)


def _install_qsa_prefill_config():
    from vllm.models.qwen4_exp.nvidia.ops import qsa

    original = qsa._select_config
    if getattr(original, "_qwen4_mrv100_prefill", False):
        return

    tune_decode = os.environ.get("VLLM_FL_QWEN4_DECODE_QSA_WARPS") == "1"
    tune_large_prefill = os.environ.get("VLLM_FL_QWEN4_EXACT_PREFILL") == "1"

    @wraps(original)
    def select_config(num_rows, num_kv_heads, use_prefill_config, num_columns, is_fp8=False):
        selected = original(num_rows, num_kv_heads, use_prefill_config, num_columns, is_fp8)
        if (
            tune_large_prefill and use_prefill_config and not is_fp8
            and 1024 < num_rows <= 8192 and num_kv_heads == 2 and num_columns == 2051
            and selected == (32, 1, 65, 1)
        ):
            # Preserve selected-token order, 32-key softmax tiles and the single split.
            return (32, 8, 65, 1)
        if (
            tune_decode and not use_prefill_config and not is_fp8
            and num_rows in (1, 2) and num_kv_heads == 2 and num_columns == 2051
            and selected == (32, 4, 65, 64)
        ):
            # Keep the softmax tiles and all split boundaries unchanged.
            return (32, 8, 65, 64)
        if (
            use_prefill_config and not is_fp8
            and (num_rows, num_kv_heads, num_columns) == (256, 2, 2051)
            and selected == (64, 2, 33, 4)
        ):
            # Preserve tile width and split boundaries to keep BF16 outputs identical.
            return (64, 16, 33, 4)
        return selected

    select_config._qwen4_mrv100_prefill = True
    qsa._select_config = select_config


def _install_prefill_moe_config():
    from vllm.model_executor.layers.fused_moe.experts import triton_moe

    original = triton_moe.try_get_optimal_moe_config
    if getattr(original, "_qwen4_mr_prefill", False):
        return

    @wraps(original)
    def config(w1_shape, w2_shape, top_k, dtype, M, block_shape=None):
        result = original(w1_shape, w2_shape, top_k, dtype, M, block_shape=block_shape)
        if os.getenv("MR8_SKIP_MOE")!="1" and M==2048 and top_k==8 and dtype=="int4_w4a16" and tuple(block_shape or ())==(0,32) and tuple(w1_shape)==(256,1024,1024) and tuple(w2_shape)==(256,2048,256):
            return dict(result,BLOCK_SIZE_M=64,BLOCK_SIZE_N=128,BLOCK_SIZE_K=32,num_warps=8,num_stages=1)
        if (
            M == 256 and top_k == 8 and dtype == "int4_w4a16"
            and tuple(block_shape or ()) == (0, 32)
            and tuple(w1_shape) == (256, 1024, 1024)
            and tuple(w2_shape) == (256, 2048, 256)
        ):
            return dict(result, BLOCK_SIZE_M=32, BLOCK_SIZE_N=64, BLOCK_SIZE_K=32, num_warps=4)
        return result

    config._qwen4_mr_prefill = True
    triton_moe.try_get_optimal_moe_config = config


def _install_qsa_union():
    from vllm.models.qwen4_exp.nvidia.ops import qsa
    from flaggems_vllm.ops.qwen4.qsa_union_iluvatar import qsa_union_attention

    original = qsa.qsa_sparse_paged_attention
    if getattr(original, "_mrv100_union", False):
        return

    from flaggems_vllm.ops.qwen4.qsa_sparse_paged_attention import (
        qsa_sparse_paged_attention as gems_sparse_attention,
    )

    gems_large = os.environ.get("FLAGGEMS_VLLM_ILUVATAR_QSA_PRESERVE_ORDER") == "1"
    max_rows = 8192 if os.environ.get("VLLM_FL_QWEN4_LARGE_PREFILL_QSA") == "1" else 256

    @wraps(original)
    def attention(q, k_cache, v_cache, logical_indices, block_table, token_to_req,
                  use_prefill_config, out=None, k_scale=None, v_scale=None, *, output_gate):
        if (
            use_prefill_config and q.ndim == 3 and q.shape[1:] == (16, 256)
            and (32 <= q.shape[0] <= max_rows or (gems_large and 1024 < q.shape[0] <= 8192))
            and q.dtype == k_cache.dtype == v_cache.dtype == torch.bfloat16
            and k_cache.shape == v_cache.shape and k_cache.shape[2:] == (2, 256)
            and k_cache.shape[0] > 0 and k_cache.shape[1] > 0 and k_cache.shape[1] % 4 == 0
            and block_table.ndim == 2 and 1 <= block_table.shape[0] <= 4 and block_table.shape[1] > 0
            and token_to_req.shape == (q.shape[0],)
            and q.device == k_cache.device == v_cache.device == logical_indices.device
            and q.device == block_table.device == token_to_req.device == output_gate.device
            and logical_indices.shape == (q.shape[0], 2052)
            and logical_indices.dtype == block_table.dtype == token_to_req.dtype == torch.int32
            and logical_indices.stride(1) == block_table.stride(1) == token_to_req.stride(0) == 1
            and q.stride(2) == k_cache.stride(3) == v_cache.stride(3) == 1
            and output_gate.is_contiguous() and output_gate.numel() == q.numel()
            and (out is None or (out.shape == q.shape and out.stride(2) == 1 and out.dtype == q.dtype and out.device == q.device))
        ):
            if gems_large and 1024 < q.shape[0] <= 8192:
                return gems_sparse_attention(
                    q, k_cache, v_cache, logical_indices, block_table, token_to_req,
                    use_prefill_config, out, k_scale, v_scale, output_gate=output_gate,
                )
            return qsa_union_attention(q, k_cache, v_cache, logical_indices, block_table,
                                       token_to_req, output_gate, out)
        return original(q, k_cache, v_cache, logical_indices, block_table, token_to_req,
                        use_prefill_config, out, k_scale, v_scale, output_gate=output_gate)

    attention._mrv100_union = True
    qsa.qsa_sparse_paged_attention = attention


def install(config):
    quant = getattr(config.model_config.hf_config, "quantization_config", None) or {}
    groups = (quant.get("config_groups") or {}).values()
    if (
        quant.get("quant_method") != "compressed-tensors"
        or quant.get("format") != "pack-quantized"
        or torch.cuda.get_device_name() != "Iluvatar MR-V100"
        or not groups
    ):
        return
    schemes = set()
    for group in groups:
        weight = group.get("weights") or {}
        if (
            group.get("input_activations") is not None
            or weight.get("type") != "int"
            or weight.get("strategy") != "group"
            or not weight.get("symmetric")
            or weight.get("actorder") is not None
        ):
            return
        schemes.add((weight.get("num_bits"), weight.get("group_size")))
    if schemes != {(4, 32), (8, 128)}:
        return
    logging.getLogger("vllm").info(
        "Selected Qwen4Exp MR-V100 single-device W4A16 experts and grouped BF16 linear"
    )
    _install_qsa_prefill_config()
    if os.environ.get("VLLM_FL_QWEN4_TUNE_PREFILL") == "1":
        _install_prefill_moe_config()
    if os.environ.get("VLLM_FL_QWEN4_QSA_UNION") == "1":
        _install_qsa_union()
    if os.environ.get("VLLM_FL_QWEN4_QSA_TOPK") == "1":
        from vllm_fl.patches import qwen4_qsa_iluvatar

        qwen4_qsa_iluvatar._qwen4_w4a16_topk_width = 8192
        # Page-table capacity can include extra compressed blocks. Qwen4's
        # visible_blocks cannot exceed ceil(max_model_len / compress_ratio).
        from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer

        previous = qsa_indexer._topk
        base_topk = getattr(previous, "_qwen4_unpadded", previous)
        max_tokens = config.model_config.max_model_len

        @wraps(base_topk)
        def unpadded_topk(logits, visible_blocks, token_topk, compress_ratio,
                          block_indices, topk_workspace):
            rows = logits.shape[0]
            width = logits.shape[1]
            if (512 <= rows <= 2048 and 4096 <= width <= 8256 and width % 64 == 0 and
                    compress_ratio == 4 and token_topk == 2048 and
                    logits.dtype == torch.float32 and logits.stride(1) == 1 and
                    visible_blocks.shape == (rows,) and visible_blocks.dtype in (torch.int32, torch.int64) and
                    block_indices.shape == (rows, 512) and block_indices.dtype == torch.int32 and
                    block_indices.stride(1) == 1 and block_indices.stride(0) >= 512 and
                    logits.device == visible_blocks.device == block_indices.device):
                from flag_gems.fused.qwen4_qsa_decode_topk import qwen4_qsa_prefill_topk
                qwen4_qsa_prefill_topk(logits, visible_blocks, block_indices)
                return
            if 1 <= rows <= 4 and compress_ratio == 4 and token_topk == 2048:
                cap = (max_tokens + compress_ratio - 1) // compress_ratio
                supported_width = ((cap == 8192 and logits.shape[1] > cap)
                                   or (cap == 8448 and logits.shape[1] >= cap))
                if (supported_width and
                        logits.dtype == torch.float32 and logits.stride(1) == 1 and
                        block_indices.shape == (rows, 512) and block_indices.dtype == torch.int32 and
                        block_indices.stride(1) == 1 and visible_blocks.shape == (rows,) and
                        visible_blocks.dtype in (torch.int32, torch.int64) and
                        logits.device == visible_blocks.device == block_indices.device):
                    from flag_gems.fused.qwen4_qsa_decode_topk import qwen4_qsa_decode_topk
                    if os.environ.get("MR100_TLE_QSA_TRIAL") == "1" and rows <= 2 and visible_blocks.is_contiguous():
                        from flaggems_vllm.ops.qwen4_mr100_checked_topk import select
                        select(logits[:, :cap], visible_blocks, block_indices)
                        return
                    qwen4_qsa_decode_topk(logits[:, :cap], visible_blocks, block_indices)
                    return
                if rows == 1 and 4096 <= cap <= 8192 < logits.shape[1]:
                    logits = logits[:, :cap]
            return base_topk(logits, visible_blocks, token_topk, compress_ratio,
                             block_indices, topk_workspace)

        unpadded_topk._qwen4_unpadded = base_topk
        qsa_indexer._topk = unpadded_topk
    if os.environ.get("VLLM_FL_QWEN4_G32_DOT") == "1":
        from vllm_fl.patches.qwen4_g32_decode import install_gemv
        install_gemv()
    scheme_module = compressed_tensors_wNa16
    old_choose = scheme_module.choose_mp_linear_kernel
    if getattr(old_choose, "_qwen4_mrv100", False):
        return

    @wraps(old_choose)
    def choose(config, *args, **kwargs):
        if GroupedBF16Linear.can_implement(config)[0]:
            return GroupedBF16Linear
        return old_choose(config, *args, **kwargs)

    base = compressed_tensors.CompressedTensorsConfig
    old_scheme = base._get_scheme_from_parts

    @wraps(old_scheme)
    def scheme(self, *args, **kwargs):
        result = old_scheme(self, *args, **kwargs)
        if (
            isinstance(result, scheme_module.CompressedTensorsWNA16)
            and result.symmetric
            and (result.num_bits, result.group_size) in {(4, 32), (8, 128)}
        ):
            result.get_min_capability = GroupedBF16Linear.get_min_capability
        return result

    choose._qwen4_mrv100 = True
    base._get_scheme_from_parts = scheme
    scheme_module.choose_mp_linear_kernel = choose
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
        TritonWNA16Experts,
    )
    from vllm.platforms import current_platform

    default_device_check = TritonWNA16Experts._supports_current_device
    TritonWNA16Experts._supports_current_device = staticmethod(
        lambda: current_platform.vendor_name == "iluvatar" or default_device_check()
    )
    install_expert_ops()
    from vllm.models.qwen4_exp.nvidia import model

    # The indexer's BF16 weight cannot share the W8A16 Q/K/V parameter or loader.
    for model_class in (
        model.Qwen4ExpForCausalLM,
        model.Qwen4ExpForConditionalGeneration,
    ):
        model_class.packed_modules_mapping = dict(
            model_class.packed_modules_mapping, qkv_proj=["q_proj", "k_proj", "v_proj"]
        )
    config.quant_config.packed_modules_mapping = dict(
        config.quant_config.packed_modules_mapping,
        qkv_proj=["q_proj", "k_proj", "v_proj"],
    )

    class SeparateIndexerAttention(model.Qwen4ExpQSAAttention):
        @property
        def fuse_indexer_projection(self):
            return False

        @fuse_indexer_projection.setter
        def fuse_indexer_projection(self, requested):
            # Keep upstream's existing separate-indexer forward and weight loader.
            pass

    model.Qwen4ExpQSAAttention = SeparateIndexerAttention
    from vllm.models.qwen4_exp.common import ngram_embedding

    ngram_embedding.get_accelerator_view_from_cpu_tensor = pinned_bf16_table_view


def pinned_bf16_table_view(weight):
    """Keep the vLLM-owned CPU parameter and expose its CoreX device pointer."""
    import ctypes

    if (
        weight.dtype != torch.bfloat16
        or not weight.is_pinned()
        or not weight.is_contiguous()
    ):
        raise ValueError("PLE host mapping requires a contiguous pinned BF16 table")
    pointer = ctypes.c_void_p()
    map_host = ctypes.CDLL("libcudart.so").cudaHostGetDevicePointer
    map_host.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_uint,
    ]
    map_host.restype = ctypes.c_int
    err = map_host(ctypes.byref(pointer), weight.data_ptr(), 0)
    if err or not pointer.value:
        raise RuntimeError(f"CoreX could not map PLE host pages (error {err})")

    from types import SimpleNamespace

    mapping = SimpleNamespace(
        owner=weight,
        __cuda_array_interface__={
            "shape": (weight.numel() * weight.element_size(),),
            "typestr": "|u1",
            "data": (pointer.value, False),
            "version": 3,
        },
    )
    view = torch.as_tensor(
        mapping, device=torch.device("cuda", torch.cuda.current_device())
    )
    if view.data_ptr() != pointer.value:
        raise RuntimeError("PLE mapping unexpectedly copied host storage")
    return view.view(torch.bfloat16).view_as(weight)


def install_expert_ops():
    from flaggems_vllm.ops.moe_align_block_size import (
        moe_align_block_size_no_tle,
        moe_align_block_size_singleton,
    )
    from flaggems_vllm.ops.moe_sum import moe_sum
    from flaggems_vllm.ops.silu_and_mul import silu_and_mul_out
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts import triton_moe

    cls = triton_moe.TritonWNA16Experts
    original_align = triton_moe.moe_align_block_size
    original_sum = cls.moe_sum
    original_activation = cls.activation

    def align(ids, block_size, num_experts, expert_map=None, **kwargs):
        if kwargs or expert_map is not None:
            return original_align(ids, block_size, num_experts, expert_map, **kwargs)
        if ids.shape[0] == 1:
            return moe_align_block_size_singleton(ids, block_size)
        return moe_align_block_size_no_tle(ids, block_size, num_experts)

    def sum_experts(self, input, output, topk_ids=None, expert_map=None):
        if expert_map is not None:
            return original_sum(self, input, output, topk_ids, expert_map)
        moe_sum(input, output)

    def activate(self, activation, output, input, **kwargs):
        if (
            activation == MoEActivation.SILU
            and getattr(self.activation_config, "clamp_limit", None) is None
            and not kwargs
        ):
            left, right = input.chunk(2, dim=-1)
            silu_and_mul_out(left, right, output)
        else:
            original_activation(self, activation, output, input, **kwargs)

    triton_moe.moe_align_block_size = align
    cls.moe_sum = sum_experts
    cls.activation = activate
