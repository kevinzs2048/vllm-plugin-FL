# Copyright (c) 2026 BAAI. All rights reserved.

"""AMD: route vLLM native-extension ops and vLLM-internal Triton kernels to
FlagGems / FlagGems-vllm.

An ``empty`` vLLM build ships no ``_C`` / ``_moe_C`` / ``_C_cache_ops``
kernels.  Several vLLM code paths (modular MoE experts, MoE activation,
KV-cache writes, ...) call those ops directly through ``torch.ops`` and bypass
the plugin's dispatch layer.  This module

* defines the missing schemas that the generic schema list does not carry
  (``_moe_C``), and
* registers FlagGems implementations for them on the CUDA (= HIP) key,

so that every such call lands in a FlagGems Triton kernel instead of raising
or silently falling back to a native kernel.

``install_python_patches`` swaps vLLM-internal Triton kernels (which are not
FlagGems) for their FlagGems equivalents.

Every bridged call is counted; set ``VLLM_FL_BRIDGE_STATS=/path.json`` to dump
the counts at process exit (one file per pid).
"""

from __future__ import annotations

import atexit
import collections
import json
import logging
import os
from contextlib import suppress

import torch

logger = logging.getLogger(__name__)

BRIDGE_COUNTS: collections.Counter = collections.Counter()
_LIBS: dict[str, torch.library.Library] = {}
_INSTALLED = False
_PATCHED = False

# Schemas the generic plugin list does not define (copied from vLLM v0.32.0
# csrc/moe/torch_bindings.cpp).
_EXTRA_SCHEMAS = [
    (
        "_moe_C",
        "topk_softmax(Tensor! topk_weights, Tensor! topk_indices, Tensor! "
        "token_expert_indices, Tensor gating_output, bool renormalize, Tensor? "
        "bias, Tensor? is_padding) -> ()",
    ),
    (
        "_moe_C",
        "moe_sum(Tensor input, Tensor! output, Tensor? topk_ids=None, "
        "Tensor? expert_map=None) -> ()",
    ),
    (
        "_moe_C",
        "moe_align_block_size(Tensor topk_ids, int num_experts, int block_size, "
        "Tensor! sorted_token_ids, Tensor! experts_ids, "
        "Tensor! num_tokens_post_pad, Tensor? maybe_expert_map, "
        "Tensor(a!)? scatter_idx=None) -> ()",
    ),
    ("_C", "silu_and_mul(Tensor! result, Tensor input) -> ()"),
    ("_C", "gelu_and_mul(Tensor! out, Tensor input) -> ()"),
    ("_C", "gelu_tanh_and_mul(Tensor! out, Tensor input) -> ()"),
    ("_C", "rms_norm(Tensor! result, Tensor input, Tensor? weight, float epsilon) -> ()"),
    (
        "_C",
        "fused_add_rms_norm(Tensor! input, Tensor! residual, Tensor? weight, "
        "float epsilon) -> ()",
    ),
    (
        "_C_cache_ops",
        "reshape_and_cache_flash(Tensor key, Tensor value, Tensor! key_cache, "
        "Tensor! value_cache, Tensor slot_mapping, str kv_cache_dtype, "
        "Tensor k_scale, Tensor v_scale) -> ()",
    ),
]


def _count(name: str) -> None:
    BRIDGE_COUNTS[name] += 1


# --------------------------------------------------------------------------
# Implementations (all FlagGems / FlagGems-vllm)
# --------------------------------------------------------------------------


def _moe_align_block_size(
    topk_ids, num_experts, block_size, sorted_token_ids, experts_ids,
    num_tokens_post_pad, maybe_expert_map=None, scatter_idx=None,
):
    _count("_moe_C::moe_align_block_size")
    if maybe_expert_map is not None or scatter_idx is not None:
        raise NotImplementedError(
            "FlagGems moe_align_block_size bridge: expert_map/scatter_idx unsupported"
        )
    from flaggems_vllm.ops.moe_align_block_size import moe_align_block_size_triton

    moe_align_block_size_triton(
        topk_ids, num_experts, block_size, sorted_token_ids, experts_ids,
        num_tokens_post_pad,
    )


def _topk_softmax(
    topk_weights, topk_indices, token_expert_indices, gating_output,
    renormalize, bias=None, is_padding=None,
):
    _count("_moe_C::topk_softmax")
    if bias is not None:
        raise NotImplementedError("FlagGems topk_softmax bridge: bias")
    from flaggems_vllm import topk_softmax

    # Same contract as the native kernel (csrc/moe/topk_softmax_kernels.cu):
    # padded rows get expert id -1, which moe_align skips, so no expert GEMM
    # runs for them (and a NaN hidden state there cannot leak into real
    # rows).  Their weight is zeroed too, as in the grouped-topk router.
    # Done inside the kernel: no extra launches per MoE layer.
    topk_softmax(topk_weights, topk_indices, token_expert_indices, gating_output,
                 renormalize, is_padding=is_padding)


def _moe_sum(input, output, topk_ids=None, expert_map=None):
    _count("_moe_C::moe_sum")
    if expert_map is not None:
        raise NotImplementedError("FlagGems moe_sum bridge: expert_map")
    from flaggems_vllm import moe_sum

    moe_sum(input, output)


def _silu_and_mul(out, x):
    _count("_C::silu_and_mul")
    from flaggems_vllm import silu_and_mul_out

    d = x.shape[-1] // 2
    silu_and_mul_out(x[..., :d], x[..., d:], out)


def _gelu_and_mul(out, x):
    _count("_C::gelu_and_mul")
    from flaggems_vllm import gelu_and_mul

    d = x.shape[-1] // 2
    out.copy_(gelu_and_mul(x[..., :d], x[..., d:], "none"))


def _gelu_tanh_and_mul(out, x):
    _count("_C::gelu_tanh_and_mul")
    from flaggems_vllm import gelu_and_mul

    d = x.shape[-1] // 2
    out.copy_(gelu_and_mul(x[..., :d], x[..., d:], "tanh"))


def _rms_norm(out, x, weight, eps):
    _count("_C::rms_norm")
    import flag_gems

    if weight is None:
        weight = torch.ones(x.shape[-1], dtype=x.dtype, device=x.device)
    out.copy_(flag_gems.rms_norm(x, [x.shape[-1]], weight, eps))


def _fused_add_rms_norm(x, residual, weight, eps):
    _count("_C::fused_add_rms_norm")
    from flaggems_vllm import fused_add_rms_norm

    if weight is None:
        weight = torch.ones(x.shape[-1], dtype=x.dtype, device=x.device)
    out, res = fused_add_rms_norm(x, residual, [x.shape[-1]], weight, eps)
    if out.data_ptr() != x.data_ptr():
        x.copy_(out)
    if res.data_ptr() != residual.data_ptr():
        residual.copy_(res)


def _reshape_and_cache_flash(key, value, key_cache, value_cache, slot_mapping,
                             kv_cache_dtype, k_scale, v_scale):
    _count("_C_cache_ops::reshape_and_cache_flash")
    from flaggems_vllm import reshape_and_cache_flash

    reshape_and_cache_flash(key, value, key_cache, value_cache, slot_mapping,
                            kv_cache_dtype, k_scale, v_scale)


def _top_k_per_row_decode(logits, next_n, seq_lens, indices, num_rows, stride0,
                          stride1, top_k):
    _count("_C::top_k_per_row_decode")
    from flaggems_vllm.ops.top_k_per_row_decode import top_k_per_row_decode

    top_k_per_row_decode(logits, next_n, seq_lens, indices, num_rows, stride0,
                         stride1, top_k)


def _top_k_per_row_prefill(logits, row_starts, row_ends, indices, num_rows,
                           stride0, stride1, top_k):
    _count("_C::top_k_per_row_prefill")
    from flaggems_vllm.ops.top_k_per_row_prefill import top_k_per_row_prefill

    top_k_per_row_prefill(logits, row_starts, row_ends, indices, num_rows,
                          stride0, stride1, top_k)


_IMPLS = {
    ("_moe_C", "moe_align_block_size"): _moe_align_block_size,
    ("_moe_C", "topk_softmax"): _topk_softmax,
    ("_moe_C", "moe_sum"): _moe_sum,
    ("_C", "silu_and_mul"): _silu_and_mul,
    ("_C", "gelu_and_mul"): _gelu_and_mul,
    ("_C", "gelu_tanh_and_mul"): _gelu_tanh_and_mul,
    ("_C", "rms_norm"): _rms_norm,
    ("_C", "fused_add_rms_norm"): _fused_add_rms_norm,
    ("_C_cache_ops", "reshape_and_cache_flash"): _reshape_and_cache_flash,
    # Qwen4Exp QSA indexer (ROCm path of qsa_select_paged_tokens)
    ("_C", "top_k_per_row_decode"): _top_k_per_row_decode,
    ("_C", "top_k_per_row_prefill"): _top_k_per_row_prefill,
}


def _dump_stats() -> None:
    path = os.environ.get("VLLM_FL_BRIDGE_STATS")
    if not path or not BRIDGE_COUNTS:
        return
    root, ext = os.path.splitext(path)
    with suppress(Exception), open(f"{root}.{os.getpid()}{ext or '.json'}", "w") as f:
        json.dump(dict(BRIDGE_COUNTS), f, indent=1, sort_keys=True)


def _lib(ns: str) -> torch.library.Library:
    if ns not in _LIBS:
        _LIBS[ns] = torch.library.Library(ns, "FRAGMENT")
    return _LIBS[ns]


def install_c_op_bridge() -> None:
    """Define missing schemas and register FlagGems impls (idempotent)."""
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True
    for ns, schema in _EXTRA_SCHEMAS:
        name = schema.split("(")[0]
        ops = getattr(torch.ops, ns)
        if hasattr(ops, name):
            continue
        with suppress(RuntimeError):
            _lib(ns).define(schema)
    for (ns, name), fn in _IMPLS.items():
        try:
            _lib(ns).impl(name, fn, "CUDA")
        except RuntimeError as e:  # already has a CUDA kernel (native build)
            logger.warning("FlagGems bridge skipped %s::%s: %s", ns, name, e)
    atexit.register(_dump_stats)
    logger.info("AMD FlagGems C-op bridge installed: %s",
                ", ".join(f"{ns}::{n}" for ns, n in _IMPLS))


# --------------------------------------------------------------------------
# vLLM-internal Triton kernels -> FlagGems
# --------------------------------------------------------------------------


def _counted(name, fn):
    def wrapper(*args, **kwargs):
        _count(name)
        return fn(*args, **kwargs)

    wrapper.__wrapped__ = fn
    wrapper.__name__ = getattr(fn, "__name__", name)
    return wrapper


def moe_w4a16_tiled_cfg(M: int, K: int, group: int, wide_gpu: bool,
                        mode: str = "auto") -> dict:
    """Tile config for the FlagGems W4A16 MoE prefill kernel (tiled_v2).

    The fixed 64x64 / 4w / 1-stage tile was tuned on gfx1150 (reports 8 MPs)
    with g32 weights. On wide RDNA (gfx1151 reports 20) with g128 weights a
    128-wide N tile, K=32 and two stages are 13-14% faster per kernel on Qwen4
    W4A16 with real routing (prefill +2.5-3% at 8K-16K), except the K=2048
    up-projection below 2048 tokens (half-empty M tiles). With g32 weights
    (Qwen3.6) the same tile is 4% slower at 8K, so the old tile stays there.
    Outputs are bit-identical either way. ``mode``: auto | new | old
    (env VLLM_FL_AMD_MOE_W4_TILE).
    """
    if mode == "new" or (mode == "auto" and wide_gpu and group >= 128
                         and (M >= 2048 or K <= 512)):
        return {"BLOCK_N": 128, "BLOCK_K": 32, "num_warps": 4,
                "num_stages": 2, "FAST_DEQ": True}
    return {"BLOCK_N": 64, "BLOCK_K": 64 if K % 64 == 0 else 32,
            "num_warps": 4, "num_stages": 1, "FAST_DEQ": True}


def install_python_patches() -> None:
    """Replace vLLM's own Triton kernels with FlagGems ones (idempotent)."""
    global _PATCHED
    if _PATCHED:
        return
    _PATCHED = True
    import importlib

    from flag_gems.fused import fused_moe as gems_fused_moe

    patched = []
    # MoE int4/int8 WNA16 grouped GEMM (vLLM fused_moe_kernel_gptq_awq).
    # Few (token, expert) pairs (decode) -> FlagGems MoE W4A16 GEMV; else the
    # FlagGems tiled kernel.
    from flag_gems.fused.moe_w4a16_gemv import (
        invoke_fused_moe_wna16_gemv,
        invoke_fused_moe_wna16_tiled_v2,
    )

    tiled = gems_fused_moe.invoke_fused_moe_wna16_triton_kernel
    gemv_max_pairs = int(os.environ.get("VLLM_FL_AMD_MOE_GEMV_MAX_PAIRS", "128"))
    moe_w4_tile = os.environ.get("VLLM_FL_AMD_MOE_W4_TILE", "auto")
    wide_gpu = (torch.cuda.is_available() and
                torch.cuda.get_device_properties(0).multi_processor_count >= 16)

    def gems_wna16(A, B, C, B_scale, B_zp, topk_weights, sorted_token_ids,
                   expert_ids, num_tokens_post_padded, mul_routed_weight, top_k,
                   config, compute_type, use_int8_w8a16, use_int4_w4a16,
                   block_shape):
        if (use_int4_w4a16 and B_zp is None and A.size(0) * top_k <= gemv_max_pairs
                and block_shape is not None and B.stride(2) == 1):
            _count("py::moe_wna16_gemv")
            return invoke_fused_moe_wna16_gemv(
                A, B, C, B_scale, topk_weights, sorted_token_ids, expert_ids,
                num_tokens_post_padded, mul_routed_weight, top_k,
                config["BLOCK_SIZE_M"], block_shape[1])
        if (use_int4_w4a16 and B_zp is None and block_shape is not None
                and B.stride(2) == 1 and A.size(1) % 32 == 0):
            # prefill: single-read/reshape-unpack tiles (~6% over the
            # byte-shifter kernel on gfx1150)
            _count("py::moe_wna16_tiled_v2")
            return invoke_fused_moe_wna16_tiled_v2(
                A, B, C, B_scale, topk_weights, sorted_token_ids, expert_ids,
                num_tokens_post_padded, mul_routed_weight, top_k,
                config["BLOCK_SIZE_M"], block_shape[1],
                moe_w4a16_tiled_cfg(
                    A.size(0), A.size(1), block_shape[1], wide_gpu, moe_w4_tile))
        _count("py::moe_wna16_tiled")
        return tiled(A, B, C, B_scale, B_zp, topk_weights, sorted_token_ids,
                     expert_ids, num_tokens_post_padded, mul_routed_weight, top_k,
                     config, compute_type, use_int8_w8a16, use_int4_w4a16,
                     block_shape)

    for mod_name in (
        "vllm.model_executor.layers.fused_moe.fused_moe",
        "vllm.model_executor.layers.fused_moe.experts.triton_moe",
    ):
        mod = importlib.import_module(mod_name)
        if hasattr(mod, "invoke_fused_moe_wna16_triton_kernel"):
            mod.invoke_fused_moe_wna16_triton_kernel = gems_wna16
            patched.append(f"{mod_name}.invoke_fused_moe_wna16_triton_kernel")
    # MoE W8A8 INT8 (dynamic per-token, per-channel) grouped GEMM in
    # FlagGems-vllm fused_experts_impl: few (token, expert) pairs (decode) ->
    # FlagGems MoE W8A8 GEMV (the tiled kernel spends a 16-row tl.dot tile on
    # one valid row); prefill keeps the FlagGems-vllm tiled int8 kernel.
    try:
        from flaggems_vllm.ops import fused_moe as fgv_fused_moe
    except Exception as e:  # FlagGems-vllm absent: nothing to patch
        fgv_fused_moe = None
        logger.info("FlagGems-vllm fused_moe not patched: %s", e)
    if fgv_fused_moe is not None and not getattr(
            fgv_fused_moe.invoke_fused_moe_triton_kernel, "_fl_w8a8_gemv", False):
        from flag_gems.fused.moe_w8a8_gemv import invoke_fused_moe_w8a8_gemv

        fgv_tiled = fgv_fused_moe.invoke_fused_moe_triton_kernel
        w8a8_gemv_max_pairs = int(os.environ.get("VLLM_FL_AMD_MOE_W8A8_GEMV_MAX_PAIRS", "64"))

        def gems_w8a8(A, B, C, A_scale, B_scale, topk_weights, sorted_token_ids,
                      expert_ids, num_tokens_post_padded, mul_routed_weight, top_k,
                      config, compute_type, use_fp8_w8a8=False, use_int8_w8a8=False,
                      use_int8_w8a16=False, use_int4_w4a16=False,
                      per_channel_quant=False, block_shape=None, B_bias=None,
                      FUSE_SILU=False, direct_sum=False, out_top_k=1):
            if (use_int8_w8a8 and per_channel_quant and block_shape is None
                    and B_bias is None and not FUSE_SILU and not direct_sum
                    and A.dtype == torch.int8 and B.stride(2) == 1
                    and A.size(0) * top_k <= w8a8_gemv_max_pairs):
                _count("py::moe_w8a8_gemv")
                return invoke_fused_moe_w8a8_gemv(
                    A, B, C, A_scale, B_scale, topk_weights, sorted_token_ids,
                    expert_ids, num_tokens_post_padded, mul_routed_weight, top_k,
                    config["BLOCK_SIZE_M"])
            _count("py::moe_triton_tiled")
            return fgv_tiled(A, B, C, A_scale, B_scale, topk_weights, sorted_token_ids,
                             expert_ids, num_tokens_post_padded, mul_routed_weight,
                             top_k, config, compute_type, use_fp8_w8a8, use_int8_w8a8,
                             use_int8_w8a16, use_int4_w4a16, per_channel_quant,
                             block_shape, B_bias, FUSE_SILU=FUSE_SILU,
                             direct_sum=direct_sum, out_top_k=out_top_k)

        gems_w8a8._fl_w8a8_gemv = True
        fgv_fused_moe.invoke_fused_moe_triton_kernel = gems_w8a8
        patched.append("flaggems_vllm.fused_moe.invoke_fused_moe_triton_kernel(+w8a8 gemv)")
    # Qwen3.5/3.6 GDN chunk prefill / packed decode / causal conv1d ->
    # FlagGems-vllm (see gdn_flaggems.py for contracts and what stays native).
    if os.environ.get("VLLM_FL_AMD_GEMS_GDN", "1") == "1":
        from vllm_fl.dispatch.backends.vendor.amd import gdn_flaggems

        patched += gdn_flaggems.install(_count)
    register_flaggems_ir_impls()
    # W4A16 grouped linear -> FlagGems w4a16_gemm (ahead of vLLM's Triton /
    # HIP mixed-precision kernels).
    if os.environ.get("VLLM_FL_AMD_GEMS_W4A16", "1") == "1":
        from vllm_fl.dispatch.backends.vendor.amd.w4a16_linear import (
            register_first_for_rocm,
        )

        register_first_for_rocm()
        patched.append("mixed_precision_linear->FlagGemsW4A16LinearKernel")
    atexit.register(_dump_stats)
    logger.info("AMD FlagGems python patches: %s", patched)


# --------------------------------------------------------------------------
# vLLM IR ops (rms_norm / fused_add_rms_norm) -> FlagGems provider
# --------------------------------------------------------------------------

IR_PROVIDER = "flaggems"
_IR_REGISTERED = False


def _rms_supported(x, weight, epsilon, variance_size=None) -> bool:
    return variance_size is None


def _fadd_rms_supported(x, x_residual, weight, epsilon, variance_size=None) -> bool:
    return variance_size is None


def _gems_rms_norm_eager(x, weight, epsilon):
    import flag_gems

    if weight is None:
        weight = torch.ones(x.shape[-1], dtype=x.dtype, device=x.device)
    return flag_gems.rms_norm(x, [x.shape[-1]], weight, epsilon)


def _gems_fused_add_rms_norm_eager(x, x_residual, weight, epsilon):
    from flaggems_vllm import fused_add_rms_norm

    if weight is None:
        weight = torch.ones(x.shape[-1], dtype=x.dtype, device=x.device)
    return fused_add_rms_norm(x, x_residual, [x.shape[-1]], weight, epsilon)


_IR_TRACE_OPS = False


def _define_ir_trace_ops() -> None:
    """Opaque functional wrappers for tracing (torch.compile, Inductor pattern
    building). The Triton launchers read data pointers, so they must not run
    on FakeTensors / proxies."""
    global _IR_TRACE_OPS, _IR_TRACE_LIB
    if _IR_TRACE_OPS:
        return
    lib = torch.library.Library("vllm_fl_amd_ir", "DEF")
    lib.define("rms_norm(Tensor x, Tensor? weight, float epsilon) -> Tensor")
    # in place like vLLM's _C op (the IR layer already copies the activations)
    lib.define(
        "fused_add_rms_norm(Tensor(a!) x, Tensor(b!) residual, Tensor? weight,"
        " float epsilon) -> ()"
    )

    @torch.library.impl(lib, "rms_norm", "CompositeExplicitAutograd")
    def _rms_impl(x, weight, epsilon):
        return _gems_rms_norm_eager(x, weight, epsilon)

    @torch.library.register_fake("vllm_fl_amd_ir::rms_norm")
    def _rms_fake(x, weight, epsilon):
        return torch.empty_like(x)

    @torch.library.impl(lib, "fused_add_rms_norm", "CompositeExplicitAutograd")
    def _fadd_impl(x, residual, weight, epsilon):
        out, res = _gems_fused_add_rms_norm_eager(x, residual, weight, epsilon)
        # the kernel works on .contiguous() copies of strided inputs
        if out.data_ptr() != x.data_ptr():
            x.copy_(out)
        if res.data_ptr() != residual.data_ptr():
            residual.copy_(res)

    @torch.library.register_fake("vllm_fl_amd_ir::fused_add_rms_norm")
    def _fadd_fake(x, residual, weight, epsilon):
        return None

    _IR_TRACE_LIB = lib
    _IR_TRACE_OPS = True


def _ir_tracing(x: torch.Tensor) -> bool:
    if torch.compiler.is_compiling():
        return True
    from torch._subclasses.fake_tensor import FakeTensor, maybe_get_fake_mode

    return isinstance(x, FakeTensor) or maybe_get_fake_mode(x) is not None or (
        torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.PROXY) is not None
    )


def register_flaggems_ir_impls() -> bool:
    """Register FlagGems implementations for vLLM IR norm ops (idempotent).

    GemmaRMSNorm / Qwen3.5 norms reach the kernels only through
    ``vllm.ir.ops.{rms_norm,fused_add_rms_norm}``; with just the ``native``
    provider they decompose into 6-7 elementwise/reduce launches per call.
    """
    global _IR_REGISTERED
    if _IR_REGISTERED:
        return True
    try:
        from vllm import ir
    except Exception:
        return False
    _define_ir_trace_ops()

    @ir.ops.rms_norm.register_impl(IR_PROVIDER, supports_args=_rms_supported)
    def _gems_ir_rms_norm(
        x: torch.Tensor,
        weight: torch.Tensor | None,
        epsilon: float,
        variance_size: int | None = None,
    ) -> torch.Tensor:
        _count("ir::rms_norm")
        if _ir_tracing(x):
            return torch.ops.vllm_fl_amd_ir.rms_norm(x, weight, epsilon)
        return _gems_rms_norm_eager(x, weight, epsilon)

    @ir.ops.fused_add_rms_norm.register_impl(
        IR_PROVIDER, supports_args=_fadd_rms_supported, inplace=True
    )
    def _gems_ir_fused_add_rms_norm(
        x: torch.Tensor,
        x_residual: torch.Tensor,
        weight: torch.Tensor | None,
        epsilon: float,
        variance_size: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _count("ir::fused_add_rms_norm")
        if _ir_tracing(x):
            torch.ops.vllm_fl_amd_ir.fused_add_rms_norm(x, x_residual, weight, epsilon)
            return x, x_residual
        return _gems_fused_add_rms_norm_eager(x, x_residual, weight, epsilon)

    _IR_REGISTERED = True
    logger.info("Registered FlagGems provider for vLLM IR rms_norm/fused_add_rms_norm")
    return True
