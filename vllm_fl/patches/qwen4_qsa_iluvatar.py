# SPDX-License-Identifier: Apache-2.0
"""Iluvatar bring-up for the Qwen4Exp QSA attention path.

Qwen4Exp QSA executes its own Triton kernels. It touches the flash-attn symbols
for exactly two things:

* ``is_flash_attn_varlen_func_available()`` as a constructor guard;
* ``reshape_and_cache_flash`` for the main K/V scatter write
  (``FlashAttentionImpl.do_kv_cache_update``, inherited unchanged).

The CoreX images ship no flash-attn C extension, so vLLM 0.32's
``fa_utils`` never binds either symbol and QSA dies at construction with
"Qwen4Exp QSA requires FlashAttention" even though it never calls flash-attn.
Bind vLLM's portable ``reshape_and_cache_flash`` custom op (already provided
by the FlagGems-vllm dispatch on this platform) and flip the guard. The varlen
entry point is a loud stub: if a code path ever needs real flash-attn, it must
fail here instead of silently returning garbage.

Must run before ``vllm.models.qwen4_exp.nvidia.qsa`` is imported, because that
module binds the guard by value. ``import_kernels()`` is the earliest hook vLLM
provides that still runs before any model import.
"""

import logging

logger = logging.getLogger(__name__)

_READY_FLAG = "_fl_qwen4_iluvatar_ready"


def _reshape_and_cache_flash(
    key,
    value,
    key_cache,
    value_cache,
    slot_mapping,
    kv_cache_dtype,
    k_scale,
    v_scale,
):
    # vLLM's _C_cache_ops op has no kernel in the CoreX EMPTY build. Use the
    # stride-aware Triton writer vLLM ships (the same one the plugin's FlagGems
    # attention backend uses for this cache layout). Imported lazily: fa_utils
    # must stay importable while vllm._custom_ops is still initialising.
    from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
        triton_reshape_and_cache_flash,
    )

    return triton_reshape_and_cache_flash(
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        kv_cache_dtype,
        k_scale,
        v_scale,
    )


def _flash_attn_varlen_unavailable(*args, **kwargs):
    raise RuntimeError(
        "flash_attn_varlen_func is not available on Iluvatar; the Qwen4Exp QSA "
        "path must stay on its own Triton kernels"
    )


def _bind_fa_utils() -> bool:
    from vllm.v1.attention.backends import fa_utils

    if getattr(fa_utils, _READY_FLAG, False):
        return False

    fa_utils.reshape_and_cache_flash = _reshape_and_cache_flash
    fa_utils.flash_attn_varlen_func = _flash_attn_varlen_unavailable
    fa_utils.get_scheduler_metadata = lambda *args, **kwargs: None
    fa_utils.compile_flash_attn_varlen_func_from_specs = None
    fa_utils.is_flash_attn_varlen_func_available = lambda: True
    setattr(fa_utils, _READY_FLAG, True)

    # flash_attn.py copies these symbols into its own namespace when the guard
    # was true at import time. If it was imported earlier, patch that copy too.
    import sys

    for module_name in (
        "vllm.v1.attention.backends.flash_attn",
        "vllm.models.qwen4_exp.nvidia.qsa",
        "vllm.models.qwen4_exp.amd.qsa",
    ):
        module = sys.modules.get(module_name)
        if module is None:
            continue
        for name in (
            "flash_attn_varlen_func",
            "reshape_and_cache_flash",
            "get_scheduler_metadata",
            "compile_flash_attn_varlen_func_from_specs",
            "flash_attn_supports_sinks",
            "is_flash_attn_varlen_func_available",
        ):
            if hasattr(fa_utils, name):
                setattr(module, name, getattr(fa_utils, name))
    return True


def _gemma_rmsnorm_fallback(x, weight, eps):
    """Torch equivalent of flashinfer.norm.gemma_rmsnorm (Gemma (1+w) affine)."""
    import torch

    out_dtype = x.dtype
    x32 = x.float()
    var = x32.pow(2).mean(dim=-1, keepdim=True)
    y = x32 * torch.rsqrt(var + eps)
    return (y * (1.0 + weight.float())).to(out_dtype)


_INDEXER_MODULE = "vllm.models.qwen4_exp.nvidia.indexer_qsa"
_INDEXER_IMPORT_ANCHOR = "from flashinfer.norm import gemma_rmsnorm"
_NORM_READY_FLAG = "_fl_iluvatar_gemma_rmsnorm_fallback"
_ROPE_CUDA_ANCHOR = "rotary_emb.apply_rotary_emb.forward_cuda("
_ROPE_NATIVE_CALL = "rotary_emb.apply_rotary_emb.forward_native("
_ROPE_READY_FLAG = "_fl_iluvatar_rope_native"


def _patch_indexer_rope(module) -> bool:
    """Route QSA's 1-D RoPE through forward_native instead of flash-attn.

    ``apply_qsa_rope`` calls ``RotaryEmbedding.apply_rotary_emb.forward_cuda``
    directly, bypassing the CustomOp platform dispatch; that path imports
    ``vllm.vllm_flash_attn.layers.rotary``, which does not exist without the
    CUDA flash-attn extension. ``forward_native`` has the same signature and is
    the reference torch implementation.
    """
    if getattr(module, _ROPE_READY_FLAG, False):
        return True
    fn = getattr(module, "apply_qsa_rope", None)
    if fn is None:
        return False

    import inspect
    import textwrap

    source = textwrap.dedent(inspect.getsource(fn))
    if _ROPE_CUDA_ANCHOR not in source:
        raise RuntimeError(
            "apply_qsa_rope no longer calls apply_rotary_emb.forward_cuda; "
            "revalidate the Iluvatar RoPE fallback"
        )
    namespace = module.__dict__
    exec(
        compile(
            source.replace(_ROPE_CUDA_ANCHOR, _ROPE_NATIVE_CALL, 1),
            module.__file__,
            "exec",
        ),
        namespace,
    )
    module.apply_qsa_rope = namespace["apply_qsa_rope"]
    setattr(module, _ROPE_READY_FLAG, True)
    logger.info(
        "[vllm_fl] Qwen4Exp QSA indexer: apply_qsa_rope uses forward_native "
        "(no flash-attn rotary extension on Iluvatar)"
    )
    return True


def _patch_indexer_class(module) -> bool:
    """Replace the unfused path's flashinfer import without faking the package.

    The fused prepare path is CUDA-only, so Iluvatar always takes the unfused
    reference path, whose first statement imports flashinfer's gemma_rmsnorm.
    Rewriting that single import keeps flashinfer genuinely unavailable for
    every other vLLM code path (backend selectors must keep seeing it as
    absent). Hard-fails if upstream changes shape, instead of silently
    generating wrong numbers.
    """
    import inspect
    import textwrap

    cls = getattr(module, "QSAIndexer", None)
    if cls is None:
        return False
    if getattr(cls, _NORM_READY_FLAG, False):
        return True

    source = textwrap.dedent(inspect.getsource(cls.forward))
    if _INDEXER_IMPORT_ANCHOR not in source:
        raise RuntimeError(
            "QSAIndexer.forward no longer imports flashinfer.norm.gemma_rmsnorm; "
            "revalidate the Iluvatar norm fallback"
        )
    patched_source = source.replace(
        _INDEXER_IMPORT_ANCHOR,
        "gemma_rmsnorm = _fl_iluvatar_gemma_rmsnorm",
        1,
    )
    namespace = module.__dict__
    namespace["_fl_iluvatar_gemma_rmsnorm"] = _gemma_rmsnorm_fallback
    exec(compile(patched_source, module.__file__, "exec"), namespace)
    cls.forward = namespace["forward"]
    setattr(cls, _NORM_READY_FLAG, True)
    logger.info(
        "[vllm_fl] Qwen4Exp QSA indexer: replaced flashinfer gemma_rmsnorm "
        "with the torch fallback (unfused reference path)"
    )
    return True


def _patch_indexer_module(module) -> bool:
    _patch_indexer_rope(module)
    return _patch_indexer_class(module)


def install_indexer_norm_fallback() -> bool:
    """Patch QSAIndexer as soon as its module finishes importing."""
    import importlib
    import importlib.abc
    import importlib.machinery
    import sys

    module = sys.modules.get(_INDEXER_MODULE)
    if module is not None:
        return _patch_indexer_module(module)
    if getattr(install_indexer_norm_fallback, "_installed", False):
        return True

    class _Loader(importlib.abc.Loader):
        def __init__(self, real_loader):
            self._real = real_loader

        def create_module(self, spec):
            return self._real.create_module(spec)

        def exec_module(self, module):
            self._real.exec_module(module)
            _patch_indexer_module(module)

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname != _INDEXER_MODULE:
                return None
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if spec is None or spec.loader is None:
                return None
            spec.loader = _Loader(spec.loader)
            return spec

    sys.meta_path.insert(0, _Finder())
    install_indexer_norm_fallback._installed = True
    return True


_TOPK_SCHEMAS = {
    "persistent_topk": (
        "persistent_topk(Tensor logits, Tensor lengths, Tensor! output, "
        "Tensor workspace, int k, int max_seq_len) -> ()"
    ),
    "cooperative_topk": (
        "cooperative_topk(Tensor logits, Tensor lengths, Tensor! output, "
        "Tensor workspace, int k, int max_seq_len) -> ()"
    ),
}
_topk_lib = None
_qwen4_w4a16_topk_width = 0
_qwen4_topk_logged = set()


def _topk_reference_impl(logits, lengths, output, workspace, k, max_seq_len):
    """Torch equivalent of vLLM's radix top-k (same contract as its reference).

    Rows are selected by value (descending); entries past a row's valid length
    become -1, and rows shorter than k are -1-filled on the tail.
    """
    import torch

    num_rows, width = logits.shape
    k = int(k)
    if (
        0 < width <= _qwen4_w4a16_topk_width
        and k == 512
        and logits.dtype == torch.float32
        and logits.stride(1) == 1
        and lengths.numel() == num_rows
        and lengths.is_contiguous()
        and lengths.dtype in (torch.int32, torch.int64)
        and output.shape == (num_rows, k)
        and output.dtype == torch.int32
        and output.stride(1) == 1
        and num_rows > 0
    ):
        from flag_gems.fused.qwen4_qsa_topk import qwen4_qsa_topk

        regime = width >= 4096
        if regime not in _qwen4_topk_logged:
            _qwen4_topk_logged.add(regime)
            logging.getLogger("vllm").info(
                "FlagGems Qwen4 W4A16 QSA top-k selected, rows=%d width=%d k=%d dtype=%s",
                num_rows, width, k, logits.dtype,
            )
        qwen4_qsa_topk(logits, lengths, output)
        return
    ends = lengths.reshape(-1).to(torch.int64)
    cols = torch.arange(width, device=logits.device)
    masked = logits.masked_fill(cols.unsqueeze(0) >= ends.unsqueeze(1), float("-inf"))
    kk = min(k, width)
    indices = masked.topk(kk, dim=-1).indices.to(torch.int32)
    if kk < k:
        pad = torch.full(
            (num_rows, k - kk), -1, dtype=torch.int32, device=logits.device
        )
        indices = torch.cat((indices, pad), dim=-1)
    in_range = torch.arange(k, device=logits.device).unsqueeze(0) < ends.unsqueeze(1)
    output.copy_(torch.where(in_range, indices, torch.full_like(indices, -1)))


def install_topk_fallback() -> bool:
    """Provide the CUDA dispatch for the radix top-k ops the QSA indexer calls."""
    global _topk_lib
    if _topk_lib is not None:
        return True
    import torch

    try:
        lib = torch.library.Library("_C", "FRAGMENT")
    except Exception:
        logger.exception("[vllm_fl] could not open the _C library fragment")
        return False

    for name, schema in _TOPK_SCHEMAS.items():
        has_cuda = False
        try:
            has_cuda = torch._C._dispatch_has_computed_kernel_for_dispatch_key(
                f"_C::{name}", "CUDA"
            )
        except Exception:
            pass
        if not has_cuda:
            op = getattr(getattr(torch.ops, "_C", None), name, None)
            if op is None:
                lib.define(schema)
            try:
                lib.impl(name, _topk_reference_impl, "CUDA")
            except Exception:
                logger.exception("[vllm_fl] could not register %s fallback", name)
                return False
    _topk_lib = lib
    logger.info(
        "[vllm_fl] Qwen4Exp QSA: registered torch top-k fallback for "
        "_C::persistent_topk/_C::cooperative_topk"
    )
    return True


def apply() -> bool:
    from vllm.platforms import current_platform

    if getattr(current_platform, "vendor_name", None) != "iluvatar":
        return False
    try:
        bound = _bind_fa_utils()
    except Exception:
        logger.exception("[vllm_fl] Qwen4Exp QSA Iluvatar compat failed")
        return False
    if bound:
        logger.info(
            "[vllm_fl] Qwen4Exp QSA compat: bound portable "
            "reshape_and_cache_flash, flash-attn varlen guard opened"
        )
    try:
        install_indexer_norm_fallback()
        install_topk_fallback()
    except Exception:
        logger.exception("[vllm_fl] Qwen4Exp QSA indexer fallbacks failed")
        return False
    return True
