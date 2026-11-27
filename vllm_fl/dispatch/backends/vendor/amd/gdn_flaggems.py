# Copyright (c) 2026 BAAI. All rights reserved.

"""Route vLLM's Qwen3.5/3.6 GDN (gated delta net) kernels to FlagGems-vllm on AMD.

vLLM's GDN layer imports its Triton kernels by name, so the FlagGems-vllm
equivalents are bound into the modules that call them (same pattern as the
other vendor FLA rebinds in this plugin):

* ``chunk_gated_delta_rule_fwd`` (prefill)  -> ``flaggems_vllm.ops.FLA``.
  FlagGems-vllm keeps the recurrent state as ``[N, HV, K, V]``; vLLM's cache is
  ``[N, HV, V, K]``, so the state is transposed on the way in and out.
  Precision vs a float64 recurrence is identical to vLLM's kernel
  (~/w8a8-395/test_gdn_up.py).
* ``fused_recurrent_gated_delta_rule_packed_decode`` (decode) -> FlagGems-vllm.
  It rounds ``beta = sigmoid(b)`` to the activation dtype like the HF
  reference (the upstream plugin patches vLLM's kernel the same way).
* ``causal_conv1d_fn`` / ``causal_conv1d_update`` -> FlagGems-vllm, called
  with vLLM's PAD/NULL slot ids (FlagGems-vllm defaults both to -1; vLLM's
  null block is 0).

``fused_post_conv_prep`` and ``RMSNormGated`` have no FlagGems / FlagGems-vllm
implementation and stay on vLLM's Triton kernels.
"""

from __future__ import annotations

import importlib
import logging

import torch

logger = logging.getLogger(__name__)

_GDN_MODULE = "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"
_FLA_CHUNK_MODULE = "vllm.third_party.flash_linear_attention.ops.chunk"
_MARK = "_vllm_fl_amd_gems_gdn"


def install(count=None) -> list[str]:
    """Bind the FlagGems-vllm GDN kernels; returns the list of patched names."""
    count = count or (lambda name: None)
    patched = []
    try:
        gdn = importlib.import_module(_GDN_MODULE)
        fla_chunk = importlib.import_module(_FLA_CHUNK_MODULE)
        from flaggems_vllm.ops import causal_conv1d as fg_conv
        from flaggems_vllm.ops.FLA import chunk_gated_delta_rule_fwd as fg_chunk_fwd
        fg_packed = importlib.import_module(
            "flaggems_vllm.ops.FLA.fused_recurrent_gated_delta_rule_packed_decode"
        ).fused_recurrent_gated_delta_rule_packed_decode
        from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, PAD_SLOT_ID
    except Exception as e:  # missing module on this vLLM / FlagGems-vllm build
        logger.info("FlagGems-vllm GDN kernels not installed: %s", e)
        return patched
    if getattr(fla_chunk.chunk_gated_delta_rule_fwd, _MARK, False):
        return patched
    import os

    vl_chunk_fwd = fla_chunk.chunk_gated_delta_rule_fwd
    debug_cmp = os.environ.get("VLLM_FL_AMD_GEMS_GDN_DEBUG", "0") == "1"

    # FlagGems-vllm derives chunk indices from cu_seqlens with host syncs
    # (.item()/repeat_interleave) behind an identity-keyed tensor_cache. vLLM
    # passes the same cu_seqlens object to every GDN layer of a forward, so
    # keep the int64 copy stable too: one derivation per forward instead of 30.
    _cu_cache = {}

    def _long_cu(cu_seqlens):
        if cu_seqlens is None:
            return None
        if cu_seqlens.dtype == torch.long:
            return cu_seqlens
        # identity (the cached entry holds a reference, so the id cannot be
        # recycled) + data_ptr; _version is unavailable on inference tensors
        key = (id(cu_seqlens), cu_seqlens.data_ptr())
        hit = _cu_cache.get("last")
        if hit is not None and hit[0] == key and hit[1] is cu_seqlens:
            return hit[2]
        out = cu_seqlens.to(torch.long)
        _cu_cache["last"] = (key, cu_seqlens, out)
        return out

    def chunk_fwd(q, k, v, g, beta, scale, initial_state, output_final_state,
                  cu_seqlens=None, chunk_indices=None, chunk_offsets=None,
                  core_attn_out=None):
        count("py::gdn_chunk_fwd")
        if debug_cmp:
            ref = vl_chunk_fwd(q, k, v, g.clone(), beta, scale,
                               None if initial_state is None else initial_state.clone(),
                               output_final_state, cu_seqlens, chunk_indices, chunk_offsets, None)
        h0 = None if initial_state is None else initial_state.transpose(-1, -2).contiguous()
        cu = _long_cu(cu_seqlens)
        g_out, o, A, final_state, *_ = fg_chunk_fwd(
            q, k, v, g, beta, scale, h0, output_final_state, cu)
        if final_state is not None:
            final_state = final_state.transpose(-1, -2)
        if debug_cmp:
            def _rel(x, y):
                return ((x.float() - y.float()).abs().max() / (y.float().abs().max() + 1e-12)).item()
            logger.warning(
                "GDN_DEBUG chunk q%s qs%s v%s vs%s g%s gs%s %s beta%s h0%s cu%s(%s) idx=%s: out %.3e state %.3e",
                tuple(q.shape), q.stride(), tuple(v.shape), v.stride(), tuple(g.shape), g.stride(), g.dtype,
                beta.stride(), None if initial_state is None else (tuple(initial_state.shape), initial_state.stride()),
                None if cu_seqlens is None else cu_seqlens.tolist()[:6], None if cu_seqlens is None else cu_seqlens.dtype,
                chunk_indices is not None, _rel(o, ref[1]),
                _rel(final_state, ref[3]) if final_state is not None else -1)
        if core_attn_out is not None:
            core_attn_out.copy_(o.view(core_attn_out.shape))
            o = core_attn_out
        return g_out, o, A, final_state, None, None, None

    def packed_decode(*args, **kwargs):
        count("py::gdn_packed_decode")
        return fg_packed(*args, **kwargs)

    def conv1d_fn(x, weight, bias, conv_states, query_start_loc, cache_indices=None,
                  has_initial_state=None, activation="silu", pad_slot_id=PAD_SLOT_ID,
                  null_block_id=NULL_BLOCK_ID, **kwargs):
        count("py::gdn_causal_conv1d_fn")
        return fg_conv.causal_conv1d_fn(
            x, weight, bias, conv_states, query_start_loc, cache_indices=cache_indices,
            has_initial_state=has_initial_state, activation=activation,
            pad_slot_id=pad_slot_id, null_block_id=null_block_id, **kwargs)

    def conv1d_update(x, conv_state, weight, bias=None, activation=None,
                      conv_state_indices=None, null_block_id=NULL_BLOCK_ID, **kwargs):
        count("py::gdn_causal_conv1d_update")
        return fg_conv.causal_conv1d_update(
            x, conv_state, weight, bias, activation, conv_state_indices=conv_state_indices,
            null_block_id=null_block_id, **kwargs)

    for fn in (chunk_fwd, packed_decode, conv1d_fn, conv1d_update):
        setattr(fn, _MARK, True)
    import os

    # subset selection for A/B: VLLM_FL_AMD_GEMS_GDN_OPS=chunk,packed,conv,post_conv
    ops = set(os.environ.get("VLLM_FL_AMD_GEMS_GDN_OPS", "chunk,packed,conv,post_conv").split(","))
    if "post_conv" in ops and hasattr(gdn, "fused_post_conv_prep"):
        # vLLM's kernel walks tokens fastest (grid (L/16, H+HV)); on gfx1151 that
        # is 10-14x slower than heads-fastest at 4K-16K tokens (same math).
        from flaggems_vllm.ops.gdn_prefill_post_conv import fused_post_conv_prep as fg_post

        def post_conv(*args, **kwargs):
            count("py::gdn_fused_post_conv_prep")
            return fg_post(*args, **kwargs)

        setattr(post_conv, _MARK, True)
        gdn.fused_post_conv_prep = post_conv
        patched.append(f"{_GDN_MODULE}.fused_post_conv_prep")
    if "chunk" in ops:
        fla_chunk.chunk_gated_delta_rule_fwd = chunk_fwd
        patched.append(f"{_FLA_CHUNK_MODULE}.chunk_gated_delta_rule_fwd")
    for name, fn, tag in (
        ("fused_recurrent_gated_delta_rule_packed_decode", packed_decode, "packed"),
        ("causal_conv1d_fn", conv1d_fn, "conv"),
        ("causal_conv1d_update", conv1d_update, "conv"),
    ):
        if tag in ops and hasattr(gdn, name):
            setattr(gdn, name, fn)
            patched.append(f"{_GDN_MODULE}.{name}")
    return patched
