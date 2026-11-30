# Copyright (c) 2026 BAAI. All rights reserved.

"""AMD: run Qwen4 MoE checkpoints on vLLM's ``qwen4_exp`` model package.

vLLM 0.32 ships ``vllm/models/qwen4_exp`` (hyper-connections, PLE n-gram
embedding, QSA indexer sparse attention, MTP). This module bridges what the
FlagOS AMD stack (empty vLLM build + FlagTree + FlagGems) still needs:

* ``qwen4_moe`` checkpoints. Same fields as ``qwen4_exp``; the config dict is
  rewritten on load (model_type / architectures / sub-config types), so every
  vLLM code path keyed on the Qwen4Exp architecture names applies.
* INT8 PLE tables with one fp32 scale per row (FlagOS-Compressor "MSE INT8
  channel", announced by ``ple_int8_manifest.json``). vLLM only knows BF16 and
  FP8 with a global scale. Dequantized at lookup.
* PLE table placement. vLLM pins the table (20+ GB) in host RAM by default;
  APUs such as the Ryzen AI Max+ 395 have little host RAM next to a large GPU
  carve-out, so below 64 GiB host RAM the table stays on the device unless
  ``engram_config`` is given explicitly (VLLM_FL_QWEN4_PLE_CPU_OFFLOAD=0/1
  forces it).
* QSA owner: the FlashAttention availability guard (the attention math is
  vLLM's own Triton kernels), and prefill on the FlagGems-vllm flash-attention
  kernel where QSA is exactly dense (see ``_install_qsa_prefill``).
* QSA sparse kernel launch profiles that are pathological under FlagTree.

Everything is installed through import hooks before the model modules load.
Switches: VLLM_FL_QWEN4_QSA_DENSE (1, 0, check), VLLM_FL_QWEN4_QSA_HYBRID
(1/0), VLLM_FL_QWEN4_QSA_TILE (1 = 32,4; 0 = vLLM's; "BLOCK_N,WARPS").
"""

from __future__ import annotations

import importlib.abc
import importlib.util
import os
import sys

from vllm_fl.dispatch.logger_manager import get_logger

logger = get_logger(__name__)

_HOOKS: dict = {}
_LOGGED: dict = {}
_INSTALLED = False

_ARCH_MAP = {
    "Qwen4MoeForConditionalGeneration": "Qwen4ExpForConditionalGeneration",
    "Qwen4MoeForCausalLM": "Qwen4ExpForCausalLM",
}
_SUB_MAP = {"qwen4_moe_text": "qwen4_exp_text", "qwen4_moe_vision": "qwen4_exp_vision"}


def _on_import(name):
    # Several patches may target one module; they run in definition order.
    def deco(fn):
        _HOOKS.setdefault(name, []).append(fn)
        return fn

    return deco


# Hooks whose module was still executing when install() ran (e.g. the vLLM CLI
# imports vllm.engine.arg_utils -> vllm.config -> current_platform -> this
# plugin while arg_utils is half-initialised). They run on the next import that
# passes through _Finder once the module has finished executing.
_PENDING: list = []


def _initializing(module) -> bool:
    spec = getattr(module, "__spec__", None)
    return bool(getattr(spec, "_initializing", False))


def _run_hooks(module, hooks) -> None:
    for hook in hooks:
        try:
            hook(module)
        except Exception:  # a model patch must never take the platform down
            logger.warning("qwen4_exp_amd: hook %s on %s failed", hook.__name__,
                           module.__name__, exc_info=True)


def _flush_pending() -> None:
    for item in list(_PENDING):
        module, hooks = item
        if not _initializing(module):
            _PENDING.remove(item)
            _run_hooks(module, hooks)


class _Finder(importlib.abc.MetaPathFinder):
    """Run a patch right after the named module executes."""

    def find_spec(self, fullname, path, target=None):
        if _PENDING:
            _flush_pending()
        if fullname not in _HOOKS:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return spec
        orig_exec = spec.loader.exec_module

        def exec_module(module, _orig=orig_exec, _hooks=tuple(_HOOKS[fullname])):
            _orig(module)
            for hook in _hooks:
                hook(module)

        spec.loader.exec_module = exec_module
        return spec


def _rewrite_function(module, fn_name, subs):
    """Re-define ``module.fn_name`` from its source with textual substitutions
    ``[(old, new), ...]``; each ``old`` must occur exactly once."""
    import inspect
    import textwrap

    fn = getattr(module, fn_name)
    src = textwrap.dedent(inspect.getsource(fn))
    for old, new in subs:
        if src.count(old) != 1:
            raise RuntimeError(f"qwen4_exp_amd: pattern not found once in {fn_name}: {old}")
        src = src.replace(old, new)
    ns: dict = {}
    exec(compile(src, inspect.getsourcefile(fn), "exec"), module.__dict__, ns)
    setattr(module, fn_name, ns[fn_name])


# --------------------------------------------------------------------------
# qwen4_moe checkpoints -> qwen4_exp
# --------------------------------------------------------------------------


def _map_qwen4_moe(config: dict, path) -> None:
    config["model_type"] = "qwen4_exp"
    if config.get("architectures"):
        config["architectures"] = [_ARCH_MAP.get(a, a) for a in config["architectures"]]
    for key in ("text_config", "vision_config"):
        sub = config.get(key)
        if isinstance(sub, dict) and sub.get("model_type") in _SUB_MAP:
            sub["model_type"] = _SUB_MAP[sub["model_type"]]
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    if (
        "ple_embedding_dtype" not in text
        and isinstance(path, (str, os.PathLike))
        and os.path.isfile(os.path.join(path, "ple_int8_manifest.json"))
    ):
        text["ple_embedding_dtype"] = "int8_row"


def _patch_config_loading() -> None:
    import transformers

    cfg_cls = transformers.PreTrainedConfig
    if getattr(cfg_cls.get_config_dict, "_fl_qwen4", False):
        return
    orig = cfg_cls.get_config_dict.__func__

    def get_config_dict(cls, pretrained_model_name_or_path, **kwargs):
        config, rest = orig(cls, pretrained_model_name_or_path, **kwargs)
        if isinstance(config, dict) and config.get("model_type") == "qwen4_moe":
            _map_qwen4_moe(config, pretrained_model_name_or_path)
            if not _LOGGED.get("map"):
                _LOGGED["map"] = True
                logger.info("qwen4_moe checkpoint mapped onto vLLM qwen4_exp (PLE dtype: %s)",
                            (config.get("text_config") or config).get("ple_embedding_dtype", "bf16"))
        return config, rest

    get_config_dict._fl_qwen4 = True
    cfg_cls.get_config_dict = classmethod(get_config_dict)


@_on_import("vllm.engine.arg_utils")
def _patch_default_tokenizer(m) -> None:
    """qwen4_moe checkpoints ship a remote-code tokenizer (Python chat encoding,
    no Jinja template) plus ``tokenizer-compat/`` for Jinja ecosystems; vLLM's
    chat path needs the template, so default to the compat tokenizer."""
    cls = m.EngineArgs
    orig = cls.create_model_config

    def create_model_config(self, *args, **kwargs):
        model = self.model
        compat = os.path.join(str(model), "tokenizer-compat")
        if (self.tokenizer in (None, model) and os.path.isfile(os.path.join(compat, "tokenizer.json"))
                and os.path.isfile(os.path.join(str(model), "config.json"))):
            import json

            with open(os.path.join(str(model), "config.json")) as f:
                if json.load(f).get("model_type") == "qwen4_moe":
                    self.tokenizer = compat
                    logger.info("qwen4_moe: using tokenizer %s", compat)
        return orig(self, *args, **kwargs)

    cls.create_model_config = create_model_config


@_on_import("vllm.config.vllm")
def _patch_engram_default(m) -> None:
    cls = m.VllmConfig
    orig = cls._resolve_and_verify_engram_config

    def resolve(self):
        if self.engram_config is None:
            from vllm.config.engram import EngramConfig, model_has_engram_layers

            if model_has_engram_layers(self.model_config):
                force = os.environ.get("VLLM_FL_QWEN4_PLE_CPU_OFFLOAD")
                text = self.model_config.hf_text_config
                if getattr(text, "ple_embedding_dtype", None) == "int8_row":
                    offload = False  # the INT8 table has no pinned-host path
                elif force is not None:
                    offload = force == "1"
                else:
                    import psutil

                    offload = psutil.virtual_memory().total >= 64 * 2**30
                if not offload:
                    self.engram_config = EngramConfig(cpu_offload=False)
                    logger.info("Qwen4 PLE table kept on the device (INT8 table or host RAM < 64 GiB)")
        return orig(self)

    cls._resolve_and_verify_engram_config = resolve


# --------------------------------------------------------------------------
# INT8 PLE table (per-row fp32 scale)
# --------------------------------------------------------------------------


@_on_import("vllm.models.qwen4_exp.common.ngram_embedding")
def _patch_ngram_embedding(m) -> None:
    import torch
    from torch import nn

    from vllm.model_executor.utils import set_weight_attrs

    class Qwen4ExpPLEInt8RowEmbeddingMethod(m.Qwen4ExpPLEEmbeddingMethod):
        """INT8 PLE rows with a per-row fp32 scale; dequantized at lookup."""

        def create_weights(self, layer, input_size_per_partition, output_partition_sizes,
                           input_size, output_size, params_dtype, **extra_weight_attrs):
            if layer.supports_prefetch:
                raise NotImplementedError(
                    "INT8 PLE tables need the device-resident embedding "
                    "(engram_config={'cpu_offload': False})")
            rows = sum(output_partition_sizes)
            for name, dim, dtype in (("weight", input_size_per_partition, torch.int8),
                                     ("weight_scale", 1, torch.float32)):
                data = layer.allocate_embedding_weight(rows, dim, dtype)
                if name == "weight_scale":
                    data.fill_(float("nan"))  # unloaded rows are detected below
                param = nn.Parameter(data, requires_grad=False)
                set_weight_attrs(param, {"input_dim": 1, "output_dim": 0})
                set_weight_attrs(param, extra_weight_attrs)
                layer.register_parameter(name, param)

        def process_weights_after_loading(self, layer) -> None:
            n = layer.shard_indices.org_vocab_end_index - layer.shard_indices.org_vocab_start_index
            if not bool(torch.isfinite(layer.weight_scale[:n]).all()):
                raise ValueError("INT8 PLE checkpoint is missing per-row scales for some rows")

        def embedding(self, layer, input_):
            rows = layer.weight[input_]
            scale = layer.weight_scale[input_]
            return (rows.to(torch.float32) * scale).to(layer.params_dtype)

        def dequantize(self, layer, embeddings, output_dtype):
            return embeddings.to(output_dtype)

    m.Qwen4ExpPLEInt8RowEmbeddingMethod = Qwen4ExpPLEInt8RowEmbeddingMethod
    orig = m.Qwen4ExpPLEEmbeddingMethod.from_quant_config

    def from_quant_config(quant_config, prefix, embedding_dtype=None):
        if embedding_dtype == "int8_row":
            return Qwen4ExpPLEInt8RowEmbeddingMethod()
        return orig(quant_config, prefix, embedding_dtype)

    m.Qwen4ExpPLEEmbeddingMethod.from_quant_config = staticmethod(from_quant_config)


@_on_import("vllm.models.qwen4_exp.amd.ple_layer")
def _patch_ple_layer(m) -> None:
    cls = m.Qwen4ExpNGramEmbedding
    orig = cls.load_weights
    prefix, suffix = "ngram_embedding.shard_", ".weight_scale"

    def load_weights(self, weights):
        emb = self.ngram_embedding
        shard_size = (emb.org_vocab_size + self.split_ngram_parts - 1) // self.split_ngram_parts
        got_scale = False

        def rest():
            nonlocal got_scale
            for name, weight in weights:
                if name.startswith(prefix) and name.endswith(suffix):
                    index = int(name[len(prefix):-len(suffix)])
                    emb.weight_scale.weight_loader(
                        emb.weight_scale, weight.reshape(-1, 1),
                        checkpoint_start=index * shard_size)
                    got_scale = True
                    continue
                yield name, weight

        loaded = orig(self, rest())
        if got_scale:
            loaded.add("ngram_embedding.weight_scale")
        return loaded

    cls.load_weights = load_weights


# --------------------------------------------------------------------------
# QSA
# --------------------------------------------------------------------------


@_on_import("vllm.models.qwen4_exp.amd.qsa")
def _install_qsa_prefill(m) -> None:
    """Dense QSA prefill on FlagGems-vllm flash attention.

    For a query at position p the QSA selection is every token 0..p whenever
    (p + 1) // compress_ratio <= block_topk, i.e. p + 1 <= token_topk +
    compress_ratio - 1 (the selection width): all visible blocks are chosen and
    the partial tail block is appended. Those rows are plain causal attention.
    Per request they are a prefix of its query range, so a prefill batch splits
    into a dense part (flash attention over the paged cache, K/V tiles shared
    across queries) and a sparse remainder (vLLM's per-token gather kernel).
    """
    # The QSA owner only borrows FlashAttention's metadata builder and impl
    # shell; this ROCm build has no flash_attn_varlen_func for the guard.
    m.is_flash_attn_varlen_func_available = lambda: True

    import torch

    impl_cls = m.Qwen4ExpQSAFlashAttentionImpl
    orig_forward_qsa = impl_cls.forward_qsa
    mode = os.environ.get("VLLM_FL_QWEN4_QSA_DENSE", "1")
    hybrid = os.environ.get("VLLM_FL_QWEN4_QSA_HYBRID", "1") == "1"
    union = os.environ.get("VLLM_FL_QWEN4_QSA_UNION", "1") == "1"
    # dense rows (selection = every token up to the row) on the union kernel too
    union_all = os.environ.get("VLLM_FL_QWEN4_QSA_UNION_ALL", "1") == "1"
    # optional: dense rows on the GQA-packed causal kernel (measured equal to the union path)
    dense_gqa = os.environ.get("VLLM_FL_QWEN4_QSA_DENSE_GQA", "0") == "1"
    checked = [0]

    def caches(self, kv_cache):
        from vllm.utils.torch_utils import canonicalize_singleton_dim_strides as canon

        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        return canon(key_cache), canon(value_cache)

    def run_hybrid(self, layer, query, kv_cache, md, output, token_to_req, width):
        from flaggems_vllm import flash_attn_varlen_func

        from vllm.models.qwen4_exp.amd.ops.qsa import qsa_sparse_paged_attention

        n = md.num_actual_tokens
        starts = md.query_start_loc.tolist()
        seq_lens = md.seq_lens.tolist()
        dense_reqs, dense_rows, sparse_rows, cu, used = [], [], [], [0], []
        for r, seq_len in enumerate(seq_lens):
            qs, qe = starts[r], starts[r + 1]
            ctx = seq_len - (qe - qs)
            nd = max(0, min(qe - qs, width - ctx))
            if nd:
                dense_reqs.append(r)
                dense_rows.append((qs, qs + nd))
                cu.append(cu[-1] + nd)
                used.append(ctx + nd)
            if qs + nd < qe:
                sparse_rows.append((qs + nd, qe))
        if not dense_rows or not sparse_rows:
            return False
        dev = query.device

        def rows(ranges):
            return torch.cat([torch.arange(a, b, device=dev) for a, b in ranges])

        idx_d, idx_s = rows(dense_rows), rows(sparse_rows)
        key_cache, value_cache = caches(self, kv_cache)
        output.zero_()  # rows past query_start_loc[-1] must stay 0 (gate is applied to all)
        out_d = torch.empty((idx_d.numel(), *query.shape[1:]), dtype=query.dtype, device=dev)
        flash_attn_varlen_func(
            q=query.index_select(0, idx_d), k=key_cache, v=value_cache, out=out_d,
            cu_seqlens_q=torch.tensor(cu, dtype=torch.int32, device=dev),
            max_seqlen_q=max(b - a for a, b in dense_rows),
            seqused_k=torch.tensor(used, dtype=torch.int32, device=dev),
            max_seqlen_k=max(used), softmax_scale=self.scale, causal=True,
            block_table=md.block_table.index_select(0, torch.tensor(dense_reqs, device=dev)),
            num_splits=0)
        output.index_copy_(0, idx_d, out_d)
        out_s = qsa_sparse_paged_attention(
            query.index_select(0, idx_s), key_cache, value_cache,
            layer.topk_indices_buffer.index_select(0, idx_s), md.block_table,
            token_to_req.index_select(0, idx_s).contiguous())
        output.index_copy_(0, idx_s, out_s)
        return True

    def run_union(self, layer, query, kv_cache, md, output, width):
        """Dense prefix on flash attention, sparse rows on the tile-union kernel."""
        from flaggems_vllm import flash_attn_varlen_func
        from flaggems_vllm.ops.qwen4_qsa import qsa_union_attention

        starts = md.query_start_loc.tolist()
        seq_lens = md.seq_lens.tolist()
        dense_reqs, dense_rows, cu, used, sparse_rows, sparse_reqs = [], [], [0], [], [], []
        for r, seq_len in enumerate(seq_lens):
            qs, qe = starts[r], starts[r + 1]
            ctx = seq_len - (qe - qs)
            nd = 0 if (union_all and not dense_gqa) else max(0, min(qe - qs, width - ctx))
            if nd:
                dense_reqs.append(r)
                dense_rows.append((qs, qs + nd))
                cu.append(cu[-1] + nd)
                used.append(ctx + nd)
            if qs + nd < qe:
                sparse_rows.append((qs + nd, qe))
                sparse_reqs.append(r)
        dev = query.device
        key_cache, value_cache = caches(self, kv_cache)
        output.zero_()  # rows past query_start_loc[-1] must stay 0 (gate is applied to all)
        if dense_rows and dense_gqa:
            from flaggems_vllm.ops.gqa_prefill_attention import gqa_paged_causal_attention

            gqa_paged_causal_attention(
                query, key_cache, value_cache, md.block_table, dense_rows, dense_reqs,
                [u - (b - a) for u, (a, b) in zip(used, dense_rows)], out=output,
                scale=self.scale)
        elif dense_rows:
            contiguous = len(dense_rows) == 1
            if contiguous:
                (a, b), = dense_rows
                q_d, out_d = query[a:b], output[a:b]
            else:
                idx_d = torch.cat([torch.arange(a, b, device=dev) for a, b in dense_rows])
                q_d = query.index_select(0, idx_d)
                out_d = torch.empty_like(q_d)
            flash_attn_varlen_func(
                q=q_d, k=key_cache, v=value_cache, out=out_d,
                cu_seqlens_q=torch.tensor(cu, dtype=torch.int32, device=dev),
                max_seqlen_q=max(b - a for a, b in dense_rows),
                seqused_k=torch.tensor(used, dtype=torch.int32, device=dev),
                max_seqlen_k=max(used), softmax_scale=self.scale, causal=True,
                block_table=md.block_table.index_select(0, torch.tensor(dense_reqs, device=dev)),
                num_splits=0)
            if not contiguous:
                output.index_copy_(0, idx_d, out_d)
        if sparse_rows:
            qsa_union_attention(query, key_cache, value_cache, layer.topk_indices_buffer,
                                md.block_table, sparse_rows, sparse_reqs, out=output,
                                scale=self.scale)

    def run_dense(self, query, kv_cache, md, output):
        from flaggems_vllm import flash_attn_varlen_func

        n = md.num_actual_tokens
        output.zero_()  # as the original: rows past query_start_loc[-1] stay 0
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        flash_attn_varlen_func(
            q=query[:n], k=key_cache, v=value_cache, out=output[:n],
            cu_seqlens_q=md.query_start_loc, max_seqlen_q=md.max_query_len,
            seqused_k=md.seq_lens, max_seqlen_k=md.max_seq_len,
            softmax_scale=self.scale, causal=True, block_table=md.block_table,
            num_splits=0)

    def forward_qsa(self, layer, query, key, value, kv_cache, attn_metadata, output,
                    token_to_req, output_scale=None, output_block_scale=None):
        md = attn_metadata
        width = layer.topk_indices_buffer.shape[1]
        n = md.num_actual_tokens
        eligible = (mode != "0" and n > 0 and md.max_query_len > 1
                    and output_scale is None and output_block_scale is None
                    and not torch.cuda.is_current_stream_capturing())
        if eligible and md.max_seq_len <= width and not (union and (union_all or dense_gqa)):
            run_dense(self, query, kv_cache, md, output)
        elif eligible and union:
            run_union(self, layer, query, kv_cache, md, output, width)
        elif not (eligible and hybrid
                  and run_hybrid(self, layer, query, kv_cache, md, output, token_to_req, width)):
            return orig_forward_qsa(self, layer, query, key, value, kv_cache, md, output,
                                    token_to_req, output_scale, output_block_scale)
        if mode == "check" and checked[0] < 40:
            ref = torch.empty_like(output)
            orig_forward_qsa(self, layer, query, key, value, kv_cache, md, ref,
                             token_to_req, None, None)
            diff = (ref[:n].float() - output[:n].float()).abs()
            logger.info("QSA dense/hybrid check n=%d max_seq=%d max|d|=%.3e mean|d|=%.3e",
                        n, md.max_seq_len, diff.max().item(), diff.mean().item())
            checked[0] += 1
        return output

    impl_cls.forward_qsa = forward_qsa


@_on_import("vllm.models.qwen4_exp.amd.ops.qsa")
def _patch_qsa_tiles(m) -> None:
    # The launcher's wide profiles (BLOCK_N=64, 2 warps; tuned on GB300) are
    # pathological under FlagTree on gfx1151: 1024 rows x 2051 selected tokens
    # 260 ms (native Triton 3.8: 23 ms); BLOCK_N=32 / 4 warps: 39.8 ms.
    tile = os.environ.get("VLLM_FL_QWEN4_QSA_TILE", "1")
    if tile == "0":
        return
    block_n, warps = (32, 4) if tile == "1" else (int(v) for v in tile.split(","))
    subs = [(f"block_n, target_splits, partial_warps = 64, {splits}, 2",
             f"block_n, target_splits, partial_warps = {block_n}, {splits}, {warps}")
            for splits in (8, 4, 1)]
    _rewrite_function(m, "qsa_sparse_paged_attention", subs)


@_on_import("vllm.models.qwen4_exp.amd.ops.qsa")
def _patch_qsa_decode(m) -> None:
    # Sparse attention outside the union prefill path (decode, CUDA-graph capture,
    # fallbacks) on FlagGems-vllm: vLLM's kernels with BLOCK_M padded to 16 on
    # gfx11, so FlagTree emits WMMA instead of spilling scalar FMAs
    # (decode 1 row: 91 -> 21 us per layer; 8 rows: 451 -> 100 us).
    if os.environ.get("VLLM_FL_QWEN4_QSA_DECODE", "1") != "1":
        return
    from flaggems_vllm.ops.qwen4_qsa_decode import qsa_sparse_paged_attention

    m.qsa_sparse_paged_attention = qsa_sparse_paged_attention


@_on_import("vllm.models.qwen4_exp.amd.ops.qsa")
def _patch_qsa_indexer(m) -> None:
    # Indexer logits for prefill-sized row chunks on tensor cores (FlagGems-vllm);
    # vLLM's kernel is FP32 elementwise and re-reads every key per query row.
    if os.environ.get("VLLM_FL_QWEN4_QSA_INDEX_TC", "1") != "1":
        return
    import torch

    orig = m.qsa_mqa_paged

    def qsa_mqa_paged(q, k_cache, page_table, token_to_req, query_positions,
                      sequence_lengths, compress_ratio, num_columns=None, score_scale=None):
        if q.shape[0] >= 64 and not torch.cuda.is_current_stream_capturing():
            from flaggems_vllm.ops.qwen4_qsa import qsa_mqa_paged_tc

            return qsa_mqa_paged_tc(q, k_cache, page_table, token_to_req, query_positions,
                                    sequence_lengths, compress_ratio, num_columns, score_scale)
        return orig(q, k_cache, page_table, token_to_req, query_positions,
                    sequence_lengths, compress_ratio, num_columns, score_scale)

    m.qsa_mqa_paged = qsa_mqa_paged


_HC_LIB = None


def _hc_compile_ops():
    """Opaque FlagGems-vllm HC ops for torch.compile (Dynamo cannot trace the
    Triton launchers). Shapes are decided at run time inside the op."""
    import torch

    global _HC_LIB
    if _HC_LIB is not None:
        return torch.ops.vllm_fl_qwen4
    lib = torch.library.Library("vllm_fl_qwen4", "DEF")
    lib.define("hc_combine_norm(Tensor residual, Tensor block_output, Tensor injection_logits,"
               " Tensor norm_weight, float eps, int hc_count) -> (Tensor, Tensor)")
    lib.define("hc_up_gate_mix(Tensor lora, Tensor weight, Tensor xn, int hc_count) -> Tensor")

    @torch.library.impl(lib, "hc_combine_norm", "CompositeExplicitAutograd")
    def _norm(residual, block_output, injection_logits, norm_weight, eps, hc_count):
        from flaggems_vllm.ops.qwen4_hc_norm import hc_combine_norm
        return hc_combine_norm(residual, block_output, injection_logits, norm_weight, eps,
                               hc_count)

    @torch.library.register_fake("vllm_fl_qwen4::hc_combine_norm")
    def _norm_fake(residual, block_output, injection_logits, norm_weight, eps, hc_count):
        return residual.new_empty(residual.shape), residual.new_empty(residual.shape)

    @torch.library.impl(lib, "hc_up_gate_mix", "CompositeExplicitAutograd")
    def _upmix(lora, weight, xn, hc_count):
        # decode-sized batches: vLLM's linear + gate mix (faster below 64 rows,
        # and what the eager / CUDA-graph decode path runs)
        if lora.shape[0] < 64:
            from vllm.models.qwen4_exp.amd.ops.hc import _hc_gate_mix
            return _hc_gate_mix(xn, torch.nn.functional.linear(lora, weight), hc_count)
        from flaggems_vllm.ops.qwen4_hc import hc_up_gate_mix
        return hc_up_gate_mix(lora, weight, xn, hc_count)

    @torch.library.register_fake("vllm_fl_qwen4::hc_up_gate_mix")
    def _upmix_fake(lora, weight, xn, hc_count):
        return xn.new_empty((xn.shape[0], xn.shape[1] // hc_count))

    _HC_LIB = lib
    return torch.ops.vllm_fl_qwen4


@_on_import("vllm.models.qwen4_exp.amd.hyperconnection")
def _patch_hc_upmix(m) -> None:
    # Prefill: fuse the HC up-projection with the gate mix (FlagGems-vllm) so the
    # [M, hc*hidden] gate is never written; decode keeps vLLM's path.
    if os.environ.get("VLLM_FL_QWEN4_HC_NORM", "1") == "1":
        # combine + grouped RMSNorm with streams fastest (FlagGems-vllm; same
        # math, 16K tokens 5.0 -> 4.0 ms); used by prefill and decode.
        import torch as _torch

        from flaggems_vllm.ops.qwen4_hc_norm import hc_combine_norm as fg_hc_norm

        _hc_compile_ops()

        def hc_combine_norm(*args):
            # under torch.compile: same kernel behind an opaque custom op
            if _torch.compiler.is_compiling():
                return _torch.ops.vllm_fl_qwen4.hc_combine_norm(*args)
            return fg_hc_norm(*args)

        m.hc_combine_norm = hc_combine_norm
    if os.environ.get("VLLM_FL_QWEN4_HC_UPMIX", "1") != "1":
        return
    import torch

    from vllm.models.qwen4_exp.amd.ops.hc import hc_silu

    cls = m.GatedResidual
    orig_mix, orig_cm = cls.mix, cls.combine_and_mix

    compile_fused = os.environ.get("VLLM_FL_QWEN4_HC_UPMIX_COMPILE", "1") == "1"
    _hc_compile_ops()

    def fused_ok(x, self=None):
        if self is not None and (self.lora_rank % 32 or self.hidden_size % 64):
            return False  # hc_up_gate_mix tiles (BK=32, BN=64)
        # torch.compile traces one graph for every batch size (a shape test here
        # would be frozen at trace time): the custom op picks the path per call
        if torch.compiler.is_compiling():
            return compile_fused
        if torch.cuda.is_current_stream_capturing():
            return False
        return x.shape[0] >= 64

    def finish(self, xn):
        from flaggems_vllm.ops.qwen4_hc import hc_up_gate_mix

        if self.use_combine:
            lora, injection, _ = self.input_mix_weight_down_block_inject(xn).split(
                [self.lora_rank, self.hc_count, self.pad_size], dim=-1)
        else:
            lora, injection = self.input_mix_weight_down(xn), None
        lora = hc_silu(lora, self.hc_count)
        if torch.compiler.is_compiling():
            return torch.ops.vllm_fl_qwen4.hc_up_gate_mix(
                lora, self.input_mix_weight_up.weight, xn, self.hc_count), injection
        return hc_up_gate_mix(lora, self.input_mix_weight_up.weight, xn, self.hc_count), injection

    def mix(self, hidden_states):
        if not fused_ok(hidden_states, self):
            return orig_mix(self, hidden_states)
        xn = m.grouped_gemma_rmsnorm(hidden_states, self.hc_norm.weight,
                                     self.config.rms_norm_eps, self.hc_count)
        block_input, injection = finish(self, xn)
        return hidden_states, block_input, injection

    def combine_and_mix(self, hidden_states, prev_block_output, prev_injection):
        if not fused_ok(hidden_states, self):
            return orig_cm(self, hidden_states, prev_block_output, prev_injection)
        hidden_states, xn = m.hc_combine_norm(hidden_states, prev_block_output, prev_injection,
                                              self.hc_norm.weight, self.config.rms_norm_eps,
                                              self.hc_count)
        block_input, injection = finish(self, xn)
        return hidden_states, block_input, injection

    cls.mix, cls.combine_and_mix = mix, combine_and_mix


def install() -> None:
    """Install the qwen4_moe config mapping and the qwen4_exp import hooks."""
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True
    _patch_config_loading()
    for name, hooks in _HOOKS.items():
        module = sys.modules.get(name)
        if module is None:
            continue
        if _initializing(module):  # still executing: run once it has finished
            _PENDING.append((module, tuple(hooks)))
        else:  # imported before the plugin loaded
            _run_hooks(module, hooks)
    sys.meta_path.insert(0, _Finder())
