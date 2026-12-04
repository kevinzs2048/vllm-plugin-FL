"""Qwen4 MoE short-context, batch-one text execution on the vLLM CPU worker."""

import math
import os

import torch
from torch import nn
from torch.nn import functional as F

from vllm.model_executor.layers.attention import Attention
from vllm.v1.attention.backends.cpu_attn import (
    CPUAttentionBackend,
    CPUAttentionBackendImpl,
)

from flag_gems.runtime.backend._arm.ops.residual_mix import (
    mix_branches,
    inject_residual,
    conv_step,
    gate_norm,
    low_gain,
    table_mix,
    table_conv_step,
    finish_experts,
)

from flag_gems.runtime.backend._arm.fused.ordered_bf16 import ordered_bf16_linear
from flag_gems.runtime.backend._arm.fused.gemma_norm import grouped_gemma_norm
from flag_gems.runtime.backend._arm.ops.ordered_attention import value_product

from vllm_fl.quantization import qwen4_arm_smooth as quant

TUNED = os.getenv("FL_QWEN4_TUNED", "1") == "1"
kernel = torch.ops.flag_gems_arm_gdn


USE_PREFILL_TABLES = os.getenv("FL_QWEN4_PREFILL_TABLES", "1") == "1"
USE_ORDERED_PREFILL = os.getenv("FL_QWEN4_ORDERED_PREFILL", "1") == "1"
SHARED_EXPERT = os.getenv("FL_QWEN4_SHARED_EXPERT", "1") == "1"
FUSE_FINISH = os.getenv("FL_QWEN4_FINISH_EXPERTS", "1") == "1"
USE_CONV_TABLE = os.getenv("FL_QWEN4_CONV_TABLE", "1") == "1"
USE_TABLES = os.getenv("FL_QWEN4_HC_TABLE", "1") == "1"
FUSE_GDN_POST = os.getenv("FL_QWEN4_GDN_POST", "1") == "1"
GROUP_NORM = os.getenv("FL_QWEN4_GROUP_NORM", "1") == "1"
FUSE_HC = os.getenv("FL_QWEN4_MIX_DECODE", "1") == "1"
FUSE_CONV = os.getenv("FL_QWEN4_CONV_DECODE", "1") == "1"


def add_branch(x, y, inject):
    if FUSE_HC and len(x) == 1:
        return inject_residual(x, y, inject)
    return x + (y[:, None, :] * inject[:, :, None]).flatten(1)


def group_norm(x, w, group=2048):
    if w.numel() == group:
        return kernel.gemma_rmsnorm(x.contiguous(), w, 1e-6)
    if GROUP_NORM and x.is_contiguous():
        return grouped_gemma_norm(x, w, group)
    return torch.cat(
        [
            kernel.gemma_rmsnorm(a.contiguous(), b, 1e-6)
            for a, b in zip(x.split(group, -1), w.split(group))
        ],
        -1,
    )


def conv(x, w, prev, dilation=1):
    if (
        FUSE_CONV
        and len(x) == 1
        and prev is not None
        and dilation == 1
        and w.is_contiguous()
        and w.shape[-1] >= 2
        and x.shape[1] % 256 == 0
    ):
        return conv_step(x, w, prev), prev
    width = w.shape[-1]
    hist = (width - 1) * dilation
    buf = torch.cat((prev, x), 0) if prev is not None else F.pad(x, (0, 0, hist, 0))
    y = buf[: len(x)].float() * w[:, 0].float()
    for j in range(1, width):
        s = j * dilation
        y.addcmul_(buf[s : s + len(x)].float(), w[:, j].float())
    return F.silu(y.bfloat16()), buf[-hist:].clone()


def rotary(x, cs, sn):
    n = cs.shape[-1]
    a, b = x[..., :n].chunk(2, -1)
    rotated = x[..., :n] * cs + torch.cat((-b, a), -1) * sn
    return torch.cat((rotated, x[..., n:]), -1)


class Qwen4BF16AttentionImpl(CPUAttentionBackendImpl):
    """Use the scheduler's pages and the checkpoint reference's BF16 rounding order."""

    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        storage = kv_cache.view(-1, self.num_kv_heads, 2, self.head_size)
        slots = slot_mapping.long().flatten()
        active = slots >= 0
        storage[slots[active], :, 0] = key[: len(slots)][active]
        storage[slots[active], :, 1] = value[: len(slots)][active]

    def forward(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output=None,
        output_scale=None,
        output_block_scale=None,
    ):
        if attn_metadata is None:
            return output
        n = attn_metadata.num_actual_tokens
        length = int(attn_metadata.seq_lens[0])
        page_size = kv_cache.shape[2]
        storage = kv_cache.view(-1, self.num_kv_heads, 2, self.head_size)
        if n == length:
            k, v = key[:n], value[:n]
        else:
            pos = torch.arange(length)
            slots = (
                attn_metadata.block_table[0, pos // page_size].long() * page_size
                + pos % page_size
            )
            cached = storage.index_select(0, slots)
            k, v = cached[:, :, 0], cached[:, :, 1]
        repeat = self.num_heads // self.num_kv_heads
        q = query[:n].transpose(0, 1)
        mode = os.getenv("FL_QWEN4_GROUPED_QK", "tiles_bf")
        if mode not in {"0", "1", "tiles", "tiles_bf"}:
            raise ValueError(f"Unsupported Qwen4 attention mode {mode!r}")
        grouped = mode == "1"
        exact_values = os.getenv("FL_QWEN4_TRITON_VALUE", "1") == "1"
        if mode.startswith("tiles") and n > 1:
            # Causal attention has no contribution above the diagonal.
            # Tile by query so BF16 GEMMs skip keys masked for the entire tile.
            k = k.transpose(0, 1).repeat_interleave(repeat, dim=0)
            expanded_v = (
                None
                if exact_values
                else v.transpose(0, 1).repeat_interleave(repeat, dim=0)
            )
            for start in range(0, n, 64):
                end = min(n, start + 64)
                keys = length - n + end
                scores = (
                    torch.bmm(q[:, start:end], k[:, :keys].transpose(1, 2)) * self.scale
                )
                blocked = torch.ones((end - start, keys), dtype=torch.bool).triu(
                    length - n + start + 1
                )
                scores.masked_fill_(blocked, torch.finfo(scores.dtype).min)
                probs = scores.float().softmax(-1).to(query.dtype)
                y = (
                    value_product(probs, v[:keys])
                    if exact_values
                    else torch.bmm(probs, expanded_v[:, :keys])
                ).transpose(0, 1)
                output[start:end].copy_(y.reshape_as(output[start:end]))
            return output
        if n == 1 and mode == "tiles_bf":
            q = q.reshape(self.num_kv_heads, repeat, self.head_size)
            s = torch.bmm(q, k.permute(1, 2, 0)) * self.scale
            prob = s.float().softmax(-1).to(query.dtype)
            y = (
                value_product(prob.view(self.num_heads, 1, length), v)
                if exact_values
                else torch.bmm(prob, v.transpose(0, 1))
            ).reshape(1, self.num_heads, self.head_size)
            output[:1].copy_(y.reshape_as(output[:1]))
            return output
        if grouped:
            # Keep one copy of each KV head. Keep both BF16 rounding boundaries.
            q = q.reshape(self.num_kv_heads, repeat * n, self.head_size).float()
            k = k.transpose(0, 1).float()
            scores = (
                torch.bmm(q, k.transpose(1, 2))
                .to(query.dtype)
                .view(self.num_heads, n, length)
                * self.scale
            )
        else:
            k = k.transpose(0, 1).repeat_interleave(repeat, dim=0)
            scores = torch.bmm(q, k.transpose(1, 2)) * self.scale
        if n > 1:
            blocked = torch.ones((n, length), dtype=torch.bool).triu(length - n + 1)
            scores.masked_fill_(blocked, torch.finfo(scores.dtype).min)
        probs = scores.float().softmax(-1).to(query.dtype)
        if grouped:
            probs = probs.view(self.num_kv_heads, repeat * n, length).float()
            y = (
                torch.bmm(probs, v.transpose(0, 1).float())
                .to(query.dtype)
                .view(self.num_heads, n, self.head_size)
            )
        else:
            v = v.transpose(0, 1).repeat_interleave(repeat, dim=0)
            y = torch.bmm(probs, v)
        output[:n].copy_(y.transpose(0, 1).reshape_as(output[:n]))
        return output


class Qwen4BF16AttentionBackend(CPUAttentionBackend):
    @staticmethod
    def get_impl_cls():
        return Qwen4BF16AttentionImpl


class Block(nn.Module):
    def __init__(self, i, kind, vc):
        super().__init__()
        self.i = i
        self.kind = kind
        self.proj = nn.ModuleDict()
        if kind in ("full_attention", "indexed_attention"):
            self.paged = Attention(
                16,
                256,
                256**-0.5,
                num_kv_heads=2,
                cache_config=vc.cache_config,
                prefix=f"model.layers.{i}.self_attn.attn",
                attn_backend=Qwen4BF16AttentionBackend
                if os.getenv("FL_QWEN4_BF16_ATTN", "1") == "1"
                else None,
            )

    def load(self, c):
        local = f"layers.{self.i}."
        prefix = "model.language_model." + local
        self.w = {
            k[len(prefix) :]: c.get(k)
            for k in c.idx
            if k.startswith(prefix)
            and not k.endswith((".qweight", ".qzeros", ".scales", ".g_idx"))
        }
        if os.environ.get("FL_QWEN4_JOIN_HC", "1") == "1":
            for hc_prefix in ("attn_hyper_connection.", "mlp_hyper_connection."):
                self.w[hc_prefix + "down_inject"] = torch.cat(
                    (
                        self.w.pop(hc_prefix + "input_mix_weight_down.weight"),
                        self.w.pop(hc_prefix + "block_inject_weight.weight"),
                    )
                )
        names = ["mlp.shared_expert." + p + "_proj" for p in ("gate", "up", "down")]
        if self.kind in ("full_attention", "indexed_attention"):
            names += [
                "self_attn." + p
                for p in (
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "indexer.index_qk_proj",
                )
            ]
        else:
            names += [
                "linear_attn." + p
                for p in (
                    "in_proj_qkv",
                    "in_proj_z",
                    "in_proj_b",
                    "in_proj_a",
                    "out_proj",
                )
            ]
        self.joined = os.environ.get("FL_QWEN4_JOINED", "1") == "1"
        if self.joined:
            sets = {
                "gate_up": ["mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"]
            }
            if self.kind in ("full_attention", "indexed_attention"):
                sets["qkv"] = [
                    "self_attn.q_proj",
                    "self_attn.k_proj",
                    "self_attn.v_proj",
                ]
            else:
                sets["qkvz"] = ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z"]
                sets["ab"] = ["linear_attn.in_proj_a", "linear_attn.in_proj_b"]
            for dest, parts in sets.items():
                keys = {quant.source_smooth(local + n) for n in parts}
                assert len(keys) == 1
                self.proj[dest] = quant.JoinedProjection(
                    c,
                    [prefix + n for n in parts],
                    keys.pop(),
                    4 if dest == "gate_up" else 8,
                )
                for name in parts:
                    names.remove(name)
        for name in names:
            self.proj[name.replace(".", "_")] = quant.Linear(
                c,
                prefix + name,
                quant.source_smooth(local + name),
                4 if "shared_expert" in name else 8,
            )
        self.slot = torch.zeros(1, dtype=torch.int32)
        if "linear_attn.A_log" in self.w:
            if USE_CONV_TABLE:
                self.decode_conv_w = self.w["linear_attn.conv1d.weight"][
                    :, 0
                ].T.contiguous()
            self.negative_decay = -self.w["linear_attn.A_log"].float().exp()
            self.single_cu_seqlens = torch.tensor([0, 1], dtype=torch.int32)
        self.experts = quant.Experts(c, self.i, c.config["num_experts"])
        shared_down = self.proj["mlp_shared_expert_down_proj"]
        self.shared_matches_routed = (
            self.joined
            and self.proj["gate_up"].widths == [self.experts.mid, self.experts.mid]
            and shared_down.n == self.experts.h
            and shared_down.scale.numel() == self.experts.mid
        )

    def mix(self, x, prefix):
        return mix(x, self.w, prefix)

    def forward(self, x, ids, cs, sn, reset):
        if reset:
            self.convstate = None
            self.ple_state = None
            self.token_history = None
            self.state = None
        if "ple.key_proj.weight" in self.w:
            x = x + self.ple(x, ids)
        z, inject = self.mix(x, "attn_hyper_connection.")
        y = (
            self.attention(z, cs, sn)
            if self.kind in ("full_attention", "indexed_attention")
            else self.gdn(z)
        )
        x = add_branch(x, y, inject)
        z, inject = self.mix(x, "mlp_hyper_connection.")
        prob = F.linear(z, self.w["mlp.gate.weight"]).float().softmax(-1)
        gates, experts = prob.topk(8, -1)
        gates = (gates / gates.sum(-1, keepdim=True)).bfloat16()
        if (
            SHARED_EXPERT
            and self.shared_matches_routed
            and len(z) == 1
            and self.experts.batch_experts
        ):
            gu, sd = self.proj["gate_up"], self.proj["mlp_shared_expert_down_proj"]
            down, weights = self.experts.selected_outputs(z, experts, gates, (gu, sd))
            sg = F.linear(z, self.w["mlp.shared_expert_gate.weight"]).sigmoid()
            return finish_experts(x, down[:-1], weights, down[-1:], sg, inject)
        g, u = (
            self.proj["gate_up"](z)
            if self.joined
            else (
                self.proj["mlp_shared_expert_gate_proj"](z),
                self.proj["mlp_shared_expert_up_proj"](z),
            )
        )
        shared = self.proj["mlp_shared_expert_down_proj"](F.silu(g) * u)
        if FUSE_FINISH and len(z) == 1 and self.experts.batch_experts:
            shared_gate = F.linear(z, self.w["mlp.shared_expert_gate.weight"]).sigmoid()
            down, weights = self.experts.selected_outputs(z, experts, gates)
            return finish_experts(x, down, weights, shared, shared_gate, inject)
        y = (
            self.experts(z, experts, gates)
            + shared * F.linear(z, self.w["mlp.shared_expert_gate.weight"]).sigmoid()
        )
        return add_branch(x, y, inject)

    def gdn(self, x):
        proj = self.proj
        if self.joined:
            mixed, z = proj["qkvz"](x)
            a, b = proj["ab"](x)
        else:
            mixed = proj["linear_attn_in_proj_qkv"](x)
            z = proj["linear_attn_in_proj_z"](x)
            a, b = proj["linear_attn_in_proj_a"](x), proj["linear_attn_in_proj_b"](x)
        z = z.reshape(-1, 32, 128)
        if (
            TUNED
            and os.getenv("FL_QWEN4_FUSED_GDN", "0") == "1"
            and len(x) == 1
            and self.state is not None
        ):
            norm_gate = z.contiguous()
            a, b = a.contiguous(), b.contiguous()
            output = torch.empty_like(norm_gate)
            kernel.gdn_packed_decode_norm(
                mixed.contiguous(),
                a,
                b,
                self.w["linear_attn.A_log"].float(),
                self.w["linear_attn.dt_bias"],
                self.convstate.T.unsqueeze(0),
                self.w["linear_attn.conv1d.weight"][:, 0],
                None,
                self.state,
                self.slot,
                norm_gate,
                self.w["linear_attn.norm.weight"],
                1e-6,
                True,
                output,
                True,
            )
            return proj["linear_attn_out_proj"](output.reshape(1, -1))
        if (
            USE_CONV_TABLE
            and len(x) == 1
            and self.convstate is not None
            and self.decode_conv_w.shape[0] == 4
        ):
            qkv = table_conv_step(mixed, self.decode_conv_w, self.convstate)
        else:
            qkv, self.convstate = conv(
                mixed, self.w["linear_attn.conv1d.weight"][:, 0], self.convstate
            )
        q, k, v = qkv.split([2048, 2048, 4096], -1)
        b = b.sigmoid()
        g = self.negative_decay * F.softplus(a.float() + self.w["linear_attn.dt_bias"])
        if self.state is None:
            self.state = torch.zeros((1, 32, 128, 128), dtype=torch.float32)
        qs = lambda t: t.reshape(1, len(x), -1, 128).contiguous()
        y = kernel.gdn_prefill(
            qs(q),
            qs(k),
            qs(v),
            g[None].contiguous(),
            b[None].contiguous(),
            self.state,
            self.single_cu_seqlens
            if len(x) == 1
            else torch.tensor([0, len(x)], dtype=torch.int32),
            True,
        ).reshape(-1, 32, 128)
        if FUSE_GDN_POST and len(x) == 1:
            y = gate_norm(y, z, self.w["linear_attn.norm.weight"]).reshape(1, -1)
            return proj["linear_attn_out_proj"](y)
        y = y.float()
        y = (
            y * (y.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
        ).bfloat16() * self.w["linear_attn.norm.weight"]
        y = (y * z.float().sigmoid()).bfloat16().reshape(-1, 4096)
        return proj["linear_attn_out_proj"](y)

    def attention(self, x, cs, sn):
        q, k, v = (
            self.proj["qkv"](x)
            if self.joined
            else (
                self.proj["self_attn_q_proj"](x),
                self.proj["self_attn_k_proj"](x),
                self.proj["self_attn_v_proj"](x),
            )
        )
        q, gate = q.reshape(-1, 16, 512).chunk(2, -1)
        k = k.reshape(-1, 2, 256)
        v = v.contiguous()
        q = rotary(group_norm(q, self.w["self_attn.q_norm.weight"], 256), cs, sn)
        k = rotary(group_norm(k, self.w["self_attn.k_norm.weight"], 256), cs, sn)
        # Within the checkpoint's indexer budget every causal key is retained.
        y = self.paged(q.flatten(1), k.flatten(1), v)
        return self.proj["self_attn_o_proj"](y * gate.reshape(-1, 4096).sigmoid())

    def ple(self, x, ids):
        w = self.w
        eos = self.eos
        prev = (
            self.token_history
            if self.token_history is not None
            else ids.new_full((2,), eos)
        )
        seq = torch.cat((prev, ids.long()))
        self.token_history = seq[-2:].clone()
        one = seq[1:-1]
        two = torch.where(one == eos, eos, seq[:-2])
        mul = w["ple.ple_embedding.layer_multipliers"]
        sizes = w["ple.ple_embedding.ngram_heads_vocab_sizes"].reshape(2, 8)
        offsets = w["ple.ple_embedding.ngram_heads_offsets"].reshape(2, 8)
        h = (ids.long() * mul[0]) ^ (one * mul[1])
        codes = torch.stack((h, h ^ (two * mul[2])), 1)
        idx = codes[:, :, None] % sizes + offsets
        emb = F.embedding(idx, w["ple.ple_embedding.ngram_embedding.weight"]).flatten(1)
        key = group_norm(
            F.linear(emb, w["ple.key_proj.weight"]), w["ple.norm_key.weight"]
        ).reshape(-1, 4, 2048)
        query = group_norm(x, w["ple.norm_query.weight"]).reshape(-1, 4, 2048)
        gate = (query * key).sum(-1, keepdim=True) / math.sqrt(2048)
        gate = (gate.sign() * gate.abs().clamp_min(1e-6).sqrt()).sigmoid()
        val = (gate * F.linear(emb, w["ple.value_proj.weight"])[:, None, :]).flatten(1)
        y, self.ple_state = conv(
            group_norm(val, w["ple.norm_conv.weight"]),
            w["ple.conv1d.weight"][:, 0],
            self.ple_state,
            3,
        )
        return val + y


def mix(x, w, p):
    project = ordered_bf16_linear if len(x) == 512 and USE_ORDERED_PREFILL else F.linear
    norm = group_norm(x, w[p + "hc_norm.weight"])
    joined = w.get(p + "down_inject")
    if joined is not None:
        all_proj = project(norm, joined)
        if USE_TABLES and (len(x) == 1 or (len(x) == 512 and USE_PREFILL_TABLES)):
            low, gain = low_gain(all_proj)
            logits = project(low, w[p + "input_mix_weight_up.weight"])
            return table_mix(logits, norm), gain
        low, inject = all_proj[:, :-4], all_proj[:, -4:]
        low = F.silu(low / 4)
    else:
        low = F.silu(project(norm, w[p + "input_mix_weight_down.weight"]) / 4)
    logits = project(low, w[p + "input_mix_weight_up.weight"])
    if FUSE_HC and len(x) == 1:
        mixed = mix_branches(logits, norm)
    else:
        mixed = (logits.sigmoid() * norm).reshape(-1, 4, 2048).mean(1)
    if joined is not None:
        return mixed, 2 * (inject / 4).sigmoid()
    inject = w.get(p + "block_inject_weight.weight")
    return (
        mixed if inject is None else (mixed, 2 * (F.linear(norm, inject) / 4).sigmoid())
    )


class Qwen4ArmForCausalLM(nn.Module):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        vc = vllm_config
        self.source = quant.Source(vc.model_config.model)
        cfg = self.source.config
        if (
            vc.scheduler_config.max_num_seqs != 1
            or vc.cache_config.enable_prefix_caching
            or vc.model_config.max_model_len > cfg["indexer_budget"]
            or vc.parallel_config.world_size != 1
            or not vc.model_config.enforce_eager
            or vc.speculative_config is not None
        ):
            raise ValueError(
                "Qwen4 Arm requires eager single-sequence TP1, prefix caching off and context within QSA budget"
            )
        assert (
            cfg["hidden_size"] == 2048
            and cfg["num_experts_per_tok"] == 8
            and cfg["norm_topk_prob"]
        )
        torch.ops.load_library(os.environ["FLAGGEMS_ARM_NATIVE_LIBRARY"])
        self.layers = nn.ModuleList(
            [Block(i, k, vc) for i, k in enumerate(cfg["layer_types"])]
        )
        self.next_pos = None
        self.inv = 1 / (
            cfg["rope_parameters"]["rope_theta"]
            ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64)
        )
        self.end = cfg["eos_token_id"]

    def load_weights(self, weights):
        raise ValueError(
            "Use --load-format fl_qwen4_local for the indexed W4A8 + Smooth checkpoint"
        )

    def load_packed_weights(self):
        c = self.source
        for l in self.layers:
            l.eos = self.end
            l.load(c)
        head = "model.language_model.hyper_connection_mixer."
        self.mix_w = {k[len(head) :]: c.get(k) for k in c.idx if k.startswith(head)}
        self.emb = c.get("model.language_model.embed_tokens.weight")
        self.head = c.get("lm_head.weight")
        assert len(c.quantized) == sum(k.endswith(".qweight") for k in c.idx)
        assert c.bound == set(c.smooth)
        print(
            "FLAGOS native model:",
            len(c.quantized),
            "W4/W8 projections,",
            len(c.smooth),
            "Smooth vectors, 10 paged attention layers",
            flush=True,
        )
        self.source = None

    def embed_input_ids(self, input_ids):
        return F.embedding(input_ids, self.emb)

    def forward(
        self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None
    ):
        n = len(input_ids)
        start = int(positions.flatten()[0])
        reset = start == 0
        if not reset and self.next_pos != start:
            raise RuntimeError(
                f"Non-contiguous recurrent state: expected {self.next_pos}, got {start}"
            )
        freq = positions.flatten().float()[:, None] * self.inv
        cs = freq.cos().repeat(1, 2).bfloat16()[:, None, :]
        sn = freq.sin().repeat(1, 2).bfloat16()[:, None, :]
        x = self.embed_input_ids(input_ids).repeat(1, 4)
        for l in self.layers:
            x = l(x, input_ids, cs, sn, reset)
        self.next_pos = start + n
        return mix(x, self.mix_w, "")

    def compute_logits(self, hidden_states):
        return F.linear(hidden_states, self.head).float()
