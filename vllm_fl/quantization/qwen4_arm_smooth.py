import ctypes
from functools import lru_cache
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from flag_gems.runtime.backend._arm.ops.smooth_a8 import smooth_rows
from flag_gems.runtime.backend._arm.tle_raw.routed_smooth_g32 import (
    expert_panels,
    grouped_gemm,
    reduce_grouped,
    expert_pair,
    selected_gemv,
    weighted_experts,
)

TUNED = os.getenv("FL_QWEN4_TUNED", "1") == "1"
SHORT_WORKERS = int(os.getenv("FL_QWEN4_EXPERT_THREADS", "4"))
g32 = torch.ops.flag_gems_arm_g32
w8 = torch.ops.flag_gems_arm_w8a8
stats = Counter()
used = set()
FUSE_ACT = os.getenv("FL_QWEN4_FUSE_ACT", "1") == "1"


@lru_cache(maxsize=1)
def _export_native_symbols(path):
    return ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)


class Source:
    def __init__(self, model_dir):
        MODEL = Path(model_dir)
        self.idx = json.loads((MODEL / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        self.files = {
            f: safe_open(MODEL / f, framework="pt") for f in set(self.idx.values())
        }
        config = json.loads((MODEL / "config.json").read_text())
        self.config = config["text_config"]
        desc = config["flagos_input_smoothing"]
        file = MODEL / desc["file"]
        assert hashlib.sha256(file.read_bytes()).hexdigest() == desc["sha256"]
        assert desc["operation"] == "bf16_after_fp32_input_division_before_dynamic_int8"
        self.smooth = load_file(file)
        declared = {
            s["key"]: s for mod in desc["modules"].values() for s in mod.values()
        }
        assert declared.keys() == self.smooth.keys()
        for k, t in self.smooth.items():
            assert (
                t.dtype == torch.float32
                and t.shape == (declared[k]["input_features"],)
                and t.isfinite().all()
                and (t > 0).all()
            ), k
        for scale in self.smooth.values():
            scale._flagos_unit = FUSE_ACT and bool(torch.all(scale == 1))
        self.quantized = set()
        self.bound = set()

    def get(self, k):
        return self.files[self.idx[k]].get_tensor(k)

    def unpack(self, base, bits):
        w = self.get(base + ".qweight").numpy()
        sc = self.get(base + ".scales").T.contiguous()
        k = w.shape[0] * (32 // bits)
        n = w.shape[1]
        group = 32 if bits == 4 else k
        assert sc.dtype == torch.bfloat16 and sc.shape == (n, k // group)
        assert np.all(
            self.get(base + ".qzeros").numpy()
            == (0x77777777 if bits == 4 else 0x7F7F7F7F)
        )
        assert np.array_equal(
            self.get(base + ".g_idx").numpy(), np.arange(k, dtype="i4") // group
        )
        # GPTQ packs consecutive input channels in each word; KAI wants [N,K].
        words = np.ascontiguousarray(w.T)
        byte = words.view("u1")
        signed = np.empty((n, k + 32), dtype="i1")
        if bits == 4:
            signed[:, :k:2] = (byte & 15) - 8
            signed[:, 1:k:2] = (byte >> 4) - 8
        else:
            signed[:, :k] = byte - 128
        signed[:, k:] = 0
        if bits == 4:
            sc = F.pad(sc, (0, 1), value=1.0)
        self.quantized.add(base)
        return torch.from_numpy(signed), sc


def prepare_input(x, scale, key):
    # The exporter specifies an FP32 divide followed by exactly one BF16 rounding.
    used.add(key)
    if os.getenv("FL_QWEN4_SMOOTH_KERNEL", "1") == "1":
        return smooth_rows(x, scale, unit=getattr(scale, "_flagos_unit", False))
    x = (x.float() / scale).bfloat16().float()
    step = x.abs().amax(-1, keepdim=True) / 127
    q = (x / torch.where(step > 0, step, 1.0)).round().clamp_(-127, 127)
    # Neutral padding makes KAI's dynamic pack an identity on the signed A8 codes.
    # Every padded weight is zero, so these lanes do not enter the dot product.
    padded = F.pad(q, (0, 32))
    padded[..., -2] = -128
    padded[..., -1] = 127
    return padded, step


def execute(x, step, rhs, n, bits):
    stats["w4a8" if bits == 4 else "w8a8"] += 1
    if bits == 4:
        y = g32.linear(
            x, rhs, n, 0, (SHORT_WORKERS if TUNED else 1) if x.shape[0] < 32 else 8, 0
        )
    else:
        y = w8.linear(x, rhs, n, True, 16, 128)
    return (y * step).bfloat16()


def pack(w, s, bits):
    return g32.pack(w, s, 0) if bits == 4 else w8.pack(w, s.flatten().float(), True)


class Linear(nn.Module):
    def __init__(self, c, base, key, bits):
        super().__init__()
        self.key = key
        self.scale = c.smooth[key]
        c.bound.add(key)
        w, s = c.unpack(base, bits)
        self.n = w.shape[0]
        self.bits = bits
        self.rhs = pack(w, s, bits)

    def forward(self, x):
        z, step = prepare_input(x.reshape(-1, x.shape[-1]), self.scale, self.key)
        return execute(z, step, self.rhs, self.n, self.bits).reshape(
            *x.shape[:-1], self.n
        )


class JoinedProjection(nn.Module):
    """Concatenate output rows only when the inputs share one calibrated scale."""

    def __init__(self, c, bases, key, bits):
        super().__init__()
        self.key = key
        self.scale = c.smooth[key]
        c.bound.add(key)
        matrices = [c.unpack(base, bits) for base in bases]
        self.widths = [w.shape[0] for w, _ in matrices]
        self.bits = bits
        self.n = sum(self.widths)
        self.rhs = pack(
            torch.cat([w for w, _ in matrices]),
            torch.cat([s for _, s in matrices]),
            bits,
        )

    def forward(self, x):
        z, step = prepare_input(x, self.scale, self.key)
        return execute(z, step, self.rhs, self.n, self.bits).split(self.widths, -1)


class Experts(nn.Module):
    def __init__(self, c, layer, count):
        super().__init__()
        prefix = f"layers.{layer}.mlp.experts"
        self.keys = (prefix + ".w13", prefix + ".w2")
        self.scales = [c.smooth[k] for k in self.keys]
        c.bound.update(self.keys)
        self.rhs = []
        for e in range(count):
            pr = "model.language_model." + prefix + f".{e}."
            a, sa = c.unpack(pr + "gate_proj", 4)
            b, sb = c.unpack(pr + "up_proj", 4)
            d, sd = c.unpack(pr + "down_proj", 4)
            self.rhs.append(
                (pack(torch.cat((a, b)), torch.cat((sa, sb)), 4), pack(d, sd, 4))
            )
        self.batch_experts = os.getenv("FL_QWEN4_ROUTED_KERNEL", "1") == "1"
        if self.batch_experts:
            self.native_lib = _export_native_symbols(
                os.environ["FLAGGEMS_ARM_NATIVE_LIBRARY"]
            )
            self.tables = [
                torch.tensor(
                    [pair[i].data_ptr() for pair in self.rhs], dtype=torch.int64
                )
                for i in range(2)
            ]
        self.h = d.shape[0]
        self.mid = a.shape[0]

    def selected_outputs(self, x, ids, gates, shared_projections=None):
        used.update(self.keys)
        idx, order = ids[0].sort()
        gates = gates[0, order]
        lhs, step = smooth_rows(
            x, self.scales[0], True, unit=self.scales[0]._flagos_unit
        )
        if (
            shared_projections is not None
            or os.getenv("FL_QWEN4_EXPERT_PAIR", "1") == "1"
        ):
            shared = None
            if shared_projections is not None:
                gu, sd = shared_projections
                used.update((gu.key, sd.key))
                if self.scales[0]._flagos_unit and gu.scale._flagos_unit:
                    extra_lhs, extra_step = lhs, step
                else:
                    extra_lhs, extra_step = smooth_rows(
                        x, gu.scale, True, unit=gu.scale._flagos_unit
                    )
                shared = (
                    extra_lhs,
                    extra_step,
                    gu.rhs,
                    sd.rhs,
                    sd.scale,
                    sd.scale._flagos_unit,
                )
                stats["shared_w4a8"] += 2
            down = expert_pair(
                lhs,
                step,
                self.tables,
                idx,
                self.scales[1],
                self.h,
                self.mid,
                self.scales[1]._flagos_unit,
                shared,
            )
            stats["selected_w4a8"] += 2
            return down, gates
        gu = selected_gemv(lhs, self.tables[0], idx, step, self.mid * 2)
        if FUSE_ACT:
            lhs, step = smooth_rows(
                gu, self.scales[1], True, unit=self.scales[1]._flagos_unit, gate_up=True
            )
        else:
            g, u = gu.chunk(2, -1)
            lhs, step = smooth_rows(F.silu(g) * u, self.scales[1], True)
        down = selected_gemv(lhs, self.tables[1], idx, step, self.h)
        stats["selected_w4a8"] += 2
        return down, gates

    def forward(self, x, ids, gates):
        if x.shape[0] == 1 and self.batch_experts:
            return weighted_experts(*self.selected_outputs(x, ids, gates))
        z, step = prepare_input(x, self.scales[0], self.keys[0])
        out = torch.zeros_like(x)
        if x.shape[0] == 1:
            # Visit experts in model order, preserving the reference BF16 additions.
            order = ids[0].argsort()
            selected = [self.rhs[e] for e in ids[0, order].tolist()]
            gate_up = torch.cat(
                [execute(z, step, a, self.mid * 2, 4) for a, _ in selected]
            )
            gate, up = gate_up.chunk(2, -1)
            inter, scales = prepare_input(
                F.silu(gate) * up, self.scales[1], self.keys[1]
            )
            weights = gates[0, order]
            for i, (_, d) in enumerate(selected):
                value = execute(inter[i : i + 1], scales[i : i + 1], d, self.h, 4)
                out.add_(value * weights[i])
            return out
        order = ids.flatten().argsort(stable=True)
        counts = ids.flatten().bincount(minlength=len(self.rhs)).tolist()
        if TUNED:
            # Gather once in expert order, then smooth/quantize all down inputs together.
            rows = order // ids.shape[-1]
            gathered = z.index_select(0, rows)
            steps = step.index_select(0, rows)
            if self.batch_experts and os.getenv("FL_QWEN4_GROUPED_PP", "1") == "1":
                jobs = expert_panels(counts)
                gu = grouped_gemm(gathered, steps, self.tables[0], jobs, self.mid * 2)
                g, u = gu.chunk(2, -1)
                inter, ds = prepare_input(F.silu(g) * u, self.scales[1], self.keys[1])
                down = grouped_gemm(inter, ds, self.tables[1], jobs, self.h)
                # Invert the dispatch permutation, then visit in ascending expert ID.
                slots = ids.argsort(dim=1)
                positions = order.argsort().reshape_as(ids).gather(1, slots)
                stats["grouped_w4a8"] += 2
                return reduce_grouped(down, gates.gather(1, slots), positions)
            selected = [(self.rhs[e], c) for e, c in enumerate(counts) if c]
            offset = 0
            join = []
            for (a, _), c in selected:
                join.append(
                    execute(
                        gathered[offset : offset + c],
                        steps[offset : offset + c],
                        a,
                        self.mid * 2,
                        4,
                    )
                )
                offset += c
            g, u = torch.cat(join).chunk(2, -1)
            inter, ds = prepare_input(F.silu(g) * u, self.scales[1], self.keys[1])
            offset = 0
            chunk = []
            for (_, d), c in selected:
                chunk.append(
                    execute(
                        inter[offset : offset + c],
                        ds[offset : offset + c],
                        d,
                        self.h,
                        4,
                    )
                )
                offset += c
            # Round the BF16 accumulator after each expert, as the baseline does.
            weights = gates.flatten()[order, None]
            offset = 0
            for result in chunk:
                end = offset + len(result)
                out.index_add_(0, rows[offset:end], result * weights[offset:end])
                offset = end
            return out
        offset = 0
        for e, count in enumerate(counts):
            if not count:
                continue
            pos = order[offset : offset + count]
            offset += count
            rows = pos // ids.shape[-1]
            a, d = self.rhs[e]
            g, u = execute(z[rows], step[rows], a, self.mid * 2, 4).chunk(2, -1)
            inter, s = prepare_input(F.silu(g) * u, self.scales[1], self.keys[1])
            out.index_add_(
                0, rows, execute(inter, s, d, self.h, 4) * gates.flatten()[pos, None]
            )
        return out


def source_smooth(name):
    prefix, proj = name.rsplit(".", 1)
    if ".shared_expert." in name and proj in ("gate_proj", "up_proj"):
        proj = "gate_up_proj"
    elif ".linear_attn." in name:
        proj = {
            "in_proj_a": "in_proj_ba",
            "in_proj_b": "in_proj_ba",
            "in_proj_qkv": "in_proj_qkvz",
            "in_proj_z": "in_proj_qkvz",
        }.get(proj, proj)
    elif ".self_attn." in name:
        if prefix.endswith(".indexer") and proj == "index_qk_proj":
            prefix = prefix.removesuffix(".indexer")
            proj = "qkv_proj"
        elif proj in ("q_proj", "k_proj", "v_proj"):
            proj = "qkv_proj"
    return prefix + "." + proj + ".linear"
