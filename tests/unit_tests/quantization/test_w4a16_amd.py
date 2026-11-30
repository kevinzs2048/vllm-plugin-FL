# Copyright (c) 2026 BAAI. All rights reserved.
"""AMD W4A16 pieces: MoE prefill tile rule and the opaque linear op used
under torch.compile (vllm_fl_w4a16::linear)."""

import pytest
import torch

from vllm_fl.dispatch.backends.vendor.amd.c_ops_bridge import moe_w4a16_tiled_cfg

OLD = {"BLOCK_N": 64, "BLOCK_K": 64, "num_warps": 4, "num_stages": 1, "FAST_DEQ": True}
NEW = {"BLOCK_N": 128, "BLOCK_K": 32, "num_warps": 4, "num_stages": 2, "FAST_DEQ": True}


@pytest.mark.parametrize(
    ("M", "K", "group", "wide", "mode", "want"),
    [
        (16000, 2048, 128, True, "auto", NEW),   # long prefill up-proj
        (1000, 2048, 128, True, "auto", OLD),    # short up-proj: half-empty M tiles
        (8000, 512, 128, True, "auto", NEW),     # down-proj (K=512)
        (16000, 2048, 32, True, "auto", OLD),    # g32 (Qwen3.6) keeps old tile
        (16000, 2048, 128, False, "auto", OLD),  # narrow GPU (gfx1150)
        (1000, 2048, 32, False, "new", NEW),     # forced
        (16000, 512, 128, True, "old", OLD),     # forced
    ],
)
def test_moe_w4a16_tiled_cfg(M, K, group, wide, mode, want):
    assert moe_w4a16_tiled_cfg(M, K, group, wide, mode) == want


def test_moe_w4a16_tiled_cfg_old_block_k_for_odd_k():
    assert moe_w4a16_tiled_cfg(100, 96, 32, False)["BLOCK_K"] == 32


needs_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or not getattr(torch.version, "hip", None),
    reason="needs a ROCm GPU with FlagGems",
)


@needs_gpu
@pytest.mark.parametrize("M", [1, 7, 300])
def test_w4a16_linear_op_matches_kernel_and_compiles(M):
    pytest.importorskip("flag_gems")
    from flag_gems.fused.w4a16_gemm import w4a16_gemm

    import vllm_fl.dispatch.backends.vendor.amd.w4a16_linear  # noqa: F401  (defines the op)

    torch.manual_seed(0)
    N, K, G = 256, 512, 128
    x = (torch.randn(M, K, device="cuda") * 0.1).to(torch.bfloat16)
    w_q = torch.randint(-2**31, 2**31 - 1, (N, K // 8), dtype=torch.int32, device="cuda")
    w_s = (torch.rand(N, K // G, device="cuda") * 1e-2).to(torch.bfloat16)
    bias = torch.randn(N, device="cuda").to(torch.bfloat16)

    ref = w4a16_gemm(x, w_q, w_s, G, bias)
    eager = torch.ops.vllm_fl_w4a16.linear(x, w_q, w_s, G, bias)
    assert torch.equal(ref, eager)

    fn = torch.compile(lambda a: torch.ops.vllm_fl_w4a16.linear(a, w_q, w_s, G, None),
                       backend="eager", fullgraph=True)
    assert torch.equal(fn(x), w4a16_gemm(x, w_q, w_s, G, None))


@needs_gpu
@pytest.mark.parametrize("M", [1, 4, 300])
def test_w8a16_linear_op_matches_kernel_and_compiles(M):
    pytest.importorskip("flag_gems")
    from flag_gems.fused.w8a16_gemm import unpack_uint8b128, w8a16_gemm

    import vllm_fl.dispatch.backends.vendor.amd.w4a16_linear  # noqa: F401  (defines the op)

    torch.manual_seed(0)
    N, K, G = 256, 512, 128
    x = (torch.randn(M, K, device="cuda") * 0.1).to(torch.bfloat16)
    stored = torch.randint(0, 256, (N, K), dtype=torch.int32, device="cuda")  # +128 bias
    shifts = torch.arange(4, device="cuda", dtype=torch.int32) * 8
    packed = (stored.view(N, K // 4, 4) << shifts).sum(-1, dtype=torch.int32)
    w = unpack_uint8b128(packed)
    assert torch.equal(w.int(), stored - 128)
    w_s = (torch.rand(N, K // G, device="cuda") * 1e-2).to(torch.bfloat16)
    bias = torch.randn(N, device="cuda").to(torch.bfloat16)

    ref = w8a16_gemm(x, w, w_s, G, bias)
    assert torch.equal(torch.ops.vllm_fl_w8a16.linear(x, w, w_s, G, bias), ref)
    fn = torch.compile(lambda a: torch.ops.vllm_fl_w8a16.linear(a, w, w_s, G, None),
                       backend="eager", fullgraph=True)
    assert torch.equal(fn(x), w8a16_gemm(x, w, w_s, G, None))
