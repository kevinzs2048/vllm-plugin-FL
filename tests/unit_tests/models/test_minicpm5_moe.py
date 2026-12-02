# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from vllm_fl.models.minicpm5_registration import register_minicpm5

register_minicpm5()
from vllm.transformers_utils.config import get_config
from vllm_fl.configs.minicpm5_moe import MiniCPM5MoEConfig
from vllm_fl.models.minicpm5_moe import MiniCPM5Gate, MiniCPM5MoEForCausalLM


class TestMiniCPM5LayerBackend(unittest.TestCase):
    def test_shared_switch_and_legacy_platform_profiles(self):
        import os
        from types import SimpleNamespace
        from unittest.mock import patch
        from vllm_fl.ops import minicpm5_cpu_layers as layers

        config = SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
            scheduler_config=SimpleNamespace(max_num_seqs=1),
            kv_transfer_config=None, lora_config=None, speculative_config=None,
        )
        for host, machine, legacy, ordered in (
            ("darwin", "arm64", "FL_MINICPM5_MAC_LAYER_DECODE", False),
            ("linux", "aarch64", "FL_MINICPM5_P1_LAYER_DECODE", True),
        ):
            with self.subTest(host=host), patch.object(layers.sys, "platform", host), patch.object(
                layers.platform, "machine", return_value=machine
            ), patch.dict(os.environ, {legacy: "1"}, clear=True), patch.object(
                layers, "use_flaggems_op", return_value=True
            ) as enabled:
                self.assertEqual(layers.make_layer_backend(config).keywords["ordered"], ordered)
                os.environ["FL_MINICPM5_LAYER_DECODE"] = "0"
                self.assertEqual(layers.make_layer_backend(config), "eager")
                del os.environ[legacy]
                os.environ["FL_MINICPM5_LAYER_DECODE"] = "1"
                graph = SimpleNamespace(code="", forward=object())
                self.assertIs(layers.make_layer_backend(config)(graph, []), graph.forward)
                enabled.return_value = False
                self.assertEqual(layers.make_layer_backend(config), "eager")


class TestMiniCPM5MoEConfig(unittest.TestCase):
    def test_checkpoint_defaults_and_loading_without_remote_code(self):
        """The 15B checkpoint has head_dim != hidden_size / num_attention_heads."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            data = {
                "model_type": "minicpm5_moe",
                "architectures": ["MiniCPM5MoEForCausalLM"],
                "vocab_size": 130560,
                "hidden_size": 2048,
                "intermediate_size": 8192,
                "num_hidden_layers": 28,
                "num_attention_heads": 32,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "max_position_embeddings": 524288,
                "pad_token_id": 1,
                "bos_token_id": 0,
                "num_experts_per_tok": 16,
                "n_routed_experts": 160,
                "n_shared_experts": 1,
                "moe_intermediate_size": 512,
                "first_k_dense_replace": 1,
                "routed_scaling_factor": 3.66,
                "use_gated_attention": True,
                "rope_theta": 5000000,
                "eos_token_id": [1, 130073],
                "auto_map": {"AutoConfig": "must_not_execute.Config"},
            }
            (path / "config.json").write_text(json.dumps(data))
            (path / "must_not_execute.py").write_text(
                "raise RuntimeError('remote code executed')"
            )
            config = get_config(str(path), trust_remote_code=False)
            self.assertIsInstance(config, MiniCPM5MoEConfig)
            defaults = MiniCPM5MoEConfig()
            for key, value in data.items():
                if key != "auto_map":
                    self.assertEqual(getattr(config, key), value, key)
                if key not in {"architectures", "auto_map"}:
                    self.assertEqual(getattr(defaults, key), value, key)
            self.assertEqual(config.rope_parameters["rope_theta"], 5000000)
            self.assertEqual(config.rope_parameters["rope_type"], "default")

    def test_legacy_scaled_rope_preserves_scaling(self):
        scaling = {"type": "linear", "factor": 2.0}
        config = MiniCPM5MoEConfig(rope_theta=12345, rope_scaling=scaling)
        self.assertEqual(
            config.rope_parameters,
            {
                "rope_type": "linear",
                "factor": 2.0,
                "rope_theta": 12345,
            },
        )
        self.assertEqual(scaling, {"type": "linear", "factor": 2.0})

    def test_explicit_v5_rope_wins_and_round_trips(self):
        parameters = {"rope_type": "linear", "factor": 3.0, "rope_theta": 45678}
        config = MiniCPM5MoEConfig(rope_theta=12345, rope_parameters=parameters)
        self.assertEqual(config.rope_parameters, parameters)
        with tempfile.TemporaryDirectory() as directory:
            config.save_pretrained(directory)
            reloaded = MiniCPM5MoEConfig.from_pretrained(directory)
        self.assertEqual(reloaded.rope_parameters, parameters)
        self.assertEqual(
            parameters, {"rope_type": "linear", "factor": 3.0, "rope_theta": 45678}
        )

    def test_explicit_none_fallbacks_and_forwarded_kwargs(self):
        config = MiniCPM5MoEConfig(
            hidden_size=96,
            num_attention_heads=3,
            num_key_value_heads=None,
            head_dim=None,
            num_experts_per_tok=None,
            use_cache=False,
            custom_field=7,
        )
        self.assertEqual(config.head_dim, 32)
        self.assertEqual(config.num_key_value_heads, 3)
        self.assertIsNone(config.num_experts_per_tok)
        self.assertFalse(config.use_cache)
        self.assertEqual(config.custom_field, 7)


class TestMiniCPM5Gate(unittest.TestCase):
    def test_eager_graph_keeps_live_fp32_router_parameters(self):
        generator = torch.Generator().manual_seed(271127)
        weight = nn.Parameter(torch.randn(16, 64, generator=generator).bfloat16())
        gate = MiniCPM5Gate(weight, nn.Parameter(torch.zeros(16)))
        gate.prepare_cpu_weight()
        hidden = torch.randn(1, 64, generator=generator).bfloat16()
        graph = torch.compile(gate, backend="eager", fullgraph=True, dynamic=False)
        before = graph(hidden)[0]
        torch.testing.assert_close(before, gate(hidden)[0], rtol=0, atol=0)
        with torch.no_grad():
            weight.add_(0.25)
        after = graph(hidden)[0]
        self.assertFalse(torch.equal(before, after))
        torch.testing.assert_close(after, gate(hidden)[0], rtol=0, atol=0)

    def test_cpu_preparation_preserves_parameter_results_and_checkpoint_reload(self):
        from vllm.model_executor.model_loader.weight_utils import default_weight_loader

        generator = torch.Generator().manual_seed(27160)
        weight = nn.Parameter(torch.randn(160, 2048, generator=generator).bfloat16())
        gate = MiniCPM5Gate(weight, nn.Parameter(torch.zeros(160)))
        hidden = torch.randn(4, 2048, generator=generator).bfloat16()
        expected = gate(hidden)[0]
        self.assertEqual(gate.prepare_cpu_weight(), 160 * 2048 * 2)
        self.assertIs(gate.weight, weight)
        self.assertEqual(gate.weight.dtype, torch.float32)
        torch.testing.assert_close(gate(hidden)[0], expected, rtol=0, atol=0)
        self.assertEqual(gate.prepare_cpu_weight(), 0)
        replacement = torch.randn(160, 2048, generator=generator).bfloat16()
        with torch.no_grad():
            default_weight_loader(weight, replacement)
        torch.testing.assert_close(
            gate(hidden)[0],
            torch.nn.functional.linear(hidden.float(), replacement.float()),
            rtol=0,
            atol=0,
        )

    def test_bf16_parameters_produce_fp32_logits_without_early_rounding(self):
        weight = nn.Parameter(torch.ones(1, 2, dtype=torch.bfloat16))
        correction_bias = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        gate = MiniCPM5Gate(weight, correction_bias)
        hidden = torch.tensor([[1.0, 1.0 / 256]], dtype=torch.bfloat16)

        logits, bias = gate(hidden)

        self.assertEqual(logits.dtype, torch.float32)
        self.assertIsNone(bias)
        self.assertEqual(logits.item(), 1.0 + 1.0 / 256)
        self.assertNotEqual(logits.item(), logits.to(torch.bfloat16).float().item())
        self.assertIs(gate.weight, weight)
        self.assertIs(gate.e_score_correction_bias, correction_bias)

    def test_weight_reload_updates_fp32_routing(self):
        weight = nn.Parameter(torch.ones(1, 2, dtype=torch.bfloat16))
        correction_bias = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        gate = MiniCPM5Gate(weight, correction_bias)
        with torch.no_grad():
            weight.copy_(torch.tensor([[2.0, 3.0]], dtype=torch.bfloat16))
        logits, _ = gate(torch.tensor([[1.0, 0.5]], dtype=torch.bfloat16))
        self.assertEqual(logits.dtype, torch.float32)
        self.assertEqual(logits.item(), 3.5)


class TestMiniCPM5GateBatchInvariance(unittest.TestCase):
    def test_small_quantized_verification_uses_decode_reduction(self):
        generator = torch.Generator().manual_seed(12328)
        weight = nn.Parameter(torch.randn(160, 2048, generator=generator).bfloat16())
        bias = nn.Parameter(torch.zeros(160))
        gate = MiniCPM5Gate(weight, bias, stable_max_rows=16)
        x = torch.randn(4, 2048, generator=generator).bfloat16()
        expected = torch.cat([gate(row)[0] for row in x.split(1)], 0)
        actual, _ = gate(x)
        self.assertEqual(actual.dtype, torch.float32)
        self.assertTrue(torch.equal(actual, expected))
        with torch.no_grad():
            weight.copy_(torch.randn(weight.shape, generator=generator).bfloat16())
        updated, _ = gate(x)
        self.assertFalse(torch.equal(actual, updated))
        self.assertTrue(
            torch.equal(updated, torch.cat([gate(row)[0] for row in x.split(1)], 0))
        )


class TestArmSigmoidW4A8(unittest.TestCase):
    def test_selected_top16_and_unbiased_sigmoid_weights(self):
        from types import SimpleNamespace

        from vllm.model_executor.layers.fused_moe.oracle.w4a8_int8 import (
            convert_to_w4a8_int8_moe_format,
        )
        from vllm_fl.quantization.arm_cpu_sigmoid_moe import ArmSigmoidW4A8Experts

        generator = torch.Generator().manual_seed(161325)
        experts, hidden, intermediate, top = 160, 64, 32, 16
        w13 = torch.randint(
            -8,
            8,
            (experts, 2 * intermediate, hidden),
            generator=generator,
            dtype=torch.int8,
        )
        w2 = torch.randint(
            -8,
            8,
            (experts, hidden, intermediate),
            generator=generator,
            dtype=torch.int8,
        )
        s13 = (
            torch.rand(experts, 2 * intermediate, hidden // 32, generator=generator)
            * 0.02
            + 0.005
        ).bfloat16()
        s2 = (
            torch.rand(experts, hidden, intermediate // 32, generator=generator) * 0.02
            + 0.005
        ).bfloat16()
        p13, p2, *_ = convert_to_w4a8_int8_moe_format(w13, w2, s13, s2, 32)
        from vllm_fl.ops.arm_operator_backend import flaggems_ops

        operations = flaggems_ops("w4a8_g32")
        backend = SimpleNamespace(
            _decode=operations.moe_decode,
            _prefill=operations.moe_prefill,
            quant_config=SimpleNamespace(block_shape=[1, 32]),
            moe_config=SimpleNamespace(
                experts_per_token=top,
                hidden_dim=hidden,
                intermediate_size_per_partition=intermediate,
            ),
            _activation_kind=lambda activation: 2,
        )
        bias = torch.linspace(-0.3, 0.3, experts)
        for rows in (1, 4, 128, 512):
            with self.subTest(rows=rows):
                x = torch.randn(rows, hidden, generator=generator).bfloat16()
                logits = torch.randn(rows, experts, generator=generator)
                scores = logits.sigmoid()
                # Preserve the unsorted Top-K order before FP32 normalization.
                ids = (
                    (scores + bias).topk(top, dim=-1, sorted=False).indices.contiguous()
                )
                weights = scores.gather(1, ids)
                weights = (weights / weights.sum(-1, keepdim=True)).contiguous()
                expected = torch.ops._C.dynamic_4bit_int_moe(
                    x.float(),
                    ids,
                    weights,
                    p13,
                    p2,
                    hidden,
                    intermediate,
                    2 * intermediate,
                    32,
                    False,
                    2,
                ).bfloat16()
                actual = ArmSigmoidW4A8Experts.apply(
                    backend,
                    x,
                    p13,
                    p2,
                    logits,
                    None,
                    experts,
                    None,
                    None,
                    False,
                    num_expert_group=1,
                    topk_group=1,
                    e_score_correction_bias=bias,
                    routed_scaling_factor=1.0,
                )
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)


class TestMiniCPM5CPUCacheUpdates(unittest.TestCase):
    def test_prefill_decode_and_recycled_pages_write_once_with_equal_cache(self):
        from unittest.mock import patch

        from vllm.platforms import current_platform

        if not current_platform.is_cpu():
            self.skipTest("requires the native CPU attention backend")

        from vllm import _custom_ops as ops
        from vllm.config import (
            CacheConfig,
            ModelConfig,
            VllmConfig,
            set_current_vllm_config,
        )
        from vllm.forward_context import set_forward_context
        from vllm.model_executor.layers.attention import Attention
        from vllm.v1.attention.backends.cpu_attn import (
            CPUAttentionBackend,
            CPUAttentionMetadata,
        )
        from vllm_fl.attention.cpu import enable_inline_cpu_kv_update

        tiny = {
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "vocab_size": 128,
            "max_position_embeddings": 128,
        }
        generator = torch.Generator().manual_seed(2701)
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "config.json").write_text(json.dumps(tiny))
            config = VllmConfig(
                model_config=ModelConfig(
                    model=directory,
                    dtype="bfloat16",
                    max_model_len=128,
                    generation_config="vllm",
                    skip_tokenizer_init=True,
                    enforce_eager=True,
                ),
                cache_config=CacheConfig(block_size=32),
            )
            with set_current_vllm_config(config):
                attention = Attention(
                    2,
                    64,
                    64**-0.5,
                    num_kv_heads=1,
                    cache_config=config.cache_config,
                    prefix="layers.0.attn",
                )
                cache = torch.zeros(3, 1, 32, 128, dtype=torch.bfloat16)
                original_cache, candidate_cache = cache.clone(), cache.clone()
                # Chunked prefill, single decode, second chunk, then a fresh
                # request reusing the same physical cache block.
                for start, count in ((0, 3), (3, 1), (4, 2), (0, 2)):
                    with self.subTest(start=start, count=count):
                        query = torch.randn(count, 128, generator=generator).bfloat16()
                        key = torch.randn(count, 64, generator=generator).bfloat16()
                        value = torch.randn(count, 64, generator=generator).bfloat16()
                        slots = torch.arange(
                            64 + start, 64 + start + count, dtype=torch.int64
                        )
                        query_starts = torch.tensor([0, count], dtype=torch.int32)
                        seq_lens = torch.tensor([start + count], dtype=torch.int32)
                        scheduler = ops.cpu_attn_get_scheduler_metadata(
                            num_reqs=1,
                            num_heads=2,
                            num_kv_heads=1,
                            head_dim=64,
                            seq_lens=seq_lens,
                            dtype=torch.bfloat16,
                            query_start_loc=query_starts,
                            causal=True,
                            sliding_window_size=-1,
                            isa=attention.impl.isa,
                            enable_kv_split=False,
                        )
                        metadata = CPUAttentionMetadata(
                            num_actual_tokens=count,
                            max_query_len=count,
                            query_start_loc=query_starts,
                            max_seq_len=start + count,
                            seq_lens=seq_lens,
                            block_table=torch.tensor([[2]], dtype=torch.int32),
                            slot_mapping=slots,
                            scheduler_metadata=scheduler,
                        )
                        outputs = []
                        for inline, buffer in (
                            (False, original_cache),
                            (True, candidate_cache),
                        ):
                            attention.attn_backend = CPUAttentionBackend
                            if inline:
                                self.assertTrue(enable_inline_cpu_kv_update(attention))
                            attention.kv_cache = buffer
                            with patch.object(
                                ops,
                                "cpu_attn_reshape_and_cache",
                                wraps=ops.cpu_attn_reshape_and_cache,
                            ) as write:
                                with set_forward_context(
                                    {"layers.0.attn": metadata},
                                    config,
                                    num_tokens=count,
                                    slot_mapping={"layers.0.attn": slots},
                                ), torch.inference_mode():
                                    outputs.append(attention(query, key, value))
                                self.assertEqual(write.call_count, 1 if inline else 2)
                        torch.testing.assert_close(
                            outputs[0], outputs[1], rtol=0, atol=0
                        )
                        torch.testing.assert_close(
                            original_cache, candidate_cache, rtol=0, atol=0
                        )


class TestMiniCPM5OneDNNHead(unittest.TestCase):
    def test_packed_bf16_head_preserves_single_row_logits_for_verification(self):
        from vllm import _custom_ops as ops
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod
        from vllm.model_executor.layers.logits_processor import LogitsProcessor

        if not ops._supports_onednn:
            self.skipTest("oneDNN CPU head is unavailable")
        generator = torch.Generator().manual_seed(9158)
        weight = torch.randn(1024, 64, generator=generator).bfloat16()
        handler = ops.create_onednn_mm(weight.t(), 32)
        head = nn.Module()
        # Exercise the packed path, whose original weight has been removed.
        head.weight = nn.Parameter(torch.empty(0), requires_grad=False)
        head.cpu_linear = lambda x, w, b: ops.onednn_mm(handler, x, b)
        head.quant_method = UnquantizedLinearMethod()

        class SingleRankLogits(LogitsProcessor):
            def _gather_logits(self, logits):
                return logits

        model = MiniCPM5MoEForCausalLM.__new__(MiniCPM5MoEForCausalLM)
        nn.Module.__init__(model)
        model.lm_head = head
        model.logits_processor = SingleRankLogits(1024)
        model._stable_lm_head_rows = 16
        x = torch.randn(4, 64, generator=generator).bfloat16()
        expected = torch.cat([model.compute_logits(row) for row in x.split(1)])
        self.assertTrue(torch.equal(model.compute_logits(x), expected))
        self.assertTrue(torch.equal(model.compute_logits_local(x), expected))


if __name__ == "__main__":
    unittest.main()
