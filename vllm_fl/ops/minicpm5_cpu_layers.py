"""Per-layer Arm CPU fusion for the qualified MiniCPM5 W4A8 single-token FX graph."""
import hashlib
import logging
import os
import platform
import sys
from functools import partial

import torch

from vllm_fl.utils import use_flaggems_op

logger = logging.getLogger(__name__)
_P1_GRAPH = "2c689bfb198482be29ac877b8a37962d54270560e884f15d00f41089b180f57d"
_M5_GRAPH = "1e6814ff743962028ea2d9db28197b07cd3b1b440c02df368fc9997409e45b04"


def make_layer_backend(config):
    if platform.machine().lower() not in {"arm64", "aarch64"}:
        return "eager"
    if sys.platform == "darwin":
        switch, signature, ordered = "FL_MINICPM5_MAC_LAYER_DECODE", _M5_GRAPH, False
    elif sys.platform == "linux":
        switch, signature, ordered = "FL_MINICPM5_P1_LAYER_DECODE", _P1_GRAPH, True
    else:
        return "eager"
    if os.environ.get("FL_MINICPM5_LAYER_DECODE", os.environ.get(switch)) != "1":
        return "eager"
    if (config.parallel_config.tensor_parallel_size != 1
        or config.parallel_config.pipeline_parallel_size != 1
        or config.kv_transfer_config is not None or config.lora_config is not None
        or config.speculative_config is not None or config.scheduler_config.max_num_seqs != 1):
        return "eager"
    if not use_flaggems_op("minicpm5_layer_decode"):
        return "eager"
    return partial(_layer_backend, signature=signature, ordered=ordered)


def _layer_backend(graph, example_inputs, *, signature, ordered):
    if hashlib.sha256(graph.code.encode()).hexdigest() != signature:
        logger.warning("MiniCPM5 Arm layer fusion did not match the captured graph")
        return graph.forward
    from flag_gems.runtime.backend._arm.tle_raw.minicpm5_layer import layer_decode_ops

    ops, _ = layer_decode_ops()
    pre, post, final = ops.pre.default, ops.post.default, ops.final_norm.default
    rotate = torch.ops._C.rotary_embedding
    attend = torch.ops.vllm.unified_attention_with_output
    nodes = list(graph.graph.nodes)
    inputs = [n for n in nodes if n.op == "placeholder"]
    index = {node: i for i, node in enumerate(inputs)}
    named = {node.name: i for i, node in enumerate(inputs)}

    def calls(target):
        return [n for n in nodes if str(n.target) == target]

    dense = calls("flag_gems_arm_g32.linear.raw")
    experts = calls("flag_gems_arm_g32.moe_decode.raw")
    rotary = [n for n in nodes if "_C.rotary_embedding" in str(n.target)]
    attention = [n for n in nodes if "vllm.unified_attention_with_output" in str(n.target)]
    assert (len(dense), len(experts), len(rotary), len(attention)) == (112, 27, 28, 28)
    input_ids = named["l_input_ids_"]
    positions = named["l_positions_"]
    embedding = named["l_self_modules_model_modules_embed_tokens_parameters_weight_"]
    final_weight = named["l_self_modules_model_modules_norm_parameters_weight_"]
    threads = dense[0].args[4]
    layers = []
    for i in range(28):
        prefix = f"l_self_modules_model_modules_layers_modules_{i}_modules_"
        before = named[prefix + "input_layernorm_parameters_weight_"]
        after = named[prefix + "post_attention_layernorm_parameters_weight_"]
        qkv, wo, up, down = [index[n.args[1]] for n in dense[i*4:i*4+4]]
        route = None
        if i:
            route = (named[prefix + "mlp_modules_experts_modules_gate_parameters_weight_"],
                     named[prefix + "mlp_modules_experts_modules_routed_experts_parameters_e_score_correction_bias_"],
                     index[experts[i-1].args[3]], index[experts[i-1].args[4]])
        layers.append((before, after, qkv, wo, up, down, index[rotary[i].args[4]], index[attention[i].args[4]], route))
    empty = torch.empty(0, dtype=torch.bfloat16)
    logger.info("MiniCPM5 Arm layer fusion enabled on %s: 28 decoder layers, 27 routed MoE layers", sys.platform)
    def forward(*args):
        pos = args[positions]
        x = torch.nn.functional.embedding(args[input_ids].long(), args[embedding])
        residual = empty
        for before, after, qkv, wo, up, down, cos_sin, layer, route in layers:
            q, k, v, gate, out, residual = pre(x, residual, args[before], args[qkv], threads)
            rotate(pos, q.view(1,4096), k.view(1,256), 128, args[cos_sin], True)
            attend(q, k, v, out, args[layer], kv_cache_dummy_dep=None)
            rw, bias, e1, e2 = ((args[route[0]], args[route[1]], args[route[2]], args[route[3]])
                                if route else (empty, empty, empty, empty))
            x, residual = post(out, gate, residual, args[after], args[wo], args[up], args[down],
                               rw, bias, e1, e2, threads, route is not None, ordered)
        return (final(x, residual, args[final_weight]),)
    return forward
