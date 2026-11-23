# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MiniCPM5 model/config registration for the Arm vLLM 0.24 deployment."""


def register_minicpm5():
    from transformers import AutoConfig
    from vllm.model_executor.models import ModelRegistry
    from vllm.transformers_utils.config import _CONFIG_REGISTRY
    from vllm_fl.configs.minicpm5_moe import MiniCPM5MoEConfig

    _CONFIG_REGISTRY.setdefault("minicpm5_moe", MiniCPM5MoEConfig)
    AutoConfig.register("minicpm5_moe", MiniCPM5MoEConfig, exist_ok=True)
    if "MiniCPM5MoEForCausalLM" not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(
            "MiniCPM5MoEForCausalLM",
            "vllm_fl.models.minicpm5_moe:MiniCPM5MoEForCausalLM",
        )
