# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU attention cache-update ownership for the audited vLLM 0.24 path."""

from importlib.metadata import version

from vllm.config import get_current_vllm_config_or_none
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.cpu_attn import (
    CPUAttentionBackend,
    CPUAttentionBackendImpl,
)


class CPUInlineKVAttentionBackend(CPUAttentionBackend):
    # In v0.24 CPUAttentionBackendImpl.forward already writes both K and V.
    # Tell Attention.forward not to issue a second standalone cache update.
    forward_includes_kv_cache_update = True


def enable_inline_cpu_kv_update(attention) -> bool:
    """Select per layer; never mutate the upstream backend or global selector."""
    config = get_current_vllm_config_or_none()
    if (
        version("vllm").split("+", 1)[0] != "0.24.0"
        or config is None
        or config.model_config is None
        or not config.model_config.enforce_eager
        or attention.attn_backend is not CPUAttentionBackend
        or type(attention.impl) is not CPUAttentionBackendImpl
        or attention.impl.attn_type != AttentionType.DECODER
        or attention.impl.kv_sharing_target_layer_name is not None
        or attention.impl.kv_cache_dtype
        not in {"auto", "bfloat16", "float16", "float32"}
        or CPUAttentionBackend.forward_includes_kv_cache_update
    ):
        return False
    attention.attn_backend = CPUInlineKVAttentionBackend
    return True
