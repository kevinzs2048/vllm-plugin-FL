# SPDX-License-Identifier: Apache-2.0
"""Config and model aliases for Qwen4-MoE (Qwen4Exp-family) checkpoints.

The Qwen4-35B-A3B checkpoint declares ``model_type`` = ``qwen4_moe`` with
text/vision sub-configs ``qwen4_moe_text``/``qwen4_moe_vision`` and
architecture ``Qwen4MoeForConditionalGeneration``. Transformers 5.19 and vLLM
0.32 only ship the ``qwen4_exp`` names, although ``Qwen4ExpConfig`` accepts the
renamed sub-configs unchanged (verified: it resolves them to
``Qwen4ExpTextConfig``/``Qwen4ExpVisionConfig``). Register the checkpoint's
names as aliases of the shipped implementation instead of copying the model.

The architecture also needs its entry in ``MODELS_CONFIG_MAP``; without it
vLLM skips ``Qwen4ExpForConditionalGenerationConfig.verify_and_update_config``
(PLE/QSA parallelism checks, MRoPE stripping for language-model-only).
"""

import logging

logger = logging.getLogger(__name__)

_ARCH = "Qwen4MoeForConditionalGeneration"
_IMPL = "vllm.models.qwen4_exp:Qwen4ExpForConditionalGeneration"

_CONFIG_TYPES = (
    ("qwen4_moe", "Qwen4ExpConfig"),
    ("qwen4_moe_text", "Qwen4ExpTextConfig"),
    ("qwen4_moe_vision", "Qwen4ExpVisionConfig"),
)

_config_registered = False
_model_registered = False


def _alias_config_class(base_cls, model_type: str):
    """Derive a zero-body subclass carrying the checkpoint's own model_type.

    ``AutoConfig.register`` rejects a class whose ``model_type`` attribute does
    not match the key, and mutating the shipped class would corrupt the
    ``qwen4_exp`` entry. A subclass keeps isinstance/attribute behaviour and
    only renames the registry key.
    """
    return type(
        f"{base_cls.__name__.replace('Exp', 'Moe')}",
        (base_cls,),
        {"model_type": model_type, "__module__": __name__},
    )


def register_config_alias() -> bool:
    """Bind the checkpoint model types to the Qwen4Exp config classes."""
    global _config_registered
    if _config_registered:
        return True
    import transformers
    from transformers import AutoConfig

    for model_type, class_name in _CONFIG_TYPES:
        base_cls = getattr(transformers, class_name, None)
        if base_cls is None:
            logger.warning(
                "[vllm_fl] transformers %s has no %s; model_type %r stays unbound",
                transformers.__version__,
                class_name,
                model_type,
            )
            continue
        config_cls = _alias_config_class(base_cls, model_type)
        globals()[config_cls.__name__] = config_cls
        AutoConfig.register(model_type, config_cls, exist_ok=True)
    _config_registered = True
    logger.info(
        "[vllm_fl] bound model types %s to the Qwen4Exp config classes",
        ", ".join(model_type for model_type, _ in _CONFIG_TYPES),
    )
    return True


def register_model_alias() -> bool:
    """Register the checkpoint architecture against the Qwen4Exp model."""
    global _model_registered
    if _model_registered:
        return True
    register_config_alias()

    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import (
        MODELS_CONFIG_MAP,
        Qwen4ExpForConditionalGenerationConfig,
    )

    ModelRegistry.register_model(_ARCH, _IMPL)
    MODELS_CONFIG_MAP.setdefault(_ARCH, Qwen4ExpForConditionalGenerationConfig)
    _model_registered = True
    logger.info("[vllm_fl] registered %s -> %s", _ARCH, _IMPL)
    return True
