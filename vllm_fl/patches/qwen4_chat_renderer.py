# SPDX-License-Identifier: Apache-2.0
"""Let vLLM's HF renderer drive the Qwen4 reference tokenizer.

``Qwen4Tokenizer.apply_chat_template`` is the reference chat encoder: it takes
its own argument set, needs ``tokenize=True`` to return token IDs, and raises
``TypeError`` for anything else. vLLM's ``safe_apply_chat_template`` first
resolves a Jinja template (the checkpoint ships none) and then forwards
``chat_template``/``continue_final_message`` to the tokenizer, so every chat
request fails.

Route Qwen4 conversations straight to the tokenizer's encoder, bypassing the
template resolution and filtering kwargs to the ones the encoder defines. The
model needs the encoder's exact token IDs; the compatibility Jinja template
cannot reproduce them. Scoped strictly to the ``Qwen4Tokenizer`` class.
"""

import logging

logger = logging.getLogger(__name__)

_ACCEPTED_KWARGS = frozenset(
    {
        "add_generation_prompt",
        "padding",
        "truncation",
        "max_length",
        "return_tensors",
        "return_dict",
        "enable_thinking",
        "reasoning_effort",
        "preserve_thinking",
    }
)

_READY_FLAG = "_fl_qwen4_chat_compat"


def apply() -> bool:
    from vllm.renderers import hf as hf_module

    original = getattr(hf_module, "safe_apply_chat_template", None)
    if original is None or getattr(original, _READY_FLAG, False):
        return getattr(original, _READY_FLAG, False)

    def safe_apply_chat_template(
        model_config,
        tokenizer,
        conversation,
        *,
        tools=None,
        chat_template=None,
        tokenize=True,
        **kwargs,
    ):
        if any(
            base.__name__ == "Qwen4Tokenizer" for base in type(tokenizer).__mro__
        ):
            filtered = {
                key: value
                for key, value in kwargs.items()
                if key in _ACCEPTED_KWARGS
            }
            return tokenizer.apply_chat_template(
                conversation=conversation,
                tools=tools,
                tokenize=True,
                **filtered,
            )
        return original(
            model_config,
            tokenizer,
            conversation,
            tools=tools,
            chat_template=chat_template,
            tokenize=tokenize,
            **kwargs,
        )

    setattr(safe_apply_chat_template, _READY_FLAG, True)
    hf_module.safe_apply_chat_template = safe_apply_chat_template
    logger.info(
        "[vllm_fl] Qwen4 tokenizer: chat rendering goes through the reference "
        "encoder (Jinja template resolution bypassed)"
    )
    return True
