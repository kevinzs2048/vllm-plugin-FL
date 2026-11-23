# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""DSpark block drafting on vLLM 0.24's CPU DFlash scheduling interface.

DSpark-specific anchor sampling and the sequential Markov correction are
retained. The ordinary vLLM verifier decides which proposals are accepted.
This adapter initially supports text-only, greedy, single-request inference.
"""

import torch
from vllm.v1.spec_decode.dflash import DFlashProposer


class DSparkCPUProposer(DFlashProposer):
    _fl_dspark_selector = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._is_dspark = self.draft_model_config.hf_config.architectures == [
            "DFlashQwen3DSparkModel"
        ]
        if (
            self._is_dspark
            and not 1
            <= self.num_speculative_tokens
            <= self.draft_model_config.hf_config.block_size
        ):
            raise ValueError(
                "DSpark proposal length must be within the trained block size"
            )
        self._anchor = None
        self.dspark_stats = {"blocks": 0, "draft_tokens": 0}

    def set_inputs_first_pass(self, *args, **kwargs):
        self._anchor = (
            kwargs.get("next_token_ids") if "next_token_ids" in kwargs else args[1]
        )
        result, indices, metadata = super().set_inputs_first_pass(*args, **kwargs)
        # DFlash samples after the anchor; DSpark starts at the anchor.
        return result, indices - 1 if self._is_dspark else indices, metadata

    def _greedy_sample(self, hidden_states):
        if not self._is_dspark:
            return super()._greedy_sample(hidden_states)
        if self._anchor is None or self._anchor.numel() != 1:
            raise ValueError("CPU DSpark currently requires a single request")
        k = self.num_speculative_tokens
        hidden = hidden_states.reshape(1, k, -1)
        base = self.model.compute_draft_logits(hidden.flatten(0, 1)).reshape(1, k, -1)
        previous = self._anchor.reshape(1)
        result = []
        for index in range(k):
            markov = self.model.markov_embed(previous)
            logits = base[:, index] + self.model.markov_bias(markov)
            previous = self.model.map_draft_to_target(logits.argmax(-1))
            result.append(previous)
        self.dspark_stats["blocks"] += 1
        self.dspark_stats["draft_tokens"] += k
        return torch.stack(result, 1).reshape(-1)


def install_dspark_cpu():
    from vllm import ModelRegistry
    from vllm.v1.worker import gpu_model_runner

    _install_cpu_sampling_metadata()

    ModelRegistry.register_model(
        "DFlashQwen3DSparkModel",
        "vllm_fl.models.qwen3_dspark:Qwen3DSparkForCausalLM",
    )
    if not getattr(gpu_model_runner.DFlashProposer, "_fl_dspark_selector", False):
        # Keep a class: v0.24 uses it in isinstance unions during profiling.
        gpu_model_runner.DFlashProposer = DSparkCPUProposer


def _install_cpu_sampling_metadata():
    """Use v0.24's CPU implementations for sampling/sequence bookkeeping.

    Importable Triton does not make the large-vector GPU recovery kernel a
    suitable CPU implementation. Keep vLLM's verifier, including rejection.
    """
    import vllm.utils.cpu_triton_utils as cpu
    from vllm.v1.sample import rejection_sampler as sampler
    from vllm.v1.spec_decode import llm_base_proposer as proposer
    from vllm.v1.spec_decode import utils

    original = cpu.sample_recovered_tokens_kernel

    def recovered(*args, USE_FP64_GUMBEL=False, **kwargs):
        if USE_FP64_GUMBEL:
            raise NotImplementedError(
                "FP64 Gumbel recovery is not supported by this CPU adapter"
            )
        return original.func(*args, **kwargs)

    sampler.sample_recovered_tokens_kernel = type(original)(recovered)
    sampler.rejection_greedy_sample_kernel = cpu.rejection_greedy_sample_kernel
    sampler.rejection_random_sample_kernel = cpu.rejection_random_sample_kernel
    sampler.expand_kernel = cpu.expand_kernel
    proposer.eagle_prepare_inputs_padded_kernel = cpu.eagle_prepare_inputs_padded_kernel
    proposer.eagle_prepare_next_token_padded_kernel = (
        cpu.eagle_prepare_next_token_padded_kernel
    )
    proposer.copy_and_expand_eagle_inputs_kernel = (
        cpu.copy_and_expand_eagle_inputs_kernel
    )
    utils.eagle_step_slot_mapping_metadata_kernel = (
        cpu.eagle_step_slot_mapping_metadata_kernel
    )
