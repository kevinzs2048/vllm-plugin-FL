# SPDX-License-Identifier: Apache-2.0
"""Seed compatibility for CoreX: never initialize foreign device contexts.

``torch.manual_seed`` reaches ``torch.cuda.manual_seed_all`` (see
``torch/random.py::_manual_seed_impl``), and vLLM calls it in every worker's
``init_device``. With all eight GPUs visible in all eight worker processes,
each rank creates a primary CUDA context on *every* device; CoreX serialises
context creation and the processes deadlock inside
``CIXContext::InitContext`` -> ``CIXStream::WaitMarkerEntry`` (reproduced with a
minimal 8-process spawn harness, no vLLM involved).

A vLLM worker only ever runs on its own device (``current_platform.set_device``
runs before the seed call), so seeding the current device is sufficient and
deterministic. Keep the original callable for reference and make the shim
visible so a future CoreX fix is easy to re-test.
"""

import logging

logger = logging.getLogger(__name__)


def apply() -> bool:
    import torch

    if getattr(torch.cuda, "_fl_iluvatar_single_device_seed", False):
        return True

    torch.cuda._fl_iluvatar_manual_seed_all_original = torch.cuda.manual_seed_all

    def _manual_seed_all_current_device(seed: int) -> None:
        # torch.cuda.manual_seed targets the current device (set_device already
        # ran) and, before context init, queues the callback for that device.
        torch.cuda.manual_seed(seed)

    torch.cuda.manual_seed_all = _manual_seed_all_current_device
    torch.cuda._fl_iluvatar_single_device_seed = True
    logger.info(
        "[vllm_fl] CoreX seed compat: torch.cuda.manual_seed_all seeds only "
        "the current device (avoids cross-rank context-init deadlock)"
    )
    return True
