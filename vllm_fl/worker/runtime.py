# Copyright (c) 2026 BAAI. All rights reserved.

"""Runtime initialization shared by the NVIDIA and multi-vendor workers."""

from vllm.logger import init_logger

import vllm_fl.envs as fl_envs
from vllm_fl.attention.utils import patch_mm_encoder_attention
from vllm_fl.utils import get_flag_gems_whitelist_blacklist

logger = init_logger(__name__)


def _initialize_fl_runtime(rank: int) -> None:
    """Install FL dispatch hooks before model/operator construction."""
    from vllm_fl.ops.custom_ops import register_oot_ops

    # CustomOp caches its selected forward method in __init__, so the
    # multimodal attention patch must run before model construction.
    patch_mm_encoder_attention()
    register_oot_ops()

    import torch

    if getattr(torch.version, "hip", None):
        # AMD: swap vLLM-internal Triton kernels for FlagGems ones.
        from vllm_fl.dispatch.backends.vendor.amd.c_ops_bridge import (
            install_python_patches,
        )

        install_python_patches()

    if not fl_envs.USE_FLAGGEMS:
        return

    import flag_gems

    whitelist, blacklist = get_flag_gems_whitelist_blacklist()
    should_record = rank == 0
    common = {
        "record": should_record,
        "once": True,
        "path": fl_envs.FLAGGEMS_ENABLE_OPLIST_PATH,
    }
    if whitelist:
        logger.info("[FlagGems] Enable only the following ops: %s", whitelist)
        flag_gems.only_enable(include=whitelist, **common)
    elif blacklist:
        logger.info("[FlagGems] Disable the following ops: %s", blacklist)
        from vllm.platforms import current_platform

        if getattr(current_platform, "vendor_name", None) == "amd":
            # enable(unused=...) does not actually exclude every operator in
            # FlagGems 5.4.0, which AMD depends on; see _enable_except. Scoped
            # to AMD so the other backends keep their proven call unchanged.
            _enable_except(flag_gems, blacklist, common)
        else:
            flag_gems.enable(unused=blacklist, **common)
    else:
        logger.info("[FlagGems] Enable all ops")
        flag_gems.enable(**common)


def _enable_except(flag_gems, blacklist: list[str], common: dict) -> None:
    """Enable every FlagGems ATen op except *blacklist* (op-level, exact).

    ``flag_gems.only_enable(include=...)`` resolves ``include`` through
    ``FULL_CONFIG_BY_FUNC``, i.e. by *function* name.  Passing ATen op names
    (``pow.Tensor_Scalar``, ``mul.Tensor`` ...) therefore only matches the
    handful of ops whose op name equals their function name (~50 of 1788):
    ``mul``/``pow``/``mean``/``div``/``exp``/``softmax``/``mm``... silently
    stayed on the native HIP kernels.  Build the registrar directly with
    op-level matching (``full_config_by_func=None``) instead.

    FlagGems' own vendor exclusions (``CUSTOMIZED_UNUSED_OPS`` of the active
    backend) are kept unless ``VLLM_FL_GEMS_IGNORE_VENDOR_UNUSED=1``.

    Only AMD calls this today.
    """
    import os

    excluded = set(blacklist)
    try:
        full = list(flag_gems._FULL_CONFIG)
        all_ops = [entry[0] for entry in full]
    except Exception as e:  # pragma: no cover - depends on FlagGems internals
        logger.error(
            "[FlagGems] _FULL_CONFIG unavailable (%s); falling back to "
            "enable(unused=...)",
            e,
        )
        flag_gems.enable(unused=blacklist, **common)
        return

    vendor_unused: set[str] = set()
    if os.environ.get("VLLM_FL_GEMS_IGNORE_VENDOR_UNUSED", "0") != "1":
        try:
            from flag_gems.runtime import backend as gems_backend

            vendor_unused = set(gems_backend.get_unused_ops(flag_gems.vendor_name))
        except Exception:
            vendor_unused = set()
    # Ops verified on the target arch can be taken back from FlagGems'
    # vendor exclusion list (e.g. add/cos are bit-exact on gfx1150).
    forced = {
        op.strip()
        for op in os.environ.get("VLLM_FL_GEMS_FORCE_OPS", "").split(",")
        if op.strip()
    }
    vendor_unused -= forced

    include = []
    for entry in full:
        op_name, fn = entry[0], entry[1]
        fn_name = getattr(fn, "__name__", "")
        base = op_name.split(".", 1)[0]
        if op_name in excluded:
            continue
        if fn_name in vendor_unused or base in vendor_unused:
            continue
        include.append(op_name)
    missed = excluded.difference(all_ops)
    if missed:
        logger.warning(
            "[FlagGems] Blacklisted ops not present in the operator list: %s",
            sorted(missed),
        )
    try:
        from flag_gems.logging_utils import setup_flaggems_logging
    except Exception:  # pragma: no cover
        setup_flaggems_logging = None
    flag_gems.current_work_registrar = flag_gems.registrar(
        full,
        user_include_ops=include,
        user_exclude_ops=[],
        cpp_patched_ops=list(set(flag_gems.aten_patch_list)),
        full_config_by_func=None,
        lib=flag_gems.aten_lib,
    )
    if setup_flaggems_logging is not None:
        setup_flaggems_logging(**common)
    logger.info(
        "[FlagGems] Enabled %d of %d ATen op overloads (blacklist %d, vendor-unused %s).",
        len(include),
        len(all_ops),
        len(excluded),
        sorted(vendor_unused),
    )
