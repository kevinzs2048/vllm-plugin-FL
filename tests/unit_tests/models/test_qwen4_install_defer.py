# Copyright (c) 2026 BAAI. All rights reserved.
"""qwen4_exp_amd.install(): hooks for a module that is still executing are
deferred until it finishes (vLLM CLI import order), and a failing hook never
propagates out of install()."""

import sys
import types

from vllm_fl.models import qwen4_exp_amd as q


def _fake_module(name, initializing):
    m = types.ModuleType(name)
    m.__spec__ = types.SimpleNamespace(_initializing=initializing)
    return m


def test_pending_hook_runs_after_module_finishes(monkeypatch):
    calls = []
    m = _fake_module("fake_qwen4_target", initializing=True)
    monkeypatch.setattr(q, "_PENDING", [])
    q._PENDING.append((m, (lambda mod: calls.append(mod.__name__),)))
    q._flush_pending()
    assert calls == [] and len(q._PENDING) == 1  # still executing: not yet
    m.__spec__._initializing = False
    q._flush_pending()
    assert calls == ["fake_qwen4_target"] and q._PENDING == []


def test_failing_hook_is_contained():
    def boom(mod):
        raise AttributeError("partially initialized")

    ran = []
    q._run_hooks(_fake_module("fake_mod", False), (boom, lambda mod: ran.append(1)))
    assert ran == [1]


def test_cli_import_order_resolves_fl_platform():
    # vllm.entrypoints.cli.serve imports arg_utils -> vllm.config ->
    # current_platform while arg_utils is half-initialised.
    if "vllm.platforms" in sys.modules and getattr(
            sys.modules["vllm.platforms"], "_current_platform", None) is not None:
        return  # platform already resolved in this process; nothing to check
    import vllm.entrypoints.cli.serve  # noqa: F401
    from vllm import platforms

    assert not platforms.current_platform.is_unspecified()
