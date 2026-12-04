"""MR100 Triton decode can run without the optional native layout library."""

from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonWNA16Experts
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager

from vllm_fl.patches.qwen4_g32_decode import install_gemv


def test_triton_only_install_leaves_graph_manager_untouched(monkeypatch):
    for env in (
        "MR_LAYOUT_COLD_GRAPH",
        "MR8_ROOT",
        "VLLM_FL_MR100_NATIVE",
        "VLLM_FL_QWEN4_MR100_STAGED_BC",
    ):
        monkeypatch.delenv(env, raising=False)

    def original(*args, **kwargs):
        raise AssertionError("installation must not execute the expert")

    monkeypatch.setattr(TritonWNA16Experts, "apply", original)
    replay = CudaGraphManager.run_fullgraph
    install_gemv()
    installed = TritonWNA16Experts.apply
    assert installed.__wrapped__ is original
    install_gemv()
    assert TritonWNA16Experts.apply is installed
    assert CudaGraphManager.run_fullgraph is replay
