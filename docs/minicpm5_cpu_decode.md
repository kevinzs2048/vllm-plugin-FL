# MiniCPM5: optional Arm CPU decode graph

For the MiniCPM5-15B-A2.5B W4A8 G32 adaptation on vLLM 0.24 CPU,
`FL_MINICPM5_CPU_DECODE_GRAPH=1` captures the fixed single-token forward
using `torch.compile(backend="eager", fullgraph=True, dynamic=False)`.
It reduces repeated module/control dispatch while keeping the original ATen
and FlagGems CPU TLE Raw arithmetic. This backend does not generate Inductor
fused math kernels or a second packed model-weight layout.

Keep the existing validated CPU launch profile and add:

```sh
export FL_MINICPM5_CPU_DECODE_GRAPH=1
export FL_MINICPM5_LAYER_DECODE=1
```

Both supported hosts use the same plugin and FlagGems sources. The layer
backend checks the captured FX graph for the current platform, then calls the
shared FlagGems pre-attention, post-attention and final normalization operators.
vLLM executes attention and updates the KV cache. A graph mismatch, disabled
operator group (`minicpm5_layer_decode`) or unsupported configuration uses
the eager forward. The common layer switch takes precedence over the original
`FL_MINICPM5_MAC_LAYER_DECODE` and `FL_MINICPM5_P1_LAYER_DECODE` launch flags.
Thread counts and the ordered router retain the settings of the host profile.

Use vLLM `--enforce-eager --max-num-seqs 1`; speculative decoding must be off.
Here `--enforce-eager` disables vLLM's model-wide Inductor compilation. The
plugin's explicit single-token graph runs the original operators through the
eager graph backend. Larger forwards and `inputs_embeds` requests keep the
ordinary model path. The default flag is `0`.

The first single-token call captures the graph; exclude this warmup when
measuring latency. Torch's graph guards remain active, and parameters remain
live inputs rather than copied/frozen weights. A new shape/layout can require
another capture. This feature has been validated for ordinary batch-one text
generation with prefix caching disabled; it is not DSpark enablement.

Build a matching FlagGems Arm leaf library that accepts `workers=0` in G32
`linear` / `linear.raw`. During graph capture the plugin passes this sentinel,
and the operator reads Torch's current thread count at execution. This avoids
freezing a prefill thread count into decode. Existing phase-thread and CPU
affinity settings still apply. The MoE implementation resolves its TLE Raw
operator handles during construction, before graph capture.

For batch-one PP512/TG128, use the phase worker to configure PyTorch and
OpenMP together. On the tested M5 Pro the repeatable decode setting was
4 threads with 16 threads for prefill. On the CIX P1 the tested profile
uses 8 for both phases on CPUs 0,1,6,7,8,9,10,11. Set these variables in
the final service environment and add
`--worker-cls vllm_fl.worker.cpu_phase_worker.CPUPhaseWorker` to the launch:

```sh
# M5 Pro
export FL_CPU_PREFILL_THREADS=16 FL_CPU_DECODE_THREADS=4
# CIX P1: use the following values instead.
# export FL_CPU_PREFILL_THREADS=8 FL_CPU_DECODE_THREADS=8
```

For single-token routing with one expert group, the plugin selects Top-K
directly from the bias-adjusted FP32 sigmoid scores. It gathers the original
sigmoid scores for the selected IDs before normalization and scaling. This
avoids creating a group mask that would select the entire expert set.
The FP32 projection and expert matrix kernels are unchanged by this selection.

On the validated CIX P1 Linux arm64 build, optionally set
`FL_MINICPM5_CPU_ORDERED_ROUTER=1` together with the decode graph. This
requires the FlagGems G32 library containing `router_gemv_ordered.raw`
and the matching fake-kernel registration. The kernel splits the 160 output
experts across the current Torch thread count and sums each row's 2048
products in ascending K order. It reads the existing FP32 router weights.
The operator is selected only for single-row contiguous inputs. Keep the
default PyTorch projection on M5 Pro. Recheck numeric equivalence when
changing the CPU or the PyTorch/BLAS build.

Do not substitute `backend="inductor"` and assume identical BF16 execution.
In the tested Torch 2.11 CPU environment, fused RMSNorm, sigmoid/multiply and
SiLU/multiply differed from eager intermediate-rounding behavior even with
`emulate_precision_casts=True`. The eager graph backend was selected after
checking fixed-length outputs, natural-language samples and paired execution.
These are limited functional regressions, not a full task-accuracy evaluation.
