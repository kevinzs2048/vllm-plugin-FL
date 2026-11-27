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
```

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

Do not substitute `backend="inductor"` and assume identical BF16 execution.
In the tested Torch 2.11 CPU environment, fused RMSNorm, sigmoid/multiply and
SiLU/multiply differed from eager intermediate-rounding behavior even with
`emulate_precision_casts=True`. The eager graph backend was selected after
checking fixed-length outputs, natural-language samples and paired execution.
These are limited functional regressions, not a full task-accuracy evaluation.
