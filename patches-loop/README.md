# Loop patches (from Looped-DeepSeek-v4.1-Flash-2x-DGX-Sparks)

These seven patches add opt-in recurrent-depth reasoning ("looped" inference) to
DeepSeek-V4.1-Flash. They were taken verbatim from
`Looped-DeepSeek-v4.1-Flash-2x-DGX-Sparks/zig/patches/` (commit `6b2e86c`).

| Patch | Purpose |
|---|---|
| `0069-dsv41-recurrent-loop.patch` | Recurrent-depth core (`L24..35` × `T`), `LoopCD-Hidden`, per-pass SWA rings, entry/coda adapters, LoRA hooks |
| `0070-dsv41-adaptive-loop.patch` | `TF_DS_LOOP_MODE=effort_think` (loop only inside `<think>`), dual CUDA graphs, isolated prefix caching |
| `0071-dsv41-api-hardening.patch` | API hardening |
| `0072-dsv41-dspark-bridge.patch` | DSpark prefill absorb under recurrent depth, `effort_any` |
| `0073-dsv41-v41-bf16-lora.patch` | BF16 Tensor-Core LoRA fusion (`42 → 14` GEMMs/layer), `coda=[36,37]`, `TF_DS_LOOP=3` |
| `0074-dsv41-loop-spill-ram-opt.patch` | NVMe spill v2 + loop support, loop-agnostic snapshots |
| `0075-dsv41-graph-dedup-lora-fusion.patch` | Graph dedup, lean snapshots, LoRA-aware L2 prefetch |

## Important: target layout differs

These patches were written against the older `dsv41` engine layout:

```
zig/kernels/cuda/dsv41_ops.cu
zig/src/families/dsv41/{loop,round,ops,weights,cublas,prompt,lanes,model,draft,dsv41}.zig
```

This fork's engine is the newer `deepseek_v41` layout:

```
engine/zig/zig/kernels/cuda/deepseek_v41/{glue.cu, ...}
engine/zig/zig/src/families/deepseek_v41/{forward.zig, block.zig, model.zig, load.zig, ...}
```

`git apply` of these patches against this tree will fail. They are stored here
as the reference implementation and must be ported to the emitter/forward
architecture before they can be applied.

## Runtime switches (once ported)

- `TF_DS_LOOP=2` (R5-A 2-pass) / `3` (v4.1@60 3-pass)
- `TF_DS_LOOP_DIR=<adapter dir>`
- `TF_DS_LOOP_MODE=effort_think|effort_any`
- `TF_DS_LOOP_CD_OMEGA=<f32>` (0.15 calibrated for EXL3)
- `TF_DS_LOOP_CD_REF=prev|first`
- `TF_DS_LOOP_ZERO=1`, `TF_DS_LOOP_REPLAY=1`

Presets (`r5a`, `v41_t3`, `v41_t2`, `stock`) live in the source recipe's
`scripts/loop.sh`.
