# Looped reasoning + overthink logit penalty

This fork (`dsv41-loop-overthink`) is a fresh clone of
`https://github.com/jayleaton/deepseek-v41-tensorfold-spark.git` (commit `5e55980`)
with two additions:

1. **Overthink logit penalty** — applied (working, committed).
2. **Looped reasoning patches** — reference patch series stored under
   `patches-loop/` (not yet applied; see below).

## 1. Overthink logit penalty (applied)

Commit `bb8ed12` adds `TF_OVERTHINK_LAMBDA`-gated penalty on the 41 single-token
hesitation/backtracking markers resolved against the DeepSeek-V4.1-Flash-1214 BPE.

### Files

| File | Change |
|---|---|
| `engine/zig/zig/kernels/cuda/deepseek_v41/glue.cu` | `tf_dsv41_overthink_penalty_f32` kernel |
| `engine/zig/zig/src/families/deepseek_v41/overthink.zig` | 41 marker IDs, env parsing, device buffer, hook |
| `engine/zig/zig/src/families/deepseek_v41/forward.zig` | `overthink` hook; applied in `greedy` |
| `engine/zig/zig/src/families/deepseek_v41/sampling_gpu.zig` | applied in `runSegments` and `run` |
| `engine/zig/zig/src/families/deepseek_v41/kernels_ops.zig` | optional kernel handle + symbol |
| `engine/zig/zig/src/families/deepseek_v41/model.zig` | init/deinit on every rank |

### Marker token IDs

```
790, 2275, 2786, 3211, 3959, 4146, 4204, 4499, 5300, 6240,
6361, 7254, 8808, 10796, 11005, 11759, 12354, 13548, 14016, 17883,
20429, 21516, 22173, 24007, 32064, 36349, 36449, 37157, 39059, 39715,
41914, 45670, 48837, 48982, 59372, 59615, 73498, 80636, 89961, 99971,
101477
```

### Runtime

- `TF_OVERTHINK_LAMBDA=2.5` enables the penalty (subtracts lambda from marker
  columns of `w.logits` before every pick, on every rank's vocabulary slice).
- Unset or `0` disables it (no buffer, no launch).
- Applies to greedy/DSpark verification (`Forward.greedy`) and sampling
  (`GpuSampler.runSegments` / `run`), so drafted and undrafted tokens see the
  same adjustment.

### Verification

- `zig ast-check` on all modified files: clean.
- `zig build test-dsv41`: exit 0.

## 2. Looped reasoning (reference patches, not applied)

The seven loop patches from `Looped-DeepSeek-v4.1-Flash-2x-DGX-Sparks` are
copied to `patches-loop/` (see `patches-loop/README.md`).

They target the older `dsv41` engine layout (`zig/src/families/dsv41/...`,
`zig/kernels/cuda/dsv41_ops.cu`), whereas this fork uses the newer
`deepseek_v41` layout (`engine/zig/zig/src/families/deepseek_v41/...`). They do
not apply cleanly and require porting to the emitter/forward architecture.

### Porting map

| Loop patch target | This fork's equivalent |
|---|---|
| `zig/src/families/dsv41/loop.zig` | new `engine/zig/zig/src/families/deepseek_v41/loop.zig` |
| `round.zig` (attention/ffn hooks) | `block.zig` emitter (`attention`, `moe`, `window`) + `forward.zig` |
| `weights.zig` | `load.zig` |
| `prompt.zig` | `block.zig` / `forward_prefill.zig` |
| `ops.zig` | `kernels_ops.zig` / `glue.cu` |
| `model.zig` | `model.zig` (open/close/snapshot) |
| `dsv41_ops.cu` | `glue.cu` / `kernels_ops.zig` |

### Runtime switches (once ported)

- `TF_DS_LOOP=2` (R5-A) / `3` (v4.1@60)
- `TF_DS_LOOP_DIR=<adapter dir>`
- `TF_DS_LOOP_MODE=effort_think|effort_any`
- `TF_DS_LOOP_CD_OMEGA=<f32>` (0.15 calibrated for EXL3)
- `TF_DS_LOOP_CD_REF=prev|first`
- `TF_DS_LOOP_ZERO=1`, `TF_DS_LOOP_REPLAY=1`
