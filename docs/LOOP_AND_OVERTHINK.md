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

## 2. Looped reasoning (0069 ported to the emitter architecture)

Patch `0069` (recurrent-depth core + LoopCD-Hidden + LoRA hooks) is ported to
the `block.zig` / `forward.zig` emitter architecture. The remaining loop patches
(`0070`–`0075`) are stored in `patches-loop/` for reference.

### Files

| File | Change |
|---|---|
| `engine/zig/zig/src/families/deepseek_v41/loop.zig` | New: `State`, `EnvConfig`, entry/LoRA weight loading (TP-sharded, subset coda layers), `applyEntry`, `applyLoopCd`, LoRA helpers |
| `engine/zig/zig/kernels/cuda/deepseek_v41/glue.cu` | 9 loop kernels (`tf_dsv41_loop_*`) |
| `engine/zig/zig/src/families/deepseek_v41/block.zig` | `Emitter.pass`, per-pass SWA ring roles, `window()` loop flow, LoRA hooks in `attention` |
| `engine/zig/zig/src/families/deepseek_v41/block_prefill.zig` | per-pass SWA ring roles, `layer()` loop flow, LoRA hooks in `attention` and `moeRows` shared expert |
| `engine/zig/zig/src/families/deepseek_v41/block_moe.zig` | `moe(e, L, lora_on)`, shared-expert unfused LoRA path |
| `engine/zig/zig/src/families/deepseek_v41/dspark_emit.zig` | `moe.moe(e, L, false)`; DSpark taps preserved through loop core passes |
| `engine/zig/zig/src/families/deepseek_v41/forward.zig` | `loop` field + `loopGlue` handlers |
| `engine/zig/zig/src/families/deepseek_v41/kernels_ops.zig` | Loop kernel handles + launchers |
| `engine/zig/zig/src/families/deepseek_v41/model.zig` | Open/deinit `loop.State`, set `f.loop` / `f.opts.loop` |
| `engine/zig/zig/src/families/deepseek_v41/vision_blas.zig` | `sgemm` (fp32 row-major cuBLAS) |

### Flow

1. Prelude layers `[0, core_start)` run stock.
2. `anchor_h` and `anchor_pre` are saved at core entry.
3. Core layers `[core_start, core_end)` run `T` passes; pass 0 uses the base
   SWA ring, pass > 0 uses per-pass rings (`s.L<i>.swa.p<p>.v/s`).
4. Pass > 0 applies the entry adapter (`WorkspaceEntry`) and restores `anchor_pre`.
5. LoRA hooks apply on core layers for pass >= 1 and on coda layers.
6. LoopCD-Hidden applies before coda when `omega != 0`.
7. Coda layers `[core_end, layers)` run with coda LoRA on the layers the adapter actually covers
   (`loop.json` `coda` / `adapters.coda.layers`, e.g. `[36, 37]` for v41-000060, `[36..39]` for r5a).

### Runtime switches

- `TF_DS_LOOP=2` (R5-A) / `3` (v4.1@60)
- `TF_DS_LOOP_DIR=<adapter dir>`
- `TF_DS_LOOP_CD_OMEGA=<f32>` (0.15 calibrated for EXL3)
- `TF_DS_LOOP_CD_REF=prev|first`
- `TF_DS_LOOP_ZERO=1`, `TF_DS_LOOP_REPLAY=1`

### Verification

- `zig ast-check` on all modified files: clean.
- `zig build test-dsv41`: exit 0.
- Full host `zig build`: exit 0.
- `nvcc -fatbin` on `glue.cu` (sm_121): exit 0; all `tf_dsv41_loop_*` symbols present.

### Notes / limitations

- Decode windows (`block.zig`) and prefill (`block_prefill.zig`) are ported.
  Prefill loop applies to `.whole` segments (not CED `.encoder`/`.decoder` or
  multi-segment runs).
- DSpark (`dspark_emit.zig`): the loop core passes preserve the DSpark taps via
  `moe.mhc` / `s.site`; the DSpark block itself is outside the core/coda range
  so it has no LoRA hooks.
- `wo_b` LoRA accumulates into bf16 `L.part` (the fresh emitter's dtype) rather
  than the old f32 `rd.pa`.
- Prefill `wo_a` LoRA uses the group-major `L.o` layout; `loop.zig`'s
  `applyLoraF32xF32` handles the f32 shared-expert `act` input.
- Per-pass SWA rings are persistent emitter roles; no snapshot/session changes
  were made (the fresh tree does not snapshot SWA rings in `keep`).
- Coda LoRA layers are resolved from the manifest (`loop.json` `coda` or
  `adapters.coda.layers`), so v41-000060's subset coda `[36, 37]` loads without
  requiring L38/L39 tensors; `codaLoraActiveForLayer` gates the hooks per layer.
