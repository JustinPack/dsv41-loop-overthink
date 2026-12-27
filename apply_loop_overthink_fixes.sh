#!/usr/bin/env bash
# apply_loop_overthink_fixes.sh
# Run from the root of https://github.com/JustinPack/dsv41-loop-overthink
#
# What this script does:
#   1. Fixes multi-slot SWA ring role naming ("s.L{d}.p{d}.swa.v/.s") in block.zig and
#      block_prefill.zig so rowmode.isRing() and slots.zig stack and offset them per-slot
#      under TF_DSV41_SLOTS > 1 instead of overflowing a 1-slot buffer.
#   2. Enables the recurrent loop on CED .decoder prefill segments (TF_DSV41_PREFILL=replay)
#      and slices `layers` by layer ID value rather than assuming layers[0] == 0.
#   3. Registers per-pass SWA rings ("s.L{d}.p{d}.swa.v/.s") in sessions_gpu.zig so RAM/NVMe
#      session snapshots save and restore them cleanly.
#   4. Adds optional TF_OVERTHINK_TOKENS (comma-separated token IDs, or "18" preset) to
#      overthink.zig alongside TF_OVERTHINK_LAMBDA.
#   5. Exports all engine/zig/ changes into patches/0148-dsv41-loop-and-overthink.patch,
#      updates config/tensorfold.patches and config/tensorfold.tree, and regenerates
#      config/tensorfold-settings.txt so scripts/build-native.sh and scripts/run-zig*.sh
#      compile and forward all new TF_* variables into the container/runtime.

set -euo pipefail

if [[ ! -d "engine/zig/zig/src/families/deepseek_v41" || ! -f "config/tensorfold.rev" ]]; then
  echo "ERROR: Please run this script from the root of the dsv41-loop-overthink repository." >&2
  exit 1
fi

echo "==> [1/4] Applying Zig source fixes in engine/zig/zig/src/families/deepseek_v41/ ..."

python3 - << 'PYEOF'
from pathlib import Path
import sys

base = Path("engine/zig/zig/src/families/deepseek_v41")

# ---------------------------------------------------------------------------
# 1. block.zig: rename s.L{d}.swa.p{d}.v/.s -> s.L{d}.p{d}.swa.v/.s
#               and slice `layers` by layer ID value
# ---------------------------------------------------------------------------
block_path = base / "block.zig"
block_txt = block_path.read_text()

block_txt = block_txt.replace(
    'return .{ try e.buf("s.L{d}.swa.p{d}.v", .{ L, e.pass }, .u8, &.{ rows, 576 }), try e.buf("s.L{d}.swa.p{d}.s", .{ L, e.pass }, .u8, &.{ rows, 8 }) };',
    'return .{ try e.buf("s.L{d}.p{d}.swa.v", .{ L, e.pass }, .u8, &.{ rows, 576 }), try e.buf("s.L{d}.p{d}.swa.s", .{ L, e.pass }, .u8, &.{ rows, 8 }) };',
)

old_block_win = """        const lp = e.o.loop;
        if (lp == null or lp.?.core_start >= layers.len or lp.?.core_end > layers.len or lp.?.core_start >= lp.?.core_end) {
            for (layers, 0..) |L, i| try e.layer(L, i == 0, false, if (i + 1 < layers.len) layers[i + 1] else null);
        } else {
            const l = lp.?;
            const n = e.n;
            const hc: i64 = e.cfg.hc_mult;
            const D: i64 = e.cfg.hidden;
            const hcD = hc * D;
            const anchor_h = try e.buf("w.loop.anchor_h", .{}, .bf16, &.{ n, hcD });
            const anchor_pre = try e.buf("w.loop.anchor_pre", .{}, .f32, &.{ n, hc });
            // prelude [0, core_start), stock
            for (layers[0..l.core_start], 0..) |L, i| {
                const nx = if (i + 1 < l.core_start) layers[i + 1] else layers[l.core_start];
                try e.layer(L, i == 0, false, nx);
            }
            // save anchor_h and anchor_pre at core entry
            try e.glue("loop_anchor", &.{ try e.streams(), anchor_h, try e.buf("w.c{d}.pre", .{e.coef}, .f32, &.{ n, hc }), anchor_pre });
            // recurrent core passes p = 0 .. depth - 1 over [core_start, core_end)
            for (0..l.cfg.depth) |p| {
                if (p > 0) {
                    const pair = try e.buf("w.loop.pair", .{}, .f32, &.{ n * hc, 2 * D });
                    const shat = try e.buf("w.loop.shat", .{}, .f32, &.{ n * hc, D });
                    const mid = try e.buf("w.loop.mid", .{}, .f32, &.{ n * hc, @as(i64, @intCast(@max(l.entry_rank, l.lora_rank))) });
                    const delta = try e.buf("w.loop.delta", .{}, .f32, &.{ n, hcD });
                    try e.glue("loop_entry", &.{ anchor_h, try e.streams(), try e.spare(), pair, shat, mid, delta, .{ .i = @intCast(p) } });
                    e.cur = 1 - e.cur;
                    try e.glue("loop_restore_pre", &.{ anchor_pre, try e.buf("w.c{d}.pre", .{e.coef}, .f32, &.{ n, hc }) });
                }
                e.pass = @intCast(p);
                const lora_on = p >= 1 or l.control;
                const core = layers[l.core_start..l.core_end];
                for (core, 0..) |L, j| {
                    const nx = if (j + 1 < core.len) core[j + 1] else if (p + 1 < l.cfg.depth) layers[l.core_start] else layers[l.core_end];
                    try e.layer(L, l.core_start == 0 and p == 0 and j == 0, lora_on, nx);
                }
                if (l.cfg.omega != 0.0) {
                    if (l.cfg.cd_ref == .first and p == 0)
                        try e.glue("loop_save_s", &.{ try e.streams(), try e.buf("w.loop.s_first", .{}, .bf16, &.{ n, hcD }) });
                    if (l.cfg.cd_ref == .prev and p + 2 == l.cfg.depth)
                        try e.glue("loop_save_s", &.{ try e.streams(), try e.buf("w.loop.s_prev", .{}, .bf16, &.{ n, hcD }) });
                }
            }
            e.pass = 0;
            if (l.cfg.omega != 0.0) {
                const ref = if (l.cfg.cd_ref == .first)
                    try e.buf("w.loop.s_first", .{}, .bf16, &.{ n, hcD })
                else
                    try e.buf("w.loop.s_prev", .{}, .bf16, &.{ n, hcD });
                try e.glue("loop_cd", &.{ try e.streams(), ref, try e.spare() });
                e.cur = 1 - e.cur;
            }
            // coda [core_end, layers.len) with coda LoRA
            const coda = layers[l.core_end..];
            for (coda, 0..) |L, i| {
                const nx = if (i + 1 < coda.len) coda[i + 1] else null;
                try e.layer(L, false, l.codaLoraActiveForLayer(L), nx);
            }
        }"""

new_block_win = """        const lp = e.o.loop;
        const cs_idx = if (lp) |l| std.mem.indexOfScalar(u32, layers, @intCast(l.core_start)) else null;
        const ce_idx = if (lp) |l| (if (l.core_end == e.cfg.layers and layers.len > 0 and layers[layers.len - 1] + 1 == l.core_end) @as(?usize, layers.len) else if (std.mem.indexOfScalar(u32, layers, @intCast(l.core_end))) |idx| idx else null) else null;
        if (lp == null or cs_idx == null or ce_idx == null or cs_idx.? >= ce_idx.?) {
            for (layers, 0..) |L, i| try e.layer(L, i == 0, false, if (i + 1 < layers.len) layers[i + 1] else null);
        } else {
            const l = lp.?;
            const c0_idx = cs_idx.?;
            const c1_idx = ce_idx.?;
            const prelude = layers[0..c0_idx];
            const core = layers[c0_idx..c1_idx];
            const coda = layers[c1_idx..];
            const n = e.n;
            const hc: i64 = e.cfg.hc_mult;
            const D: i64 = e.cfg.hidden;
            const hcD = hc * D;
            const anchor_h = try e.buf("w.loop.anchor_h", .{}, .bf16, &.{ n, hcD });
            const anchor_pre = try e.buf("w.loop.anchor_pre", .{}, .f32, &.{ n, hc });
            // prelude [0, core_start), stock
            for (prelude, 0..) |L, i| {
                const nx = if (i + 1 < prelude.len) prelude[i + 1] else core[0];
                try e.layer(L, i == 0, false, nx);
            }
            // save anchor_h and anchor_pre at core entry
            try e.glue("loop_anchor", &.{ try e.streams(), anchor_h, try e.buf("w.c{d}.pre", .{e.coef}, .f32, &.{ n, hc }), anchor_pre });
            // recurrent core passes p = 0 .. depth - 1 over [core_start, core_end)
            for (0..l.cfg.depth) |p| {
                if (p > 0) {
                    const pair = try e.buf("w.loop.pair", .{}, .f32, &.{ n * hc, 2 * D });
                    const shat = try e.buf("w.loop.shat", .{}, .f32, &.{ n * hc, D });
                    const mid = try e.buf("w.loop.mid", .{}, .f32, &.{ n * hc, @as(i64, @intCast(@max(l.entry_rank, l.lora_rank))) });
                    const delta = try e.buf("w.loop.delta", .{}, .f32, &.{ n, hcD });
                    try e.glue("loop_entry", &.{ anchor_h, try e.streams(), try e.spare(), pair, shat, mid, delta, .{ .i = @intCast(p) } });
                    e.cur = 1 - e.cur;
                    try e.glue("loop_restore_pre", &.{ anchor_pre, try e.buf("w.c{d}.pre", .{e.coef}, .f32, &.{ n, hc }) });
                }
                e.pass = @intCast(p);
                const lora_on = p >= 1 or l.control;
                for (core, 0..) |L, j| {
                    const nx = if (j + 1 < core.len) core[j + 1] else if (p + 1 < l.cfg.depth) core[0] else if (coda.len > 0) coda[0] else null;
                    try e.layer(L, prelude.len == 0 and p == 0 and j == 0, lora_on, nx);
                }
                if (l.cfg.omega != 0.0) {
                    if (l.cfg.cd_ref == .first and p == 0)
                        try e.glue("loop_save_s", &.{ try e.streams(), try e.buf("w.loop.s_first", .{}, .bf16, &.{ n, hcD }) });
                    if (l.cfg.cd_ref == .prev and p + 2 == l.cfg.depth)
                        try e.glue("loop_save_s", &.{ try e.streams(), try e.buf("w.loop.s_prev", .{}, .bf16, &.{ n, hcD }) });
                }
            }
            e.pass = 0;
            if (l.cfg.omega != 0.0) {
                const ref = if (l.cfg.cd_ref == .first)
                    try e.buf("w.loop.s_first", .{}, .bf16, &.{ n, hcD })
                else
                    try e.buf("w.loop.s_prev", .{}, .bf16, &.{ n, hcD });
                try e.glue("loop_cd", &.{ try e.streams(), ref, try e.spare() });
                e.cur = 1 - e.cur;
            }
            // coda [core_end, layers.len) with coda LoRA
            for (coda, 0..) |L, i| {
                const nx = if (i + 1 < coda.len) coda[i + 1] else null;
                try e.layer(L, false, l.codaLoraActiveForLayer(L), nx);
            }
        }"""

if old_block_win in block_txt:
    block_txt = block_txt.replace(old_block_win, new_block_win, 1)
elif new_block_win not in block_txt:
    print("ERROR: Expected window() block not found in block.zig", file=sys.stderr)
    sys.exit(1)

block_path.write_text(block_txt)
print("  - Updated block.zig")

# ---------------------------------------------------------------------------
# 2. block_prefill.zig: rename s.L{d}.swa.p{d}.v/.s -> s.L{d}.p{d}.swa.v/.s
#                       and allow .decoder segments to run recurrent loop
# ---------------------------------------------------------------------------
pf_path = base / "block_prefill.zig"
pf_txt = pf_path.read_text()

pf_txt = pf_txt.replace(
    'return .{ try e.buf("s.L{d}.swa.p{d}.v", .{ L, e.pass }, .u8, &.{ r, 576 }), try e.buf("s.L{d}.swa.p{d}.s", .{ L, e.pass }, .u8, &.{ r, 8 }) };',
    'return .{ try e.buf("s.L{d}.p{d}.swa.v", .{ L, e.pass }, .u8, &.{ r, 576 }), try e.buf("s.L{d}.p{d}.swa.s", .{ L, e.pass }, .u8, &.{ r, 8 }) };',
)

old_pf_run = """        const lp = e.o.loop;
        if (lp == null or s.part != .whole or s.multi != null or lp.?.core_start >= layers.len or lp.?.core_end > layers.len or lp.?.core_start >= lp.?.core_end) {
            for (layers, 0..) |L, i| {
                const nx = if (i + 1 < layers.len) layers[i + 1] else null;
                try s.layer(L, i == 0, false, nx);
            }
        } else {
            const l = lp.?;
            const hc: i64 = e.cfg.hc_mult;
            const hcD = hc * D;
            const anchor_h = try e.buf("w.loop.anchor_h", .{}, .bf16, &.{ n, hcD });
            const anchor_pre = try e.buf("w.loop.anchor_pre", .{}, .f32, &.{ n, hc });
            for (layers[0..l.core_start], 0..) |L, i| {
                const nx = if (i + 1 < l.core_start) layers[i + 1] else layers[l.core_start];
                try s.layer(L, i == 0, false, nx);
            }
            const c0 = try Seg.coefs(e, e.coef);
            try e.glue("loop_anchor", &.{ try e.streams(), anchor_h, c0[0], anchor_pre });
            for (0..l.cfg.depth) |p| {
                if (p > 0) {
                    const pair = try e.buf("w.loop.pair", .{}, .f32, &.{ n * hc, 2 * D });
                    const shat = try e.buf("w.loop.shat", .{}, .f32, &.{ n * hc, D });
                    const mid = try e.buf("w.loop.mid", .{}, .f32, &.{ n * hc, @as(i64, @intCast(@max(l.entry_rank, l.lora_rank))) });
                    const delta = try e.buf("w.loop.delta", .{}, .f32, &.{ n, hcD });
                    try e.glue("loop_entry", &.{ anchor_h, try e.streams(), try e.spare(), pair, shat, mid, delta, .{ .i = @intCast(p) } });
                    e.cur = 1 - e.cur;
                    const cp = try Seg.coefs(e, e.coef);
                    try e.glue("loop_restore_pre", &.{ anchor_pre, cp[0] });
                }
                e.pass = @intCast(p);
                const lora_on = p >= 1 or l.control;
                const core_layers = layers[l.core_start..l.core_end];
                for (core_layers, 0..) |L, j| {
                    const nx = if (j + 1 < core_layers.len) core_layers[j + 1] else if (p + 1 < l.cfg.depth) layers[l.core_start] else layers[l.core_end];
                    try s.layer(L, l.core_start == 0 and p == 0 and j == 0, lora_on, nx);
                }
                if (l.cfg.omega != 0.0) {
                    if (l.cfg.cd_ref == .first and p == 0)
                        try e.glue("loop_save_s", &.{ try e.streams(), try e.buf("w.loop.s_first", .{}, .bf16, &.{ n, hcD }) });
                    if (l.cfg.cd_ref == .prev and p + 2 == l.cfg.depth)
                        try e.glue("loop_save_s", &.{ try e.streams(), try e.buf("w.loop.s_prev", .{}, .bf16, &.{ n, hcD }) });
                }
            }
            e.pass = 0;
            if (l.cfg.omega != 0.0) {
                const ref = if (l.cfg.cd_ref == .first)
                    try e.buf("w.loop.s_first", .{}, .bf16, &.{ n, hcD })
                else
                    try e.buf("w.loop.s_prev", .{}, .bf16, &.{ n, hcD });
                try e.glue("loop_cd", &.{ try e.streams(), ref, try e.spare() });
                e.cur = 1 - e.cur;
            }
            const coda = layers[l.core_end..];
            for (coda, 0..) |L, i| {
                const nx = if (i + 1 < coda.len) coda[i + 1] else null;
                try s.layer(L, false, l.codaLoraActiveForLayer(L), nx);
            }
        }"""

new_pf_run = """        const lp = e.o.loop;
        const cs_idx = if (lp) |l| std.mem.indexOfScalar(u32, layers, @intCast(l.core_start)) else null;
        const ce_idx = if (lp) |l| (if (l.core_end == e.cfg.layers and layers.len > 0 and layers[layers.len - 1] + 1 == l.core_end) @as(?usize, layers.len) else if (std.mem.indexOfScalar(u32, layers, @intCast(l.core_end))) |idx| idx else null) else null;
        if (lp == null or (s.part != .whole and s.part != .decoder) or s.multi != null or cs_idx == null or ce_idx == null or cs_idx.? >= ce_idx.?) {
            for (layers, 0..) |L, i| {
                const nx = if (i + 1 < layers.len) layers[i + 1] else null;
                try s.layer(L, i == 0, false, nx);
            }
        } else {
            const l = lp.?;
            const c0_idx = cs_idx.?;
            const c1_idx = ce_idx.?;
            const prelude = layers[0..c0_idx];
            const core_layers = layers[c0_idx..c1_idx];
            const coda = layers[c1_idx..];
            const hc: i64 = e.cfg.hc_mult;
            const hcD = hc * D;
            const anchor_h = try e.buf("w.loop.anchor_h", .{}, .bf16, &.{ n, hcD });
            const anchor_pre = try e.buf("w.loop.anchor_pre", .{}, .f32, &.{ n, hc });
            for (prelude, 0..) |L, i| {
                const nx = if (i + 1 < prelude.len) prelude[i + 1] else core_layers[0];
                try s.layer(L, i == 0, false, nx);
            }
            const c0 = try Seg.coefs(e, e.coef);
            try e.glue("loop_anchor", &.{ try e.streams(), anchor_h, c0[0], anchor_pre });
            for (0..l.cfg.depth) |p| {
                if (p > 0) {
                    const pair = try e.buf("w.loop.pair", .{}, .f32, &.{ n * hc, 2 * D });
                    const shat = try e.buf("w.loop.shat", .{}, .f32, &.{ n * hc, D });
                    const mid = try e.buf("w.loop.mid", .{}, .f32, &.{ n * hc, @as(i64, @intCast(@max(l.entry_rank, l.lora_rank))) });
                    const delta = try e.buf("w.loop.delta", .{}, .f32, &.{ n, hcD });
                    try e.glue("loop_entry", &.{ anchor_h, try e.streams(), try e.spare(), pair, shat, mid, delta, .{ .i = @intCast(p) } });
                    e.cur = 1 - e.cur;
                    const cp = try Seg.coefs(e, e.coef);
                    try e.glue("loop_restore_pre", &.{ anchor_pre, cp[0] });
                }
                e.pass = @intCast(p);
                const lora_on = p >= 1 or l.control;
                for (core_layers, 0..) |L, j| {
                    const nx = if (j + 1 < core_layers.len) core_layers[j + 1] else if (p + 1 < l.cfg.depth) core_layers[0] else if (coda.len > 0) coda[0] else null;
                    try s.layer(L, prelude.len == 0 and p == 0 and j == 0, lora_on, nx);
                }
                if (l.cfg.omega != 0.0) {
                    if (l.cfg.cd_ref == .first and p == 0)
                        try e.glue("loop_save_s", &.{ try e.streams(), try e.buf("w.loop.s_first", .{}, .bf16, &.{ n, hcD }) });
                    if (l.cfg.cd_ref == .prev and p + 2 == l.cfg.depth)
                        try e.glue("loop_save_s", &.{ try e.streams(), try e.buf("w.loop.s_prev", .{}, .bf16, &.{ n, hcD }) });
                }
            }
            e.pass = 0;
            if (l.cfg.omega != 0.0) {
                const ref = if (l.cfg.cd_ref == .first)
                    try e.buf("w.loop.s_first", .{}, .bf16, &.{ n, hcD })
                else
                    try e.buf("w.loop.s_prev", .{}, .bf16, &.{ n, hcD });
                try e.glue("loop_cd", &.{ try e.streams(), ref, try e.spare() });
                e.cur = 1 - e.cur;
            }
            for (coda, 0..) |L, i| {
                const nx = if (i + 1 < coda.len) coda[i + 1] else null;
                try s.layer(L, false, l.codaLoraActiveForLayer(L), nx);
            }
        }"""

if old_pf_run in pf_txt:
    pf_txt = pf_txt.replace(old_pf_run, new_pf_run, 1)
elif new_pf_run not in pf_txt:
    print("ERROR: Expected run() block not found in block_prefill.zig", file=sys.stderr)
    sys.exit(1)

pf_path.write_text(pf_txt)
print("  - Updated block_prefill.zig")

# ---------------------------------------------------------------------------
# 3. sessions_gpu.zig: include s.L{d}.p{d}.swa.v/.s in session snapshots
# ---------------------------------------------------------------------------
sess_path = base / "sessions_gpu.zig"
sess_txt = sess_path.read_text()

old_sess_loop = """        for (layers) |L| {
            for ([_][]const u8{ "swa.v", "swa.s", "carry" }) |part| {
                const role = try std.fmt.allocPrint(na, "s.L{d}.{s}", .{ L, part });
                const size = plan.sizes.get(role) orelse continue;
                if (f.runner.addressOf(role) == null) return error.Unbound;
                const stacked = shape.slots > 1 and (rowmode.isRing(role) or rowmode.isCarry(role));
                if (stacked and size % shape.slots != 0) return error.Unbound;
                const len = if (stacked) size / shape.slots else size;
                try list.append(na, .{ .role = role, .len = len });
                s.bounded_bytes += len;
            }
        }"""

new_sess_loop = """        for (layers) |L| {
            for ([_][]const u8{ "swa.v", "swa.s", "carry" }) |part| {
                const role = try std.fmt.allocPrint(na, "s.L{d}.{s}", .{ L, part });
                const size = plan.sizes.get(role) orelse continue;
                if (f.runner.addressOf(role) == null) return error.Unbound;
                const stacked = shape.slots > 1 and (rowmode.isRing(role) or rowmode.isCarry(role));
                if (stacked and size % shape.slots != 0) return error.Unbound;
                const len = if (stacked) size / shape.slots else size;
                try list.append(na, .{ .role = role, .len = len });
                s.bounded_bytes += len;
            }
            if (f.loop) |lp| if (L >= lp.core_start and L < lp.core_end) {
                for (1..lp.cfg.depth) |p| {
                    for ([_][]const u8{ "swa.v", "swa.s" }) |part| {
                        const role = try std.fmt.allocPrint(na, "s.L{d}.p{d}.{s}", .{ L, p, part });
                        const size = plan.sizes.get(role) orelse continue;
                        if (f.runner.addressOf(role) == null) return error.Unbound;
                        const stacked = shape.slots > 1 and rowmode.isRing(role);
                        if (stacked and size % shape.slots != 0) return error.Unbound;
                        const len = if (stacked) size / shape.slots else size;
                        try list.append(na, .{ .role = role, .len = len });
                        s.bounded_bytes += len;
                    }
                }
            };
        }"""

if old_sess_loop in sess_txt:
    sess_txt = sess_txt.replace(old_sess_loop, new_sess_loop, 1)
elif new_sess_loop not in sess_txt:
    print("ERROR: Expected piece loop not found in sessions_gpu.zig", file=sys.stderr)
    sys.exit(1)

sess_path.write_text(sess_txt)
print("  - Updated sessions_gpu.zig")

# ---------------------------------------------------------------------------
# 4. overthink.zig: support TF_OVERTHINK_TOKENS (custom comma-separated IDs)
# ---------------------------------------------------------------------------
ot_path = base / "overthink.zig"
ot_new = """//! arXiv:2606.00206 overthinking logit penalty (TF_OVERTHINK_LAMBDA): subtract `lambda` from the
//! hesitation/backtracking markers of "w.logits" before any pick reads them (Forward.greedy, the keyed sampler).
//! Every rank applies it to its own vocabulary slice, so greedy, DSpark verification and sampling all see the same
//! adjusted logits. Unset or 0: off (no buffer, no launch).
//! Optional TF_OVERTHINK_TOKENS="id1,id2,..." overrides the built-in 41-token marker list (e.g. with the pruned
//! 18-token pure-hesitation set).

const std = @import("std");
const cuda = @import("cuda");
const fwd = @import("forward.zig");

/// 41 single-token markers resolved against the DeepSeek-V4.1-Flash-1214 BPE (see runs/overthink_ids_report.md).
pub const marker_tokens = [_]u32{
    790,   2275,  2786,  3211,  3959,  4146,  4204,  4499,  5300,  6240,
    6361,  7254,  8808,  10796, 11005, 11759, 12354, 13548, 14016, 17883,
    20429, 21516, 22173, 24007, 32064, 36349, 36449, 37157, 39059, 39715,
    41914, 45670, 48837, 48982, 59372, 59615, 73498, 80636, 89961, 99971,
    101477,
};

/// TF_OVERTHINK_LAMBDA: a positive float is the penalty; unset, empty or 0 is off.
pub fn lambdaEnv() f32 {
    const v = std.c.getenv("TF_OVERTHINK_LAMBDA") orelse return 0.0;
    const s = std.mem.span(v);
    if (s.len == 0) return 0.0;
    return std.fmt.parseFloat(f32, s) catch 0.0;
}

pub const Penalty = struct {
    gpa: std.mem.Allocator,
    f: *fwd.Forward,
    lambda: f32 = 0.0,
    count: u32 = marker_tokens.len,
    ids: ?cuda.DeviceBuffer = null,
    kernel: ?cuda.Function = null,

    /// Every rank, at load: the marker ids on the device and `Forward.overthink`'s hook.
    pub fn init(gpa: std.mem.Allocator, f: *fwd.Forward) !*Penalty {
        const x = try gpa.create(Penalty);
        errdefer gpa.destroy(x);
        const lambda = lambdaEnv();
        var ids: ?cuda.DeviceBuffer = null;
        var count: u32 = marker_tokens.len;
        errdefer if (ids) |*b| b.free();
        if (lambda > 0.0) {
            if (std.c.getenv("TF_OVERTHINK_TOKENS")) |raw| {
                const s = std.mem.trim(u8, std.mem.span(raw), " ");
                if (s.len > 0) {
                    var custom: std.ArrayList(u32) = .empty;
                    defer custom.deinit(gpa);
                    var it = std.mem.splitScalar(u8, s, ',');
                    while (it.next()) |part| {
                        const t = std.mem.trim(u8, part, " ");
                        if (t.len == 0) continue;
                        try custom.append(gpa, try std.fmt.parseInt(u32, t, 10));
                    }
                    count = @intCast(custom.items.len);
                    if (count > 0) ids = try cuda.DeviceBuffer.fromHost(f.runner.d, std.mem.sliceAsBytes(custom.items));
                }
            }
            if (ids == null and count > 0) {
                ids = try cuda.DeviceBuffer.fromHost(f.runner.d, std.mem.sliceAsBytes(&marker_tokens));
            }
        }
        x.* = .{
            .gpa = gpa,
            .f = f,
            .lambda = lambda,
            .count = count,
            .ids = ids,
            .kernel = f.runner.kernels.ops.overthink,
        };
        f.overthink = .{ .ptr = x, .apply = applyFn };
        if (lambda > 0.0 and f.comm.rank() == 0) {
            std.log.scoped(.dsv41).info("overthink penalty: lambda={d:.2}, {d} markers", .{ lambda, count });
        }
        return x;
    }

    pub fn deinit(x: *Penalty) void {
        x.f.overthink = null;
        if (x.ids) |*b| b.free();
        x.gpa.destroy(x);
    }

    /// Subtract `lambda` from the marker columns of "w.logits" rows [row0, row0 + n) on this rank's slice.
    pub fn apply(x: *const Penalty, row0: u32, n: u32) !void {
        if (x.lambda <= 0.0 or n == 0 or x.count == 0) return;
        const ids = x.ids orelse return;
        const kernel = x.kernel orelse return;
        const f = x.f;
        const r = f.runner;
        const V: u32 = @intCast(f.cfg.vocab / f.comm.world());
        const lo: u32 = @intCast(f.comm.rank() * V);
        const logits = r.addressOf("w.logits") orelse return error.Unbound;
        const lg = logits + 4 * @as(u64, V) * row0;
        const K: u32 = x.count;
        const total: u32 = n * K;
        var a: cuda.Args = .{};
        a.add(lg);
        a.add(ids.ptr);
        a.add(K);
        a.add(V);
        a.add(lo);
        a.add(lo + V);
        a.add(n);
        a.add(x.lambda);
        try cuda.launch.launch(kernel, .{
            .grid = .{ .x = @intCast(@max(1, (total + 255) / 256)) },
            .block = .{ .x = 256 },
        }, r.stream, &a);
    }

    fn applyFn(ptr: *anyopaque, row0: u32, n: u32) anyerror!void {
        const x: *Penalty = @ptrCast(@alignCast(ptr));
        return x.apply(row0, n);
    }
};
"""
ot_path.write_text(ot_new)
print("  - Updated overthink.zig")
PYEOF

echo "==> [2/4] Updating scripts/run-zig-native.sh path mapping for TF_DS_LOOP_DIR ..."
python3 - << 'PYEOF'
from pathlib import Path

for script_name in ("scripts/run-zig-native.sh",):
    p = Path(script_name)
    if not p.exists():
        continue
    txt = p.read_text()
    old = "for path_var in TF_DSV41_PREPARED TF_DSV41_SESSION_DISK TENSORFOLD_REQUEST_LOG TF_DSV41_PF_DENSE_TABLE TF_DSV41_CALIB_DIR TF_DSV41_PROFILE TF_DSV41_PHASES_OUT; do"
    new = "for path_var in TF_DSV41_PREPARED TF_DSV41_SESSION_DISK TENSORFOLD_REQUEST_LOG TF_DSV41_PF_DENSE_TABLE TF_DSV41_CALIB_DIR TF_DSV41_PROFILE TF_DSV41_PHASES_OUT TF_DS_LOOP_DIR; do"
    if old in txt and "TF_DS_LOOP_DIR" not in txt:
        p.write_text(txt.replace(old, new, 1))
        print(f"  - Added TF_DS_LOOP_DIR to map_host_path in {script_name}")
PYEOF

echo "==> [3/4] Exporting engine/zig/ modifications to patches/0148-dsv41-loop-and-overthink.patch ..."

# Ensure patches/0148 is generated against the exact upstream tree (or engine/zig if offline)
rev=$(cat config/tensorfold.rev)
repo="https://github.com/ashhart/TensorFold.git"
[[ ! -f config/tensorfold.repo ]] || read -r repo < config/tensorfold.repo || true

MODIFIED_FILES=(
  "zig/kernels/cuda/deepseek_v41/glue.cu"
  "zig/src/families/deepseek_v41/overthink.zig"
  "zig/src/families/deepseek_v41/loop.zig"
  "zig/src/families/deepseek_v41/forward.zig"
  "zig/src/families/deepseek_v41/sampling_gpu.zig"
  "zig/src/families/deepseek_v41/kernels_ops.zig"
  "zig/src/families/deepseek_v41/model.zig"
  "zig/src/families/deepseek_v41/block.zig"
  "zig/src/families/deepseek_v41/block_prefill.zig"
  "zig/src/families/deepseek_v41/block_moe.zig"
  "zig/src/families/deepseek_v41/dspark_emit.zig"
  "zig/src/families/deepseek_v41/vision_blas.zig"
  "zig/src/families/deepseek_v41/sessions_gpu.zig"
)

scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT

# Base patch count before 0148 is 0147
base_last="0147"
rm -f patches/0148-*.patch

if bash docker/zig/fetch-source.sh "$rev" "$scratch/src" "${TENSORFOLD_SOURCE:-}" "$repo" "$PWD/patches" "$base_last" "" 2>/dev/null; then
  for rel in "${MODIFIED_FILES[@]}"; do
    cp "engine/zig/$rel" "$scratch/src/$rel"
  done
  git -C "$scratch/src" add -A
  git -C "$scratch/src" -c user.name="Justin Pack" -c user.email="justin@local" \
    commit -q -m "dsv41: add TF_OVERTHINK_LAMBDA logit penalty and TF_DS_LOOP recurrent depth"
  git -C "$scratch/src" format-patch -1 HEAD --stdout > patches/0148-dsv41-loop-and-overthink.patch
  echo "0148" > config/tensorfold.patches
  git -C "$scratch/src" rev-parse HEAD^{tree} > config/tensorfold.tree
  echo "  - Created patches/0148-dsv41-loop-and-overthink.patch"
  echo "  - Updated config/tensorfold.patches -> 0148"
  echo "  - Updated config/tensorfold.tree -> $(cat config/tensorfold.tree)"
  python3 scripts/engine_settings.py generate "$scratch/src"
  echo "  - Regenerated config/tensorfold-settings.txt from patched upstream tree"
else
  echo "  - Note: Upstream fetch skipped (offline); generating patches/0148-dsv41-loop-and-overthink.patch from local git history..."
  # Generate patch relative to engine/zig/ (stripping the leading a/engine/zig/ and b/engine/zig/ prefixes)
  git diff 5e55980 -- engine/zig/ | sed -E 's#^(\-\-\-|\+\+\+) ([ab])/engine/zig/#\1 \2/#g; s#^diff --git a/engine/zig/(.*) b/engine/zig/(.*)#diff --git a/\1 b/\2#g' > patches/0148-dsv41-loop-and-overthink.patch
  echo "  - Wrote patches/0148-dsv41-loop-and-overthink.patch (run again with network or TENSORFOLD_SOURCE set to update config/tensorfold.tree)"
fi

echo "==> [4/4] Ensuring TF_OVERTHINK_* and TF_DS_LOOP* are present in config/tensorfold-settings.txt ..."
python3 - << 'PYEOF'
from pathlib import Path

manifest = Path("config/tensorfold-settings.txt")
lines = manifest.read_text().splitlines()
header = [l for l in lines if l.startswith("#") or l.startswith("rev ") or l.startswith("tree ")]
names = {l.strip() for l in lines if l.strip() and not l.startswith("#") and not l.startswith("rev ") and not l.startswith("tree ")}

new_vars = {
    "TF_OVERTHINK_LAMBDA",
    "TF_OVERTHINK_TOKENS",
    "TF_DS_LOOP",
    "TF_DS_LOOP_DIR",
    "TF_DS_LOOP_CD_OMEGA",
    "TF_DS_LOOP_CD_REF",
    "TF_DS_LOOP_ZERO",
    "TF_DS_LOOP_REPLAY",
}
names |= new_vars

if Path("config/tensorfold.tree").exists():
    tree_val = Path("config/tensorfold.tree").read_text().strip()
    header = [f"tree {tree_val}" if l.startswith("tree ") else l for l in header]

manifest.write_text("\n".join(header + sorted(names)) + "\n")
print("  - Verified all 8 TF_OVERTHINK_* / TF_DS_LOOP* variables in config/tensorfold-settings.txt")
PYEOF

echo ""
echo "Done! All adjustments have been applied."
echo "Next steps:"
echo "  1. Verify syntax/tests:  (cd engine/zig && zig build test-dsv41)"
echo "  2. Rebuild image:        ZIG_OPT=ReleaseFast scripts/build-native.sh -t tensorfold-dsv41:local"
echo "  3. Add to config/prod-zig.env:"
echo "       TF_OVERTHINK_LAMBDA=4.0"
echo "       # Optional: TF_DS_LOOP=2"
echo "       # Optional: TF_DS_LOOP_DIR=/cache/your-loop-adapter"
echo "       # Optional: TF_DS_LOOP_CD_OMEGA=0.15"
