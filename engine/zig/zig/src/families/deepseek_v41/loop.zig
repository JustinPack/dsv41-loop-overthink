//! DeepSeek-V4.1-Flash recurrent-depth loop adapter (`sushi-dsv41-loop-v1`, e.g. R5-A@300 / R4-B'@200)
//! and LoopCD-Hidden runtime state, TP2 weight sharding, and GPU helpers, ported to the emitter architecture
//! (block.zig / forward.zig).
//!
//! Environment switches (must match across ranks; off by default for bit-exact stock behavior):
//!   TF_DS_LOOP            Total core passes T (0 or 1 = stock off; 2 = R5-A 2-pass; 3 = 3-pass; max 4).
//!   TF_DS_LOOP_DIR        Directory holding loop.json, entry.safetensors, core/adapter.safetensors,
//!                         and coda/adapter.safetensors.
//!   TF_DS_LOOP_CD_OMEGA   LoopCD-Hidden strength omega (f32, default 0.0; 0.15 calibrated for EXL3).
//!   TF_DS_LOOP_CD_REF     Reference pass for LoopCD: "prev" (s_{T-2}, default) or "first" (s_0).
//!   TF_DS_LOOP_ZERO       "1" zeroes entry gates (gs, gm) and all LoRA-B weights for Gate 0B identity check.
//!   TF_DS_LOOP_REPLAY     "1" keeps CED bounded replay during prefill (default 0).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const fwd = @import("forward.zig");
const Config = @import("config.zig").Config;
const vision_blas = @import("vision_blas.zig");

pub const entry_eps: f32 = 1e-6;
pub const max_depth: usize = 4;
pub const max_layers: usize = 64;
pub const tile_rows: usize = 128;

pub const CdRef = enum { prev, first };

pub const LoraKind = enum(u8) { wq_a, wkv, wq_b, wo_a, wo_b, w1, w3, w2 };

pub const EnvConfig = struct {
    depth: usize = 1,
    dir: ?[]const u8 = null,
    omega: f32 = 0.0,
    cd_ref: CdRef = .prev,
    zero: bool = false,
    replay: bool = false,

    pub fn enabled(self: EnvConfig) bool {
        return self.depth > 1;
    }

    pub fn fromEnv() EnvConfig {
        var cfg: EnvConfig = .{};
        if (std.c.getenv("TF_DS_LOOP")) |v| {
            const s = std.mem.span(v);
            cfg.depth = std.fmt.parseInt(usize, s, 10) catch 1;
        }
        if (std.c.getenv("TF_DS_LOOP_DIR")) |v| {
            const s = std.mem.span(v);
            if (s.len > 0) cfg.dir = s;
        }
        if (std.c.getenv("TF_DS_LOOP_CD_OMEGA")) |v| {
            const s = std.mem.span(v);
            cfg.omega = std.fmt.parseFloat(f32, s) catch 0.0;
        }
        if (std.c.getenv("TF_DS_LOOP_CD_REF")) |v| {
            const s = std.mem.span(v);
            if (std.mem.eql(u8, s, "first")) cfg.cd_ref = .first else cfg.cd_ref = .prev;
        }
        if (std.c.getenv("TF_DS_LOOP_ZERO")) |v| {
            const s = std.mem.span(v);
            cfg.zero = std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
        }
        if (std.c.getenv("TF_DS_LOOP_REPLAY")) |v| {
            const s = std.mem.span(v);
            cfg.replay = std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
        }
        return cfg;
    }
};

pub const Pair = struct {
    a: u64 = 0, // fp32 [in_dim, rank]
    b: u64 = 0, // fp32 [rank, out_dim]
    in_dim: u32 = 0,
    out_dim: u32 = 0,
    rank: u32 = 0,
};

pub const EntryWeights = struct {
    gs: u64 = 0, // fp32 [hc, D]
    gm: u64 = 0, // fp32 [hc, D]
    a: u64 = 0, // fp32 [2*D, entry_rank]
    b: u64 = 0, // fp32 [entry_rank, D]
    rank: u32 = 0,
    is_zero: bool = false,
};

pub const LayerLora = struct {
    wq_a: ?Pair = null,
    wq_b: ?Pair = null,
    wkv: ?Pair = null,
    wo_a: [4]?Pair = @splat(null),
    wo_a_groups: u32 = 0,
    wo_b: ?Pair = null,
    w1: ?Pair = null,
    w3: ?Pair = null,
    w2: ?Pair = null,
};

pub const State = struct {
    gpa: std.mem.Allocator,
    cfg: EnvConfig,
    core_start: usize,
    core_end: usize,
    trained_passes: usize,
    entry_rank: usize,
    lora_rank: usize,
    lora_scale: f32,
    control: bool,

    entries: [max_depth]EntryWeights = @splat(.{}),
    layers: [max_layers]?LayerLora = @splat(null),
    buffers: std.ArrayList(cuda.DeviceBuffer) = .empty,
    weight_bytes: u64 = 0,
    blas: vision_blas.Blas,

    /// Opens and shards the loop adapter if TF_DS_LOOP > 1; returns null when disabled (stock).
    pub fn open(gpa: std.mem.Allocator, io: std.Io, f: *fwd.Forward) !?*State {
        const cfg = EnvConfig.fromEnv();
        if (!cfg.enabled()) return null;
        if (cfg.depth > max_depth) return error.UnsupportedLoopDepth;
        const dir = cfg.dir orelse {
            std.log.err("dsv41-loop: TF_DS_LOOP={d} requires TF_DS_LOOP_DIR", .{cfg.depth});
            return error.MissingLoopDir;
        };

        const st = try gpa.create(State);
        errdefer gpa.destroy(st);
        st.* = .{
            .gpa = gpa,
            .cfg = cfg,
            .core_start = 0,
            .core_end = 0,
            .trained_passes = 0,
            .entry_rank = 0,
            .lora_rank = 0,
            .lora_scale = 2.0,
            .control = false,
            .blas = try vision_blas.Blas.open(),
        };
        errdefer st.deinit();

        var host_arena = std.heap.ArenaAllocator.init(gpa);
        defer host_arena.deinit();
        const ha = host_arena.allocator();

        const meta_path = try std.fs.path.join(ha, &.{ dir, "loop.json" });
        const meta_text = try std.Io.Dir.cwd().readFileAlloc(io, meta_path, ha, .limited(1 << 20));
        const parsed = try std.json.parseFromSliceLeaky(std.json.Value, ha, meta_text, .{});
        if (parsed != .object) return error.BadLoopConfig;
        const obj = parsed.object;
        const core_arr = (obj.get("core") orelse return error.BadLoopConfig).array.items;
        if (core_arr.len != 2) return error.BadLoopConfig;
        st.core_start = @intCast(core_arr[0].integer);
        st.core_end = @intCast(core_arr[1].integer);
        st.trained_passes = @intCast((obj.get("passes") orelse return error.BadLoopConfig).integer);
        st.entry_rank = @intCast((obj.get("entry_rank") orelse return error.BadLoopConfig).integer);
        st.lora_rank = @intCast((obj.get("lora_rank") orelse return error.BadLoopConfig).integer);
        const hidden: usize = @intCast((obj.get("hidden") orelse return error.BadLoopConfig).integer);
        const hc_mult: usize = @intCast((obj.get("hc_mult") orelse return error.BadLoopConfig).integer);
        if (obj.get("lora_scale")) |sv| {
            st.lora_scale = switch (sv) {
                .float => |x| @floatCast(x),
                .integer => |i| @floatFromInt(i),
                else => return error.BadLoopConfig,
            };
        }
        if (obj.get("control")) |cv| {
            if (cv == .bool) st.control = cv.bool;
        }
        const c = f.cfg;
        if (hidden != c.hidden or hc_mult != c.hc_mult or st.core_end > c.layers or st.core_start >= st.core_end) {
            return error.LoopShapeMismatch;
        }
        if (st.trained_passes < 2 or st.trained_passes > max_depth) return error.BadLoopConfig;

        const d = f.runner.d;
        const rank: usize = f.comm.rank();
        const world: usize = f.comm.world();

        // entry.safetensors
        const entry_path = try std.fs.path.join(ha, &.{ dir, "entry.safetensors" });
        var ef = try core.safetensors.File.open(gpa, io, entry_path);
        defer ef.close(io);
        var kb: [128]u8 = undefined;
        for (1..st.trained_passes) |q| {
            const gs_t = ef.get(try std.fmt.bufPrint(&kb, "entry.p{d}.gs", .{q})) orelse return error.MissingLoopTensor;
            const gm_t = ef.get(try std.fmt.bufPrint(&kb, "entry.p{d}.gm", .{q})) orelse return error.MissingLoopTensor;
            const a_t = ef.get(try std.fmt.bufPrint(&kb, "entry.p{d}.a", .{q})) orelse return error.MissingLoopTensor;
            const b_t = ef.get(try std.fmt.bufPrint(&kb, "entry.p{d}.b", .{q})) orelse return error.MissingLoopTensor;
            if (!gs_t.is(.f32, &.{ c.hc_mult, c.hidden }) or !gm_t.is(.f32, &.{ c.hc_mult, c.hidden }) or
                !a_t.is(.f32, &.{ 2 * c.hidden, st.entry_rank }) or !b_t.is(.f32, &.{ st.entry_rank, c.hidden }))
            {
                return error.LoopShapeMismatch;
            }
            const gs_zero = cfg.zero or isAllZeroF32(gs_t.bytes);
            const gm_zero = cfg.zero or isAllZeroF32(gm_t.bytes);
            st.entries[q] = .{
                .gs = try st.uploadBytes(d, gs_t.bytes, cfg.zero),
                .gm = try st.uploadBytes(d, gm_t.bytes, cfg.zero),
                .a = try st.uploadBytes(d, a_t.bytes, false),
                .b = try st.uploadBytes(d, b_t.bytes, false),
                .rank = @intCast(st.entry_rank),
                .is_zero = gs_zero and gm_zero,
            };
        }

        const core_layers = try resolveLayers(ha, obj, "core", st.core_start, st.core_end);
        const coda_layers = try resolveLayers(ha, obj, "coda", st.core_end, c.layers);
        const core_cnt = try st.loadAdapterPart(io, d, ha, dir, "core", core_layers, c, rank, world);
        const coda_cnt = try st.loadAdapterPart(io, d, ha, dir, "coda", coda_layers, c, rank, world);

        std.log.scoped(.dsv41).info(
            "dsv41-loop: rank {d}/{d} loaded {s} (depth={d} core=[{d},{d}) core_lora={d} coda_lora={d} scale={d:.2} omega={d:.3} ref={s} zero={} adapter={d:.1} MiB)",
            .{ rank, world, dir, cfg.depth, st.core_start, st.core_end, core_cnt, coda_cnt, st.lora_scale, cfg.omega, @tagName(cfg.cd_ref), cfg.zero, @as(f64, @floatFromInt(st.weight_bytes)) / (1024.0 * 1024.0) },
        );
        return st;
    }

    pub fn deinit(st: *State) void {
        for (st.buffers.items) |*b| b.free();
        st.buffers.deinit(st.gpa);
        st.blas.close();
        const gpa = st.gpa;
        st.* = undefined;
        gpa.destroy(st);
    }

    fn uploadBytes(st: *State, d: *const cuda.Driver, raw: []const u8, zero_out: bool) !u64 {
        const tmp = try st.gpa.alloc(u8, raw.len);
        defer st.gpa.free(tmp);
        if (zero_out) @memset(tmp, 0) else @memcpy(tmp, raw);
        var buf = try cuda.DeviceBuffer.alloc(d, tmp.len);
        errdefer buf.free();
        try buf.upload(0, tmp);
        try st.buffers.append(st.gpa, buf);
        st.weight_bytes += tmp.len;
        return buf.ptr;
    }

    fn uploadColShardF32(st: *State, d: *const cuda.Driver, raw: []const u8, rows: usize, total_cols: usize, col0: usize, col_n: usize, zero_out: bool) !u64 {
        const out_bytes = rows * col_n * 4;
        const tmp = try st.gpa.alloc(u8, out_bytes);
        defer st.gpa.free(tmp);
        if (zero_out) {
            @memset(tmp, 0);
        } else {
            for (0..rows) |r| {
                const src_off = (r * total_cols + col0) * 4;
                const dst_off = r * col_n * 4;
                @memcpy(tmp[dst_off..][0 .. col_n * 4], raw[src_off..][0 .. col_n * 4]);
            }
        }
        var buf = try cuda.DeviceBuffer.alloc(d, tmp.len);
        errdefer buf.free();
        try buf.upload(0, tmp);
        try st.buffers.append(st.gpa, buf);
        st.weight_bytes += tmp.len;
        return buf.ptr;
    }

    fn uploadRowShardF32(st: *State, d: *const cuda.Driver, raw: []const u8, row0: usize, row_n: usize, cols: usize, zero_out: bool) !u64 {
        const start = row0 * cols * 4;
        const len = row_n * cols * 4;
        return st.uploadBytes(d, raw[start..][0..len], zero_out);
    }

    fn loadAdapterPart(
        st: *State,
        io: std.Io,
        d: *const cuda.Driver,
        ha: std.mem.Allocator,
        dir: []const u8,
        part: []const u8,
        layers: []const usize,
        c: *const Config,
        rank: usize,
        world: usize,
    ) !usize {
        const path = try std.fs.path.join(ha, &.{ dir, part, "adapter.safetensors" });
        var f = try core.safetensors.File.open(st.gpa, io, path);
        defer f.close(io);

        const r = st.lora_rank;
        const wq_b_out_total = c.heads * c.head_dim;
        const wq_b_out_local = wq_b_out_total / world;
        const wo_a_g_local = c.o_groups / world;
        const wo_a_in = (c.heads / c.o_groups) * c.head_dim;
        const wo_b_in_total = c.o_groups * c.o_lora;
        const wo_b_in_local = wo_b_in_total / world;
        const inter_total = c.expert_width;
        const inter_local = inter_total / world;
        const zero_b = st.cfg.zero;

        var ka: [160]u8 = undefined;
        var kb: [160]u8 = undefined;
        var loaded: usize = 0;
        for (layers) |li| {
            var ll: LayerLora = .{ .wo_a_groups = @intCast(wo_a_g_local) };
            {
                const ta = f.get(try std.fmt.bufPrint(&ka, "blocks.{d}.attn.linears.wq_a.lora_a", .{li})) orelse return error.MissingLoopTensor;
                const tb = f.get(try std.fmt.bufPrint(&kb, "blocks.{d}.attn.linears.wq_a.lora_b", .{li})) orelse return error.MissingLoopTensor;
                if (!ta.is(.f32, &.{ c.hidden, r }) or !tb.is(.f32, &.{ r, c.q_lora })) return error.LoopShapeMismatch;
                ll.wq_a = .{ .a = try st.uploadBytes(d, ta.bytes, false), .b = try st.uploadBytes(d, tb.bytes, zero_b), .in_dim = @intCast(c.hidden), .out_dim = @intCast(c.q_lora), .rank = @intCast(r) };
            }
            {
                const ta = f.get(try std.fmt.bufPrint(&ka, "blocks.{d}.attn.linears.wkv.lora_a", .{li})) orelse return error.MissingLoopTensor;
                const tb = f.get(try std.fmt.bufPrint(&kb, "blocks.{d}.attn.linears.wkv.lora_b", .{li})) orelse return error.MissingLoopTensor;
                if (!ta.is(.f32, &.{ c.hidden, r }) or !tb.is(.f32, &.{ r, c.head_dim })) return error.LoopShapeMismatch;
                ll.wkv = .{ .a = try st.uploadBytes(d, ta.bytes, false), .b = try st.uploadBytes(d, tb.bytes, zero_b), .in_dim = @intCast(c.hidden), .out_dim = @intCast(c.head_dim), .rank = @intCast(r) };
            }
            {
                const ta = f.get(try std.fmt.bufPrint(&ka, "blocks.{d}.attn.linears.wq_b.lora_a", .{li})) orelse return error.MissingLoopTensor;
                const tb = f.get(try std.fmt.bufPrint(&kb, "blocks.{d}.attn.linears.wq_b.lora_b", .{li})) orelse return error.MissingLoopTensor;
                if (!ta.is(.f32, &.{ c.q_lora, r }) or !tb.is(.f32, &.{ r, wq_b_out_total })) return error.LoopShapeMismatch;
                ll.wq_b = .{
                    .a = try st.uploadBytes(d, ta.bytes, false),
                    .b = try st.uploadColShardF32(d, tb.bytes, r, wq_b_out_total, rank * wq_b_out_local, wq_b_out_local, zero_b),
                    .in_dim = @intCast(c.q_lora),
                    .out_dim = @intCast(wq_b_out_local),
                    .rank = @intCast(r),
                };
            }
            for (0..wo_a_g_local) |lg| {
                const gg = rank * wo_a_g_local + lg;
                const ta = f.get(try std.fmt.bufPrint(&ka, "blocks.{d}.attn.linears.wo_a.g{d}.lora_a", .{ li, gg })) orelse return error.MissingLoopTensor;
                const tb = f.get(try std.fmt.bufPrint(&kb, "blocks.{d}.attn.linears.wo_a.g{d}.lora_b", .{ li, gg })) orelse return error.MissingLoopTensor;
                if (!ta.is(.f32, &.{ wo_a_in, r }) or !tb.is(.f32, &.{ r, c.o_lora })) return error.LoopShapeMismatch;
                ll.wo_a[lg] = .{
                    .a = try st.uploadBytes(d, ta.bytes, false),
                    .b = try st.uploadBytes(d, tb.bytes, zero_b),
                    .in_dim = @intCast(wo_a_in),
                    .out_dim = @intCast(c.o_lora),
                    .rank = @intCast(r),
                };
            }
            {
                const ta = f.get(try std.fmt.bufPrint(&ka, "blocks.{d}.attn.linears.wo_b.lora_a", .{li})) orelse return error.MissingLoopTensor;
                const tb = f.get(try std.fmt.bufPrint(&kb, "blocks.{d}.attn.linears.wo_b.lora_b", .{li})) orelse return error.MissingLoopTensor;
                if (!ta.is(.f32, &.{ wo_b_in_total, r }) or !tb.is(.f32, &.{ r, c.hidden })) return error.LoopShapeMismatch;
                ll.wo_b = .{
                    .a = try st.uploadRowShardF32(d, ta.bytes, rank * wo_b_in_local, wo_b_in_local, r, false),
                    .b = try st.uploadBytes(d, tb.bytes, zero_b),
                    .in_dim = @intCast(wo_b_in_local),
                    .out_dim = @intCast(c.hidden),
                    .rank = @intCast(r),
                };
            }
            {
                const ta = f.get(try std.fmt.bufPrint(&ka, "blocks.{d}.ffn.shared_experts.w1.lora_a", .{li})) orelse return error.MissingLoopTensor;
                const tb = f.get(try std.fmt.bufPrint(&kb, "blocks.{d}.ffn.shared_experts.w1.lora_b", .{li})) orelse return error.MissingLoopTensor;
                if (!ta.is(.f32, &.{ c.hidden, r }) or !tb.is(.f32, &.{ r, inter_total })) return error.LoopShapeMismatch;
                ll.w1 = .{
                    .a = try st.uploadBytes(d, ta.bytes, false),
                    .b = try st.uploadColShardF32(d, tb.bytes, r, inter_total, rank * inter_local, inter_local, zero_b),
                    .in_dim = @intCast(c.hidden),
                    .out_dim = @intCast(inter_local),
                    .rank = @intCast(r),
                };
            }
            {
                const ta = f.get(try std.fmt.bufPrint(&ka, "blocks.{d}.ffn.shared_experts.w3.lora_a", .{li})) orelse return error.MissingLoopTensor;
                const tb = f.get(try std.fmt.bufPrint(&kb, "blocks.{d}.ffn.shared_experts.w3.lora_b", .{li})) orelse return error.MissingLoopTensor;
                if (!ta.is(.f32, &.{ c.hidden, r }) or !tb.is(.f32, &.{ r, inter_total })) return error.LoopShapeMismatch;
                ll.w3 = .{
                    .a = try st.uploadBytes(d, ta.bytes, false),
                    .b = try st.uploadColShardF32(d, tb.bytes, r, inter_total, rank * inter_local, inter_local, zero_b),
                    .in_dim = @intCast(c.hidden),
                    .out_dim = @intCast(inter_local),
                    .rank = @intCast(r),
                };
            }
            {
                const ta = f.get(try std.fmt.bufPrint(&ka, "blocks.{d}.ffn.shared_experts.w2.lora_a", .{li})) orelse return error.MissingLoopTensor;
                const tb = f.get(try std.fmt.bufPrint(&kb, "blocks.{d}.ffn.shared_experts.w2.lora_b", .{li})) orelse return error.MissingLoopTensor;
                if (!ta.is(.f32, &.{ inter_total, r }) or !tb.is(.f32, &.{ r, c.hidden })) return error.LoopShapeMismatch;
                ll.w2 = .{
                    .a = try st.uploadRowShardF32(d, ta.bytes, rank * inter_local, inter_local, r, false),
                    .b = try st.uploadBytes(d, tb.bytes, zero_b),
                    .in_dim = @intCast(inter_local),
                    .out_dim = @intCast(c.hidden),
                    .rank = @intCast(r),
                };
            }
            st.layers[li] = ll;
            loaded += 1;
        }
        return loaded;
    }

    pub fn entryForPass(st: *const State, pass: usize) EntryWeights {
        const slot = @min(pass, st.trained_passes - 1);
        return st.entries[slot];
    }

    pub fn coreLoraActive(st: *const State, pass: usize) bool {
        return pass >= 1 or st.control;
    }

    pub fn codaLoraActive(st: *const State) bool {
        return st.cfg.depth > 1 or st.control;
    }

    pub fn hasLayerLora(st: *const State, li: usize) bool {
        return li < max_layers and st.layers[li] != null;
    }

    pub fn codaLoraActiveForLayer(st: *const State, li: usize) bool {
        return st.codaLoraActive() and st.hasLayerLora(li);
    }

    /// WorkspaceEntry: out_h = entry(anchor_h, s_curr) over `rows` tokens (bf16 [rows, hc, D]).
    pub fn applyEntry(st: *const State, f: *fwd.Forward, pass: usize, anchor_h: u64, s_curr: u64, out_h: u64, rows: usize, pair: u64, shat: u64, mid: u64, delta: u64) !void {
        const c = f.cfg;
        const hc: usize = c.hc_mult;
        const d: usize = c.hidden;
        const row_bytes = hc * d * 2;
        const ew = st.entryForPass(pass);
        const r = f.runner;
        const k = r.kernels.others(r.stream);
        if (ew.is_zero) {
            try r.d.check(r.d.api.cuMemcpyDtoDAsync_v2(out_h, anchor_h, rows * row_bytes, r.stream.handle), "cuMemcpyDtoDAsync");
            return;
        }
        const n_hc = rows * hc;
        try k.loopEntryPrep(anchor_h, s_curr, pair, shat, n_hc, d, entry_eps);
        try st.blas.sgemm(r.stream.handle, r.scratch.?.ptr, pair, 2 * d, ew.a, ew.rank, mid, ew.rank, n_hc, ew.rank, 2 * d, 1.0, 0.0);
        try st.blas.sgemm(r.stream.handle, r.scratch.?.ptr, mid, ew.rank, ew.b, d, delta, d, n_hc, d, ew.rank, 1.0, 0.0);
        try k.loopEntryMix(anchor_h, shat, delta, ew.gs, ew.gm, out_h, rows, hc, d);
    }

    /// LoopCD-Hidden: out_h = loop_cd(final_h, ref_h, omega) over `rows` tokens.
    pub fn applyLoopCd(st: *const State, f: *fwd.Forward, final_h: u64, ref_h: u64, out_h: u64, rows: usize) !void {
        const c = f.cfg;
        const r = f.runner;
        const k = r.kernels.others(r.stream);
        try k.loopCd(final_h, ref_h, out_h, rows * c.hc_mult, c.hidden, st.cfg.omega, entry_eps);
    }

    /// dst_bf16 += bf16(lora_scale * ((x_bf16_f32 @ A) @ B)) tiled by tile_rows.
    pub fn applyLoraBf16(st: *const State, f: *fwd.Forward, x_bf16: u64, x_ld: usize, dst_bf16: u64, dst_ld: usize, pair: Pair, rows: usize, xf: u64, mid: u64, delta: u64) !void {
        const in_d: usize = pair.in_dim;
        const out_d: usize = pair.out_dim;
        const rnk: usize = pair.rank;
        const r = f.runner;
        const k = r.kernels.others(r.stream);
        var r0: usize = 0;
        while (r0 < rows) : (r0 += tile_rows) {
            const m = @min(tile_rows, rows - r0);
            const xp = x_bf16 + r0 * x_ld * 2;
            const dp = dst_bf16 + r0 * dst_ld * 2;
            try k.loopBf16ToF32(xp, x_ld, xf, m, in_d);
            try st.blas.sgemm(r.stream.handle, r.scratch.?.ptr, xf, in_d, pair.a, rnk, mid, rnk, m, rnk, in_d, 1.0, 0.0);
            try st.blas.sgemm(r.stream.handle, r.scratch.?.ptr, mid, rnk, pair.b, out_d, delta, out_d, m, out_d, rnk, st.lora_scale, 0.0);
            try k.loopLoraAddBf16(dp, dst_ld, delta, m, out_d);
        }
    }

    /// dst_f32 += lora_scale * ((x_bf16_f32 @ A) @ B) into contiguous fp32.
    pub fn applyLoraF32Accum(st: *const State, f: *fwd.Forward, x_bf16: u64, x_ld: usize, dst_f32: u64, pair: Pair, rows: usize, xf: u64, mid: u64) !void {
        const in_d: usize = pair.in_dim;
        const out_d: usize = pair.out_dim;
        const rnk: usize = pair.rank;
        const r = f.runner;
        const k = r.kernels.others(r.stream);
        var r0: usize = 0;
        while (r0 < rows) : (r0 += tile_rows) {
            const m = @min(tile_rows, rows - r0);
            const xp = x_bf16 + r0 * x_ld * 2;
            const dp = dst_f32 + r0 * out_d * 4;
            try k.loopBf16ToF32(xp, x_ld, xf, m, in_d);
            try st.blas.sgemm(r.stream.handle, r.scratch.?.ptr, xf, in_d, pair.a, rnk, mid, rnk, m, rnk, in_d, 1.0, 0.0);
            try st.blas.sgemm(r.stream.handle, r.scratch.?.ptr, mid, rnk, pair.b, out_d, dp, out_d, m, out_d, rnk, st.lora_scale, 1.0);
        }
    }

    /// dst_f32 += lora_scale * ((x_f32 @ A) @ B) into contiguous fp32 (prefill shared expert's w2: f32 act).
    pub fn applyLoraF32xF32(st: *const State, f: *fwd.Forward, x_f32: u64, x_ld: usize, dst_f32: u64, pair: Pair, rows: usize, mid: u64) !void {
        const in_d: usize = pair.in_dim;
        const out_d: usize = pair.out_dim;
        const rnk: usize = pair.rank;
        const r = f.runner;
        var r0: usize = 0;
        while (r0 < rows) : (r0 += tile_rows) {
            const m = @min(tile_rows, rows - r0);
            const xp = x_f32 + r0 * x_ld * 4;
            const dp = dst_f32 + r0 * out_d * 4;
            try st.blas.sgemm(r.stream.handle, r.scratch.?.ptr, xp, x_ld, pair.a, rnk, mid, rnk, m, rnk, in_d, 1.0, 0.0);
            try st.blas.sgemm(r.stream.handle, r.scratch.?.ptr, mid, rnk, pair.b, out_d, dp, out_d, m, out_d, rnk, st.lora_scale, 1.0);
        }
    }

    pub fn applyWqAWkvLora(st: *const State, f: *fwd.Forward, li: usize, x: u64, qa: u64, ykv: u64, rows: usize, xf: u64, mid: u64, delta: u64) !void {
        const ll = st.layers[li] orelse return;
        const c = f.cfg;
        if (ll.wq_a) |p| try st.applyLoraBf16(f, x, c.hidden, qa, c.q_lora, p, rows, xf, mid, delta);
        if (ll.wkv) |p| try st.applyLoraBf16(f, x, c.hidden, ykv, c.head_dim, p, rows, xf, mid, delta);
    }

    pub fn applyWqBLora(st: *const State, f: *fwd.Forward, li: usize, qr: u64, q: u64, rows: usize, xf: u64, mid: u64, delta: u64) !void {
        const ll = st.layers[li] orelse return;
        const p = ll.wq_b orelse return;
        try st.applyLoraBf16(f, qr, f.cfg.q_lora, q, p.out_dim, p, rows, xf, mid, delta);
    }

    pub fn applyWoALora(st: *const State, f: *fwd.Forward, li: usize, o: u64, u: u64, rows: usize, xf: u64, mid: u64, delta: u64) !void {
        const ll = st.layers[li] orelse return;
        const groups = ll.wo_a_groups;
        const c = f.cfg;
        const heads_local = c.heads / f.comm.world();
        const gk = heads_local * c.head_dim / groups;
        const o_ld = heads_local * c.head_dim;
        const u_ld = groups * c.o_lora;
        for (0..groups) |g| {
            const p = ll.wo_a[g] orelse continue;
            try st.applyLoraBf16(f, o + g * gk * 2, o_ld, u + g * c.o_lora * 2, u_ld, p, rows, xf, mid, delta);
        }
    }

    pub fn applyWoBLora(st: *const State, f: *fwd.Forward, li: usize, u: u64, pa: u64, rows: usize, xf: u64, mid: u64, delta: u64) !void {
        const ll = st.layers[li] orelse return;
        const p = ll.wo_b orelse return;
        try st.applyLoraBf16(f, u, p.in_dim, pa, f.cfg.hidden, p, rows, xf, mid, delta);
    }

    pub fn pairOf(st: *const State, li: usize, kind: LoraKind) ?Pair {
        const ll = st.layers[li] orelse return null;
        return switch (kind) {
            .wq_a => ll.wq_a,
            .wkv => ll.wkv,
            .wq_b => ll.wq_b,
            .wo_b => ll.wo_b,
            .w1 => ll.w1,
            .w3 => ll.w3,
            .w2 => ll.w2,
            .wo_a => if (ll.wo_a_groups > 0) ll.wo_a[0] else null,
        };
    }
};

/// Resolves the adapted layer IDs for `part` ("core" or "coda") from `loop.json`
/// `adapters.<part>.layers`, falling back to `loop.json` `coda` (for coda) or `[l_start, l_end)`.
fn resolveLayers(ha: std.mem.Allocator, obj: std.json.ObjectMap, part: []const u8, l_start: usize, l_end: usize) ![]const usize {
    if (obj.get("adapters")) |ad_v| {
        if (ad_v == .object) {
            if (ad_v.object.get(part)) |part_v| {
                if (part_v == .object) {
                    if (part_v.object.get("layers")) |arr_v| {
                        if (arr_v == .array) return validateLayerList(ha, arr_v.array.items, l_start, l_end);
                    }
                }
            }
        }
    }
    if (std.mem.eql(u8, part, "coda")) {
        if (obj.get("coda")) |arr_v| {
            if (arr_v == .array) return validateLayerList(ha, arr_v.array.items, l_start, l_end);
        }
    }
    const out = try ha.alloc(usize, l_end - l_start);
    for (0..out.len) |i| out[i] = l_start + i;
    return out;
}

fn validateLayerList(ha: std.mem.Allocator, items: []const std.json.Value, l_start: usize, l_end: usize) ![]const usize {
    const out = try ha.alloc(usize, items.len);
    for (items, 0..) |it, idx| {
        if (it != .integer or it.integer < 0) return error.BadLoopConfig;
        const li: usize = @intCast(it.integer);
        if (li < l_start or li >= l_end) return error.LoopShapeMismatch;
        if (idx > 0 and li <= out[idx - 1]) return error.BadLoopConfig;
        out[idx] = li;
    }
    return out;
}

fn isAllZeroF32(bytes: []const u8) bool {
    for (bytes) |b| if (b != 0) return false;
    return true;
}

test "loop EnvConfig defaults are disabled (stock)" {
    const cfg: EnvConfig = .{};
    try std.testing.expect(!cfg.enabled());
    try std.testing.expectEqual(@as(usize, 1), cfg.depth);
    try std.testing.expectEqual(@as(f32, 0.0), cfg.omega);
    try std.testing.expectEqual(CdRef.prev, cfg.cd_ref);
    try std.testing.expect(!cfg.zero);
    try std.testing.expect(!cfg.replay);
}

test "isAllZeroF32 detects zeroed gate tensors" {
    const z = [_]u8{ 0, 0, 0, 0, 0, 0, 0, 0 };
    const nz = [_]u8{ 0, 0, 0, 0, 0, 0, 0x80, 0x3f };
    try std.testing.expect(isAllZeroF32(&z));
    try std.testing.expect(!isAllZeroF32(&nz));
}
