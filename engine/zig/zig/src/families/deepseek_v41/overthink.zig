//! arXiv:2606.00206 overthinking logit penalty (TF_OVERTHINK_LAMBDA): subtract `lambda` from the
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
