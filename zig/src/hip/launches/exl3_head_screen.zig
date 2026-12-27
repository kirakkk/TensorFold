//! Exact lossless head screen launches: 4b+2b pack, Stage 1 screen+bounds, pick, mark, Stage 2 refine, mm16 list.

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const util = @import("util.zig");
const mm16 = @import("exl3_mm16.zig");
const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const invalid = util.invalid;

/// Widest K, most rows a screen launch takes, most blocks a row's pick holds, and most blocks a pick ranks.
pub const most_k: usize = 4096;
pub const most_rows: usize = 8;
pub const most_hot: usize = 64;
pub const most_blocks: usize = 2048;

/// Matches HeadScreenPackArgs in head_screen_exact.hpp.
pub const PackArgs = extern struct {
    w: u64,
    codes4: u64,
    scales4: u64,
    codes2: u64,
    scales2: u64,
    enorm4: u64,
    enorm6: u64,
    wsq: u64,
    g: c_int,
    n_groups: c_int,
    n: c_int,
};

/// Matches HeadScreenArgs in head_screen_exact.hpp.
pub const ScreenArgs = extern struct {
    xh: u64,
    codes: u64,
    scales: u64,
    enorm: u64,
    y: u64,
    y_f32: u64,
    bmax: u64,
    bub: u64,
    xstats: u64 = 0,
    y_kind: c_int,
    m: c_int,
    k: c_int,
    n: c_int,
};

/// Matches HeadScreenMarkArgs in head_screen_exact.hpp.
pub const MarkArgs = extern struct {
    y: u64,
    list0: u64,
    bub4: u64,
    best_val: u64,
    need_s2: u64,
    k_req: u64 = 0,
    y_kind: c_int,
    m: c_int,
    n: c_int,
    hot: c_int,
};

/// Matches HeadScreenRefineArgs in head_screen_exact.hpp.
pub const RefineArgs = extern struct {
    xh: u64,
    codes2: u64,
    scales2: u64,
    enorm6: u64,
    enorm4: u64,
    xstats: u64,
    y_f32: u64,
    need_s2: u64,
    best_val: u64,
    y: u64,
    surv_list: u64,
    y_kind: c_int,
    m: c_int,
    k: c_int,
    n: c_int,
};

/// Matches HeadScreen2bArgs in head_screen_draft2b.hpp (fast 2-bit drafter-only screen).
pub const Screen2bArgs = extern struct {
    xh: u64,
    codes: u64,
    scales: u64,
    y: u64,
    bmax: u64,
    y_kind: c_int,
    m: c_int,
    k: c_int,
    n: c_int,
};

/// Device pointers of a built exact screen's persistent planes and error norms.
pub const Planes = struct {
    codes4: u64,
    scales4: u64,
    codes2: u64,
    scales2: u64,
    enorm4: u64,
    enorm6: u64,
};

pub const Fns = struct {
    pack: Function,
    /// Stage 1 4-bit screen: [1 row, up to 4 rows, up to 8 rows]
    screen: [3]Function,
    pick: Function,
    mark: Function,
    /// Stage 2 +2-bit refinement: [1 row, up to 4 rows, up to 8 rows]
    refine: [3]Function,
    pack2b: Function,
    /// Fast 2-bit drafter-only screen: [1 row, up to 4 rows, up to 8 rows]
    screen2b: [3]Function,
    list: [mm16.widths.len]Function,

    pub fn load(m: Module) Error!Fns {
        var f: Fns = .{
            .pack = try m.function("tf_exl3_head_screen_pack"),
            .screen = .{ try m.function("tf_exl3_head_screen_m1"), try m.function("tf_exl3_head_screen_m4"), try m.function("tf_exl3_head_screen_m8") },
            .pick = try m.function("tf_exl3_head_screen_pick"),
            .mark = try m.function("tf_exl3_head_screen_mark"),
            .refine = .{ try m.function("tf_exl3_head_screen_refine_m1"), try m.function("tf_exl3_head_screen_refine_m4"), try m.function("tf_exl3_head_screen_refine_m8") },
            .pack2b = try m.function("tf_exl3_head_screen_2b_pack"),
            .screen2b = .{ try m.function("tf_exl3_head_screen_2b_m1"), try m.function("tf_exl3_head_screen_2b_m4"), try m.function("tf_exl3_head_screen_2b_m8") },
            .list = undefined,
        };
        inline for (mm16.widths, 0..) |k2, i| f.list[i] = try m.function(std.fmt.comptimePrint("tf_exl3_mm16_list_k{d}_w4", .{k2}));
        return f;
    }
};

/// Bytes of Plane 1 (4-bit) codes, Plane 2 (2-bit residual) codes, steps, and per-column error norms for [k, n].
pub fn code4Bytes(k: usize, n: usize) usize {
    return (k / 32) * n * 16;
}
pub fn code2Bytes(k: usize, n: usize) usize {
    return (k / 64) * n * 16;
}
pub fn scaleBytes(k: usize, n: usize) usize {
    return (k / 128) * n * 2;
}
pub fn enormBytes(n: usize) usize {
    return n * 4;
}
pub fn bub4Bytes(rows: usize, n: usize) usize {
    return rows * (n / 128) * 4 * 4;
}
pub fn xstatsBytes(rows: usize, k: usize) usize {
    return rows * (1 + k / 32) * 4;
}

/// Whether a [k, n] head takes a screen.
pub fn fits(k: usize, n: usize) bool {
    return k > 0 and k % 128 == 0 and k <= most_k and n > 0 and n % 128 == 0 and n / 128 <= most_blocks and n <= std.math.maxInt(c_int);
}

/// Whether a screen launch takes `rows` rows of a [k, n] head.
pub fn takes(rows: usize, k: usize, n: usize) bool {
    return rows > 0 and rows <= most_rows and fits(k, n) and (rows <= 4 or (k / 128) % 2 == 0);
}

/// Pack K-group `g` of w [128, n] fp32 into Plane 1 (4-bit) + Plane 2 (2-bit residual) and update error norms.
pub fn pack(l: *const Launcher, a: PackArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3 head screen arch");
    if (a.n <= 0 or @mod(a.n, 128) != 0) return invalid("exl3 head screen pack");
    var args: Args = .{};
    try args.add(a);
    try l.go(l.exl3.mm16.screen.pack, dim(@as(usize, @intCast(a.n)) / 128, 1, 1), dim(128, 1, 1), 0, s, &args);
}

/// Build a trellis head's 4b+2b planes and exact L2 residual norms from identity rows `eye` [k, k] through mm16.
pub fn build(l: *const Launcher, eye: u64, w: u64, wsq: u64, head: mm16.Member, p: Planes, k: usize, s: S) Error!void {
    const n = head.n;
    if (!fits(k, n)) return invalid("exl3 head screen build");
    const ng = k / 128;
    for (0..ng) |g| {
        for (0..128 / 16) |c| {
            var one = head;
            one.y = w + c * 16 * n * 4;
            try mm16.project(l, eye + (g * 128 + c * 16) * k * 2, 1, false, &.{one}, 0, 16, k, 1, 0, l.exl3.flags, s);
        }
        try pack(l, .{
            .w = w,
            .codes4 = p.codes4,
            .scales4 = p.scales4,
            .codes2 = p.codes2,
            .scales2 = p.scales2,
            .enorm4 = p.enorm4,
            .enorm6 = p.enorm6,
            .wsq = wsq,
            .g = @intCast(g),
            .n_groups = @intCast(ng),
            .n = @intCast(n),
        }, s);
    }
}

/// Stage 1: 4-bit screened scores y [rows, n], optional fp32 y_f32, block maxima bmax, and provable upper bounds bub.
pub fn screen(l: *const Launcher, a: ScreenArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3 head screen arch");
    const rows: usize = @intCast(a.m);
    if (!takes(rows, @as(usize, @intCast(a.k)), @as(usize, @intCast(a.n))) or a.y_kind < 0 or a.y_kind > 2 or a.xh % 16 != 0) {
        return invalid("exl3 head screen shape");
    }
    var args: Args = .{};
    try args.add(a);
    const f = l.exl3.mm16.screen.screen[if (rows == 1) 0 else if (rows <= 4) 1 else 2];
    try l.go(f, dim(@as(usize, @intCast(a.n)) / 128, 1, 1), dim(128, 1, 1), 0, s, &args);
}

/// Each row's `hot` best blocks of bmax [rows, nb] into list [rows, hot].
pub fn pick(l: *const Launcher, bmax: u64, list: u64, rows: usize, nb: usize, hot: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3 head screen arch");
    if (rows == 0 or rows > most_rows or nb == 0 or nb > most_blocks or hot == 0 or hot > most_hot) return invalid("exl3 head screen pick");
    var a: Args = .{};
    try a.add(bmax);
    try a.add(list);
    try a.add(@as(c_int, @intCast(nb)));
    try a.add(@as(c_int, @intCast(hot)));
    try l.go(l.exl3.mm16.screen.pick, dim(rows, 1, 1), dim(512, 1, 1), 0, s, &a);
}

/// Find exact best_val per row over mm16-rescored list0 and mark non-done blocks needing Stage 2 refinement.
pub fn mark(l: *const Launcher, a: MarkArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3 head screen arch");
    if (a.m <= 0 or a.m > most_rows or a.n <= 0 or @mod(a.n, 128) != 0 or @divExact(a.n, 128) > most_blocks or a.hot <= 0 or a.hot > most_hot) {
        return invalid("exl3 head screen mark");
    }
    var args: Args = .{};
    try args.add(a);
    try l.go(l.exl3.mm16.screen.mark, dim(1, 1, 1), dim(512, 1, 1), 0, s, &args);
}

/// Stage 2: refine only blocks with need_s2[b] == 1 using Plane 2 (+2-bit residual), writing surv_list[b] = b or -1.
pub fn refine(l: *const Launcher, a: RefineArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3 head screen arch");
    const rows: usize = @intCast(a.m);
    if (!takes(rows, @as(usize, @intCast(a.k)), @as(usize, @intCast(a.n))) or a.y_kind < 0 or a.y_kind > 2 or a.xh % 16 != 0) {
        return invalid("exl3 head screen refine");
    }
    var args: Args = .{};
    try args.add(a);
    const f = l.exl3.mm16.screen.refine[if (rows == 1) 0 else if (rows <= 4) 1 else 2];
    try l.go(f, dim(@as(usize, @intCast(a.n)) / 128, 1, 1), dim(128, 1, 1), 0, s, &args);
}

/// Pack K-group `g` of w [128, n] fp32 into symmetric 2-bit drafter codes and fp16 steps.
pub fn pack2b(l: *const Launcher, w: u64, codes: u64, scales: u64, g: usize, n: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3 head screen 2b arch");
    if (n == 0 or n % 128 != 0 or n > std.math.maxInt(c_int)) return invalid("exl3 head screen 2b pack");
    var a: Args = .{};
    try a.add(w);
    try a.add(codes);
    try a.add(scales);
    try a.add(@as(c_int, @intCast(g)));
    try a.add(@as(c_int, @intCast(n)));
    try l.go(l.exl3.mm16.screen.pack2b, dim(n / 128, 1, 1), dim(128, 1, 1), 0, s, &a);
}

/// Build a trellis head's fast 2-bit drafter plane from identity rows `eye` [k, k] through mm16.
pub fn build2b(l: *const Launcher, eye: u64, w: u64, head: mm16.Member, codes: u64, scales: u64, k: usize, s: S) Error!void {
    const n = head.n;
    if (!fits(k, n)) return invalid("exl3 head screen 2b build");
    for (0..k / 128) |g| {
        for (0..128 / 16) |c| {
            var one = head;
            one.y = w + c * 16 * n * 4;
            try mm16.project(l, eye + (g * 128 + c * 16) * k * 2, 1, false, &.{one}, 0, 16, k, 1, 0, l.exl3.flags, s);
        }
        try pack2b(l, w, codes, scales, g, n, s);
    }
}

/// Fast 2-bit drafter screen scores y [rows, n] and block maxima bmax [rows, n / 128].
pub fn screen2b(l: *const Launcher, a: Screen2bArgs, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3 head screen 2b arch");
    const rows: usize = @intCast(a.m);
    if (!takes(rows, @as(usize, @intCast(a.k)), @as(usize, @intCast(a.n))) or a.y_kind < 0 or a.y_kind > 2 or a.xh % 16 != 0) {
        return invalid("exl3 head screen 2b shape");
    }
    var args: Args = .{};
    try args.add(a);
    const f = l.exl3.mm16.screen.screen2b[if (rows == 1) 0 else if (rows <= 4) 1 else 2];
    try l.go(f, dim(@as(usize, @intCast(a.n)) / 128, 1, 1), dim(128, 1, 1), 0, s, &args);
}

/// mm16's unsplit product from rotated xh on the `blocks` 128-column blocks named at `list` (entries < 0 skipped).
pub fn project(l: *const Launcher, xh: u64, member: mm16.Member, y_kind: c_int, rows: usize, k: usize, list: u64, blocks: usize, s: S) Error!void {
    if (!l.dense.wmma12) return invalid("exl3 mm16 list arch");
    if (rows == 0 or rows > 16 or blocks == 0 or k == 0 or k > std.math.maxInt(c_int) or xh % 8 != 0 or !mm16.sliceFits(k, 1)) return invalid("exl3 mm16 list shape");
    const wi = std.mem.indexOfScalar(u32, &mm16.widths, member.t.halves) orelse return invalid("exl3 mm16 list width");
    if ((y_kind != 0 and y_kind != 2) or member.n == 0 or member.n % 128 != 0 or member.n > std.math.maxInt(c_int)) return invalid("exl3 mm16 list member");
    var a: mm16.MmArgs = .{ .x_kind = 1, .y_kind = y_kind, .m = @intCast(rows), .k = @intCast(k), .sk = 1, .count = 1 };
    a.x[0] = xh;
    a.suh[0] = member.suh;
    a.t[0] = member.t.words;
    a.stride_k[0] = @intCast(member.t.stride_k);
    a.stride_nb[0] = @intCast(member.t.stride_nb);
    a.svh[0] = member.svh;
    a.y[0] = member.y;
    a.n[0] = @intCast(member.n);
    a.nb_prefix[1] = @intCast(member.n / 128);
    var args: Args = .{};
    try args.add(a);
    try args.add(list);
    try l.go(l.exl3.mm16.screen.list[wi], dim(blocks, 1, 1), dim(256, 1, 1), 0, s, &args);
}

test "exl3 head screen: argument structs match the kernel layouts and Qwen4's head fits" {
    try std.testing.expectEqual(@as(usize, 8 * 8 + 4 * 4), @sizeOf(PackArgs));
    try std.testing.expectEqual(@as(usize, 9 * 8 + 4 * 4), @sizeOf(ScreenArgs));
    try std.testing.expectEqual(@as(usize, 6 * 8 + 4 * 4), @sizeOf(MarkArgs));
    try std.testing.expectEqual(@as(usize, 11 * 8 + 4 * 4), @sizeOf(RefineArgs));
    try std.testing.expectEqual(@as(usize, 5 * 8 + 4 * 4), @sizeOf(Screen2bArgs));
    try std.testing.expect(fits(2048, 248320) and takes(8, 2048, 248320) and !takes(8, 1152, 1024) and takes(4, 1152, 1024));
    try std.testing.expect(!fits(2048, 248320 + 64) and !fits(8192, 1024) and !fits(2048, 128 * 2049));
    try std.testing.expectEqual(@as(usize, 2048 / 32 * 248320 * 16), code4Bytes(2048, 248320));
    try std.testing.expectEqual(@as(usize, 2048 / 64 * 248320 * 16), code2Bytes(2048, 248320));
}
