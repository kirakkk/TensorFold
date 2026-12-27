//! CPU-only regressions for bounded long prompts and the R32 output seam.
const std = @import("std");
const h = @import("hkv_bridge.zig");
const sel = h.select;
const t = std.testing;
const prompt = 119808;
const offset = prompt - 1024;
const pine = (2048 + (117760 - 2048) * 6 / 7) / 4;

test "HKV INT8 splits the final 128 rows into two questions without changing dense attention" {
    for ([_]usize{ 193, 1024, 1088, 1089, 2048, 2049, 2113, 3617, 32768, 65024, prompt }) |total| {
        var at: usize = 0;
        while (at < total - 128) {
            const rows = sel.appendRows(true, total, at, 1024);
            try t.expectEqual(@min(1024, total - 128 - at), rows);
            at += rows;
        }
        try t.expectEqual(total - 128, at);
        for (0..2) |_| {
            const tail = sel.appendRows(true, total, at, 1024);
            try t.expectEqual(64, tail);
            try t.expectEqual(if (at + tail <= 2048) sel.Path.dense else sel.Path.question, sel.path(true, false, at, tail));
            at += tail;
        }
        try t.expectEqual(total, at);
        try t.expectEqual(@min(1024, total), sel.appendRows(false, total, 0, 1024));
    }
    for (0..129) |n| try t.expectEqual(n, sel.appendRows(true, n, 0, 1024));
    for (129..193) |n| try t.expectEqual(n - 64, sel.appendRows(true, n, 0, 1024));
    try t.expectEqual(32, sel.appendRows(true, 3617, 3617 - 96, 512));
    try t.expectEqual(16, sel.appendRows(true, 3617, 3617 - 128, 16));
    try t.expectEqual(512, sel.appendRows(true, 2048, 1024, 512));
    try t.expectEqual(33, sel.appendRows(true, 2048, 2015, 1024));
}

test "HKV a 90-row instruction spanning the two question tiles is covered exactly once" {
    var coverage: [90]u8 = @splat(0);
    var pos: usize = prompt - 128;
    for (0..2) |_| {
        const n = sel.appendRows(true, prompt, pos, 1024);
        try t.expectEqual(64, n);
        try t.expectEqual(sel.Path.question, sel.path(true, false, pos, n));
        for (pos..pos + n) |r| {
            if (r >= prompt - coverage.len) coverage[r - (prompt - coverage.len)] += 1;
        }
        pos += n;
    }
    try t.expectEqual(prompt, pos);
    for (coverage) |hits| try t.expectEqual(1, hits);
}

test "HKV tail question ranks history and seeds R16 until the next absolute refresh" {
    const n = 3617;
    const start = n - sel.appendRows(true, n, n - 64, 1024);
    var b: sel.Batch = .{ .offset = start, .rows = n - start, .kind = sel.path(true, false, start, n - start) };
    var work: sel.Work = .{};
    var scores: [n / 4]f32 = @splat(0);
    for (0..b.rows) |r| {
        scores[800] = if (r == 52) 1 else 0;
        try t.expect(b.visible(start + r + 1) == null);
        _ = try b.rank(r, scores[0 .. (start + r + 1) / 4], &work, 7);
        try t.expectEqual(r == 63, work.warm);
    }
    try t.expectEqual(n, work.end);
    try t.expect(work.count > 512 and work.count <= 1024);
    for (799..802) |id| try t.expect(std.mem.indexOfScalar(u32, work.blocks[0..work.count], @intCast(id)) != null);
    const reuse = sel.Segment.plan(true, n, 16, 16, 7, &work);
    try t.expect(reuse.action == .reuse and reuse.len == 15);
    work.end += reuse.len;
    try t.expect(sel.Segment.plan(true, n + 15, 1, 16, 7, &work).action == .refresh);
    work.end = prompt;
    work.refresh = prompt;
    try t.expect(sel.Segment.plan(true, prompt, 1, 16, 7, &work).action == .refresh);
}

test "HKV a rare key on either side of the question seam wins its own query" {
    const scores = try t.allocator.alloc(f32, prompt / 4);
    defer t.allocator.free(scores);
    for ([_]usize{ prompt - 128, prompt - 64 }, [_]usize{ 63, 0 }) |start, r| {
        var b: sel.Batch = .{ .offset = start, .rows = 64, .kind = sel.path(true, false, start, 64) };
        var work: sel.Work = .{};
        @memset(scores, 0);
        scores[pine] = 1;
        const row = try b.rank(r, scores[0 .. (start + r + 1) / 4], &work, 7);
        try t.expect(contains(row.blocks[0..row.n], pine));
        try t.expectEqual(start + r + 1, row.end);
    }
}

fn contains(ids: []const u32, id: u32) bool {
    return std.mem.indexOfScalar(u32, ids, id) != null;
}

test "HKV 1024 rows, local winners and identical groups cannot starve history or split a chunk" {
    const a = t.allocator;
    const scores = try a.alloc(f32, prompt / 4);
    defer a.free(scores);
    const rows = try a.alloc(sel.Row, 1024);
    defer a.free(rows);
    const map = try a.alloc(u32, scores.len);
    defer a.free(map);
    var all: [h.prefill_rows / 4]u32 = undefined;
    var work: sel.Work = .{};
    for ([_]bool{ false, true }) |local| {
        var b: sel.Batch = .{ .offset = offset, .rows = rows.len, .kind = .prefill };
        @memset(scores, 1);
        if (local) @memset(scores[offset / 4 - 64 ..], 100);
        for (0..8) |_| try b.group(scores);
        try b.finishGroups();
        // A local-only fallback offers only 320 or 64 complete blocks to the first row.
        const first = b.visible(offset + 1).?;
        try t.expectEqual(512 + 64, first.len);
        for (first[0..512], 0..) |id, i| try t.expectEqual(i, id);
        for (first[512..], 0..) |id, i| try t.expectEqual(offset / 4 - 64 + i, id);
        for (rows, 0..) |*row, r| {
            const end = offset + r + 1;
            const ids = b.visible(end);
            const n = if (ids) |v| v.len else end / 4;
            try t.expect(n >= 512);
            if (ids) |v| {
                try t.expect(v[v.len - 1] < end / 4);
                try t.expectEqual(576 + end / 4 - offset / 4, n);
            } else try t.expectEqual(prompt, end);
            // Make the last row request a disjoint 512 to stress the physical union.
            if (end == prompt) {
                @memset(scores, 0);
                @memset(scores[1024..1536], 1);
            }
            row.* = try b.rank(r, scores[0..n], &work, 1);
            try t.expectEqual(512, row.n);
        }
        const plan = try h.unionRows(rows, offset, rows.len, 2052, map, &all);
        try t.expectEqual(rows.len, plan.n);
        try t.expectEqual(1024, plan.blocks.len);
        try t.expect(plan.blocks.len <= 2112);
        try t.expectEqual(0, work.count);
    }
}

test "HKV max score top-up keeps all group winners, skips duplicates and respects ID ties" {
    const scores = try t.allocator.alloc(f32, prompt / 4);
    defer t.allocator.free(scores);
    var b: sel.Batch = .{ .offset = offset, .rows = 1024, .kind = .prefill };
    for (0..8) |g| {
        @memset(scores, 0);
        @memset(scores[0..255], 10);
        scores[1000 + g] = 9;
        scores[2000] = 4;
        if (g == 6) @memset(scores[pine..][0..3], 8);
        try b.group(scores);
    }
    try b.finishGroups();
    const ids = b.visible(offset + 1).?;
    try t.expectEqual(576, ids.len);
    for (0..500) |i| try t.expectEqual(i, ids[i]);
    for (0..8) |i| try t.expectEqual(1000 + i, ids[500 + i]);
    try t.expectEqual(2000, ids[508]);
    for (0..3) |i| try t.expectEqual(pine + i, ids[509 + i]);
}

test "HKV PINE spanning three blocks, pooled dilution and exact last query with spare budget" {
    const a = t.allocator;
    const q = try a.alloc(h.Query, 1024);
    defer a.free(q);
    @memset(q, @splat(@splat(0)));
    for (q, 0..) |*query, i| query[0][@intFromBool(i >= 1008)] = 1;
    const keys = try a.alloc([132]u8, prompt / 4);
    defer a.free(keys);
    @memset(keys, @splat(0));
    for (keys) |*k| std.mem.writeInt(u16, k[128..130], @bitCast(@as(f16, 1)), .little);
    for (keys[0..600]) |*k| k[0] = 1;
    for (keys[pine..][0..3]) |*k| k[1] = 3;
    const scores = try a.alloc(f32, keys.len);
    defer a.free(scores);
    var b: sel.Batch = .{ .offset = offset, .rows = q.len, .kind = .prefill };
    for (0..8) |g| {
        const avg = sel.mean(q, g);
        h.scoreKeys(&avg, std.mem.sliceAsBytes(keys), scores);
        try t.expect(scores[599] > scores[pine]);
        try b.group(scores);
    }
    try b.finishGroups();
    try t.expect(!contains(b.candidates[0..b.n], pine));
    try t.expect(b.visible(prompt) == null);
    h.scoreKeys(&q[1023], std.mem.sliceAsBytes(keys), scores);
    var work: sel.Work = .{};
    const row = try b.rank(1023, scores, &work, 1);
    try t.expectEqual(512, row.n);
    try t.expectEqualSlices(u32, &.{ 25307, 25308, 25309 }, row.blocks[509..512]);
    try t.expectEqual(0, work.count);
}

test "HKV disjoint groups keep all 2048 winners without an unbounded extra row" {
    var b: sel.Batch = .{ .offset = offset, .rows = 1024, .kind = .prefill };
    const scores = try t.allocator.alloc(f32, prompt / 4);
    defer t.allocator.free(scores);
    for (0..8) |g| {
        @memset(scores, 0);
        @memset(scores[g * 256 ..][0..256], 1);
        @memset(scores[offset / 4 - 64 ..], 2);
        try b.group(scores);
    }
    try b.finishGroups();
    try t.expectEqual(2112, b.visible(offset + 1).?.len);
    try t.expectEqual(2368, b.visible(prompt).?.len);
    for (b.candidates[0..2048], 0..) |id, i| try t.expectEqual(i, id);
}

test "HKV short histories and unaligned starts preserve the causal 512 floor and input guards" {
    var scores: [3000]f32 = @splat(1);
    for ([_]usize{ 1537, 2047, 2307, 2308, 8447, 8448, 8451, 10003 }) |pos| {
        var b: sel.Batch = .{ .offset = pos, .rows = 1023, .kind = .prefill };
        const values = scores[0 .. (pos + b.rows) / 4];
        try t.expectError(error.BadRange, b.group(values[1..]));
        for ([_]usize{ 0, values.len - 1 }) |i| {
            values[i] = std.math.nan(f32);
            try t.expectError(error.NonFinite, b.group(values));
            values[i] = 1;
        }
        for (0..7) |_| try b.group(values);
        try t.expectError(error.BadRange, b.finishGroups());
        try b.group(values);
        try t.expectError(error.BadRange, b.group(values));
        try b.finishGroups();
        for (pos + 1..pos + b.rows + 1) |end| {
            if (b.visible(end)) |v| {
                try t.expect(v.len >= 512 and v[v.len - 1] < end / 4);
            } else try t.expect(pos / 4 <= 576 or end == pos + b.rows);
        }
    }
}

const RefreshScores = struct {
    scores: []f32,
    calls: usize = 0,
    hit_at_32: bool,

    pub fn verifyScores(s: *RefreshScores, r: usize, n: usize) ![]const f32 {
        const delta = s.calls * 32;
        try t.expectEqual((prompt + delta) / 4, n);
        try t.expectEqual(if (delta == 64) @as(usize, 1) else 0, r);
        @memset(s.scores[0..n], 0);
        if ((delta == 32) == s.hit_at_32) @memset(s.scores[pine..][0..3], 2);
        s.calls += 1;
        return s.scores[0..n];
    }
};

test "HKV output 65 is predicted by the equals row at +63 using +32, before the +64 refresh" {
    const a = t.allocator;
    const cap = prompt + 128;
    const scores = try a.alloc(f32, cap / 4);
    defer a.free(scores);
    var l = try h.state.Layer.init(a, t.io, ".", .{ .cap = cap, .mode = .int8, .index_width = 132 }, 3, 0);
    defer l.deinit();
    // Exercise the actual segment planner with synthetic scores, without publishing or reading any K/V.
    var rows: [16]sel.Row = undefined;
    for ([_]bool{ false, true }) |hit| {
        var s: RefreshScores = .{ .scores = scores, .hit_at_32 = hit };
        l.work = .{};
        for ([_]usize{ 0, 16, 32, 48, 63 }) |delta| {
            l.committed_len = prompt + delta;
            const n: usize = if (delta == 63) 2 else if (delta == 48) 15 else 16;
            try l.beginCall(.spec_verify, l.committed_len, n);
            const seg = try l.verifySegment(0, rows[0..n], &s);
            if (delta == 63) {
                try t.expect(seg.action == .reuse and seg.len == 1);
                try t.expectEqual(119841, l.pending.refresh);
                try t.expectEqual(119872, rows[0].end);
                try t.expectEqual(520, rows[0].n);
                try t.expectEqual(29967, rows[0].blocks[519]);
                const next = try l.verifySegment(1, rows[1..2], &s);
                try t.expect(next.action == .refresh and next.len == 1);
                try t.expectEqual(119873, l.pending.refresh);
                for ([_]u32{ 25307, 25308, 25309 }) |id| {
                    try t.expectEqual(hit, contains(rows[0].blocks[0..rows[0].n], id));
                    try t.expectEqual(!hit, contains(rows[1].blocks[0..rows[1].n], id));
                }
            } else try t.expectEqual(n, seg.len);
            l.work = l.pending;
            l.staged_len = 0;
        }
        try t.expectEqual(3, s.calls);
    }
}
