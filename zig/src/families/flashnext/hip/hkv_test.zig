const std = @import("std");
const h = @import("hkv_bridge.zig");
const sel = h.select;
const st = h.state;
const t = std.testing;

test "Qwen4 10 QSA device allocations including admission padding, raw ring and compact head planes" {
    const fixtures = [_][5]usize{
        .{ 3103784960, 2769646080, 222958080, 285872640, 245877760 },
        .{ 6207569920, 5537886720, 306844160, 369758720, 289131520 },
        .{ 9699328000, 8652157440, 401216000, 464130560, 337792000 },
        .{ 24830279680, 22147330560, 810160640, 873075200, 548654080 },
    };
    for ([_]usize{ 128, 256, 400, 1024 }, fixtures) |k, f| {
        const n = k * 1024;
        try t.expectEqual(f[0], n * 23680);
        var l: st.Layout = .{ .cap = std.mem.alignForward(usize, n + 17, 64) };
        try t.expectEqual(f[1], l.bytes() * 10);
        l.mode = .shadow;
        try t.expectEqual(f[1], l.bytes() * 10);
        for ([_]st.Mode{ .bf16, .int8, .int8 }, 0..) |m, i| {
            l.mode = m;
            l.index_width = if (i == 2) 132 else 256;
            const bytes = 10 * l.bytes();
            try t.expectEqual(f[2 + i], bytes);
            try t.expectEqual((f[1] - f[2 + i]) * 1000000 / f[1], (10 * l.baseline() - bytes) * 1000000 / (10 * l.baseline()));
            const a = l.offsets(0);
            try t.expectEqual(l.bytes(), st.plane(a.slot, l.recallRows(), 3, l.recallRows()));
            try t.expectEqual(a.index + l.indexBytes(), a.slot);
        }
        std.debug.print("\n{d}K doc={d} native={d} bf16={d} int8={d} int8_index={d}\n", .{ k, f[0], f[1], f[2], f[3], f[4] });
    }
}

test "C ABI fetch sorts, merges contiguous reads, preserves inverse order and rejects stale and short reads" {
    var s: ?*h.Store = null;
    try t.expectEqual(0, h.open(".", "L3", 132, 0, &s));
    defer h.close(s);
    try t.expectEqual(@as(usize, 72), @sizeOf(h.Stats));
    var records: [6][132]u8 = undefined;
    for (&records, 0..) |*record, i| @memset(record, @intCast(i + 1));
    try t.expectEqual(3, h.append(s, 1, 1, std.mem.asBytes(&records), 6));
    try t.expectEqual(0, h.append(s, 1, 0, std.mem.asBytes(&records), 6));
    const req = [_]u32{ 4, 0, 4, 1, 5 };
    var ids: [4]u32 = undefined;
    var map: [5]u32 = undefined;
    var out: [4][132]u8 = undefined;
    var count: u32 = 0;
    try t.expectEqual(4, h.fetch(s, 1, &req, 5, std.mem.asBytes(&out), 3, &ids, &count, &map));
    try t.expectEqual(0, h.fetch(s, 1, &req, 5, std.mem.asBytes(&out), 4, &ids, &count, &map));
    try t.expectEqual(4, count);
    try t.expectEqualSlices(u32, &.{ 0, 1, 4, 5 }, &ids);
    try t.expectEqualSlices(u32, &.{ 2, 0, 2, 1, 3 }, &map);
    for (req, 0..) |id, i| {
        const local = st.compactToken(&map, i, id * 4 + 3);
        try t.expectEqual(3, local % 4);
        try t.expectEqualSlices(u8, &records[id], &out[local / 4]);
    }
    var stats: h.Stats = undefined;
    try t.expectEqual(0, h.get_stats(s, &stats));
    try t.expectEqual(2, stats.coalesced_reads);
    try t.expectEqual(4, stats.unique_blocks_read);
    try t.expectEqual(528, stats.bytes_read);
    var epoch: u64 = 0;
    try t.expectEqual(0, h.rewind(s, 2, &epoch));
    try t.expectEqual(2, epoch);
    try t.expectEqual(2, h.fetch(s, 1, &req, 5, std.mem.asBytes(&out), 4, &ids, &count, &map));
    try t.expectEqual(3, h.fetch(s, 2, &req, 5, std.mem.asBytes(&out), 4, &ids, &count, &map));
    try s.?.file.setLength(s.?.io, 70);
    try t.expectEqual(5, h.fetch(s, 2, &.{0}, 1, std.mem.asBytes(&out), 4, &ids, &count, &map));
}

fn stage(s: *st.Layer, rows: usize, start: u16) !void {
    const old = s.committed_len;
    try s.begin(old, rows);
    for (0..rows) |r| {
        const i = old % 4 + r;
        const x: u16 = start + @as(u16, @intCast(r));
        for (&s.staged[i / 4], 0..) |*p, j| @memset(&p[i % 4], x + @as(u16, @intCast(j)) * 100);
        @memset(&s.raw[i / 4][i % 4], x + 400);
    }
    try t.expectEqual(old, s.committed_len);
    try t.expectEqual(old / 4, s.cold.stats.archived_blocks);
}

test "private stage 3 + 2 + 7 rewind to 5 + 4 with a different suffix and partial verification" {
    var s = try st.Layer.init(t.allocator, t.io, ".", .{ .cap = 64, .mode = .bf16, .hot = 4 }, 3, 0);
    defer s.deinit();
    for ([_]usize{ 3, 2, 7 }, [_]usize{ 3, 5, 12 }) |rows, end| {
        try stage(&s, rows, @intCast(s.committed_len));
        try s.commit(rows);
        try t.expectEqual(end, s.committed_len);
        try t.expectEqual(end / 4, s.cold.stats.archived_blocks);
        if (end % 4 != 0) try t.expectEqual(end - 1, s.tail[0][end % 4 - 1][0]);
    }
    try t.expectEqual(st.Source.cold, st.source(&s, 0));
    try t.expectEqual(st.Source.hot, st.source(&s, 2));
    try t.expectEqual(st.Source.stage, st.source(&s, 3));
    s.work.count = 2;
    try s.rewind(5);
    try t.expectEqual(2, s.epoch);
    try t.expectEqual(0, s.work.count);
    try t.expectEqual(304, s.tail[3][0][255]);
    try t.expectEqual(404, s.raw_tail[0][127]);
    try stage(&s, 4, 50);
    try s.commit(4);
    try t.expectEqual(9, s.committed_len);
    try t.expectEqual(53, s.tail[0][0][1]);
    var b: h.Block = undefined;
    var id: [1]u32 = undefined;
    var map: [1]u32 = undefined;
    _ = try s.cold.read(2, &.{1}, std.mem.asBytes(&b), &id, &map);
    for (&b, 0..) |*p, j| for (p, [_]u16{ 4, 50, 51, 52 }) |*v, x| {
        for (v) |actual| try t.expectEqual(x + j * 100, actual);
    };
    try stage(&s, 7, 70);
    try s.commit(2);
    try t.expectEqual(11, s.committed_len);
    try t.expectEqual(3, s.epoch);
    try t.expectEqual(2, s.cold.stats.archived_blocks);
    try t.expectEqual(0, s.raw_tail[3][0]);
    try stage(&s, 4, 90);
    try s.commit(0);
    try t.expectEqual(11, s.committed_len);
    try t.expectEqual(71, s.tail[0][2][0]);
}

test "INT8 per-head per-token scale, finite zero floor, index padding and FP32 score" {
    var input = std.mem.zeroes(h.Block);
    for (0..16) |i| {
        const x: f32 = @floatFromInt(i);
        input[i / 4][i % 4][0] = h.bf16(x);
        input[i / 4][i % 4][1] = h.bf16(-x);
    }
    var data: [4128]u8 = undefined;
    try h.pack(&input, &data);
    try t.expectEqual(1, data[4096]);
    var output: h.Block = undefined;
    try h.unpack(&data, &output);
    try t.expectEqual(0, output[0][0][1]); // Symmetric INT8 canonicalizes negative zero.
    input[0][0][1] = 0;
    try t.expectEqualSlices(u8, std.mem.asBytes(&input), std.mem.asBytes(&output));
    var key: h.Index = @splat(0);
    key[0] = h.bf16(3);
    var packed_key: [132]u8 = undefined;
    try h.packIndex(&key, &packed_key);
    try t.expectEqualSlices(u8, &.{ 0, 0 }, packed_key[130..]);
    var q: h.Query = @splat(@splat(0));
    q[0][0] = 1;
    q[1][0] = -1;
    const result = h.score(&q, &packed_key);
    try t.expectApproxEqAbs(@as(f32, 3) / @sqrt(@as(f32, 128)), result, 0.001);
}

test "dense, periodic single, short neighbor expansion, grouped rerank and independent linear verification" {
    try t.expectEqual(sel.Path.dense, sel.path(true, false, 0, 2048));
    const prefix = try sel.Row.dense(2047);
    try t.expectEqual(2047, prefix.count());
    for (prefix.blocks[0..prefix.n], 0..) |b, i| try t.expectEqual(i, b);
    var work: sel.Work = .{};
    var scores: [3100]f32 = undefined;
    for (&scores, 0..) |*x, i| x.* = @floatFromInt(i);
    var single: sel.Batch = .{ .offset = 12288, .rows = 1, .kind = sel.path(true, true, 12288, 1) };
    const row = try single.rank(0, scores[0..3072], &work, 1);
    try t.expectEqual(512, row.n);
    try t.expectEqual(2560, row.blocks[0]);
    try t.expect(work.reusable(1, 12289, 32) and !work.reusable(2, 12289, 32));
    try t.expect(!work.reusable(1, 12289, 1));
    const reuse = try sel.Row.reuse(&work, 12292);
    try t.expectEqual(2052, reuse.count());
    try t.expectEqual(512, st.reusablePrefix(row.blocks[0..row.n], &reuse));
    for ([_]usize{ 2, 4, 64, 65, 1024 }) |n| {
        const offset = 11000;
        var b: sel.Batch = .{ .offset = offset, .rows = n, .kind = sel.path(true, false, offset, n) };
        if (n > 64) {
            for (0..8) |_| try b.group(scores[0 .. (offset + n) / 4]);
            try b.finishGroups();
            try t.expect(b.n <= 2048 + n / 4 + 64);
        }
        for (0..n) |r| {
            const end = offset + r + 1;
            const size = if (b.visible(end)) |v| v.len else end / 4;
            const picked = try b.rank(r, scores[0..size], &work, 11);
            for (picked.blocks[0..picked.n]) |id| try t.expect((id + 1) * 4 <= end);
            try t.expect(picked.n <= if (r + 1 == n and n <= 64) @as(usize, 1024) else 512);
        }
        try t.expectEqual(sel.Path.exact, sel.path(true, true, offset, n));
    }
}

test "default and generation guards" {
    const off: st.Identity = .{};
    try off.checkRound(4, true, true);
    try t.expect(off.restores(.{}));
    for ([_]st.Mode{ .shadow, .bf16, .int8 }) |m| {
        const guard: st.Identity = .{ .mode = m, .epoch = 2 };
        try t.expect(!guard.restores(.{ .mode = m, .epoch = 1 }) and !guard.restores(guard) and !off.restores(guard));
        try t.expectError(error.HkvGraphDisabled, guard.checkRound(1, false, true));
        try t.expectError(error.TreesNotBuilt, guard.checkRound(1, true, false));
        try t.expectError(error.HkvSingleStream, guard.checkRound(2, false, false));
        try guard.checkRound(1, false, false);
    }
}

test "eight fixed-width means, lower IDs win ties and verify never warms the next step" {
    const q = try t.allocator.alloc(h.Query, 65);
    defer t.allocator.free(q);
    @memset(q, @splat(@splat(0)));
    q[63][0][0] = 8;
    q[64][0][0] = 19; // Reranked by the row loop, outside the eight means.
    for (0..8) |i| try t.expectEqual(@as(f32, if (i == 7) 1 else 0), sel.mean(q, i)[0][0]);
    var b: sel.Batch = .{ .offset = 4095, .rows = 4, .kind = sel.path(true, true, 4095, 4) };
    const scores: [1024]f32 = @splat(11);
    var pending: sel.Work = .{};
    for (0..4) |r| {
        const row = try b.rank(r, &scores, &pending, 3);
        try t.expectEqual(2048 + r, row.count());
        for (row.blocks[0..row.n], 0..) |id, i| try t.expectEqual(i, id);
        try t.expectEqual(0, pending.count);
    }
    const short: st.Layout = .{ .mode = .int8, .interval = 16 };
    var warm: sel.Work = .{ .epoch = 4, .end = 4099, .refresh = 4099, .count = 1024, .warm = true };
    for (&warm.blocks, 0..) |*id, i| id.* = @intCast(i);
    for (1..17) |step| {
        try t.expect(warm.reusable(4, warm.end, short.interval));
        const row = try sel.Row.reuse(&warm, warm.end + 1);
        try t.expectEqual(4099 + step, row.count());
        try t.expect(row.count() <= short.recallRows());
        warm.end += 1;
    }
    try t.expect(!warm.reusable(4, warm.end, short.interval));
    try t.expectError(error.BadRange, b.rank(0, scores[0..1023], &pending, 3));
}
