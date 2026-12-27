//! Compare the GPU reserve formula on finite scores to the production Zig selector, without a HIP runtime.
const std = @import("std");
const sel = @import("select");
const t = std.testing;

fn better(scores: []const f32, a: u32, b: u32) bool {
    return if (scores[a] == scores[b]) a < b else scores[a] > scores[b];
}

fn check(pos: usize, rows: usize, distinct: usize) !void {
    const a = t.allocator;
    var batch: sel.Batch = .{ .offset = pos, .rows = rows, .kind = .prefill };
    const total = (pos + rows) / 4;
    const width = pos / 4 -| 64;
    const scores = try a.alloc(f32, total);
    defer a.free(scores);
    const maximum = try a.alloc(f32, width);
    defer a.free(maximum);
    @memset(maximum, 0);
    const ids = try a.alloc(u32, total);
    defer a.free(ids);
    const members = try a.alloc(bool, width);
    defer a.free(members);
    @memset(members, false);
    for (0..8) |g| {
        @memset(scores, 1000); // All recent blocks would displace remote winners if eligible.
        for (0..width) |i| {
            scores[i] = @floatFromInt((i * (g + 5) + g) % 23);
            ids[i] = @intCast(i);
        }
        if (width > 512) {
            for (0..256) |j| scores[(g * 256 + j) % distinct] = 100;
            std.mem.sort(u32, ids[0..width], scores, better);
            for (ids[0..256]) |id| members[id] = true;
            for (maximum, scores[0..width]) |*v, s| v.* = @max(v.*, s);
        }
        try batch.group(scores);
    }
    try batch.finishGroups();
    const rescue = width > 512 and distinct < 512;
    try t.expectEqual(rescue, batch.exact_last);
    if (rescue) {
        for (maximum, members) |*v, won| if (won) {
            v.* = std.math.inf(f32);
        };
        std.mem.sort(u32, ids[0..width], maximum, better);
        for (ids[0..512]) |id| members[id] = true;
    }
    var n: usize = 0;
    for (0..total) |i| {
        if (width > 512 and i < width and !members[i]) continue;
        ids[n] = @intCast(i);
        n += 1;
    }
    try t.expectEqualSlices(u32, ids[0..n], batch.candidates[0..batch.n]);
    for (1..rows + 1) |r| {
        const end = pos + r;
        if (width <= 512 or (r == rows and rescue)) {
            try t.expect(batch.visible(end) == null);
        } else {
            const visible = n - (total - end / 4);
            try t.expectEqualSlices(u32, ids[0..visible], batch.visible(end).?);
        }
    }
}

test "HKV reserve parity at the history, overlap and causal boundaries" {
    for ([_]usize{ 511, 512, 575, 576, 577, 118784 / 4 }) |blocks| {
        for ([_]usize{ 256, 257, 511, 512, 513, 2048 }) |distinct| {
            if (blocks > 576 and distinct > blocks - 64) continue;
            try check(blocks * 4 + 3, 65, distinct);
            try check(blocks * 4, 1024, distinct);
        }
    }
}
