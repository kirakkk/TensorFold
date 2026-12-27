//! Stress the production union planner with redundant group winners and divergent per-row preferences.
const std = @import("std");
const h = @import("hkv_bridge.zig");
const t = std.testing;
const sel = h.select;

// Legacy selector on identical scores. All groups pick 0..256, then append local blocks before per-row fallback.
fn legacyVisible(pos: usize, end: usize, out: *[512]u32) ?[]const u32 {
    if (end / 4 <= 512) return null;
    const local = @max(256, pos / 4 -| 64);
    if (256 + end / 4 - local < 512) return null;
    for (out, 0..) |*id, i| id.* = @intCast(if (i < 256) i else local + i - 256);
    return out;
}

fn coldReads(rows: []const sel.Row, pos: usize, map: []u32, one: bool) !usize {
    var all: [h.prefill_rows / 4]u32 = undefined;
    var at: usize = 0;
    var reads: usize = 0;
    while (at < rows.len) {
        const plan = try h.unionRows(rows[at..], pos, rows.len, 2052, map, &all);
        if (one) try t.expectEqual(rows.len, plan.n);
        for (plan.blocks) |id| reads += @intFromBool(id < pos / 4 -| 128);
        at += plan.n;
    }
    return reads;
}

test "HKV prefill 32768 and 119808 inputs, redundant groups no longer multiply IO by sub-batches" {
    const a = t.allocator;
    const rows = try a.alloc(sel.Row, sel.max_chunk);
    defer a.free(rows);
    const map = try a.alloc(u32, 119808 / 4);
    defer a.free(map);
    const means = try a.alloc(f32, map.len);
    defer a.free(means);
    @memset(means, 1);
    for ([_]usize{ 1024, 512 }) |chunk| {
        var before: u64 = 0;
        var after: u64 = 0;
        var bound: u64 = 0;
        for (0..119808 / chunk) |i| {
            const pos = i * chunk;
            const limit = pos + chunk;
            var b: sel.Batch = .{ .offset = pos, .rows = chunk, .kind = sel.path(true, false, pos, chunk) };
            if (b.kind == .prefill) {
                for (0..8) |_| try b.group(means[0 .. limit / 4]);
                try b.finishGroups();
            }
            // Account for ten independent layers with identical adversarial scores.
            for ([_]bool{ true, false }) |legacy| {
                for (rows[0..chunk], 0..) |*row, r| {
                    const end = pos + r + 1;
                    row.* = .{ .end = end };
                    var frozen: [512]u32 = undefined;
                    const ids = if (legacy) legacyVisible(pos, end, &frozen) else b.visible(end);
                    if (!legacy and pos / 4 > 2112) {
                        if (end == limit) try t.expect(ids == null) else try t.expect(ids != null);
                    }
                    if (ids) |visible| {
                        try t.expect(visible.len >= 512);
                        const source = visible[0..512];
                        @memcpy(row.blocks[0..source.len], source);
                        row.n = source.len;
                    } else {
                        row.n = @min(512, end / 4);
                        const begin = (r * 24) % (end / 4 - row.n + 1);
                        for (row.blocks[0..row.n], 0..) |*id, j| id.* = @intCast(begin + j);
                    }
                }
                const blocks = try coldReads(rows[0..chunk], pos, map, !legacy);
                if (legacy) {
                    before += blocks * 10 * 4096;
                } else {
                    try t.expect(blocks <= @min(pos / 4 -| 128, 2048));
                    after += blocks * 10 * 4096;
                }
            }
            bound += @as(u64, @min(pos / 4 -| 128, 2048)) * 10 * 4096;
            if (limit == 32768 or limit == 119808) {
                const actual: u64 = if (limit == 32768) 21007765504 else 120653885440;
                std.debug.print("HKV sim chunk={d} input={d} layers=10 synthetic_old={d} synthetic_new={d} worst={d} prior_real={d}\n", .{ chunk, limit, before, after, bound, actual });
                try t.expect(after <= bound and before >= 4 * after);
                const ceiling: u64 = if (limit == 32768) 4500000000 else 22000000000;
                try t.expect(after <= ceiling);
                if (chunk == 1024) try t.expect(bound <= ceiling);
                try t.expect(actual >= 4 * bound);
            }
        }
    }
}

test "HKV SIMD scores 30003 keys and split records preserve every FP32 and BF16 bit" {
    const a = t.allocator;
    const n = 30003;
    const index = try a.alloc([132]u8, n);
    defer a.free(index);
    const out = try a.alloc(f32, n);
    defer a.free(out);
    var rng = std.Random.DefaultPrng.init(9301);
    var q: h.Query = undefined;
    for (&q) |*head| for (head) |*v| {
        v.* = 2 * rng.random().float(f32) - 1;
    };
    for (index, 0..) |*record, i| {
        rng.random().bytes(record);
        std.mem.writeInt(u16, record[128..130], @intCast(1 + i * 379 % 0x7bff), .little);
    }
    h.scoreKeys(&q, std.mem.sliceAsBytes(index), out);
    for (index, out) |*record, v| try t.expectEqual(@as(u32, @bitCast(h.score(&q, record))), @as(u32, @bitCast(v)));
    var bytes: [4128]u8 = undefined;
    rng.random().bytes(&bytes);
    for (0..16) |j| std.mem.writeInt(u16, bytes[4096 + 2 * j ..][0..2], @intCast(1 + 1991 * j), .little);
    var block: h.Block = undefined;
    try h.unpack(&bytes, &block);
    for (0..16) |j| {
        const scale: f16 = @bitCast(std.mem.readInt(u16, bytes[4096 + j * 2 ..][0..2], .little));
        for (0..256) |d| try t.expectEqual(h.bf16(h.signed(bytes[256 * j + d]) * @as(f32, scale)), block[j / 4][j % 4][d]);
    }
}
