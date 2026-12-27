//! Select complete blocks in chronological order. Only the last non-speculative question row can expand.
const std = @import("std");
const bridge = @import("hkv_bridge.zig");
test {
    _ = @import("hkv_quality_test.zig");
}

pub const Call = enum { user_append, spec_verify };
pub const Path = enum { dense, exact, decode, question, prefill };
pub const max_chunk = 1024;
pub const candidate_cap = 8 * 256 + 64 + max_chunk / 4 + 1;
pub const max_blocks = 1024 + 513;
pub const dense_limit = 2048;
pub const question_rows = 64;

/// Bound append and PLE prefetch at both 64-row boundaries even when a checkpoint splits a question.
pub fn appendRows(int8: bool, total: usize, at: usize, limit: usize) usize {
    const left = total - at;
    if (int8 and total > 3 * question_rows and left > 2 * question_rows)
        return @min(limit, left - 2 * question_rows);
    if (int8 and total > 2 * question_rows and left > question_rows)
        return @min(limit, left - question_rows);
    return @min(limit, left);
}

/// Base ranking policy. A verification window applies the single-step policy at each absolute segment start.
pub fn path(quantized: bool, verify: bool, offset: usize, rows: usize) Path {
    if (offset + rows <= dense_limit) return .dense;
    if (!quantized or (verify and rows > 1)) return .exact;
    if (rows == 1) return .decode;
    return if (rows <= question_rows) .question else .prefill;
}

pub const Segment = struct {
    len: usize,
    action: enum { dense, exact, refresh, reuse },

    /// Position is zero-based. A cold start may be off-grid but never shifts the next refresh.
    pub fn plan(int8: bool, pos: usize, remaining: usize, interval: usize, epoch: u64, w: *const Work) Segment {
        if (pos < dense_limit) return .{ .len = @min(remaining, dense_limit - pos), .action = .dense };
        if (!int8) return .{ .len = remaining, .action = .exact };
        const phase = (pos - dense_limit) % interval;
        return .{
            .len = @min(remaining, interval - phase),
            .action = if (phase != 0 and w.reusable(epoch, pos, interval)) .reuse else .refresh,
        };
    }
};

pub const Work = struct {
    epoch: u64 = 0,
    end: usize = 0,
    refresh: usize = 0,
    count: usize = 0,
    warm: bool = false,
    blocks: [1024]u32 = undefined,

    pub fn reusable(w: *const Work, epoch: u64, pos: usize, interval: usize) bool {
        return w.refresh > dense_limit and w.epoch == epoch and w.end == pos and w.count >= 512 and w.refresh <= pos and
            pos + 1 - w.refresh < interval + @as(usize, @intFromBool(w.warm));
    }
};

/// A row's sorted full blocks followed by 0..3 tokens of its (private) partial block.
pub const Row = struct {
    blocks: [max_blocks]u32 = undefined,
    n: usize = 0,
    end: usize,

    pub fn count(r: *const Row) usize {
        return r.n * 4 + r.end % 4;
    }

    pub fn add(r: *Row, id: usize) !void {
        if (id >= r.end / 4 or (r.n > 0 and r.blocks[r.n - 1] >= id)) return error.InvalidSelection;
        if (r.n >= r.blocks.len) return error.SlotCapacity;
        r.blocks[r.n] = @intCast(id);
        r.n += 1;
    }

    pub fn dense(end: usize) !Row {
        var row: Row = .{ .end = end };
        for (0..end / 4) |b| try row.add(b);
        return row;
    }

    pub fn reuse(w: *const Work, end: usize) !Row {
        var row: Row = .{ .end = end };
        for (w.blocks[0..w.count]) |b| try row.add(b);
        // A warm prompt includes its last row. A decode refresh ranks history before the query.
        const ranked = if (w.warm) w.refresh else w.refresh - 1;
        for (ranked / 4..end / 4) |b| try row.add(b);
        return row;
    }
};

const Score = struct {
    id: u32,
    value: f32,

    fn better(_: void, x: Score, y: Score) bool {
        return x.value > y.value or (x.value == y.value and x.id < y.id);
    }
};

/// Keep a bounded heap, with the worst winner at the root, then return the winners in score order.
fn top(scores: []const f32, candidates: ?[]const u32, out: []Score) ![]Score {
    const n = @min(out.len, scores.len);
    for (scores, 0..) |v, i| {
        if (!std.math.isFinite(v)) return error.NonFinite;
        const x: Score = .{ .id = if (candidates) |c| c[i] else @intCast(i), .value = v };
        if (i < n) {
            var j = i;
            while (j > 0 and Score.better({}, out[(j - 1) / 2], x)) : (j = (j - 1) / 2) out[j] = out[(j - 1) / 2];
            out[j] = x;
        } else if (Score.better({}, x, out[0])) {
            var j: usize = 0;
            while (2 * j + 1 < n) {
                var c = 2 * j + 1;
                if (c + 1 < n and Score.better({}, out[c], out[c + 1])) c += 1;
                if (!Score.better({}, x, out[c])) break;
                out[j] = out[c];
                j = c;
            }
            out[j] = x;
        }
    }
    std.mem.sort(Score, out[0..n], {}, Score.better);
    return out[0..n];
}

fn unique(ids: []u32) usize {
    std.mem.sort(u32, ids, {}, std.sort.asc(u32));
    var n: usize = 0;
    for (ids) |b| {
        if (n > 0 and ids[n - 1] == b) continue;
        ids[n] = b;
        n += 1;
    }
    return n;
}

pub fn mean(q: []const bridge.Query, group: usize) bridge.Query {
    // The Qwen4 reference uses eight equal means. The remainder still runs per-row reranking.
    const n = q.len / 8;
    const start = group * n;
    const end = start + n;
    var avg: bridge.Query = @splat(@splat(0));
    for (q[start..end]) |*row| {
        for (&avg, row) |*dst, *src| for (dst, src) |*x, v| {
            x.* += v;
        };
    }
    for (&avg) |*head| for (head) |*x| {
        x.* /= @floatFromInt(n);
    };
    return avg;
}

pub const Batch = struct {
    offset: usize,
    rows: usize,
    kind: Path,
    candidates: [candidate_cap]u32 = undefined,
    n: usize = 0,
    groups: usize = 0,
    reserve: [8 * 256]Score = undefined,
    exact_last: bool = false,
    extra: [12 * 64 * 3 + 512]u32 = undefined,
    extras: usize = 0,

    pub fn group(b: *Batch, scores: []const f32) !void {
        if (b.rows > max_chunk or b.groups >= 8 or scores.len != (b.offset + b.rows) / 4) return error.BadRange;
        // Local blocks are included separately. Never spend a group slot on them or on a future row.
        const history = b.offset / 4 -| 64;
        const ranked = if (history > 512) history else 0;
        for (scores[ranked..]) |v| if (!std.math.isFinite(v)) return error.NonFinite;
        if (ranked != 0) {
            var winners: [512]Score = undefined;
            const best = try top(scores[0..ranked], null, &winners);
            for (best[0..256], b.candidates[b.n..][0..256]) |x, *id| id.* = x.id;
            @memcpy(b.reserve[b.n..][0..256], best[256..]);
            b.n += 256;
        }
        b.groups += 1;
    }

    pub fn finishGroups(b: *Batch) !void {
        if (b.groups != 8 or b.rows > max_chunk) return error.BadRange;
        const history = b.offset / 4 -| 64;
        if (history > 512) {
            if (b.n != 2048) return error.BadRange;
            b.n = unique(b.candidates[0..b.n]);
            if (b.n < 512) {
                // No ID outside every group's top 512 can win. Sort so each remaining ID first occurs at its max.
                std.mem.sort(Score, &b.reserve, {}, Score.better);
                for (&b.reserve) |x| {
                    if (std.mem.indexOfScalar(u32, b.candidates[0..b.n], x.id) != null) continue;
                    b.candidates[b.n] = x.id;
                    b.n += 1;
                    if (b.n == 512) break;
                }
                std.debug.assert(b.n == 512);
                std.mem.sort(u32, b.candidates[0..b.n], {}, std.sort.asc(u32));
                // Overlap leaves space for one independent top 512 even if every ID is new.
                b.exact_last = true;
            }
        } else if (b.n != 0) return error.BadRange;
        const start = if (history > 512) history else 0;
        for (start..(b.offset + b.rows) / 4) |id| {
            b.candidates[b.n] = @intCast(id);
            b.n += 1;
        }
    }

    pub fn visible(b: *const Batch, end: usize) ?[]const u32 {
        if (b.kind != .prefill) return null;
        if (end / 4 <= 512 or b.offset / 4 <= 512 + 64) return null;
        if (b.exact_last and end == b.offset + b.rows) return null;
        var n = b.n;
        while (n != 0 and b.candidates[n - 1] >= end / 4) n -= 1;
        return b.candidates[0..n];
    }

    pub fn rank(b: *Batch, r: usize, scores: []const f32, pending: *Work, epoch: u64) !Row {
        const end = b.offset + r + 1;
        const candidates = b.visible(end);
        const ranked = if (b.kind == .decode) end - 1 else end;
        if (scores.len != (if (candidates) |c| c.len else ranked / 4)) return error.BadRange;
        var buf: [512]Score = undefined;
        const best = try top(scores, candidates, &buf);
        var row: Row = .{ .end = end, .n = best.len };
        for (best, 0..) |x, j| row.blocks[j] = x.id;
        std.mem.sort(u32, row.blocks[0..row.n], {}, std.sort.asc(u32));
        const warm = b.kind == .question and r + 1 == b.rows;
        if (b.kind == .question and r + 12 >= b.rows) {
            for (best[0..@min(64, best.len)]) |x| {
                for (x.id -| 1..@min(x.id + 2, (b.offset + b.rows) / 4)) |id| {
                    b.extra[b.extras] = @intCast(id);
                    b.extras += 1;
                }
            }
            if (warm) {
                const seeds = @min(1024, unique(b.extra[0..b.extras]));
                var merged: [1536]u32 = undefined;
                @memcpy(merged[0..seeds], b.extra[0..seeds]);
                @memcpy(merged[seeds..][0..row.n], row.blocks[0..row.n]);
                var total = unique(merged[0 .. seeds + row.n]);
                if (total > 1024) {
                    @memcpy(merged[0..seeds], b.extra[0..seeds]);
                    @memcpy(merged[seeds..1024], row.blocks[0 .. 1024 - seeds]);
                    total = unique(merged[0..1024]);
                }
                @memcpy(row.blocks[0..total], merged[0..total]);
                row.n = total;
            }
        }
        if (warm or b.kind == .decode) {
            pending.* = .{ .epoch = epoch, .end = end, .refresh = end, .count = row.n, .warm = warm };
            @memcpy(pending.blocks[0..row.n], row.blocks[0..row.n]);
            // A refresh can fall on the fourth row for off-grid starts and non-multiple-of-four periods.
            if (ranked / 4 < end / 4) try row.add(ranked / 4);
        }
        return row;
    }
};
