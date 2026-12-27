//! Per-layer transaction and compact placement. A stage can overwrite only the uncommitted suffix.
const std = @import("std");
const h = @import("hkv_bridge.zig");
const sel = @import("hkv_select.zig");
const A = std.mem.Allocator;

test {
    _ = @import("hkv_dflash2_test.zig");
}

pub const Mode = enum { off, shadow, bf16, int8 };

pub const Layout = struct {
    mode: Mode = .off,
    hot: usize = 512,
    interval: usize = 32,
    index_width: usize = 256,
    stage_rows: usize = 1028,
    cap: usize = 0,

    pub fn of(policy: anytype, cap: usize) Layout {
        const p = policy.hkv;
        return .{
            .mode = std.meta.stringToEnum(Mode, @tagName(p.mode)).?,
            .hot = p.hot_tokens,
            .interval = p.refresh_interval,
            .index_width = if (p.index_mode == .int8) 132 else 256,
            .stage_rows = std.mem.alignForward(usize, @min(sel.max_chunk, @max(policy.prefill_step, policy.fill_rows)), 4) + 4,
            .cap = cap,
        };
    }

    pub fn baseline(l: Layout) usize {
        return l.cap * 2048 + 20 * 256 + (l.cap / 4 + 1) * 256;
    }

    pub fn reduced(l: Layout) bool {
        return l.mode == .int8 or l.mode == .bf16;
    }

    pub fn indexBytes(l: Layout) usize {
        return std.mem.alignForward(usize, (l.cap / 4 + 1) * l.index_width, 256);
    }

    pub fn recallRows(l: Layout) usize {
        // One shared staging destination for a multi-row union, including causal BF16 tails.
        return if (l.mode == .int8) @max(8192, 4096 + std.mem.alignForward(usize, l.interval + 3, 4)) else 5120;
    }

    pub fn stageBytes(l: Layout) usize {
        return l.stage_rows * (2048 + 256 + @as(usize, if (l.index_width == 132) 64 else 0));
    }

    pub fn bytes(l: Layout) usize {
        if (!l.reduced()) return l.baseline();
        return (l.hot + l.recallRows()) * 2048 + l.indexBytes() + l.stageBytes();
    }

    pub fn offsets(l: Layout, base: u64) Addresses {
        const stage = base + l.hot * 2048;
        const index = stage + l.stageBytes();
        return .{
            .hot = base,
            .stage = stage,
            .raw = stage + l.stage_rows * 2048,
            .pooled = if (l.index_width == 132) stage + l.stage_rows * 2304 else index,
            .index = index,
            .slot = index + l.indexBytes(),
        };
    }
};

pub const Addresses = struct { hot: u64, stage: u64, raw: u64, pooled: u64, index: u64, slot: u64 };

pub const Identity = struct {
    mode: Mode = .off,
    epoch: u64 = 0,

    pub fn permitsNative(self: Identity) bool {
        return self.mode == .off;
    }

    pub fn restores(self: Identity, other: Identity) bool {
        return self.permitsNative() and other.permitsNative() and self.epoch == other.epoch;
    }

    pub fn checkRound(self: Identity, n: usize, tree: bool, graph: bool) !void {
        if (self.permitsNative()) return;
        if (n != 1) return error.HkvSingleStream;
        if (tree) return error.TreesNotBuilt;
        if (graph) return error.HkvGraphDisabled;
    }
};

pub const Layer = struct {
    layout: Layout,
    id: usize,
    base: u64,
    cold: h.Store,
    raw_file: h.Store,
    committed_len: usize = 0,
    epoch: u64 = 1,
    hot_from: usize = 0,
    tail: h.Block = std.mem.zeroes(h.Block),
    raw_tail: h.Raw = std.mem.zeroes(h.Raw),
    staged: []h.Block,
    raw: []h.Raw,
    staged_len: usize = 0,
    call: sel.Call = .user_append,
    work: sel.Work = .{},
    pending: sel.Work = .{},
    // One entry per speculative refresh. A keep may land between any two of them.
    pending_candidate_worksets: std.ArrayList(sel.Work) = .empty,
    candidate_index: []u8,
    resident: usize = 0,
    // Two banks share 8192 rows. Speculative refreshes can overwrite only the inactive bank.
    bank: usize = 0,
    trial_bank: usize = 0,
    protected_prefix: usize = 0,
    cached: []h.Block = &.{},
    cached_ids: [512]u32 = undefined,
    cached_count: usize = 0,
    cached_epoch: u64 = 0,
    raw_src: u64 = 0,
    device: bool = false,
    dense_resident: usize = 0,
    packed_cache: []u8 = &.{},
    refreshes: u64 = 0,
    mismatches: u64 = 0,
    // INT8 scoring keeps a host mirror for FP32 dequantization, never a full-window host KV array.
    index: []u8,

    pub fn init(a: A, io: std.Io, dir: []const u8, l: Layout, id: usize, base: u64) !Layer {
        return initFor(a, io, dir, l, id, base, false);
    }

    pub fn initFor(a: A, io: std.Io, dir: []const u8, l: Layout, id: usize, base: u64, device: bool) !Layer {
        var cold = try h.Store.init(a, io, dir, if (l.mode == .int8) 4128 else 8192);
        errdefer cold.deinit();
        var raw_file = try h.Store.init(a, io, dir, @sizeOf(h.Raw));
        errdefer raw_file.deinit();
        const staged = try a.alloc(h.Block, if (device) 0 else l.stage_rows / 4);
        errdefer a.free(staged);
        const raw = try a.alloc(h.Raw, staged.len);
        errdefer a.free(raw);
        const index = try a.alloc(u8, if (!device and l.index_width == 132) l.indexBytes() else 0);
        errdefer a.free(index);
        const candidate_index = try a.alloc(u8, if (l.index_width == 132) staged.len * 132 else 0);
        return .{ .layout = l, .id = id, .base = base, .cold = cold, .raw_file = raw_file, .staged = staged, .raw = raw, .index = index, .candidate_index = candidate_index, .device = device };
    }

    pub fn deinit(s: *Layer) void {
        const a = s.cold.gpa;
        s.cold.deinit();
        s.raw_file.deinit();
        a.free(s.staged);
        a.free(s.raw);
        a.free(s.index);
        a.free(s.candidate_index);
        a.free(s.cached);
        a.free(s.packed_cache);
        s.pending_candidate_worksets.deinit(a);
    }

    pub fn begin(s: *Layer, pos: usize, rows: usize) !void {
        return s.beginCall(.user_append, pos, rows);
    }

    pub fn beginCall(s: *Layer, call: sel.Call, pos: usize, rows: usize) !void {
        if (pos != s.committed_len or rows == 0 or rows > sel.max_chunk or rows + pos % 4 > s.layout.stage_rows or pos + rows > s.layout.cap)
            return error.BadStage;
        if (s.staged_len != 0) return error.MissingKeep;
        s.call = call;
        s.trial_bank = s.bank;
        s.protected_prefix = 0;
        s.staged_len = rows;
        s.pending = if (call == .spec_verify or (s.device and rows == 1)) s.work else .{};
        s.pending_candidate_worksets.clearRetainingCapacity();
        if (s.device) return;
        s.staged[0] = s.tail;
        s.raw[0] = s.raw_tail;
    }

    pub fn complete(s: *const Layer) usize {
        return (s.committed_len % 4 + s.staged_len) / 4;
    }

    pub fn indexRecord(s: *const Layer, id: usize) []const u8 {
        const first = s.committed_len / 4;
        std.debug.assert(id < first + s.complete());
        if (s.call == .spec_verify and id >= first) return s.candidate_index[(id - first) * 132 ..][0..132];
        return s.index[id * 132 ..][0..132];
    }

    /// Each query's upper bound includes only blocks complete by that row. No grouped or neighbor candidates.
    pub fn verifySegment(s: *Layer, r: usize, rows: []sel.Row, scorer: anytype) !sel.Segment {
        if (s.call != .spec_verify or r >= s.staged_len or rows.len != s.staged_len - r) return error.BadRange;
        const pos = s.committed_len + r;
        const seg = sel.Segment.plan(s.layout.mode == .int8, pos, rows.len, s.layout.interval, s.epoch, &s.pending);
        var batch: sel.Batch = .{ .offset = pos, .rows = seg.len, .kind = if (seg.action == .refresh) .decode else .exact };
        for (rows[0..seg.len], 0..) |*row, i| {
            const end = pos + i + 1;
            if (seg.action == .dense or (seg.action == .exact and end / 4 <= 512)) {
                row.* = try sel.Row.dense(end);
            } else if (seg.action == .reuse or (seg.action == .refresh and i != 0)) {
                row.* = try sel.Row.reuse(&s.pending, end);
                s.pending.end = end;
            } else {
                const scores = try scorer.verifyScores(r + i, if (seg.action == .refresh) pos / 4 else end / 4);
                row.* = try batch.rank(i, scores, &s.pending, s.epoch);
                if (seg.action == .refresh) try s.pending_candidate_worksets.append(s.cold.gpa, s.pending);
            }
        }
        return seg;
    }

    pub fn banked(s: *const Layer) bool {
        return s.call == .spec_verify and s.layout.mode == .int8 and s.layout.interval == 32 and
            s.staged_len <= 16 and s.work.count <= 512 and s.committed_len >= sel.dense_limit;
    }

    pub fn selectBank(s: *Layer, refresh: bool, previous: usize) void {
        if (!s.banked()) {
            s.trial_bank = 0;
        } else if (refresh) {
            s.protected_prefix = previous;
            s.trial_bank = 4096 - s.bank;
        }
    }

    pub fn slot(s: *const Layer) u64 {
        return s.layout.offsets(s.base).slot + s.trial_bank * 512;
    }

    /// A speculative cut never rewinds a published record. Only a refresh query inside the kept prefix counts.
    fn acceptVerify(s: *Layer, end: usize) void {
        const before = s.work.refresh;
        for (s.pending_candidate_worksets.items) |*candidate| {
            if (candidate.refresh > end) break;
            s.work = candidate.*;
            s.refreshes += 1;
        }
        if (s.work.count != 0) s.work.end = end;
        if (s.pending.refresh == s.work.refresh) {
            s.bank = s.trial_bank;
        } else if (s.device and s.committed_len >= sel.dense_limit and before == 0 and s.work.count != 0 and
            s.pending_candidate_worksets.items[0].refresh == s.work.refresh)
        {
            // The off-grid cold start was accepted but its on-grid successor was rejected.
            s.bank = 1 - s.bank;
            s.resident = s.work.count;
        } else {
            // A cut between two new refreshes may have lost the intermediate set.
            s.resident = if (s.work.refresh == before and s.bank != s.trial_bank) s.protected_prefix else 0;
        }
    }

    // Packed records for all layers have reached disk before publishing any host-side length.
    pub fn publishDevice(s: *Layer, keep: usize) void {
        const end = s.committed_len + keep;
        if (s.call == .spec_verify or s.staged_len == 1) {
            s.acceptVerify(end);
        } else {
            s.work = if (keep == s.staged_len) s.pending else .{};
            s.bank = 0;
        }
        s.dense_resident = @min(s.dense_resident, end / 4);
        s.committed_len = end;
        s.hot_from = @max(s.hot_from, end / 4 -| s.layout.hot / 4);
        s.staged_len = 0;
        s.pending = .{};
        s.pending_candidate_worksets.clearRetainingCapacity();
    }

    pub fn commit(s: *Layer, keep: usize) !void {
        if (s.device) return error.BadStage;
        if (keep > s.staged_len) return error.BadKeep;
        const old = s.committed_len;
        const first = old / 4;
        const count = (old % 4 + keep) / 4;
        const a = s.cold.gpa;
        const data = try a.alloc(u8, s.cold.width * count);
        defer a.free(data);
        for (s.staged[0..count], 0..) |*src, i| try h.pack(src, data[i * s.cold.width ..][0..s.cold.width]);
        if (count > 0) {
            errdefer s.rollbackFiles(first) catch {};
            try s.cold.put(s.epoch, first, data);
            try s.raw_file.put(s.epoch, first, std.mem.sliceAsBytes(s.raw[0..count]));
            if (s.layout.mode == .shadow) {
                const check = try a.alloc(u8, data.len);
                defer a.free(check);
                const ids = try a.alloc(u32, count * 3);
                defer a.free(ids);
                for (ids[0..count], 0..) |*b, i| b.* = @intCast(first + i);
                _ = try s.cold.read(s.epoch, ids[0..count], check, ids[count..][0..count], ids[2 * count ..]);
                if (!std.mem.eql(u8, data, check)) {
                    s.mismatches += 1;
                    return error.ShadowMismatch;
                }
            }
        }
        const end = old + keep;
        if (s.call == .spec_verify and s.layout.index_width == 132)
            @memcpy(s.index[first * 132 ..][0 .. count * 132], s.candidate_index[0 .. count * 132]);
        if (end % 4 != 0) {
            s.tail = s.staged[count];
            s.raw_tail = s.raw[count];
        }
        s.clearSuffix(end % 4);
        s.committed_len = end;
        s.hot_from = @max(s.hot_from, end / 4 -| s.layout.hot / 4);
        if (s.call == .spec_verify) {
            s.acceptVerify(end);
        } else if (keep != s.staged_len) {
            try s.rollbackFiles(end / 4);
        } else {
            s.work = s.pending;
            s.bank = 0;
        }
        s.staged_len = 0;
        s.pending = .{};
        s.pending_candidate_worksets.clearRetainingCapacity();
    }

    fn clearSuffix(s: *Layer, from: usize) void {
        for (&s.tail) |*p| @memset(p[from..], @splat(0));
        @memset(s.raw_tail[from..], @splat(0));
    }

    fn rollbackFiles(s: *Layer, blocks: usize) !void {
        s.epoch = try s.cold.truncate(blocks);
        if (try s.raw_file.truncate(if (s.device) 0 else blocks) != s.epoch) return error.StaleEpoch;
        s.work = .{};
        s.pending = .{};
        s.pending_candidate_worksets.clearRetainingCapacity();
        s.resident = 0;
        s.bank = 0;
        s.trial_bank = 0;
        s.cached_count = 0;
        s.dense_resident = 0;
    }

    /// Caller drains the device stream first. The archived raw sidecar restores exact pooling across a cut.
    pub fn rewind(s: *Layer, keep: usize) !void {
        if (keep > s.committed_len) return error.BadRange;
        const b = keep / 4;
        // Device tails survive speculative cuts. Reset on block boundaries because the archive has no raw sidecar.
        if (s.device and keep % 4 != 0 and b < s.committed_len / 4) return error.BadRange;
        if (keep % 4 != 0 and b < s.committed_len / 4) {
            var buf: [8192]u8 = undefined;
            var id: [1]u32 = undefined;
            var map: [1]u32 = undefined;
            const req = [_]u32{@intCast(b)};
            _ = try s.cold.read(s.epoch, &req, &buf, &id, &map);
            _ = try s.raw_file.read(s.epoch, &req, std.mem.asBytes(&s.raw_tail), &id, &map);
            try h.unpack(buf[0..s.cold.width], &s.tail);
        }
        try s.rollbackFiles(b);
        s.clearSuffix(keep % 4);
        s.hot_from = b; // No stale ring contents survive a logical rewind.
        s.committed_len = keep;
        s.staged_len = 0;
    }
};

/// Head planes are contiguous. All placements use this stride, including the short, fully visible prefix.
pub fn plane(base: u64, cap: usize, head: usize, row: usize) u64 {
    return base + (head * cap + row) * 512;
}

pub fn compactToken(remap: []const u32, req: usize, position: usize) usize {
    return 4 * @as(usize, remap[req]) + position % 4;
}

pub const Source = enum { cold, hot, stage };

pub fn source(s: *const Layer, block: usize) Source {
    if (block >= s.committed_len / 4) return .stage;
    return if (block >= s.hot_from) .hot else .cold;
}

/// A slot reuses only a fully materialized prefix of complete blocks, never a partial or rejected block.
pub fn reusablePrefix(prev: []const u32, row: *const sel.Row) usize {
    var i: usize = 0;
    while (i < @min(prev.len, row.n) and prev[i] == row.blocks[i]) i += 1;
    return i;
}
