//! CPU replay of the actual layer transaction, selector, packed history and causal attention inputs.
const std = @import("std");
const t = std.testing;
const h = @import("hkv_bridge.zig");
const sel = h.select;
const st = h.state;

const cap = 4096;
const blocks = cap / 4;
const start = 2045;

fn archiveBytes(store: *const h.Store, count: usize) usize {
    if (h.win.enabled and store.width == 4128) return (count + count / 128) * 4096;
    return count * store.width;
}

fn checkWork(a: *const sel.Work, b: *const sel.Work) !void {
    try t.expectEqual(a.epoch, b.epoch);
    try t.expectEqual(a.end, b.end);
    try t.expectEqual(a.refresh, b.refresh);
    try t.expectEqual(a.warm, b.warm);
    try t.expectEqualSlices(u32, a.blocks[0..a.count], b.blocks[0..b.count]);
}

fn checkRow(a: *const sel.Row, b: *const sel.Row) !void {
    try t.expectEqual(a.end, b.end);
    try t.expectEqualSlices(u32, a.blocks[0..a.n], b.blocks[0..b.n]);
    for (b.blocks[0..b.n], 0..) |id, i| {
        try t.expect(id < b.end / 4);
        if (i > 0) try t.expect(id > b.blocks[i - 1]);
    }
}

fn rank(l: *st.Layer, scores: anytype, rows: []sel.Row) !void {
    var r: usize = 0;
    while (r < rows.len) {
        const part = try l.verifySegment(r, rows[r..], scores);
        try t.expect(part.len > 0);
        r += part.len;
    }
}

const Fixed = struct {
    scores: [blocks]f32 = undefined,

    pub fn verifyScores(f: *Fixed, r: usize, n: usize) ![]const f32 {
        for (f.scores[0..n], 0..) |*v, i| v.* = @floatFromInt((i * 347 + 91 * r) % 997);
        return f.scores[0..n];
    }
};

fn fill(l: *st.Layer, call: sel.Call, n: usize) !void {
    try l.beginCall(call, l.committed_len, n);
    for (0..n) |i| {
        const r = l.committed_len % 4 + i;
        const x = h.bf16(@floatFromInt((l.committed_len + i) % 251 + 1));
        for (&l.staged[r / 4]) |*p| @memset(&p[r % 4], x);
        @memset(&l.raw[r / 4][r % 4], x);
    }
}

test "HKV DFlash2 every cut of every lane width and old tail, rejected refresh never publishes" {
    var layer = try st.Layer.init(t.allocator, t.io, ".", .{ .cap = cap, .mode = .int8 }, 3, 0);
    defer layer.deinit();
    var f: Fixed = .{};
    var rows: [16]sel.Row = undefined;
    for ([_]usize{ 1024, 1024, 24 }) |n| {
        try fill(&layer, .user_append, n);
        try layer.commit(n);
    }
    for (0..4) |tail| {
        const pos = 2076 + tail;
        for (1..17) |n| {
            try fill(&layer, .spec_verify, 4 + tail);
            try rank(&layer, &f, rows[0 .. 4 + tail]);
            try layer.commit(4 + tail);
            const w = layer.work;
            try t.expectEqual(2073, w.refresh);
            const refreshes = layer.refreshes;
            const written = layer.cold.stats.bytes_written;
            const raw_written = layer.raw_file.stats.bytes_written;
            try fill(&layer, .spec_verify, n);
            try rank(&layer, &f, rows[0..n]);
            const crossing = pos + n > 2080;
            try t.expectEqual(@intFromBool(crossing), layer.pending_candidate_worksets.items.len);
            try t.expectEqual(if (crossing) @as(usize, 2081) else 2073, layer.pending.refresh);
            try t.expectEqual(written, layer.cold.stats.bytes_written);
            try t.expectEqual(raw_written, layer.raw_file.stats.bytes_written);
            try checkWork(&w, &layer.work);
            try t.expectEqual(pos, layer.committed_len);
            try t.expectError(error.MissingKeep, layer.beginCall(.spec_verify, pos, 1));
            // Replay this staged window with every possible keep, including cancellation and pending-only.
            for (0..n + 1) |k| {
                if (k != 0) {
                    try fill(&layer, .spec_verify, n);
                    try rank(&layer, &f, rows[0..n]);
                }
                const pending = layer.pending;
                layer.resident = pending.count;
                const old_writes = layer.cold.stats.bytes_written;
                const old_refreshes = layer.refreshes;
                try layer.commit(k);
                const end = pos + k;
                const accepted = end > 2080;
                var expected = if (accepted) pending else w;
                expected.epoch = layer.epoch;
                expected.end = end;
                try checkWork(&expected, &layer.work);
                try t.expectEqual(end, layer.committed_len);
                try t.expectEqual(end / 4, layer.cold.stats.archived_blocks);
                try t.expectEqual(end / 4, layer.raw_file.stats.archived_blocks);
                try t.expectEqual(old_writes + archiveBytes(&layer.cold, end / 4) - archiveBytes(&layer.cold, pos / 4), layer.cold.stats.bytes_written);
                try t.expectEqual(old_refreshes + @as(u64, @intFromBool(accepted)), layer.refreshes);
                if (k == 0) try t.expectEqual(refreshes, layer.refreshes);
                if (crossing and !accepted) try t.expectEqual(0, layer.resident);
                try t.expectEqual(0, layer.pending_candidate_worksets.items.len);
                for (0..4) |j| {
                    const x = if (j < end % 4) h.bf16(@floatFromInt((end / 4 * 4 + j) % 251 + 1)) else 0;
                    try t.expectEqual(x, layer.tail[3][j][0]);
                    try t.expectEqual(x, layer.raw_tail[j][0]);
                }
                try layer.rewind(2072);
                if (k < n) {
                    try fill(&layer, .spec_verify, 4 + tail);
                    try rank(&layer, &f, rows[0 .. 4 + tail]);
                    try layer.commit(4 + tail);
                }
            }
        }
    }
}

test "HKV DFlash2 slices through 2048 and multiple absolute refreshes, including interval one" {
    const rows = try t.allocator.alloc(sel.Row, sel.max_chunk);
    defer t.allocator.free(rows);
    var f: Fixed = .{};
    for ([_]st.Mode{ .bf16, .int8 }) |mode| {
        var layer = try st.Layer.init(t.allocator, t.io, ".", .{ .cap = cap, .mode = mode }, 7, 0);
        defer layer.deinit();
        for ([_]usize{ 1024, start - 1024 }) |n| {
            try fill(&layer, .user_append, n);
            try layer.commit(n);
        }
        for ([_]usize{ 1, 4, 16, 64, 65, 1024 }) |n| {
            try fill(&layer, .spec_verify, n);
            try rank(&layer, &f, rows[0..n]);
            try t.expectEqual(start, layer.committed_len);
            const marks = layer.pending_candidate_worksets.items;
            const expected = if (mode == .int8) (n -| 3 + 31) / 32 else 0;
            try t.expectEqual(expected, marks.len);
            for (marks, 0..) |*w, i| {
                try t.expectEqual(2049 + i * 32, w.refresh);
                try t.expect(!w.warm and w.count == 512);
            }
            for (rows[0..n], 0..) |*row, i| {
                const end = start + i + 1;
                try t.expectEqual(end, row.end);
                const completed = if (mode == .int8 and end > 2048) (end - 2049) % 32 + 1 else 0;
                const size = if (end <= 2048) end else if (mode == .bf16) 2048 + end % 4 else 2048 + completed;
                try t.expectEqual(size, row.count());
                for (row.blocks[0..row.n]) |id| try t.expect(id < end / 4);
            }
            const k = if (n == 1024) 79 else n;
            try layer.commit(k);
            if (mode == .int8 and k > 3) try t.expectEqual(2049 + (k - 4) / 32 * 32, layer.work.refresh);
            try layer.rewind(start);
        }
        layer.layout.interval = 1;
        try fill(&layer, .spec_verify, 16);
        try rank(&layer, &f, rows[0..16]);
        if (mode == .int8) {
            const marks = layer.pending_candidate_worksets.items;
            try t.expectEqual(13, marks.len);
            // The row at 2051 closes a block. Rank [0,2051), then include that new block once as a delta.
            try t.expectEqual(511, marks[3].blocks[511]);
            try t.expectEqual(513, rows[6].n);
            try t.expectEqual(512, rows[6].blocks[512]);
            const next = try sel.Row.reuse(&marks[3], 2053);
            try t.expectEqual(2053, next.count());
        }
        try layer.commit(9);
        if (mode == .int8) try t.expectEqual(2054, layer.work.refresh);
    }
}

// A synthetic QSA fixture with two 256-wide KV heads, four active coordinates, and full 128-wide index records.
const Replay = struct {
    layer: st.Layer,
    history: []h.Block,
    pooled: []h.Index,
    trial: [5]h.Index = undefined,
    scores: [blocks]f32 = undefined,
    tokens: [16]u32 = undefined,
    provisional_winners: usize = 0,

    fn init(mode: st.Mode) !Replay {
        var l = try st.Layer.init(t.allocator, t.io, ".", .{ .mode = mode, .cap = cap, .index_width = if (mode == .int8) 132 else 256 }, 3, 0);
        errdefer l.deinit();
        @memset(l.index, 0xcd);
        const history = try t.allocator.alloc(h.Block, blocks);
        errdefer t.allocator.free(history);
        return .{ .layer = l, .history = history, .pooled = try t.allocator.alloc(h.Index, blocks) };
    }

    fn deinit(s: *Replay) void {
        s.layer.deinit();
        t.allocator.free(s.pooled);
        t.allocator.free(s.history);
    }

    fn value(id: u32, coord: usize) f32 {
        const x = (id +% @as(u32, @intCast(coord)) *% 7919) *% 2654435761;
        return @as(f32, @floatFromInt(x >> 23)) / 128 - 2;
    }

    fn stage(s: *Replay, call: sel.Call, n: usize, kept: usize) !void {
        const l = &s.layer;
        const pos = l.committed_len;
        try l.beginCall(call, pos, n);
        for (0..n) |i| {
            const target: u32 = @intCast((pos + i) * 331 % 248320);
            const id = if (i < kept) target else target ^ 0x1fff;
            if (call == .spec_verify) s.tokens[i] = id;
            const r = pos % 4 + i;
            for (&l.staged[r / 4], 0..) |*plane, p| {
                const v = &plane[r % 4];
                @memset(v, 0);
                for (v[0..4], 0..) |*x, j| x.* = h.bf16(value(id, p * 4 + j));
            }
            for (&l.raw[r / 4][r % 4], 0..) |*x, j| x.* = h.bf16(value(id, j + 23));
        }
        for (0..l.complete()) |b| {
            const block = pos / 4 + b;
            var rec: [8192]u8 = undefined;
            try h.pack(&l.staged[b], rec[0..l.cold.width]);
            try h.unpack(rec[0..l.cold.width], &s.history[block]);
            // The host fixture uses four-row means and a position-dependent rotation surrogate.
            const dst = if (call == .spec_verify) &s.trial[b] else &s.pooled[block];
            for (dst, 0..) |*x, j| {
                var total: f32 = 0;
                for (&l.raw[b]) |*row| total += h.float(row[(j + block) % 128]);
                x.* = h.bf16(total * 0.25);
            }
            if (l.layout.index_width == 132) {
                const idx = if (call == .spec_verify) l.candidate_index[b * 132 ..] else l.index[block * 132 ..];
                try h.packIndex(dst, idx[0..132]);
            }
        }
    }

    fn keep(s: *Replay, n: usize) !void {
        const l = &s.layer;
        const first = l.committed_len / 4;
        try l.commit(n);
        const end = l.committed_len / 4;
        if (l.call == .spec_verify) @memcpy(s.pooled[first..end], s.trial[0 .. end - first]);
        try t.expectEqual(end, l.cold.stats.archived_blocks);
        try t.expectEqual(end, l.raw_file.stats.archived_blocks);
        try t.expectEqual(archiveBytes(&l.cold, end), l.cold.stats.bytes_written);
        try t.expectEqual(end * @sizeOf(h.Raw), l.raw_file.stats.bytes_written);
        if (l.layout.index_width == 132) for (l.index[end * 132 ..][0..132]) |byte| try t.expectEqual(0xcd, byte);
    }

    pub fn verifyScores(s: *Replay, r: usize, n: usize) ![]const f32 {
        const l = &s.layer;
        const pos = l.committed_len + r;
        try t.expectEqual(if (l.layout.mode == .int8) pos / 4 else (pos + 1) / 4, n);
        var q: h.Query = undefined;
        for (&q, 0..) |*head, i| for (head, 0..) |*x, j| {
            x.* = value(s.tokens[r], j + i * 128);
        };
        const first = l.committed_len / 4;
        if (l.layout.index_width == 132 and l.staged_len > 1) {
            const archived = @min(first, n);
            h.scoreKeys(&q, l.index, s.scores[0..archived]);
            h.scoreKeys(&q, l.candidate_index, s.scores[archived..n]);
            return s.scores[0..n];
        }
        for (s.scores[0..n], 0..) |*score, id| {
            const key = if (id < first) &s.pooled[id] else &s.trial[id - first];
            const bytes = if (l.layout.index_width == 132) l.indexRecord(id) else std.mem.asBytes(key);
            score.* = h.score(&q, bytes);
        }
        return s.scores[0..n];
    }

    const Output = [2][4]f32;

    fn attention(s: *Replay, r: usize, row: *const sel.Row) Output {
        const first = s.layer.committed_len / 4;
        var out: Output = @splat(@splat(0));
        var sum: [2]f32 = @splat(0);
        var q: Output = undefined;
        for (&q, 0..) |*head, i| for (head, 0..) |*x, j| {
            x.* = value(s.tokens[r], 41 + i * 4 + j);
        };
        for (0..row.count()) |i| {
            const full = i < row.n * 4;
            const id = if (full) row.blocks[i / 4] else row.end / 4;
            if (full and id >= first and i % 4 == 0) s.provisional_winners += 1;
            const data = if (full) &s.history[id] else &s.layer.staged[id - first];
            for (0..2) |head| {
                var dot: f32 = 0;
                for (0..4) |j| dot += q[head][j] * h.float(data[head][i % 4][j]);
                const weight = @exp(dot * 0.0625);
                sum[head] += weight;
                for (0..4) |j| out[head][j] += weight * h.float(data[head + 2][i % 4][j]);
            }
        }
        for (&out, sum) |*head, den| for (head) |*x| {
            x.* /= den;
        };
        return out;
    }
};

fn compareArchive(a: *h.Store, b: *h.Store) !void {
    const n: usize = @intCast(a.stats.archived_blocks);
    var req: [blocks]u32 = undefined;
    var ids: [blocks]u32 = undefined;
    var map: [blocks]u32 = undefined;
    for (req[0..n], 0..) |*id, i| id.* = @intCast(i);
    const left = try t.allocator.alloc(u8, n * a.width);
    defer t.allocator.free(left);
    const right = try t.allocator.alloc(u8, n * b.width);
    defer t.allocator.free(right);
    try t.expectEqual(n, try a.read(a.stats.epoch, req[0..n], left, &ids, &map));
    try t.expectEqual(n, try b.read(b.stats.epoch, req[0..n], right, &ids, &map));
    try t.expectEqualSlices(u8, left, right);
}

fn replay512(mode: st.Mode) !void {
    var plain = try Replay.init(mode);
    defer plain.deinit();
    var spec = try Replay.init(mode);
    defer spec.deinit();
    for ([_]*Replay{ &plain, &spec }) |s| {
        for ([_]usize{ 1024, start - 1024 }) |n| {
            try s.stage(.user_append, n, n);
            try s.keep(n);
        }
    }
    var rng = std.Random.DefaultPrng.init(0x4bdef2);
    const random = rng.random();
    var rows: [16]sel.Row = undefined;
    var serial: [1]sel.Row = undefined;
    var hits: [3]usize = @splat(0);
    var step: usize = 0;
    while (step < 512) {
        const n = @min(512 - step, 1 + random.uintLessThan(usize, 16));
        const k = 1 + random.uintLessThan(usize, n);
        hits[if (k == n) @as(usize, 0) else if (k == 1) 1 else 2] += 1;
        const l = &spec.layer;
        const before = l.work;
        const refreshes = l.refreshes;
        const disk = l.cold.stats;
        const raw = l.raw_file.stats;
        try spec.stage(.spec_verify, n, k);
        try rank(l, &spec, rows[0..n]);
        try checkWork(&before, &l.work);
        try t.expectEqualDeep(disk, l.cold.stats);
        try t.expectEqualDeep(raw, l.raw_file.stats);
        try t.expectEqual(refreshes, l.refreshes);
        try t.expectEqual(start + step, l.committed_len);
        if (mode == .int8) {
            for (l.index[l.committed_len / 4 * 132 ..][0 .. l.complete() * 132]) |v| try t.expectEqual(0xcd, v);
        }
        for (0..k) |i| {
            try plain.stage(.spec_verify, 1, 1);
            try rank(&plain.layer, &plain, &serial);
            try checkRow(&serial[0], &rows[i]);
            const expected = plain.attention(0, &serial[0]);
            const got = spec.attention(i, &rows[i]);
            try t.expectEqualSlices(u8, std.mem.asBytes(&expected), std.mem.asBytes(&got));
            try plain.keep(1);
            step += 1;
        }
        try spec.keep(k);
        try t.expectEqual(start + step, l.committed_len);
        try t.expectEqual(plain.layer.refreshes, l.refreshes);
        try checkWork(&plain.layer.work, &l.work);
        try t.expectEqualSlices(u8, plain.layer.index, l.index);
        try t.expectEqualSlices(u8, std.mem.asBytes(&plain.layer.tail), std.mem.asBytes(&l.tail));
        try t.expectEqualSlices(u8, std.mem.asBytes(&plain.layer.raw_tail), std.mem.asBytes(&l.raw_tail));
        const full = l.committed_len / 4;
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(plain.pooled[0..full]), std.mem.sliceAsBytes(spec.pooled[0..full]));
    }
    for (hits) |n| try t.expect(n != 0);
    try t.expectEqual(512, step);
    try t.expectEqual(if (mode == .int8) @as(u64, 16) else 0, spec.layer.refreshes);
    try t.expect(spec.provisional_winners > plain.provisional_winners);
    try compareArchive(&plain.layer.cold, &spec.layer.cold);
    try compareArchive(&plain.layer.raw_file, &spec.layer.raw_file);
}

test "HKV DFlash2 BF16 512 committed rows match single-step block IDs and attention bits" {
    try replay512(.bf16);
}

test "HKV DFlash2 INT8 R32 512 committed rows match single-step block IDs and attention bits" {
    try replay512(.int8);
}

// Called by the HIP host-test module with CPU buffers and copy functions, never a device runtime.
pub fn checkPlacement(comptime hip: type, comptime dev: type, comptime attention: type, comptime batch: type) !void {
    const Mock = struct {
        fn copy(dst: hip.abi.DevicePtr, src: hip.abi.DevicePtr, len: usize, _: hip.abi.Stream) callconv(.c) c_int {
            @memcpy(@as([*]u8, @ptrCast(dst.?))[0..len], @as([*]const u8, @ptrCast(src.?))[0..len]);
            return 0;
        }

        fn upload(dst: hip.abi.DevicePtr, src: [*]const u8, len: usize) callconv(.c) c_int {
            @memcpy(@as([*]u8, @ptrCast(dst.?))[0..len], src[0..len]);
            return 0;
        }

        fn sync(_: hip.abi.Stream) callconv(.c) c_int {
            return 0;
        }
    };
    var runtime: hip.Runtime = undefined;
    runtime.api.hipMemcpyDtoDAsync = Mock.copy;
    runtime.api.hipMemcpyHtoD = Mock.upload;
    runtime.api.hipStreamSynchronize = Mock.sync;
    const stream: hip.Stream = .{ .r = &runtime, .handle = null };
    for ([_]st.Mode{ .bf16, .int8 }) |mode| {
        var replay = try Replay.init(mode);
        defer replay.deinit();
        const l = &replay.layer;
        const layout = l.layout;
        const mem = try t.allocator.alloc(u8, layout.bytes());
        defer t.allocator.free(mem);
        @memset(mem, 0xcd);
        l.base = @intFromPtr(mem.ptr);
        const a = layout.offsets(l.base);
        const pitch = layout.recallRows();
        const ids = try t.allocator.alloc(i32, 16 * pitch);
        defer t.allocator.free(ids);
        var session: dev.Session = .{
            .layers = @as(*[1]st.Layer, @ptrCast(l)),
            .gpa = t.allocator,
            .io = t.io,
            .trace_path = .{},
            .logical = cap,
            .sparse = 1,
        };
        for ([_]usize{ 1024, 1024, 29 }) |n| {
            try replay.stage(.user_append, n, n);
            try replay.keep(n);
        }
        for (l.hot_from..l.committed_len / 4) |b| {
            for (0..4) |p| try dev.up(&runtime, st.plane(a.hot, layout.hot, p, b * 4 % layout.hot), std.mem.asBytes(&replay.history[b][p]));
        }
        if (mode == .int8) {
            l.work = .{ .warm = true, .epoch = l.epoch, .count = 518, .refresh = 2077, .end = 2077 };
            for (l.work.blocks[0..518], 0..) |*id, j| id.* = @intCast(j);
        }
        for ([_]usize{ 2, 4, 12 }) |k| {
            const pos = l.committed_len;
            try replay.stage(.spec_verify, 12, k);
            const first = pos / 4;
            if (mode == .bf16) try dev.up(&runtime, a.raw, std.mem.sliceAsBytes(replay.trial[0..l.complete()]));
            for (first..first + l.complete()) |b| {
                for (0..4) |p| try dev.up(&runtime, st.plane(a.stage, layout.stage_rows, p, (b - first) * 4), std.mem.asBytes(&replay.history[b][p]));
            }
            var rows: [12]sel.Row = undefined;
            var r: usize = 0;
            const old_fetches = l.cold.stats.fetch_calls;
            while (r < rows.len) {
                const seg = try l.verifySegment(r, rows[r..], &replay);
                const part = rows[r..][0..seg.len];
                const prev = if (seg.action == .reuse) l.work.blocks[0..l.resident] else &.{};
                var stride = pitch;
                if (part.len == 1) {
                    try attention.materialize(&session, l, stream, &part[0], prev);
                    for (ids[0..part[0].count()], 0..) |*id, i| id.* = @intCast(i);
                } else if (mode == .int8) {
                    try attention.placeSegment(&session, l, stream, part, prev, ids, pitch);
                } else {
                    const packed_rows = try batch.place(&session, l, stream, part, ids, pitch);
                    try t.expectEqual(part.len, packed_rows.n);
                    stride = packed_rows.stride;
                }
                for (part, 0..) |*row, i| {
                    for (ids[i * pitch ..][0..row.count()], 0..) |id, j| {
                        const local: usize = @intCast(id);
                        try t.expect(local < stride);
                        const full = j < row.n * 4;
                        const b = if (full) row.blocks[j / 4] else row.end / 4;
                        const src = if (full) &replay.history[b] else &l.staged[b - first];
                        for (0..4) |p| {
                            const actual: *const [256]u16 = @ptrFromInt(st.plane(a.slot, stride, p, local));
                            try t.expectEqualSlices(u16, &src[p][j % 4], actual);
                        }
                    }
                }
                r += part.len;
            }
            if (mode == .int8 and k == 12) try t.expectEqual(old_fetches, l.cold.stats.fetch_calls);
            const published: [*]const u8 = @ptrFromInt(a.index + first * layout.index_width);
            for (published[0 .. l.complete() * layout.index_width]) |x| try t.expectEqual(0xcd, x);
            l.resident = l.pending.count;
            try session.keep(stream, pos + k, k);
            const count = (pos + k) / 4 - first;
            const bytes = count * layout.index_width;
            const expected = if (mode == .int8) l.index[first * 132 ..][0..bytes] else std.mem.sliceAsBytes(replay.trial[0..count]);
            try t.expectEqualSlices(u8, expected, published[0..bytes]);
            try t.expectEqual(0xcd, published[bytes]);
            @memcpy(replay.pooled[first..][0..count], replay.trial[0..count]);
        }
    }
}
