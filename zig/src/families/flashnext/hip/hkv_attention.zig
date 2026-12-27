//! Eager QSA adapter. Preserve global RoPE, batch compact rows, and fence slot reuse.
const std = @import("std");
const hip = @import("hip");
const h = @import("hkv_bridge.zig");
const st = h.state;
const sel = h.select;
const dev = @import("hkv_session.zig");
const mrope = @import("mixers_mrope.zig");
const model = @import("model.zig");
const forward = @import("forward.zig");
const Ops = hip.ops.Ops;
const Tensor = hip.ops.Tensor;

pub fn begin(o: Ops, g: forward.Seg, layer: *st.Layer, idx: Tensor) !void {
    if (o.stream == hip.counting) return;
    const n = g.tokens.len;
    if (o.window != (g.hkv_call == .spec_verify)) return error.BadStage;
    if (hip.vote.active_recorder != null) {
        // A declined recording has no transaction to unwind. Launch publishes it exactly once.
        if (!layer.device or !g.c.hkv.?.recording) return error.HkvGraphDisabled;
        layer.raw_src = idx.ptr;
        return;
    }
    try layer.beginCall(g.hkv_call, g.pos, n);
    if (layer.device or layer.banked()) {
        // The index projection stays live through attend. Download it with K and V.
        layer.raw_src = idx.ptr;
        return;
    }
    const a = layer.cold.gpa;
    const data = try a.alloc([640]u16, n);
    defer a.free(data);
    const d = g.c.mem.r;
    try hip.runtime.check(d.api.hipStreamSynchronize(o.stream));
    try dev.down(d, idx.ptr, std.mem.sliceAsBytes(data));
    for (data, 0..) |*row, i| {
        const r = g.pos % 4 + i;
        layer.raw[r / 4][r % 4] = row[512..640].*;
    }
}

fn stage(o: Ops, d: model.Dims, s: model.Sparse, g: forward.Seg, layer: *st.Layer, keys: Tensor, values: Tensor, at_pos: u64, k32: u64, scratch: u64) !void {
    const n = g.tokens.len;
    const l = layer.layout;
    const a = l.offsets(layer.base);
    const io = g.c.mem.r;
    const host = layer.cold.gpa;
    try mrope.qk(o, keys, 512, 256, s.k_norm, d.eps, n, 2, 256, d.rotary, d.theta, at_pos, g.media, k32, null, 0);
    const session = g.c.hkv.?;
    const stream: hip.Stream = .{ .r = io, .handle = o.stream };
    const fast = session.verify_cursor != null;
    const k = if (fast) try session.download(stream, k32, [2][256]f32, n) else try host.alloc([2][256]f32, n);
    defer if (!fast) host.free(k);
    const v = if (fast) try session.download(stream, values.ptr, [2][256]u16, n) else try host.alloc([2][256]u16, n);
    defer if (!fast) host.free(v);
    if (fast) {
        const data = try session.download(stream, layer.raw_src, [640]u16, n);
        try stream.synchronize();
        for (data, 0..) |*row, i| {
            const r = g.pos % 4 + i;
            layer.raw[r / 4][r % 4] = row[512..640].*;
        }
    }
    const first = g.pos / 4;
    const full = layer.complete();
    const used = n + g.pos % 4;
    const raw_bytes = std.mem.sliceAsBytes(layer.raw)[0 .. used * 256];
    // For verify, feed raw rows from scratch and keep BF16 pooled blocks in the layer's private raw slab.
    const verify = layer.call == .spec_verify;
    const pooled = if (l.index_width == 132) a.pooled else if (verify) a.raw else a.index + first * 256;
    if (full > 0) {
        const src = if (verify) scratch else a.raw;
        try session.put(stream, src, raw_bytes);
        try mrope.poolStrided(o, g.media, src, 128, 0, 0, pooled, s.ik_norm, @backingInt(keys.kind), first, full, d);
    }
    if (!fast or (l.index_width == 132 and full != 0)) try stream.synchronize();
    if (l.index_width == 132 and full != 0) {
        const tmp = try host.alloc(h.Index, full);
        defer host.free(tmp);
        try dev.down(io, pooled, std.mem.sliceAsBytes(tmp));
        const bytes = if (verify) layer.candidate_index[0 .. full * 132] else layer.index[first * 132 ..][0 .. full * 132];
        for (tmp, 0..) |*row, i| try h.packIndex(row, bytes[i * 132 ..][0..132]);
        if (!verify) try dev.up(io, a.index + first * 132, bytes);
    }
    if (!fast) {
        try dev.down(io, k32, std.mem.sliceAsBytes(k));
        try dev.down(io, values.ptr, std.mem.sliceAsBytes(v));
    }
    for (k, v, 0..) |*key, *value, i| {
        const r = g.pos % 4 + i;
        const block = &layer.staged[r / 4];
        for (0..2) |head| {
            for (&block[head][r % 4], &key[head]) |*dst, x| dst.* = h.bf16(x);
            block[head + 2][r % 4] = value[head];
        }
    }
    const planes = try host.alloc([256]u16, used * 4);
    defer host.free(planes);
    for (0..(used + 3) / 4) |b| {
        var quantized: h.Block = undefined;
        const src = &layer.staged[b];
        if (b < full and l.mode == .int8) {
            var record: [4128]u8 = undefined;
            try h.pack(src, &record);
            try h.unpack(&record, &quantized);
        }
        const view = if (b < full and l.mode == .int8) &quantized else src;
        for (0..4) |p| {
            const count = @min(4, used - b * 4);
            @memcpy(planes[p * used + b * 4 ..][0..count], view[p][0..count]);
        }
    }
    for (0..4) |p| try session.put(stream, st.plane(a.stage, l.stage_rows, p, 0), std.mem.sliceAsBytes(planes[p * used ..][0..used]));
}

/// Upload sorted unique cold records in query order, with the new head stride even for fully visible rows.
fn cold(session: *dev.Session, layer: *st.Layer, stream: hip.Stream, req: []const u32, at: usize) !void {
    if (req.len == 0) return;
    const a = session.gpa;
    const store = &layer.cold;
    if (h.win.enabled and store.backend != null) {
        const layout = layer.layout;
        return session.coldPlanes(layer, stream, req, layer.slot(), layout.recallRows(), at);
    }
    const bytes = try a.alloc(u8, req.len * store.width);
    defer a.free(bytes);
    const ids = try a.alloc(u32, req.len * 2);
    defer a.free(ids);
    const remap = ids[req.len..];
    const epoch = layer.epoch;
    const n = try store.read(epoch, req, bytes, ids[0..req.len], remap);
    if (epoch != layer.epoch) return error.StaleEpoch;
    try session.misses(layer, req);
    const planes = try a.alloc([256]u16, n * 16);
    defer a.free(planes);
    for (0..n) |i| {
        var block: h.Block = undefined;
        try h.unpack(bytes[i * store.width ..][0..store.width], &block);
        for (0..4) |p| @memcpy(planes[p * n * 4 + i * 4 ..][0..4], &block[p]);
    }
    const l = layer.layout;
    const slot = layer.slot();
    for (0..4) |p| {
        var start: usize = 0;
        while (start < req.len) {
            var end = start + 1;
            while (end < req.len and remap[end] == remap[end - 1] + 1) end += 1;
            const from = p * n * 4 + st.compactToken(remap, start, 0);
            const dst = st.plane(slot, l.recallRows(), p, (at + start) * 4);
            try dev.up(stream.r, dst, std.mem.sliceAsBytes(planes[from..][0 .. (end - start) * 4]));
            start = end;
        }
    }
}

pub fn materialize(session: *dev.Session, layer: *st.Layer, stream: hip.Stream, row: *const sel.Row, prev: []const u32) !void {
    try materializeBlocks(session, layer, stream, row, prev);
    const tail = row.end % 4;
    if (tail > 0) {
        const l = layer.layout;
        const b = row.end / 4 - layer.committed_len / 4;
        for (0..4) |p| try session.put(stream, st.plane(layer.slot(), l.recallRows(), p, row.n * 4), std.mem.sliceAsBytes(layer.staged[b][p][0..tail]));
    }
}

fn materializeBlocks(session: *dev.Session, layer: *st.Layer, stream: hip.Stream, row: *const sel.Row, prev: []const u32) !void {
    const l = layer.layout;
    const a = l.offsets(layer.base);
    const cap = l.recallRows();
    if (row.count() + layer.trial_bank > cap or row.end < layer.committed_len or
        row.end > layer.committed_len + layer.staged_len) return error.SlotCapacity;
    const reused = st.reusablePrefix(prev, row);
    var i = reused;
    while (i < row.n and st.source(layer, row.blocks[i]) == .cold) i += 1;
    try cold(session, layer, stream, row.blocks[reused..i], reused);
    while (i < row.n) {
        const b: usize = row.blocks[i];
        const hot = st.source(layer, b) == .hot;
        const src = if (hot) a.hot else a.stage;
        const stride = if (hot) l.hot else l.stage_rows;
        const from = if (hot) b * 4 % l.hot else (b - layer.committed_len / 4) * 4;
        var j = i + 1;
        while (j < row.n and row.blocks[j] == b + j - i and (st.source(layer, row.blocks[j]) == .hot) == hot and
            from + (j + 1 - i) * 4 <= stride) j += 1;
        try dev.copyPlanes(stream, layer.slot(), cap, i * 4, src, stride, from, (j - i) * 4);
        i = j;
    }
}

/// Reuse nested block prefixes between refreshes. Each partial tail stays BF16 even if a later query closes it.
pub fn placeSegment(session: *dev.Session, layer: *st.Layer, stream: hip.Stream, rows: []const sel.Row, prev: []const u32, ids: []i32, pitch: usize) !void {
    const l = layer.layout;
    const cap = l.recallRows();
    const last = &rows[rows.len - 1];
    const first = rows[0].end / 4;
    const base = last.n * 4;
    const tails = (last.end / 4 - first) * 3 + last.end % 4;
    if (base + tails + layer.trial_bank > cap or ids.len < pitch * rows.len) return error.SlotCapacity;
    try materializeBlocks(session, layer, stream, last, prev);
    for (rows, 0..) |*row, i| {
        if (row.count() > pitch or row.n > last.n or row.end != rows[0].end + i or
            !std.mem.eql(u32, row.blocks[0..row.n], last.blocks[0..row.n])) return error.InvalidSelection;
        const dst = ids[i * pitch ..][0..row.count()];
        for (dst[0 .. row.n * 4], 0..) |*v, j| v.* = @intCast(j);
        const at = base + (row.end / 4 - first) * 3;
        for (dst[row.n * 4 ..], 0..) |*v, j| v.* = @intCast(at + j);
    }
    const tmp = try session.gpa.alloc([256]u16, tails);
    defer session.gpa.free(tmp);
    for (0..4) |p| {
        for (tmp, 0..) |*v, i| v.* = layer.staged[first - layer.committed_len / 4 + i / 3][p][i % 3];
        try session.put(stream, st.plane(layer.slot(), cap, p, base), std.mem.sliceAsBytes(tmp));
    }
}

const Scorer = struct {
    o: Ops,
    stream: hip.Stream,
    layer: *st.Layer,
    meta: u64,
    device_scores: u64,
    group_q: u64,
    subset: u64,
    host_scores: []f32,
    iq: u64,
    queries: []const h.Query,

    fn scoreBf16(x: Scorer, iq: u64, index: u64, out: []f32) !void {
        if (out.len == 0) return;
        const count: i32 = @intCast(out.len);
        try dev.up(x.stream.r, x.meta, std.mem.asBytes(&count));
        try x.o.l.fn_idx_scores(@ptrFromInt(iq), @ptrFromInt(index), @ptrFromInt(x.meta), @ptrFromInt(x.device_scores), @backingInt(hip.ops.Kind.bf16), 1, 4, 128, count, count, 0, x.o.stream);
        try x.stream.synchronize();
        try dev.down(x.stream.r, x.device_scores, std.mem.sliceAsBytes(out));
    }

    pub fn verifyScores(x: Scorer, r: usize, n: usize) ![]const f32 {
        const out = x.host_scores[0..n];
        const l = x.layer;
        const pos = l.committed_len + r;
        if (n != (if (l.layout.mode == .int8) pos / 4 else (pos + 1) / 4) or r >= l.staged_len) return error.BadRange;
        if (l.layout.index_width == 132) {
            const committed = @min(l.committed_len / 4, n);
            h.scoreKeys(&x.queries[r], l.index, out[0..committed]);
            h.scoreKeys(&x.queries[r], l.candidate_index, out[committed..]);
        } else {
            const a = l.layout.offsets(l.base);
            const first = l.committed_len / 4;
            const iq = x.iq + r * @sizeOf(h.Query);
            try x.scoreBf16(iq, a.index, out[0..first]);
            try x.scoreBf16(iq, a.raw, out[first..]);
        }
        return out;
    }

    /// Only rows with identical score columns may share a tile. Cap its size independently of W*S.
    fn rankMany(x: Scorer, b: *sel.Batch, rows: []sel.Row) !void {
        var r: usize = 0;
        var lengths: [sel.max_chunk]i32 = undefined;
        while (r < rows.len) {
            const end = b.offset + r + 1;
            if (b.kind == .dense or (b.kind != .question and end / 4 <= 512)) {
                rows[r] = try sel.Row.dense(end);
                r += 1;
                continue;
            }
            // The entire causal shortlist wins; scoring cannot change sorted IDs.
            if (b.visible(end)) |ids| {
                if (ids.len <= 512) {
                    rows[r] = .{ .end = end, .n = ids.len };
                    @memcpy(rows[r].blocks[0..ids.len], ids);
                    r += 1;
                    continue;
                }
            }
            const grouped = b.visible(end) != null;
            var width: usize = 0;
            var n: usize = 0;
            while (r + n < rows.len and (x.layer.layout.index_width != 132 or n < 8)) {
                const ids = b.visible(end + n);
                if ((ids != null) != grouped) break;
                const len = if (ids) |v| v.len else (end + n) / 4;
                if (len * (n + 1) > x.host_scores.len) break;
                lengths[n] = @intCast(len);
                width = len;
                n += 1;
            }
            if (n == 0 or width == 0) return error.BadRange;
            const scores_out = x.host_scores[0 .. n * width];
            if (x.layer.layout.index_width == 132) {
                h.scoreTile(x.queries[r..][0..n], x.layer.index, b.visible(end + n - 1), scores_out, width);
            } else {
                const source = if (grouped) x.subset else x.layer.layout.offsets(x.layer.base).index;
                try dev.up(x.stream.r, x.meta, std.mem.sliceAsBytes(lengths[0..n]));
                try x.o.l.fn_idx_scores(@ptrFromInt(x.iq + r * @sizeOf(h.Query)), @ptrFromInt(source), @ptrFromInt(x.meta), @ptrFromInt(x.device_scores), @backingInt(hip.ops.Kind.bf16), @intCast(n), 4, 128, @intCast(width), @intCast(width), 0, x.o.stream);
                try x.stream.synchronize();
                try dev.down(x.stream.r, x.device_scores, std.mem.sliceAsBytes(scores_out));
            }
            for (0..n) |i| rows[r + i] = try b.rank(r + i, scores_out[i * width ..][0..@intCast(lengths[i])], &x.layer.pending, x.layer.epoch);
            r += n;
        }
    }

    fn groups(x: Scorer, batch: *sel.Batch) !void {
        for (0..8) |i| {
            const avg = sel.mean(x.queries, i);
            const out = x.host_scores[0 .. (batch.offset + batch.rows) / 4];
            if (x.layer.layout.index_width == 132) {
                h.scoreKeys(&avg, x.layer.index, out);
            } else {
                try dev.up(x.stream.r, x.group_q, std.mem.asBytes(&avg));
                try x.scoreBf16(x.group_q, x.layer.layout.offsets(x.layer.base).index, out);
            }
            try batch.group(out);
        }
        try batch.finishGroups();
        if (x.layer.layout.index_width == 132) return;
        const index = x.layer.layout.offsets(x.layer.base).index;
        var i: usize = 0;
        while (i < batch.n) {
            const first: usize = batch.candidates[i];
            var j = i + 1;
            while (j < batch.n and batch.candidates[j] == first + j - i) j += 1;
            try hip.runtime.check(x.stream.r.api.hipMemcpyDtoDAsync(@ptrFromInt(x.subset + i * 256), @ptrFromInt(index + first * 256), (j - i) * 256, x.stream.handle));
            i = j;
        }
        try x.stream.synchronize();
    }
};

pub fn attend(o: Ops, d: model.Dims, s: model.Sparse, g: forward.Seg, layer: *st.Layer, keys: Tensor, values: Tensor, at_pos: u64, q: u64, iq: u64, att: u64) !void {
    if (layer.device) return @import("hkv_gpu_bridge.zig").attend(o, d, s, g, layer, keys, values, at_pos, q, iq, att);
    const n = g.tokens.len;
    const mark = o.arena.mark();
    defer o.arena.release(mark);
    const k32 = try o.arena.of(f32, n * 512);
    const score_words = @max(n * sel.candidate_cap, layer.layout.cap / 4 + 1);
    const score_buf = try o.arena.of(f32, score_words);
    const group_q = try o.arena.of(f32, 512);
    const subset = try o.arena.take(sel.candidate_cap * 256);
    const l = layer.layout;
    const verify = g.hkv_call == .spec_verify;
    const max_pitch: usize = if (verify) l.recallRows() else if (n <= 64) 4100 else 2052;
    const meta = try o.arena.of(i32, n);
    const local_ids = try o.arena.of(i32, n * max_pitch);
    const listed = try o.arena.of(i32, n);
    const po = try o.arena.of(f32, n * d.heads * 16 * 256);
    const pm = try o.arena.of(f32, n * d.heads * 16 * 2);
    const packing = @import("hkv_batch.zig");
    // Reserve on the counting pass too. Each serial QSA layer releases this same arena range.
    const shared = n > 64 and !o.window and !verify;
    const cap = if (shared) packing.prefill_rows else l.recallRows();
    const shared_slot = if (shared) try o.arena.take(packing.prefill_rows * 2048) else 0;
    if (o.stream == hip.counting) return;
    if (hip.vote.active_recorder != null) return error.HkvGraphDisabled;
    const session = g.c.hkv.?;
    const stream: hip.Stream = .{ .r = g.c.mem.r, .handle = o.stream };
    // Verification never groups queries. Its raw input fits in the already counted preselection scratch.
    comptime std.debug.assert(sel.candidate_cap >= sel.max_chunk + 3);
    if (layer.banked()) try session.pin(stream);
    // List stride covers 512 winners, the refresh suffix and partial tails independently of the K/V stride.
    const pitch: usize = if (layer.banked()) 2112 else max_pitch;
    defer session.verify_cursor = null;
    errdefer if (session.verify_cursor != null) stream.synchronize() catch @panic("HKV verify pin busy");
    try stage(o, d, s, g, layer, keys, values, at_pos, k32, subset);
    const prompt_kind = sel.path(l.mode == .int8 and n > 1, false, g.pos, n);
    const need_scores = if (verify) blk: {
        const first = sel.Segment.plan(l.mode == .int8, g.pos, n, l.interval, layer.epoch, &layer.work);
        break :blk first.len < n or (first.action != .reuse and first.action != .dense);
    } else prompt_kind != .dense;
    const need_queries = need_scores and (l.index_width == 132 or (!verify and prompt_kind == .prefill));
    const queries = try session.gpa.alloc(h.Query, if (need_queries) n else 0);
    defer session.gpa.free(queries);
    if (queries.len > 0) try dev.down(stream.r, iq, std.mem.sliceAsBytes(queries));
    const scores = try session.gpa.alloc(f32, if (need_scores) score_words else 0);
    defer session.gpa.free(scores);
    if (n > sel.max_chunk) return error.BadRange;
    const x: Scorer = .{ .o = o, .stream = stream, .layer = layer, .meta = meta, .device_scores = score_buf, .group_q = group_q, .subset = subset, .host_scores = scores, .iq = iq, .queries = queries };
    var single: [1]sel.Row = undefined;
    const rows = if (n == 1) &single else try session.gpa.alloc(sel.Row, n);
    defer if (n > 1) session.gpa.free(rows);
    if (!verify) {
        var batch: sel.Batch = .{ .offset = g.pos, .rows = n, .kind = prompt_kind };
        session.prompt_max_rows = @max(session.prompt_max_rows, n);
        if (prompt_kind == .prefill) {
            try x.groups(&batch);
            session.prompt_groups += 1;
            if (batch.visible(g.pos + 1)) |ids| session.prompt_underfilled += @intFromBool(ids.len < 512);
        }
        try x.rankMany(&batch, rows);
    }
    const host_ids = try session.gpa.alloc(i32, if (n > 1) n * (pitch + 2) else 0);
    defer session.gpa.free(host_ids);
    @memset(host_ids, 0);
    const resident = if (layer.banked() or layer.bank == 0) layer.resident else 0;
    layer.resident = 0;
    var r: usize = 0;
    while (r < n) {
        const segment: sel.Segment = if (verify) try layer.verifySegment(r, rows[r..], x) else .{ .action = .exact, .len = n };
        layer.selectBank(segment.action == .refresh, resident);
        const slot = if (shared) shared_slot else layer.slot();
        if (segment.action == .refresh) session.refresh_trials += 1;
        if (segment.action == .reuse) {
            session.reuse_segments += 1;
            session.resident_segments += @intFromBool(resident >= 512 and r == 0);
        }
        const stop = r + segment.len;
        const prev = if (r == 0 and segment.action == .reuse) layer.work.blocks[0..resident] else &.{};
        while (r < stop) {
            const off = r * d.heads * 256 * 4;
            if (stop - r == 1 and (verify or n == 1)) {
                try materialize(session, layer, stream, &rows[r], prev);
                const count: i32 = @intCast(rows[r].count());
                try session.put(stream, meta, std.mem.asBytes(&count));
                try o.l.fn_sparse_attention(@ptrFromInt(q + off), @ptrFromInt(slot), @ptrFromInt(st.plane(slot, l.recallRows(), 2, 0)), @backingInt(keys.kind), null, @intCast(l.recallRows()), @ptrFromInt(meta), null, @ptrFromInt(po), @ptrFromInt(pm), @ptrFromInt(att + off), 1, @intCast(d.heads), 2, 256, @intCast(l.recallRows()), 0.0625, 16, o.stream);
                try stream.synchronize();
                r += 1;
                continue;
            }
            const packed_rows: packing.Slice = if (segment.action == .refresh or segment.action == .reuse) blk: {
                try placeSegment(session, layer, stream, rows[r..stop], prev, host_ids[0 .. n * pitch], pitch);
                break :blk .{ .n = stop - r, .stride = l.recallRows() };
            } else try packing.placeAt(session, layer, stream, rows[r..stop], host_ids[0 .. n * pitch], pitch, slot, cap);
            const nr = packed_rows.n;
            if (!verify and nr < stop - r) session.prompt_splits += 1;
            const counts = host_ids[n * pitch ..][0..nr];
            const flags = host_ids[n * (pitch + 1) ..][0..nr];
            @memset(flags, 1);
            for (rows[r..][0..nr], 0..) |*row, i| counts[i] = @intCast(row.count());
            try session.put(stream, local_ids, std.mem.sliceAsBytes(host_ids[0 .. nr * pitch]));
            try session.put(stream, meta, std.mem.sliceAsBytes(counts));
            try session.put(stream, listed, std.mem.sliceAsBytes(flags));
            try o.l.fn_sparse_attention(@ptrFromInt(q + off), @ptrFromInt(slot), @ptrFromInt(st.plane(slot, packed_rows.stride, 2, 0)), @backingInt(keys.kind), @ptrFromInt(local_ids), @intCast(pitch), @ptrFromInt(meta), @ptrFromInt(listed), @ptrFromInt(po), @ptrFromInt(pm), @ptrFromInt(att + off), @intCast(nr), @intCast(d.heads), 2, 256, @intCast(packed_rows.stride), 0.0625, 16, o.stream);
            try stream.synchronize();
            r += nr;
        }
    }
    layer.resident = layer.pending.count;
}

test "HKV DFlash2 device layout on CPU, private tails and indices survive partial keeps" {
    try @import("hkv_dflash2_test.zig").checkPlacement(hip, dev, @This(), @import("hkv_batch.zig"));
}
