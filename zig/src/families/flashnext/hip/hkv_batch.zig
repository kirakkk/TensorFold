//! Keep per-query IDs chronological and place the final warm question first in physical storage.
const std = @import("std");
const hip = @import("hip");
const h = @import("hkv_bridge.zig");
const dev = @import("hkv_session.zig");
const st = h.state;
const Row = h.select.Row;
pub const Slice = struct { n: usize, stride: usize };

// Grouped candidates include the current stage. Reserve distinct private prefixes even at unaligned starts.
pub const prefill_rows = h.prefill_rows;

pub fn place(s: *dev.Session, layer: *st.Layer, stream: hip.Stream, rows: []const Row, ids: []i32, pitch: usize) !Slice {
    const l = layer.layout;
    return placeAt(s, layer, stream, rows, ids, pitch, l.offsets(layer.base).slot, l.recallRows());
}

/// Fit a maximal prefix including up to three private BF16 rows per incomplete block.
pub fn placeAt(s: *dev.Session, layer: *st.Layer, stream: hip.Stream, rows: []const Row, ids: []i32, pitch: usize, slot: u64, cap: usize) !Slice {
    const l = layer.layout;
    const a = l.offsets(layer.base);
    const gpa = s.gpa;
    if (rows.len == 0 or ids.len < rows.len * pitch) return error.BadRange;
    const map = try gpa.alloc(u32, l.cap / 4 + 1);
    defer gpa.free(map);
    const all = try gpa.alloc(u32, cap / 4);
    defer gpa.free(all);
    const plan = try h.unionRows(rows, layer.committed_len, layer.staged_len, pitch, map, all);
    const n = plan.n;
    const tail_len = plan.tails;
    const blocks = plan.blocks;
    const count = blocks.len;
    const first = rows[0].end / 4;
    var cold: usize = 0;
    while (cold < count and st.source(layer, blocks[cold]) == .cold) cold += 1;
    const warm = n == rows.len and layer.pending.warm;
    // Map initially holds membership. Bias each final slot by two to distinguish it.
    var index: u32 = 2;
    if (warm) {
        const last = &rows[n - 1];
        if (!std.mem.eql(u32, last.blocks[0..last.n], layer.pending.blocks[0..layer.pending.count])) return error.InvalidSelection;
        for (last.blocks[0..last.n]) |b| {
            map[b] = index;
            index += 1;
        }
    }
    for (blocks) |b| {
        if (map[b] != 1) continue;
        map[b] = index;
        index += 1;
    }
    const stride = if (warm) cap else std.mem.alignForward(usize, count * 4 + tail_len, 4);
    // Warm short questions use a permuted layout to seed the next decode; all other blocks are sorted.
    const direct = h.win.enabled and layer.cold.backend != null and !warm;
    const host_stride = if (direct) tail_len else stride;
    const planes = try gpa.alloc([256]u16, host_stride * 4);
    defer gpa.free(planes);
    @memset(planes, @splat(0));
    if (h.win.enabled and direct) {
        try s.coldPlanes(layer, stream, blocks[0..cold], slot, stride, 0);
    } else if (cold > 0) {
        const store = &layer.cold;
        const bytes = try gpa.alloc(u8, cold * store.width);
        defer gpa.free(bytes);
        const tmp = try gpa.alloc(u32, cold * 2);
        defer gpa.free(tmp);
        const epoch = layer.epoch;
        const req = blocks[0..cold];
        if (try store.read(epoch, req, bytes, tmp[0..cold], tmp[cold..]) != cold or layer.epoch != epoch) return error.StaleEpoch;
        try s.misses(layer, req);
        for (req, 0..) |b, i| {
            var block: h.Block = undefined;
            try h.unpack(bytes[i * store.width ..][0..store.width], &block);
            for (0..4) |p| @memcpy(planes[p * stride + (map[b] - 2) * 4 ..][0..4], &block[p]);
        }
    }
    for (rows[0..n], 0..) |*row, i| {
        const dst = ids[i * pitch ..][0..pitch];
        for (row.blocks[0..row.n], 0..) |b, j| {
            for (0..4) |t| dst[j * 4 + t] = @intCast((map[b] - 2) * 4 + t);
        }
        const tail = row.end % 4;
        if (tail == 0) continue;
        const b = row.end / 4;
        const at = count * 4 + (b - first) * 3;
        const src = &layer.staged[b - layer.committed_len / 4];
        for (0..tail) |t| dst[row.n * 4 + t] = @intCast(at + t);
        // Do not expose a later row's INT8 round trip to an earlier partial query.
        const host_at = if (direct) at - count * 4 else at;
        for (0..4) |p| @memcpy(planes[p * host_stride + host_at ..][0..tail], src[p][0..tail]);
    }
    if (direct) {
        for (0..4) |p| {
            const dst = st.plane(slot, stride, p, count * 4);
            try dev.up(stream.r, dst, std.mem.sliceAsBytes(planes[p * tail_len ..][0..tail_len]));
        }
        s.batch_upload_bytes += cold * @sizeOf(h.Block);
    } else try dev.up(stream.r, slot, std.mem.sliceAsBytes(planes));
    s.batch_upload_bytes += std.mem.sliceAsBytes(planes).len;
    s.batch_calls += 1;
    s.batch_rows += n;
    var i = cold;
    while (i < count) {
        const b: usize = blocks[i];
        const hot = st.source(layer, b) == .hot;
        const from = if (hot) b * 4 % l.hot else (b - layer.committed_len / 4) * 4;
        const source_stride = if (hot) l.hot else l.stage_rows;
        var j = i + 1;
        while (j < count and blocks[j] == b + j - i and map[blocks[j]] == map[b] + j - i and
            (st.source(layer, blocks[j]) == .hot) == hot and from + (j + 1 - i) * 4 <= source_stride) j += 1;
        try dev.copyPlanes(stream, slot, stride, (map[b] - 2) * 4, if (hot) a.hot else a.stage, source_stride, from, (j - i) * 4);
        i = j;
    }
    return .{ .n = n, .stride = stride };
}
