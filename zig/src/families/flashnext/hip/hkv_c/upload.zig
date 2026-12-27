//! Join scales on alternating pinned slabs. The consuming stream orders the single device slab.
const std = @import("std");
const hip = @import("hip");
const gpu = @import("../hkv_gpu_bridge.zig");
const Session = @import("../hkv_session.zig").Session;
const h = @import("../hkv_bridge.zig");
const Layer = h.state.Layer;
const width = 4128;

const Tile = struct {
    slot: usize,
    req: []const u32,
    start: usize,
};

fn send(s: *Session, x: *gpu.Device, p: gpu.Params, t: Tile, epoch: u64) !void {
    const tr = &s.transfers[t.slot];
    const stream = x.stream;
    const size = t.req.len * p.record_bytes;
    if (tr.slot.state != .ready or tr.slot.epoch != epoch) return error.StaleEpoch;
    errdefer stream.synchronize() catch @panic("HKV cannot prove partial transfer completion");
    try hip.runtime.check(stream.r.api.hipMemcpyHtoDAsync(@ptrFromInt(p.records), tr.slot.upload.bytes.ptr, size, stream.handle));
    try tr.event.?.record(stream);
    try tr.slot.uploading(epoch);
    tr.owner = stream;
    var args = p;
    args.offset = @intCast(t.start);
    try x.run(.unpack_int8_to_bf16, args, t.req.len, 16);
    s.batch_upload_bytes += size;
}

fn reserve(s: *Session, x: *gpu.Device, ids: []const u32, start: usize) !Tile {
    const slot = s.next_transfer;
    s.next_transfer ^= 1;
    const req = ids[start..@min(ids.len, start + 512)];
    try s.transfers[slot].prepare(x.stream, req.len);
    return .{ .req = req, .slot = slot, .start = start };
}

fn refresh(s: *Session, l: *Layer, x: *gpu.Device, p: gpu.Params, ids: []const u32) !void {
    const epoch = l.epoch;
    const b = l.cold.backend.?;
    const tile = try reserve(s, x, ids, 0);
    const slot = &s.transfers[tile.slot].slot;
    const records = slot.upload.bytes[0 .. ids.len * width];
    if (l.packed_cache.len == 0) l.packed_cache = try s.gpa.alloc(u8, 512 * width);
    if (l.cached_epoch != epoch) l.cached_count = 0;
    var missing: [512]u32 = undefined;
    var positions: [512]usize = undefined;
    var n: usize = 0;
    var j: usize = 0;
    for (ids, 0..) |id, i| {
        while (j < l.cached_count and l.cached_ids[j] < id) j += 1;
        if (j < l.cached_count and l.cached_ids[j] == id) {
            @memcpy(records[i * width ..][0..width], l.packed_cache[j * width ..][0..width]);
        } else {
            missing[n] = id;
            positions[n] = i;
            n += 1;
        }
    }
    if (n == 0) {
        slot.state = .ready;
        slot.epoch = epoch;
    } else {
        try l.cold.startRead(slot, epoch, missing[0..n]);
        const runs = try b.finish(slot, l.epoch);
        for (missing[0..n], positions[0..n], 0..) |id, at, i| try b.record(slot, i, id, records[at * width ..][0..width]);
        l.cold.account(n, n, runs);
        try s.misses(l, missing[0..n]);
    }
    if (l.epoch != epoch) return error.StaleEpoch;
    if (n != 0 or ids.len != l.cached_count) {
        @memcpy(l.packed_cache[0..records.len], records);
        @memcpy(l.cached_ids[0..ids.len], ids);
        l.cached_count = ids.len;
        l.cached_epoch = epoch;
    }
    try send(s, x, p, tile, epoch);
    s.cache_hits += ids.len - n;
    s.cache_misses += n;
}

pub fn upload(s: *Session, l: *Layer, x: *gpu.Device, p: gpu.Params, ids: []const u32, cache: bool) !void {
    const b = l.cold.backend.?;
    if (ids.len == 0 or ids.len * 4 > p.stride or ids[ids.len - 1] >= l.cold.stats.archived_blocks) return error.BadRange;
    const epoch = l.epoch;
    if (epoch != l.cold.stats.epoch or b.epoch != epoch) return error.StaleEpoch;
    errdefer s.drain() catch {};
    if (cache and p.record_bytes == width and ids.len <= 512) return refresh(s, l, x, p, ids);
    var tile = try reserve(s, x, ids, 0);
    try l.cold.startRead(&s.transfers[tile.slot].slot, epoch, tile.req);
    var runs: usize = 0;
    while (true) {
        const slot = &s.transfers[tile.slot].slot;
        runs += try b.finish(slot, l.epoch);
        const at = tile.start + tile.req.len;
        var next: Tile = undefined;
        if (at < ids.len) {
            next = try reserve(s, x, ids, at);
            try l.cold.startRead(&s.transfers[next.slot].slot, epoch, next.req);
        }
        const bytes = p.record_bytes;
        for (tile.req, 0..) |id, i| try b.record(slot, i, id, slot.upload.bytes[i * bytes ..][0..bytes]);
        try send(s, x, p, tile, epoch);
        if (b.pending != 0) s.buffer_overlaps += 1;
        if (at == ids.len) break;
        tile = next;
    }
    l.cold.account(ids.len, ids.len, runs);
    try s.misses(l, ids);
}
