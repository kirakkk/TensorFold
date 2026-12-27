//! The host ABI keeps inline records. Windows K/V storage uses direct, split pages.
const std = @import("std");
pub const win = @import("hkv_win_iocp.zig");
const Allocator = std.mem.Allocator;
const Dir = std.Io.Dir;
pub const select = @import("hkv_select.zig");
pub const state = @import("hkv_state.zig");

pub const Block = [4][4][256]u16; // K0, K1, V0, V1
pub const Raw = [4][128]u16;
pub const Index = [128]u16;
pub const Query = [4][128]f32;

pub const prefill_rows = std.mem.alignForward(usize, 4 * select.candidate_cap + 3 * (select.max_chunk / 4 + 1), 4);
pub const Union = struct { n: usize, tails: usize, blocks: []const u32 };

/// Fit complete blocks and distinct causal BF16 prefixes. Exact fallback can exceed the grouped bound.
pub fn unionRows(rows: []const select.Row, committed: usize, staged: usize, pitch: usize, map: []u32, all: []u32) !Union {
    if (rows.len == 0) return error.BadRange;
    @memset(map, 0);
    var count: usize = 0;
    var n: usize = 0;
    var tail_len: usize = 0;
    const first = rows[0].end / 4;
    for (rows) |*row| {
        if (row.end != rows[0].end + n or row.end <= committed or
            row.end > committed + staged or row.count() > pitch) return error.BadRange;
        const tails = (row.end / 4 - first) * 3 + row.end % 4;
        var next = count;
        for (row.blocks[0..row.n], 0..) |b, i| {
            if (b >= row.end / 4 or b >= map.len or (i > 0 and row.blocks[i - 1] >= b)) return error.InvalidSelection;
            if (map[b] != 0) continue;
            if (next < all.len) all[next] = b;
            map[b] = 1;
            next += 1;
        }
        if (next * 4 + tails > all.len * 4) break;
        count = next;
        tail_len = tails;
        n += 1;
    }
    if (n == 0) return error.SlotCapacity;
    const blocks = all[0..count];
    std.mem.sort(u32, blocks, {}, std.sort.asc(u32));
    return .{ .n = n, .tails = tail_len, .blocks = blocks };
}

pub fn float(x: u16) f32 {
    return @bitCast(@as(u32, x) << 16);
}

pub fn bf16(x: f32) u16 {
    const v: u32 = @bitCast(x);
    return @truncate((v +% 0x7fff +% ((v >> 16) & 1)) >> 16);
}

fn scaleOf(src: []const u16) !f16 {
    var peak: f32 = 0;
    for (src) |x| {
        const f = float(x);
        if (!std.math.isFinite(f)) return error.NonFinite;
        peak = @max(peak, @abs(f));
    }
    const s: f16 = @floatCast(std.math.clamp(peak / 127, 0x1p-24, 65504));
    if (!std.math.isFinite(s)) return error.NonFinite;
    return s;
}

fn quant(src: []const u16, data: []u8, scale: []u8) !void {
    const s = try scaleOf(src);
    std.mem.writeInt(u16, scale[0..2], @bitCast(s), .little);
    for (src, data) |x, *q| {
        const exact = std.math.clamp(float(x) / @as(f32, s), -127, 127);
        const lo = @floor(exact);
        const v = if (exact - lo == 0.5 and @mod(@as(i32, @intFromFloat(lo)), 2) == 0) lo else @round(exact);
        const even = if (exact - lo == 0.5 and @mod(@as(i32, @intFromFloat(lo)), 2) != 0) lo + 1 else v;
        q.* = @bitCast(@as(i8, @intFromFloat(even)));
    }
}

fn getScale(src: []const u8) f32 {
    return @as(f16, @bitCast(std.mem.readInt(u16, src[0..2], .little)));
}

pub fn signed(x: u8) f32 {
    return @floatFromInt(@as(i8, @bitCast(x)));
}

pub fn pack(src: *const Block, out: []u8) !void {
    if (out.len == 8192) return @memcpy(out, std.mem.asBytes(src));
    if (out.len != 4128) return error.InvalidRecord;
    for (0..16) |i| try quant(&src[i / 4][i % 4], out[i * 256 ..][0..256], out[4096 + i * 2 ..]);
}

pub fn unpack(src: []const u8, out: *Block) !void {
    if (src.len == 8192) return @memcpy(std.mem.asBytes(out), src);
    if (src.len != 4128) return error.InvalidRecord;
    for (0..16) |i| {
        const s = getScale(src[4096 + i * 2 ..]);
        if (!(s > 0) or !std.math.isFinite(s)) return error.InvalidRecord;
        const F = @Vector(16, f32);
        const U = @Vector(16, u32);
        for (0..16) |j| {
            const bytes: @Vector(16, i8) = @bitCast(src[i * 256 + j * 16 ..][0..16].*);
            const bits: U = @bitCast(@as(F, @floatFromInt(bytes)) * @as(F, @splat(s)));
            const even = (bits >> @splat(16)) & @as(U, @splat(1));
            const rounded = (bits +% @as(U, @splat(0x7fff)) +% even) >> @splat(16);
            out[i / 4][i % 4][j * 16 ..][0..16].* = @as(@Vector(16, u16), @truncate(rounded));
        }
    }
}

pub fn packIndex(src: *const Index, out: []u8) !void {
    if (out.len == 256) return @memcpy(out, std.mem.asBytes(src));
    if (out.len != 132) return error.InvalidRecord;
    try quant(src, out[0..128], out[128..130]);
    @memset(out[130..], 0);
}

pub fn score(q: *const Query, record: []const u8) f32 {
    var key: [128]f32 = undefined;
    if (record.len == 132) {
        const s = getScale(record[128..]);
        for (&key, record[0..128]) |*x, b| x.* = signed(b) * s;
    } else {
        for (&key, 0..) |*x, i| x.* = float(std.mem.readInt(u16, record[i * 2 ..][0..2], .little));
    }
    var total: f32 = 0;
    for (q) |*head| {
        var sum: f32 = 0;
        for (head, &key) |v, k| sum += v * k;
        total += @max(0, sum);
    }
    return total / @sqrt(@as(f32, 128));
}

/// Vectorize over eight keys. Preserve scalar dot and head order to keep ties deterministic.
pub fn scoreKeys(q: *const Query, index: []const u8, out: []f32) void {
    std.debug.assert(index.len >= out.len * 132);
    const V = @Vector(8, f32);
    var i: usize = 0;
    while (i + 8 <= out.len) : (i += 8) {
        const tile = index[i * 132 ..][0 .. 8 * 132];
        var scales: V = undefined;
        inline for (0..8) |j| scales[j] = getScale(tile[j * 132 + 128 ..]);
        var sums: [4]V = @splat(@splat(0));
        for (0..128) |d| {
            var bytes: @Vector(8, i8) = undefined;
            inline for (0..8) |j| bytes[j] = @bitCast(tile[j * 132 + d]);
            const key = @as(V, @floatFromInt(bytes)) * scales;
            inline for (0..4) |head| sums[head] += @as(V, @splat(q[head][d])) * key;
        }
        var total: V = @splat(0);
        inline for (0..4) |head| total += @max(@as(V, @splat(0)), sums[head]);
        out[i..][0..8].* = total / @as(V, @splat(@sqrt(@as(f32, 128))));
    }
    while (i < out.len) : (i += 1) out[i] = score(q, index[i * 132 ..][0..132]);
}

/// SIMD across independent queries. Each lane preserves score()'s scalar FP32 order.
pub fn scoreTile(q: []const Query, index: []const u8, candidates: ?[]const u32, out: []f32, stride: usize) void {
    const V = @Vector(8, f32);
    var transposed: [4][128]V = undefined;
    for (0..4) |head| for (0..128) |d| {
        var x: [8]f32 = @splat(0);
        for (q, 0..) |*row, i| x[i] = row[head][d];
        transposed[head][d] = x;
    };
    for (0..stride) |b| {
        const id = if (candidates) |ids| ids[b] else b;
        const record = index[id * 132 ..][0..132];
        const scale = getScale(record[128..]);
        var sums: [4]V = @splat(@splat(0));
        for (0..128) |d| {
            const k: V = @splat(signed(record[d]) * scale);
            inline for (0..4) |head| sums[head] += transposed[head][d] * k;
        }
        var total: V = @splat(0);
        for (sums) |v| total += @max(@as(V, @splat(0)), v);
        total /= @as(V, @splat(@sqrt(@as(f32, 128))));
        const scalars: [8]f32 = total;
        for (0..q.len) |i| out[i * stride + b] = scalars[i];
    }
}

pub const Stats = extern struct {
    archived_blocks: u64 = 0,
    epoch: u64 = 1,
    file_bytes: u64 = 0,
    fetch_calls: u64 = 0,
    req_blocks_total: u64 = 0,
    unique_blocks_read: u64 = 0,
    coalesced_reads: u64 = 0,
    bytes_read: u64 = 0,
    bytes_written: u64 = 0,
};

pub const Store = struct {
    gpa: Allocator,
    io: std.Io,
    dir: []u8,
    path: []u8,
    file: std.Io.File,
    width: usize,
    stats: Stats = .{},
    write_ops: u64 = 0,
    backend: ?*win.Backend = null,

    pub fn init(a: Allocator, io: std.Io, root: []const u8, width: usize) !Store {
        if (width == 0 or root.len == 0) return error.InvalidRecord;
        var nonce: u64 = undefined;
        io.random(std.mem.asBytes(&nonce));
        const dir = try std.fmt.allocPrint(a, "{s}{c}tf-hkv-{x}", .{ root, std.fs.path.sep, nonce });
        errdefer a.free(dir);
        const cwd = Dir.cwd();
        try cwd.createDir(io, dir, .default_dir);
        errdefer cwd.deleteDir(io, dir) catch {};
        const direct = win.enabled and (width == 4128 or width == 8192);
        const path = try std.fs.path.join(a, &.{ dir, if (direct) "kv_data.bin" else "blocks.tmp" });
        errdefer a.free(path);
        if (win.enabled and direct) {
            const b = try win.Backend.init(a, path, width);
            const file: std.Io.File = .{ .handle = b.data, .flags = .{ .nonblocking = true } };
            return .{ .gpa = a, .io = io, .dir = dir, .path = path, .file = file, .width = width, .backend = b };
        }
        const file = try cwd.createFile(io, path, .{ .read = true, .exclusive = true });
        return .{ .gpa = a, .io = io, .dir = dir, .path = path, .file = file, .width = width };
    }

    pub fn deinit(s: *Store) void {
        if (win.enabled and s.backend != null) {
            s.backend.?.deinit(s.gpa);
        } else {
            s.file.close(s.io);
            Dir.cwd().deleteFile(s.io, s.path) catch |e| std.log.warn("HKV unlink failed ({s})", .{@errorName(e)});
        }
        Dir.cwd().deleteDir(s.io, s.dir) catch |e| std.log.warn("HKV rmdir failed ({s})", .{@errorName(e)});
        s.gpa.free(s.path);
        s.gpa.free(s.dir);
        s.* = undefined;
    }

    pub fn put(s: *Store, epoch: u64, first: u64, records: []const u8) !void {
        if (s.stats.epoch != epoch) return error.StaleEpoch;
        if (first != s.stats.archived_blocks or records.len % s.width != 0) return error.BadRange;
        const start = try std.math.mul(u64, first, s.width);
        const end = try std.math.add(u64, start, records.len);
        if (win.enabled) if (s.backend) |b| {
            const last = end / s.width;
            if (last > @as(u64, 1) << 32) return error.BadRange;
            try b.append(s.gpa, @intCast(first), records);
            s.stats.archived_blocks = last;
            s.stats.file_bytes = @max(s.stats.file_bytes, last * b.width + b.scale_file_bytes);
            s.stats.bytes_written = b.written;
            s.write_ops = b.writes;
            return;
        };
        try s.file.writePositionalAll(s.io, records, start);
        s.stats.file_bytes = @max(end, s.stats.file_bytes);
        s.stats.archived_blocks += records.len / s.width;
        s.stats.bytes_written += records.len;
        if (records.len > 0) s.write_ops += 1;
    }

    pub fn resetFile(s: *Store) !void {
        if (s.stats.archived_blocks != 0) return error.BadRange;
        if (win.enabled) if (s.backend) |b| {
            b.cancel();
            if (b.scale) |f| {
                const scale: std.Io.File = .{ .handle = f, .flags = .{ .nonblocking = true } };
                try scale.setLength(s.io, 0);
            }
            b.writes = 0;
            b.written = 0;
            b.scale_file_bytes = 0;
            b.peak = 0;
            b.read_batches = 0;
        };
        try s.file.setLength(s.io, 0);
        s.stats = .{ .epoch = s.stats.epoch };
        s.write_ops = 0;
    }

    pub fn startRead(s: *Store, slot: *win.Slot, epoch: u64, ids: []const u32) !void {
        if (epoch != s.stats.epoch) return error.StaleEpoch;
        if (ids.len == 0 or ids[ids.len - 1] >= s.stats.archived_blocks) return error.BadRange;
        try s.backend.?.start(slot, epoch, ids);
    }

    pub fn account(s: *Store, requests: usize, unique: usize, runs: usize) void {
        s.stats.coalesced_reads += runs;
        s.stats.bytes_read += unique * (if (s.backend) |b| b.width else s.width);
        s.stats.fetch_calls += 1;
        s.stats.req_blocks_total += requests;
        s.stats.unique_blocks_read += unique;
    }

    pub fn read(s: *Store, epoch: u64, req: []const u32, records: []u8, ids: []u32, remap: []u32) !usize {
        if (s.stats.epoch != epoch) return error.StaleEpoch;
        if (remap.len < req.len) return error.SlotCapacity;
        const sorted = try s.gpa.dupe(u32, req);
        defer s.gpa.free(sorted);
        std.mem.sort(u32, sorted, {}, std.sort.asc(u32));
        var n: usize = 0;
        for (sorted) |id| {
            if (id >= s.stats.archived_blocks) return error.BadRange;
            if (n != 0 and ids[n - 1] == id) continue;
            if (n == ids.len or n >= records.len / s.width) return error.SlotCapacity;
            ids[n] = id;
            n += 1;
        }
        for (req, remap[0..req.len]) |id, *slot| {
            var lo: usize = 0;
            var hi = n;
            while (lo < hi) {
                const mid = (lo + hi) / 2;
                if (ids[mid] < id) lo = mid + 1 else hi = mid;
            }
            slot.* = @intCast(lo);
        }
        if (win.enabled and n != 0) if (s.backend) |b| {
            var slot: win.Slot = .{};
            defer slot.free();
            try s.startRead(&slot, epoch, ids[0..n]);
            const runs = try b.finish(&slot, s.stats.epoch);
            defer slot.state = .idle;
            for (ids[0..n], 0..) |id, i| try b.record(&slot, i, id, records[i * s.width ..][0..s.width]);
            s.account(req.len, n, runs);
            return n;
        };
        var i: usize = 0;
        var runs: usize = 0;
        while (i < n) {
            var j = i + 1;
            while (j < n and ids[j] - ids[j - 1] == 1) j += 1;
            const dst = records[i * s.width .. j * s.width];
            if (try s.file.readPositionalAll(s.io, dst, @as(u64, ids[i]) * s.width) != dst.len) return error.ShortRead;
            runs += 1;
            i = j;
        }
        s.account(req.len, n, runs);
        return n;
    }

    pub fn truncate(s: *Store, keep: u64) !u64 {
        if (keep > s.stats.archived_blocks) return error.BadRange;
        const next = try std.math.add(u64, s.stats.epoch, 1);
        if (win.enabled) if (s.backend) |b| b.rewind(@intCast(keep), next);
        s.stats.epoch = next;
        s.stats.archived_blocks = keep;
        return s.stats.epoch;
    }
};

fn status(err: anyerror) c_int {
    return switch (err) {
        error.InvalidRecord => 1,
        error.StaleEpoch => 2,
        error.BadRange, error.Overflow => 3,
        error.SlotCapacity => 4,
        error.OutOfMemory => 6,
        else => 5,
    };
}

// Same calling convention and argument order as hkv_abi.h, without requiring its C++ library at link time.
pub fn open(dir: ?[*:0]const u8, tag: ?[*:0]const u8, width: u32, flags: u32, out: ?*?*Store) callconv(.c) c_int {
    const result = out orelse return 1;
    result.* = null;
    if (flags != 0 or dir == null or tag == null or dir.?[0] == 0 or tag.?[0] == 0) return 1;
    if (width != 8192 and width != 4128 and width != 256 and width != 132) return 1;
    const label = std.mem.span(tag.?);
    if (label.len > 128 or std.mem.indexOfAny(u8, label, "/\\:*?\"<>|") != null) return 1;
    const a = std.heap.page_allocator;
    const s = a.create(Store) catch return 6;
    s.* = Store.init(a, std.Io.Threaded.global_single_threaded.io(), std.mem.span(dir.?), width) catch |e| {
        a.destroy(s);
        return status(e);
    };
    result.* = s;
    return 0;
}

pub fn append(handle: ?*Store, epoch: u64, first: u64, data: ?[*]const u8, n: u32) callconv(.c) c_int {
    const s = handle orelse return 1;
    if (epoch != s.stats.epoch) return 2;
    if (first != s.stats.archived_blocks or first > (@as(u64, 1) << 32) - n) return 3;
    if (n > 0 and data == null) return 1;
    s.put(epoch, first, if (data) |p| p[0 .. s.width * n] else &.{}) catch |e| return status(e);
    return 0;
}

pub fn fetch(handle: ?*Store, epoch: u64, req: ?[*]const u32, n: u32, data: ?[*]u8, cap: u32, ids: ?[*]u32, count: ?*u32, remap: ?[*]u32) callconv(.c) c_int {
    const s = handle orelse return 1;
    const result = count orelse return 1;
    result.* = 0;
    if (epoch != s.stats.epoch) return 2;
    if (n == 0) {
        s.stats.fetch_calls += 1;
        return 0;
    }
    if (req == null or data == null or ids == null or remap == null) return 1;
    result.* = @intCast(s.read(epoch, req.?[0..n], data.?[0 .. s.width * cap], ids.?[0..cap], remap.?[0..n]) catch |e| return status(e));
    return 0;
}

pub fn rewind(handle: ?*Store, keep: u64, epoch: ?*u64) callconv(.c) c_int {
    const s = handle orelse return 1;
    const result = epoch orelse return 1;
    result.* = s.truncate(keep) catch |e| return status(e);
    return 0;
}

pub fn get_stats(handle: ?*const Store, out: ?*Stats) callconv(.c) c_int {
    const s = handle orelse return 1;
    const result = out orelse return 1;
    result.* = s.stats;
    return 0;
}

pub fn close(handle: ?*Store) callconv(.c) void {
    const s = handle orelse return;
    const a = s.gpa;
    s.deinit();
    a.destroy(s);
}

test {
    _ = @import("hkv_test.zig");
}
