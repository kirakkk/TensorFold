//! Real Flash Next host entry points with ordinary CPU buffers standing in for device memory.
const std = @import("std");
const hip = @import("hip");
const t = std.testing;
const cache = @import("cache.zig");
const dev = @import("hkv_session.zig");
const h = @import("hkv_bridge.zig");
const st = h.state;
const model = @import("model.zig");
const config = @import("../config.zig");
const engine = @import("engine.zig");

test {
    _ = @import("hkv_bounds_test.zig");
    _ = @import("hkv_1m_test.zig");
}

fn copy(dst: hip.abi.DevicePtr, src: hip.abi.DevicePtr, len: usize, _: hip.abi.Stream) callconv(.c) c_int {
    @memcpy(@as([*]u8, @ptrCast(dst.?))[0..len], @as([*]const u8, @ptrCast(src.?))[0..len]);
    return 0;
}
fn upload(dst: hip.abi.DevicePtr, src: [*]const u8, len: usize) callconv(.c) c_int {
    @memcpy(@as([*]u8, @ptrCast(dst.?))[0..len], src[0..len]);
    return 0;
}
fn download(dst: [*]u8, src: hip.abi.DevicePtr, len: usize) callconv(.c) c_int {
    @memcpy(dst[0..len], @as([*]const u8, @ptrCast(src.?))[0..len]);
    return 0;
}
fn sync(_: hip.abi.Stream) callconv(.c) c_int {
    return 0;
}
fn stub(r: *hip.Runtime) hip.Stream {
    r.api.hipStreamSynchronize = sync;
    r.api.hipMemcpyDtoDAsync = copy;
    r.api.hipMemcpyDtoH = download;
    r.api.hipMemcpyHtoD = upload;
    return .{ .r = r, .handle = null };
}

test "HKV policy resolves CLI and env, with explicit off preserving the native policy" {
    var notes: hip.Policy.Notes = .{};
    const off = try hip.Policy.resolve("hkv=off", .none, &notes);
    try t.expectEqualDeep(hip.Policy{}, off);
    const p = try hip.Policy.resolve("hkv=shadow,hkv_hot_tokens=4096,hkv_layer_mask=3", .{ .vars = &.{
        .{ "TF_HKV_MODE", "int8" },      .{ "TF_HKV_INDEX_MODE", "int8" },   .{ "TF_HKV_REFRESH_INTERVAL", "1" },
        .{ "TF_HKV_DIR", "./test tmp" }, .{ "TF_HKV_LAYER_MASK", "3,7,39" },
    } }, &notes);
    try t.expect(p.hkv.mode == .int8 and p.hkv.index_mode == .int8 and p.hkv.hot_tokens == 4096);
    try t.expect(p.hkv.refresh_interval == 1 and p.hkv.selected(3) and p.hkv.selected(39) and !p.hkv.selected(11));
    try t.expectEqualStrings("./test tmp", p.hkv.dir.slice().?);
    try t.expect(p.slots == 0 and !p.graphsOn() and p.mtp.drafts == 0);
    for ([_][]const u8{ "hkv=bf16,kv=host", "hkv_hot_tokens=510", "hkv=bf16,hkv_index_mode=int8", "hkv_refresh_interval=0" }) |bad|
        try t.expectError(error.BadValue, hip.Policy.resolve(bad, .none, &notes));
}

test "HKV mixed layer offsets, actual cache totals, admission and native GDN state" {
    var cfg = try config.parse(t.allocator, @embedFile("../fixtures/config.json"));
    defer cfg.deinit();
    cfg.layers = 40;
    cfg.mtp.layers = 0;
    var kinds: [40]bool = undefined;
    for (&kinds, 0..) |*linear, i| {
        linear.* = i % 4 != 3;
        cfg.kinds[i] = if (linear.*) .linear_attention else .sparse_attention;
    }
    const dims = try model.Dims.of(&cfg, 1);
    const cap = cache.capacity(409600);
    const native = cache.Layout.of(dims, &kinds, cap, .bf16);
    try t.expectEqual(8652157440, native.sparseTotal());
    try t.expectEqualDeep(native, native.withHkv(.{}, &kinds));
    var p: hip.Policy = .{};
    try p.apply("hkv=bf16,hkv_layer_mask=3,hkv_dir=.");
    const l = native.withHkv(p, &kinds);
    const one = st.Layout.of(p, cap);
    try t.expectEqual(native.bytes() - native.sparseBytes() + one.bytes(), l.bytes());
    try t.expectEqual(native.restBytes(), l.restBytes());
    var c: cache.Caches = undefined;
    c.layout = l;
    var slots: [40]usize = @splat(0);
    slots[7] = 1;
    slots[39] = 9;
    c.slot = &slots;
    c.mem.ptr = @ptrFromInt(0x10000);
    c.hkv = try dev.Session.init(t.allocator, t.io, p, &kinds, c.mem.base(), cap, 409600);
    defer c.hkv.?.deinit();
    try t.expectEqual(c.mem.base() + one.bytes(), c.sparse(7).k);
    try t.expectEqual(c.mem.base() + l.sparseTotal(), c.sparse(39).pooled + l.pooled_bytes);
    try t.expectEqual(c.mem.base() + l.sparseTotal(), c.linearAt(0).conv);
    try p.apply("hkv_layer_mask=all");
    const all = native.withHkv(p, &kinds);
    try t.expectEqual(10, all.compact_layers);
    try t.expectEqual(401216000, all.sparseTotal());
    const plan = @import("plan.zig");
    const room = try plan.streamBytes(&cfg, 1) - 10 * 12 * 256 + all.sparseTotal();
    try t.expect(try plan.hkvWindow(&cfg, p, room) >= 409600);
    try t.expect(try plan.hkvWindow(&cfg, p, room - 1) < 409600);
}

test "HKV cold, ring and staged planes, full causal prefix, sparse order, slot reuse and guards" {
    var p: hip.Policy = .{};
    try p.apply("hkv=bf16,hkv_hot_tokens=4,hkv_dir=.");
    const l = st.Layout.of(p, 64);
    const bytes = try t.allocator.alloc(u16, l.bytes() / 2);
    defer t.allocator.free(bytes);
    @memset(bytes, 0xdead);
    const base = @intFromPtr(bytes.ptr);
    const a = l.offsets(base);
    var r: hip.Runtime = undefined;
    const stream = stub(&r);
    const s = try dev.Session.init(t.allocator, t.io, p, &.{false}, base, 64, 47);
    defer s.deinit();
    try s.reset();
    const layer = s.get(0).?;
    try layer.begin(0, 12);
    for (0..4) |plane| for (0..12) |i| {
        const value: u16 = @intCast(100 * plane + i);
        @memset(&layer.staged[i / 4][plane][i % 4], value);
        @memset(&layer.raw[i / 4][i % 4], 0);
        try dev.up(&r, st.plane(a.stage, l.stage_rows, plane, i), std.mem.asBytes(&layer.staged[i / 4][plane][i % 4]));
    };
    try s.keep(stream, 12, 12);
    try layer.begin(12, 3);
    for (0..4) |plane| for (0..3) |i| {
        @memset(&layer.staged[0][plane][i], @intCast(100 * plane + i + 12));
    };
    const put = @import("hkv_attention.zig").materialize;
    const full = try h.select.Row.dense(15);
    try put(s, layer, stream, &full, &.{});
    try t.expectEqual(2, layer.cold.stats.unique_blocks_read);
    try t.expectEqual(1, layer.cold.stats.coalesced_reads);
    try put(s, layer, stream, &full, full.blocks[0..full.n]);
    try t.expectEqual(1, layer.cold.stats.fetch_calls);
    for (0..4) |plane| for (0..15) |i| {
        const addr = st.plane(a.slot, l.recallRows(), plane, i);
        const v: *const [256]u16 = @ptrFromInt(addr);
        for (v) |x| try t.expectEqual(100 * plane + i, x);
    };
    var subset: h.select.Row = .{ .end = 15 };
    try subset.add(1);
    try subset.add(2);
    try put(s, layer, stream, &subset, &.{});
    for (0..4) |plane| for (0..11) |i| {
        const v: *const u16 = @ptrFromInt(st.plane(a.slot, l.recallRows(), plane, i));
        try t.expectEqual(100 * plane + i + 4, v.*);
    };
    var c: cache.Caches = undefined;
    c.hkv = s;
    c.len = 12;
    c.pooled = 3;
    c.history = .{ 0, 0 };
    try t.expectError(error.TreesNotBuilt, @import("tree.zig").checkKeep(&.{.{ .caches = &c, .tokens = &.{ 1, 2, 3 }, .kept = 2, .path = &.{ 0, 2 } }}));
    try t.expectError(error.SnapshotMismatch, @import("snapshot.zig").save(t.allocator, .{ .d = &r, .bounce = &.{} }, stream, &c, null, 12, 4));
    var e: engine.Engine = undefined;
    e.o = .{ .policy = p };
    e.graphed = true;
    try t.expectEqual(engine.Pick.eager, try e.choose(&.{}));
    try s.reset();
    try t.expectEqual(0, layer.committed_len);
    try t.expectEqual(2, layer.epoch);
}

test "HKV rejects a failed multi-layer commit and drops the previously accepted suffix" {
    var p: hip.Policy = .{};
    try p.apply("hkv=int8,hkv_index_mode=int8,hkv_hot_tokens=4,hkv_dir=.");
    const l = st.Layout.of(p, 64);
    const mem = try t.allocator.alloc(u16, l.bytes());
    defer t.allocator.free(mem);
    @memset(mem, 0);
    var r: hip.Runtime = undefined;
    const stream = stub(&r);
    const s = try dev.Session.init(t.allocator, t.io, p, &.{ false, false }, @intFromPtr(mem.ptr), 64, 47);
    defer s.deinit();
    try s.reset();
    for (s.layers) |*layer| {
        try layer.begin(0, 4);
        layer.staged[0] = std.mem.zeroes(h.Block);
        layer.raw[0] = std.mem.zeroes(h.Raw);
    }
    s.layers[1].staged[0][3][3][255] = 0x7fc0;
    try t.expectError(error.NonFinite, s.keep(stream, 4, 4));
    try t.expectEqual(if (h.win.enabled) 4096 else 4128, s.layers[0].cold.stats.file_bytes);
    try t.expectEqual(0, s.layers[1].cold.stats.file_bytes);
    for (s.layers) |*layer| {
        try t.expectEqual(0, layer.committed_len);
        try t.expectEqual(0, layer.cold.stats.archived_blocks);
        try t.expectEqual(0, layer.raw_file.stats.archived_blocks);
        try t.expectEqual(0, layer.resident);
        try t.expectEqual(2, layer.epoch);
        try layer.begin(0, 5);
        layer.staged[0] = std.mem.zeroes(h.Block);
        layer.raw[0] = std.mem.zeroes(h.Raw);
        layer.staged[1][0][0][0] = 0x7fc0; // A rejected row must never be packed.
    }
    try s.keep(stream, 4, 4);
    for (s.layers) |*layer| {
        try t.expectEqual(4, layer.committed_len);
        try t.expectEqual(1, layer.cold.stats.archived_blocks);
        try t.expectEqual(3, layer.epoch);
        try t.expectEqual(0, layer.tail[0][0][0]);
    }
}

test "HKV shadow reads native planes only at keep, validates the disk image, emits ID-only JSONL" {
    var p: hip.Policy = .{};
    try p.apply("hkv=shadow,hkv_dir=.");
    const l = st.Layout.of(p, 64);
    const mem = try t.allocator.alloc(u16, l.bytes() / 2);
    defer t.allocator.free(mem);
    for (mem, 0..) |*v, i| v.* = @truncate(i);
    var r: hip.Runtime = undefined;
    const stream = stub(&r);
    const s = try dev.Session.init(t.allocator, t.io, p, &.{false}, @intFromPtr(mem.ptr), 64, 47);
    defer s.deinit();
    try s.reset();
    const layer = &s.layers[0];
    try layer.begin(0, 7);
    layer.raw[0] = std.mem.zeroes(h.Raw);
    layer.raw[1] = std.mem.zeroes(h.Raw);
    try t.expectEqual(0, layer.cold.stats.bytes_written);
    try s.keep(stream, 6, 6);
    try t.expectEqual(8192, layer.cold.stats.bytes_read);
    try t.expectEqual(8192, layer.cold.stats.bytes_written);
    try t.expectEqual(0, layer.mismatches);
    try t.expectEqual(1024, layer.raw_file.stats.file_bytes);
    var record: h.Block = undefined;
    var ids: [1]u32 = undefined;
    var map: [1]u32 = undefined;
    _ = try layer.cold.read(layer.epoch, &.{0}, std.mem.asBytes(&record), &ids, &map);
    for (0..4) |plane| {
        const start = 64 * 256 * plane;
        try t.expectEqualSlices(u16, mem[start..][0..1024], @as(*[1024]u16, @ptrCast(&record[plane])));
        try t.expectEqual(mem[start + 1280], layer.tail[plane][1][0]);
        try t.expectEqual(0, layer.tail[plane][2][0]);
    }
    const path = try std.fmt.bufPrint(&s.trace_path.buf, "{s}/miss.jsonl", .{layer.cold.dir});
    try s.misses(layer, &.{ 3, 7 });
    s.trace.?.close(t.io);
    s.trace = null;
    const dir = std.Io.Dir.cwd();
    defer dir.deleteFile(t.io, path) catch {};
    const text = try dir.readFileAlloc(t.io, path, t.allocator, .limited(1024));
    defer t.allocator.free(text);
    try t.expectEqualStrings("{\"round\":0,\"space\":\"s1-e2-L0-r0\",\"ids\":[3,7]}\n", text);
    try s.reset();
    try t.expectEqual(0, layer.cold.stats.bytes_written);
    try t.expectEqual(0, layer.cold.write_ops);
    try t.expectEqual(0, try layer.cold.file.length(t.io));
}

fn metric(line: []const u8, key: []const u8) !u64 {
    var fields = std.mem.splitScalar(u8, line, ' ');
    var result: ?u64 = null;
    while (fields.next()) |field| {
        const split = std.mem.indexOfScalar(u8, field, '=') orelse continue;
        if (!std.mem.eql(u8, field[0..split], key)) continue;
        if (result != null) return error.DuplicateMetric;
        result = try std.fmt.parseInt(u64, field[split + 1 ..], 10);
    }
    return result orelse error.MissingMetric;
}

test "HKV real startup and request statistics reconcile with ten-layer cache allocation" {
    var cfg = try config.parse(t.allocator, @embedFile("../fixtures/config.json"));
    defer cfg.deinit();
    cfg.layers = 40;
    cfg.mtp.layers = 0;
    var kinds: [40]bool = undefined;
    for (&kinds, 0..) |*x, i| {
        x.* = i % 4 != 3;
        cfg.kinds[i] = if (x.*) .linear_attention else .sparse_attention;
    }
    const d = try model.Dims.of(&cfg, 1);
    const cap = cache.capacity(409600);
    const native = cache.Layout.of(d, &kinds, cap, .bf16);
    const flat = cache.Layout.of(d, &kinds, cache.capacity(32768), .bf16);
    var flat_buf: [1536]u8 = undefined;
    const flat_line = flat.flatStatsLine(32768, &flat_buf);
    try t.expectEqual(10, try metric(flat_line, "layers"));
    try t.expectEqual(flat.sparseTotal(), try metric(flat_line, "actual_qsa_device_bytes"));
    try t.expectEqual(flat.sparseTotal(), try metric(flat_line, "flat_kv_bytes") +
        try metric(flat_line, "raw_index_bytes") + try metric(flat_line, "index_bytes"));
    for ([_][]const u8{ "hkv=shadow", "hkv=bf16", "hkv=int8", "hkv=int8,hkv_index_mode=int8", "hkv=bf16,hkv_layer_mask=3" }) |flags| {
        var p: hip.Policy = .{};
        try p.apply(flags);
        // A relative root for normal tests, plus the process's actual Windows temp path under the build runner.
        if (std.c.getenv("TEMP") == null) try p.apply("hkv_dir=.");
        const layout = native.withHkv(p, &kinds);
        const s = try dev.Session.init(t.allocator, t.io, p, &kinds, 0, cap, 409600);
        defer s.deinit();
        var buf: [1536]u8 = undefined;
        const line = s.statsLine("startup", &buf);
        try t.expect(std.mem.startsWith(u8, line, "HKV_STATS phase=startup mode="));
        try t.expectEqual(409600, try metric(line, "logical_window"));
        try t.expectEqual(native.sparseTotal(), try metric(line, "baseline_qsa_device_bytes"));
        try t.expectEqual(layout.sparseTotal(), try metric(line, "actual_qsa_device_bytes"));
        try t.expectEqual(native.bytes() - layout.bytes(), try metric(line, "saved_device_bytes"));
        var parts: u64 = (10 - layout.compact_layers) * (cap * 2048 + 20 * 256);
        for ([_][]const u8{ "index_bytes", "hot_ring_bytes", "staging_bytes", "recall_slot_bytes" }) |key| parts += try metric(line, key);
        try t.expectEqual(layout.sparseTotal(), parts);
        try s.reset();
        const layer = s.get(3).?;
        try layer.begin(0, 4);
        layer.staged[0] = std.mem.zeroes(h.Block);
        layer.raw[0] = std.mem.zeroes(h.Raw);
        try layer.commit(4);
        for (s.layers) |*item| item.refreshes = 4;
        const after = s.statsLine("request", &buf);
        try t.expectEqual(4, try metric(after, "refresh_count"));
        try t.expectEqual(4 * s.layers.len, try metric(after, "refreshes"));
        try t.expectEqual(1, try metric(after, "decode_blocks"));
        const width: usize = if (p.hkv.mode == .int8) 4128 else 8192;
        try t.expectEqual(width, try metric(after, "record_bytes"));
        const data = if (h.win.enabled and width == 4128) 4096 else width;
        try t.expectEqual(data, try metric(after, "data_record_bytes"));
        try t.expectEqual(0, try metric(after, "scale_disk_bytes"));
        try t.expectEqual(width - data, try metric(after, "scale_payload_bytes"));
        try t.expectEqual(data + 1024, try metric(after, "cold_disk_bytes"));
        try t.expectEqual(data + 1024, try metric(after, "cold_write_bytes"));
        try t.expectEqual(2, try metric(after, "cold_write_ops"));
        const checks: u64 = @intFromBool(p.hkv.mode == .shadow);
        for ([_][]const u8{ "fetch_calls", "unique_blocks_read", "coalesced_reads", "cold_read_ops" }) |key| try t.expectEqual(checks, try metric(after, key));
        try t.expectEqual(checks * width, try metric(after, "cold_read_bytes"));
    }
}

test "HKV decode 2046 through 2052 and grouped underfill at the dense boundary" {
    const sel = h.select;
    var work: sel.Work = .{};
    var refresh: usize = 0;
    const scores: [768]f32 = @splat(0);
    for (2046..2053) |end| {
        const kind = sel.path(true, false, end - 1, 1);
        var batch: sel.Batch = .{ .offset = end - 1, .rows = 1, .kind = kind };
        const row = if (kind == .dense) try sel.Row.dense(end) else if (work.reusable(1, end - 1, 32)) blk: {
            work.end = end;
            break :blk try sel.Row.reuse(&work, end);
        } else blk: {
            try t.expectEqual(2049, end);
            refresh += 1;
            break :blk try batch.rank(0, scores[0 .. end / 4], &work, 1);
        };
        try t.expectEqual(end, row.count());
        for (row.blocks[0..row.n], 0..) |b, i| try t.expectEqual(i, b);
    }
    try t.expectEqual(1, refresh);
    work.refresh = 2048;
    try t.expect(!work.reusable(1, 2052, 32));
    for ([_]usize{ 65, 768, 1024 }) |n| {
        const off: usize = if (n == 768) 1536 else 2048;
        var b: sel.Batch = .{ .offset = off, .rows = n, .kind = .prefill };
        for (0..8) |_| try b.group(scores[0 .. (off + n) / 4]);
        try b.finishGroups();
        for (@max(off + 1, 2047)..2054) |end| {
            try t.expect(b.visible(end) == null);
            const row = try b.rank(end - off - 1, scores[0 .. end / 4], &work, 1);
            try t.expectEqual(@min(end / 4, 512), row.n);
            for (row.blocks[0..row.n], 0..) |id, i| try t.expectEqual(i, id);
        }
    }
}

test "HKV 4096 prefill in 512-row chunks matches every chronological K/V input with six cold batches" {
    for ([_]st.Mode{ .bf16, .int8 }) |mode| {
        var p: hip.Policy = .{};
        try p.apply("hkv=bf16,hkv_dir=.");
        if (mode == .int8) try p.apply("hkv=int8");
        const l = st.Layout.of(p, 4160);
        const buf = try t.allocator.alloc(u16, l.bytes() / 2);
        defer t.allocator.free(buf);
        var runtime: hip.Runtime = undefined;
        const stream = stub(&runtime);
        const session = try dev.Session.init(t.allocator, t.io, p, &.{false}, @intFromPtr(buf.ptr), 4160, 4096);
        defer session.deinit();
        try session.reset();
        const layer = session.get(0).?;
        const a = l.offsets(layer.base);
        const rows = try t.allocator.alloc(h.select.Row, 512);
        defer t.allocator.free(rows);
        const ids = try t.allocator.alloc(i32, 512 * 2052);
        defer t.allocator.free(ids);
        const history = try t.allocator.alloc(h.Block, 1024);
        defer t.allocator.free(history);
        var old_fetches: usize = 0;
        for (0..8) |chunk| {
            const pos = chunk * 512;
            try layer.begin(pos, 512);
            @memset(layer.raw, std.mem.zeroes(h.Raw));
            for (0..128) |b| {
                const global = pos / 4 + b;
                for (0..4) |plane| for (0..4) |j| {
                    const data = &layer.staged[b][plane][j];
                    @memset(data, h.bf16(@floatFromInt(1 + global)));
                    data[0] = h.bf16(@floatFromInt(1 + j * 4 + plane));
                    data[17] = h.bf16(0.123);
                };
                var rec: [8192]u8 = undefined;
                const width = layer.cold.width;
                try h.pack(&layer.staged[b], rec[0..width]);
                try h.unpack(rec[0..width], &history[global]);
                for (0..4) |plane| try dev.up(&runtime, st.plane(a.stage, l.stage_rows, plane, b * 4), std.mem.asBytes(&history[global][plane]));
            }
            for (rows, 0..) |*row, i| {
                const end = pos + i + 1;
                row.* = .{ .end = end };
                const omit = if (end / 4 > 512) i % 2 else 2;
                // Alternating first IDs invalidate the old row-by-row prefix cache.
                for (0..end / 4) |b| {
                    if (row.n == 512) break;
                    if (end / 4 > 512 and b == omit) continue;
                    try row.add(b);
                }
                if (row.n > 0 and st.source(layer, row.blocks[0]) == .cold) old_fetches += 1;
            }
            const result = try @import("hkv_batch.zig").place(session, layer, stream, rows, ids, 2052);
            try t.expectEqual(512, result.n);
            var checked: [8192]usize = @splat(0);
            for (rows, 0..) |*row, r| {
                for (0..row.count()) |k| {
                    const local: usize = @intCast(ids[r * 2052 + k]);
                    if (local >= result.stride) return error.OutOfRange;
                    const full = k < row.n * 4;
                    const block = if (full) row.blocks[k / 4] else row.end / 4;
                    const tag = 1 + block * 4 + k % 4 + @as(usize, if (full) 0 else 4096);
                    if (checked[local] != 0) {
                        if (checked[local] != tag) return error.AliasedKey;
                        continue;
                    }
                    checked[local] = tag;
                    const src = if (full) &history[block] else &layer.staged[block - pos / 4];
                    for (0..4) |plane| {
                        const actual: *const [256]u16 = @ptrFromInt(st.plane(a.slot, result.stride, plane, local));
                        try t.expectEqualSlices(u16, &src[plane][k % 4], actual);
                    }
                }
            }
            try session.keep(stream, pos + 512, 512);
        }
        try t.expectEqual(3072, old_fetches);
        try t.expectEqual(6, layer.cold.stats.fetch_calls);
        try t.expectEqual(8, session.batch_calls);
        try t.expectEqual(4096, session.batch_rows);
    }
}

test "HKV SIMD FP32 INT8 scoring preserves each scalar accumulation" {
    var q: [8]h.Query = undefined;
    var data: [7 * 132]u8 = undefined;
    for (&q, 0..) |*row, r| for (row, 0..) |*head, i| {
        for (head, 0..) |*x, j| x.* = @as(f32, @floatFromInt((r + j * i + 11) % 37)) / 11 - 1.25;
    };
    for (0..7) |b| {
        var key: h.Index = undefined;
        for (&key, 0..) |*v, d| v.* = h.bf16(@as(f32, @floatFromInt((d + b * 23) % 19)) * 0.19 - 1.25);
        try h.packIndex(&key, data[b * 132 ..][0..132]);
    }
    const blocks = [_]u32{ 1, 3, 5, 6 };
    var out: [32]f32 = undefined;
    for (1..9) |n| {
        h.scoreTile(q[0..n], &data, &blocks, &out, 4);
        for (0..n) |r| for (blocks, 0..) |b, j| {
            try t.expectEqual(h.score(&q[r], data[b * 132 ..][0..132]), out[r * 4 + j]);
        };
    }
}

test "HKV split fits maximal rows and maps a final warm subset to the decode prefix" {
    var p: hip.Policy = .{};
    try p.apply("hkv=bf16,hkv_dir=.");
    const l = st.Layout.of(p, 8256);
    const buf = try t.allocator.alloc(u16, l.bytes() / 2);
    defer t.allocator.free(buf);
    const base = @intFromPtr(buf.ptr);
    const s = try dev.Session.init(t.allocator, t.io, p, &.{false}, base, 8256, 8192);
    defer s.deinit();
    try s.reset();
    const layer = s.get(0).?;
    var runtime: hip.Runtime = undefined;
    const stream = stub(&runtime);
    const files = try t.allocator.alloc(h.Block, 1536);
    defer t.allocator.free(files);
    for (files, 0..) |*block, i| block.* = @splat(@splat(@splat(@intCast(i + 1))));
    try layer.cold.put(layer.epoch, 0, std.mem.sliceAsBytes(files));
    layer.committed_len = 6656;
    layer.hot_from = 1536;
    try layer.begin(6656, 3);
    var rows: [3]h.select.Row = undefined;
    for (&rows, 0..) |*row, i| {
        row.* = .{ .end = 6657 + i };
        for (0..512) |b| try row.add(512 * i + b);
    }
    const place = @import("hkv_batch.zig").place;
    var ids: [3 * 2052]i32 = undefined;
    const first = try place(s, layer, stream, &rows, &ids, 2052);
    try t.expectEqual(2, first.n);
    const second = try place(s, layer, stream, rows[2..], &ids, 2052);
    try t.expectEqual(1, second.n);
    try t.expectEqual(2, layer.cold.stats.fetch_calls);
    try t.expectEqual(1536, layer.cold.stats.unique_blocks_read);
    layer.pending = .{ .warm = true, .count = 512 };
    @memcpy(layer.pending.blocks[0..512], rows[1].blocks[0..512]);
    const warm = try place(s, layer, stream, rows[0..2], &ids, 2052);
    try t.expectEqual(l.recallRows(), warm.stride);
    const slot = l.offsets(base).slot;
    for (0..2048) |i| {
        try t.expectEqual(@as(i32, @intCast(i)), ids[2052 + i]);
        try t.expectEqual(@as(i32, @intCast(i + 2048)), ids[i]);
        const v: *const u16 = @ptrFromInt(st.plane(slot, warm.stride, 2, i));
        try t.expectEqual(513 + i / 4, v.*);
    }
}

test "HKV 1024-row shared workspace, delayed H2D and partial enqueue failure drain" {
    if (!h.win.enabled) return error.SkipZigTest;
    var r: hip.Runtime = undefined;
    _ = stub(&r);
    try @import("hkv_iocp_test.zig").pipeline(hip, dev, @import("hkv_batch.zig"), &r);
}

test "HKV R32 bank rollback, differential IOCP fetch and same ID in a new epoch" {
    if (!h.win.enabled) return error.SkipZigTest;
    const a = t.allocator;
    var r: hip.Runtime = undefined;
    const stream = stub(&r);
    var p: hip.Policy = .{};
    try p.apply("hkv=int8,hkv_refresh_interval=32,hkv_dir=.");
    const l = st.Layout.of(p, 8256);
    const mem = try a.alloc(u16, l.bytes() / 2);
    defer a.free(mem);
    const s = try dev.Session.init(a, t.io, p, &.{false}, @intFromPtr(mem.ptr), l.cap, 8192);
    defer s.deinit();
    try s.reset();
    const layer = s.get(0).?;
    const records = try a.alloc([4128]u8, 1024);
    defer a.free(records);
    for (records, 0..) |*record, i| {
        @memset(record[0..4096], @intCast(i % 97 + 1));
        for (0..16) |j| std.mem.writeInt(u16, record[4096 + j * 2 ..][0..2], 0x3c00, .little);
    }
    const pitch = l.recallRows();
    try layer.cold.put(layer.epoch, 0, std.mem.sliceAsBytes(records));
    layer.committed_len = 4096;
    layer.hot_from = 896;
    layer.work = .{ .epoch = layer.epoch, .end = 4096, .count = 512, .refresh = 4065 };
    for (layer.work.blocks[0..512], 0..) |*id, i| id.* = @intCast(i);
    const prior = layer.slot();
    try layer.beginCall(.spec_verify, 4096, 16);
    try t.expect(layer.banked());
    try s.coldPlanes(layer, stream, layer.work.blocks[0..512], prior, pitch, 0);
    const trial = layer.work;
    layer.pending = trial;
    layer.pending.refresh = 4097;
    for (layer.pending.blocks[0..512], 0..) |*id, i| id.* = @intCast(i + 1);
    try layer.pending_candidate_worksets.append(a, layer.pending);
    layer.selectBank(true, 512);
    const second = layer.slot();
    try t.expect(prior != second);
    try s.coldPlanes(layer, stream, layer.pending.blocks[0..512], second, pitch, 0);
    for (0..4) |plane| {
        const first: *const u16 = @ptrFromInt(st.plane(prior, pitch, plane, 0));
        const next: *const u16 = @ptrFromInt(st.plane(second, pitch, plane, 0));
        try t.expectEqual(h.bf16(1), first.*);
        try t.expectEqual(h.bf16(2), next.*);
    }
    const candidate = layer.pending;
    layer.resident = 512;
    try layer.commit(0);
    try t.expectEqual(512, layer.resident);
    try layer.beginCall(.spec_verify, 4096, 4);
    try t.expectEqual(prior, layer.slot());
    layer.selectBank(true, 512);
    try s.coldPlanes(layer, stream, candidate.blocks[0..512], layer.slot(), pitch, 0);
    try t.expectEqual(1023, s.cache_hits);
    try t.expectEqual(513, s.cache_misses);
    try t.expectEqual(2, layer.cold.stats.fetch_calls);
    try t.expectEqual(513 * 4096, layer.cold.stats.bytes_read);
    layer.pending = candidate;
    try layer.pending_candidate_worksets.append(a, candidate);
    try layer.commit(1);
    try layer.beginCall(.spec_verify, 4097, 2);
    layer.selectBank(false, 512);
    try t.expectEqual(second, layer.slot());
    const row = try h.select.Row.reuse(&layer.work, 4098);
    try @import("hkv_attention.zig").materialize(s, layer, stream, &row, layer.work.blocks[0..512]);
    try t.expectEqual(1023, s.cache_hits);
    try t.expectEqual(2, layer.cold.stats.fetch_calls);
    try s.reset();
    @memset(records[1][0..4096], 73);
    try layer.cold.put(layer.epoch, 0, std.mem.sliceAsBytes(records));
    layer.committed_len = 4096;
    layer.hot_from = 896;
    try layer.beginCall(.spec_verify, 4096, 2);
    try s.coldPlanes(layer, stream, &.{1}, layer.slot(), pitch, 0);
    const replaced: *const u16 = @ptrFromInt(layer.slot());
    try t.expectEqual(h.bf16(73), replaced.*);
    try t.expectEqual(1, s.cache_misses);
}
