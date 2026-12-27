//! Windows-only direct disk tests and deterministic CPU microbenchmark. Set TEMP to the chosen test volume.
const std = @import("std");
const t = std.testing;
const h = @import("hkv_bridge.zig");
const win = h.win;
const Handle = std.os.windows.HANDLE;

fn length(file: Handle) !u64 {
    const f: std.Io.File = .{ .handle = file, .flags = .{ .nonblocking = true } };
    return f.length(t.io);
}

fn syncOpen(path: []const u8, flags: u32) !Handle {
    const wide = try std.unicode.wtf8ToWtf16LeAllocZ(t.allocator, path);
    defer t.allocator.free(wide);
    const file = win.CreateFileW(wide, 0x80000000, 7, null, 3, flags, null) orelse return error.OpenFailed;
    if (file == std.os.windows.INVALID_HANDLE_VALUE) return error.OpenFailed;
    return file;
}

fn syncRead(file: Handle, off: u64, dest: []u8) !void {
    var bytes: u32 = 0;
    if (SetFilePointerEx(file, @intCast(off), null, 0) == 0 or
        win.ReadFile(file, dest.ptr, @intCast(dest.len), &bytes, null) == 0 or bytes != dest.len)
        return error.ReadFailed;
}

extern "kernel32" fn SetFilePointerEx(Handle, i64, ?*i64, u32) callconv(.winapi) i32;
extern "kernel32" fn QueryPerformanceCounter(*i64) callconv(.winapi) i32;
extern "kernel32" fn QueryPerformanceFrequency(*i64) callconv(.winapi) i32;

fn makeRecords(width: usize, count: usize) ![]u8 {
    const data = try t.allocator.alloc(u8, width * count);
    var rng = std.Random.DefaultPrng.init(0x58da72b);
    rng.random().bytes(data);
    return data;
}

test "HKV IOCP direct geometry, page boundaries, sorted unique QD64 scatter and exact scale page replay" {
    if (!win.enabled) return error.SkipZigTest;
    try t.expectError(error.UnsupportedSectorSize, (win.Geometry{ .logical = 512, .physical = 8192, .source = .storage }).alignment());
    for ([_]usize{ 4128, 8192 }) |width| {
        const root = try t.environ.getAlloc(t.allocator, "TEMP");
        defer t.allocator.free(root);
        var s = try h.Store.init(t.allocator, t.io, root, width);
        defer s.deinit();
        const b = s.backend.?;
        const g = b.sector;
        try t.expectEqual(4096, try g.alignment());
        std.debug.print("\n{s} {s} logical={d} physical={d} alignment={d} data={d}\n", .{
            root, @tagName(g.source), g.logical, g.physical, try g.alignment(), b.width,
        });
        const records = try makeRecords(width, 1027);
        defer t.allocator.free(records);
        var first: usize = 0;
        for ([_]usize{ 1, 127, 128, 129, 511, 1027 }) |end| {
            try s.put(1, first, records[first * width .. end * width]);
            try t.expectEqual(end * b.width, try length(b.data));
            if (b.scale) |f| {
                try t.expectEqual(end * 32, b.scales.items.len);
                try t.expectEqual(end / 128 * 4096, try length(f));
            }
            try t.expectEqual(end * b.width + b.scale_file_bytes, s.stats.file_bytes);
            first = end;
        }
        if (b.scale != null) {
            const path = try std.fs.path.join(t.allocator, &.{ s.dir, "kv_scale.bin" });
            defer t.allocator.free(path);
            const scale = try syncOpen(path, win.direct);
            defer _ = win.CloseHandle(scale);
            var page: win.Pages = .{};
            defer page.free();
            try page.ensure(4096);
            for (0..8) |p| {
                try syncRead(scale, p * 4096, page.bytes);
                for (0..128) |i| try t.expectEqualSlices(u8, records[(p * 128 + i) * width + 4096 ..][0..32], page.bytes[i * 32 ..][0..32]);
            }
        }
        var req: [1028]u32 = undefined;
        for (0..256) |i| {
            const id: u32 = @intCast(i * 4);
            req[i * 4 ..][0..4].* = .{ id + 2, id, id + 1, id + 1 };
        }
        req[1024..].* = .{ 1026, 1025, 1024, 1026 };
        var rng = std.Random.DefaultPrng.init(8192);
        rng.random().shuffle(u32, &req);
        const out = try t.allocator.alloc(u8, width * req.len);
        defer t.allocator.free(out);
        var ids: [req.len]u32 = undefined;
        var remap: [req.len]u32 = undefined;
        try t.expectEqual(771, try s.read(1, &req, out, &ids, &remap));
        try t.expectEqual(257, s.stats.coalesced_reads);
        try t.expectEqual(771 * b.width, s.stats.bytes_read);
        try t.expectEqual(64, b.peak);
        try t.expectEqual(0, b.pending);
        for (req, remap) |id, slot| {
            try t.expectEqual(id, ids[slot]);
            try t.expectEqualSlices(u8, records[id * width ..][0..width], out[slot * width ..][0..width]);
        }
        var consecutive: [1027]u32 = undefined;
        for (&consecutive, 0..) |*id, i| id.* = @intCast(i);
        try t.expectEqual(1027, try s.read(1, &consecutive, out, &ids, &remap));
        try t.expectEqual(258, s.stats.coalesced_reads);
        try t.expectEqualSlices(u8, records, out[0..records.len]);
    }
}

test "HKV IOCP rewind drains outstanding completions, fences slots and replaces stale data and scales" {
    if (!win.enabled) return error.SkipZigTest;
    const root = try t.environ.getAlloc(t.allocator, "TEMP");
    defer t.allocator.free(root);
    var s = try h.Store.init(t.allocator, t.io, root, 4128);
    defer s.deinit();
    const b = s.backend.?;
    const records = try makeRecords(4128, 512);
    defer t.allocator.free(records);
    try s.put(1, 0, records);
    var ids: [256]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(2 * i);
    var slots: [2]win.Slot = @splat(.{});
    defer {
        b.cancel();
        for (&slots) |*slot| slot.free();
    }
    const a = &slots[0];
    const other = &slots[1];
    try s.startRead(a, 1, &ids);
    try t.expectEqual(64, b.pending);
    try t.expectError(error.SlotBusy, a.reserve(1));
    try t.expectError(error.SlotBusy, s.startRead(a, 1, &ids));
    _ = try b.finish(a, 1);
    try a.uploading(1);
    try t.expectError(error.SlotBusy, s.startRead(a, 1, &ids));
    try s.startRead(other, 1, &ids);
    try t.expectEqual(64, b.pending);
    try t.expectError(error.SlotBusy, a.reserve(1));
    a.state = .idle; // Mock DMA completion. The host integration test checks real event ordering via stubs.
    try t.expectEqual(2, try s.truncate(127));
    try t.expectEqual(0, b.pending);
    try t.expectEqual(.idle, other.state);
    try t.expectError(error.StaleEpoch, b.finish(other, 2));
    try t.expectError(error.StaleEpoch, s.startRead(other, 1, &.{0}));
    try t.expectError(error.BadRange, s.startRead(other, 2, &.{127}));
    @memset(records[127 * 4128 .. 128 * 4128], 0xa3);
    try s.put(2, 127, records[127 * 4128 .. 128 * 4128]);
    var result: [2 * 4128]u8 = undefined;
    var map: [2]u32 = undefined;
    _ = try s.read(2, &.{ 126, 127 }, &result, &ids, &map);
    try t.expectEqualSlices(u8, records[126 * 4128 .. 128 * 4128], &result);
    try s.file.setLength(t.io, 127 * 4096);
    try t.expectError(error.ShortRead, s.read(2, &.{ 126, 127 }, &result, &ids, &map));
    try t.expectEqual(0, b.pending);
    try s.startRead(a, 2, &.{0});
    _ = try b.finish(a, 2);
    _ = try s.truncate(0);
    try t.expectError(error.StaleEpoch, b.record(a, 0, 0, result[0..4128]));
    a.state = .idle;
    try s.resetFile();
    try t.expectEqual(0, try length(b.data));
    try t.expectEqual(0, try length(b.scale.?));
    try t.expectEqual(0, b.scales.items.len);
}

fn clock() i64 {
    var ticks: i64 = undefined;
    if (QueryPerformanceCounter(&ticks) == 0) unreachable;
    return ticks;
}

fn rate(name: []const u8, count: usize, width: usize, ticks: i64) void {
    var freq: i64 = undefined;
    if (QueryPerformanceFrequency(&freq) == 0) unreachable;
    const seconds = @as(f64, @floatFromInt(ticks)) / @as(f64, @floatFromInt(freq));
    const iops = @as(f64, @floatFromInt(count)) / seconds;
    std.debug.print("{s} ops={d} bytes={d} seconds={d:.6} MB/s={d:.2} IOPS={d:.0}\n", .{
        name, count, count * width, seconds, iops * @as(f64, @floatFromInt(width)) / 1e6, iops,
    });
}

test "HKV IOCP sparse reads, cached legacy ReadFile vs direct QD1 and direct IOCP QD64" {
    if (!win.enabled) return error.SkipZigTest;
    const count = 8192;
    const width = 4128;
    const records = try makeRecords(width, count * 4);
    defer t.allocator.free(records);
    const root = try t.environ.getAlloc(t.allocator, "TEMP");
    defer t.allocator.free(root);
    var s = try h.Store.init(t.allocator, t.io, root, width);
    defer s.deinit();
    try s.put(1, 0, records);
    const b = s.backend.?;
    const path = try std.fs.path.join(t.allocator, &.{ s.dir, "reference.tmp" });
    defer t.allocator.free(path);
    const dir = std.Io.Dir.cwd();
    const old = try dir.createFile(t.io, path, .{ .exclusive = true });
    defer dir.deleteFile(t.io, path) catch @panic("cleanup failed");
    {
        defer old.close(t.io);
        try old.writePositionalAll(t.io, records, 0);
    }
    const cached = try syncOpen(path, 0);
    defer _ = win.CloseHandle(cached);
    const direct = try syncOpen(s.path, win.direct);
    defer _ = win.CloseHandle(direct);
    var ids: [count]u32 = undefined;
    var slot: win.Slot = .{};
    defer slot.free();
    try slot.reserve(count * width);
    var rng = std.Random.DefaultPrng.init(20261226);
    // Same ascending, nonadjacent IDs and destination footprint. The buffered write warms the old file.
    var elapsed = [_]i64{ 0, 0, 0 };
    for (0..4) |pass| {
        for (&ids, 0..) |*v, i| v.* = @intCast(i * 4 + rng.random().uintLessThan(u32, 3));
        const order = if (pass == 0 or pass == 3) [3]usize{ 0, 1, 2 } else [3]usize{ 2, 1, 0 };
        for (order) |mode| {
            const stride: usize = if (mode == 0) width else win.page;
            const start = clock();
            if (mode == 2) {
                try s.startRead(&slot, 1, &ids);
                const runs = try b.finish(&slot, 1);
                slot.state = .idle;
                try t.expectEqual(count, runs);
            } else {
                const f = if (mode == 0) cached else direct;
                for (ids, 0..) |id, i| try syncRead(f, id * stride, slot.disk.bytes[i * stride ..][0..stride]);
            }
            elapsed[mode] += clock() - start;
            for (ids, 0..) |id, i| try t.expectEqualSlices(u8, records[id * width ..][0..stride], slot.disk.bytes[i * stride ..][0..stride]);
        }
    }
    try t.expectEqual(64, b.peak);
    std.debug.print("\n", .{});
    rate("legacy ReadFile (warm, 4128)", count * 4, width, elapsed[0]);
    rate("direct ReadFile QD1", count * 4, win.page, elapsed[1]);
    rate("direct IOCP QD64", count * 4, win.page, elapsed[2]);
}

test "HKV IOCP 8192 token simulation, legacy greedy sub-batches vs shared full union, fill_rows=512" {
    if (!win.enabled) return error.SkipZigTest;
    const a = t.allocator;
    const fill = 512;
    const width = 4128;
    const root = try t.environ.getAlloc(t.allocator, "TEMP");
    defer t.allocator.free(root);
    var s = try h.Store.init(a, t.io, root, width);
    defer s.deinit();
    const rows = try a.alloc(h.select.Row, fill);
    defer a.free(rows);
    const map = try a.alloc(u32, 10241);
    defer a.free(map);
    const records = try makeRecords(width, 2048);
    defer a.free(records);
    try s.put(1, 0, records);
    const path = try std.fs.path.join(a, &.{ s.dir, "legacy.tmp" });
    defer a.free(path);
    const dir = std.Io.Dir.cwd();
    const old = try dir.createFile(t.io, path, .{ .exclusive = true });
    defer dir.deleteFile(t.io, path) catch @panic("cleanup failed");
    {
        defer old.close(t.io);
        try old.writePositionalAll(t.io, records, 0);
    }
    const file = try syncOpen(path, 0);
    defer _ = win.CloseHandle(file);
    const out = try a.alloc(u8, records.len);
    defer a.free(out);
    var all: [h.prefill_rows / 4]u32 = undefined;
    var ids: [2048]u32 = undefined;
    var remap: [2048]u32 = undefined;
    const layout: h.state.Layout = .{ .mode = .int8 };
    for ([_]usize{ 0, 32768 }) |prefix| {
        var before: usize = 0;
        var after: usize = 0;
        std.debug.print("\nsynthetic prefix={d} fill=512 chunk legacy-fetches legacy-B new-fetches new-B\n", .{prefix});
        for (0..16) |chunk| {
            const pos = prefix + chunk * fill;
            // Eight disjoint 256-block groups at saturation, rotating 512 winners by 24 IDs per query.
            for (rows, 0..) |*row, r| {
                const end = pos + r + 1;
                const visible = @min(end / 4, 2048);
                row.* = .{ .end = end };
                if (visible == 0) continue;
                const start = (r * 24) % visible;
                const picks = @min(visible, 512);
                const wrap = start + picks -| visible;
                for (0..wrap) |id| try row.add(id);
                for (start..@min(visible, start + picks)) |id| try row.add(id);
            }
            const hot_from = pos / 4 -| layout.hot / 4;
            var old_calls: usize = 0;
            var old_bytes: usize = 0;
            var r: usize = 0;
            while (r < fill) {
                const plan = try h.unionRows(rows[r..], pos, fill, 2052, map, all[0 .. layout.recallRows() / 4]);
                r += plan.n;
                const blocks = plan.blocks;
                var i: usize = 0;
                while (i < blocks.len and blocks[i] < hot_from) {
                    var j = i + 1;
                    while (j < blocks.len and blocks[j] < hot_from and blocks[j] == blocks[j - 1] + 1) j += 1;
                    const n = (j - i) * width;
                    const off = blocks[i] * width;
                    try syncRead(file, off, out[0..n]);
                    try t.expectEqualSlices(u8, records[off..][0..n], out[0..n]);
                    old_bytes += n;
                    i = j;
                }
                if (i != 0) old_calls += 1;
            }
            const plan = try h.unionRows(rows, pos, fill, 2052, map, &all);
            try t.expectEqual(fill, plan.n);
            var cold: usize = 0;
            while (cold < plan.blocks.len and plan.blocks[cold] < hot_from) cold += 1;
            const prior = s.stats;
            if (cold != 0) {
                try t.expectEqual(cold, try s.read(1, plan.blocks[0..cold], out, &ids, &remap));
                for (ids[0..cold], 0..) |id, i| try t.expectEqualSlices(u8, records[id * width ..][0..width], out[i * width ..][0..width]);
            }
            const new_bytes = s.stats.bytes_read - prior.bytes_read;
            const new_calls = s.stats.fetch_calls - prior.fetch_calls;
            try t.expectEqual(cold * 4096, new_bytes);
            try t.expectEqual(@as(u64, @intFromBool(cold > 0)), new_calls);
            before += old_bytes;
            after += new_bytes;
            std.debug.print("{d} {d} {d} {d} {d}\n", .{ chunk, old_calls, old_bytes, new_calls, new_bytes });
        }
        try t.expect(before > after);
        std.debug.print("prefix={d} total old={d} new={d} ratio={d:.3}\n", .{
            prefix, before, after, @as(f64, @floatFromInt(before)) / @as(f64, @floatFromInt(after)),
        });
    }
}

// Called by test-hkv-host with the real family types and a CPU-only HIP dispatch table.
pub fn pipeline(comptime hip: type, comptime dev: type, comptime packing: type, r: *hip.Runtime) !void {
    const Fake = struct {
        const Copy = struct { dst: [*]u8, src: [*]const u8, len: usize };
        const Event = struct { copies: [4]Copy = undefined, busy: bool = false };
        var events: [2]Event = @splat(.{});
        var copies: [4]Copy = undefined;
        var queued: usize = 0;
        var created: usize = 0;
        var pinned: usize = 0;
        var fail_record: bool = false;
        var drains: usize = 0;

        fn register(ptr: ?*anyopaque, n: usize, _: c_uint) callconv(.c) c_int {
            if (@intFromPtr(ptr) % 4096 != 0 or n % 4096 != 0) return 1;
            pinned += 1;
            return 0;
        }
        fn unregister(_: ?*anyopaque) callconv(.c) c_int {
            if (queued != 0 or events[0].busy or events[1].busy) return 1;
            pinned -= 1;
            return 0;
        }
        fn create(out: *hip.abi.Event, _: c_uint) callconv(.c) c_int {
            out.* = @ptrCast(&events[created]);
            created += 1;
            return 0;
        }
        fn destroy(_: hip.abi.Event) callconv(.c) c_int {
            created -= 1;
            return 0;
        }
        fn upload(dst: hip.abi.DevicePtr, src: [*]const u8, n: usize, _: hip.abi.Stream) callconv(.c) c_int {
            copies[queued] = .{ .dst = @ptrCast(dst.?), .src = src, .len = n };
            queued += 1;
            return 0;
        }
        fn record(ptr: hip.abi.Event, _: hip.abi.Stream) callconv(.c) c_int {
            const ev: *Event = @ptrCast(@alignCast(ptr.?));
            if (fail_record or ev.busy or queued != 4) return 1;
            ev.* = .{ .busy = true, .copies = copies };
            queued = 0;
            return 0;
        }
        fn wait(ptr: hip.abi.Event) callconv(.c) c_int {
            const ev: *Event = @ptrCast(@alignCast(ptr.?));
            if (!ev.busy) return 1;
            for (ev.copies) |c| @memcpy(c.dst[0..c.len], c.src[0..c.len]);
            ev.busy = false;
            return 0;
        }
        fn drain(_: hip.abi.Stream) callconv(.c) c_int {
            for (copies[0..queued]) |c| @memcpy(c.dst[0..c.len], c.src[0..c.len]);
            queued = 0;
            drains += 1;
            return 0;
        }
    };
    r.api.hipHostRegister = Fake.register;
    r.api.hipHostUnregister = Fake.unregister;
    r.api.hipMemcpyHtoDAsync = Fake.upload;
    r.api.hipEventCreateWithFlags = Fake.create;
    r.api.hipEventRecord = Fake.record;
    r.api.hipEventSynchronize = Fake.wait;
    r.api.hipEventDestroy = Fake.destroy;
    r.api.hipStreamSynchronize = Fake.drain;
    const stream: hip.Stream = .{ .r = r, .handle = @ptrFromInt(1) };
    const a = t.allocator;
    const pos = 16384;
    const n = 1024;
    const rows = try a.alloc(h.select.Row, n);
    defer a.free(rows);
    const ids = try a.alloc(i32, n * 2052);
    defer a.free(ids);
    const scratch = try a.alloc(u16, h.prefill_rows * 1024);
    defer a.free(scratch);
    const base = @intFromPtr(scratch.ptr);
    const data = try a.alloc([4128]u8, pos / 4);
    defer a.free(data);
    for (data, 0..) |*record, b| {
        for (0..4) |p| @memset(record[p * 1024 ..][0..1024], @intCast(1 + b % 97 + p));
        for (0..16) |i| std.mem.writeInt(u16, record[4096 + i * 2 ..][0..2], 0x3c00, .little);
    }
    var policy: hip.Policy = .{};
    try policy.apply("hkv=int8,hkv_dir=.,prefill_step=1024");
    {
        const s = try dev.Session.init(a, t.io, policy, &.{false}, 0, pos + n + 64, pos + n);
        defer s.deinit();
        try s.reset();
        const layer = s.get(0).?;
        try layer.cold.put(1, 0, std.mem.sliceAsBytes(data));
        layer.committed_len = pos;
        layer.hot_from = pos / 4;
        try layer.begin(pos, n);
        @memset(layer.staged, @splat(@splat(@splat(0xabcd))));
        for (rows, 0..) |*row, i| {
            row.* = .{ .end = pos + i + 1 };
            for (0..512) |k| try row.add((i % 4 * 512 + k) * 2);
        }
        const result = try packing.placeAt(s, layer, stream, rows, ids, 2052, base, h.prefill_rows);
        try t.expectEqual(n, result.n);
        try t.expectEqual(1, layer.cold.stats.fetch_calls);
        try t.expectEqual(2048, layer.cold.stats.unique_blocks_read);
        try t.expectEqual(2, Fake.pinned);
        try t.expectEqual(3, s.buffer_overlaps);
        var line: [1536]u8 = undefined;
        const stats = s.statsLine("request", &line);
        for ([_][]const u8{ "io_mode=overlapped_nobuf", "physical_sector_bytes=", "iocp_peak=64", "iocp_batches=", "buffer_waits=4", "buffer_overlaps=3" }) |field|
            try t.expect(std.mem.indexOf(u8, stats, field) != null);
        for (rows, 0..) |*row, i| {
            for (row.blocks[0..512], 0..) |b, j| {
                const local: usize = @intCast(ids[i * 2052 + j * 4]);
                if (local != b * 2) return error.BadSlot;
                if (i >= 4) continue;
                for (0..4) |p| {
                    const value: *const u16 = @ptrFromInt(h.state.plane(base, result.stride, p, local));
                    try t.expectEqual(h.bf16(@floatFromInt(1 + b % 97 + p)), value.*);
                }
            }
            for (0..row.end % 4) |k| {
                const local: usize = @intCast(ids[i * 2052 + 2048 + k]);
                try t.expectEqual(0xabcd, scratch[local * 256]);
            }
        }
        Fake.fail_record = true;
        try t.expectError(error.HipFailed, packing.placeAt(s, layer, stream, rows, ids, 2052, base, h.prefill_rows));
        try t.expectEqual(1, Fake.drains);
        try t.expectEqual(0, layer.cold.backend.?.pending);
        for (&s.transfers) |*transfer| try t.expectEqual(.idle, transfer.slot.state);
        try s.reset();
        try t.expectEqual(0, s.buffer_overlaps);
        try t.expectEqual(0, layer.cold.backend.?.read_batches);
    }
    try t.expectEqual(0, Fake.pinned);
    try t.expectEqual(0, Fake.created);
}

test "HKV IOCP unaligned 1024-row full group union fits, oversized exact selection splits without dropping IDs" {
    const pos = 32770;
    const fill = 1024;
    const a = t.allocator;
    const rows = try a.alloc(h.select.Row, fill);
    defer a.free(rows);
    const map = try a.alloc(u32, (pos + fill) / 4 + 1);
    defer a.free(map);
    var all: [h.prefill_rows / 4]u32 = undefined;
    var group: h.select.Batch = .{ .offset = pos, .rows = fill, .kind = .prefill };
    var scores: [(pos + fill) / 4]f32 = undefined;
    for (0..8) |g| {
        @memset(&scores, 0);
        @memset(scores[g * 256 ..][0..256], 1);
        try group.group(&scores);
    }
    try group.finishGroups();
    try t.expectEqual(2368, group.n);
    for (rows, 0..) |*row, r| {
        row.* = .{ .end = pos + r + 1 };
        const visible = group.visible(row.end).?;
        const start = if (r == fill - 1) visible.len - 512 else (r % 4) * 512;
        for (visible[start..][0..512]) |id| try row.add(id);
    }
    const plan = try h.unionRows(rows, pos, fill, 2052, map, &all);
    try t.expectEqual(fill, plan.n);
    try t.expectEqualSlices(u32, group.candidates[0..group.n], plan.blocks);
    try t.expectEqual(770, plan.tails);
    try t.expect(plan.blocks.len * 4 + plan.tails > 2304 * 4);
    for (rows[0..6], 0..) |*row, i| {
        row.n = 0;
        for (0..512) |id| try row.add(i * 512 + id);
    }
    const head = try h.unionRows(rows[0..6], pos, fill, 2052, map, &all);
    try t.expectEqual(5, head.n);
    for (head.blocks, 0..) |id, i| try t.expectEqual(i, id);
    const tail = try h.unionRows(rows[head.n..6], pos, fill, 2052, map, &all);
    try t.expectEqual(1, tail.n);
    try t.expectEqualSlices(u32, rows[5].blocks[0..512], tail.blocks);
}

test "HKV IOCP QD64 cancellation stress across 64 epochs and close with outstanding reads" {
    if (!win.enabled) return error.SkipZigTest;
    const records = try makeRecords(8192, 256);
    defer t.allocator.free(records);
    var slot: win.Slot = .{};
    defer slot.free();
    {
        const root = try t.environ.getAlloc(t.allocator, "TEMP");
        defer t.allocator.free(root);
        var s = try h.Store.init(t.allocator, t.io, root, 8192);
        defer s.deinit();
        try s.put(1, 0, records);
        var ids: [128]u32 = undefined;
        for (&ids, 0..) |*id, i| id.* = @intCast(i * 2);
        for (1..65) |epoch| {
            try s.startRead(&slot, epoch, &ids);
            try t.expectEqual(win.depth, s.backend.?.pending);
            try t.expectEqual(epoch + 1, try s.truncate(256));
            try t.expectEqual(.idle, slot.state);
            try t.expectEqual(0, s.backend.?.pending);
            try t.expectError(error.StaleEpoch, s.backend.?.finish(&slot, epoch));
        }
        try s.startRead(&slot, 65, &ids);
    }
    try t.expectEqual(.idle, slot.state);
}
