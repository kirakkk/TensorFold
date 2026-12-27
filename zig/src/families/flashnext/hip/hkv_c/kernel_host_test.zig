//! Exercise the real HKV scheduler through inert HIP entry points. No runtime loading.
const std = @import("std");
const t = std.testing;
const hip = @import("hip");
const h = @import("../hkv_bridge.zig");
const st = h.state;
const Session = @import("../hkv_session.zig").Session;
const gpu = @import("../hkv_gpu_bridge.zig");
const model = @import("../model.zig");

const Trace = struct {
    var calls: usize = 0;
    var syncs: usize = 0;
    var uploads: usize = 0;
    var downloads: usize = 0;
    var bytes: usize = 0;
    var sizes: [64]usize = undefined;
    var heights: [64]u32 = undefined;

    fn init(r: *hip.Runtime) void {
        calls = 0;
        syncs = 0;
        uploads = 0;
        downloads = 0;
        bytes = 0;
        r.api.hipModuleLaunchKernel = launch;
        r.api.hipStreamSynchronize = sync;
        r.api.hipMemcpyDtoHAsync = down;
        r.api.hipMemcpyHtoDAsync = up;
        r.api.hipMemcpyHtoD = upSync;
    }

    fn launch(_: hip.abi.Function, nx: u32, ny: u32, _: u32, _: u32, _: u32, _: u32, _: u32, _: hip.abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) c_int {
        sizes[calls] = nx;
        heights[calls] = ny;
        calls += 1;
        return 0;
    }
    fn sync(_: hip.abi.Stream) callconv(.c) c_int {
        syncs += 1;
        return 0;
    }
    fn down(out: [*]u8, _: hip.abi.DevicePtr, n: usize, _: hip.abi.Stream) callconv(.c) c_int {
        if (n == 2048) {
            for (0..512) |i| std.mem.writeInt(u32, out[i * 4 ..][0..4], @intCast(i), .little);
        } else @memset(out[0..n], @intCast(downloads + 1));
        downloads += 1;
        bytes += n;
        return 0;
    }
    fn up(_: hip.abi.DevicePtr, _: [*]const u8, _: usize, _: hip.abi.Stream) callconv(.c) c_int {
        uploads += 1;
        return 0;
    }
    fn upSync(_: hip.abi.DevicePtr, _: [*]const u8, _: usize) callconv(.c) c_int {
        uploads += 1;
        return 0;
    }
};

fn stub(r: *hip.Runtime, pin: []u8) gpu.Device {
    Trace.init(r);
    return .{
        .module = .{ .r = r, .handle = null },
        .stream = .{ .r = r, .handle = null },
        .pin = .{ .r = r, .bytes = pin },
        .kernels = @splat(.{ .r = r, .handle = @ptrFromInt(64) }),
    };
}

fn session(layers: []st.Layer) Session {
    return .{ .layers = layers, .gpa = t.allocator, .io = t.io, .trace_path = .{}, .logical = 8192, .sparse = layers.len };
}

pub fn resident(comptime Frame: type) !void {
    var r: hip.Runtime = undefined;
    var ids: [2048]u8 align(4) = undefined;
    var x = stub(&r, &ids);
    var launch: hip.Launcher = undefined;
    launch.r = &r;
    launch.fuse = false;
    launch.fnx.sparse_lanes[1][1] = x.kernels[0];
    launch.fnx.sparse_merge = x.kernels[0];
    var arena = hip.Arena.counting();
    var d: model.Dims = undefined;
    d.heads = 16;
    const layout: st.Layout = .{ .mode = .int8, .cap = 8192, .index_width = 132 };
    var layers = [_]st.Layer{try st.Layer.initFor(t.allocator, t.io, ".", layout, 3, 1 << 32, true)};
    const l = &layers[0];
    defer l.deinit();
    var s = session(&layers);
    const f: Frame = .{
        .o = .{ .l = &launch, .stream = null, .arena = &arena, .bf16 = true },
        .d = d,
        .s = &s,
        .l = l,
        .x = &x,
        .q = 256,
        .att = 512,
        .po = 768,
        .pm = 1024,
    };
    for (0..2) |bank| for (1..9) |n| {
        l.committed_len = 4111;
        l.hot_from = 899;
        l.bank = bank;
        l.work = .{ .epoch = l.epoch, .end = 4111, .count = 512, .refresh = 4097 };
        l.resident = 512;
        try l.beginCall(if (n == 1) .user_append else .spec_verify, 4111, n);
        var p = gpu.Params.layer(l);
        p.pitch = 4228;
        p.ids = 2048;
        p.counts = 2304;
        p.listed = 2560;
        Trace.init(&r);
        try x.run(.stage_kv_idx, p, n, 1);
        try f.decode(p);
        try t.expectEqualSlices(usize, &.{ n, 4 * ((n + 15) / 4) + n + 3, n, 2, 16 }, Trace.sizes[0..Trace.calls]);
        try t.expectEqual(0, Trace.uploads + Trace.downloads + Trace.syncs);
        l.publishDevice(0);
        try t.expectEqual(bank, l.bank);
        try t.expectEqual(4111, l.work.end);
    };
    try t.expectEqual(16, x.nonrefresh);
    try t.expectEqual(0, x.nonrefresh_syncs);

    // Full and partial 1M prefill launches reuse one 64-row parts buffer on the same stream.
    l.layout.cap = 1048640;
    for ([_]usize{ 1, 64, 65, 895, 1024 }) |n| {
        var p = gpu.Params.layer(l);
        p.length = @intCast(n);
        p.pitch = 2052;
        p.stride = 10504;
        p.slot = 1 << 32;
        p.ids = 2048;
        p.counts = 2304;
        p.listed = 2560;
        Trace.init(&r);
        try t.expectError(error.BadHkvGrid, x.run(.score_blocks, p, 1024, 65536));
        try f.attention(p);
        try t.expectEqual(2 * ((n + 63) / 64), Trace.calls);
        for (Trace.heights[0..Trace.calls], 0..) |rows, i| try t.expectEqual(@min(64, n - 64 * (i / 2)), rows);
        try t.expectEqual(0, Trace.uploads + Trace.downloads + Trace.syncs);
    }
    l.layout.cap = layout.cap;

    // On two refreshes, accepting just one row must retain the first workset for device-only retry.
    l.bank = 0;
    l.resident = 0;
    l.work = .{};
    l.committed_len = 2078;
    l.hot_from = 0;
    l.layout.hot = 4096;
    for ([_]usize{ 8, 1 }) |n| {
        try l.beginCall(.spec_verify, l.committed_len, n);
        var p = gpu.Params.layer(l);
        p.pitch = 4228;
        p.ids = 2048;
        p.counts = 2304;
        p.listed = 2560;
        Trace.init(&r);
        try f.decode(p);
        try t.expectEqual(@as(usize, if (n == 8) 2 else 0), Trace.syncs);
        try t.expectEqual(Trace.syncs, Trace.downloads);
        try t.expectEqual(0, Trace.uploads);
        l.publishDevice(1);
        try t.expectEqual(1, l.bank);
        try t.expectEqual(512, l.resident);
        try t.expectEqual(2079, l.work.refresh);
    }
}

pub fn archive() !void {
    for ([_]st.Mode{ .int8, .bf16 }) |mode| {
        const layout: st.Layout = .{ .mode = mode, .cap = 8192, .index_width = if (mode == .int8) 132 else 256 };
        var layers: [10]st.Layer = undefined;
        var made: usize = 0;
        defer for (layers[0..made]) |*l| l.deinit();
        for (&layers, 0..) |*l, i| {
            l.* = try st.Layer.initFor(t.allocator, t.io, ".", layout, i, (i + 1) << 32, true);
            made += 1;
            try l.beginCall(.spec_verify, 0, 8);
        }
        var r: hip.Runtime = undefined;
        const pin = try t.allocator.alloc(u8, 20 * 8192);
        defer t.allocator.free(pin);
        var s = session(&layers);
        s.gpu = stub(&r, pin);
        const stream = s.gpu.?.stream;
        try t.expectError(error.BadKeep, s.keep(stream, 9, 9));
        try s.keep(stream, 3, 3);
        try t.expectEqual(0, Trace.calls + Trace.uploads + Trace.downloads + Trace.syncs);
        for (&layers) |*l| try l.beginCall(.spec_verify, 3, 8);
        try s.keep(stream, 9, 6);
        try t.expectEqual(10, Trace.downloads);
        try t.expectEqual(1, Trace.syncs);
        try t.expectEqual(20, Trace.calls);
        try t.expectEqual(20 * layers[0].cold.width, Trace.bytes);
        for (&layers, 0..) |*l, i| {
            try t.expectEqual(2, l.cold.stats.archived_blocks);
            try t.expectEqual(0, l.raw_file.stats.archived_blocks);
            try t.expectEqual(9, l.committed_len);
            var check: [8192]u8 = undefined;
            var ids: [1]u32 = undefined;
            var remap: [1]u32 = undefined;
            _ = try l.cold.read(l.epoch, &.{1}, &check, &ids, &remap);
            try t.expectEqual(i + 1, check[0]);
            try t.expectEqual(i + 1, check[l.cold.width - 1]);
        }
    }
}
