//! Freeze real hipModuleLaunchKernel arguments, including both attention nodes. No HIP runtime is opened.
const std = @import("std");
const t = std.testing;
const hip = @import("hip");
const h = @import("hkv_bridge.zig");
const gpu = @import("hkv_gpu_bridge.zig");
const key = @import("graph_key.zig");
const Session = @import("hkv_session.zig").Session;
const model = @import("model.zig");
const Params = gpu.Params;

test "HKV independent graph policies and invalid combinations" {
    var notes: hip.Policy.Notes = .{};
    const eager = try hip.Policy.resolve("hkv=int8,graphs=on", .none, &notes);
    try t.expect(eager.hkv.graphs == .off and !eager.graphsOn());
    const draft = try hip.Policy.resolve("hkv=bf16,hkv_graphs=drafter", .none, &notes);
    try t.expect(draft.hkv.graphs == .drafter and !draft.graphsOn());
    const both = try hip.Policy.resolve("graphs=off,hkv=int8,hkv_graphs=nonrefresh", .none, &notes);
    try t.expect(both.hkv.graphs == .nonrefresh and !both.graphsOn());
    const off = try hip.Policy.resolve("hkv=int8,hkv_graphs=nonrefresh", .{ .vars = &.{.{ "TF_HKV_GRAPHS", "off" }} }, &notes);
    try t.expect(off.hkv.graphs == .off);
    for ([_][]const u8{ "hkv=bf16,hkv_graphs=nonrefresh", "hkv_graphs=drafter", "hkv=int8,hkv_graphs=on" }) |bad|
        try t.expectError(error.BadValue, hip.Policy.resolve(bad, .none, &notes));
}

const Node = struct {
    func: usize,
    dim: [7]u32,
    data: [@sizeOf(Params)]u8 align(8),

    fn params(n: *const Node) Params {
        return std.mem.bytesToValue(Params, &n.data);
    }
};

const Trace = struct {
    var nodes: [6]Node = undefined;
    var calls: usize = 0;

    fn upload(dst: hip.abi.DevicePtr, src: [*]const u8, bytes: usize, _: hip.abi.Stream) callconv(.c) c_int {
        @memcpy(@as([*]u8, @ptrCast(dst.?))[0..bytes], src[0..bytes]);
        return 0;
    }

    fn launch(func: hip.abi.Function, x: u32, y: u32, z: u32, bx: u32, by: u32, bz: u32, shared: u32, _: hip.abi.Stream, args: ?[*]?*anyopaque, extra: ?[*]?*anyopaque) callconv(.c) c_int {
        std.debug.assert(extra == null);
        const node = &nodes[calls];
        calls += 1;
        @memset(std.mem.asBytes(node), 0);
        node.func = @intFromPtr(func);
        node.dim = .{ x, y, z, bx, by, bz, shared };
        // IDs 100 and 101 are the real sparse_lanes and sparse_merge launchers below.
        const sizes: []const usize = switch (node.func) {
            100 => &.{ 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 8, 4, 4 },
            101 => &.{ 8, 8, 8, 4, 4, 4 },
            else => &.{@sizeOf(Params)},
        };
        for (sizes, 0..) |len, i| {
            const bytes: [*]const u8 = @ptrCast(args.?[i].?);
            @memcpy(node.data[8 * i ..][0..len], bytes[0..len]);
        }
        return 0;
    }
};

fn session(layers: []h.state.Layer, runtime: *hip.Runtime) Session {
    runtime.api.hipModuleLaunchKernel = Trace.launch;
    var s: Session = .{
        .graphs = .nonrefresh,
        .layers = layers,
        .gpa = t.allocator,
        .io = t.io,
        .trace_path = .{},
        .logical = 8192,
        .sparse = layers.len,
        .gpu = .{ .module = .{ .r = runtime, .handle = null }, .stream = .{ .r = runtime, .handle = null }, .pin = undefined, .kernels = undefined },
    };
    for (&s.gpu.?.kernels, 1..) |*k, i| k.* = .{ .r = runtime, .handle = @ptrFromInt(i) };
    return s;
}

fn prepare(l: *h.state.Layer, pos: usize, bank: usize, refresh: usize) void {
    l.committed_len = pos;
    l.hot_from = pos / 4 -| l.layout.hot / 4;
    l.bank = bank;
    l.resident = 512;
    l.work = .{ .epoch = l.epoch, .end = pos, .refresh = refresh, .count = 512 };
    // Change the actual workset contents when reusing the same bank after a later refresh.
    for (l.work.blocks[0..512], 0..) |*v, i| v.* = @intCast(i + (refresh - 2049) / 8);
}

const rows_cap = 8;
const pitch = 4228;
const View = struct {
    stage: [3]h.Block,
    hot: [128]h.Block,
    ids: [rows_cap][pitch]u32,
    reads: [rows_cap][pitch]u32,
    counts: [rows_cap]u32,
    pooled_at: [2]u32,

    fn run(v: *View, graph: *const [6]Node, l: *const h.state.Layer, n: usize) !void {
        @memset(std.mem.asBytes(v), 0);
        const a = graph[0].params();
        const p = graph[2].params();
        const z = graph[3].params();
        const pos = if (a.dev_pos == 0) a.pos else @as(*const u32, @ptrFromInt(a.dev_pos)).*;
        const ranked = if (p.dev_pos == 0) p.ranked else @as([*]const u32, @ptrFromInt(p.dev_pos))[n];
        const end = pos + n;
        const done = (pos % 4 + n) / 4;
        try t.expectEqual(n, graph[0].dim[0]);
        try t.expectEqual(n, z.length);
        try t.expectEqual(pitch, z.pitch);
        try t.expectEqual(512, p.skip);
        try t.expectEqual(p.skip, p.count);
        try t.expectEqual(p.slot, z.slot);
        try t.expectEqual(l.layout.offsets(l.base).slot + l.bank * 4608 * 2048, p.slot);
        try t.expectEqual(@as(u32, if (l.bank == 0) 4608 else 2560), p.stride);
        try t.expectEqual(100, graph[4].func);
        try t.expectEqual(101, graph[5].func);
        const args = std.mem.bytesAsSlice(u64, &graph[4].data);
        try t.expectEqual(p.slot, args[1]);
        try t.expectEqual(h.state.plane(p.slot, p.stride, 2, 0), args[2]);
        try t.expectEqual(z.ids, args[3]);
        try t.expectEqual(z.pitch, args[4]);
        try t.expectEqual(z.counts, args[5]);
        try t.expectEqual(z.listed, args[6]);
        try t.expectEqual(p.stride, args[12]);
        const full_end = (p.count + end / 4 - ranked) * 4;
        try t.expect(graph[2].dim[0] >= full_end - 4 * p.skip + pos % 4 + n);
        if (a.dev_pos != 0) {
            try t.expectEqual(@as(usize, 0), a.pos + p.pos + p.ranked + z.pos + z.ranked + p.used + z.used);
            try t.expectEqual(a.dev_pos, p.dev_pos);
            try t.expectEqual(p.dev_pos, z.dev_pos);
            try t.expectEqual(a.dev_pos, graph[1].params().dev_pos);
            try t.expect(graph[1].dim[0] >= done);
        }
        for (0..done) |b| v.pooled_at[b] = @intCast(4 * (pos / 4 + b));
        // Stage four full BF16 planes. The old partial block is already at the front.
        for (0..pos % 4 + n) |r| for (0..4) |plane| {
            const row = &v.stage[r / 4][plane][r % 4];
            for (row, 0..) |*x, i| x.* = h.bf16(@floatFromInt(((pos / 4 * 4 + r) * 31 + plane * 17 + i) % 127));
        };
        var slots: [2304]u32 = undefined;
        for (0..p.count) |i| for (0..4) |j| {
            slots[4 * i + j] = @intCast(4 * l.work.blocks[i] + j);
        };
        var ring: [512]u32 = undefined;
        const stop_ring = l.committed_len / 4 * 4;
        for (stop_ring - ring.len..stop_ring) |abs| ring[abs % ring.len] = @intCast(abs);
        for (4 * p.skip..full_end) |i| {
            const abs = 4 * ranked + i - 4 * p.count;
            slots[i] = if (abs < 4 * (pos / 4)) ring[abs % p.hot_rows] else @intCast(abs);
        }
        for (0..pos % 4 + n) |j| slots[full_end + j] = @intCast(pos / 4 * 4 + j);
        for (0..n) |r| {
            const stop = pos + r + 1;
            const full = z.count + stop / 4 - ranked;
            const tail = full_end + 4 * (stop / 4 - pos / 4) - z.used;
            v.counts[r] = @intCast(full * 4 + stop % 4);
            const row = try h.select.Row.reuse(&l.work, l.committed_len + r + 1);
            try t.expectEqual(row.count(), v.counts[r]);
            for (0..v.counts[r]) |i| {
                const id = if (i < full * 4) i else tail + i - full * 4;
                v.ids[r][i] = @intCast(id);
                v.reads[r][i] = slots[id];
                const absolute = if (i < row.n * 4) 4 * row.blocks[i / 4] + i % 4 else row.end / 4 * 4 + i % 4;
                try t.expectEqual(absolute, v.reads[r][i]);
            }
        }
    }

    fn keep(v: *View, pos: usize, accepted: usize) !void {
        const completed = (pos % 4 + accepted) / 4;
        for (0..completed) |b| {
            var record: [4128]u8 = undefined;
            try h.pack(&v.stage[b], &record);
            try h.unpack(&record, &v.hot[(pos / 4 + b) % v.hot.len]);
        }
        if (completed > 0) for (0..4) |plane| {
            for (0..(pos + accepted) % 4) |j| v.stage[0][plane][j] = v.stage[completed][plane][j];
        };
    }
};

pub fn frozen(comptime Frame: type) !void {
    var runtime: hip.Runtime = undefined;
    var launcher: hip.Launcher = undefined;
    launcher.r = &runtime;
    launcher.fuse = false;
    launcher.fnx.sparse_lanes[1][1] = .{ .r = &runtime, .handle = @ptrFromInt(100) };
    launcher.fnx.sparse_merge = .{ .r = &runtime, .handle = @ptrFromInt(101) };
    var arena = hip.Arena.counting();
    var dims: model.Dims = undefined;
    dims.heads = 16;
    dims.theta = 10000;
    dims.eps = 0.000001;
    dims.rotary = 64;
    const layout: h.state.Layout = .{ .mode = .int8, .cap = 8192, .index_width = 132, .interval = 64 };
    var layers = [_]h.state.Layer{try .initFor(t.allocator, t.io, ".", layout, 3, 1 << 32, true)};
    const l = &layers[0];
    defer l.deinit();
    var s = session(&layers, &runtime);
    const x = &s.gpu.?;
    const f: Frame = .{
        .o = .{ .l = &launcher, .stream = null, .arena = &arena, .bf16 = true },
        .d = dims,
        .s = &s,
        .l = l,
        .x = x,
        .q = 256,
        .att = 512,
        .po = 768,
        .pm = 1024,
    };
    const replay = try t.allocator.create(View);
    defer t.allocator.destroy(replay);
    const eager = try t.allocator.create(View);
    defer t.allocator.destroy(eager);
    // Drive the real pinned forward.stage/send path, with host memory standing in for the device arena.
    const fw = @import("forward.zig");
    var cache: @import("cache.zig").Caches = undefined;
    cache.hkv = &s;
    cache.history = .{ 1, 2 };
    var m: model.Model = undefined;
    m.dims = dims;
    m.dims.ple_dim = 16;
    m.dims.streams = 4;
    m.dims.index_ratio = 4;
    m.dims.vocab = 10000;
    m.taps = .{};
    var tables: @import("tables.zig").Tables = undefined;
    tables.rows = std.mem.zeroes(@TypeOf(tables.rows));
    tables.rows.dims = 1;
    tables.rows.raw = true;
    tables.hasher = std.mem.zeroes(@TypeOf(tables.hasher));
    var pin: @import("ple_pin.zig").Pin = undefined;
    var staged: [4096]u8 align(16) = undefined;
    var device: [4096]u8 align(16) = undefined;
    var host: fw.Host = .{ .gpa = t.allocator, .d = &runtime, .staging = .{ .r = &runtime, .bytes = &staged }, .tables = &tables, .ple_pin = &pin };
    runtime.api.hipMemcpyHtoDAsync = Trace.upload;
    arena.base = @intFromPtr(&device);
    arena.len = device.len;
    for (0..2) |bank| for (1..9) |n| {
        var snapshot: [6]Node = undefined;
        var stale: [6]Node = undefined;
        for ([_]usize{ 2080, 2081, 2084, 2087, 2210 }, 0..) |pos, step| {
            const refresh: usize = if (pos < 2112) 2049 else 2177;
            prepare(l, pos, bank, refresh);
            try t.expect(key.resident(&s, pos, n));
            host.used = 0;
            arena.reset();
            const tokens: [8]u32 = @splat(@intCast(pos));
            const segment = [_]fw.Seg{.{ .c = &cache, .pos = pos, .tokens = tokens[0..n], .hkv_call = .spec_verify }};
            const input = try fw.send(f.o, &host, try fw.stage(&m, &host, &segment, true));
            const meta: [*]const u32 = @ptrFromInt(input.pos);
            for (0..n) |r| try t.expectEqual(pos + r, meta[r]);
            try t.expectEqual((refresh - 1) / 4, meta[n]);
            try t.expectEqual(pos, @as(*const u32, @ptrFromInt(input.ids)).*);
            var p = Params.layer(l);
            p.pitch = pitch;
            p.ids = 2048;
            p.counts = 2304;
            p.listed = 2560;
            p.keys = 4096;
            p.values = 8192;
            p.idx = 16384;
            p.pooled = 32768;
            Trace.calls = 0;
            try f.record(p, input.pos, 65536, n);
            try t.expectEqual(6, Trace.calls);
            if (step == 0) snapshot = Trace.nodes;
            // Any by-value dependency, pointer displacement, or grid change is a failure.
            try t.expectEqualSlices(u8, std.mem.asBytes(&snapshot), std.mem.asBytes(&Trace.nodes));
            try replay.run(&snapshot, l, n);
            try key.submitted(&s, pos, n, if (step == 0) .capture else .replay);
            try t.expectEqual(pos + n, l.pending.end);
            try t.expectEqual(n, l.staged_len);
            l.publishDevice(0);
            try t.expectEqual(pos, l.work.end);
            try l.beginCall(.spec_verify, pos, n);
            p.rows = @intCast(n);
            Trace.calls = 0;
            try x.run(.stage_kv_idx, p, n, 1);
            if (l.complete() > 0) try x.run(.pack_index, p, l.complete(), 1) else Trace.calls += 1;
            try f.decode(p);
            try t.expectEqual(6, Trace.calls);
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(snapshot[4..]), std.mem.sliceAsBytes(Trace.nodes[4..]));
            try eager.run(&Trace.nodes, l, n);
            if (step == 0) stale = Trace.nodes;
            if (pos == 2087 and (n == 1 or n == 6)) {
                // Negative control: capture the eager descriptor by value at 2080 and ignore the new position.
                var old = l.*;
                old.committed_len = 2080;
                try replay.run(&stale, &old, n);
                try t.expect(!std.mem.eql(u8, std.mem.asBytes(&replay.ids), std.mem.asBytes(&eager.ids)));
                try t.expect(!std.mem.eql(u8, std.mem.asBytes(&replay.reads), std.mem.asBytes(&eager.reads)));
                try replay.keep(2080, n);
                try eager.keep(pos, n);
                try t.expect(!std.mem.eql(u8, std.mem.asBytes(&replay.hot), std.mem.asBytes(&eager.hot)));
                try eager.run(&Trace.nodes, l, n);
                try replay.run(&snapshot, l, n);
            }
            try t.expect(std.mem.eql(u8, std.mem.asBytes(eager), std.mem.asBytes(replay)));
            for (0..n + 1) |accepted| {
                try eager.keep(pos, accepted);
                try replay.keep(meta[0], accepted);
                try t.expect(std.mem.eql(u8, std.mem.asBytes(eager), std.mem.asBytes(replay)));
                if (accepted != n) {
                    try eager.run(&Trace.nodes, l, n);
                    try replay.run(&snapshot, l, n);
                }
            }
            l.publishDevice(n);
            try t.expectEqual(pos + n, l.committed_len);
            try t.expectEqual(bank, l.bank);
        }
    };
    try t.expectEqual(16, s.target_graph_captures);
    try t.expectEqual(64, s.target_graph_replays);
}

test "HKV rejects split, stale, unpooled and mixed layers before whole-window recording" {
    const engine = @import("engine.zig");
    const forward = @import("forward.zig");
    var rt: hip.Runtime = undefined;
    var layers: [10]h.state.Layer = undefined;
    var made: usize = 0;
    defer for (layers[0..made]) |*l| l.deinit();
    for (&layers, 0..) |*l, i| {
        l.* = try .initFor(t.allocator, t.io, ".", .{ .mode = .int8, .cap = 8192 }, i * 4 + 3, (i + 1) << 32, true);
        made += 1;
    }
    var s = session(&layers, &rt);
    var buf: [2048]u8 = undefined;
    try t.expect(std.mem.indexOf(u8, s.statsLine("startup", &buf), "hkv_graphs=nonrefresh target_graph_captures=0 target_graph_replays=0 drafter_graph_replays=0") != null);
    for ([_]usize{ 16, 32 }) |interval| {
        for (&layers) |*l| {
            l.layout.interval = interval;
            prepare(l, 2080, 1, 2081 - interval);
        }
        try t.expect(!key.resident(&s, 2080, 1));
        for (&layers) |*l| prepare(l, 2079, 1, 2081 - interval);
        try t.expect(key.resident(&s, 2079, 1));
        try t.expect(!key.resident(&s, 2079, 2));
        try t.expect(!key.resident(&s, 2048, 6));
    }
    const pos = 2081;
    for (&layers) |*l| prepare(l, pos, 1, 2081);
    try t.expect(key.resident(&s, pos, 6));
    try t.expect(!key.resident(&s, pos, 9));
    const last = &layers[9];
    last.work.warm = true;
    try t.expect(!key.resident(&s, pos, 6));
    last.work.warm = false;
    last.resident = 0;
    try t.expect(!key.resident(&s, pos, 6));
    last.resident = 512;
    last.work.epoch += 1;
    try t.expect(!key.resident(&s, pos, 6));
    last.work.epoch -= 1;
    last.bank = 0;
    try t.expect(!key.resident(&s, pos, 6));
    last.bank = 1;

    var e: engine.Engine = undefined;
    e.o = .{ .capacity = 8192, .policy = .{ .hkv = .{ .mode = .int8, .graphs = .nonrefresh } } };
    e.graphed = true;
    e.anchor = null;
    e.stream = s.gpu.?.stream;
    e.pool = .{};
    defer e.pool.deinit(t.allocator);
    e.graphs = .init(t.allocator);
    defer e.graphs.deinit();
    var c: @import("cache.zig").Caches = undefined;
    c.id = 0;
    c.layout.cap = 8192;
    c.hkv = &s;
    c.tier = null;
    c.len = pos;
    c.mem.ptr = @ptrFromInt(1 << 32);
    c.window.ptr = @ptrFromInt(128);
    c.cin.ptr = @ptrFromInt(256);
    const tokens = [_]u32{ 0, 1, 2, 3, 4, 5 };
    var segs = [_]forward.Seg{.{ .c = &c, .tokens = &tokens, .pos = pos, .hkv_call = .spec_verify }};
    try t.expectEqual(engine.Pick.eager, try e.choose(&segs));
    try t.expect(e.chosen == null);
    try e.pool.made.append(t.allocator, .{ c.mem.base(), c.window.base(), c.cin.base() });
    segs[0].hkv_call = .user_append;
    try t.expectEqual(engine.Pick.eager, try e.choose(&segs));
    try t.expect(e.chosen == null);
    segs[0].hkv_call = .spec_verify;
    try t.expectEqual(engine.Pick.eager, try e.choose(&segs));
    try t.expectEqual(engine.Pick.capture, try e.choose(&segs));
    const original = e.chosen.?.key;
    for (&layers) |*l| l.bank = 0;
    try t.expectError(error.HkvGraphDisabled, key.validate(&e, &segs, .capture));
    try t.expectEqual(engine.Pick.eager, try e.choose(&segs));
    try t.expect(!std.meta.eql(original, e.chosen.?.key));
    for (&layers) |*l| {
        l.bank = 1;
        l.epoch += 1;
        l.work.epoch += 1;
    }
    try t.expectEqual(engine.Pick.eager, try e.choose(&segs));
    try t.expect(!std.meta.eql(original, e.chosen.?.key));
    MockGraph.init(&rt);
    e.gpa = t.allocator;
    e.io = t.io;
    e.weights.model.tp = null;
    e.votes = null;
    e.arena = hip.Arena.counting();
    const ctx: MockGraph = .{ .e = &e, .segs = &segs };
    try t.expectEqual(engine.Pick.capture, try e.choose(&segs));
    _ = try key.submit(ctx, .capture, try key.validate(&e, &segs, .capture), MockGraph.body);
    try t.expectEqual(1, s.target_graph_captures);
    for (&layers) |*l| l.publishDevice(0);
    try t.expectEqual(engine.Pick.replay, try e.choose(&segs));
    MockGraph.fail = true;
    try t.expectError(error.HipFailed, key.submit(ctx, .replay, try key.validate(&e, &segs, .replay), MockGraph.body));
    try t.expectEqual(0, s.target_graph_replays);
    try t.expect(key.resident(&s, pos, 6));
    MockGraph.fail = false;
    try t.expectEqual(engine.Pick.replay, try e.choose(&segs));
    e.arena.reset();
    _ = try key.submit(ctx, .replay, try key.validate(&e, &segs, .replay), MockGraph.body);
    try t.expectEqual(64, e.arena.used);
    try t.expectEqual(1, MockGraph.calls);
    try t.expectEqual(3, MockGraph.launches);
    try t.expectEqual(20, s.reuse_segments);
    try t.expectEqual(120, s.batch_rows);
    try t.expect(!key.resident(&s, pos, 6));
    for (&layers) |*l| {
        l.publishDevice(3);
        try t.expectEqual(2084, l.work.end);
        try t.expectEqual(1, l.bank);
    }
    try t.expect(key.resident(&s, 2084, 6));
    c.len = 2084;
    segs[0].pos = c.len;
    segs[0].tokens = tokens[0..1];
    e.o.policy.graph_fail = 0;
    e.arena.reset();
    try t.expectEqual(engine.Pick.eager, try e.choose(&segs));
    try t.expectEqual(engine.Pick.capture, try e.choose(&segs));
    _ = try key.submit(ctx, .capture, try key.validate(&e, &segs, .capture), MockGraph.body);
    try t.expectEqual(64, e.arena.used);
    try t.expectEqual(3, MockGraph.calls);
    try t.expectEqual(3, MockGraph.launches);
    try t.expectEqual(1, e.graphs.captured);
    try t.expect(!s.recording);
    for (&layers) |*l| {
        try t.expectEqual(1, l.staged_len);
        l.publishDevice(0);
    }
    try t.expectEqual(engine.Pick.eager, try e.choose(&segs));
    s.drafter_graph_replays = 4;
    try t.expect(std.mem.indexOf(u8, s.statsLine("request", &buf), "hkv_graphs=nonrefresh target_graph_captures=1 target_graph_replays=1 drafter_graph_replays=4") != null);
    s.gpu = null;
    try s.reset();
    try t.expectEqual(0, s.target_graph_replays + s.target_graph_captures + s.drafter_graph_replays);
}

const MockGraph = struct {
    const abi = hip.abi;
    const engine = @import("engine.zig");
    e: *engine.Engine,
    segs: []const @import("forward.zig").Seg,
    var calls: usize = 0;
    var launches: usize = 0;
    var fail = false;
    var status: abi.CaptureStatus = .none;

    fn init(r: *hip.Runtime) void {
        r.api.hipStreamIsCapturing = inspect;
        r.api.hipStreamBeginCapture = begin;
        r.api.hipStreamEndCapture = end;
        r.api.hipGraphInstantiateWithFlags = instantiate;
        r.api.hipGraphUpload = upload;
        r.api.hipGraphLaunch = launch;
        r.api.hipGraphDestroy = destroy;
        r.api.hipGraphExecDestroy = release;
    }
    fn inspect(_: abi.Stream, out: *abi.CaptureStatus) callconv(.c) c_int {
        out.* = status;
        return 0;
    }
    fn begin(_: abi.Stream, _: abi.CaptureMode) callconv(.c) c_int {
        status = .active;
        return 0;
    }
    fn end(_: abi.Stream, out: *abi.Graph) callconv(.c) c_int {
        status = .none;
        out.* = @ptrFromInt(128);
        return 0;
    }
    fn instantiate(out: *abi.GraphExec, _: abi.Graph, _: c_ulonglong) callconv(.c) c_int {
        out.* = @ptrFromInt(256);
        return 0;
    }
    fn upload(_: abi.GraphExec, _: abi.Stream) callconv(.c) c_int {
        return 0;
    }
    fn launch(_: abi.GraphExec, _: abi.Stream) callconv(.c) c_int {
        launches += 1;
        return @intFromBool(fail);
    }
    fn destroy(_: abi.Graph) callconv(.c) c_int {
        return 0;
    }
    fn release(_: abi.GraphExec) callconv(.c) c_int {
        return 0;
    }
    fn body(ctx: MockGraph) anyerror!engine.Done {
        calls += 1;
        const g = ctx.segs[0];
        const s = g.c.hkv.?;
        try t.expectEqual(s.recording, hip.vote.active_recorder != null);
        try t.expectEqual(s.recording, status == .active);
        if (!s.recording) for (s.layers) |*l| {
            try l.beginCall(.spec_verify, g.pos, g.tokens.len);
        };
        const out: hip.ops.Tensor = .{ .ptr = try ctx.e.arena.take(64), .kind = .bf16 };
        return .{ .out = .{ .mixed = out, .streams = out }, .logits = out, .used = ctx.e.arena.used };
    }
};
