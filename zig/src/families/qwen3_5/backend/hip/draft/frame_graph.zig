//! One cache per Draft. Weights, stream, arena and scalar buffer live until after its last graph.
const hip = @import("hip");
const Draft = @import("draft.zig").Draft;
const frame = @import("frame.zig");
const Cached = struct { out: frame.Out, used: usize };
pub const Cache = hip.graph_cache.Cache(usize, Cached);

const Call = struct {
    d: *Draft,
    block: usize,

    fn run(x: Call) anyerror!Cached {
        const d = x.d;
        const out = try frame.forward(d.e.ops(&d.arena), d.net(), d.layout, d.scalars_dev.base(), 1, x.block);
        return .{ .out = out, .used = d.arena.used };
    }
};

/// IDs, position, mask and the current context's ring address have just been uploaded on this stream.
pub fn single(d: *Draft, cache: *Cache, block: usize) !frame.Out {
    return runFrame(d, cache, block, Call.run);
}

fn runFrame(d: *Draft, cache: *Cache, block: usize, comptime issue: fn (Call) anyerror!Cached) !frame.Out {
    const stream = d.e.stream;
    const call: Call = .{ .d = d, .block = block };
    if (hip.vote.active_recorder != null) return error.NestedDraftCapture;
    const before = cache.entries.items.len;
    const entry = try cache.find(block);
    cache.rounds += 1;
    if (entry.state == .failed or cache.entries.items.len != before) return (try issue(call)).out;
    if (entry.state == .ready) {
        d.arena.used = entry.out.used;
        try entry.exec.?.launchOn(stream);
        cache.replayed += 1;
        if (d.request_replays) |counter| counter.* += 1;
        return entry.out.out;
    }
    if (try hip.graph.captureStatus(stream) != .none) return error.NestedDraftCapture;
    const got = try Cache.record(stream, call, issue) orelse {
        if (try hip.graph.captureStatus(stream) != .none) return error.InvalidDraftCapture;
        entry.state = .failed;
        d.arena.reset();
        return (try issue(call)).out;
    };
    // Neither upload nor launch failures can safely be retried inside this frame.
    try cache.keep(entry, got.graph, stream, got.out);
    try entry.exec.?.launchOn(stream);
    return got.out.out;
}

test "HKV DFlash2 captures by actual block, reuses output addresses and never retries a failed launch" {
    const t = @import("std").testing;
    const abi = hip.abi;
    const Mock = struct {
        var status: abi.CaptureStatus = .none;
        var issued: usize = 0;
        var launches: usize = 0;
        var drops: usize = 0;
        var decline = false;
        var fail = false;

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
            if (decline) return 1;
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
            drops += 1;
            return 0;
        }
        fn issue(call: Call) anyerror!Cached {
            issued += 1;
            const a = &call.d.arena;
            const ptr = try a.take(call.block * 8);
            return .{ .out = .{ .top_ids = ptr, .top_vals = ptr + 8, .hp = ptr + 16 }, .used = a.used };
        }
    };
    var driver: hip.Runtime = undefined;
    driver.api.hipStreamIsCapturing = Mock.inspect;
    driver.api.hipStreamBeginCapture = Mock.begin;
    driver.api.hipStreamEndCapture = Mock.end;
    driver.api.hipGraphInstantiateWithFlags = Mock.instantiate;
    driver.api.hipGraphUpload = Mock.upload;
    driver.api.hipGraphLaunch = Mock.launch;
    driver.api.hipGraphDestroy = Mock.destroy;
    driver.api.hipGraphExecDestroy = Mock.release;
    var d: Draft = undefined;
    var request: u64 = 0;
    d.request_replays = &request;
    d.e.stream = .{ .r = &driver, .handle = null };
    d.arena = hip.Arena.counting();
    var cache = Cache.init(t.allocator);
    errdefer cache.deinit();
    for (2..9) |block| {
        var first: frame.Out = undefined;
        for (0..3) |i| {
            d.arena.reset();
            const out = try runFrame(&d, &cache, block, Mock.issue);
            if (i == 0) first = out;
            try t.expectEqualDeep(first, out);
            try t.expectEqual(block * 8, d.arena.used);
        }
    }
    try t.expectEqual(7, cache.captured);
    try t.expectEqual(7, cache.replayed);
    try t.expectEqual(7, request);
    try t.expectEqual(14, Mock.launches);
    try t.expectEqual(14, Mock.issued);
    request = 0;
    Mock.fail = true;
    try t.expectError(error.HipFailed, runFrame(&d, &cache, 8, Mock.issue));
    try t.expectEqual(0, request);
    try t.expectEqual(14, Mock.issued);
    Mock.fail = false;
    Mock.decline = true;
    for (0..3) |_| {
        d.arena.reset();
        _ = try runFrame(&d, &cache, 9, Mock.issue);
        try t.expectEqual(72, d.arena.used);
    }
    try t.expectEqual(18, Mock.issued);
    try t.expectEqual(15, Mock.launches);
    try t.expect((try cache.find(9)).state == .failed);
    cache.deinit();
    try t.expectEqual(7, Mock.drops);
}
