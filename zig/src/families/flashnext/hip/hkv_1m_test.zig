//! CPU-only 1M tests. TF_HKV_TEST_MODEL selects real local JSON metadata without reading weight shards.
const std = @import("std");
const t = std.testing;
const hip = @import("hip");
const config = @import("../config.zig");
const cache = @import("cache.zig");
const plan = @import("plan.zig");
const exl = @import("exl3_admit.zig");
const gpu = @import("hkv_gpu_bridge.zig");
const sel = @import("hkv_select.zig");
const window = 1 << 20;
const blocks = window / 4;

fn fixture() !config.Config {
    var c = try config.parse(t.allocator, @embedFile("../fixtures/config.json"));
    c.format = .exl3;
    c.heads = 16;
    c.hidden = 2048;
    c.hc_lowrank = 256;
    c.value_heads = 32;
    c.experts = 256;
    c.topk = 8;
    c.expert_width = 512;
    c.shared_width = 512;
    c.layers = 40;
    c.ple_dim = 2048;
    c.ngram_vocab = 10000000;
    c.ngram_divisor = 512;
    for (0..40) |i| c.kinds[i] = if (i % 4 == 3) .sparse_attention else .linear_attention;
    return c;
}

test "HKV 1M EXL3 admission and ten-layer shared QSA scratch at 31.7 GiB" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const dir = t.environ.getAlloc(a, "TF_HKV_TEST_MODEL") catch |err| switch (err) {
        error.EnvironmentVariableMissing => null,
        else => return err,
    };
    var cfg = if (dir) |path| try config.Config.read(t.allocator, t.io, path) else try fixture();
    defer cfg.deinit();
    const bytes = 22142063812;
    const idx = if (dir) |path|
        try std.Io.Dir.cwd().readFileAlloc(t.io, try std.fs.path.join(a, &.{ path, "model.safetensors.index.json" }), a, .limited(1 << 26))
    else
        try exl.exl3Index(a, &cfg, null, bytes);
    var p: hip.Policy = .{};
    try p.apply("kv=device,graphs=off,prefill_step=1024,fill_rows=512,exl3_int8=on,hc_i8=on,head_screen=on,fuse=auto,ple_io=mmap," ++
        "hkv=int8,hkv_index_mode=int8,hkv_hot_tokens=512,hkv_refresh_interval=32,hkv_layer_mask=all,hkv_graphs=nonrefresh");
    const cap = cache.capacity(window);
    try t.expectEqual(1048640, cap);
    const room = 317 * (1 << 30) / 10;
    const reserve = @import("native.zig").scratch_bytes;
    var missing: []const u8 = "";
    const fit = try exl.admitWithPolicy(a, &cfg, idx, 1, window, room, reserve, p, &missing);
    const off = try exl.admit(a, &cfg, idx, 1, window, room, reserve, &missing);
    try t.expect(fit.fits and !off.fits and fit.weights == bytes and cfg.format == .exl3);
    try t.expectEqual(fit.most, try plan.hkvWindow(&cfg, p, room - bytes - reserve));
    var kinds: [40]bool = undefined;
    for (&kinds, 0..) |*linear, i| linear.* = try cfg.kind(i) == .linear_attention;
    const d = try @import("model.zig").Dims.of(&cfg, 1);
    try t.expect(@import("gdn_replay.zig").supported(d, cfg.layers));
    const flat = cache.Layout.ofWithState(d, &kinds, cap, .bf16, false, true, cache.Layout.useStateF16(d, p));
    const l = flat.withHkv(p, &kinds);
    try t.expectEqual(10, l.compact_layers);
    try t.expectEqual(548654080, l.sparseTotal());
    try t.expectEqual(0, l.windowBytes());
    try t.expectEqual(0, @import("tier_stage.zig").bytes(d, 2, cap + cache.max_window, p.kv));
    try t.expectEqual(l.restBytes(), flat.restBytes());
    try t.expectEqual(l.restBytes(), cache.Layout.of(d, &kinds, 4096, .bf16).restBytes());
    var e: @import("engine.zig").Engine = undefined;
    e.cfg = cfg;
    e.o = .{ .policy = p, .capacity = cap, .logical_window = window };
    e.act = .bf16;
    e.weights.model.dims = d;
    e.weights.model.mtp = null;
    const per = e.streamBytesFor(cap, true);
    try t.expectEqual(l.bytes() + l.cinBytes() + cache.max_window * d.wide() * 2, per);
    try t.expect(bytes + reserve + per < room);
    const one = @import("hkv_state.zig").Layout.of(p, cap);
    var counter = hip.Arena.counting();
    for (0..10) |_| {
        const mark = counter.mark();
        var args = std.mem.zeroes(gpu.Params);
        args.record_bytes = 4128;
        const parts = try gpu.scratch(&counter, &args, one, 1024, d.heads, true, true);
        try t.expectEqual(64 * 16 * 16 * 256 * 4, parts[1] - parts[0]);
        try t.expectEqual(1024 * sel.candidate_cap * 4, args.winners - args.scores);
        counter.release(mark);
    }
    try t.expectEqual(72931328, counter.peak);
    try t.expect(counter.peak + l.sparseTotal() < 600 << 20);
    std.debug.print("HKV 1M metadata={} most={d} off={d} flat={d} qsa={d} rest={d} cin={d} per={d} scratch={d} ple={d}\n", .{
        dir != null, fit.most, off.most, flat.sparseTotal(), l.sparseTotal(), l.restBytes(), l.cinBytes(), per, counter.peak, fit.host,
    });
}

test "HKV 262144 blocks preserve high winners in eight-group supplement and exact tail" {
    const scores = try t.allocator.alloc(f32, blocks);
    defer t.allocator.free(scores);
    @memset(scores, 0);
    const top = blocks - 256 - 64;
    @memset(scores[top - 512 .. top], 2);
    var b: sel.Batch = .{ .kind = .prefill, .offset = window - 1024, .rows = 1024 };
    for (0..8) |_| try b.group(scores);
    try b.finishGroups();
    try t.expect(b.exact_last and b.n == 512 + 64 + 256);
    for (b.candidates[0..b.n], top - 512..) |id, want| try t.expectEqual(want, id);
    @memset(scores[blocks - 512 ..], 3);
    var tail: sel.Batch = .{ .kind = .question, .offset = window - 64, .rows = 64 };
    var pending: sel.Work = .{};
    const row = try tail.rank(63, scores, &pending, 1);
    try t.expectEqual(blocks - 1, row.blocks[row.n - 1]);
    try t.expectEqual(blocks - 1, pending.blocks[pending.count - 1]);
}
