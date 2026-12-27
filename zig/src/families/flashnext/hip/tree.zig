//! This branch has prefix-only lanes. Reject non-linear paths before touching anchor or HKV state.
const KeepItem = @import("anchor.zig").KeepItem;

pub fn checkWindow(w: @import("lanes").backend.Window, count: usize, c: *const @import("cache.zig").Caches) !void {
    if (w.parents) |parents| {
        if (c.hkv == null or parents.len != w.rows() or !@import("lanes").accept.isChain(parents))
            return error.TreesNotBuilt;
    }
    if (c.hkv) |s| try s.identity().checkRound(count, false, false);
}

pub fn checkKeep(items: []const KeepItem) !void {
    for (items) |it| {
        try it.caches.identity().checkRound(items.len, false, false);
        if (it.path) |path| {
            if (path.len != it.kept) return error.BadKeep;
            for (path, 0..) |r, j| if (r != j) return error.TreesNotBuilt;
        }
    }
}

test "HKV DFlash2 advertises independent KV and seven linear drafts with explicit full keep" {
    const t = @import("std").testing;
    const lanes = @import("lanes");
    const external = @import("native_draft.zig");
    // Only the metadata paths run here. Neither the target nor the drafter opens a device.
    var e: @import("engine.zig").Engine = undefined;
    e.o = .{};
    e.o.policy.hkv.mode = .int8;
    e.cfg.format = .exl3;
    e.weights.model.mtp = null;
    try e.weights.model.taps.set(&.{ 19, 23, 27, 31, 35 }, 40, 16);
    var f: @import("lanes.zig").Fx = undefined;
    f.e = &e;
    f.streams = 1;
    f.drafts = 0;
    f.timed = null;
    var d: external.Draft = undefined;
    d.c.n_taps = 5;
    @memcpy(d.c.taps[0..5], e.weights.model.taps.list());
    d.c.block = 8;
    d.c.layers = 5;
    d.c.window = 2048;
    d.c.kv_heads = 2;
    d.c.head_dim = 128;
    d.e.act = .bf16;
    d.e.prior = &external.prior;
    d.frame_streams = 1;
    d.n_costs = 0;
    d.n_hold_costs = 0;
    d.step_ms = 1;
    var x = try lanes.drafted.Drafted.init(t.allocator, f.backend(), d.drafter());
    defer x.deinit();
    const facts = x.facts(f.facts());
    try t.expectEqual(5 * 2 * 2064 * 2 * 128 * 2, facts.draft_kv.?.bytes);
    try t.expect(facts.draft_kv.?.dtype == .bf16 and !facts.head_trees);
    var cfg = try lanes.Config.init(t.allocator, facts, 16, 15);
    defer cfg.deinit(t.allocator);
    try t.expect(cfg.family_mtp and cfg.most_drafts == 7 and cfg.fill_lanes == 0 and !cfg.context_copies);
    try t.expect(x.backend().keep_full_lone);
    e.o.policy.hkv.mode = .off;
    try t.expect(!f.backend().keep_full_lone);
}

test "HKV DFlash2 accepts flat windows and explicit chains, rejects branching before staging" {
    const t = @import("std").testing;
    var s: @import("hkv_session.zig").Session = undefined;
    var layers: [1]@import("hkv_state.zig").Layer = undefined;
    layers[0].layout = .{ .mode = .int8 };
    layers[0].epoch = 1;
    s.layers = &layers;
    var c: @import("cache.zig").Caches = undefined;
    c.hkv = &s;
    var w: @import("lanes").backend.Window = .{ .stream = undefined, .pending = 1, .held = 0, .tokens = &.{ 2, 3 }, .parents = null, .positions = &.{ 1, 2, 3 } };
    try checkWindow(w, 1, &c);
    w.parents = &.{ -1, 0, 1 };
    try checkWindow(w, 1, &c);
    try t.expectError(error.HkvSingleStream, checkWindow(w, 2, &c));
    w.parents = &.{ -1, 0, 0 };
    try t.expectError(error.TreesNotBuilt, checkWindow(w, 1, &c));
}
