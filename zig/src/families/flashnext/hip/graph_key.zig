const std = @import("std");
const hip = @import("hip");
const engine = @import("engine.zig");
const sel = @import("hkv_select.zig");
const Session = @import("hkv_session.zig").Session;
const forward = @import("forward.zig");
const gdn = @import("gdn_replay.zig");
const Engine = engine.Engine;

/// A round's shape: each stream's cache slot and rows; one graph serves every later round of it.
pub const Key = struct {
    count: u32 = 0,
    slots: [forward.max_segs]u32 = @splat(0),
    rows: [forward.max_segs]u8 = @splat(0),
    anchored: bool = false,
    hkv: @import("hkv_state.zig").Identity = .{},
    // Only the resident INT8 phase can have a key. Both the bank and its plane stride are binding.
    bank: usize = 0,
    layout: @import("hkv_state.zig").Layout = .{},
    base: u64 = 0,
};

pub fn keyOf(e: *const Engine, segs: []const forward.Seg) !Key {
    if (segs.len > forward.max_segs) return error.TooManyStreams;
    var k: Key = .{ .count = @intCast(segs.len), .anchored = if (e.anchor) |st| !gdn.allSingle(segs) or st.anyPending(segs) else false };
    for (segs, 0..) |g, i| {
        // a graph names its slot's buffers: caches made elsewhere would have it use another stream's or freed memory
        if (g.c.layout.cap != e.o.capacity or !e.pool.holds(g.c)) return error.CachesNotPooled;
        if (g.c.hkv) |s| {
            const first = &s.layers[0];
            k.hkv = s.identity();
            k.bank = first.bank;
            k.layout = first.layout;
            k.base = g.c.mem.base();
        }
        k.slots[i] = g.c.id;
        k.rows[i] = @intCast(g.tokens.len);
    }
    return k;
}

/// Every layer must use the same bank and ranked boundary, with no host work or segment split.
pub fn resident(s: *const Session, pos: usize, n: usize) bool {
    if (s.graphs != .nonrefresh or s.recording or s.gpu == null or s.layers.len == 0 or
        pos <= sel.dense_limit or n == 0 or n > 8) return false;
    const first = &s.layers[0];
    for (s.layers) |*l| {
        const a = l.layout;
        if (!l.device or a.mode != .int8 or a.interval == 0 or a.interval > 128 or a.hot < a.interval + 4 or
            l.committed_len != pos or n > a.cap -| pos or n + pos % 4 > a.stage_rows or l.staged_len != 0 or
            l.work.warm or l.work.count != 512 or l.resident != 512 or l.bank > 1 or l.bank != first.bank or
            l.epoch != first.epoch or l.work.refresh != first.work.refresh or !std.meta.eql(a, first.layout)) return false;
        const seg = sel.Segment.plan(true, pos, n, a.interval, l.epoch, &l.work);
        if (seg.action != .reuse or seg.len != n) return false;
        const ranked = (l.work.refresh - 1) / 4;
        if (ranked < l.hot_from or pos + n - 4 * ranked > a.interval + 3) return false;
    }
    return true;
}

fn eligible(e: *const Engine, segs: []const forward.Seg) bool {
    if (!e.graphed) return false;
    for (segs) |g| if (g.media != null) return false;
    if (e.o.policy.hkv.mode == .off) return true;
    if (e.o.policy.hkv.graphs != .nonrefresh or segs.len != 1 or e.o.world != 1) return false;
    const g = segs[0];
    const s = g.c.hkv orelse return false;
    if (g.hkv_call != .spec_verify or g.marks.len != 0 or g.c.tier != null or g.c.id != 0 or
        g.pos != g.c.len or !e.pool.holds(g.c) or g.c.layout.cap != e.o.capacity or !resident(s, g.pos, g.tokens.len))
        return false;
    const stream = s.gpu.?.stream;
    return stream.r == e.stream.r and stream.handle == e.stream.handle;
}

pub fn choose(e: *Engine, segs: []const forward.Seg) !engine.Pick {
    e.chosen = null;
    if (!eligible(e, segs)) return .eager;
    const before = e.graphs.entries.items.len;
    const entry = try e.graphs.find(try keyOf(e, segs));
    e.chosen = entry;
    if (e.graphs.entries.items.len > before) return .eager;
    return switch (entry.state) {
        .ready => .replay,
        .seen => .capture,
        .failed => .eager,
    };
}

/// Recheck at submission. A stale pick must not reach capture, replay, or a different slot.
pub fn validate(e: *const Engine, segs: []const forward.Seg, pick: engine.Pick) !?*Session {
    for (segs) |g| if (g.c.hkv) |s| {
        try s.identity().checkRound(segs.len, false, false);
        if (pick == .eager) return null;
        const entry = e.chosen orelse return error.HkvGraphDisabled;
        if (e.o.policy.hkv.mode != .int8 or !eligible(e, segs) or !std.meta.eql(entry.key, try keyOf(e, segs)))
            return error.HkvGraphDisabled;
        if (pick == .capture and (entry.state != .seen or hip.vote.active_recorder != null or
            try hip.graph.captureStatus(e.stream) != .none)) return error.HkvGraphDisabled;
        return s;
    };
    if (pick != .eager and e.o.policy.hkv.mode != .off) return error.HkvGraphDisabled;
    return null;
}

/// Capture itself has no effects. A successful submission opens the same speculative stage as eager.
pub fn submitted(s: *Session, pos: usize, rows: usize, pick: engine.Pick) !void {
    for (s.layers) |*l| {
        try l.beginCall(.spec_verify, pos, rows);
        l.pending.end = pos + rows;
    }
    const n = s.layers.len;
    s.reuse_segments += n;
    s.resident_segments += n;
    s.gpu.?.nonrefresh += n;
    s.batch_calls += n;
    s.batch_rows += n * rows;
    if (pick == .capture) s.target_graph_captures += 1 else s.target_graph_replays += 1;
}

fn nowNs(io: std.Io) i96 {
    return std.Io.Timestamp.now(io, .awake).nanoseconds;
}

/// A declined capture has run no kernels. Only this case may restart eagerly.
pub fn submit(ctx: anytype, pick: engine.Pick, hkv: ?*Session, comptime body: fn (@TypeOf(ctx)) anyerror!engine.Done) !engine.Done {
    const e = ctx.e;
    const began = nowNs(e.io);
    defer e.graphs.submit_ns += @intCast(nowNs(e.io) - began);
    e.graphs.rounds += 1;
    const entry = e.chosen orelse return body(ctx);
    e.chosen = null;
    switch (pick) {
        .eager => return body(ctx),
        .replay => {
            if (entry.state != .ready) return error.GraphsDisagree;
            e.arena.used = entry.out.used;
        },
        .capture => {
            const at = e.arena.mark();
            const decline = e.o.policy.failsCapture(e.o.rank);
            const got = rec: {
                if (hkv) |s| s.recording = true;
                defer if (hkv) |s| {
                    s.recording = false;
                };
                break :rec hip.vote.record(engine.Done, e.gpa, e.stream, &e.weights.model.tp, decline, ctx, body);
            };
            const elapsed: u64 = @intCast(nowNs(e.io) - began);
            e.graphs.capture_ns += elapsed;
            if (hkv) |s| {
                s.target_capture_ns += elapsed;
                if (got.vote == .kept and s.target_graph_captures < s.target_capture_positions.len)
                    s.target_capture_positions[@intCast(s.target_graph_captures)] = ctx.segs[0].pos;
            }
            if (got.split) |split| e.graphs.hold(entry, split, got.out);
            const all = if (e.votes) |*v| try v.agree(e.comm.?, got.vote, e.stream) else got.vote;
            if (all != .kept) {
                e.graphs.revoke(entry);
                e.arena.release(at);
                if (hkv != null and try hip.graph.captureStatus(e.stream) != .none) return error.InvalidHkvCapture;
                if (all == .declined) return body(ctx);
                if (e.o.world == 1) return error.OutOfDeviceMemory;
                e.stopped = true;
                return error.GroupStopped;
            }
        },
    }
    try entry.exec.?.launchOn(e.stream);
    if (hkv) |s| try submitted(s, ctx.segs[0].pos, ctx.segs[0].tokens.len, pick);
    if (pick == .replay) e.graphs.replayed += 1;
    return entry.out;
}
