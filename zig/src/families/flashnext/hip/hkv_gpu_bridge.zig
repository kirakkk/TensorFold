//! Flash Next compact QSA. One ordered HIP stream owns the module, stage, worksets and DMA.
const std = @import("std");
const hip = @import("hip");
const images = @import("hkv_images");
const h = @import("hkv_bridge.zig");
const st = h.state;
const sel = h.select;
const dev = @import("hkv_session.zig");
const model = @import("model.zig");
const forward = @import("forward.zig");
const rope = @import("mixers_mrope.zig");
const Tensor = hip.ops.Tensor;

pub fn enabled(l: st.Layout) bool {
    return @hasDecl(images, "hkv") and h.win.enabled and (l.mode == .bf16 or
        (l.mode == .int8 and l.interval <= 128 and l.hot >= l.interval + 4));
}

const Kernel = enum {
    stage_kv_idx,
    pack_index,
    pack_committed_blocks,
    keep_tail,
    unpack_int8_to_bf16,
    gather,
    build_nonrefresh_ids,
    mean_queries,
    score_blocks,
    top,
    reserve_scores,
    merge_groups,
    expand_question,
    question_union,
    rerank_ids,
    seed_warm,
};

const history_cap = 2112;
const union_stride = history_cap * 4 + 2 * (sel.max_chunk + 4);
const bank0 = 4608; // 1024 warm blocks plus an interval and causal tails
const bank1 = 2560; // 512 refresh blocks plus an interval and causal tails
const side = (bank0 + bank1) * 2048;
const trial_off = 8192;
const packed_off = 80 * 1024;
const max_pack = (sel.max_chunk / 4) * 4128;
const bf16_side = 3328 * 2048;
comptime {
    std.debug.assert(side + packed_off + max_pack <= 8192 * 2048);
    std.debug.assert(bf16_side + packed_off + sel.max_chunk * 2048 <= 5120 * 2048);
    std.debug.assert(trial_off + sel.max_chunk * 64 <= packed_off);
}

fn u(n: usize) u32 {
    return @intCast(n);
}

// Same by-value argument for every module entry point. No host pointer survives a launch.
pub const Params = extern struct {
    stage: u64,
    raw: u64,
    hot: u64,
    slot: u64,
    pooled: u64,
    index: u64,
    trial: u64,
    records: u64,
    keys: u64,
    values: u64,
    idx: u64,
    query: u64,
    means: u64,
    scores: u64,
    blocks: u64,
    winners: u64,
    members: u64,
    extra: u64,
    ids: u64,
    counts: u64,
    listed: u64,
    pos: u32,
    rows: u32,
    stage_rows: u32,
    hot_rows: u32,
    stride: u32,
    index_bytes: u32,
    pitch: u32,
    begin: u32,
    length: u32,
    record_bytes: u32,
    count: u32,
    cold: u32,
    skip: u32,
    ranked: u32,
    width: u32,
    take: u32,
    grouped: u32,
    history: u32,
    minimum: u32,
    used: u32,
    offset: u32,
    tail: u32,
    dev_pos: u64,
    ik_norm: u64,
    theta: f32,
    eps: f32,
    rotary: u32,
    reserved: u32,

    pub fn layer(l: *const st.Layer) Params {
        const a = l.layout.offsets(l.base);
        var p = std.mem.zeroes(Params);
        p.stage = a.stage;
        p.raw = a.raw;
        p.hot = a.hot;
        p.index = a.index;
        const storage = a.slot + if (l.layout.mode == .bf16) @as(usize, bf16_side) else side;
        p.trial = storage + trial_off;
        p.records = storage + packed_off;
        p.record_bytes = u(l.cold.width);
        p.pos = u(l.committed_len);
        p.rows = u(l.staged_len);
        p.stage_rows = u(l.layout.stage_rows);
        p.hot_rows = u(l.layout.hot);
        p.index_bytes = u(l.layout.index_width);
        return p;
    }

    fn select(p: *Params, l: *const st.Layer, bank: usize) void {
        const slot = l.layout.offsets(l.base).slot;
        p.slot = slot + bank * bank0 * 2048;
        p.stride = if (l.layout.mode == .bf16) 3328 else if (bank == 0) bank0 else bank1;
        p.blocks = slot + (if (l.layout.mode == .bf16) @as(usize, bf16_side) else side) + bank * 4096;
    }
};
comptime {
    std.debug.assert(@sizeOf(Params) == 288 and @offsetOf(Params, "pos") == 168 and @offsetOf(Params, "dev_pos") == 256);
}

pub const Device = struct {
    module: hip.Module,
    kernels: [@typeInfo(Kernel).@"enum".field_names.len]hip.Function,
    scores: usize = 0,
    packs: usize = 0,
    unpacks: usize = 0,
    fences: usize = 0,
    nonrefresh: usize = 0,
    nonrefresh_syncs: usize = 0,
    stream: hip.Stream,
    pin: hip.HostBuffer,

    fn init(stream: hip.Stream, bytes: usize) !Device {
        if (!@hasDecl(images, "hkv")) return error.MissingHkvModule;
        var m = try hip.Module.load(stream.r, &images.hkv);
        errdefer m.unload();
        var result: Device = .{ .module = m, .kernels = undefined, .stream = stream, .pin = undefined };
        inline for (@typeInfo(Kernel).@"enum".field_names, 0..) |name, i| result.kernels[i] = try m.function("hkv_" ++ name ++ "_kernel");
        result.pin = try hip.HostBuffer.alloc(stream.r, bytes);
        return result;
    }

    pub fn deinit(x: *Device) void {
        x.stream.synchronize() catch @panic("HKV outstanding device operations");
        x.pin.free();
        x.module.unload();
    }

    pub fn run(x: *Device, k: Kernel, p: Params, nx: usize, ny: usize) !void {
        if (nx == 0 or nx > std.math.maxInt(i32) or ny == 0 or ny > 65535) return error.BadHkvGrid;
        var args: hip.launch.Args = .{};
        try args.add(p);
        const threads: u32 = switch (k) {
            .pack_index => if (p.dev_pos == 0) 128 else 256,
            .expand_question => 1,
            else => 256,
        };
        try hip.launch.launch(x.kernels[@backingInt(k)], .{
            .grid = .{ .x = u(nx), .y = u(ny) },
            .block = .{ .x = threads },
        }, x.stream, &args);
        switch (k) {
            .score_blocks => x.scores += ny,
            .pack_committed_blocks => x.packs += nx,
            .unpack_int8_to_bf16 => x.unpacks += nx,
            else => {},
        }
    }

    fn download(x: *Device, addr: u64, bytes: []u8) !void {
        try hip.runtime.check(x.stream.r.api.hipMemcpyDtoHAsync(bytes.ptr, @ptrFromInt(addr), bytes.len, x.stream.handle));
    }

    fn fetch(x: *Device, src: u64, limit: usize, bound: usize) ![]const u32 {
        const bytes = x.pin.bytes[0 .. limit * 4];
        try x.download(src, bytes);
        try x.stream.synchronize();
        x.fences += 1;
        const ids: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, bytes));
        for (ids, 0..) |id, i| {
            if (id == std.math.maxInt(u32)) return ids[0..i];
            if (id >= bound or (i > 0 and ids[i - 1] >= id)) return error.InvalidSelection;
        }
        return ids;
    }

    fn rank(x: *Device, p: Params, rows: usize) !void {
        const wave: usize = if (p.index_bytes == 132) 256 else 8;
        try x.run(.score_blocks, p, (p.width + wave - 1) / wave, rows);
        try x.run(.top, p, rows, 1);
    }
};

// Publish mutable tails only after all accepted disk writes succeed. Reset on failure.
pub fn keep(s: *dev.Session, stream: hip.Stream, end: usize, accepted: usize) !void {
    if (s.gpu == null) return error.BadStage;
    const x = &s.gpu.?;
    if (stream.handle != x.stream.handle or stream.r != x.stream.r) return error.BadStream;
    for (s.layers) |*l| {
        if (!l.device or l.committed_len + accepted != end or accepted > l.staged_len) return error.BadKeep;
    }
    const first = (end - accepted) / 4;
    const count = end / 4 - first;
    if (count > 0) {
        errdefer {
            stream.synchronize() catch @panic("HKV cannot fence rollback");
            for (s.layers) |*l| l.rewind(end - accepted) catch |err| {
                std.log.err("HKV rollback failed on layer {d} ({s})", .{ l.id, @errorName(err) });
            };
        }
        const bytes = count * s.layers[0].cold.width;
        for (s.layers, 0..) |*l, i| {
            var p = Params.layer(l);
            p.count = u(count);
            try x.run(.pack_committed_blocks, p, count, 16);
            try x.download(p.records, x.pin.bytes[i * bytes ..][0..bytes]);
        }
        try stream.synchronize();
        s.gpu_archive_fences += 1;
        for (s.layers, 0..) |*l, i| try l.cold.put(l.epoch, first, x.pin.bytes[i * bytes ..][0..bytes]);
        if (end % 4 != 0) for (s.layers) |*l| {
            var p = Params.layer(l);
            p.count = u(count);
            try x.run(.keep_tail, p, end % 4, 1);
        };
    }
    for (s.layers) |*l| l.publishDevice(accepted);
}

const Frame = struct {
    o: hip.ops.Ops,
    d: model.Dims,
    s: *dev.Session,
    l: *st.Layer,
    x: *Device,
    q: u64,
    att: u64,
    po: u64,
    pm: u64,

    pub fn attention(f: Frame, p: Params) !void {
        var r: usize = 0;
        while (r < p.length) {
            const n = attentionRows(f.l.layout, p.length - r);
            const off = (p.begin + r) * f.d.heads * 256 * 4;
            try f.o.l.fn_sparse_attention(
                @ptrFromInt(f.q + off),
                @ptrFromInt(p.slot),
                @ptrFromInt(st.plane(p.slot, p.stride, 2, 0)),
                @backingInt(hip.ops.Kind.bf16),
                @ptrFromInt(p.ids + r * p.pitch * 4),
                @intCast(p.pitch),
                @ptrFromInt(p.counts + r * 4),
                @ptrFromInt(p.listed + r * 4),
                @ptrFromInt(f.po),
                @ptrFromInt(f.pm),
                @ptrFromInt(f.att + off),
                @intCast(n),
                @intCast(f.d.heads),
                2,
                256,
                @intCast(p.stride),
                0.0625,
                16,
                f.o.stream,
            );
            r += n;
        }
        if (p.dev_pos != 0) return; // Graph accounting happens once, after the actual launch.
        f.s.batch_calls += 1;
        f.s.batch_rows += p.length;
    }

    fn gather(f: Frame, p: *Params, req: []const u32, cache: bool) !void {
        const stop = p.pos + p.begin + p.length;
        const base = p.count + stop / 4 - p.ranked;
        p.used = ((p.pos + p.begin) / 4 - p.pos / 4) * 4;
        const used = stop - p.pos / 4 * 4 - p.used;
        const size = 4 * base + used;
        if (size > p.stride or p.skip > base) return error.SlotCapacity;
        var cold: usize = 0;
        while (cold < req.len and req[cold] < f.l.hot_from) cold += 1;
        if (cold > 0) {
            try @import("hkv_c/upload.zig").upload(f.s, f.l, f.x, p.*, req[0..cold], cache);
            p.skip = u(cold);
        }
        if (size > p.skip * 4) try f.x.run(.gather, p.*, size - p.skip * 4, 4);
    }

    /// A single resident segment. Only the width and bank are fixed. No selection or host I/O.
    pub fn record(f: Frame, base: Params, dev_pos: u64, norm: u64, rows: usize) !void {
        if (dev_pos == 0 or norm == 0 or rows == 0 or rows > 8) return error.HkvGraphDisabled;
        var p = base;
        p.select(f.l, f.l.bank);
        p.dev_pos = dev_pos;
        p.pos = 0;
        p.rows = u(rows);
        p.length = p.rows;
        p.count = 512;
        p.skip = p.count;
        p.ik_norm = norm;
        p.theta = f.d.theta;
        p.eps = f.d.eps;
        p.rotary = u(f.d.rotary);
        const bound = f.l.layout.interval + 3 + rows + 3;
        if (4 * p.count + bound > @min(p.stride, p.pitch)) return error.SlotCapacity;
        try f.x.run(.stage_kv_idx, p, rows, 1);
        try f.x.run(.pack_index, p, (rows + 3) / 4, 1);
        try f.x.run(.gather, p, bound, 4);
        try f.x.run(.build_nonrefresh_ids, p, rows, 1);
        try f.attention(p);
    }

    pub fn decode(f: Frame, base: Params) !void {
        const l = f.l;
        var r: usize = 0;
        var resident = l.resident;
        while (r < base.rows) {
            const pos = base.pos + r;
            const seg = sel.Segment.plan(true, pos, base.rows - r, l.layout.interval, l.epoch, &l.pending);
            var p = base;
            p.begin = u(r);
            p.length = u(seg.len);
            const end = pos + seg.len;
            var req: []const u32 = &.{};
            const fences = f.x.fences;
            const hit = seg.action == .reuse and resident == l.pending.count;
            switch (seg.action) {
                .dense => {
                    p.select(l, 0);
                    p.skip = u(l.dense_resident);
                    if (p.skip < l.hot_from) return error.MissingDensePrefix;
                    l.dense_resident = end / 4;
                },
                .exact => unreachable,
                .refresh => {
                    const prior = l.pending_candidate_worksets.items.len;
                    if (prior == 0) l.protected_prefix = resident;
                    // An off-grid cold start may need both banks for a second refresh in the same window.
                    l.trial_bank = if (prior > 0 and l.work.count == 0 and l.committed_len >= sel.dense_limit) l.bank else 1 - l.bank;
                    p.select(l, l.trial_bank);
                    p.query += r * @sizeOf(h.Query);
                    p.width = u(pos / 4);
                    p.ranked = p.width;
                    p.take = 512;
                    p.winners = p.blocks;
                    try f.x.rank(p, 1);
                    req = try f.x.fetch(p.blocks, 512, p.width);
                    if (req.len != 512) return error.InvalidSelection;
                    l.pending = .{ .epoch = l.epoch, .end = pos + 1, .refresh = pos + 1, .count = 512 };
                    @memcpy(l.pending.blocks[0..512], req);
                    try l.pending_candidate_worksets.append(f.s.gpa, l.pending);
                    f.s.refresh_trials += 1;
                    p.count = 512;
                    resident = 512;
                },
                .reuse => {
                    p.select(l, l.trial_bank);
                    p.ranked = u((l.pending.refresh - @as(usize, @intFromBool(!l.pending.warm))) / 4);
                    p.count = u(l.pending.count);
                    f.s.reuse_segments += 1;
                    if (resident == p.count) {
                        p.skip = p.count;
                        f.s.resident_segments += 1;
                    } else {
                        // Reconstruct evicted intermediate worksets as misses, never resident hits.
                        req = l.pending.blocks[0..p.count];
                        try dev.up(f.x.stream.r, p.blocks, std.mem.sliceAsBytes(req));
                        resident = p.count;
                    }
                },
            }
            if (seg.action != .dense) l.pending.end = end;
            if (p.count * 4 + end - p.ranked * 4 > p.pitch) return error.SlotCapacity;
            try f.gather(&p, req, true);
            try f.x.run(.build_nonrefresh_ids, p, seg.len, 1);
            try f.attention(p);
            if (hit) {
                f.x.nonrefresh += 1;
                f.x.nonrefresh_syncs += f.x.fences - fences;
            }
            r += seg.len;
        }
        l.resident = resident;
    }

    fn groups(f: Frame, base: Params) !void {
        var p = base;
        p.length = p.rows;
        p.ranked = p.pos / 4;
        p.width = p.ranked -| 64;
        p.query = p.means;
        p.take = 256;
        p.minimum = 512;
        if (p.width > 512) {
            try f.x.run(.mean_queries, base, 16, 1);
            try f.x.rank(p, 8);
            try f.x.run(.reserve_scores, p, 1, 1);
            var supplement = p;
            supplement.take = 512;
            supplement.winners = p.extra;
            try f.x.run(.top, supplement, 1, 1);
            supplement.winners += 512 * 4;
            supplement.query = base.query + (p.rows - 1) * @sizeOf(h.Query);
            supplement.width = (p.pos + p.rows) / 4;
            try f.x.rank(supplement, 1);
        }
        try f.x.run(.merge_groups, p, 1, 1);
        const req = try f.x.fetch(p.blocks, history_cap, p.ranked);
        if (req.len < @min(512, p.ranked)) {
            f.s.prompt_underfilled += 1;
            return error.InvalidSelection;
        }
        f.s.prompt_groups += 1;
        p.history = u(req.len);
        p.count = p.history;
        try f.gather(&p, req, false);
        p.query = base.query;
        p.width = p.history + (p.pos + p.rows) / 4 - p.ranked;
        p.grouped = 1;
        p.take = 512;
        try f.x.rank(p, p.rows);
        try f.x.run(.rerank_ids, p, p.rows, 1);
        try f.attention(p);
        f.l.resident = 0;
    }

    fn exactRows(f: Frame, base: Params, warm: bool) !void {
        var p = base;
        p.width = (p.pos + p.rows) / 4;
        p.ranked = p.pos / 4;
        p.grouped = if (warm) 2 else 3;
        var r: usize = 0;
        while (r < p.rows) : (r += 8) {
            p.begin = u(r);
            const n = @min(8, p.rows - r);
            p.query = base.query + r * @sizeOf(h.Query);
            p.take = 512;
            p.winners = base.winners + r * 512 * 4;
            try f.x.rank(p, n);
            if (warm and r + n + 12 > p.rows) {
                p.take = 64;
                p.winners = base.extra + r * 64 * 4;
                try f.x.run(.top, p, n, 1);
            }
        }
        p.winners = base.winners;
        if (warm) try f.x.run(.expand_question, p, 1, 1);
        p.begin = 0;
        while (p.begin < p.rows) {
            p.length = p.rows - p.begin;
            var req: []const u32 = undefined;
            while (true) {
                try f.x.run(.question_union, p, 1, 1);
                req = try f.x.fetch(p.blocks, history_cap + 1, p.ranked);
                if (req.len <= history_cap) break;
                if (p.length == 1) return error.SlotCapacity;
                p.length /= 2;
                f.s.prompt_splits += 1;
            }
            p.count = u(req.len);
            p.history = p.count;
            p.skip = 0;
            try f.gather(&p, req, false);
            try f.x.run(.rerank_ids, p, p.length, 1);
            try f.attention(p);
            p.begin += p.length;
        }
        if (!warm) return;
        const end = p.pos + p.rows;
        const w = try f.x.fetch(p.winners + (p.rows - 1) * 512 * 4, 1024, end / 4);
        var dst = base;
        dst.select(f.l, 0);
        p.hot = dst.slot;
        p.hot_rows = dst.stride;
        p.members = dst.blocks;
        try f.x.run(.seed_warm, p, w.len * 4, 4);
        f.l.pending = .{ .epoch = f.l.epoch, .end = end, .refresh = end, .count = w.len, .warm = true };
        @memcpy(f.l.pending.blocks[0..w.len], w);
        f.l.resident = w.len;
    }
};

pub fn attend(o: hip.ops.Ops, d: model.Dims, sparse: model.Sparse, g: forward.Seg, l: *st.Layer, keys: Tensor, values: Tensor, at_pos: u64, q: u64, iq: u64, att: u64) !void {
    const n = g.tokens.len;
    const a = o.arena;
    const mark = a.mark();
    defer a.release(mark);
    const prompt = !o.window and n > 1;
    var p = Params.layer(l);
    p.values = values.ptr;
    p.idx = l.raw_src;
    p.query = iq;
    const parts = try scratch(a, &p, l.layout, n, d.heads, prompt, o.stream == hip.counting);
    const po = parts[0];
    const pm = parts[1];
    if (o.stream == hip.counting) return;
    const s = g.c.hkv.?;
    if (hip.vote.active_recorder != null and (!s.recording or s.gpu == null)) return error.HkvGraphDisabled;
    const stream: hip.Stream = .{ .r = g.c.mem.r, .handle = o.stream };
    if (s.gpu == null) s.gpu = try Device.init(stream, s.layers.len * (sel.max_chunk / 4) * l.cold.width);
    const x = &s.gpu.?;
    if (stream.handle != x.stream.handle or stream.r != x.stream.r) return error.BadStream;
    const f: Frame = .{ .o = o, .d = d, .s = s, .l = l, .x = x, .q = q, .att = att, .po = po, .pm = pm };
    try rope.qk(o, keys, 512, 256, sparse.k_norm, d.eps, n, 2, 256, d.rotary, d.theta, at_pos, g.media, p.keys, null, 0);
    if (hip.vote.active_recorder != null) return f.record(p, at_pos, sparse.ik_norm, n);
    try x.run(.stage_kv_idx, p, n, 1);
    if (l.complete() != 0) {
        try rope.poolStrided(o, g.media, p.raw, 128, 0, 0, p.pooled, sparse.ik_norm, @backingInt(keys.kind), g.pos / 4, l.complete(), d);
        try x.run(.pack_index, p, l.complete(), 1);
    }
    if (!o.window) s.prompt_max_rows = @max(s.prompt_max_rows, n);
    if (g.pos + n <= sel.dense_limit) return f.decode(p);
    if (l.layout.mode == .bf16) return f.exactRows(p, false);
    if (!prompt) return f.decode(p);
    if (sel.path(true, false, g.pos, n) == .prefill) return f.groups(p);
    return f.exactRows(p, true);
}

// Keep the same 16 independent parts per row. Only the long-context launch width changes.
fn attentionRows(l: st.Layout, n: usize) usize {
    return if (l.mode == .int8 and l.cap >= 1 << 20) @min(n, 64) else n;
}

pub fn scratch(a: *hip.Arena, p: *Params, l: st.Layout, n: usize, heads: usize, prompt: bool, counting: bool) ![2]u64 {
    const cols = l.cap / 4 + 1;
    p.keys = try a.of(f32, n * 512);
    p.pooled = try a.take((n / 4 + 1) * 256);
    p.means = try a.of(f32, 8 * 512);
    // Full history in groups of eight, then a bounded per-row rerank. Each layer releases the same arena.
    p.scores = try a.of(f32, @max(@min(n, 8) * cols, n * sel.candidate_cap));
    p.winners = try a.of(u32, @max(4096, (n + 1) * 512));
    p.members = try a.of(u32, cols);
    p.extra = try a.of(u32, 64 * 64 + 2304 + 1536);
    p.blocks = try a.of(u32, history_cap + 1);
    p.records = try a.take(512 * @as(usize, p.record_bytes));
    p.pitch = if (prompt and n > sel.question_rows and !counting) 2052 else 4228;
    p.ids = try a.of(i32, n * p.pitch);
    p.counts = try a.of(i32, n);
    p.listed = try a.of(i32, n);
    const parts = attentionRows(l, n) * heads * 16;
    const po = try a.of(f32, parts * 256);
    const pm = try a.of(f32, parts * 2);
    if (prompt or l.mode == .bf16) {
        p.slot = try a.take(union_stride * 2048);
        p.stride = union_stride;
    }
    return .{ po, pm };
}

test "HKV frozen resident launches track device positions across partial keeps" {
    try @import("hkv_graph_test.zig").frozen(Frame);
}

test "HKV resident S=1..8 issues only device work on either bank" {
    try @import("hkv_c/kernel_host_test.zig").resident(Frame);
}

test "HKV partial keep, ten layers, zero or one archive fence" {
    try @import("hkv_c/kernel_host_test.zig").archive();
}
