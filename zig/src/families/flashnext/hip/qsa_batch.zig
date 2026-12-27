//! Single-token multi-stream batched QSA decode (1 launch/op across all M streams instead of M launches).
const std = @import("std"); // Modified by kirakkk for Windows HIP. See NOTICE.
const hip = @import("hip");
const model = @import("model.zig");
const forward = @import("forward.zig");
const mixers = @import("mixers.zig");
const mrope = @import("mixers_mrope.zig");

const Ops = hip.ops.Ops;
const Tensor = hip.ops.Tensor;
const take = forward.take;

/// True when all segments are 1-token non-tiered decode streams eligible for gfx12 batched QSA.
pub fn canBatch(
    o: Ops,
    m: *const model.Model,
    d: model.Dims,
    segs: []const forward.Seg,
    rows: usize,
    staged: ?mixers.Rows,
) bool {
    const st = staged orelse return false;
    if (st.sparse_slots == 0 or !o.window or !o.l.fuse or !o.l.dense.wmma12) return false;
    if (segs.len < 2 or rows != segs.len or rows > mixers.slice_rows) return false;
    if (m.kv_tier != .device or m.act != .bf16 or mrope.hasMedia(segs)) return false;
    if (d.head_dim != 256 or d.index_dim != 128 or d.rotary != 64 or d.index_heads != 4) return false;
    if (d.heads != d.kv_heads * 8 or o.l.exl3.flags == 0) return false;
    if (rows * d.kv_heads > hip.launches.exl3.Fns.flags_cap) return false;
    for (segs) |g| if (g.tokens.len != 1 or g.c.tier != null or g.c.hkv != null or g.c.layout.tiered) return false;
    return true;
}

/// Runs prep, indexer scores, indexer select, and gated VREG1 attention across all `rows` streams in 4 launches.
pub fn runBatch(
    o: Ops,
    m: *const model.Model,
    d: model.Dims,
    s: model.Sparse,
    qg: Tensor,
    keys: Tensor,
    values: Tensor,
    idx: Tensor,
    rows: usize,
    dev_pos: u64,
    staged: mixers.Rows,
) !Tensor {
    const hd = d.head_dim;
    const di = d.index_dim;
    const q32 = try o.arena.of(f32, rows * d.heads * hd);
    const iq = try o.arena.of(f32, rows * d.index_heads * di);
    const gated = try take(o, m.act, rows * d.heads * hd);

    try hip.launches.flashnext.sparsePrepBatch(
        o.l,
        @ptrFromInt(qg.ptr),
        @ptrFromInt(keys.ptr),
        @ptrFromInt(values.ptr),
        @ptrFromInt(idx.ptr),
        @ptrFromInt(s.q_norm),
        @ptrFromInt(s.k_norm),
        @ptrFromInt(s.iq_norm),
        @ptrFromInt(s.ik_norm),
        @ptrFromInt(dev_pos),
        @ptrFromInt(q32),
        @ptrFromInt(iq),
        staged.sparse_slots,
        @backingInt(m.act),
        @intCast(rows),
        @intCast(d.heads),
        @intCast(d.kv_heads),
        @intCast(d.index_heads),
        @intCast(d.index_ratio),
        d.theta,
        d.eps,
        o.stream,
    );

    const key_stride = d.index_top * d.index_ratio + d.index_ratio;
    const mark = o.arena.mark();
    defer o.arena.release(mark);
    var ids: ?u64 = null;
    var sparse_flags: ?u64 = null;
    var count = staged.ends;
    if (staged.bound > d.index_top) {
        const nb = staged.bound;
        const scores = try o.arena.of(f32, rows * nb);
        try hip.launches.flashnext.idxScoresBatchBf16(
            o.l,
            @ptrFromInt(iq),
            staged.sparse_slots,
            @ptrFromInt(staged.complete),
            @ptrFromInt(scores),
            @intCast(rows),
            @intCast(nb),
            @intCast(nb),
            @intCast(d.index_top),
            o.stream,
        );
        const list = try o.arena.of(i32, rows * key_stride);
        const counts = try o.arena.of(i32, rows);
        const flags = try o.arena.of(i32, rows);
        try o.l.fn_idx_select_work(
            @ptrFromInt(scores),
            @intCast(nb),
            @ptrFromInt(staged.complete),
            @ptrFromInt(staged.ends),
            @ptrFromInt(list),
            @intCast(key_stride),
            @ptrFromInt(counts),
            @ptrFromInt(flags),
            @intCast(rows),
            @intCast(d.index_top),
            @intCast(d.index_ratio),
            if (m.idx_work != 0) @ptrFromInt(m.idx_work) else null,
            @intCast(nb),
            o.stream,
        );
        ids = list;
        sparse_flags = flags;
        count = counts;
    }

    const parts: usize = 16;
    const po = try o.arena.of(f32, rows * d.heads * parts * hd);
    const pm = try o.arena.of(f32, rows * d.heads * parts * 2);
    const scale: f32 = @floatCast(1.0 / std.math.sqrt(@as(f64, @floatFromInt(hd))));
    try hip.launches.flashnext.sparseAttentionGatedBatch(
        o.l,
        @ptrFromInt(q32),
        staged.sparse_slots,
        @backingInt(m.act),
        if (ids) |i| @ptrFromInt(i) else null,
        @intCast(key_stride),
        @ptrFromInt(count),
        if (sparse_flags) |f| @ptrFromInt(f) else null,
        @ptrFromInt(po),
        @ptrFromInt(pm),
        @ptrFromInt(qg.ptr),
        @ptrFromInt(gated.ptr),
        @intCast(rows),
        @intCast(d.heads),
        @intCast(d.kv_heads),
        scale,
        @intCast(parts),
        o.stream,
    );
    return gated;
}
