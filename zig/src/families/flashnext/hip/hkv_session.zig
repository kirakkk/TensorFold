//! One request's sparse layers. No host record or trace ever contains prompt text.
const std = @import("std");
const hip = @import("hip");
const h = @import("hkv_bridge.zig");
const st = h.state;
const A = std.mem.Allocator;
const win = h.win;
const offload = @import("hkv_gpu_bridge.zig");

pub fn down(d: *const hip.Runtime, src: u64, dst: []u8) !void {
    if (dst.len > 0) try hip.runtime.check(d.api.hipMemcpyDtoH(dst.ptr, @ptrFromInt(src), dst.len));
}

pub fn up(d: *const hip.Runtime, dst: u64, src: []const u8) !void {
    if (src.len > 0) try hip.runtime.check(d.api.hipMemcpyHtoD(@ptrFromInt(dst), @constCast(src.ptr), src.len));
}

pub fn copyPlanes(stream: hip.Stream, dst: u64, cap: usize, at: usize, src: u64, stride: usize, from: usize, n: usize) !void {
    if (at + n > cap or from + n > stride) return error.SlotCapacity;
    for (0..4) |p| {
        const dest = st.plane(dst, cap, p, at);
        const source = st.plane(src, stride, p, from);
        try hip.runtime.check(stream.r.api.hipMemcpyDtoDAsync(@ptrFromInt(dest), @ptrFromInt(source), n * 512, stream.handle));
    }
}

fn temp() ![]const u8 {
    for ([_]?[*:0]const u8{ std.c.getenv("TMPDIR"), std.c.getenv("TEMP"), std.c.getenv("TMP") }) |value| {
        if (value) |v| if (v[0] != 0) return std.mem.span(v);
    }
    return if (@import("builtin").os.tag == .windows) error.NoTempDirectory else "/tmp";
}

// Sessions serialize layers. Two host slabs handle direct I/O independently of depth and context.
const Transfer = struct {
    slot: win.Slot = .{},
    event: ?hip.Event = null,
    owner: ?hip.Stream = null,
    waits: u64 = 0,

    fn release(t: *Transfer) void {
        if (t.slot.state != .idle) @panic("HKV busy transfer");
        if (t.event) |*e| {
            if (e.r.api.hipHostUnregister(t.slot.upload.bytes.ptr) != 0) @panic("HKV pinned memory still in use");
            e.deinit();
            t.event = null;
        }
        t.slot.free();
    }

    fn wait(t: *Transfer) !void {
        if (t.slot.state != .uploading_h2d) return;
        t.waits += 1;
        defer t.owner = null;
        t.event.?.synchronize() catch |err| {
            t.owner.?.synchronize() catch @panic("HKV cannot prove DMA completion");
            t.slot.state = .idle;
            return err;
        };
        t.slot.state = .idle;
    }

    pub fn prepare(t: *Transfer, stream: hip.Stream, n: usize) !void {
        try t.wait();
        if (t.slot.state != .idle) return error.SlotBusy;
        const size = @max(n, 512) * @sizeOf(h.Block);
        if (size > t.slot.upload.bytes.len) {
            t.release();
            try t.slot.upload.ensure(size);
        }
        if ((!@import("builtin").is_test or stream.handle != null) and t.event == null) {
            var ev = try hip.Event.init(stream.r, false);
            errdefer ev.deinit();
            const mem = t.slot.upload.bytes;
            try hip.runtime.check(stream.r.api.hipHostRegister(mem.ptr, mem.len, 0));
            t.event = ev;
        }
    }

    fn send(t: *Transfer, stream: hip.Stream, store: *h.Store, req: []const u32, base: u64, stride: usize, at: usize) !void {
        const slot = &t.slot;
        if (slot.epoch != store.stats.epoch) return error.StaleEpoch;
        const size = req.len * 2048;
        const planes = slot.upload.bytes;
        for (req, 0..) |id, i| {
            var block: h.Block = undefined;
            var record: [8192]u8 = undefined;
            try store.backend.?.record(slot, i, id, record[0..store.width]);
            try h.unpack(record[0..store.width], &block);
            for (0..4) |p| @memcpy(planes[p * size + i * 2048 ..][0..2048], std.mem.asBytes(&block[p]));
        }
        try t.submit(stream, store, size, base, stride, at);
    }

    fn submit(t: *Transfer, stream: hip.Stream, store: *h.Store, size: usize, base: u64, stride: usize, at: usize) !void {
        const slot = &t.slot;
        const planes = slot.upload.bytes;
        // A failed launch or event record may follow already queued DMA. Fence even that partial submission.
        errdefer {
            store.backend.?.cancel();
            stream.synchronize() catch @panic("HKV cannot drain a partial upload");
        }
        for (0..4) |p| {
            const dest = st.plane(base, stride, p, at * 4);
            const src = planes[p * size ..][0..size];
            if (t.event == null) {
                try up(stream.r, dest, src);
            } else try hip.runtime.check(stream.r.api.hipMemcpyHtoDAsync(@ptrFromInt(dest), src.ptr, size, stream.handle));
        }
        if (t.event) |ev| {
            try ev.record(stream);
            try slot.uploading(store.stats.epoch);
            t.owner = stream;
        } else slot.state = .idle;
    }
};

fn tileEnd(req: []const u32, first: usize) usize {
    var end = @min(req.len, first + 512);
    // Keep contiguous runs intact, even across a nominal tile boundary.
    while (end < req.len and req[end] == req[end - 1] + 1) end += 1;
    return end;
}

pub const Session = struct {
    gpu: ?offload.Device = null,
    gpu_archive_fences: usize = 0,
    graphs: hip.policy.HkvGraphs = .off,
    recording: bool = false,
    target_graph_captures: u64 = 0,
    target_capture_ns: u64 = 0,
    target_capture_positions: [16]usize = @splat(0),
    target_graph_replays: u64 = 0,
    drafter_graph_replays: u64 = 0,
    next_transfer: usize = 0,
    verify_pin: ?hip.HostBuffer = null,
    verify_cursor: ?usize = null,
    cache_hits: usize = 0,
    cache_misses: usize = 0,
    reuse_segments: usize = 0,
    resident_segments: usize = 0,
    refresh_trials: usize = 0,
    prompt_groups: usize = 0,
    prompt_underfilled: usize = 0,
    prompt_max_rows: usize = 0,
    prompt_splits: usize = 0,
    transfers: [2]Transfer = @splat(.{}),
    buffer_overlaps: u64 = 0,
    layers: []st.Layer,
    gpa: A,
    io: std.Io,
    trace_path: hip.policy.Path,
    trace: ?std.Io.File = null,
    trace_offset: u64 = 0,
    round: u64 = 0,
    batch_calls: u64 = 0,
    batch_rows: u64 = 0,
    batch_upload_bytes: u64 = 0,
    prompt_reads: u64 = 0,
    prompt_fetches: u64 = 0,
    prompt_end: usize = 0,
    prompt_last_rows: usize = 0,
    prompt_prev_rows: usize = 0,
    prompt_prev_warm: usize = 0,
    prompt_warm_layers: usize = 0,
    prompt_trace_end: u64 = 0,
    request: usize = 0,
    logical: usize,
    sparse: usize,

    pub fn init(a: A, io: std.Io, policy: hip.Policy, linear: []const bool, mem: u64, cap: usize, logical: usize) !*Session {
        const l = st.Layout.of(policy, cap);
        const dir = policy.hkv.dir.slice() orelse try temp();
        try std.Io.Dir.cwd().createDirPath(io, dir);
        const s = try a.create(Session);
        errdefer a.destroy(s);
        var layers: std.ArrayList(st.Layer) = .empty;
        errdefer {
            for (layers.items) |*layer| layer.deinit();
            layers.deinit(a);
        }
        var base = mem;
        var sparse: usize = 0;
        for (linear, 0..) |is_linear, id| {
            if (is_linear) continue;
            sparse += 1;
            if (policy.hkv.selected(id)) {
                try layers.ensureUnusedCapacity(a, 1);
                layers.appendAssumeCapacity(try .initFor(a, io, dir, l, id, base, offload.enabled(l)));
                base += l.bytes();
            } else base += l.baseline();
        }
        if (layers.items.len == 0) return error.HkvNoSparseLayer;
        s.* = .{ .layers = try layers.toOwnedSlice(a), .io = io, .gpa = a, .trace_path = policy.hkv.trace, .graphs = policy.hkv.graphs, .logical = logical, .sparse = sparse };
        return s;
    }

    pub fn drain(s: *Session) !void {
        if (!win.enabled) return;
        for (s.layers) |*layer| if (layer.cold.backend) |b| b.cancel();
        var failure: ?anyerror = null;
        for (&s.transfers) |*t| {
            t.wait() catch |err| {
                failure = err;
            };
            if (t.slot.state == .ready) t.slot.state = .idle;
        }
        if (failure) |err| return err;
    }

    pub fn deinit(s: *Session) void {
        s.drain() catch |err| std.log.warn("HKV used stream fence at teardown ({s})", .{@errorName(err)});
        if (s.gpu) |*x| x.deinit();
        if (s.verify_pin) |*p| p.free();
        if (s.trace) |f| f.close(s.io);
        for (s.layers) |*layer| layer.deinit();
        if (win.enabled) for (&s.transfers) |*t| t.release();
        s.gpa.free(s.layers);
        s.gpa.destroy(s);
    }

    pub fn reset(s: *Session) !void {
        try s.drain();
        if (s.gpu) |*x| try x.stream.synchronize();
        if (s.gpu) |*x| {
            x.scores = 0;
            x.packs = 0;
            x.unpacks = 0;
            x.fences = 0;
            x.nonrefresh = 0;
            x.nonrefresh_syncs = 0;
        }
        s.gpu_archive_fences = 0;
        s.target_graph_captures = 0;
        s.target_capture_ns = 0;
        s.target_capture_positions = @splat(0);
        s.target_graph_replays = 0;
        s.drafter_graph_replays = 0;
        s.cache_hits = 0;
        s.cache_misses = 0;
        s.reuse_segments = 0;
        s.resident_segments = 0;
        s.refresh_trials = 0;
        s.prompt_groups = 0;
        s.prompt_underfilled = 0;
        s.prompt_max_rows = 0;
        s.prompt_splits = 0;
        s.prompt_end = 0;
        s.prompt_last_rows = 0;
        s.prompt_prev_rows = 0;
        s.prompt_prev_warm = 0;
        s.prompt_warm_layers = 0;
        s.buffer_overlaps = 0;
        for (&s.transfers) |*t| t.waits = 0;
        s.batch_calls = 0;
        s.batch_rows = 0;
        s.batch_upload_bytes = 0;
        s.prompt_reads = 0;
        s.prompt_fetches = 0;
        s.prompt_trace_end = s.round;
        for (s.layers) |*l| {
            if (s.request > 0) {
                try l.rewind(0);
                try l.cold.resetFile();
                try l.raw_file.resetFile();
                l.refreshes = 0;
                l.mismatches = 0;
            }
        }
        s.request += 1;
    }

    pub fn get(s: *Session, id: usize) ?*st.Layer {
        for (s.layers) |*layer| if (layer.id == id) return layer;
        return null;
    }

    /// Fence the stream on success and failure before resetting this append-only verification cursor.
    pub fn pin(s: *Session, stream: hip.Stream) !void {
        if (s.verify_pin == null) s.verify_pin = try hip.HostBuffer.alloc(stream.r, 1024 * 1024);
        s.verify_cursor = 0;
    }

    fn reserve(s: *Session, n: usize) ![]u8 {
        const start = std.mem.alignForward(usize, s.verify_cursor.?, 64);
        if (start + n > s.verify_pin.?.bytes.len) return error.StagingTooSmall;
        s.verify_cursor = start + n;
        return s.verify_pin.?.bytes[start..][0..n];
    }

    pub fn download(s: *Session, stream: hip.Stream, address: u64, comptime T: type, n: usize) ![]T {
        const buf = try s.reserve(n * @sizeOf(T));
        try hip.runtime.check(stream.r.api.hipMemcpyDtoHAsync(buf.ptr, @ptrFromInt(address), buf.len, stream.handle));
        return @alignCast(std.mem.bytesAsSlice(T, buf));
    }

    pub fn put(s: *Session, stream: hip.Stream, address: u64, src: []const u8) !void {
        if (src.len == 0) return;
        if (s.verify_cursor == null) return up(stream.r, address, src);
        const buf = try s.reserve(src.len);
        @memcpy(buf, src);
        try hip.runtime.check(stream.r.api.hipMemcpyHtoDAsync(@ptrFromInt(address), buf.ptr, buf.len, stream.handle));
    }

    /// Copy committed hits to the upload slab before replacing the cache. Only misses enter IOCP.
    fn cachedPlanes(s: *Session, l: *st.Layer, stream: hip.Stream, req: []const u32, base: u64, stride: usize, at: usize) !void {
        const store = &l.cold;
        const b = store.backend.?;
        const epoch = l.epoch;
        if (epoch != store.stats.epoch or epoch != b.epoch) return error.StaleEpoch;
        if (req[req.len - 1] >= store.stats.archived_blocks) return error.BadRange;
        if (l.cached.len == 0) l.cached = try s.gpa.alloc(h.Block, 512);
        if (l.cached_epoch != epoch) l.cached_count = 0;
        const t = &s.transfers[0];
        errdefer s.drain() catch {};
        try t.prepare(stream, req.len);
        const size = req.len * 2048;
        const planes = t.slot.upload.bytes;
        var missing: [512]u32 = undefined;
        var positions: [512]usize = undefined;
        var n: usize = 0;
        var j: usize = 0;
        for (req, 0..) |id, i| {
            if (i != 0 and id <= req[i - 1]) return error.InvalidSelection;
            while (j < l.cached_count and l.cached_ids[j] < id) j += 1;
            if (j < l.cached_count and l.cached_ids[j] == id) {
                for (0..4) |p| @memcpy(planes[p * size + i * 2048 ..][0..2048], std.mem.asBytes(&l.cached[j][p]));
            } else {
                missing[n] = id;
                positions[n] = i;
                n += 1;
            }
        }
        if (n > 0) {
            try store.startRead(&t.slot, epoch, missing[0..n]);
            const runs = try b.finish(&t.slot, l.epoch);
            for (missing[0..n], positions[0..n], 0..) |id, pos, i| {
                var record: [4128]u8 = undefined;
                var block: h.Block = undefined;
                try b.record(&t.slot, i, id, &record);
                try h.unpack(&record, &block);
                for (0..4) |p| @memcpy(planes[p * size + pos * 2048 ..][0..2048], std.mem.asBytes(&block[p]));
            }
            store.account(n, n, runs);
            try s.misses(l, missing[0..n]);
        } else {
            t.slot.epoch = epoch;
            t.slot.state = .ready;
        }
        if (epoch != l.epoch or epoch != store.stats.epoch) return error.StaleEpoch;
        try t.submit(stream, store, size, base, stride, at);
        try t.wait();
        if (n != 0 or req.len != l.cached_count) {
            for (req, 0..) |id, i| {
                l.cached_ids[i] = id;
                for (0..4) |p| @memcpy(std.mem.asBytes(&l.cached[i][p]), planes[p * size + i * 2048 ..][0..2048]);
            }
            l.cached_epoch = epoch;
            l.cached_count = req.len;
        }
        s.cache_hits += req.len - n;
        s.cache_misses += n;
    }

    /// One logical sorted fetch. Submit B before unpacking A and wait for A's event only on reuse or exit.
    pub fn coldPlanes(s: *Session, layer: *st.Layer, stream: hip.Stream, req: []const u32, base: u64, stride: usize, at: usize) !void {
        if (req.len == 0) return;
        if (at + req.len > stride / 4) return error.SlotCapacity;
        if (layer.banked() and req.len <= 512) return s.cachedPlanes(layer, stream, req, base, stride, at);
        const store = &layer.cold;
        const backend = store.backend.?;
        const epoch = layer.epoch;
        errdefer s.drain() catch {};
        var i: usize = 0;
        var end = tileEnd(req, 0);
        var which: usize = 0;
        var runs: usize = 0;
        try s.transfers[0].prepare(stream, end);
        try store.startRead(&s.transfers[0].slot, epoch, req[0..end]);
        while (i < req.len) {
            const current = &s.transfers[which];
            runs += try backend.finish(&current.slot, layer.epoch);
            which ^= 1;
            const next = tileEnd(req, end);
            if (next != end) {
                const other = &s.transfers[which];
                try other.prepare(stream, next - end);
                try store.startRead(&other.slot, epoch, req[end..next]);
            }
            try current.send(stream, store, req[i..end], base, stride, at + i);
            // A submitted event and unreaped disk requests coexist. No timing claim about the hardware.
            if (current.slot.state == .uploading_h2d and backend.pending != 0) s.buffer_overlaps += 1;
            i = end;
            end = next;
        }
        for (&s.transfers) |*t| try t.wait();
        if (epoch != layer.epoch or store.stats.epoch != epoch) return error.StaleEpoch;
        store.account(req.len, req.len, runs);
        try s.misses(layer, req);
    }

    pub fn identity(s: *const Session) st.Identity {
        return .{ .mode = s.layers[0].layout.mode, .epoch = s.layers[0].epoch };
    }

    pub fn before(s: *Session, id: usize) usize {
        var n: usize = 0;
        for (s.layers) |layer| n += @intFromBool(layer.id < id and layer.layout.reduced());
        return n;
    }

    pub fn misses(s: *Session, layer: *const st.Layer, req: []const u32) !void {
        const path = s.trace_path.slice() orelse return;
        if (req.len == 0) return;
        if (s.trace == null) s.trace = try std.Io.Dir.cwd().createFile(s.io, path, .{ .exclusive = true });
        const line = try std.fmt.allocPrint(s.gpa, "{{\"round\":{d},\"space\":\"s{d}-e{d}-L{d}-r0\",\"ids\":{f}}}\n", .{
            s.round, s.request, layer.epoch, layer.id, std.json.fmt(req, .{}),
        });
        defer s.gpa.free(line);
        try s.trace.?.writePositionalAll(s.io, line, s.trace_offset);
        s.trace_offset += line.len;
        s.round += 1;
    }

    pub fn report(s: *const Session, phase: []const u8) void {
        var line: [4096]u8 = undefined;
        std.debug.print("{s}\n", .{s.statsLine(phase, &line)});
    }

    pub fn statsLine(s: *const Session, phase: []const u8, buffer: []u8) []const u8 {
        const l = s.layers[0].layout;
        const n = s.layers.len;
        const compressed = if (l.reduced()) n else 0;
        const native = s.sparse - compressed;
        const baseline = s.sparse * l.baseline();
        const actual = native * l.baseline() + compressed * l.bytes();
        var disk: u64 = 0;
        var scale_disk: u64 = 0;
        var scale_ram: u64 = 0;
        var peak: usize = 0;
        var batches: u64 = 0;
        const first = &s.layers[0].cold;
        var raw: u64 = 0;
        var calls: u64 = 0;
        var blocks: u64 = 0;
        var reads: u64 = 0;
        var raw_reads: u64 = 0;
        var writes: u64 = 0;
        var bytes_read: u64 = 0;
        var bytes_written: u64 = 0;
        var refreshes: u64 = 0;
        var min_refresh: u64 = std.math.maxInt(u64);
        var max_refresh: u64 = 0;
        var mismatches: u64 = 0;
        for (s.layers) |*layer| {
            const stats = layer.cold.stats;
            disk += stats.file_bytes;
            if (layer.cold.backend) |b| {
                scale_disk += b.scale_file_bytes;
                scale_ram += b.scales.items.len;
                peak = @max(peak, b.peak);
                batches += b.read_batches;
            }
            raw += layer.raw_file.stats.file_bytes;
            calls += stats.fetch_calls;
            blocks += stats.unique_blocks_read;
            reads += stats.coalesced_reads;
            const aux = layer.raw_file.stats;
            raw_reads += aux.coalesced_reads;
            writes += layer.cold.write_ops + layer.raw_file.write_ops;
            bytes_read += stats.bytes_read + aux.bytes_read;
            bytes_written += stats.bytes_written + aux.bytes_written;
            refreshes += layer.refreshes;
            min_refresh = @min(min_refresh, layer.refreshes);
            max_refresh = @max(max_refresh, layer.refreshes);
            mismatches += layer.mismatches;
        }
        const end = s.layers[0].committed_len;
        var w = std.Io.Writer.fixed(buffer);
        w.print("HKV_STATS phase={s} mode={s} logical_window={d} capacity={d} layers={d}" ++
            " baseline_qsa_device_bytes={d} actual_qsa_device_bytes={d} saved_device_bytes={d}" ++
            " hot_ring_bytes={d} index_bytes={d} recall_slot_bytes={d} staging_bytes={d}", .{
            phase,                              @tagName(l.mode),            s.logical,                                                 l.cap,                     n,
            baseline,                           actual,                      @as(i64, @intCast(baseline)) - @as(i64, @intCast(actual)), compressed * l.hot * 2048, compressed * l.indexBytes() + native * (l.cap / 4 + 1) * 256,
            compressed * l.recallRows() * 2048, compressed * l.stageBytes(),
        }) catch unreachable;
        w.print(" cold_disk_bytes={d} raw_disk_bytes={d} fetch_calls={d} unique_blocks_read={d} coalesced_reads={d}" ++
            " record_bytes={d} cold_read_ops={d} cold_write_ops={d} cold_read_bytes={d} cold_write_bytes={d}" ++
            " refreshes={d} shadow_mismatches={d} refresh_count={d} refresh_max={d}" ++
            " flat_kv_bytes={d} raw_index_bytes={d} kv_disk_bytes={d} cold_bytes_written={d}" ++
            " prompt_end={d} prompt_trace_end={d} committed_len={d} decode_blocks={d} tail_rows={d}", .{
            disk + raw,             raw,                         calls,         blocks,       reads,
            s.layers[0].cold.width, reads + raw_reads,           writes,        bytes_read,   bytes_written,
            refreshes,              mismatches,                  min_refresh,   max_refresh,  native * l.cap * 2048,
            native * 20 * 256,      disk,                        bytes_written, s.prompt_end, s.prompt_trace_end,
            end,                    end / 4 -| s.prompt_end / 4, end % 4,
        }) catch unreachable;
        w.print(" prompt_last_rows={d} prompt_warm_layers={d}", .{ s.prompt_last_rows, s.prompt_warm_layers }) catch unreachable;
        w.print(" batch_calls={d} batch_rows={d} batch_upload_bytes={d} prompt_reads={d} prompt_fetches={d}", .{
            s.batch_calls, s.batch_rows, s.batch_upload_bytes, s.prompt_reads, s.prompt_fetches,
        }) catch unreachable;
        w.print(" data_record_bytes={d} scale_disk_bytes={d} scale_payload_bytes={d} iocp_peak={d}", .{
            if (first.backend) |b| b.width else first.width, scale_disk, scale_ram, peak,
        }) catch unreachable;
        w.print(" io_mode={s} physical_sector_bytes={d} iocp_batches={d} buffer_waits={d} buffer_overlaps={d}", .{
            if (first.backend != null) "overlapped_nobuf" else "buffered",
            if (first.backend) |b| b.sector.physical else 0,
            batches,
            s.transfers[0].waits + s.transfers[1].waits,
            s.buffer_overlaps,
        }) catch unreachable;
        w.print(" prompt_groups={d} prompt_underfilled={d} prompt_max_rows={d} prompt_splits={d}" ++
            " cache_hits={d} cache_misses={d} reuse_segments={d} resident_segments={d} refresh_trials={d}", .{
            s.prompt_groups, s.prompt_underfilled, s.prompt_max_rows,   s.prompt_splits,  s.cache_hits,
            s.cache_misses,  s.reuse_segments,     s.resident_segments, s.refresh_trials,
        }) catch unreachable;
        w.print(" gpu_offload={d} gpu_archive_fences={d} request_epoch={d}", .{
            @intFromBool(s.layers[0].device), s.gpu_archive_fences, s.request,
        }) catch unreachable;
        if (s.gpu) |*x| w.print(" gpu_scores={d} gpu_pack={d} gpu_unpack={d} nonrefresh_steps={d} nonrefresh_syncs={d}", .{ x.scores, x.packs, x.unpacks, x.nonrefresh, x.nonrefresh_syncs }) catch unreachable;
        w.print(" hkv_graphs={s} target_graph_captures={d} target_graph_replays={d} drafter_graph_replays={d}", .{
            @tagName(s.graphs), s.target_graph_captures, s.target_graph_replays, s.drafter_graph_replays,
        }) catch unreachable;
        w.print(" prompt_prev_rows={d} prompt_prev_warm={d} target_capture_ns={d}", .{
            s.prompt_prev_rows, s.prompt_prev_warm, s.target_capture_ns,
        }) catch unreachable;
        for (s.target_capture_positions, 0..) |pos, i| {
            if (pos == 0) break;
            w.print(" capture_pos_{d}={d}", .{ i, pos }) catch unreachable;
        }
        return w.buffered();
    }

    /// Drain previous writers first. A failed layer makes the whole request unusable until reset.
    pub fn keep(s: *Session, stream: hip.Stream, end: usize, accepted: usize) !void {
        if (s.layers[0].device) return offload.keep(s, stream, end, accepted);
        try s.drain();
        try stream.synchronize();
        for (s.layers) |*layer| {
            if (layer.committed_len + accepted != end or accepted > layer.staged_len) return error.BadKeep;
        }
        // A failure after a preceding layer appended must not leave a readable, half-accepted suffix.
        errdefer {
            s.drain() catch {};
            stream.synchronize() catch @panic("HKV cannot fence rollback");
            for (s.layers) |*layer| layer.rewind(end - accepted) catch |err| {
                std.log.err("HKV rollback failed on layer {d} ({s})", .{ layer.id, @errorName(err) });
            };
        }
        for (s.layers) |*layer| {
            const l = layer.layout;
            const old = layer.committed_len;
            if (l.mode == .shadow) {
                const tmp = try s.gpa.alloc([256]u16, accepted);
                defer s.gpa.free(tmp);
                for (0..4) |p| {
                    try down(stream.r, st.plane(layer.base, l.cap, p, old), std.mem.sliceAsBytes(tmp));
                    for (tmp, 0..) |*v, i| {
                        const r = old % 4 + i;
                        layer.staged[r / 4][p][r % 4] = v.*;
                    }
                }
            }
            try layer.commit(accepted);
            if (!l.reduced()) continue;
            const a = l.offsets(layer.base);
            const blocks = end / 4 - old / 4;
            if (layer.call == .spec_verify and blocks != 0) {
                const offset = old / 4 * l.index_width;
                const dst = a.index + offset;
                const bytes = blocks * l.index_width;
                if (l.index_width == 132) {
                    try up(stream.r, dst, layer.index[offset..][0..bytes]);
                } else {
                    try hip.runtime.check(stream.r.api.hipMemcpyDtoDAsync(@ptrFromInt(dst), @ptrFromInt(a.raw), bytes, stream.handle));
                }
            }
            // Only complete blocks enter the ring. Incomplete rows stay with the private tail.
            var pos = @max(old / 4 * 4, end / 4 * 4 -| l.hot);
            while (pos < end / 4 * 4) {
                const n = @min(l.hot - pos % l.hot, end / 4 * 4 - pos);
                try copyPlanes(stream, a.hot, l.hot, pos % l.hot, a.stage, l.stage_rows, pos - old / 4 * 4, n);
                pos += n;
            }
        }
        try stream.synchronize();
    }
};
