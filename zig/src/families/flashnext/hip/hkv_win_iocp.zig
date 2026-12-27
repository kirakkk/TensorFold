//! Windows cold files. One serialized owner, one private completion port, up to 64 outstanding extents.
const std = @import("std");
const w = std.os.windows;
const Handle = w.HANDLE;
const A = std.mem.Allocator;
pub const page = 4096;
pub const depth = 64;
pub const enabled = @import("builtin").os.tag == .windows;
pub const direct = 0x20000000;
const overlapped = 0x40000000;
const delete_on_close = 0x04000000;

pub const Overlapped = extern struct {
    internal: usize = 0,
    high: usize = 0,
    offset: u32,
    upper: u32,
    event: ?Handle = null,

    fn at(offset: u64) Overlapped {
        return .{ .offset = @truncate(offset), .upper = @truncate(offset >> 32) };
    }
};

test "HKV OVERLAPPED offsets at 1M and across 2 and 4 GiB" {
    for ([_]u64{ 262143 * page, 262144 * page, 262144 * 8192, 1 << 32, 10 * 262144 * 4128 }) |offset| {
        const ov = Overlapped.at(offset);
        try std.testing.expectEqual(offset, (@as(u64, ov.upper) << 32) | ov.offset);
        try std.testing.expect(ov.event == null and ov.internal == 0 and ov.high == 0);
    }
}
const Entry = extern struct { key: usize, ov: *Overlapped, internal: usize, bytes: u32 };
const Op = struct { ov: Overlapped = undefined, expected: u32 = 0 };

pub extern "kernel32" fn CreateFileW([*:0]const u16, u32, u32, ?Handle, u32, u32, ?Handle) callconv(.winapi) ?Handle;
pub extern "kernel32" fn ReadFile(Handle, [*]u8, u32, ?*u32, ?*Overlapped) callconv(.winapi) i32;
pub extern "kernel32" fn CloseHandle(Handle) callconv(.winapi) i32;
extern "kernel32" fn WriteFile(Handle, [*]const u8, u32, ?*u32, *Overlapped) callconv(.winapi) i32;
extern "kernel32" fn CreateIoCompletionPort(Handle, ?Handle, usize, u32) callconv(.winapi) ?Handle;
extern "kernel32" fn GetQueuedCompletionStatusEx(Handle, [*]Entry, u32, *u32, u32, i32) callconv(.winapi) i32;
extern "kernel32" fn CancelIoEx(Handle, ?*Overlapped) callconv(.winapi) i32;
extern "kernel32" fn VirtualAlloc(?Handle, usize, u32, u32) callconv(.winapi) ?Handle;
extern "kernel32" fn VirtualFree(Handle, usize, u32) callconv(.winapi) i32;
extern "kernel32" fn GetVolumePathNameW([*:0]const u16, [*]u16, u32) callconv(.winapi) i32;
extern "kernel32" fn GetFinalPathNameByHandleW(Handle, [*]u16, u32, u32) callconv(.winapi) u32;
extern "kernel32" fn GetVolumeNameForVolumeMountPointW([*:0]const u16, [*]u16, u32) callconv(.winapi) i32;
extern "kernel32" fn GetDiskFreeSpaceW([*:0]const u16, *u32, *u32, *u32, *u32) callconv(.winapi) i32;
extern "kernel32" fn DeviceIoControl(Handle, u32, *const anyopaque, u32, *anyopaque, u32, *u32, ?*Overlapped) callconv(.winapi) i32;
extern "kernel32" fn GetFileInformationByHandleEx(Handle, u32, *anyopaque, u32) callconv(.winapi) i32;

pub const Geometry = struct {
    logical: u32,
    physical: u32,
    source: enum { storage, file, free_space },

    pub fn alignment(g: Geometry) !usize {
        if (g.logical == 0 or g.physical == 0 or page % g.logical != 0 or page % g.physical != 0)
            return error.UnsupportedSectorSize;
        return @max(page, g.physical);
    }
};

fn storageSector(root: [*:0]const u16) ?u32 {
    var name: [64]u16 = @splat(0);
    if (GetVolumeNameForVolumeMountPointW(root, &name, name.len) == 0) return null;
    const n = std.mem.indexOfScalar(u16, &name, 0) orelse return null;
    if (n == 0 or name[n - 1] != '\\') return null;
    name[n - 1] = 0;
    const volume = CreateFileW(name[0 .. n - 1 :0], 0, 7, null, 3, 0, null) orelse return null;
    if (volume == w.INVALID_HANDLE_VALUE) return null;
    defer _ = CloseHandle(volume);
    // StorageAccessAlignmentProperty / PropertyStandardQuery, STORAGE_ACCESS_ALIGNMENT_DESCRIPTOR.
    const query = [3]u32{ 6, 0, 0 };
    var desc: [7]u32 = undefined;
    var size: u32 = 0;
    if (DeviceIoControl(volume, 0x002d1400, &query, @sizeOf(@TypeOf(query)), &desc, @sizeOf(@TypeOf(desc)), &size, null) == 0 or
        size < @sizeOf(@TypeOf(desc)) or desc[5] == 0) return null;
    return desc[5];
}

fn geometry(file: Handle) !Geometry {
    // Relative roots and directory junctions must resolve to the opened file's actual volume.
    var path: [32768:0]u16 = undefined;
    const n = GetFinalPathNameByHandleW(file, &path, path.len, 0);
    if (n == 0 or n >= path.len) return error.VolumePath;
    var root: [32768:0]u16 = undefined;
    if (GetVolumePathNameW(&path, &root, root.len) == 0) return error.VolumePath;
    var cluster: u32 = 0;
    var logical: u32 = 0;
    var free: u32 = 0;
    var total: u32 = 0;
    if (GetDiskFreeSpaceW(&root, &cluster, &logical, &free, &total) == 0) return error.VolumeGeometry;
    if (storageSector(&root)) |p| return .{ .logical = logical, .physical = p, .source = .storage };
    // FileStorageInfo exposes the effective physical sector when volume access is restricted.
    var info: [7]u32 = undefined;
    if (GetFileInformationByHandleEx(file, 16, &info, @sizeOf(@TypeOf(info))) != 0 and info[1] > 0)
        return .{ .logical = logical, .physical = @max(info[1], info[2]), .source = .file };
    return .{ .logical = logical, .physical = logical, .source = .free_space };
}

fn create(path: [*:0]const u16) !Handle {
    const handle = CreateFileW(path, 0xc0000000, 1, null, 1, direct | overlapped | delete_on_close, null) orelse
        return error.CreateColdFile;
    if (handle == w.INVALID_HANDLE_VALUE) return error.CreateColdFile;
    return handle;
}

pub const Pages = struct {
    bytes: []align(page) u8 = &.{},

    pub fn ensure(p: *Pages, size: usize) !void {
        if (size <= p.bytes.len) return;
        const mem = VirtualAlloc(null, size, 0x3000, 4) orelse return error.OutOfMemory;
        p.free();
        p.bytes = @as([*]align(page) u8, @ptrCast(@alignCast(mem)))[0..size];
    }

    pub fn free(p: *Pages) void {
        if (p.bytes.len != 0) _ = VirtualFree(p.bytes.ptr, 0, 0x8000);
        p.* = .{};
    }
};

pub const Slot = struct {
    disk: Pages = .{},
    upload: Pages = .{},
    state: enum { idle, reading_disk, ready, uploading_h2d } = .idle,
    epoch: u64 = 0,

    pub fn reserve(s: *Slot, size: usize) !void {
        if (s.state != .idle) return error.SlotBusy;
        try s.disk.ensure(size);
    }

    pub fn uploading(s: *Slot, epoch: u64) !void {
        if (s.epoch != epoch) return error.StaleEpoch;
        if (s.state != .ready) return error.SlotBusy;
        s.state = .uploading_h2d;
    }

    pub fn free(s: *Slot) void {
        if (s.state != .idle) @panic("HKV freeing a busy transfer");
        s.disk.free();
        s.upload.free();
    }
};

pub const Backend = struct {
    data: Handle,
    scale: ?Handle,
    port: Handle,
    sector: Geometry,
    width: usize,
    scales: std.ArrayList(u8) = .empty,
    scratch: Pages = .{},
    ops: [depth]Op = @splat(.{}),
    pending: usize = 0,
    peak: usize = 0,
    read_batches: u64 = 0,
    active: ?*Slot = null,
    epoch: u64 = 1,
    runs: usize = 0,
    next: usize = 0,
    ids: []const u32 = &.{},
    written: u64 = 0,
    writes: u64 = 0,
    scale_file_bytes: u64 = 0,

    pub fn init(a: A, path: []const u8, width: usize) !*Backend {
        const wide = try std.unicode.wtf8ToWtf16LeAllocZ(a, path);
        defer a.free(wide);
        const data = try create(wide);
        errdefer _ = CloseHandle(data);
        const sector = try geometry(data);
        _ = try sector.alignment();
        const port = CreateIoCompletionPort(data, null, 1, 1) orelse return error.CreatePort;
        errdefer _ = CloseHandle(port);
        var scale: ?Handle = null;
        errdefer if (scale) |f| {
            _ = CloseHandle(f);
        };
        if (width == 4128) {
            const name = try std.fs.path.join(a, &.{ std.fs.path.dirname(path).?, "kv_scale.bin" });
            defer a.free(name);
            const other = try std.unicode.wtf8ToWtf16LeAllocZ(a, name);
            defer a.free(other);
            scale = try create(other);
            _ = CreateIoCompletionPort(scale.?, port, 2, 1) orelse return error.CreatePort;
        } else if (width != 8192) return error.InvalidRecord;
        const b = try a.create(Backend);
        b.* = .{ .data = data, .scale = scale, .port = port, .sector = sector, .width = if (scale != null) page else 8192 };
        return b;
    }

    pub fn deinit(b: *Backend, a: A) void {
        b.cancel();
        _ = CloseHandle(b.data);
        if (b.scale) |f| _ = CloseHandle(f);
        _ = CloseHandle(b.port);
        b.scales.deinit(a);
        b.scratch.free();
        a.destroy(b);
    }

    fn submit(b: *Backend, f: Handle, write: bool, offset: u64, buf: []u8) !void {
        if (buf.len == 0 or buf.len > std.math.maxInt(u32) or buf.len % page != 0 or offset % page != 0 or
            @intFromPtr(buf.ptr) % page != 0) return error.BadRange;
        for (&b.ops) |*op| {
            if (op.expected != 0) continue;
            op.ov = .at(offset);
            const n: u32 = @intCast(buf.len);
            const ok = if (write) WriteFile(f, buf.ptr, n, null, &op.ov) else ReadFile(f, buf.ptr, n, null, &op.ov);
            if (ok == 0) switch (@backingInt(w.GetLastError())) {
                997 => {}, // ERROR_IO_PENDING. Synchronous success also enqueues one packet.
                38 => return error.ShortRead,
                else => return error.SubmitIo,
            };
            op.expected = n;
            b.pending += 1;
            if (!write) b.peak = @max(b.peak, b.pending);
            return;
        }
        return error.QueueFull;
    }

    fn reap(b: *Backend) !void {
        var entries: [depth]Entry = undefined;
        var n: u32 = 0;
        if (GetQueuedCompletionStatusEx(b.port, &entries, depth, &n, 0xffffffff, 0) == 0) return error.PortFailure;
        if (b.active != null) b.read_batches += 1;
        var failure: ?anyerror = null;
        // Consume the entire dequeued batch even when its first request failed.
        for (entries[0..n]) |entry| {
            const op: *Op = @fieldParentPtr("ov", entry.ov);
            if (op.expected == 0 or b.pending == 0) @panic("HKV duplicate IOCP completion");
            if (op.ov.internal != 0) {
                failure = if (@as(u32, @truncate(op.ov.internal)) == 0xc0000011) error.ShortRead else error.IoFailed;
            } else if (entry.bytes != op.expected) failure = error.ShortRead;
            op.expected = 0;
            b.pending -= 1;
        }
        if (failure) |err| return err;
    }

    pub fn cancel(b: *Backend) void {
        if (b.pending != 0) {
            _ = CancelIoEx(b.data, null);
            if (b.scale) |f| _ = CancelIoEx(f, null);
            while (b.pending != 0) b.reap() catch |err| {
                if (err == error.PortFailure) @panic("HKV cannot prove IOCP drain");
            };
        }
        if (b.active) |slot| slot.state = .idle;
        b.active = null;
        b.ids = &.{};
    }

    fn writeAll(b: *Backend, f: Handle, offset: u64, buf: []u8) !void {
        errdefer b.cancel();
        try b.submit(f, true, offset, buf);
        try b.reap();
        b.written += buf.len;
        b.writes += 1;
    }

    pub fn append(b: *Backend, a: A, first: usize, records: []const u8) !void {
        if (b.active != null) return error.SlotBusy;
        const stride = b.width + @as(usize, if (b.scale != null) 32 else 0);
        const count = records.len / stride;
        if (count == 0) return;
        const last = first + count;
        if (b.scale != null) try b.scales.resize(a, last * 32);
        errdefer if (b.scale != null) b.scales.shrinkRetainingCapacity(first * 32);
        try b.scratch.ensure(@min(count, 256) * b.width);
        var i: usize = 0;
        while (i < count) {
            const n = @min(count - i, b.scratch.bytes.len / b.width);
            const buf = b.scratch.bytes[0 .. n * b.width];
            if (b.scale != null) {
                for (i..i + n, 0..) |j, k| {
                    const src = records[j * stride ..][0..4128];
                    @memcpy(buf[k * page ..][0..page], src[0..page]);
                    @memcpy(b.scales.items[(first + j) * 32 ..][0..32], src[page..]);
                }
            } else @memcpy(buf, records[i * stride ..][0..buf.len]);
            try b.writeAll(b.data, (first + i) * b.width, buf);
            i += n;
        }
        if (b.scale) |f| {
            for (first / 128..last / 128) |p| {
                const buf = b.scratch.bytes[0..page];
                @memcpy(buf, b.scales.items[p * page ..][0..page]);
                try b.writeAll(f, p * page, buf);
                b.scale_file_bytes = @max(b.scale_file_bytes, (p + 1) * page);
            }
        }
    }

    pub fn rewind(b: *Backend, keep: usize, epoch: u64) void {
        b.cancel();
        b.epoch = epoch;
        if (b.scale != null) b.scales.shrinkRetainingCapacity(keep * 32);
    }

    fn fill(b: *Backend) !void {
        while (b.next < b.ids.len and b.pending < depth) {
            const i = b.next;
            var j = i + 1;
            while (j < b.ids.len and b.ids[j] - b.ids[j - 1] == 1 and
                j - i < std.math.maxInt(u32) / b.width) j += 1;
            const buf = b.active.?.disk.bytes[i * b.width .. j * b.width];
            try b.submit(b.data, false, @as(u64, b.ids[i]) * b.width, buf);
            b.next = j;
            b.runs += 1;
        }
    }

    /// Borrow the sorted IDs and aligned destination until finish or cancel.
    pub fn start(b: *Backend, slot: *Slot, epoch: u64, ids: []const u32) !void {
        if (b.epoch != epoch) return error.StaleEpoch;
        if (b.active != null or slot.state != .idle) return error.SlotBusy;
        if (ids.len == 0) return error.BadRange;
        for (ids[1..], ids[0 .. ids.len - 1]) |id, prev| if (id <= prev) return error.InvalidSelection;
        try slot.reserve(try std.math.mul(usize, ids.len, b.width));
        slot.epoch = epoch;
        slot.state = .reading_disk;
        b.active = slot;
        b.ids = ids;
        b.next = 0;
        b.runs = 0;
        errdefer b.cancel();
        try b.fill();
    }

    pub fn finish(b: *Backend, slot: *Slot, epoch: u64) !usize {
        if (b.active != slot or slot.state != .reading_disk) return error.StaleEpoch;
        errdefer b.cancel();
        if (slot.epoch != epoch) return error.StaleEpoch;
        while (b.pending != 0) {
            try b.reap();
            try b.fill();
        }
        slot.state = .ready;
        b.active = null;
        b.ids = &.{};
        return b.runs;
    }

    pub fn record(b: *const Backend, slot: *const Slot, i: usize, id: u32, dst: []u8) !void {
        if (slot.epoch != b.epoch) return error.StaleEpoch;
        if (slot.state != .ready) return error.SlotBusy;
        @memcpy(dst[0..b.width], slot.disk.bytes[i * b.width ..][0..b.width]);
        if (b.scale != null) @memcpy(dst[page..], b.scales.items[@as(usize, id) * 32 ..][0..32]);
    }
};
