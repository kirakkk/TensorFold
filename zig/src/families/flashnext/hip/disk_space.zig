//! Free space for Linux tier admission. Other hosts report an unknown limit.
const std = @import("std");

const LinuxStatfs = extern struct {
    f_type: isize,
    f_bsize: isize,
    f_blocks: u64,
    f_bfree: u64,
    f_bavail: u64,
    f_files: u64,
    f_ffree: u64,
    f_fsid: [2]i32,
    f_namelen: isize,
    f_frsize: isize,
    f_flags: isize,
    f_spare: [4]isize,
};

pub fn available(dir: []const u8) u64 {
    if (@import("builtin").os.tag != .linux) return std.math.maxInt(u64);
    var path_buf: [192]u8 = @splat(0);
    if (dir.len >= path_buf.len) return 0;
    @memcpy(path_buf[0..dir.len], dir);
    var st: LinuxStatfs = undefined;
    const rc = std.os.linux.syscall2(.statfs, @intFromPtr(&path_buf), @intFromPtr(&st));
    if (std.os.linux.errno(rc) != .SUCCESS) return 0;
    const unit: u64 = if (st.f_frsize > 0) @intCast(st.f_frsize) else if (st.f_bsize > 0) @intCast(st.f_bsize) else 4096;
    return st.f_bavail *| unit;
}
