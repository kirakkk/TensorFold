//! Modified by kirakkk for the Windows HIP toolchain. See NOTICE.
const std = @import("std");
const builtin = @import("builtin");

/// Some HIP SDKs ship only `hipcc.bat`, which CreateProcess cannot start: run it through `cmd /c call`.
pub fn hipccRun(b: *std.Build, hipcc: []const u8, args: []const []const u8) *std.Build.Step.Run {
    // The Windows hipcc driver splits --rocm-path at spaces when forwarding to Clang.
    if (builtin.os.tag == .windows and std.mem.eql(u8, args[0], "--genco") and
        std.ascii.eqlIgnoreCase(std.fs.path.basename(hipcc), "hipcc.exe"))
    {
        if (std.fs.path.dirname(hipcc)) |bin| {
            const clang = b.pathJoin(&.{ bin, "clang.exe" });
            if (std.Io.Dir.accessAbsolute(b.graph.io, clang, .{})) |_| {
                // Match hipcc's default optimization. Later per-group -O2 or -O3 flags take precedence.
                const run = b.addSystemCommand(&.{ clang, "--cuda-device-only", "-x", "hip", "-O3" });
                run.addArgs(args[1..]);
                return run;
            } else |_| {}
        }
    }
    const bat = builtin.os.tag == .windows and std.mem.endsWith(u8, hipcc, ".bat");
    const run = if (bat)
        b.addSystemCommand(&.{ "cmd", "/c", "call" })
    else
        b.addSystemCommand(&.{hipcc});
    if (bat) run.addArg(hipcc);
    run.addArgs(args);
    return run;
}
/// The HIP compiler: `-Dhipcc`, then `HIP_PATH`/`ROCM_PATH`'s bin or PATH (`hipcc.exe` first on Windows).
pub fn resolveHipcc(b: *std.Build, given: ?[]const u8) []const u8 {
    if (given) |path| return b.findProgram(.{ .names = &.{path} }) orelse path;
    const names: []const []const u8 = if (builtin.os.tag == .windows)
        &.{ "hipcc.exe", "hipcc.bat", "hipcc" }
    else
        &.{"hipcc"};
    for ([_][]const u8{ "HIP_PATH", "ROCM_PATH" }) |root| {
        const root_path = b.graph.environ_map.get(root) orelse continue;
        for ([_][]const u8{ "hipcc.exe", "hipcc.bat" }) |name| {
            const candidate = b.pathResolve(&.{ root_path, "bin", name });
            if (std.Io.Dir.accessAbsolute(b.graph.io, candidate, .{})) |_| return candidate else |_| {}
        }
    }
    return b.findProgram(.{ .names = names }) orelse names[0];
}
/// The Windows HIP SDK places bitcode under the SDK root. Unix packages may use the LLVM subtree.
pub fn deviceLib(b: *std.Build, compiler: []const u8) ?[]const u8 {
    const bin = std.fs.path.dirname(compiler) orelse return null;
    for ([_][]const u8{ "amdgcn/bitcode", "lib/llvm/amdgcn/bitcode" }) |suffix| {
        const path = b.pathResolve(&.{ bin, "..", suffix });
        std.Io.Dir.accessAbsolute(b.graph.io, b.pathJoin(&.{ path, "ocml.bc" }), .{}) catch continue;
        return path;
    }
    return null;
}
