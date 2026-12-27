//! Synthetic token arrays exercise both long HTTP inputs without a model or server.
const std = @import("std");
const json = @import("json");

test "HKV 1M server JSON parser accepts long token arrays" {
    for ([_]usize{ 524288, 960000 }) |n| {
        var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const prefix = "{\"max_tokens\":256,\"prompt\":[";
        const suffix = "248319]}";
        const raw = try a.alloc(u8, prefix.len + (n - 1) * 2 + suffix.len);
        @memcpy(raw[0..prefix.len], prefix);
        for (0..n - 1) |i| @memcpy(raw[prefix.len + 2 * i ..][0..2], "1,");
        @memcpy(raw[raw.len - suffix.len ..], suffix);
        const obj = (try json.parse(a, raw)).ok;
        const data = obj.get("prompt").?.array;
        try std.testing.expectEqual(n, data.len);
        try std.testing.expectEqual(256, obj.get("max_tokens").?.int64().?);
        for (data) |v| try std.testing.expect(v == .int and v.int64().? >= 0 and v.int64().? < 248320);
    }
}
