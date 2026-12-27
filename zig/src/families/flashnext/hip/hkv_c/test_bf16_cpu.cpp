// CPU-only differential test for the BF16 kernel bodies. See verify_bf16.py.
#include <coroutine>
#include <cstdlib>
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>
#include "hkv_policy.hpp"

using namespace hkv;
using std::min;
using std::max;
struct Dim { u32 x, y; };
static Dim threadIdx{}, blockIdx{};
struct Lane {
    struct promise_type {
        Lane get_return_object() { return {std::coroutine_handle<promise_type>::from_promise(*this)}; }
        std::suspend_always initial_suspend() { return {}; }
        std::suspend_always final_suspend() noexcept { return {}; }
        void return_void() {}
        void unhandled_exception() { std::abort(); }
    };
    std::coroutine_handle<promise_type> h;
};
static std::suspend_always barrier() { return {}; }

struct Scan {
    static inline u32 next[257], sum[257];
    u32& total;
    Scan(u32 value, u32& result) : total(result) {
        const u32 i = threadIdx.x;
        next[i+1] = next[i] + value;
        if (i == 255) std::memcpy(sum, next, sizeof(sum));
    }
    bool await_ready() { return false; }
    void await_suspend(std::coroutine_handle<>) {}
    u32 await_resume() { total = sum[256]; return sum[threadIdx.x]; }
};
static u32 prefix256(u32, u32&) { std::abort(); }
static u32 __float_as_uint(float x) { u32 v; std::memcpy(&v, &x, 4); return v; }
static void atomicExch(u32* x, u32 v) { *x = v; }
static void atomicOr(u32* x, u32 v) { *x |= v; }
static void atomicAdd(u32* x, u32 v) { *x += v; }
static float __shfl_xor(float, int, int) { std::abort(); }
static u32 __shfl(u32, int, int) { std::abort(); }
template<int N> static void pack_vector(float, byte*, byte*) { std::abort(); }
// Only component 0 of head 0 is nonzero. Other lanes have exactly zero contribution.
static float wave_sum(float x) { assert(threadIdx.x % 32 == 0 || x == 0); return x; }
#define __device__
#define __global__
#define __launch_bounds__(n)
#define __shared__ static
#define __syncthreads() std::abort()
#include "kernel_host.hpp"

static HkvParams p;
using Fn = void (*)(HkvParams);
static void launch(Fn fn, u32 nx, u32 ny = 1, u32 threads = 256) {
    for (blockIdx.y = 0; blockIdx.y < ny; ++blockIdx.y)
        for (blockIdx.x = 0; blockIdx.x < nx; ++blockIdx.x)
            for (threadIdx.x = 0; threadIdx.x < threads; ++threadIdx.x) fn(p);
}
static void collective(Lane (*fn)(HkvParams), u32 rows) {
    for (blockIdx.x = 0; blockIdx.x < rows; ++blockIdx.x) {
        Lane lanes[256];
        for (auto& lane : lanes) lane = fn(p);
        while (!lanes[0].h.done()) {
            for (threadIdx.x = 0; threadIdx.x < 256; ++threadIdx.x) {
                auto h = lanes[threadIdx.x].h;
                assert(!h.done());
                h.resume();
            }
        }
        for (auto lane : lanes) { assert(lane.h.done()); lane.h.destroy(); }
    }
}

constexpr u32 max_rows = 4112, stride = 2112 * 4 + 2 * 1028;
using Plane = u16[256];
static Plane original[max_rows][4], stage[4][12], hot[4][512], slot[4][stride];
static u16 raw[12][128], pooled[3][128], idx[8][640], values[8][512];
static float keys[8][512], queries[8][512], scores[8 * max_rows / 4];
static byte index_data[max_rows / 4][256], trial[3][256], cold[max_rows / 4][8192], upload[512][8192];
static u32 blocks[2113], winners[8][512], members[max_rows / 4];
static int ids[8][4228], counts[8], listed[8];
static u32 cases, checked, remaps, kept;
struct View {
    int n;
    u32 ids[512];
    Plane kv[2051][4];
};
static View single[11];

static float key(u32 b) { return float(1 + (b * 13) % 19); }
static void evaluate(u32 pos, u32 rows, u32 split) {
    const u32 first = pos / 4, start = 4 * first, end = pos + rows;
    p = {};
    p.stage = &stage[0][0][0]; p.raw = &raw[0][0]; p.hot = &hot[0][0][0]; p.slot = &slot[0][0][0];
    p.pooled = &pooled[0][0]; p.trial = &trial[0][0]; p.index = &index_data[0][0];
    p.keys = &keys[0][0]; p.values = &values[0][0]; p.idx = &idx[0][0]; p.query = &queries[0][0];
    p.scores = ::scores; p.winners = &winners[0][0]; p.blocks = blocks; p.members = members;
    p.ids = &ids[0][0]; p.counts = counts; p.listed = listed;
    p.pos = pos; p.rows = rows; p.stage_rows = 12; p.hot_rows = 512; p.stride = stride;
    p.index_bytes = 256; p.record_bytes = 8192; p.pitch = 4228;
    p.grouped = 3; p.take = 512; p.ranked = first; p.width = end / 4;
    std::memset(index_data, 0, sizeof(index_data));
    std::memset(stage, 0x55, sizeof(stage));
    std::memset(trial, 0x66, sizeof(trial));
    for (u32 b = 0; b < first; ++b) put16(index_data[b], bf(key(b)));
    for (u32 t = start - 512; t < pos; ++t) {
        for (u32 h = 0; h < 4; ++h)
            std::memcpy(t < start ? hot[h][t % 512] : stage[h][t - start], original[t][h], sizeof(Plane));
        if (t >= start) std::fill_n(raw[t - start], 128, u16(t));
    }
    for (u32 r = 0; r < rows; ++r) {
        const u32 t = pos + r;
        for (u32 d = 0; d < 512; ++d) {
            keys[r][d] = fp(original[t][d / 256][d % 256]);
            values[r][d] = original[t][2 + d / 256][d % 256];
        }
        std::fill_n(idx[r] + 512, 128, u16(t));
        queries[r][0] = t % 3 ? 1.f : 0.f; // ties, all-zero rows and winner changes
    }
    launch(hkv_stage_kv_idx_kernel, rows);
    for (u32 i = 0; i < end - start; ++i)
        for (u16 v : raw[i]) assert(v == i + start);
    // Native poolStrided is outside this test. Use the same synthetic absolute block key on both sides.
    for (u32 b = first; b < end / 4; ++b) pooled[b - first][0] = bf(key(b));
    launch(hkv_pack_index_kernel, end / 4 - first, 1, 128);
    std::fill_n(::scores, rows * p.width, 1e10f);
    const bool dense = end <= 2048;
    if (!dense) {
        launch(hkv_score_blocks_kernel, (p.width + 7) / 8, rows);
        collective(hkv_top_kernel, rows);
    } else {
        p.ranked = 0;
        for (u32 t = 0; t < start; ++t)
            for (u32 h = 0; h < 4; ++h) std::memcpy(slot[h][t], original[t][h], sizeof(Plane));
    }
    for (p.begin = 0; p.begin < rows; p.begin += p.length) {
        p.length = min(split, rows - p.begin);
        if (!dense) collective(hkv_question_union_kernel, 1);
        p.history = 0;
        while (!dense && p.history < 2113 && blocks[p.history] != UINT32_MAX) {
            assert(blocks[p.history] < first && (!p.history || blocks[p.history-1] < blocks[p.history]));
            ++p.history;
        }
        p.count = p.history;
        p.skip = 0;
        while (p.skip < p.count && blocks[p.skip] < first - 128) ++p.skip;
        p.records = &upload[0][0];
        for (p.offset = 0; p.offset < p.skip; p.offset += 512) {
            const u32 n = min(512u, p.skip - p.offset);
            for (u32 i = 0; i < n; ++i) std::memcpy(upload[i], cold[blocks[p.offset+i]], 8192);
            launch(hkv_unpack_int8_to_bf16_kernel, n, 16);
        }
        const u32 stop = pos + p.begin + p.length;
        p.used = ((pos + p.begin) / 4 - first) * 4;
        if (dense) p.skip = first;
        const u32 size = 4 * (p.count + stop / 4 - p.ranked) + stop - start - p.used;
        assert(size <= stride);
        launch(hkv_gather_kernel, size - 4 * p.skip, 4);
        launch(dense ? hkv_build_nonrefresh_ids_kernel : hkv_rerank_ids_kernel, p.length);
        for (u32 r = 0; r < p.length; ++r) {
            const u32 t = pos + p.begin + r, visible = (t + 1) / 4;
            std::vector<u32> want(visible);
            std::iota(want.begin(), want.end(), 0);
            if (t % 3) std::stable_sort(want.begin(), want.end(), [](u32 a, u32 b) { return key(a) > key(b); });
            want.resize(min(visible, 512u));
            std::sort(want.begin(), want.end());
            assert(listed[r] == 1 && counts[r] == int(4 * want.size() + (t + 1) % 4));
            auto& ref = single[t % 11];
            if (rows == 1) ref.n = counts[r];
            assert(counts[r] == ref.n);
            for (u32 i = 0; i < 512; ++i) {
                const auto id = dense ? (i < visible ? i : UINT32_MAX) : winners[p.begin+r][i];
                assert(id == (i < want.size() ? want[i] : UINT32_MAX));
                if (rows == 1) ref.ids[i] = id;
                assert(id == ref.ids[i]);
            }
            for (int i = 0; i < counts[r]; ++i) {
                const u32 src = u32(i) / 4 < want.size() ? want[i/4] * 4 + i%4 : visible * 4 + i%4;
                const int at = ids[r][i];
                assert(at >= 0 && u32(at) < size && src <= t);
                remaps += at != i;
                for (u32 h = 0; h < 4; ++h) {
                    assert(std::memcmp(slot[h][at], original[src][h], sizeof(Plane)) == 0);
                    if (rows == 1) std::memcpy(ref.kv[i][h], slot[h][at], sizeof(Plane));
                    assert(std::memcmp(ref.kv[i][h], slot[h][at], sizeof(Plane)) == 0);
                }
                ++checked;
            }
        }
    }
    // Every possible accepted prefix. Restore the private stage between independent cuts.
    static decltype(stage) backup;
    static decltype(raw) raw_copy;
    std::memcpy(backup, stage, sizeof(stage));
    std::memcpy(raw_copy, raw, sizeof(raw));
    for (u32 keep = 0; keep <= rows; ++keep) {
        std::memcpy(stage, backup, sizeof(stage));
        std::memcpy(raw, raw_copy, sizeof(raw));
        p.count = (pos + keep) / 4 - first;
        p.records = &upload[0][0];
        launch(hkv_pack_committed_blocks_kernel, p.count, 16);
        const u32 tail = (pos + keep) % 4;
        if (p.count) launch(hkv_keep_tail_kernel, tail);
        for (u32 i = 0; i < p.count; ++i) {
            assert(std::memcmp(upload[i], cold[first + i], 8192) == 0);
            assert(get16(index_data[first + i]) == bf(key(first + i)));
        }
        for (u32 i = 0; i < 4 * p.count + tail; ++i) {
            for (u32 h = 0; h < 4; ++h)
                assert(std::memcmp(i < 4 * p.count ? hot[h][(start+i) % 512] : stage[h][i % 4],
                                   original[start+i][h], sizeof(Plane)) == 0);
            if (i >= 4 * p.count) for (u16 v : raw[i % 4]) assert(v == start + i);
        }
        ++kept;
    }
    ++cases;
}

int main() {
    for (u32 t = 0; t < max_rows; ++t)
        for (u32 h = 0; h < 4; ++h) {
            for (u32 i = 0; i < 256; ++i) original[t][h][i] = u16(0x2000 + ((t + 4120*h + 17*i) % 20000));
            std::memcpy(cold[t/4] + (4*h + t%4) * sizeof(Plane), original[t][h], sizeof(Plane));
        }
    // Every window is compared to the same independent per-row oracle as its S=1 steps.
    // Include last input positions 3669 and 3681 for unaligned sequence boundaries.
    for (u32 base : {2044u, 2048u, 3616u, 3668u, 3680u, 4092u}) {
        for (u32 j = 0; j < 11; ++j) evaluate(base+j, 1, 1);
        for (u32 j = 0; j < 4; ++j)
            for (u32 width = 2; width <= 8; ++width) {
                evaluate(base+j, width, width);
                evaluate(base+j, width, 2);
            }
    }
    assert(remaps && cases == 402);
    std::printf("PASS BF16 CPU simulation S=1..8 cases=%u cuts=%u token_views=%u remapped_slots=%u\n",
                cases, kept, checked, remaps);
}
