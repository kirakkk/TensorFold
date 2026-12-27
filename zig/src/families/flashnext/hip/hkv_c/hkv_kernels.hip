// The standalone kernels and the named module entry points share the same codec and wave32 arithmetic.
#include "hkv_gpu.hip"
#include "../../../../../kernels/hip/flashnext/index_pool.hpp"

// Passed by value. See Params in hkv_gpu_bridge.zig. All offsets and strides count rows or blocks.
struct HkvParams {
    u16 *stage, *raw, *hot, *slot, *pooled;
    byte *index, *trial, *records;
    const float *keys;
    const u16 *values, *idx;
    const float *query;
    float *means, *scores;
    u32 *blocks, *winners, *members, *extra;
    int *ids, *counts, *listed;
    u32 pos, rows, stage_rows, hot_rows, stride, index_bytes, pitch, begin, length;
    u32 record_bytes, count, cold, skip, ranked, width, take, grouped, history, minimum, used, offset, tail;
    // Resident graphs read the complete block count at refresh from dev_pos[rows], even off-grid.
    const u32 *dev_pos;
    const float *ik_norm;
    float theta, eps;
    u32 rotary, reserved;
};
static_assert(sizeof(HkvParams) == 288 && offsetof(HkvParams, pos) == 168 && offsetof(HkvParams, dev_pos) == 256);

#define HKV_ENTRY(name) extern "C" __global__ void __launch_bounds__(256) hkv_##name##_kernel(HkvParams p)
namespace {
__device__ u16* vec(u16* base, u32 plane, u32 stride, u32 row) {
    return base + (size_t(plane) * stride + row) * 256;
}

// Quantize per head and token, leaving the BF16 stage intact for rejected or partial blocks.
__device__ u16 round_trip(u16 src, byte* record, u32 vector) {
    const u32 d = threadIdx.x;
    const float x = fp(src);
    float peak = fabsf(x);
    for (int i = 16; i; i /= 2) peak = fmaxf(peak, __shfl_xor(peak, i, 32));
    __shared__ float partial[8];
    if (!(d % 32)) partial[d / 32] = peak;
    __syncthreads();
    peak = partial[d % 8];
    for (int i = 4; i; i /= 2) peak = fmaxf(peak, __shfl_xor(peak, i, 32));
    const u16 bits = scale_bits(peak);
    const float s = scale(bits);
    const byte q = quant(x, s);
    if (record) {
        if (!d) put16(record + 4096 + 2 * vector, bits);
        record[vector * 256 + d] = q;
    }
    return bf(dequant(q, s));
}
}

HKV_ENTRY(stage_kv_idx) {
    if (p.dev_pos) p.pos = p.dev_pos[0];
    const u32 r = blockIdx.x, d = threadIdx.x, at = p.pos % 4 + r;
    if (d < 128) p.raw[at * 128 + d] = p.idx[r * 640 + 512 + d];
    for (u32 h = 0; h < 2; ++h) {
        const u32 i = r * 512 + h * 256 + d;
        vec(p.stage, h, p.stage_rows, at)[d] = bf(p.keys[i]);
        vec(p.stage, h + 2, p.stage_rows, at)[d] = p.values[i];
    }
}

// poolStrided supplies the same normalized, globally rotated BF16 values as the native model.
HKV_ENTRY(pack_index) {
    const u32 b = blockIdx.x, d = threadIdx.x;
    if (p.dev_pos) {
        const u32 pos = p.dev_pos[0];
        if (b >= (pos % 4 + p.rows) / 4) return;
        // Use the same 256 threads, reductions, rounding and global RoPE as tf_fn_idx_pool_strided.
        __shared__ float scratch[8], normed[256];
        fn_idx_pool_block(p.raw, b * 4, 128, 0, p.pooled, b, p.ik_norm, 2, pos / 4 + b,
                          128, 4, p.rotary, p.theta, p.eps, scratch, normed);
        __syncthreads();
    }
    const u16 x = d < 128 ? p.pooled[128 * b + d] : 0;
    auto* dest = p.trial + size_t(b) * p.index_bytes;
    if (p.index_bytes == 256) {
        if (d < 128) put16(dest + 2 * d, x);
    } else {
        pack_vector<128>(fp(x), dest, dest + 128);
        if (!d) put16(dest + 130, 0);
    }
}

HKV_ENTRY(pack_committed_blocks) {
    const u32 b = blockIdx.x, v = blockIdx.y, d = threadIdx.x;
    const u32 row = b * 4 + v % 4, abs = (p.pos / 4 + b) * 4 + v % 4;
    const u16 x = vec(p.stage, v / 4, p.stage_rows, row)[d];
    const u16 y = p.record_bytes == 4128 ? round_trip(x, p.records + size_t(b) * 4128, v) : x;
    if (p.record_bytes == 8192) put16(p.records + size_t(b) * 8192 + (v * 256 + d) * 2, x);
    // When a long prompt wraps more than once, only the last visit may write this ring slot.
    if (row + p.hot_rows >= p.count * 4) vec(p.hot, v / 4, p.hot_rows, abs % p.hot_rows)[d] = y;
    if (!v && d < p.index_bytes)
        p.index[size_t(p.pos / 4 + b) * p.index_bytes + d] = p.trial[size_t(b) * p.index_bytes + d];
}

// Source and destination blocks are disjoint. A zero-block keep needs no kernel at all.
HKV_ENTRY(keep_tail) {
    const u32 i = blockIdx.x, d = threadIdx.x, src = p.count * 4 + i;
    if (d < 128) p.raw[i * 128 + d] = p.raw[src * 128 + d];
    for (u32 h = 0; h < 4; ++h)
        vec(p.stage, h, p.stage_rows, i)[d] = vec(p.stage, h, p.stage_rows, src)[d];
}

HKV_ENTRY(unpack_int8_to_bf16) {
    const u32 b = blockIdx.x, v = blockIdx.y, d = threadIdx.x;
    const byte* r = p.records + size_t(b) * p.record_bytes;
    const u32 i = v * 256 + d;
    vec(p.slot, v / 4, p.stride, (p.offset + b) * 4 + v % 4)[d] =
        p.record_bytes == 8192 ? get16(r + 2 * i) : bf(dequant(r[i], scale(get16(r + 4096 + v * 2))));
}

// Append a contiguous suffix and unrounded causal tails after the ranked cold slots.
HKV_ENTRY(gather) {
    if (p.dev_pos) {
        p.pos = p.dev_pos[0];
        p.ranked = p.dev_pos[p.rows];
        const u32 full = (p.pos + p.rows) / 4 - p.ranked;
        // The grid spans the longest suffix and raw tail allowed by this refresh interval.
        if (blockIdx.x >= 4 * full + p.pos % 4 + p.rows) return;
    }
    const u32 j = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const u32 end = p.pos + p.begin + p.length;
    const u32 suffix = end / 4 - p.ranked, base = p.count + suffix;
    const u32 target = p.skip * 4 + j;
    u16 x;
    if (target < base * 4) {
        const u32 t = target / 4;
        const u32 b = t < p.count ? p.blocks[t] : p.ranked + t - p.count;
        if (b < p.pos / 4)
            x = vec(p.hot, h, p.hot_rows, (b * 4 + j % 4) % p.hot_rows)[d];
        else {
            const u32 row = (b - p.pos / 4) * 4 + j % 4;
            const u16 raw = vec(p.stage, h, p.stage_rows, row)[d];
            x = p.record_bytes == 8192 ? raw : round_trip(raw, nullptr, 0);
        }
    } else {
        x = vec(p.stage, h, p.stage_rows, target - base * 4 + p.used)[d];
    }
    vec(p.slot, h, p.stride, target)[d] = x;
}

// The workset prefix is materialized in chronological order. No host-built counts or tail IDs.
HKV_ENTRY(build_nonrefresh_ids) {
    if (p.dev_pos) {
        p.pos = p.dev_pos[0];
        p.ranked = p.dev_pos[p.rows];
    }
    const u32 r = blockIdx.x, end = p.pos + p.begin + r + 1, d = threadIdx.x;
    const u32 full = p.count + end / 4 - p.ranked;
    const u32 tail = 4 * (p.count + (p.pos + p.begin + p.length) / 4 - p.ranked + end / 4 - p.pos / 4) - p.used;
    int* dst = p.ids + size_t(r) * p.pitch;
    for (u32 i = d; i < full; i += 256) {
        const u32 b = i < p.count ? p.blocks[i] : p.ranked + i - p.count;
        // Derive suffix offsets from absolute blocks. Prefix numbers are already compact.
        const u32 local = i < p.count ? i : p.count + b - p.ranked;
        for (u32 j = 0; j < 4; ++j) dst[4 * i + j] = b < end / 4 ? int(4 * local + j) : -1;
    }
    if (d < end % 4) dst[4 * full + d] = tail + d;
    if (!d) {
        p.counts[r] = 4 * full + end % 4;
        p.listed[r] = 1;
    }
}

#include "hkv_rank.hpp"
