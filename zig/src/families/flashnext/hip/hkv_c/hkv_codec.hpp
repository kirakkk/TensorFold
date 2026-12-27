#pragma once
#include "hkv_abi.h"
#include <math.h>
#include <stddef.h>

#ifdef __HIP__
#define HKV_HD __host__ __device__ inline
#else
#define HKV_HD inline
#endif

namespace hkv {
using u16 = uint16_t;
using u32 = uint32_t;
using byte = unsigned char;

HKV_HD float fp(u16 b) {
    const u32 u = u32(b) << 16;
    float v;
    __builtin_memcpy(&v, &u, 4);
    return v;
}

HKV_HD u16 bf(float f) {
    u32 u;
    __builtin_memcpy(&u, &f, 4);
    return u16((u + 0x7fffu + ((u >> 16) & 1)) >> 16);
}

HKV_HD u16 get16(const byte* p) {
    return u16(p[0] | (u32(p[1]) << 8));
}
HKV_HD void put16(byte* p, u16 a) {
    p[0] = byte(a);
    p[1] = byte(a >> 8);
}

// Positive finite half with RNE. The minimum subnormal is representable in FP32 even for a zero vector.
HKV_HD u16 scale_bits(float peak) {
    const float x = fminf(65504.f, fmaxf(0x1p-24f, peak / 127.f));
    if (x < 0x1p-14f) return u16(nearbyintf(x * 0x1p24f));
    u32 u;
    __builtin_memcpy(&u, &x, 4);
    return u16(((u - 0x38000000u) + 0xfffu + ((u >> 13) & 1)) >> 13);
}

HKV_HD float scale(u16 b) {
    if (b < 1024) return float(b) * 0x1p-24f;
    const u32 u = (u32(b) << 13) + 0x38000000u;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

HKV_HD byte quant(float x, float s) {
    return byte(int(nearbyintf(fminf(127.f, fmaxf(-127.f, x / s)))));
}

HKV_HD float dequant(byte x, float s) {
    return float(x >= 128 ? int(x) - 256 : int(x)) * s;
}

inline bool kv_size(u32 n) {
    return n == HKV_KV_BF16 || n == HKV_KV_INT8;
}
inline bool idx_size(u32 n) {
    return n == HKV_IDX_BF16 || n == HKV_IDX_INT8;
}

inline bool valid(const hkv_qwen_pack_t* p) {
    return p && p->k && p->v && p->records && p->blocks && kv_size(p->record_bytes) && p->cap <= INT32_MAX &&
           p->blocks <= p->cap / 4;
}

inline bool valid(const hkv_qwen_index_t* p) {
    return p && p->records && p->blocks && idx_size(p->record_bytes) &&
           uint64_t(p->first_block) + p->blocks <= INT32_MAX / 4 &&
           (p->pooled || (p->raw && p->weight && p->stride >= 128 && p->theta > 0 && p->eps > 0));
}

HKV_HD const u16* vector_ptr(const hkv_qwen_pack_t& p, u32 b, u32 i) {
    return (i < 8 ? p.k : p.v) + (size_t((i / 4) % 2) * p.cap + b * 4 + i % 4) * 256;
}

HKV_HD float mean(const hkv_qwen_index_t& p, u32 b, u32 d) {
    float x = 0;
    for (int j = 0; j < 4; ++j) x += fp(p.raw[(size_t(b) * 4 + j) * p.stride + d]);
    return fp(bf(x * .25f));
}

HKV_HD u16 rotate(const float* x, u32 d, u32 pos, float theta) {
    if (d >= 64) return bf(x[d]);
    const u32 f = d % 32;
    const float ang = float(pos) * (1.f / powf(theta, float(f) / 32.f));
    const float c = cosf(ang), s = sinf(ang);
    return bf(d < 32 ? x[f] * c - x[f + 32] * s : x[f] * s + x[f + 32] * c);
}

HKV_HD float key(const hkv_qwen_query_t& p, u32 b, u32 d) {
    const auto* r = static_cast<const byte*>(p.index) + size_t(b) * p.index_bytes;
    if (p.index_bytes == HKV_IDX_BF16) return fp(get16(r + 2 * d));
    return dequant(r[d], scale(get16(r + 128)));
}

inline int check(const hkv_qwen_compact_t* p) {
    if (!p || !p->rows || !p->id_stride || !p->abs_ids || !p->abs_counts || !p->k || !p->v || !p->local_ids ||
        !p->counts || !p->sparse || !p->status || !kv_size(p->record_bytes) ||
        (p->unique_blocks && (!p->cold || !p->cold_blocks)) ||
        (p->hot_rows && (!p->hot_k || !p->hot_v || p->hot_rows > p->hot_cap)) ||
        (p->tail_rows && (!p->tail_k || !p->tail_v)))
        return HKV_INVALID;
    if (uint64_t(p->offset) + p->rows > INT32_MAX || p->cap > INT32_MAX || p->id_stride > INT32_MAX ||
        uint64_t(p->hot_first) + p->hot_rows > INT32_MAX || uint64_t(p->tail_first) + p->tail_rows > INT32_MAX)
        return HKV_RANGE;
    return uint64_t(p->unique_blocks) * 4 + p->hot_rows + p->tail_rows > p->cap ? HKV_CAPACITY : HKV_OK;
}

HKV_HD int local_id(const hkv_qwen_compact_t& p, u32 row, size_t i) {
    const u32 pos = u32(p.abs_ids[i]);
    if (pos > p.offset + row) return -1;
    const u32 base = p.unique_blocks * 4;
    if (pos - p.tail_first < p.tail_rows) return int(base + p.hot_rows + (pos - p.tail_first));
    if (pos - p.hot_first < p.hot_rows) return int(base + (pos - p.hot_first));
    const u32 b = pos / 4;
    u32 lo = 0, hi = p.unique_blocks;
    if (p.remap)
        lo = p.remap[i];
    else
        while (lo < hi) {
            u32 mid = lo + (hi - lo) / 2;
            if (p.cold_blocks[mid] < b)
                lo = mid + 1;
            else
                hi = mid;
        }
    return lo < p.unique_blocks && p.cold_blocks[lo] == b ? int(lo * 4 + pos % 4) : -1;
}

// One output coordinate shared between the CPU oracle and the device gather.
HKV_HD void materialize(const hkv_qwen_compact_t& p, u32 t, u32 h, u32 d, bool v) {
    u16 x;
    const u32 cold_rows = p.unique_blocks * 4;
    if (t < cold_rows) {
        const auto* r = static_cast<const byte*>(p.cold) + size_t(t / 4) * p.record_bytes;
        const u32 vec = (v ? 8 : 0) + h * 4 + t % 4, i = vec * 256 + d;
        x = p.record_bytes == HKV_KV_BF16 ? get16(r + 2 * i) : bf(dequant(r[i], scale(get16(r + 4096 + 2 * vec))));
    } else if (t - cold_rows < p.hot_rows) {
        const u32 slot = (p.hot_first + (t - cold_rows)) % p.hot_cap;
        x = (v ? p.hot_v : p.hot_k)[(size_t(h) * p.hot_cap + slot) * 256 + d];
    } else {
        const u32 slot = t - cold_rows - p.hot_rows;
        x = (v ? p.tail_v : p.tail_k)[(size_t(h) * p.tail_rows + slot) * 256 + d];
    }
    (v ? p.v : p.k)[(size_t(h) * p.cap + t) * 256 + d] = x;
}
} // namespace hkv
