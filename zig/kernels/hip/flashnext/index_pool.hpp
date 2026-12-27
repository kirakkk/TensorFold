#pragma once

#include "block_sum.hpp"

namespace {

// Block b's rotary position for pair f: its first row, or past an image's M-RoPE rows (rope_pos) those 3D coordinates.
__device__ __forceinline__ int fn_pool_coord(int logical, int pair, const int* rope_pos, int rope_n, int rope_delta) {
    if (rope_pos == nullptr) return logical;
    if (logical >= rope_n) return logical + rope_delta;
    const int ax = (pair % 3 == 1 && pair < 33) ? 1 : ((pair % 3 == 2 && pair < 30) ? 2 : 0);
    return rope_pos[static_cast<long long>(logical) * 3 + ax];
}

// Pool one completed block `b` from `src` rows `row0 .. row0 + ratio - 1` (stride `row_stride`, offset `col_off`).
__device__ __forceinline__ void fn_idx_pool_block(const void* src, long long row0, long long row_stride, int col_off,
                                                  void* pooled, long long slot, const float* scale, int kind, int b,
                                                  int dims, int ratio, int rotary, float theta, float eps,
                                                  float* scratch, float* normed, const int* rope_pos = nullptr,
                                                  int rope_n = 0, int rope_delta = 0) {
    const int d = threadIdx.x;
    float x = 0.f;
    if (d < dims) {
        float m = 0.f;
        for (int k = 0; k < ratio; ++k) m += load(src, kind, (row0 + k) * row_stride + col_off + d);
        x = rounded(m / static_cast<float>(ratio), kind);
    }
    const float rinv = rsqrtf(fn_block_sum(x * x, scratch) / static_cast<float>(dims) + eps);
    if (d < dims) normed[d] = rounded(x * rinv * scale[d], kind);
    __syncthreads();
    if (d < dims) {
        const int half = rotary >> 1;
        float y = normed[d];
        if (d < rotary) {
            const int f = d < half ? d : d - half;
            const float freq = 1.f / powf(theta, static_cast<float>(f) / static_cast<float>(half));
            const float ang = static_cast<float>(fn_pool_coord(b * ratio, f, rope_pos, rope_n, rope_delta)) * freq;
            const float c = cosf(ang), s = sinf(ang);
            y = d < half ? normed[f] * c - normed[f + half] * s : normed[f] * s + normed[f + half] * c;
        }
        store(pooled, kind, slot * dims + d, rounded(y, kind));
    }
}

}  // namespace
