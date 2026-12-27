// Fused EXL3 dense prefill epilogues (4-stream HC write + part_sq, residual add, gated add) on cooperative 256T WMMA.

#include "exl3/exl3_dense_body.hpp"

namespace {

using namespace tf::exl3;

// Epilogue modes: 0 = residual add, 1 = 4-stream HC write + part_sq, 2 = row-gated residual add.
struct Exl3DenseFusedArgs {
    const __half* xh;        // [M, K] FP16 rotated input
    const uint32_t* T;       // EXL3 trellis words
    long long stride_k;
    long long stride_nb;
    const __half* svh;       // [N] FP16 output rotation scale
    const float* rinv;       // [M] FP32 optional per-row RMSNorm scale (nullptr disables)
    void* out;               // [M, N] (mode 0/2) or [M, S * N] streams h in-place (mode 1)
    const void* aux;         // [M, N] residual (mode 0/2, may alias out) or [M, S] inject (mode 1)
    const float* row_gate;   // [M] FP32 optional scalar gate per row (mode 2; stride `gate_stride`, offset `gate_off`)
    float* part_sq;          // [M, S, N / 128] FP32 partial sum-of-squares (mode 1, optional)
    int kind;                // 0: fp32 (mode 0/2), 1: fp16, 2: bf16
    int epi_mode;            // 0: residual add, 1: HC write + part_sq, 2: row-gated residual add
    int streams;             // S (mode 1, e.g. 4)
    int gate_stride;         // stride of row_gate per row (mode 2, e.g. top_k + 1)
    int gate_off;            // offset inside row_gate (mode 2, e.g. top_k)
    int M;
    int K;
    int N;
    int m0;
    int m_count;
    int nb0;
    int h_row_stride;
    int h_stream_stride;
};

template <int K2>
__device__ __forceinline__ void dense_fused_body(const Exl3DenseFusedArgs& a) {
    int bx, by;
    band_tile(bx, by);
    const int nb = a.nb0 + bx;
    const int nb_n = a.N >> 7;
    if (nb >= nb_n) return;
    const int block_row0 = a.m0 + by * kDenBM;
    const int rows_end = min(a.M, a.m0 + a.m_count);

    dense_tile_f16_core<K2>(
        a.xh, a.T, a.stride_k, a.stride_nb, a.svh, block_row0, rows_end, nb, a.K,
        [&](long long g_row, int col_base, const float (&raw4)[4], int lane) {
            const float rscale = (a.rinv != nullptr) ? a.rinv[g_row] : 1.f;
            float o4[4] = {raw4[0] * rscale, raw4[1] * rscale, raw4[2] * rscale, raw4[3] * rscale};

            if (a.epi_mode == 1) {
                const int h_rs = (a.h_row_stride > 0) ? a.h_row_stride : (a.streams * a.N);
                const long long h_ss = static_cast<long long>((a.h_stream_stride > 0) ? a.h_stream_stride : a.N);
                float b4[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) b4[j] = rounded(o4[j], a.kind);
                for (int s = 0; s < a.streams; ++s) {
                    const long long hat = g_row * h_rs + static_cast<long long>(s) * h_ss + col_base;
                    float h4[4];
                    load4(a.out, a.kind, hat, h4);
                    const float inj = load(a.aux, a.kind, g_row * a.streams + s);
                    float hn[4];
                    float sq = 0.f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        hn[j] = rounded(h4[j] + rounded(b4[j] * inj, a.kind), a.kind);
                        sq += hn[j] * hn[j];
                    }
                    store4_out(a.out, a.kind, hat, hn);
                    if (a.part_sq != nullptr) {
#pragma unroll
                        for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor(sq, mask, 32);
                        if (lane == 0) a.part_sq[(g_row * a.streams + s) * nb_n + nb] = sq;
                    }
                }
            } else if (a.epi_mode == 2) {
                const float g = (a.row_gate != nullptr) ? a.row_gate[g_row * a.gate_stride + a.gate_off] : 1.f;
                const long long dst = g_row * a.N + col_base;
                float r4[4];
                load4(a.aux, a.kind, dst, r4);
                float y4[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) y4[j] = r4[j] + o4[j] * g;
                store4_out(a.out, a.kind, dst, y4);
            } else {
                const long long dst = g_row * a.N + col_base;
                float r4[4];
                load4(a.aux, a.kind, dst, r4);
                float y4[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) y4[j] = r4[j] + (a.kind == 0 ? o4[j] : rounded(o4[j], a.kind));
                store4_out(a.out, a.kind, dst, y4);
            }
        });
}

}  // namespace

#if TF_DEVICE_WMMA_GFX12
#define TF_EXL3_FUS_LB __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8)))
#else
#define TF_EXL3_FUS_LB __launch_bounds__(256)
#endif

#define TF_EXL3_DENSE_FUSED(K2_)                                                                                       \
    extern "C" __global__ void TF_EXL3_FUS_LB tf_exl3_dense_fused_k##K2_(const Exl3DenseFusedArgs a) {                 \
        dense_fused_body<K2_>(a);                                                                                      \
    }

TF_EXL3_DENSE_FUSED(4)
TF_EXL3_DENSE_FUSED(6)
TF_EXL3_DENSE_FUSED(8)
TF_EXL3_DENSE_FUSED(10)
TF_EXL3_DENSE_FUSED(12)
TF_EXL3_DENSE_FUSED(16)
#undef TF_EXL3_DENSE_FUSED
