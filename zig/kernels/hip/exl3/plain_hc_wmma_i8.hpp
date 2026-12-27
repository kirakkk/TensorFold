// Copyright (c) 2026 TensorFold
// GFX12 BF16 WMMA decode/verify HC glue kernels (dims=2048, streams=4, low=256, n_down=256|260):
//   - tf_exl3_hc_gates_i8_wmma_b: packed W_down + gates for M=1..112 (tiled by 16 rows in blockIdx.z)
//   - tf_exl3_hc_mix_i8_wmma_b: packed W_up + sigmoid mix for any M (Grid (64, cdiv(rows,16), 1), 32 dims/WG)
// Packed layouts (0 extra VRAM, 100% 512B coalesced wave bursts, zero LDS weight staging):
//   - W_down rows 0..255: [p=0..15][k32=0..255][lane=0..31] x 16B (v[0..1]=k0..15, v[2..3]=k16..31);
//     rows 256..259 (if n_down==260): contiguous row-major tail at offset 256*8192.
//   - W_up: [q=0..1][p=0..15][s=0..3][d_pair=0..31][lane=0..31] x 16B (v[0..1]=dims 0..15, v[2..3]=dims 16..31).
// Zero spin-waits: cross-WG stream reductions use non-blocking self-clearing atomic counters.

#pragma once

#include <cstdint>

namespace tf_exl3 {

struct HcGatesWmmaArgs {
    const void* x;
    const int8_t* dn_q;
    const float* dn_sc;
    void* act;
    void* inj_out;
    void* work;
    int rows;
    int n_down;
};

#if TF_DEVICE_WMMA_GFX12

using hc_bf16x8 = __bf16 __attribute__((ext_vector_type(8)));
using hc_f32x8 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ hc_bf16x8 hc_i8x8_to_bf16x8(uint2 w) {
    uint32_t out[4];
    const uint32_t words[2] = {w.x ^ 0x80808080u, w.y ^ 0x80808080u};
    constexpr uint32_t BIAS_HI = 0x00004b00u;
    constexpr float SUB = -8388736.0f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const uint32_t u = words[j];
        const float f0 = __uint_as_float(__builtin_amdgcn_perm(BIAS_HI, u, 0x05040600u)) + SUB;
        const float f1 = __uint_as_float(__builtin_amdgcn_perm(BIAS_HI, u, 0x05040601u)) + SUB;
        const float f2 = __uint_as_float(__builtin_amdgcn_perm(BIAS_HI, u, 0x05040602u)) + SUB;
        const float f3 = __uint_as_float(__builtin_amdgcn_perm(BIAS_HI, u, 0x05040603u)) + SUB;
        out[2 * j + 0] = __builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0), 0x07060302u);
        out[2 * j + 1] = __builtin_amdgcn_perm(__float_as_uint(f3), __float_as_uint(f2), 0x07060302u);
    }
    return *reinterpret_cast<const hc_bf16x8*>(out);
}

__device__ __forceinline__ int hc_swiz64(int r, int u8) { return r * 64 + ((u8 ^ (r & 7)) << 3); }

// Packed W_down + gates WMMA tiled by 16 rows in blockIdx.z (Grid (cdiv(n_down,16), 4, cdiv(rows,16)) x 256T).
template <int DIMS, int STREAMS, int LOW>
__device__ __forceinline__ void hc_gates_i8_wmma_body(const HcGatesWmmaArgs& a) {
    constexpr int K = DIMS * STREAMS;
    constexpr int N_KB = K >> 7;
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int nt = blockIdx.x;
    const int s = blockIdx.y;
    const int m_tile = blockIdx.z;
    const int m0 = m_tile * 16;
    const int col0 = nt * 16;
    const int C = min(16, a.n_down - col0);
    const int R = min(16, a.rows - m0);
    if (C <= 0 || R <= 0) return;
    const int k_wave = s * DIMS + wave * 256;
    const int kb_global0 = k_wave >> 7;

    __shared__ union {
        struct {
            __attribute__((aligned(16))) uint16_t xs[8][16 * 64];
            __attribute__((aligned(16))) int8_t inj[8][256];
        } t;
        __attribute__((aligned(16))) float red[8][16][16];
    } sm;
    __shared__ int sh_last;

    const int x_r0 = lane >> 3;
    const int x_u = lane & 7;
    const int wm_m = lane & 15;
    const int wm_mr = (wm_m < R) ? wm_m : 0;
    const int wm_c = lane & 15;
    const int wm_h = lane >> 4;
    const bool is_inj_tile = (nt >= 16);

    const float wsc0 = (wm_c < C) ? a.dn_sc[(long long)(col0 + wm_c) * N_KB + kb_global0] : 0.f;
    const float wsc1 = (wm_c < C) ? a.dn_sc[(long long)(col0 + wm_c) * N_KB + kb_global0 + 1] : 0.f;
    const u32x4* dn_wave = reinterpret_cast<const u32x4*>(
        a.dn_q + ((long long)nt * K * 16) + (long long)(s * 8 + wave) * 4096);

    u32x4 pw0 = is_inj_tile ? u32x4{0u, 0u, 0u, 0u} : __builtin_nontemporal_load(gl(dn_wave + 0 * 32 + lane));
    u32x4 pw1 = is_inj_tile ? u32x4{0u, 0u, 0u, 0u} : __builtin_nontemporal_load(gl(dn_wave + 1 * 32 + lane));

    hc_f32x8 acc = hc_f32x8{};
#pragma clang loop unroll(disable)
    for (int kb = 0; kb < 2; ++kb) {
        hc_f32x8 d_blk = hc_f32x8{};
#pragma clang loop unroll(disable)
        for (int hh = 0; hh < 2; ++hh) {
            const int c64 = kb * 2 + hh;
            const int koff = k_wave + c64 * 64;
            for (int r = x_r0; r < R; r += 4) {
                const u32x4 xv = *gl(reinterpret_cast<const u32x4*>(
                    static_cast<const uint16_t*>(a.x) + (long long)(m0 + r) * K + koff + x_u * 8));
                *reinterpret_cast<u32x4*>(&sm.t.xs[wave][hc_swiz64(r, x_u)]) = xv;
            }
            if (!is_inj_tile) {
                const u32x4 cur0 = pw0, cur1 = pw1;
                if (c64 + 1 < 4) {
                    pw0 = __builtin_nontemporal_load(gl(dn_wave + ((c64 + 1) * 2 + 0) * 32 + lane));
                    pw1 = __builtin_nontemporal_load(gl(dn_wave + ((c64 + 1) * 2 + 1) * 32 + lane));
                }
                __builtin_amdgcn_wave_barrier();
                const uint2 wb[4] = {
                    make_uint2(cur0[0], cur0[1]), make_uint2(cur0[2], cur0[3]),
                    make_uint2(cur1[0], cur1[1]), make_uint2(cur1[2], cur1[3]),
                };
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int u = 2 * kk + wm_h;
                    const hc_bf16x8 xa = *reinterpret_cast<const hc_bf16x8*>(&sm.t.xs[wave][hc_swiz64(wm_mr, u)]);
                    d_blk = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xa, hc_i8x8_to_bf16x8(wb[kk]), d_blk);
                }
            } else {
                if (lane < 16) {
                    const int ir = lane >> 2;
                    const int ik = (lane & 3) * 16;
                    const u32x4 iv =
                        (ir < C)
                            ? __builtin_nontemporal_load(
                                  gl(reinterpret_cast<const u32x4*>(a.dn_q + (long long)(col0 + ir) * K + koff + ik)))
                            : u32x4{0u, 0u, 0u, 0u};
                    *reinterpret_cast<u32x4*>(&sm.t.inj[wave][ir * 64 + ik]) = iv;
                }
                __builtin_amdgcn_wave_barrier();
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int u = 2 * kk + wm_h;
                    const hc_bf16x8 xa = *reinterpret_cast<const hc_bf16x8*>(&sm.t.xs[wave][hc_swiz64(wm_mr, u)]);
                    const uint2 wb = (wm_c < C)
                                         ? *reinterpret_cast<const uint2*>(&sm.t.inj[wave][wm_c * 64 + kk * 16 + 8 * wm_h])
                                         : make_uint2(0u, 0u);
                    d_blk = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xa, hc_i8x8_to_bf16x8(wb), d_blk);
                }
            }
            __builtin_amdgcn_wave_barrier();
        }
        const float wsc = (kb == 0) ? wsc0 : wsc1;
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] = fmaf(d_blk[e], wsc, acc[e]);
    }

    __syncthreads();
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int r = 8 * wm_h + e;
        if (r < R && wm_c < C) sm.red[wave][r][wm_c] = acc[e];
    }
    __syncthreads();

    const int slot = m_tile * 17 + nt;
    unsigned int* flags = static_cast<unsigned int*>(a.work);
    float* part = reinterpret_cast<float*>(static_cast<uint8_t*>(a.work) + 512);
    float* dst_p = part + ((long long)slot * 4 + s) * 256;
    const int rr = tid >> 4;
    const int cc = tid & 15;
    if (rr < R && cc < C) {
        const float w01 = sm.red[0][rr][cc] + sm.red[1][rr][cc];
        const float w23 = sm.red[2][rr][cc] + sm.red[3][rr][cc];
        const float w45 = sm.red[4][rr][cc] + sm.red[5][rr][cc];
        const float w67 = sm.red[6][rr][cc] + sm.red[7][rr][cc];
        dst_p[rr * 16 + cc] = (w01 + w23) + (w45 + w67);
    }
    __syncthreads();
    if (tid == 0) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        const unsigned int prev = __scoped_atomic_fetch_add(flags + slot, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        sh_last = (prev == 3u) ? 1 : 0;
        if (sh_last) __scoped_atomic_store_n(flags + slot, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();
    if (!sh_last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    if (rr < R && cc < C) {
        const float* base_p = part + (long long)slot * 4 * 256;
        const int idx = rr * 16 + cc;
        const float sum =
            (base_p[0 * 256 + idx] + base_p[1 * 256 + idx]) + (base_p[2 * 256 + idx] + base_p[3 * 256 + idx]);
        const float v_out = round_k<2>(round_k<2>(sum) * 0.25f);
        const int col = col0 + cc;
        if (col < LOW) {
            static_cast<uint16_t*>(a.act)[(long long)(m0 + rr) * LOW + col] = float_to_bf16(silu(v_out));
        } else if (a.inj_out != nullptr) {
            static_cast<uint16_t*>(a.inj_out)[(long long)(m0 + rr) * STREAMS + (col - LOW)] =
                float_to_bf16(2.f * round_k<2>(sigmoid(v_out)));
        }
    }
}

// Packed W_up + sigmoid mix WMMA tiled by 16 rows in blockIdx.y (Grid (64, cdiv(rows,16), 1) x 256T, 32 dims/WG).
template <int DIMS, int STREAMS, int LOW>
__device__ __forceinline__ void hc_mix_i8_wmma_body(const void* act, const int8_t* up_q, const float* up_sc,
                                                    const void* x_streams, void* mixed, int rows) {
    constexpr int K = DIMS * STREAMS;
    constexpr int N_KB = LOW >> 7;
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int bx = blockIdx.x;
    const int q = bx >> 5;
    const int d_pair = bx & 31;
    const int d0 = bx * 32;
    const int m0 = blockIdx.y * 16;
    const int R = min(16, rows - m0);
    if (R <= 0) return;

    __shared__ union {
        __attribute__((aligned(16))) uint16_t act_s[16][LOW];
        __attribute__((aligned(16))) float g[STREAMS][2][16][32];
    } sm;

    const int a_r0 = tid >> 5;
    const int a_u = tid & 31;
    for (int r = a_r0; r < R; r += 8) {
        const u32x4 v = *gl(reinterpret_cast<const u32x4*>(
            static_cast<const uint16_t*>(act) + (long long)(m0 + r) * LOW + a_u * 8));
        *reinterpret_cast<u32x4*>(&sm.act_s[r][a_u * 8]) = v;
    }
    __syncthreads();

    const int s = wave >> 1;
    const int kb = wave & 1;
    const int wm_m = lane & 15;
    const int wm_mr = (wm_m < R) ? wm_m : 0;
    const int wm_c = lane & 15;
    const int wm_h = lane >> 4;
    const int p0 = kb * 8;

    hc_f32x8 da = hc_f32x8{};
    hc_f32x8 db = hc_f32x8{};
#pragma unroll 2
    for (int pp = 0; pp < 8; ++pp) {
        const int p = p0 + pp;
        const long long off = (((long long)q * 16 + p) * 65536) + ((long long)s * 32 + d_pair) * 512;
        const u32x4 u = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(up_q + off) + lane));
        const hc_bf16x8 xa = *reinterpret_cast<const hc_bf16x8*>(&sm.act_s[wm_mr][p * 16 + 8 * wm_h]);
        const hc_f32x8 d0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
            xa, hc_i8x8_to_bf16x8(make_uint2(u[0], u[1])), hc_f32x8{});
        const hc_f32x8 d1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
            xa, hc_i8x8_to_bf16x8(make_uint2(u[2], u[3])), hc_f32x8{});
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            da[e] += d0[e];
            db[e] += d1[e];
        }
    }

    const float sc_a = up_sc[((long long)s * DIMS + d0 + wm_c) * N_KB + kb];
    const float sc_b = up_sc[((long long)s * DIMS + d0 + 16 + wm_c) * N_KB + kb];
    __syncthreads();
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int r = 8 * wm_h + e;
        if (r < R) {
            sm.g[s][kb][r][wm_c] = da[e] * sc_a;
            sm.g[s][kb][r][16 + wm_c] = db[e] * sc_b;
        }
    }
    __syncthreads();

    const int d = tid & 31;
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        const int r = rr * 8 + (tid >> 5);
        if (r < R) {
            const uint16_t* xr = static_cast<const uint16_t*>(x_streams) + (long long)(m0 + r) * K + d0 + d;
            const float g0 = sm.g[0][0][r][d] + sm.g[0][1][r][d];
            const float g1 = sm.g[1][0][r][d] + sm.g[1][1][r][d];
            const float g2 = sm.g[2][0][r][d] + sm.g[2][1][r][d];
            const float g3 = sm.g[3][0][r][d] + sm.g[3][1][r][d];
            static_cast<uint16_t*>(mixed)[(long long)(m0 + r) * DIMS + d0 + d] =
                hc_fuse_mix_one<2>(g0, g1, g2, g3, xr[0 * DIMS], xr[1 * DIMS], xr[2 * DIMS], xr[3 * DIMS]);
        }
    }
}

#endif  // TF_DEVICE_WMMA_GFX12

}  // namespace tf_exl3

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_hc_gates_i8_wmma_b(const tf_exl3::HcGatesWmmaArgs a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::hc_gates_i8_wmma_body<2048, 4, 256>(a);
#else
    (void)a;
    __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_hc_mix_i8_wmma_b(const void* __restrict__ act, const int8_t* __restrict__ up_q,
                         const float* __restrict__ up_sc, const void* __restrict__ x_streams,
                         void* __restrict__ mixed, int rows) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::hc_mix_i8_wmma_body<2048, 4, 256>(act, up_q, up_sc, x_streams, mixed, rows);
#else
    (void)act;
    (void)up_q;
    (void)up_sc;
    (void)x_streams;
    (void)mixed;
    (void)rows;
    __builtin_trap();
#endif
}
