// Extracted by kirakkk from exl3_hc_i8.hpp. Include inside its anonymous namespace. See NOTICE.

// Compile-time-specialized 1-pass uint16_t epilogue with fast DPP/swizzle/permlanex16 FWHT & packed f16 stores.
template <int Kind>
__device__ __forceinline__ void hc_up_i8_epi16(uint16_t epi16[64][kHcI8HLd], const Exl3HcUpI8Args& a,
                                               const f32x8 mix[2][2], int m0, int d0, int cnt,
                                               int wave, int wr, int wc, int lane) {
    if (a.rot_count <= 0 && a.mixed_out == nullptr) return;
    const int h = lane >> 4, c = lane & 15;
    const float inv_s = 1.f / static_cast<float>(a.streams);
    const int col_base = d0 + 4 * lane;

    float suh_v[kHcMaxGroup][4];
    if (a.rot_count > 0) {
#pragma unroll
        for (int m = 0; m < kHcMaxGroup; ++m) {
            if (m < a.rot_count) load4_f16(a.suh[m], col_base, suh_v[m]);
        }
    }

    hc_lds_sync();
    const int c0 = wc * 32 + c, c1 = wc * 32 + 16 + c;
    const int rbase = wr * 32 + 8 * h;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float lo_v[8] = {mix[i][0][0], mix[i][0][1], mix[i][0][2], mix[i][0][3],
                               mix[i][0][4], mix[i][0][5], mix[i][0][6], mix[i][0][7]};
        const float hi_v[8] = {mix[i][1][0], mix[i][1][1], mix[i][1][2], mix[i][1][3],
                               mix[i][1][4], mix[i][1][5], mix[i][1][6], mix[i][1][7]};
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = rbase + 16 * i + e;
            if constexpr (Kind == 2) {
                epi16[r][c0] = static_cast<uint16_t>(bf16_rne(lo_v[e] * inv_s));
                epi16[r][c1] = static_cast<uint16_t>(bf16_rne(hi_v[e] * inv_s));
            } else {
                epi16[r][c0] = __half_as_ushort(__float2half_rn(lo_v[e] * inv_s));
                epi16[r][c1] = __half_as_ushort(__float2half_rn(hi_v[e] * inv_s));
            }
        }
    }
    hc_lds_sync();

#pragma clang loop unroll(disable)
    for (int p = 0; p < 8; ++p) {
        const int rloc = wave + 8 * p;
        if (rloc < cnt) {
            const uint2 raw2 = *reinterpret_cast<const uint2*>(&epi16[rloc][4 * lane]);
            const long long row_at = static_cast<long long>(m0 + rloc) * a.hidden + col_base;
            if (a.mixed_out != nullptr) {
                *reinterpret_cast<uint2*>(static_cast<uint16_t*>(a.mixed_out) + row_at) = raw2;
            }
            if (a.rot_count > 0) {
                float xv[4];
                if constexpr (Kind == 2) {
                    xv[0] = __uint_as_float(raw2.x << 16);
                    xv[1] = __uint_as_float(raw2.x & 0xFFFF0000u);
                    xv[2] = __uint_as_float(raw2.y << 16);
                    xv[3] = __uint_as_float(raw2.y & 0xFFFF0000u);
                } else {
                    const __half2 h0 = *reinterpret_cast<const __half2*>(&raw2.x);
                    const __half2 h1 = *reinterpret_cast<const __half2*>(&raw2.y);
                    xv[0] = __low2float(h0);
                    xv[1] = __high2float(h0);
                    xv[2] = __low2float(h1);
                    xv[3] = __high2float(h1);
                }
#pragma unroll
                for (int m = 0; m < kHcMaxGroup; ++m) {
                    if (m >= a.rot_count) break;
                    float v[4] = {xv[0] * suh_v[m][0], xv[1] * suh_v[m][1],
                                  xv[2] * suh_v[m][2], xv[3] * suh_v[m][3]};
                    fwht128_fast(v, lane);
                    const uint2 packed = uint2{
                        pack2_f16(v[0] * kHadScale, v[1] * kHadScale),
                        pack2_f16(v[2] * kHadScale, v[3] * kHadScale),
                    };
                    *reinterpret_cast<uint2*>(a.xh[m] + row_at) = packed;
                }
            }
        }
    }
}

// 2-WG/CU 64x128x128 INT8 HC up+mix+rot: 2x2 WMMA, h loaded after K-loop via load_tr_b128 (0 h_tile LDS), fast FWHT.
template <int Kind, bool Diag>
__device__ __forceinline__ void hc_up_i8_qact_body(const Exl3HcUpI8Args& a) {
#if TF_DEVICE_WMMA_GFX12
    int bx, by;
    hc_band_tile(bx, by);
    const int d0 = bx * kHcI8BN;
    const int m0 = a.m0 + by * kHcI8BM;
    const int rows_end = min(a.M, a.m0 + a.m_count);
    const int cnt = min(kHcI8BM, rows_end - m0);
    if (cnt <= 0 || d0 >= a.hidden) return;

    union UpI8Mem {
        struct {
            int8_t xs[kHcI8BM * kHcI8BK];
            int8_t ws[kHcI8BN * kHcI8BK];
            float x_sc[kHcI8BM];
            float w_sc[kHcI8BN];
        } k;
        uint16_t epi16[kHcI8BM][kHcI8HLd];
    };
    __shared__ __attribute__((aligned(16))) UpI8Mem sm;
    __shared__ __attribute__((aligned(16))) float s_rinv[kHcI8BM * kHcI8MaxInj];

    const int tid = threadIdx.x;
    const int wave = uniform_i32(tid >> 5);
    const int lane = tid & 31;
    const int wr = wave >> 2;
    const int wc = wave & 3;
    const int h = lane >> 4, c = lane & 15;
    const int cg = (lane >> 3) & 1, vj = lane & 7;
    const bool do_norm = (a.rinv != nullptr);
    const int W = a.streams * a.hidden;
    const int steps = a.low >> 7;
    const int wr0 = tid >> 3, wc16 = tid & 7;
    const uint16_t* h_base = static_cast<const uint16_t*>(a.h);

    if (do_norm && tid < kHcI8BM) {
        const long long grow = m0 + min(tid, cnt - 1);
        for (int s = 0; s < a.streams; ++s) s_rinv[tid * kHcI8MaxInj + s] = a.rinv[grow * a.streams + s];
    }

    f32x8 mix[2][2] = {{f32x8{}, f32x8{}}, {f32x8{}, f32x8{}}};

    for (int s = 0; s < a.streams; ++s) {
        const long long w_s = static_cast<long long>(s * a.hidden + d0);
        u32x4 rx[2], rw[4];
        float rx_sc = 0.f, rw_sc = 0.f;

        auto fetch = [&](int step) {
            const int koff = step * kHcI8BK;
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int rloc = min(wr0 + 32 * q, cnt - 1);
                rx[q] = *gl(reinterpret_cast<const u32x4*>(
                    a.act_q + static_cast<long long>(m0 + rloc) * a.low + koff + wc16 * 16));
            }
            if (tid < kHcI8BM) rx_sc = a.act_sc[static_cast<long long>(m0 + min(tid, cnt - 1)) * steps + step];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                rw[q] = *gl(reinterpret_cast<const u32x4*>(a.w_up_q + (w_s + wr0 + 32 * q) * a.low + koff + wc16 * 16));
            }
            if (tid < kHcI8BN) rw_sc = a.w_up_sc[(w_s + tid) * steps + step];
        };
        auto stash = [&]() {
#pragma unroll
            for (int q = 0; q < 2; ++q) store_i8_128_swiz(sm.k.xs, wr0 + 32 * q, wc16, rx[q]);
            if (tid < kHcI8BM) sm.k.x_sc[tid] = rx_sc;
#pragma unroll
            for (int q = 0; q < 4; ++q) store_i8_128_swiz(sm.k.ws, wr0 + 32 * q, wc16, rw[q]);
            if (tid < kHcI8BN) sm.k.w_sc[tid] = rw_sc;
        };

        f32x8 g[2][2] = {{f32x8{}, f32x8{}}, {f32x8{}, f32x8{}}};
        for (int step = 0; step < steps; ++step) {
            if (s > 0 || step > 0) hc_lds_sync();
            fetch(step);
            stash();
            hc_lds_sync();
            mma_i8_128_2x2(sm.k.xs, sm.k.ws, sm.k.x_sc, sm.k.w_sc, wr, wc, lane, g);
        }

        if constexpr (Diag) {
            if (a.g_out != nullptr) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int col = s * a.hidden + d0 + wc * 32 + 16 * j + c;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const float vals[8] = {g[i][j][0], g[i][j][1], g[i][j][2], g[i][j][3],
                                               g[i][j][4], g[i][j][5], g[i][j][6], g[i][j][7]};
                        const int rbase = wr * 32 + 16 * i + 8 * h;
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const int rloc = rbase + e;
                            if (rloc < cnt) a.g_out[static_cast<long long>(m0 + rloc) * W + col] = vals[e];
                        }
                    }
                }
            }
        }

        // Load h directly into WMMA fragment layout AFTER K-loop via load_tr_b128 (zero h_tile LDS, vgpr=171).
        const uint16_t* h_s = h_base + s * a.hidden + d0 + wc * 32;
        u32x4 ph[2][2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int rloc_tr = min(wr * 32 + 16 * i + 8 * h + vj, cnt - 1);
            const uint16_t* hr = h_s + static_cast<long long>(m0 + rloc_tr) * W + 8 * cg;
            ph[i][0] = hc_load_tr_b128(hr);
            ph[i][1] = hc_load_tr_b128(hr + 16);
        }
        const float sc_j[2] = {
            do_norm ? a.scale[s * a.hidden + d0 + wc * 32 + c] : 1.f,
            do_norm ? a.scale[s * a.hidden + d0 + wc * 32 + 16 + c] : 1.f,
        };

        auto mix_frag_tr = [&](int row_off, u32x4 h_tr, float sc_col, f32x8 gv, f32x8& macc) {
            float out_v[8] = {macc[0], macc[1], macc[2], macc[3], macc[4], macc[5], macc[6], macc[7]};
            const float g_v[8] = {gv[0], gv[1], gv[2], gv[3], gv[4], gv[5], gv[6], gv[7]};
            uint16_t h16[8];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                h16[2 * q] = static_cast<uint16_t>(h_tr[q] & 0xFFFFu);
                h16[2 * q + 1] = static_cast<uint16_t>(h_tr[q] >> 16);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int rloc = row_off + 8 * h + e;
                float xv = (Kind == 2) ? unpack_bf16(h16[e]) : unpack_f16(h16[e]);
                if (do_norm && rloc < cnt) {
                    const float nval = (xv * s_rinv[rloc * kHcI8MaxInj + s]) * sc_col;
                    xv = (Kind == 2) ? bf16_round_fast(nval) : rounded(nval, 1);
                }
                out_v[e] = __builtin_fmaf(i8_fast_sigmoid(g_v[e]), xv, out_v[e]);
            }
            macc = f32x8{out_v[0], out_v[1], out_v[2], out_v[3], out_v[4], out_v[5], out_v[6], out_v[7]};
        };
        mix_frag_tr(wr * 32, ph[0][0], sc_j[0], g[0][0], mix[0][0]);
        mix_frag_tr(wr * 32, ph[0][1], sc_j[1], g[0][1], mix[0][1]);
        mix_frag_tr(wr * 32 + 16, ph[1][0], sc_j[0], g[1][0], mix[1][0]);
        mix_frag_tr(wr * 32 + 16, ph[1][1], sc_j[1], g[1][1], mix[1][1]);
    }

    hc_up_i8_epi16<Kind>(sm.epi16, a, mix, m0, d0, cnt, wave, wr, wc, lane);
#else
    (void)a;
#endif
}
