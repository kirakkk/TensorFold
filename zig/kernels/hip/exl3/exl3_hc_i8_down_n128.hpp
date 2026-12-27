// Extracted by kirakkk from exl3_hc_i8.hpp. Include inside its anonymous namespace. See NOTICE.

template <int BN, int Rows>
__device__ __forceinline__ void hc_down_i8_emit_q(float (&epi)[Rows][BN + 4], const Exl3HcDownI8Args& a,
                                                  int m0, int n0, int cnt, int rp) {
    const int tid = threadIdx.x;
    const int r0 = tid >> 4, c8 = tid & 15;
    if (r0 >= Rows || rp + r0 >= cnt) return;
    const long long grow = m0 + rp + r0;
    const int n_kb_low = a.low >> 7;
    const int kb0 = n0 >> 7;
    constexpr int kHalves = BN / 128;
#pragma unroll
    for (int hh = 0; hh < kHalves; ++hh) {
        const int col_blk = kb0 + hh;
        if (col_blk < n_kb_low) {
            const f32x4 a4 = *reinterpret_cast<const f32x4*>(&epi[r0][hh * 128 + c8 * 8]);
            const f32x4 b4 = *reinterpret_cast<const f32x4*>(&epi[r0][hh * 128 + c8 * 8 + 4]);
            const float v[8] = {a4[0], a4[1], a4[2], a4[3], b4[0], b4[1], b4[2], b4[3]};
            float sc_v = 0.f;
            const uint2 q2 = quant8_row128(v, sc_v);
            const long long dst_off = grow * a.low + col_blk * 128 + c8 * 8;
            *reinterpret_cast<uint2*>(a.act_q + dst_off) = q2;
            if (c8 == 0) a.act_sc[grow * n_kb_low + col_blk] = sc_v;
        }
    }
}

template <int Pass>
__device__ __forceinline__ void hc_down_i8_actq_pass128(float (&epi)[16][128 + 4], const Exl3HcDownI8Args& a,
                                                        const f32x8 (&acc0)[2][2], int m0, int n0, int cnt,
                                                        int wr, int wc, int lane) {
    constexpr int kTw = Pass >> 1, kTi = Pass & 1, kRp = Pass * 16;
    if (kRp >= cnt) return;
    const int h = lane >> 4, c = lane & 15;
    const float inv_s = 1.f / static_cast<float>(a.streams);
    hc_lds_sync();
    if (wr == kTw) {
        const int c0 = wc * 32 + c, c1 = wc * 32 + 16 + c;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            epi[8 * h + e][c0] = i8_fast_silu(acc0[kTi][0][e] * inv_s);
            epi[8 * h + e][c1] = i8_fast_silu(acc0[kTi][1][e] * inv_s);
        }
    }
    hc_lds_sync();
    hc_down_i8_emit_q<128, 16>(epi, a, m0, n0, cnt, kRp);
}

// 64x128x128 INT8 HC down (low == 128 / M<=2K): 2x2 interleaved, priv=0.
template <int Kind, bool Diag>
__device__ __forceinline__ void hc_down_i8_n128_body(const Exl3HcDownI8Args& a) {
#if TF_DEVICE_WMMA_GFX12
    const int bx = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    const int n0 = bx * kHcI8BN;
    const int m0 = a.m0 + by * kHcI8BM;
    const int rows_end = min(a.M, a.m0 + a.m_count);
    const int cnt = min(kHcI8BM, rows_end - m0);
    if (cnt <= 0 || n0 >= a.low) return;

    union DownI8N128Mem {
        struct {
            int8_t xs[kHcI8BM * kHcI8BK];
            int8_t ws[kHcI8BN * kHcI8BK];
            int8_t ws_inj[kHcI8MaxInj * kHcI8BK];
            float x_sc[kHcI8BM];
            float w_sc[kHcI8BN];
            float inj_sc[kHcI8MaxInj];
            float rv[kHcI8BM];
        } k;
        float epi[16][kHcI8BN + 4];
    };
    __shared__ __attribute__((aligned(16))) DownI8N128Mem sm;

    const int tid = threadIdx.x;
    const int wave = uniform_i32(tid >> 5);
    const int lane = tid & 31;
    const int wr = wave >> 2;
    const int wc = wave & 3;
    const bool do_norm = (a.part_sq != nullptr);
    const bool do_inj = (a.inject != nullptr) && (bx == static_cast<int>(gridDim.x) - 1);
    const int W = a.streams * a.hidden;
    const int kb_per_s = a.hidden >> 7;
    const int n_kb_tot = W >> 7;

    const int xr0 = tid >> 4, xc8 = tid & 15;
    const int wr0 = tid >> 3, wc16 = tid & 7;
    const f32x4 one4 = f32x4{1.f, 1.f, 1.f, 1.f};
    const uint16_t* h_base = static_cast<const uint16_t*>(a.h);

    f32x8 acc0[2][2] = {{f32x8{}, f32x8{}}, {f32x8{}, f32x8{}}};
    f32x8 inj_acc[2] = {f32x8{}, f32x8{}};

    for (int st = 0; st < a.streams; ++st) {
        if (st > 0) hc_lds_sync();
        if (tid < kHcI8BM) {
            float r = 1.f;
            if (do_norm && tid < cnt) {
                const long long grow = m0 + tid;
                r = compute_rinv(a.part_sq, grow, st, a.streams, a.nb_h, a.hidden, a.eps);
                if (bx == 0 && a.rinv_out != nullptr) a.rinv_out[grow * a.streams + st] = r;
            }
            sm.k.rv[tid] = r;
        }
        hc_lds_sync();

        const int col_st = st * a.hidden;
        const int kb_st = st * kb_per_s;
        u32x4 rx[4], rw[4];
        u32x4 rwi = u32x4{0, 0, 0, 0};
        float rw_sc = 0.f, rwi_sc = 0.f;

        auto fetch = [&](int kb) {
            const int col_k = col_st + kb * kHcI8BK;
            const int nb_g = kb_st + kb;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int rloc = min(xr0 + 16 * q, cnt - 1);
                rx[q] = *gl(reinterpret_cast<const u32x4*>(h_base + static_cast<long long>(m0 + rloc) * W + col_k + xc8 * 8));
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int wr_i = min(n0 + wr0 + 32 * q, a.low - 1);
                rw[q] = *gl(reinterpret_cast<const u32x4*>(a.w_q + static_cast<long long>(wr_i) * W + col_k + wc16 * 16));
            }
            if (tid < kHcI8BN) rw_sc = a.w_sc[static_cast<long long>(min(n0 + tid, a.low - 1)) * n_kb_tot + nb_g];
            if (do_inj && wr0 < kHcI8MaxInj) {
                const int ir = a.low + min(wr0, a.streams - 1);
                rwi = *gl(reinterpret_cast<const u32x4*>(a.w_q + static_cast<long long>(ir) * W + col_k + wc16 * 16));
                if (wc16 == 0) rwi_sc = a.w_sc[static_cast<long long>(ir) * n_kb_tot + nb_g];
            }
        };
        auto stash = [&](int kb) {
            f32x4 sc0 = one4, sc1 = one4;
            if (do_norm) {
                const int col_k = col_st + kb * kHcI8BK + xc8 * 8;
                sc0 = *gl(reinterpret_cast<const f32x4*>(a.scale + col_k));
                sc1 = *gl(reinterpret_cast<const f32x4*>(a.scale + col_k + 4));
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int r = xr0 + 16 * q;
                float v[8];
                unpack_raw8_scaled<Kind>(rx[q], sc0, sc1, do_norm, v);
                float sc_v = 0.f;
                const uint2 q2 = quant8_row128(v, sc_v);
                *reinterpret_cast<uint2*>(sm.k.xs + hc_i8_off128(r, xc8)) = q2;
                if (xc8 == 0) sm.k.x_sc[r] = sm.k.rv[r] * sc_v;
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) store_i8_128_swiz(sm.k.ws, wr0 + 32 * q, wc16, rw[q]);
            if (tid < kHcI8BN) sm.k.w_sc[tid] = rw_sc;
            if (do_inj && wr0 < kHcI8MaxInj) {
                store_i8_128_swiz(sm.k.ws_inj, wr0, wc16, rwi);
                if (wc16 == 0) sm.k.inj_sc[wr0] = rwi_sc;
            }
        };

        fetch(0);
        for (int kb = 0; kb < kb_per_s; ++kb) {
            if (kb > 0) hc_lds_sync();
            stash(kb);
            hc_lds_sync();
            if (kb + 1 < kb_per_s) fetch(kb + 1);
            mma_i8_128_2x2(sm.k.xs, sm.k.ws, sm.k.x_sc, sm.k.w_sc, wr, wc, lane, acc0);
            if (do_inj && wc == 0) {
                const int ir = min(lane & 15, a.streams - 1);
                const int h = lane >> 4;
                mma_i8_128_2x1(sm.k.xs, sm.k.ws_inj, sm.k.x_sc, sm.k.inj_sc[ir], wr * 32 + (lane & 15), ir,
                               wr * 32 + 8 * h, h, inj_acc[0], inj_acc[1]);
            }
        }
    }

    const int h = lane >> 4, c = lane & 15;
    const float inv_s = 1.f / static_cast<float>(a.streams);
    if constexpr (Diag) {
        if (a.z_out != nullptr) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int col = n0 + wc * 32 + 16 * j + c;
                if (col >= a.low) continue;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const float vals[8] = {acc0[i][j][0], acc0[i][j][1], acc0[i][j][2], acc0[i][j][3],
                                           acc0[i][j][4], acc0[i][j][5], acc0[i][j][6], acc0[i][j][7]};
                    const int rbase = wr * 32 + 16 * i + 8 * h;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int rloc = rbase + e;
                        if (rloc < cnt) a.z_out[(m0 + rloc) * (a.low + a.streams) + col] = vals[e];
                    }
                }
            }
        }
    }
    if (a.act_q != nullptr) {
        hc_down_i8_actq_pass128<0>(sm.epi, a, acc0, m0, n0, cnt, wr, wc, lane);
        hc_down_i8_actq_pass128<1>(sm.epi, a, acc0, m0, n0, cnt, wr, wc, lane);
        hc_down_i8_actq_pass128<2>(sm.epi, a, acc0, m0, n0, cnt, wr, wc, lane);
        hc_down_i8_actq_pass128<3>(sm.epi, a, acc0, m0, n0, cnt, wr, wc, lane);
    }
    if (do_inj && wc == 0 && c < a.streams) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float vals[8] = {inj_acc[i][0], inj_acc[i][1], inj_acc[i][2], inj_acc[i][3],
                                   inj_acc[i][4], inj_acc[i][5], inj_acc[i][6], inj_acc[i][7]};
            const int rbase = wr * 32 + 16 * i + 8 * h;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int rloc = rbase + e;
                if (rloc < cnt) {
                    const long long grow = m0 + rloc;
                    if constexpr (Diag) {
                        if (a.z_out != nullptr) a.z_out[grow * (a.low + a.streams) + a.low + c] = vals[e];
                    }
                    store(a.inject, Kind, grow * a.streams + c, 2.f * i8_fast_sigmoid(vals[e] * inv_s));
                }
            }
        }
    }
#else
    (void)a;
#endif
}
