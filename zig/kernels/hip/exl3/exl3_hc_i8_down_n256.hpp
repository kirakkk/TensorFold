// Extracted by kirakkk from exl3_hc_i8.hpp. Include inside its anonymous namespace. See NOTICE.

template <int Pass>
__device__ __forceinline__ void hc_down_i8_actq_pass256(float (&epi)[16][256 + 4], const Exl3HcDownI8Args& a,
                                                        const f32x8 (&acc0)[2], const f32x8 (&acc1)[2],
                                                        int m0, int n0, int cnt, int wr, int wc, int lane) {
    constexpr int kRp = Pass * 16;
    if (kRp >= cnt) return;
    const int h = lane >> 4, c = lane & 15;
    const float inv_s = 1.f / static_cast<float>(a.streams);
    hc_lds_sync();
    if (wr == Pass) {
        const int c0 = wc * 32 + c, c1 = wc * 32 + 16 + c;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            epi[8 * h + e][c0] = i8_fast_silu(acc0[0][e] * inv_s);
            epi[8 * h + e][c1] = i8_fast_silu(acc0[1][e] * inv_s);
            epi[8 * h + e][128 + c0] = i8_fast_silu(acc1[0][e] * inv_s);
            epi[8 * h + e][128 + c1] = i8_fast_silu(acc1[1][e] * inv_s);
        }
    }
    hc_lds_sync();
    hc_down_i8_emit_q<256, 16>(epi, a, m0, n0, cnt, kRp);
}

// 2-WG/CU 32x256x128 INT8 HC down (256 threads): early fetch_x(kb+1) hides h DRAM across BOTH halves.
template <int Kind, bool Diag>
__device__ __forceinline__ void hc_down_i8_m32n256_body(const Exl3HcDownI8Args& a) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int kBM32 = 32;
    const int bx = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    const int n0 = bx * 256;
    const int m0 = a.m0 + by * kBM32;
    const int rows_end = min(a.M, a.m0 + a.m_count);
    const int cnt = min(kBM32, rows_end - m0);
    if (cnt <= 0 || n0 >= a.low) return;

    union DownI8M32Mem {
        struct {
            int8_t xs[kBM32 * kHcI8BK];
            int8_t ws[kHcI8BN * kHcI8BK];
            int8_t ws_inj[kHcI8MaxInj * kHcI8BK];
            float x_sc[kBM32];
            float w_sc[kHcI8BN];
            float inj_sc[kHcI8MaxInj];
        } k;
        float epi[16][256 + 4];
    };
    __shared__ __attribute__((aligned(16))) DownI8M32Mem sm;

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

    f32x8 acc0[2] = {f32x8{}, f32x8{}};
    f32x8 acc1[2] = {f32x8{}, f32x8{}};
    f32x8 inj_acc = f32x8{};

    for (int st = 0; st < a.streams; ++st) {
        float rv[2] = {1.f, 1.f};
        if (do_norm && xc8 == 0) {
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int rloc = xr0 + 16 * q;
                if (rloc < cnt) {
                    const long long grow = m0 + rloc;
                    rv[q] = compute_rinv(a.part_sq, grow, st, a.streams, a.nb_h, a.hidden, a.eps);
                    if (bx == 0 && a.rinv_out != nullptr) a.rinv_out[grow * a.streams + st] = rv[q];
                }
            }
        }

        const int col_st = st * a.hidden;
        const int kb_st = st * kb_per_s;
        u32x4 rx[2], rw[4];
        u32x4 rwi = u32x4{0, 0, 0, 0};
        f32x4 sc0 = one4, sc1 = one4;
        float rw_sc = 0.f, rwi_sc = 0.f;

        auto fetch_x = [&](int kb) {
            const int col_k = col_st + kb * kHcI8BK + xc8 * 8;
            if (do_norm) {
                sc0 = *gl(reinterpret_cast<const f32x4*>(a.scale + col_k));
                sc1 = *gl(reinterpret_cast<const f32x4*>(a.scale + col_k + 4));
            }
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int rloc = min(xr0 + 16 * q, cnt - 1);
                rx[q] = *gl(reinterpret_cast<const u32x4*>(h_base + static_cast<long long>(m0 + rloc) * W + col_k));
            }
        };
        auto stash_x = [&]() {
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                float v[8];
                unpack_raw8_scaled<Kind>(rx[q], sc0, sc1, do_norm, v);
                float sc_v = 0.f;
                const uint2 q2 = quant8_row128(v, sc_v);
                const int r = xr0 + 16 * q;
                *reinterpret_cast<uint2*>(sm.k.xs + hc_i8_off128(r, xc8)) = q2;
                if (xc8 == 0) sm.k.x_sc[r] = rv[q] * sc_v;
            }
        };
        auto fetch_w = [&](int kb, int n_sub) {
            const int col_k = col_st + kb * kHcI8BK;
            const int nb_g = kb_st + kb;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int wr_i = min(n_sub + wr0 + 32 * q, a.low - 1);
                rw[q] = *gl(reinterpret_cast<const u32x4*>(a.w_q + static_cast<long long>(wr_i) * W + col_k + wc16 * 16));
            }
            if (tid < kHcI8BN) rw_sc = a.w_sc[static_cast<long long>(min(n_sub + tid, a.low - 1)) * n_kb_tot + nb_g];
        };
        auto stash_w = [&]() {
#pragma unroll
            for (int q = 0; q < 4; ++q) store_i8_128_swiz(sm.k.ws, wr0 + 32 * q, wc16, rw[q]);
            if (tid < kHcI8BN) sm.k.w_sc[tid] = rw_sc;
        };
        auto fetch_inj = [&](int kb) {
            if (!do_inj || wr0 >= kHcI8MaxInj) return;
            const int col_k = col_st + kb * kHcI8BK;
            const int nb_g = kb_st + kb;
            const int ir = a.low + min(wr0, a.streams - 1);
            rwi = *gl(reinterpret_cast<const u32x4*>(a.w_q + static_cast<long long>(ir) * W + col_k + wc16 * 16));
            if (wc16 == 0) rwi_sc = a.w_sc[static_cast<long long>(ir) * n_kb_tot + nb_g];
        };
        auto stash_inj = [&]() {
            if (!do_inj || wr0 >= kHcI8MaxInj) return;
            store_i8_128_swiz(sm.k.ws_inj, wr0, wc16, rwi);
            if (wc16 == 0) sm.k.inj_sc[wr0] = rwi_sc;
        };

        fetch_x(0);
        fetch_w(0, n0);
        fetch_inj(0);
        for (int kb = 0; kb < kb_per_s; ++kb) {
            if (st > 0 || kb > 0) hc_lds_sync();
            stash_x();
            stash_w();
            stash_inj();
            hc_lds_sync();
            fetch_w(kb, n0 + 128);
            mma_i8_128_1x2(sm.k.xs, sm.k.ws, sm.k.x_sc, sm.k.w_sc, wr, wc, lane, acc0);
            if (do_inj && wc == 0) {
                const int ir = min(lane & 15, a.streams - 1);
                const int h = lane >> 4;
                mma_i8_128_1x1(sm.k.xs, sm.k.ws_inj, sm.k.x_sc, sm.k.inj_sc[ir], wr * 16 + (lane & 15), ir,
                               wr * 16 + 8 * h, h, inj_acc);
            }
            hc_lds_sync();
            stash_w();
            hc_lds_sync();
            if (kb + 1 < kb_per_s) {
                fetch_x(kb + 1);
                fetch_w(kb + 1, n0);
                fetch_inj(kb + 1);
            }
            mma_i8_128_1x2(sm.k.xs, sm.k.ws, sm.k.x_sc, sm.k.w_sc, wr, wc, lane, acc1);
        }
    }

    const int h = lane >> 4, c = lane & 15;
    const float inv_s = 1.f / static_cast<float>(a.streams);
    if constexpr (Diag) {
        if (a.z_out != nullptr) {
            auto emit_z = [&](int n_off, const f32x8 (&frag)[2]) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int col = n_off + wc * 32 + 16 * j + c;
                    if (col >= a.low) continue;
                    const float vals[8] = {frag[j][0], frag[j][1], frag[j][2], frag[j][3],
                                           frag[j][4], frag[j][5], frag[j][6], frag[j][7]};
                    const int rbase = wr * 16 + 8 * h;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int rloc = rbase + e;
                        if (rloc < cnt) a.z_out[(m0 + rloc) * (a.low + a.streams) + col] = vals[e];
                    }
                }
            };
            emit_z(n0, acc0);
            emit_z(n0 + 128, acc1);
        }
    }
    if (a.act_q != nullptr) {
        hc_down_i8_actq_pass256<0>(sm.epi, a, acc0, acc1, m0, n0, cnt, wr, wc, lane);
        hc_down_i8_actq_pass256<1>(sm.epi, a, acc0, acc1, m0, n0, cnt, wr, wc, lane);
    }
    if (do_inj && wc == 0 && c < a.streams) {
        const float vals[8] = {inj_acc[0], inj_acc[1], inj_acc[2], inj_acc[3],
                               inj_acc[4], inj_acc[5], inj_acc[6], inj_acc[7]};
        const int rbase = wr * 16 + 8 * h;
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
#else
    (void)a;
#endif
}

// LDS 1x4 WMMA helper: reuses 1 ds_load_b64 of xs across 4 N-tiles (1.25 LDS loads/WMMA, 0 global_load in kk!).
__device__ __forceinline__ void mma_i8_128_1x4(const int8_t* xs, const int8_t* ws, const float* x_sc, const float* w_sc,
                                               int wr, int wc, int lane, f32x8 (&acc)[4]) {
#if TF_DEVICE_WMMA_GFX12
    const int c = lane & 15, h = lane >> 4;
    const int arow = wr * 16 + c;
    const int b0 = wc * 64 + c, b1 = b0 + 16, b2 = b0 + 32, b3 = b0 + 48;
    i32x8 d0 = i32x8{}, d1 = i32x8{}, d2 = i32x8{}, d3 = i32x8{};
#pragma clang loop unroll(disable)
    for (int kk = 0; kk < 8; ++kk) {
        const int u = 2 * kk + h;
        const i32x2 a0 = *reinterpret_cast<const i32x2*>(xs + hc_i8_off128(arow, u));
        const i32x2 w0 = *reinterpret_cast<const i32x2*>(ws + hc_i8_off128(b0, u));
        const i32x2 w1 = *reinterpret_cast<const i32x2*>(ws + hc_i8_off128(b1, u));
        const i32x2 w2 = *reinterpret_cast<const i32x2*>(ws + hc_i8_off128(b2, u));
        const i32x2 w3 = *reinterpret_cast<const i32x2*>(ws + hc_i8_off128(b3, u));
        d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, w0, d0, false);
        d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, w1, d1, false);
        d2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, w2, d2, false);
        d3 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, w3, d3, false);
    }
    const int rbase = wr * 16 + 8 * h;
    const f32x4 sa = *reinterpret_cast<const f32x4*>(x_sc + rbase);
    const f32x4 sb = *reinterpret_cast<const f32x4*>(x_sc + rbase + 4);
    deq_i32_fma(sa, sb, w_sc[b0], d0, acc[0]);
    deq_i32_fma(sa, sb, w_sc[b1], d1, acc[1]);
    deq_i32_fma(sa, sb, w_sc[b2], d2, acc[2]);
    deq_i32_fma(sa, sb, w_sc[b3], d3, acc[3]);
#else
    (void)xs; (void)ws; (void)x_sc; (void)w_sc; (void)wr; (void)wc; (void)lane; (void)acc;
#endif
}

// 512-thread (16 waves/CU) 64x256x128 INT8 HC down with full 32 KiB ws: ONLY 2 bar/kb, 1x4 WMMA, 2x less w_q L2!
template <int Kind, bool Diag>
__device__ __forceinline__ void hc_down_i8_m64ws32_body(const Exl3HcDownI8Args& a) {
#if TF_DEVICE_WMMA_GFX12
    const int bx = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    const int n0 = bx * 256;
    const int m0 = a.m0 + by * 64;
    const int rows_end = min(a.M, a.m0 + a.m_count);
    const int cnt = min(64, rows_end - m0);
    if (cnt <= 0 || n0 >= a.low) return;

    union DownI8M64Ws32Mem {
        struct {
            int8_t xs[64 * kHcI8BK];
            int8_t ws[256 * kHcI8BK];
            int8_t ws_inj[kHcI8MaxInj * kHcI8BK];
            float x_sc[64];
            float w_sc[256];
            float inj_sc[kHcI8MaxInj];
        } k;
        float epi[32][256 + 4];
    };
    __shared__ __attribute__((aligned(16))) DownI8M64Ws32Mem sm;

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

    f32x8 acc[4] = {f32x8{}, f32x8{}, f32x8{}, f32x8{}};
    f32x8 inj_acc = f32x8{};

    for (int st = 0; st < a.streams; ++st) {
        float rv[2] = {1.f, 1.f};
        if (do_norm && xc8 == 0) {
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int rloc = xr0 + 32 * q;
                if (rloc < cnt) {
                    const long long grow = m0 + rloc;
                    rv[q] = compute_rinv(a.part_sq, grow, st, a.streams, a.nb_h, a.hidden, a.eps);
                    if (bx == 0 && a.rinv_out != nullptr) a.rinv_out[grow * a.streams + st] = rv[q];
                }
            }
        }

        const int col_st = st * a.hidden;
        const int kb_st = st * kb_per_s;
        u32x4 rx[2], rw[4];
        u32x4 rwi = u32x4{0, 0, 0, 0};
        f32x4 sc0 = one4, sc1 = one4;
        float rw_sc = 0.f, rwi_sc = 0.f;

        auto fetch = [&](int kb) {
            const int col_k = col_st + kb * kHcI8BK;
            const int nb_g = kb_st + kb;
            if (do_norm) {
                sc0 = *gl(reinterpret_cast<const f32x4*>(a.scale + col_k + xc8 * 8));
                sc1 = *gl(reinterpret_cast<const f32x4*>(a.scale + col_k + xc8 * 8 + 4));
            }
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int rloc = min(xr0 + 32 * q, cnt - 1);
                rx[q] = *gl(reinterpret_cast<const u32x4*>(h_base + static_cast<long long>(m0 + rloc) * W + col_k + xc8 * 8));
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int wr_i = min(n0 + wr0 + 64 * q, a.low - 1);
                rw[q] = *gl(reinterpret_cast<const u32x4*>(a.w_q + static_cast<long long>(wr_i) * W + col_k + wc16 * 16));
            }
            if (tid < 256) rw_sc = a.w_sc[static_cast<long long>(min(n0 + tid, a.low - 1)) * n_kb_tot + nb_g];
            if (do_inj && wr0 < kHcI8MaxInj) {
                const int ir = a.low + min(wr0, a.streams - 1);
                rwi = *gl(reinterpret_cast<const u32x4*>(a.w_q + static_cast<long long>(ir) * W + col_k + wc16 * 16));
                if (wc16 == 0) rwi_sc = a.w_sc[static_cast<long long>(ir) * n_kb_tot + nb_g];
            }
        };
        auto stash = [&]() {
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                float v[8];
                unpack_raw8_scaled<Kind>(rx[q], sc0, sc1, do_norm, v);
                float sc_v = 0.f;
                const uint2 q2 = quant8_row128(v, sc_v);
                const int r = xr0 + 32 * q;
                *reinterpret_cast<uint2*>(sm.k.xs + hc_i8_off128(r, xc8)) = q2;
                if (xc8 == 0) sm.k.x_sc[r] = rv[q] * sc_v;
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) store_i8_128_swiz(sm.k.ws, wr0 + 64 * q, wc16, rw[q]);
            if (tid < 256) sm.k.w_sc[tid] = rw_sc;
            if (do_inj && wr0 < kHcI8MaxInj) {
                store_i8_128_swiz(sm.k.ws_inj, wr0, wc16, rwi);
                if (wc16 == 0) sm.k.inj_sc[wr0] = rwi_sc;
            }
        };

        fetch(0);
        for (int kb = 0; kb < kb_per_s; ++kb) {
            if (st > 0 || kb > 0) hc_lds_sync();
            stash();
            hc_lds_sync();
            if (kb + 1 < kb_per_s) fetch(kb + 1);
            mma_i8_128_1x4(sm.k.xs, sm.k.ws, sm.k.x_sc, sm.k.w_sc, wr, wc, lane, acc);
            if (do_inj && wc == 0) {
                const int ir = min(lane & 15, a.streams - 1);
                const int h = lane >> 4;
                mma_i8_128_1x1(sm.k.xs, sm.k.ws_inj, sm.k.x_sc, sm.k.inj_sc[ir], wr * 16 + (lane & 15), ir,
                               wr * 16 + 8 * h, h, inj_acc);
            }
        }
    }

    const int h = lane >> 4, c = lane & 15;
    const float inv_s = 1.f / static_cast<float>(a.streams);
    if constexpr (Diag) {
        if (a.z_out != nullptr) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = n0 + wc * 64 + 16 * j + c;
                if (col >= a.low) continue;
                const float vals[8] = {acc[j][0], acc[j][1], acc[j][2], acc[j][3],
                                       acc[j][4], acc[j][5], acc[j][6], acc[j][7]};
                const int rbase = wr * 16 + 8 * h;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int rloc = rbase + e;
                    if (rloc < cnt) a.z_out[(m0 + rloc) * (a.low + a.streams) + col] = vals[e];
                }
            }
        }
    }
    if (a.act_q != nullptr) {
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int rp = pass * 32;
            if (rp < cnt) {
                hc_lds_sync();
                if ((wr >> 1) == pass) {
                    const int r_in = (wr & 1) * 16 + 8 * h;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int cloc = wc * 64 + 16 * j + c;
#pragma unroll
                        for (int e = 0; e < 8; ++e) sm.epi[r_in + e][cloc] = i8_fast_silu(acc[j][e] * inv_s);
                    }
                }
                hc_lds_sync();
                hc_down_i8_emit_q<256, 32>(sm.epi, a, m0, n0, cnt, rp);
            }
        }
    }
    if (do_inj && wc == 0 && c < a.streams) {
        const float vals[8] = {inj_acc[0], inj_acc[1], inj_acc[2], inj_acc[3],
                               inj_acc[4], inj_acc[5], inj_acc[6], inj_acc[7]};
        const int rbase = wr * 16 + 8 * h;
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
#else
    (void)a;
#endif
}
