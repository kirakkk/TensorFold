// Extracted by kirakkk from indexer_fast.hpp. Include inside its anonymous namespace. See NOTICE.

// Per-row scratch for multi-WG top-512 select (43072 B, 64-byte aligned, zeroed once at init and self-cleared by k3).
struct FnSelWork {
    int hist[2048];
    int gt_cnt;
    int eq_cnt;
    int t11;
    int need11;
    int eq_total;
    int pad[11];
    int gt_b[512];
    unsigned eq_k[4096];
    int eq_b[4096];
};

extern "C" __global__ void __launch_bounds__(256)
tf_fn_idx_sel_k1_hist(const float* __restrict__ scores, long long stride, const int* __restrict__ complete,
                      void* __restrict__ work_v, int top) {
    const int r = blockIdx.y, wg = blockIdx.x, nwg = gridDim.x, t = threadIdx.x;
    const int nb = complete[r];
    if (nb <= top) return;
    __shared__ int sh[2048];
    for (int i = t; i < 2048; i += 256) sh[i] = 0;
    __syncthreads();
    const float* sc = scores + r * stride;
    const int nb4 = nb >> 2;
    const int chunk4 = (nb4 + nwg - 1) / nwg;
    const int lo4 = wg * chunk4, hi4 = min(nb4, lo4 + chunk4);
    for (int i = lo4 + t; i < hi4; i += 256) {
        const FnF32x4 v = fn_ld_g_f4(sc + (i << 2));
        atomicAdd(&sh[fn_order(v[0]) >> 21], 1);
        atomicAdd(&sh[fn_order(v[1]) >> 21], 1);
        atomicAdd(&sh[fn_order(v[2]) >> 21], 1);
        atomicAdd(&sh[fn_order(v[3]) >> 21], 1);
    }
    if (wg == nwg - 1 && (nb4 << 2) + t < nb) atomicAdd(&sh[fn_order(fn_ld_g(sc + (nb4 << 2) + t)) >> 21], 1);
    __syncthreads();
    FnSelWork* work = static_cast<FnSelWork*>(work_v);
    int* gh = work[r].hist;
    for (int i = t; i < 2048; i += 256) {
        const int c = sh[i];
        if (c) atomicAdd(&gh[i], c);
    }
}

extern "C" __global__ void __launch_bounds__(256)
tf_fn_idx_sel_k2_gather(const float* __restrict__ scores, long long stride, const int* __restrict__ complete,
                        void* __restrict__ work_v, int top) {
    const int r = blockIdx.y, wg = blockIdx.x, nwg = gridDim.x, t = threadIdx.x;
    const int nb = complete[r];
    if (nb <= top) return;
    FnSelWork* work = static_cast<FnSelWork*>(work_v);
    __shared__ int s_waves[8], s_t11, s_eq_total, s_gt_n, s_eq_n, s_gt_off, s_eq_off;
    __shared__ int l_gt[512];
    __shared__ unsigned l_eq_k[512];
    __shared__ int l_eq_b[512];

    const int* gh = work[r].hist;
    int s8 = 0, d[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        d[j] = gh[2047 - (t * 8 + j)];
        s8 += d[j];
    }
    const int lane = t & 31, wave = t >> 5;
    int x = s8;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up(x, off, 32);
        if (lane >= off) x += y;
    }
    __syncthreads();
    if (lane == 31) s_waves[wave] = x;
    __syncthreads();
    if (wave == 0) {
        int w = lane < 8 ? s_waves[lane] : 0;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int y = __shfl_up(w, off, 32);
            if (lane >= off) w += y;
        }
        if (lane < 8) s_waves[lane] = w;
    }
    __syncthreads();
    const int pref = x - s8 + (wave > 0 ? s_waves[wave - 1] : 0);
    if (pref < top && pref + s8 >= top) {
        int above = pref, off = 0;
#pragma unroll
        for (int j = 0; j < 7; ++j) {
            if (above + d[j] < top) {
                above += d[j];
                off = j + 1;
            } else {
                break;
            }
        }
        const int bin = 2047 - (t * 8 + off);
        s_t11 = bin;
        s_eq_total = d[off];
        if (wg == 0) {
            work[r].t11 = bin;
            work[r].need11 = top - above;
            work[r].eq_total = d[off];
        }
    }
    if (t == 0) {
        s_gt_n = 0;
        s_eq_n = 0;
    }
    __syncthreads();
    if (s_eq_total > 4096) return;

    const unsigned t11 = static_cast<unsigned>(s_t11);
    const float* sc = scores + r * stride;
    const int nb4 = nb >> 2;
    const int chunk4 = (nb4 + nwg - 1) / nwg;
    const int lo4 = wg * chunk4, hi4 = min(nb4, lo4 + chunk4);
    for (int i = lo4 + t; i < hi4; i += 256) {
        const FnF32x4 v = fn_ld_g_f4(sc + (i << 2));
        const int bbase = i << 2;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const unsigned k = fn_order(v[c]);
            const unsigned hi = k >> 21;
            if (hi > t11) {
                const int idx = atomicAdd(&s_gt_n, 1);
                if (idx < 512) l_gt[idx] = bbase + c;
            } else if (hi == t11) {
                const int idx = atomicAdd(&s_eq_n, 1);
                if (idx < 512) {
                    l_eq_k[idx] = k;
                    l_eq_b[idx] = bbase + c;
                } else {
                    const int gi = atomicAdd(&work[r].eq_cnt, 1);
                    if (gi < 4096) {
                        work[r].eq_k[gi] = k;
                        work[r].eq_b[gi] = bbase + c;
                    }
                }
            }
        }
    }
    if (wg == nwg - 1 && (nb4 << 2) + t < nb) {
        const int b = (nb4 << 2) + t;
        const unsigned k = fn_order(fn_ld_g(sc + b));
        const unsigned hi = k >> 21;
        if (hi > t11) {
            const int idx = atomicAdd(&s_gt_n, 1);
            if (idx < 512) l_gt[idx] = b;
        } else if (hi == t11) {
            const int idx = atomicAdd(&s_eq_n, 1);
            if (idx < 512) {
                l_eq_k[idx] = k;
                l_eq_b[idx] = b;
            } else {
                const int gi = atomicAdd(&work[r].eq_cnt, 1);
                if (gi < 4096) {
                    work[r].eq_k[gi] = k;
                    work[r].eq_b[gi] = b;
                }
            }
        }
    }
    __syncthreads();
    const int n_gt = min(s_gt_n, 512);
    const int n_eq = min(s_eq_n, 512);
    if (t == 0) {
        s_gt_off = n_gt ? atomicAdd(&work[r].gt_cnt, n_gt) : 0;
        s_eq_off = n_eq ? atomicAdd(&work[r].eq_cnt, n_eq) : 0;
    }
    __syncthreads();
    for (int i = t; i < n_gt; i += 256) work[r].gt_b[s_gt_off + i] = l_gt[i];
    for (int i = t; i < n_eq; i += 256) {
        const int gi = s_eq_off + i;
        if (gi < 4096) {
            work[r].eq_k[gi] = l_eq_k[i];
            work[r].eq_b[gi] = l_eq_b[i];
        }
    }
}

extern "C" __global__ void __launch_bounds__(512)
tf_fn_idx_sel_k3_finish(const float* __restrict__ scores, long long stride, const int* __restrict__ complete,
                        const int* __restrict__ ends, void* __restrict__ work_v, int* __restrict__ keys,
                        long long key_stride, int* __restrict__ count, int* __restrict__ sparse, int top, int ratio) {
    const int r = blockIdx.x, t = threadIdx.x;
    const int nb = complete[r], end = ends[r];
    if (nb <= top) {
        if (t == 0) {
            count[r] = end;
            sparse[r] = 0;
        }
        return;
    }
    FnSelWork* work = static_cast<FnSelWork*>(work_v);
    __shared__ int hist[2048];
    __shared__ int s_out[512];
    __shared__ int s_waves[16];
    __shared__ int s_gt_cnt, s_tie_cnt, s_need;
    __shared__ unsigned s_cut;

    const unsigned t11 = static_cast<unsigned>(work[r].t11);
    const int eq_total = work[r].eq_total;
    const int need11 = work[r].need11;
    const int gt_n = work[r].gt_cnt;

    if (t < gt_n) s_out[t] = work[r].gt_b[t];
    if (t == 0) {
        s_gt_cnt = gt_n;
        s_tie_cnt = 0;
    }
    __syncthreads();
    for (int i = t; i < 2048; i += 512) work[r].hist[i] = 0;
    if (t == 0) {
        work[r].gt_cnt = 0;
        work[r].eq_cnt = 0;
    }
    __syncthreads();

    if (eq_total <= 4096) {
        const unsigned* eq_k = work[r].eq_k;
        const int* eq_b = work[r].eq_b;
        unsigned prefix = t11 << 21, mask = 0xFFE00000u;
        int need = need11;
        for (int shift = 14; shift >= 0; shift -= 7) {
            if (t < 128) hist[t] = 0;
            __syncthreads();
            for (int i = t; i < eq_total; i += 512) {
                const unsigned k = eq_k[i];
                if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 127u], 1);
            }
            __syncthreads();
            if (t == 0) {
                int above = 0, bin = 127;
                while (bin > 0 && above + hist[bin] < need) above += hist[bin--];
                s_cut = prefix | (static_cast<unsigned>(bin) << shift);
                s_need = need - above;
            }
            __syncthreads();
            prefix = s_cut;
            need = s_need;
            mask |= 127u << shift;
        }
        for (int i = t; i < eq_total; i += 512) {
            const unsigned k = eq_k[i];
            if (k > prefix) s_out[atomicAdd(&s_gt_cnt, 1)] = eq_b[i];
            else if (k == prefix) hist[atomicAdd(&s_tie_cnt, 1)] = eq_b[i];
        }
        __syncthreads();
        const int tie_cnt = s_tie_cnt;
        if (need > 0) {
            if (tie_cnt <= need) {
                for (int i = t; i < tie_cnt; i += 512) s_out[atomicAdd(&s_gt_cnt, 1)] = hist[i];
            } else {
                for (int i = t; i < tie_cnt; i += 512) {
                    const int bi = hist[i];
                    int rank = 0;
                    for (int j = 0; j < tie_cnt; ++j) rank += (hist[j] < bi);
                    if (rank < need) s_out[atomicAdd(&s_gt_cnt, 1)] = bi;
                }
            }
        }
        __syncthreads();
    } else {
        fn_select_fallback512(scores + r * stride, nb, t11, need11, hist, s_out, s_waves, &s_cut, &s_need, t);
    }

    fn_sort512(s_out, t);

    int* row = keys + r * key_stride;
    const int b = s_out[t];
    if (ratio == 4) {
        const FnU32x4 tok = {static_cast<uint32_t>(b * 4), static_cast<uint32_t>(b * 4 + 1),
                             static_cast<uint32_t>(b * 4 + 2), static_cast<uint32_t>(b * 4 + 3)};
        fn_st_g_u4(row + t * 4, tok);
    } else {
        for (int j = 0; j < ratio; ++j) row[t * ratio + j] = b * ratio + j;
    }
    for (int k = nb * ratio + t; k < end; k += 512) row[top * ratio + k - nb * ratio] = k;
    if (t == 0) {
        count[r] = top * ratio + end - nb * ratio;
        sparse[r] = 1;
    }
}
