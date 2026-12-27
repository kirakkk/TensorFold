#include <hip/hip_runtime.h>
#include "hkv_policy.hpp"

using namespace hkv;
namespace {
int launched() {
    return hipGetLastError() == hipSuccess ? HKV_OK : HKV_LAUNCH;
}

template <int N> __device__ void pack_vector(float x, byte* r, byte* s) {
    const u32 d = threadIdx.x;
    __shared__ float peaks[N];
    if (d < N) peaks[d] = fabsf(x);
    __syncthreads();
    for (u32 n = N / 2; n; n /= 2) {
        if (d < n) peaks[d] = fmaxf(peaks[d], peaks[d + n]);
        __syncthreads();
    }
    const u16 bits = scale_bits(peaks[0]);
    if (!d) put16(s, bits);
    if (d < N) r[d] = quant(x, scale(bits));
}

__global__ void __launch_bounds__(256) pack_kv(hkv_qwen_pack_t p) {
    const u32 b = blockIdx.x, i = blockIdx.y, d = threadIdx.x;
    auto* r = static_cast<byte*>(p.records) + size_t(b) * p.record_bytes;
    const u16 x = vector_ptr(p, b, i)[d];
    if (p.record_bytes == HKV_KV_BF16)
        put16(r + 2 * (256 * i + d), x);
    else
        pack_vector<256>(fp(x), r + i * 256, r + 4096 + 2 * i);
}

__device__ float wave_sum(float x) {
    for (int m = 16; m; m /= 2) x += __shfl_xor(x, m, 32);
    return x;
}

__global__ void __launch_bounds__(128) pack_index(hkv_qwen_index_t p) {
    const u32 b = blockIdx.x, d = threadIdx.x;
    __shared__ float sums[4], normed[128];
    u16 v;
    if (p.pooled)
        v = p.pooled[size_t(b) * 128 + d];
    else {
        const float x = mean(p, b, d);
        const float sum = wave_sum(x * x);
        if (!(d % 32)) sums[d / 32] = sum;
        __syncthreads();
        const float inv = 1.f / sqrtf((sums[0] + sums[1] + sums[2] + sums[3]) / 128 + p.eps);
        normed[d] = fp(bf(x * inv * p.weight[d]));
        __syncthreads();
        v = rotate(normed, d, (p.first_block + b) * 4, p.theta);
    }
    auto* r = static_cast<byte*>(p.records) + size_t(b) * p.record_bytes;
    if (p.record_bytes == HKV_IDX_BF16)
        put16(r + 2 * d, v);
    else {
        pack_vector<128>(fp(v), r, r + 128);
        if (!d) put16(r + 130, 0);
    }
}

__device__ float wave_score(const Query& q, const float* iq, u32 b) {
    float dot[4] = {};
    for (u32 d = threadIdx.x % 32; d < 128; d += 32) {
        const float x = key(q, b, d);
        for (u32 h = 0; h < 4; ++h) dot[h] += iq[h * 128 + d] * x;
    }
    float total = 0;
    for (int h = 0; h < 4; ++h) total += fmaxf(wave_sum(dot[h]), 0.f);
    return total / sqrtf(128.f);
}

__global__ void __launch_bounds__(256) score_all(Query q, float* out, u32 start) {
    const u32 b = blockIdx.x * 8 + threadIdx.x / 32, r = start + blockIdx.y;
    if (b >= q.blocks) return;
    const float sc = b < (q.offset + r + 1) / 4 ? wave_score(q, q.iq + size_t(r) * 512, b) : -INFINITY;
    if (!(threadIdx.x % 32)) out[size_t(r) * q.blocks + b] = sc;
}

__global__ void __launch_bounds__(256) means(Policy p, Work* w) {
    const u32 i = blockIdx.x * 256 + threadIdx.x;
    w->groups[i / 512][i % 512] = group_mean(p, i / 512, i % 512);
}

__global__ void __launch_bounds__(256) score_tile(Policy p, Work* w, u32 start, bool groups) {
    if (reuse(p)) return;
    const u32 j = blockIdx.x * 8 + threadIdx.x / 32, slot = blockIdx.y, r = start + slot;
    const bool subset = !groups && grouped_row(p, w, r);
    if (j >= (subset ? w->candidates : complete(p))) return;
    const u32 b = subset ? candidate_ids(w)[j] : j;
    if (!groups && b >= (p.q.offset + r + 1) / 4) return;
    const auto* iq = groups ? w->groups[slot] : p.q.iq + size_t(r) * 512;
    const float sc = wave_score(p.q, iq, b);
    if (!(threadIdx.x % 32)) scores(p, w)[size_t(slot) * complete(p) + j] = sc;
}

// Bounded heap per row. All group merging, tail expansion and state updates stay on the stream.
__global__ void group_top(Policy p, Work* w) {
    const u32 g = blockIdx.x;
    best(scores(p, w) + size_t(g) * complete(p), complete(p), 256, w->rank[g]);
}

__global__ void combine(Policy p, Work* w) {
    merge_groups(p, w);
}
__global__ void rank_rows(Policy p, Work* w, u32 start) {
    select_row(p, w, start + blockIdx.x, blockIdx.x);
}
__global__ void warm_last(Policy p, Work* w) {
    expand(p, w);
}
__global__ void publish(State* dst, const State* pending, uint64_t epoch, u32 offset, u32 rows, u32 n,
                        int32_t* rc) {
    *rc = commit(*dst, *pending, epoch, offset, rows, n);
}

__global__ void __launch_bounds__(256) gather(hkv_qwen_compact_t p) {
    materialize(p, blockIdx.x, blockIdx.y, threadIdx.x, false);
    materialize(p, blockIdx.x, blockIdx.y, threadIdx.x, true);
}

__global__ void __launch_bounds__(256) translate(hkv_qwen_compact_t p) {
    const u32 r = blockIdx.x, n = u32(p.abs_counts[r]);
    __shared__ int bad;
    if (!threadIdx.x) bad = n > p.id_stride;
    __syncthreads();
    if (n <= p.id_stride) {
        for (u32 j = threadIdx.x; j < n; j += 256) {
            const size_t i = size_t(r) * p.id_stride + j;
            const int id = local_id(p, r, i);
            if (id < 0)
                atomicExch(&bad, 1);
            else
                p.local_ids[i] = id;
        }
    }
    __syncthreads();
    if (!threadIdx.x) {
        if (bad) atomicExch(p.status, HKV_RANGE);
        p.counts[r] = bad ? 0 : int32_t(n);
        p.sparse[r] = 1;
    }
}
} // namespace

extern "C" int hkv_qwen_pack_hip(const hkv_qwen_pack_t* p, void* stream) {
    if (!valid(p)) return HKV_INVALID;
    pack_kv<<<dim3(p->blocks, 16), 256, 0, hipStream_t(stream)>>>(*p);
    return launched();
}

extern "C" int hkv_qwen_index_hip(const hkv_qwen_index_t* p, void* stream) {
    if (!valid(p)) return HKV_INVALID;
    pack_index<<<p->blocks, 128, 0, hipStream_t(stream)>>>(*p);
    return launched();
}

extern "C" int hkv_qwen_scores_hip(const Query* q, float* out, void* stream) {
    if (!valid(q) || !out) return HKV_INVALID;
    if (!q->blocks) return HKV_OK;
    for (u32 r = 0; r < q->rows; r += 65535) {
        const u32 rows = q->rows - r < 65535 ? q->rows - r : 65535;
        score_all<<<dim3((q->blocks + 7) / 8, rows), 256, 0, hipStream_t(stream)>>>(*q, out, r);
        if (launched()) return HKV_LAUNCH;
    }
    return HKV_OK;
}

extern "C" int hkv_qwen_policy_select_hip(const Policy* p, void* scratch, uint64_t bytes, void* stream) {
    if (int rc = check(p, scratch, bytes)) return rc;
    auto* w = static_cast<Work*>(scratch);
    const hipStream_t s = hipStream_t(stream);
    if (path(*p) == prefill) {
        means<<<16, 256, 0, s>>>(*p, w);
        if (launched()) return HKV_LAUNCH;
        score_tile<<<dim3((complete(*p) + 7) / 8, 8), 256, 0, s>>>(*p, w, 0, true);
        if (launched()) return HKV_LAUNCH;
        group_top<<<8, 1, 0, s>>>(*p, w);
        if (launched()) return HKV_LAUNCH;
        combine<<<1, 1, 0, s>>>(*p, w);
        if (launched()) return HKV_LAUNCH;
    }
    for (u32 r = 0; r < p->q.rows; r += tile) {
        const u32 rows = p->q.rows - r < tile ? p->q.rows - r : tile;
        if (path(*p) != dense) {
            score_tile<<<dim3((complete(*p) + 7) / 8, rows), 256, 0, s>>>(*p, w, r, false);
            if (launched()) return HKV_LAUNCH;
        }
        rank_rows<<<rows, 1, 0, s>>>(*p, w, r);
        if (launched()) return HKV_LAUNCH;
    }
    if (path(*p) == question) {
        warm_last<<<1, 1, 0, s>>>(*p, w);
        if (launched()) return HKV_LAUNCH;
    }
    return HKV_OK;
}

extern "C" int hkv_qwen_policy_commit_hip(State* dst, const State* pending, uint64_t epoch, u32 offset, u32 rows,
                                          u32 n, int32_t* rc, void* stream) {
    if (!valid_commit(dst, pending, epoch, offset, rows, n) || !rc) return HKV_INVALID;
    publish<<<1, 1, 0, hipStream_t(stream)>>>(dst, pending, epoch, offset, rows, n, rc);
    return launched();
}

extern "C" int hkv_qwen_compact_hip(const hkv_qwen_compact_t* p, void* stream) {
    if (int rc = check(p)) return rc;
    const hipStream_t s = hipStream_t(stream);
    const u32 total = p->unique_blocks * 4 + p->hot_rows + p->tail_rows;
    if (hipMemsetAsync(p->status, 0, sizeof(int32_t), s) != hipSuccess) return HKV_LAUNCH;
    if (total) {
        gather<<<dim3(total, 2), 256, 0, s>>>(*p);
        if (launched()) return HKV_LAUNCH;
    }
    translate<<<p->rows, 256, 0, s>>>(*p);
    return launched();
}
