#include "hkv_policy.hpp"
#include <algorithm>
#include <new>

using namespace hkv;

static void encode(const u16* x, u32 dims, byte* dst, byte* scales) {
    float peak = 0;
    for (u32 d = 0; d < dims; ++d) peak = fmaxf(peak, fabsf(fp(x[d])));
    const u16 s = scale_bits(peak);
    put16(scales, s);
    for (u32 d = 0; d < dims; ++d) dst[d] = quant(fp(x[d]), scale(s));
}

extern "C" int hkv_qwen_pack_cpu(const hkv_qwen_pack_t* p) {
    if (!valid(p)) return HKV_INVALID;
    for (u32 b = 0; b < p->blocks; ++b) {
        auto* r = static_cast<byte*>(p->records) + size_t(b) * p->record_bytes;
        for (u32 i = 0; i < 16; ++i) {
            const auto* x = vector_ptr(*p, b, i);
            if (p->record_bytes == HKV_KV_INT8)
                encode(x, 256, r + i * 256, r + 4096 + 2 * i);
            else
                for (u32 d = 0; d < 256; ++d) put16(r + 2 * (256 * i + d), x[d]);
        }
    }
    return HKV_OK;
}

static float tree(float* v) {
    for (int k = 16; k; k /= 2)
        for (int j = 0; j < k; ++j) v[j] += v[j + k];
    return v[0];
}

static void pool(const hkv_qwen_index_t& p, u32 b, u16* out) {
    float x[128], sq[128], sum = 0;
    for (u32 d = 0; d < 128; ++d) {
        x[d] = mean(p, b, d);
        sq[d] = x[d] * x[d];
    }
    for (u32 w = 0; w < 4; ++w) sum += tree(sq + 32 * w);
    const float inv = 1.f / sqrtf(sum / 128 + p.eps);
    for (u32 d = 0; d < 128; ++d) x[d] = fp(bf(x[d] * inv * p.weight[d]));
    for (u32 d = 0; d < 128; ++d) out[d] = rotate(x, d, (p.first_block + b) * 4, p.theta);
}

extern "C" int hkv_qwen_index_cpu(const hkv_qwen_index_t* p) {
    if (!valid(p)) return HKV_INVALID;
    for (u32 b = 0; b < p->blocks; ++b) {
        auto* r = static_cast<byte*>(p->records) + size_t(b) * p->record_bytes;
        u16 x[128];
        if (!p->pooled) pool(*p, b, x);
        const u16* src = p->pooled ? p->pooled + size_t(b) * 128 : x;
        if (p->record_bytes == HKV_IDX_INT8) {
            encode(src, 128, r, r + 128);
            put16(r + 130, 0);
        } else
            for (u32 d = 0; d < 128; ++d) put16(r + 2 * d, src[d]);
    }
    return HKV_OK;
}

static float score(const Query& q, const float* iq, u32 b) {
    float sums[4][32] = {};
    for (u32 d = 0; d < 128; ++d) {
        float x = key(q, b, d);
        for (u32 h = 0; h < 4; ++h) sums[h][d % 32] += iq[h * 128 + d] * x;
    }
    float total = 0;
    for (auto& s : sums) total += fmaxf(tree(s), 0.f);
    return total / sqrtf(128.f);
}

extern "C" int hkv_qwen_scores_cpu(const Query* q, float* out) {
    if (!valid(q) || !out) return HKV_INVALID;
    for (u32 r = 0; r < q->rows; ++r) {
        const u32 n = (q->offset + r + 1) / 4;
        for (u32 b = 0; b < q->blocks; ++b) {
            out[size_t(r) * q->blocks + b] = b < n ? score(*q, q->iq + size_t(r) * 512, b) : -INFINITY;
        }
    }
    return HKV_OK;
}

extern "C" uint64_t hkv_qwen_policy_scratch_bytes(const Policy* p) {
    return valid(p) ? bytes_for(*p) : 0;
}

extern "C" int hkv_qwen_policy_select_cpu(const Policy* p, void* scratch, uint64_t bytes) {
    if (int rc = check(p, scratch, bytes)) return rc;
    auto* w = new (scratch) Work;
    auto* sc = scores(*p, w);
    const bool grouped = path(*p) == prefill;
    if (grouped) {
        for (u32 g = 0; g < 8; ++g) {
            for (u32 d = 0; d < 512; ++d) w->groups[g][d] = group_mean(*p, g, d);
            for (u32 b = 0; b < complete(*p); ++b) sc[b] = score(p->q, w->groups[g], b);
            best(sc, complete(*p), 256, w->rank[g]);
        }
        merge_groups(*p, w);
    }
    const bool scan = path(*p) != dense && !reuse(*p);
    for (u32 r = 0; r < p->q.rows; ++r) {
        const u32 visible = (p->q.offset + r + 1) / 4;
        if (scan) {
            const bool subset = grouped_row(*p, w, r);
            for (u32 j = 0; j < (subset ? w->candidates : visible); ++j) {
                const u32 b = subset ? candidate_ids(w)[j] : j;
                if (b >= visible) break;
                sc[j] = score(p->q, p->q.iq + size_t(r) * 512, b);
            }
        }
        select_row(*p, w, r, 0);
    }
    if (path(*p) == question) expand(*p, w);
    return HKV_OK;
}

extern "C" int hkv_qwen_policy_commit_cpu(State* dst, const State* next, uint64_t epoch, u32 offset, u32 rows,
                                          u32 accepted) {
    if (!valid_commit(dst, next, epoch, offset, rows, accepted)) return HKV_INVALID;
    return commit(*dst, *next, epoch, offset, rows, accepted);
}

extern "C" int hkv_qwen_compact_cpu(const hkv_qwen_compact_t* p) {
    if (int rc = check(p)) return rc;
    *p->status = HKV_OK;
    for (u32 r = 0; r < p->rows; ++r) {
        p->counts[r] = 0;
        p->sparse[r] = 1;
        const u32 n = u32(p->abs_counts[r]);
        if (n > p->id_stride) return *p->status = HKV_RANGE;
        for (u32 j = 0; j < n; ++j) {
            const size_t i = size_t(r) * p->id_stride + j;
            const int id = local_id(*p, r, i);
            if (id < 0) return *p->status = HKV_RANGE;
            p->local_ids[i] = id;
        }
        p->counts[r] = int32_t(n);
    }
    const u32 total = p->unique_blocks * 4 + p->hot_rows + p->tail_rows;
    for (u32 t = 0; t < total; ++t)
        for (u32 h = 0; h < 2; ++h)
            for (u32 d = 0; d < 256; ++d) {
                materialize(*p, t, h, d, false);
                materialize(*p, t, h, d, true);
            }
    return HKV_OK;
}
