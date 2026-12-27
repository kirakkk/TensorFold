#pragma once
#include "hkv_codec.hpp"

namespace hkv {
using Policy = hkv_qwen_policy_t;
using State = hkv_qwen_state_t;
using Query = hkv_qwen_query_t;
constexpr u32 tile = 8;
constexpr u32 seeds = 12 * 64 * 3;

enum Path { dense, exact, decode, question, prefill };

HKV_HD Path path(const Policy& p) {
    if (p.q.offset + p.q.rows <= 2048) return dense;
    if (p.mode == HKV_MODE_EXACT || p.is_spec_verify) return exact;
    if (p.q.rows == 1) return decode;
    return p.q.rows <= 64 ? question : prefill;
}

inline bool valid(const Query* q) {
    return q && q->rows && q->iq && uint64_t(q->offset) + q->rows <= INT32_MAX &&
           q->blocks >= (q->offset + q->rows) / 4 && q->blocks <= INT32_MAX / 4 && (!q->blocks || q->index) &&
           idx_size(q->index_bytes);
}

inline bool valid(const Policy* p) {
    return p && valid(&p->q) && p->epoch && p->mode <= HKV_MODE_HKV && p->is_spec_verify <= 1 &&
           (!p->refresh_interval || p->refresh_interval == 16 || p->refresh_interval == 32) && p->ids &&
           p->counts && p->committed && p->pending && p->committed != p->pending && p->id_stride <= INT32_MAX;
}

HKV_HD u32 complete(const Policy& p) {
    return (p.q.offset + p.q.rows) / 4;
}
HKV_HD u32 local_start(const Policy& p) {
    return p.q.offset / 4 > 64 ? p.q.offset / 4 - 64 : 0;
}
HKV_HD u32 limit(const Policy& p) {
    const u32 wide = 2048 + complete(p) - local_start(p);
    return path(p) == prefill && wide < complete(p) ? wide : complete(p);
}

// Reuse eight rows of scores. The full index is only scanned for the group pass or non-grouped selection.
struct Work {
    float groups[8][512];
    u32 rank[8][512], extra[seeds], combined[1536], candidates;
};

HKV_HD u32* candidate_ids(Work* w) {
    return reinterpret_cast<u32*>(w + 1);
}
HKV_HD float* scores(const Policy& p, Work* w) {
    return reinterpret_cast<float*>(candidate_ids(w) + limit(p));
}

inline uint64_t bytes_for(const Policy& p) {
    return sizeof(Work) + sizeof(u32) * limit(p) + sizeof(float) * uint64_t(tile) * complete(p);
}

inline int check(const Policy* p, void* scratch, uint64_t bytes) {
    if (!valid(p) || !scratch || (uintptr_t(scratch) & 7)) return HKV_INVALID;
    const auto which = path(*p);
    u32 needed = which == dense ? p->q.offset + p->q.rows : HKV_EXACT_STRIDE;
    if (which == question) needed = 4100;
    if (which == decode) needed = HKV_WIDE_STRIDE;
    return p->id_stride >= needed && bytes >= bytes_for(*p) ? HKV_OK : HKV_CAPACITY;
}

HKV_HD bool reuse(const Policy& p) {
    if (path(p) != decode) return false;
    const State& c = *p.committed;
    const u32 interval = p.refresh_interval ? p.refresh_interval : 32;
    return c.epoch == p.epoch && c.end == p.q.offset && c.refresh_end > 2048 && c.count >= HKV_TOP && c.count <= HKV_EXPANDED &&
           c.refresh_end <= c.end && c.end - c.refresh_end + 1 <= interval - (c.warm ? 0 : 1);
}

// The pinned Qwen4 path uses eight equal floor(S/8) means. Remaining rows still participate in reranking.
HKV_HD float group_mean(const Policy& p, u32 g, u32 d) {
    const u32 n = p.q.rows / 8;
    float sum = 0;
    for (u32 r = 0; r < n; ++r) sum += p.q.iq[(size_t(g) * n + r) * 512 + d];
    return sum / float(n);
}

// Min-heap by score (higher id loses a tie), or max-heap by id for chronological output.
HKV_HD bool before(u32 a, u32 b, const float* sc) {
    return sc && sc[a] != sc[b] ? sc[a] < sc[b] : a > b;
}

HKV_HD void sift(u32* v, u32 n, u32 i, const float* sc) {
    const u32 x = v[i];
    while (2 * i + 1 < n) {
        u32 c = 2 * i + 1;
        if (c + 1 < n && before(v[c + 1], v[c], sc)) ++c;
        if (!before(v[c], x, sc)) break;
        v[i] = v[c];
        i = c;
    }
    v[i] = x;
}

HKV_HD void sort(u32* v, u32 n, const float* sc = nullptr) {
    for (u32 i = n / 2; i; --i) sift(v, n, i - 1, sc);
    while (n > 1) {
        --n;
        const u32 x = v[0];
        v[0] = v[n];
        v[n] = x;
        sift(v, n, 0, sc);
    }
}

HKV_HD u32 best(const float* sc, u32 n, u32 k, u32* out) {
    if (n < k) k = n;
    for (u32 i = 0; i < k; ++i) out[i] = i;
    for (u32 i = k / 2; i; --i) sift(out, k, i - 1, sc);
    for (u32 i = k; i < n; ++i) {
        if (before(out[0], i, sc)) {
            out[0] = i;
            sift(out, k, 0, sc);
        }
    }
    return k;
}

HKV_HD u32 unique(u32* v, u32 n) {
    sort(v, n);
    u32 m = 0;
    for (u32 i = 0; i < n; ++i)
        if (!m || v[i] != v[m - 1]) v[m++] = v[i];
    return m;
}

HKV_HD void merge_groups(const Policy& p, Work* w) {
    auto* ids = candidate_ids(w);
    u32 n = 0;
    for (u32 g = 0; g < 8; ++g)
        for (u32 j = 0; j < 256; ++j) w->extra[n++] = w->rank[g][j];
    n = unique(w->extra, n);
    u32 m = 0;
    for (u32 i = 0; i < n && w->extra[i] < local_start(p); ++i) ids[m++] = w->extra[i];
    for (u32 b = local_start(p); b < complete(p); ++b) ids[m++] = b;
    w->candidates = m;
}

// Fall back to the whole visible index whenever the grouped shortlist underfills.
HKV_HD bool grouped_row(const Policy& p, Work* w, u32 r) {
    const u32 visible = (p.q.offset + r + 1) / 4;
    return path(p) == prefill && visible > HKV_TOP && w->candidates >= HKV_TOP &&
           candidate_ids(w)[HKV_TOP - 1] < visible;
}

HKV_HD void remember(const Policy& p, const u32* blocks, u32 n, bool warm) {
    State& next = *p.pending;
    next.epoch = p.epoch;
    next.end = next.refresh_end = p.q.offset + p.q.rows;
    next.warm = warm;
    next.count = n;
    for (u32 i = 0; i < n; ++i) next.blocks[i] = blocks[i];
}

HKV_HD void emit(const Policy& p, u32 r, const u32* ids, u32 n, u32 tail) {
    auto* row = p.ids + size_t(r) * p.id_stride;
    u32 j = 0;
    for (u32 i = 0; i < n; ++i)
        for (u32 t = 0; t < 4; ++t) row[j++] = int32_t(ids[i] * 4 + t);
    for (u32 t = tail; t <= p.q.offset + r; ++t) row[j++] = int32_t(t);
    p.counts[r] = int32_t(j);
}

HKV_HD void select_row(const Policy& p, Work* w, u32 r, u32 slot) {
    const auto which = path(p);
    const u32 visible = (p.q.offset + r + 1) / 4;
    if (!r) remember(p, nullptr, 0, false);
    if (which == dense) return emit(p, r, nullptr, 0, 0);
    if (reuse(p)) {
        const State& c = *p.committed;
        remember(p, c.blocks, c.count, c.warm != 0);
        p.pending->refresh_end = c.refresh_end;
        return emit(p, r, c.blocks, c.count, c.refresh_end / 4 * 4);
    }
    const bool grouped = grouped_row(p, w, r);
    const auto* candidates = candidate_ids(w);
    u32 count = visible;
    if (grouped) {
        count = w->candidates;
        while (count && candidates[count - 1] >= visible) --count;
    }
    auto* rank = w->rank[slot];
    const auto* sc = scores(p, w) + size_t(slot) * complete(p);
    const u32 n = best(sc, count, HKV_TOP, rank);
    if (which == question && r + 12 >= p.q.rows) {
        sort(rank, n, sc);
        const u32 start = p.q.rows > 12 ? p.q.rows - 12 : 0;
        auto* ext = w->extra + (r - start) * 64 * 3;
        for (u32 j = 0; j < 64; ++j) {
            const u32 b = rank[j];
            ext[3 * j] = b ? b - 1 : b;
            ext[3 * j + 1] = b;
            ext[3 * j + 2] = b + 1 < complete(p) ? b + 1 : b;
        }
    }
    sort(rank, n);
    if (grouped)
        for (u32 j = 0; j < n; ++j) rank[j] = candidates[rank[j]];
    emit(p, r, rank, n, visible * 4);
    if (which == decode) remember(p, rank, n, false);
}

HKV_HD void expand(const Policy& p, Work* w) {
    const u32 last = p.q.rows - 1;
    const auto* row = p.ids + size_t(last) * p.id_stride;
    const u32 tail = p.q.rows < 12 ? p.q.rows : 12;
    u32 n = unique(w->extra, tail * 64 * 3);
    const u32 exact_n = u32(p.counts[last]) / 4;
    // Match the capped union rule: prioritize expanded IDs, then the available prefix of the last row.
    if (n > HKV_EXPANDED) n = HKV_EXPANDED;
    for (u32 i = 0; i < n; ++i) w->combined[i] = w->extra[i];
    for (u32 i = 0; i < exact_n; ++i) w->combined[n + i] = u32(row[i * 4]) / 4;
    u32 total = unique(w->combined, n + exact_n);
    if (total > HKV_EXPANDED) {
        for (u32 i = 0; i < n; ++i) w->combined[i] = w->extra[i];
        for (u32 i = 0; i < HKV_EXPANDED - n; ++i) w->combined[n + i] = u32(row[i * 4]) / 4;
        total = unique(w->combined, HKV_EXPANDED);
    }
    remember(p, w->combined, total, true);
    emit(p, last, w->combined, total, complete(p) * 4);
}

inline bool valid_commit(State* dst, const State* next, uint64_t epoch, u32 offset, u32 rows, u32 accepted) {
    return dst && next && dst != next && epoch && rows && accepted <= rows && uint64_t(offset) + rows <= INT32_MAX;
}

HKV_HD int commit(State& dst, const State& next, uint64_t epoch, u32 offset, u32 rows, u32 accepted) {
    if (!accepted) return HKV_OK;
    if (next.epoch != epoch || (dst.epoch && dst.epoch != epoch)) return HKV_EPOCH;
    if (next.end != offset + rows || (dst.epoch && dst.end != offset) || next.count > HKV_EXPANDED)
        return HKV_RANGE;
    dst.epoch = epoch;
    dst.end = offset + accepted;
    dst.count = accepted == rows ? next.count : 0;
    dst.refresh_end = dst.count ? next.refresh_end : dst.end;
    dst.warm = dst.count ? next.warm : 0;
    for (u32 i = 0; i < dst.count; ++i) dst.blocks[i] = next.blocks[i];
    return HKV_OK;
}
} // namespace hkv
