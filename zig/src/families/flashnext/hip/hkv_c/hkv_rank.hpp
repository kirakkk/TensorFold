#pragma once

HKV_ENTRY(mean_queries) {
    const u32 i = blockIdx.x * 256 + threadIdx.x, n = p.rows / 8;
    float sum = 0;
    for (u32 j = 0; j < n; ++j) sum += p.query[((i / 512) * n + j) * 512 + i % 512];
    p.means[i] = sum / float(n);
}

namespace {
__device__ u32 visible_cols(const HkvParams& p, u32 r) {
    if (!p.grouped) return p.width;
    const u32 n = (p.pos + p.begin + r + 1) / 4;
    return p.grouped == 1 ? p.extra[3137] + n - p.pos / 4 : n;
}
__device__ u32 regular_slot(const HkvParams& p, u32 col) {
    return col < p.extra[3137] ? p.extra[1025 + col] : p.history + col - p.extra[3137];
}
__device__ const byte* index_record(const HkvParams& p, u32 b) {
    return b < p.pos / 4 ? p.index + size_t(b) * p.index_bytes : p.trial + size_t(b - p.pos / 4) * p.index_bytes;
}
}

// BF16 follows the model's four 32-lane slices and xor tree. INT8 keeps the Zig scalar
// order within each head. Each lane accumulates an independent key, without contracting mul/add.
HKV_ENTRY(score_blocks) {
    const u32 r = blockIdx.y, t = threadIdx.x, n = visible_cols(p, r);
    const u32 col = blockIdx.x * (p.index_bytes == 132 ? 256 : 8) + (p.index_bytes == 132 ? t : t / 32);
    if (col >= n) return;
    const u32 slot = p.grouped == 1 ? regular_slot(p, col) : col;
    const u32 b = p.grouped == 1 ? (slot < p.history ? p.blocks[slot] : p.pos / 4 + slot - p.history) : col;
    const byte* k = index_record(p, b);
    const float* q = p.query + size_t(r) * 512;
    float dot[4] = {};
    if (p.index_bytes == 132) {
        const float s = scale(get16(k + 128));
#pragma unroll 8
        for (u32 d = 0; d < 128; ++d) {
            const float x = dequant(k[d], s);
#pragma unroll
            for (u32 h = 0; h < 4; ++h) dot[h] += q[h * 128 + d] * x;
        }
    } else {
        for (u32 d = t % 32; d < 128; d += 32) {
            const float x = fp(get16(k + d * 2));
            for (u32 h = 0; h < 4; ++h) dot[h] += q[h * 128 + d] * x;
        }
        for (float& v : dot) v = wave_sum(v);
        if (t % 32) return;
    }
    float total = 0;
    for (float v : dot) total += fmaxf(v, 0.f);
    p.scores[size_t(r) * p.width + col] = total / sqrtf(128.f);
}

namespace {
// Workgroup exclusive scan, also returning the total. Every caller uses exactly 8 waves.
__device__ u32 prefix256(u32 x, u32& total) {
    __shared__ u32 partial[8];
    const u32 d = threadIdx.x, lane = d % 32;
    u32 sum = x;
    for (int i = 1; i < 32; i *= 2) {
        const u32 a = __shfl_up(sum, i, 32);
        if (lane >= u32(i)) sum += a;
    }
    __syncthreads();
    if (lane == 31) partial[d / 32] = sum;
    __syncthreads();
    total = 0;
    for (u32 i = 0; i < 8; ++i) {
        if (i < d / 32) sum += partial[i];
        total += partial[i];
    }
    return sum - x;
}
__device__ u32 bits(float f) { return __float_as_uint(f); }
}

// The scores are nonnegative. Select a threshold by four radix digits, then emit in column
// order. An exclusive tie scan admits the lower block IDs first, including on all-zero rows.
HKV_ENTRY(top) {
    __shared__ u32 hist[256], prefix, left;
    const u32 r = blockIdx.x, d = threadIdx.x, n = visible_cols(p, r);
    const float* sc = p.scores + size_t(r) * p.width;
    u32* out = p.winners + size_t(r) * p.take;
    if (n <= p.take) {
        for (u32 i = d; i < p.take; i += 256) out[i] = i < n ? i : UINT32_MAX;
        return;
    }
    if (!d) { prefix = 0; left = p.take; }
    u32 mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[d] = 0;
        __syncthreads();
        const u32 key = prefix;
        for (u32 i = d; i < n; i += 256) {
            const u32 v = bits(sc[i]);
            if ((v & mask) == key) atomicAdd(&hist[(v >> shift) & 255], 1u);
        }
        __syncthreads();
        u32 total;
        const u32 above = prefix256(hist[255 - d], total);
        const u32 k = left;
        __syncthreads();
        if (above < k && k <= above + hist[255 - d]) {
            prefix = key | ((255 - d) << shift);
            left = k - above;
        }
        mask |= 255u << shift;
        __syncthreads();
    }
    const u32 lo = u32(uint64_t(n) * d / 256), hi = u32(uint64_t(n) * (d + 1) / 256);
    u32 equal = 0, greater = 0, total;
    for (u32 i = lo; i < hi; ++i) {
        const u32 v = bits(sc[i]);
        equal += v == prefix;
        greater += v > prefix;
    }
    const u32 before = prefix256(equal, total);
    u32 quota = before < left ? min(equal, left - before) : 0u;
    u32 at = prefix256(greater + quota, total);
    for (u32 i = lo; i < hi; ++i) {
        const u32 v = bits(sc[i]);
        if (v > prefix) out[at++] = i;
        else if (v == prefix && quota) { out[at++] = i; --quota; }
    }
}

// Track 5B. Select 256 per group strictly before the latest 64 blocks. If their union
// underfills, keeping every winner and filling by max(group score), then lower ID, is
// equivalent to walking the sorted reserves at ranks 257..512. A block outside all eight
// top-512 lists already has 512 better rivals in the group where its maximum occurs.
HKV_ENTRY(reserve_scores) {
    const u32 d = threadIdx.x;
    for (u32 i = d; i < p.width; i += 256) p.members[i] = 0;
    __syncthreads();
    for (u32 i = d; i < 2048; i += 256) atomicExch(p.members + p.winners[i], 1u);
    __syncthreads();
    u32 count = 0, total;
    for (u32 i = d; i < p.width; i += 256) {
        float v = p.scores[i];
        for (u32 g = 1; g < 8; ++g) v = fmaxf(v, p.scores[size_t(g) * p.width + i]);
        p.scores[i] = p.members[i] ? INFINITY : v;
        count += p.members[i];
    }
    prefix256(count, total);
    if (!d) p.extra[1024] = total < p.minimum;
}

// extra[0..512) is the supplemented union, [512..1024) is the independent last row.
// Only on underfill does the last row enlarge the IO set. Its additional blocks must never
// participate in earlier rows' reranking. extra[1025..3137) maps regular columns to IO slots.
HKV_ENTRY(merge_groups) {
    const u32 d = threadIdx.x, n = p.pos / 4;
    const bool small = p.width <= 512;
    if (small && !d) p.extra[1024] = 0;
    for (u32 i = d; i < 2112; i += 256) p.blocks[i] = UINT32_MAX;
    if (!small && p.extra[1024]) {
        for (u32 i = d; i < 512; i += 256) {
            atomicOr(p.members + p.extra[i], 1u);
            const u32 b = p.extra[512 + i];
            if (b < p.width) atomicOr(p.members + b, 2u);
        }
    }
    __syncthreads();
    const u32 lo = u32(uint64_t(n) * d / 256), hi = u32(uint64_t(n) * (d + 1) / 256);
    u32 size = 0, regular = 0, total;
    for (u32 i = lo; i < hi; ++i) {
        const u32 flags = small || i >= p.width ? 1u : p.members[i];
        size += flags != 0;
        regular += flags & 1;
    }
    u32 at = prefix256(size, total);
    u32 col = prefix256(regular, total);
    if (!d) p.extra[3137] = total;
    for (u32 i = lo; i < hi; ++i) {
        const u32 flags = small || i >= p.width ? 1u : p.members[i];
        if (flags & 1) p.extra[1025 + col++] = at;
        if (flags) p.blocks[at++] = i;
    }
}

// Small question chunks alone use the final 12 rows' top-64 neighbors. Keep the original
// bounded merge, including truncation before de-duplication when the union exceeds 1024.
HKV_ENTRY(expand_question) {
    u32* tmp = p.extra + p.rows * 64;
    u32* final = p.winners + (p.rows - 1) * 512;
    const u32 n = (p.pos + p.rows) / 4;
    u32 m = 0;
    for (u32 r = p.rows > 12 ? p.rows - 12 : 0; r < p.rows; ++r)
        for (u32 j = 0; j < 64; ++j) {
            const u32 b = p.extra[r * 64 + j];
            if (b >= n) continue;
            if (b) tmp[m++] = b - 1;
            tmp[m++] = b;
            if (b + 1 < n) tmp[m++] = b + 1;
        }
    m = min(1024u, hkv::unique(tmp, m));
    u32* merge = tmp + 2304;
    for (u32 i = 0; i < m; ++i) merge[i] = tmp[i];
    for (u32 i = 0; i < 512; ++i) merge[m + i] = final[i];
    u32 count = hkv::unique(merge, m + 512);
    if (count > 1024) {
        for (u32 i = 0; i < m; ++i) merge[i] = tmp[i];
        for (u32 i = m; i < 1024; ++i) merge[i] = final[i - m];
        count = hkv::unique(merge, 1024);
    }
    for (u32 i = 0; i < 1024; ++i) final[i] = i < count ? merge[i] : UINT32_MAX;
    tmp[0] = count;
}

// A question can select disjoint top sets. Bound the union on device, splitting only when
// necessary. The host sees the sorted history for IOCP plus the final warm list for reuse.
HKV_ENTRY(question_union) {
    const u32 n = p.pos / 4, d = threadIdx.x;
    for (u32 i = d; i < n; i += 256) p.members[i] = 0;
    for (u32 i = d; i <= 2112; i += 256) p.blocks[i] = UINT32_MAX;
    __syncthreads();
    const u32 stop = p.begin + p.length;
    const u32 end = stop * 512 + (p.grouped == 2 && stop == p.rows ? 512 : 0);
    for (u32 i = p.begin * 512 + d; i < end; i += 256) {
        const u32 b = p.winners[i];
        if (b < n) atomicExch(p.members + b, 1u);
    }
    __syncthreads();
    const u32 lo = u32(uint64_t(n) * d / 256), hi = u32(uint64_t(n) * (d + 1) / 256);
    u32 size = 0, total;
    for (u32 i = lo; i < hi; ++i) size += p.members[i];
    u32 at = prefix256(size, total);
    for (u32 i = lo; i < hi && at < 2113; ++i)
        if (p.members[i]) p.blocks[at++] = i;
}

namespace {
__device__ u32 slot_of(const HkvParams& p, u32 b) {
    if (b >= p.pos / 4) return p.history + b - p.pos / 4;
    u32 lo = 0, hi = p.history;
    while (lo < hi) {
        const u32 mid = (lo + hi) / 2;
        if (p.blocks[mid] < b) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}
}

HKV_ENTRY(rerank_ids) {
    const u32 r = blockIdx.x, d = threadIdx.x, end = p.pos + p.begin + r + 1;
    const u32 n = p.grouped == 2 && p.begin + r + 1 == p.rows ? p.extra[p.rows * 64] : min(512u, end / 4);
    const u32* best = p.winners + (r + (p.grouped >= 2 ? p.begin : 0)) * 512;
    int* dst = p.ids + size_t(r) * p.pitch;
    for (u32 i = d; i < n; i += 256) {
        const bool last = p.grouped == 1 && p.extra[1024] && r + 1 == p.rows;
        const u32 b = last ? slot_of(p, p.extra[512 + i]) :
            (p.grouped == 1 ? regular_slot(p, best[i]) : slot_of(p, best[i]));
        for (u32 j = 0; j < 4; ++j) dst[i * 4 + j] = b * 4 + j;
    }
    const u32 tail = p.history + (p.pos + p.begin + p.length) / 4 - p.pos / 4 + end / 4 - p.pos / 4;
    if (d < end % 4) dst[n * 4 + d] = tail * 4 + d - p.used;
    if (!d) { p.counts[r] = n * 4 + end % 4; p.listed[r] = 1; }
}

HKV_ENTRY(seed_warm) {
    const u32 i = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const u32 b = p.winners[(p.rows - 1) * 512 + i / 4];
    const u32 at = slot_of(p, __shfl(b, 0, 32)) * 4 + i % 4;
    vec(p.hot, h, p.hot_rows, i)[d] = vec(p.slot, h, p.stride, at)[d];
    if (!d && !h && !(i % 4)) p.members[i / 4] = b;
}
