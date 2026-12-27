#include "test_hkv_fixture.hpp"

static void stage_and_codec(u32 width) {
    HkvParams p{};
    p.pos = 4099; p.rows = p.length = 8; p.stage_rows = 16; p.hot_rows = 8;
    p.index_bytes = width == 4128 ? 132 : 256;
    p.record_bytes = width;
    p.count = 2;
    const u32 first = p.pos / 4, stride = p.stage_rows;
    vector<float> k(8 * 512);
    vector<u16> v(k.size()), idx(8 * 640), stage(stride * 1024), raw(stride * 128), pooled(256);
    for (float& x : k) x = sample();
    for (auto* vec : {&v, &idx, &stage, &raw, &pooled}) for (u16& x : *vec) x = bf(sample());
    std::fill_n(stage.begin(), 256, u16(0)); // minimum scale and all-zero ties
    Dev<float> keys(k);
    Dev<u16> values(v), di(idx), ds(stage), dr(raw), dh(8 * 1024), dp(pooled);
    Dev<byte> trial(2 * p.index_bytes), records(2 * width), table((first + 2) * p.index_bytes);
    p.keys = keys.ptr; p.values = values.ptr; p.idx = di.ptr; p.stage = ds.ptr; p.raw = dr.ptr;
    p.hot = dh.ptr; p.pooled = dp.ptr; p.trial = trial.ptr; p.records = records.ptr; p.index = table.ptr;
    for (u32 r = 0; r < 8; ++r) {
        for (u32 h = 0; h < 2; ++h) for (u32 d = 0; d < 256; ++d) {
            const u32 i = r * 512 + h * 256 + d;
            stage[(h * stride + 3 + r) * 256 + d] = bf(k[i]);
            stage[((h + 2) * stride + 3 + r) * 256 + d] = v[i];
        }
        std::copy_n(&idx[r * 640 + 512], 128, &raw[(r + 3) * 128]);
    }
    RUN(stage_kv_idx, 8, 1, 256, p);
    CHECK(ds.read() == stage && dr.read() == raw);
    std::printf("PASS GPU stage width=%u\n", width);
    vector<byte> ref(2 * width), ik(2 * p.index_bytes);
    hkv_qwen_pack_t pk{stage.data(), stage.data() + 2 * stride * 256, stride, 2, width, ref.data()};
    hkv_qwen_index_t pi{pooled.data(), nullptr, nullptr, 0, first, 2, p.index_bytes, 0, 0, ik.data()};
    CHECK(!hkv_qwen_pack_cpu(&pk) && !hkv_qwen_index_cpu(&pi));
    RUN(pack_index, 2, 1, 128, p);
    CHECK(trial.read() == ik);
    RUN(pack_committed_blocks, 2, 16, 256, p);
    CHECK(records.read() == ref);
    auto table_host = table.read();
    CHECK(std::equal(ik.begin(), ik.end(), table_host.begin() + first * p.index_bytes));
    std::printf("PASS GPU pack width=%u index=%u\n", width, p.index_bytes);
    vector<u16> expected(8 * 1024);
    for (u32 b = 0; b < 2; ++b)
        for (u32 z = 0; z < 16; ++z) for (u32 d = 0; d < 256; ++d) {
            const byte* rec = &ref[b * width];
            u32 i = z * 256 + d;
            expected[(z / 4 * 8 + b * 4 + z % 4) * 256 + d] = width == 8192 ?
                get16(rec + 2 * i) : bf(dequant(rec[i], scale(get16(rec + 4096 + z * 2))));
        }
    CHECK(dh.read() == expected);
    Dev<u16> unpacked(expected.size());
    p.slot = unpacked.ptr; p.stride = 8;
    RUN(unpack_int8_to_bf16, 2, 16, 256, p);
    CHECK(unpacked.read() == expected);
    std::printf("PASS GPU unpack width=%u\n", width);

    // A 512-block resident prefix plus two staged full blocks. Every cut keeps a private raw tail.
    p.count = p.skip = 512; p.ranked = first; p.stride = 2080; p.pitch = 2112;
    vector<u32> active(512);
    for (u32 i = 0; i < 512; ++i) active[i] = i * 2;
    Dev<u32> blocks(active);
    Dev<int> ids(8 * p.pitch), counts(8), flags(8);
    Dev<u16> compact(p.stride * 1024);
    p.blocks = blocks.ptr; p.ids = ids.ptr; p.counts = counts.ptr; p.listed = flags.ptr; p.slot = compact.ptr;
    for (u32 len = 1; len <= 8; ++len) {
        p.length = len;
        const u32 full = (3 + len) / 4;
        RUN(gather, full * 4 + 3 + len, 4, 256, p);
        RUN(build_nonrefresh_ids, len, 1, 256, p);
        auto local = ids.read(), n = counts.read(), sparse = flags.read();
        const auto kv = compact.read();
        for (u32 r = 0; r < len; ++r) {
            const u32 used = 4 + r, base = 2048 + used / 4 * 4;
            CHECK(n[r] == int(2048 + used) && sparse[r] == 1);
            for (int j = 0; j < n[r]; ++j) {
                const u32 dst = local[r * p.pitch + j];
                CHECK(dst == (u32(j) < base ? u32(j) : u32(j) + full * 4));
                if (j < 2048) continue;
                for (u32 h = 0; h < 4; ++h) for (u32 d = 0; d < 256; ++d) {
                    const u32 row = j - 2048;
                    const u16 val = u32(j) < base ? expected[(h * 8 + row) * 256 + d] :
                                                       stage[(h * stride + row) * 256 + d];
                    CHECK(kv[(h * p.stride + dst) * 256 + d] == val);
                }
            }
        }
    }
    CHECK(ds.read() == stage && dr.read() == raw);
    p.count = 1;
    RUN(keep_tail, 2, 1, 256, p);
    for (u32 h = 0; h < 4; ++h)
        std::copy_n(&stage[(h * stride + 4) * 256], 512, &stage[h * stride * 256]);
    std::copy_n(&raw[512], 256, raw.begin());
    CHECK(ds.read() == stage && dr.read() == raw);
    std::printf("PASS GPU build_ids width=%u lengths=1..8 partial_keep=2\n", width);
}

static float cpu_score(const float* q, const byte* record, u32 width) {
    float acc[4][32] = {};
    for (u32 d = 0; d < 128; ++d) {
        const float x = width == 256 ? fp(get16(record + 2 * d)) : dequant(record[d], scale(get16(record + 128)));
        for (u32 h = 0; h < 4; ++h) acc[h][width == 256 ? d % 32 : 0] += q[h * 128 + d] * x;
    }
    float sum = 0;
    for (auto& a : acc) {
        if (width == 256) for (u32 w = 16; w; w /= 2) for (u32 j = 0; j < w; ++j) a[j] += a[j + w];
        sum += std::max(0.f, a[0]);
    }
    return sum / std::sqrt(128.f);
}

static vector<u32> best_ids(const vector<float>& scores, u32 take) {
    vector<u32> ids(scores.size());
    std::iota(ids.begin(), ids.end(), 0u);
    CHECK(take <= ids.size());
    std::partial_sort(ids.begin(), ids.begin() + take, ids.end(), [&](u32 a, u32 b) {
        return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
    });
    ids.resize(take);
    return ids;
}

static void order(vector<u32>& ids) {
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
}

static void ranking(u32 width, bool overlap) {
    const u32 n = 30003, rows = 1024, total = n + rows / 4, earlier = n - 64;
    vector<u16> pooled(total * 128);
    for (auto& x : pooled) x = bf(sample());
    vector<byte> index(total * width);
    hkv_qwen_index_t pi{pooled.data(), nullptr, nullptr, 0, 0, total, width, 0, 0, index.data()};
    CHECK(!hkv_qwen_index_cpu(&pi));
    vector<float> q(rows * 512);
    for (auto& x : q) x = sample();
    if (overlap) {
        // All eight means tie, but the final row's exact top set is independent.
        std::fill(q.begin(), q.end(), 0.f);
        for (u32 d = 0; d < 512; ++d) {
            q[(rows - 1) * 512 + d] = sample();
            q[(rows - 2) * 512 + d] = -q[(rows - 1) * 512 + d];
        }
    }
    Dev<byte> table(index);
    Dev<float> dq(q), scores(rows * 2369), means(4096);
    Dev<u32> winners(rows * 512), blocks(2112), members(total), extra(4096);
    Dev<int> ids(rows * 2052), counts(rows), flags(rows);
    HkvParams p{};
    p.pos = 4 * n + 3; p.rows = p.length = rows; p.index = table.ptr; p.index_bytes = width;
    p.trial = table.ptr + n * width; p.width = n; p.query = dq.ptr + (rows - 1) * 512;
    p.means = means.ptr; p.scores = scores.ptr; p.blocks = blocks.ptr; p.members = members.ptr;
    p.extra = extra.ptr; p.winners = winners.ptr; p.take = 512; p.minimum = 512;
    p.ids = ids.ptr; p.counts = counts.ptr; p.listed = flags.ptr; p.pitch = 2052;
    auto compute = [&](HkvParams a, u32 queries) {
        const u32 tile_size = width == 256 ? 8 : 256;
        RUN(score_blocks, (a.width + tile_size - 1) / tile_size, queries, 256, a);
        RUN(top, queries, 1, 256, a);
    };
    auto score = [&](const float* x, u32 b) { return cpu_score(x, &index[b * width], width); };
    compute(p, 1);
    auto actual = scores.read(n);
    vector<float> ref(total);
    float err = 0;
    for (u32 i = 0; i < total; ++i) {
        ref[i] = score(&q[(rows - 1) * 512], i);
        if (i < n) {
            CHECK(std::isfinite(actual[i]));
            err = std::max(err, std::abs(ref[i] - actual[i]));
        }
    }
    std::printf("scores width=%u blocks=%u max_abs=%.9g\n", width, n, double(err));
    CHECK(err == 0);
    auto last = best_ids(ref, 512);
    order(last);
    ref.resize(n);
    auto chosen = best_ids(ref, 512);
    order(chosen);
    CHECK(winners.read(512) == chosen);
    std::printf("PASS GPU scores width=%u top=512\n", width);

    p.query = dq.ptr;
    RUN(mean_queries, 16, 1, 256, p);
    vector<float> mean(4096), maximum(earlier);
    vector<u32> want;
    for (u32 g = 0; g < 8; ++g) {
        auto* x = &mean[g * 512];
        for (u32 r = 0; r < 128; ++r)
            for (u32 d = 0; d < 512; ++d) x[d] += q[(g * 128 + r) * 512 + d] / 128.f;
        ref.resize(earlier);
        for (u32 b = 0; b < earlier; ++b) {
            ref[b] = score(x, b);
            maximum[b] = std::max(maximum[b], ref[b]);
        }
        auto best = best_ids(ref, 256);
        want.insert(want.end(), best.begin(), best.end());
    }
    CHECK(means.read() == mean);
    order(want);
    const bool rescue = want.size() < 512;
    CHECK(rescue == overlap);
    if (rescue) {
        for (u32 b : want) maximum[b] = INFINITY;
        want = best_ids(maximum, 512);
        order(want);
    }
    for (u32 b = earlier; b < n; ++b) want.push_back(b);
    vector<u32> io = want;
    if (rescue) for (u32 b : last) if (b < n) io.push_back(b);
    order(io);
    p.width = earlier; p.query = means.ptr; p.take = 256;
    compute(p, 8);
    RUN(reserve_scores, 1, 1, 256, p);
    HkvParams a = p;
    a.take = 512; a.winners = extra.ptr;
    RUN(top, 1, 1, 256, a);
    a.winners += 512; a.width = total; a.query = dq.ptr + (rows - 1) * 512;
    compute(a, 1);
    RUN(merge_groups, 1, 1, 256, p);
    auto fetched = blocks.read();
    fetched.resize(std::find(fetched.begin(), fetched.end(), UINT32_MAX) - fetched.begin());
    CHECK(fetched == io);
    std::printf("PASS GPU group rows=1024 groups=8 width=%u blocks=%zu rescue=%d\n", width, io.size(), int(rescue));

    p.width = u32(io.size()) + total - n; p.history = u32(io.size());
    p.grouped = 1; p.take = 512; p.query = dq.ptr;
    compute(p, rows);
    RUN(rerank_ids, rows, 1, 256, p);
    auto local = ids.read(), lengths = counts.read(), sparse = flags.read();
    for (u32 i = n; i < total; ++i) { want.push_back(i); io.push_back(i); }
    for (u32 r = 0; r < rows; ++r) {
        const u32 end = p.pos + r + 1;
        ref.clear();
        for (u32 b : want) {
            if (b >= end / 4) break;
            ref.push_back(score(&q[r * 512], b));
        }
        auto row = best_ids(ref, 512);
        for (auto& i : row) i = want[i];
        order(row);
        if (rescue && r == rows - 1) row = last;
        CHECK(lengths[r] == int(2048 + end % 4) && sparse[r] == 1);
        const int* out = &local[r * p.pitch];
        for (u32 j = 0; j < 512; ++j) {
            const auto at = std::lower_bound(io.begin(), io.end(), row[j]);
            CHECK(at != io.end() && *at == row[j]);
            for (u32 d = 0; d < 4; ++d) CHECK(out[j * 4 + d] == (at - io.begin()) * 4 + d);
        }
        for (u32 d = 0; d < end % 4; ++d)
            CHECK(out[2048 + d] == int((io.size() + end / 4 - n) * 4 + d));
    }
    std::printf("PASS GPU rerank rows=1024 width=%u top=512\n", width);
}

// The last question row closes block 1024. Its left neighbor is outside all exact top sets.
static void short_question() {
    HkvParams p{};
    p.pos = 4096; p.rows = p.length = 4; p.grouped = 2;
    vector<u32> best(5 * 512, UINT32_MAX), seeds(4 * 64 + 2304 + 1536);
    for (u32 r = 0; r < p.rows; ++r) {
        std::iota(best.begin() + r * 512, best.begin() + (r + 1) * 512, 0u);
        std::iota(seeds.begin() + r * 64, seeds.begin() + (r + 1) * 64, 0u);
    }
    best[4 * 512 - 1] = seeds[4 * 64 - 1] = 1024;
    Dev<u32> winners(best), extra(seeds), blocks(2113), members(1024);
    p.winners = winners.ptr; p.extra = extra.ptr; p.blocks = blocks.ptr; p.members = members.ptr;
    RUN(expand_question, 1, 1, 1, p);
    vector<u32> warm(511);
    std::iota(warm.begin(), warm.end(), 0u);
    warm.push_back(1023); warm.push_back(1024);
    std::copy(warm.begin(), warm.end(), best.begin() + 3 * 512);
    CHECK(winners.read() == best && extra.read()[4 * 64] == warm.size());
    std::puts("PASS GPU expand_question warm=513");
    RUN(question_union, 1, 1, 256, p);
    vector<u32> history(2113, UINT32_MAX);
    std::iota(history.begin(), history.begin() + 512, 0u);
    history[512] = 1023;
    CHECK(blocks.read() == history);
    std::puts("PASS GPU question_union history=513");

    p.history = 513; p.stride = 514 * 4; p.hot_rows = 4608;
    vector<u16> src(p.stride * 1024), dst(p.hot_rows * 1024, 0xdead);
    for (u32 i = 0; i < src.size(); ++i) src[i] = u16(i ^ (i >> 16));
    Dev<u16> slots(src), hot(dst);
    p.slot = slots.ptr; p.hot = hot.ptr;
    RUN(seed_warm, u32(warm.size()) * 4, 4, 256, p);
    for (u32 h = 0; h < 4; ++h) for (u32 i = 0; i < warm.size(); ++i) {
        const u32 slot = i < 511 ? i : i + 1;
        std::copy_n(&src[(h * p.stride + slot * 4) * 256], 1024, &dst[(h * p.hot_rows + i * 4) * 256]);
    }
    CHECK(members.read(warm.size()) == warm && hot.read() == dst);
    std::puts("PASS GPU seed_warm planes=4 blocks=513");
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int device = -1;
    hipDeviceProp_t prop{};
    HIP(hipGetDevice(&device));
    HIP(hipGetDeviceProperties(&prop, device));
    std::printf("HIP device=%d name=%s arch=%s\n", device, prop.name, prop.gcnArchName);
    CHECK(std::strncmp(prop.gcnArchName, "gfx1201", 7) == 0 && std::strstr(prop.name, "R9700"));
    HIP(hipStreamCreateWithFlags(&queue, hipStreamNonBlocking));
    stage_and_codec(4128);
    stage_and_codec(8192);
    ranking(256, false);
    ranking(132, false);
    ranking(132, true);
    short_question();
    HIP(hipStreamDestroy(queue));
    std::puts("PASS test_kernels_gpu");
}
