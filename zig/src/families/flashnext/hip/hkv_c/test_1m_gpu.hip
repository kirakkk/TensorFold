// Exercise all production entry points up to the final block of a 1M window.
#include "test_hkv_fixture.hpp"

constexpr u32 B = 262144, N = B * 4, W = 132, S = 64;
static_assert(sizeof(size_t) == 8 && size_t(B) * 8192 == 2147483648ULL && sizeof(u32) == 4);

static void ranking() {
    // Three base-64 digits with half scale 1. Every score is strictly increasing, including across 65535.
    vector<byte> index(size_t(B) * W);
    for (u32 b = 0; b < B; ++b) {
        byte* v = index.data() + size_t(b) * W;
        for (u32 i = 0; i < 3; ++i) v[i] = byte((b >> (6 * i)) & 63);
        put16(v + 128, 0x3c00);
    }
    vector<float> query(1024 * 512);
    for (u32 r = 0; r < 1024; ++r)
        for (u32 i = 0; i < 3; ++i) query[r * 512 + i] = float(1u << (6 * i));
    Dev<byte> table(index);
    Dev<float> q(query), scores(8 * B), averages(8 * 512);
    Dev<u32> members(B), winners((S + 1) * 512), extra(64 * 64 + 2304 + 1536), blocks(2113);
    Dev<int> ids(S * 4228), counts(S), listed(S);
    HkvParams p{};
    p.index = table.ptr; p.index_bytes = W; p.query = q.ptr; p.means = averages.ptr;
    p.members = members.ptr; p.winners = winners.ptr; p.extra = extra.ptr; p.blocks = blocks.ptr;
    p.scores = scores.ptr; p.pos = N; p.width = B; p.take = 512;
    RUN(score_blocks, B / 256, 8, 256, p);
    RUN(top, 8, 1, 256, p);
    const auto got = scores.read();
    const auto top = winners.read(8 * 512);
    for (u32 r = 0; r < 8; ++r) {
        for (u32 b = 0; b < B; ++b) {
            const float ref = float(b) / std::sqrt(128.f);
            CHECK(std::abs(got[size_t(r) * B + b] - ref) <= 2.e-7f * ref);
        }
        for (u32 j = 0; j < 512; ++j) CHECK(top[r * 512 + j] == B - 512 + j);
    }
    std::puts("PASS INT8 blocks=262144 width=132 top=512");

    p.rows = p.length = 1024; p.pos = N - p.rows; p.trial = table.ptr + size_t(p.pos / 4) * W;
    p.width = p.pos / 4 - 64; p.minimum = 512; p.take = 256;
    RUN(mean_queries, 16, 1, 256, p);
    p.query = averages.ptr;
    RUN(score_blocks, (p.width + 255) / 256, 8, 256, p);
    RUN(top, 8, 1, 256, p);
    RUN(reserve_scores, 1, 1, 256, p);
    HkvParams add = p;
    add.winners = p.extra; add.take = 512;
    RUN(top, 1, 1, 256, add);
    add.width = B; add.query = q.ptr + 1023 * 512; add.winners += 512;
    RUN(score_blocks, B / 256, 1, 256, add);
    RUN(top, 1, 1, 256, add);
    RUN(merge_groups, 1, 1, 256, p);
    const auto meta = extra.read(3138), history = blocks.read(577);
    CHECK(meta[1024] == 1 && meta[3137] == 576 && history[576] == UINT32_MAX);
    for (u32 i = 0; i < 576; ++i) CHECK(history[i] == p.width - 512 + i && meta[1025 + i] == i);
    for (u32 i = 0; i < 512; ++i) CHECK(meta[i] == p.width - 512 + i && meta[512 + i] == B - 512 + i);
    std::puts("PASS groups=8 supplement=512 history=576");

    p.rows = p.length = S; p.pos = N - S; p.trial = table.ptr + size_t(p.pos / 4) * W;
    p.width = B; p.grouped = 2; p.pitch = 4228;
    p.ids = ids.ptr; p.counts = counts.ptr; p.listed = listed.ptr;
    for (u32 r = 0; r < S; r += 8) {
        p.begin = r; p.take = 512; p.query = q.ptr + r * 512; p.winners = winners.ptr + r * 512;
        RUN(score_blocks, B / 256, 8, 256, p);
        RUN(top, 8, 1, 256, p);
        p.take = 64; p.winners = extra.ptr + r * 64;
        RUN(top, 8, 1, 256, p);
    }
    p.begin = 0; p.winners = winners.ptr;
    RUN(expand_question, 1, 1, 1, p);
    RUN(question_union, 1, 1, 256, p);
    const auto all = winners.read(), selected = blocks.read(513);
    CHECK(selected[512] == UINT32_MAX && all[S * 512] == UINT32_MAX);
    const u32 first = p.pos / 4 - 512;
    for (u32 i = 0; i < 512; ++i) CHECK(selected[i] == first + i);
    p.history = 512;
    RUN(rerank_ids, S, 1, 256, p);
    const auto out = ids.read(), n = counts.read(), flags = listed.read();
    for (u32 r = 0; r < S; ++r) {
        const u32 end = p.pos + r + 1, start = end / 4 - 512;
        CHECK(n[r] == int(2048 + end % 4) && flags[r] == 1);
        for (u32 j = 0; j < 512; ++j) CHECK(all[r * 512 + j] == start + j);
        for (u32 j = 0; j < 2048; ++j) CHECK(out[r * p.pitch + j] == int((start - first) * 4 + j));
        for (u32 j = 0; j < end % 4; ++j)
            CHECK(out[r * p.pitch + 2048 + j] == int(2048 + S + (r + 1) / 4 * 4 + j));
    }
    Dev<u16> slot(vector<u16>(4 * 2304 * 256, bf(3.f))), hot(4 * 2048 * 256);
    p.stride = 2304; p.slot = slot.ptr; p.hot_rows = 2048; p.hot = hot.ptr;
    RUN(seed_warm, 2048, 4, 256, p);
    const auto warm = members.read(512);
    for (u32 i = 0; i < 512; ++i) CHECK(warm[i] == B - 512 + i);
    for (auto x : hot.read()) CHECK(x == bf(3.f));
    CHECK(index == table.read());
    std::puts("PASS exact rows=64 last=262143");
}

static void dynamic_position() {
    constexpr u32 pos = 1048500, ranked = (pos / 32 * 32) / 4, rows = 5, stride = 2560;
    vector<u32> meta(rows + 1), prefix(512);
    std::iota(meta.begin(), meta.end(), pos);
    meta.back() = ranked;
    std::iota(prefix.begin(), prefix.end(), ranked - 512);
    Dev<u32> dev(meta), blocks(prefix);
    vector<float> keys(rows * 512, 1.f);
    keys[4 * 512] = 5.f;
    Dev<float> dk(keys), norm(vector<float>(128, 1.f));
    Dev<u16> v(vector<u16>(rows * 512, bf(2.f))), idx(vector<u16>(rows * 640, bf(1.f)));
    Dev<u16> stage(8 * 1024), raw(8 * 128), hot(vector<u16>(512 * 1024, bf(4.f))), slot(stride * 1024), pool(256);
    Dev<int> ids(rows * 4228), counts(rows), listed(rows);
    Dev<byte> trial(2 * W), records(4128), index(vector<byte>(size_t(B) * W, 0xcd));
    HkvParams p{};
    p.dev_pos = dev.ptr; p.rows = p.length = rows; p.count = p.skip = 512;
    p.stage_rows = 8; p.hot_rows = 512; p.stride = stride; p.pitch = 4228;
    p.keys = dk.ptr; p.values = v.ptr; p.idx = idx.ptr; p.stage = stage.ptr; p.raw = raw.ptr;
    p.blocks = blocks.ptr; p.hot = hot.ptr; p.slot = slot.ptr;
    p.ids = ids.ptr; p.listed = listed.ptr; p.counts = counts.ptr;
    p.ik_norm = norm.ptr; p.eps = 1.e-6f; p.theta = 1.f; p.rotary = 64;
    p.index_bytes = W; p.record_bytes = 4128; p.index = index.ptr;
    p.pooled = pool.ptr; p.trial = trial.ptr; p.records = records.ptr;
    RUN(stage_kv_idx, rows, 1, 256, p);
    RUN(pack_index, 2, 1, 256, p);
    RUN(gather, 32 + 3 + rows + 3, 4, 256, p);
    RUN(build_nonrefresh_ids, rows, 1, 256, p);
    const auto out = ids.read(), n = counts.read(), flags = listed.read();
    const u32 full = 4 * (512 + (pos + rows) / 4 - ranked);
    for (u32 r = 0; r < rows; ++r) {
        const u32 end = pos + r + 1, m = 4 * (512 + end / 4 - ranked);
        CHECK(n[r] == int(m + end % 4) && flags[r] == 1);
        for (u32 i = 0; i < m; ++i) CHECK(out[r * p.pitch + i] == int(i));
        for (u32 i = 0; i < end % 4; ++i) CHECK(out[r * p.pitch + m + i] == int(full + (r + 1) / 4 * 4 + i));
    }
    CHECK(stage.read()[4 * 256] == bf(5.f) && raw.read()[4 * 128] == bf(1.f));
    CHECK(slot.read()[(full + 4) * 256] == bf(5.f));
    p.dev_pos = nullptr; p.pos = pos; p.count = 1;
    RUN(pack_committed_blocks, 1, 16, 256, p);
    RUN(keep_tail, 1, 1, 256, p);
    RUN(unpack_int8_to_bf16, 1, 16, 256, p);
    CHECK(stage.read(1)[0] == bf(5.f) && slot.read(1)[0] == bf(1.f));
    const auto table = index.read(), packed = trial.read(W);
    const size_t at = size_t(pos / 4) * W;
    CHECK(std::equal(packed.begin(), packed.end(), table.begin() + at));
    CHECK(table[at - 1] == 0xcd && table[at + W] == 0xcd);
    std::puts("PASS dev_pos=1048500 stage+build_ids");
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
    ranking();
    dynamic_position();
    HIP(hipStreamDestroy(queue));
    std::puts("PASS test_1m_gpu");
    return 0;
}
