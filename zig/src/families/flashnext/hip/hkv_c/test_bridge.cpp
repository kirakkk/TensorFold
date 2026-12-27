#include "hkv_codec.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace hkv;
using namespace std;
#define REQUIRE(x)                                                                                                 \
    do {                                                                                                           \
        if (!(x)) throw runtime_error(string("line ") + to_string(__LINE__) + " " #x);                             \
    } while (0)
#define OK(x) REQUIRE((x) == HKV_OK)
using Store = unique_ptr<hkv_store_t, decltype(&hkv_close)>;

static Store opened(const fs::path& root, u32 width) {
    hkv_store_t* file = nullptr;
    OK(hkv_open(root.u8string().c_str(), u8"层-3", width, 0, &file));
    return Store(file, hkv_close);
}

static void files(const fs::path& dir) {
    hkv_store_t* f = nullptr;
    REQUIRE(hkv_open(".", "../bad", 256, 0, &f) == HKV_INVALID);
    REQUIRE(hkv_open(".", "x", 256, 1, &f) == HKV_INVALID);
    REQUIRE(hkv_open(".", "x", 127, 0, &f) == HKV_INVALID);
    for (u32 w : {8192, 4128, 256, 132}) {
        auto a = opened(dir, w), b = opened(dir, w);
        auto* s = a.get();
        REQUIRE(distance(fs::directory_iterator(dir), fs::directory_iterator()) == 2);
        vector<hkv::byte> x(10 * w), out(6 * w);
        for (u32 j = 0; j < x.size(); ++j) x[j] = hkv::byte((j / w) * 13 + j);
        REQUIRE(hkv_append(s, 1, 2, x.data(), 10) == HKV_RANGE);
        OK(hkv_append(s, 1, 0, x.data(), 4));
        OK(hkv_append(s, 1, 4, x.data() + 4 * w, 6));
        u32 req[] = {7, 3, 4, 3, 9, 2, 7, 8}, ids[6], remap[8], count;
        auto fetch = [&](uint64_t epoch, u32 cap) {
            return hkv_fetch(s, epoch, req, 8, out.data(), cap, ids, &count, remap);
        };
        REQUIRE(fetch(1, 5) == HKV_CAPACITY);
        OK(fetch(1, 6));
        REQUIRE(count == 6 && is_sorted(ids, ids + 6));
        for (u32 i = 0; i < 8; ++i) {
            REQUIRE(ids[remap[i]] == req[i]);
            REQUIRE(!memcmp(out.data() + remap[i] * w, x.data() + req[i] * w, w));
        }
        hkv_store_stats_t st;
        OK(hkv_get_stats(s, &st));
        REQUIRE(st.archived_blocks == 10 && st.epoch == 1 && st.file_bytes == w * 10);
        REQUIRE(st.fetch_calls == 1 && st.coalesced_reads == 2 && st.bytes_read == w * 6);
        REQUIRE(st.req_blocks_total == 8 && st.unique_blocks_read == 6 && st.bytes_written == w * 10);
        uint64_t epoch;
        REQUIRE(hkv_rewind(s, 11, &epoch) == HKV_RANGE);
        OK(hkv_rewind(s, 7, &epoch));
        REQUIRE(epoch == 2 && fetch(1, 6) == HKV_EPOCH && fetch(2, 6) == HKV_RANGE);
        REQUIRE(hkv_append(s, 1, 7, x.data(), 1) == HKV_EPOCH);
        OK(hkv_append(s, 2, 7, x.data(), 3));
        OK(fetch(2, 6));
        REQUIRE(!memcmp(out.data() + remap[0] * w, x.data(), w));
        OK(hkv_get_stats(s, &st));
        REQUIRE(st.file_bytes == 10 * w && st.bytes_written == 13 * w);
        OK(hkv_rewind(s, 10, &epoch));
        REQUIRE(epoch == 3 && fetch(2, 6) == HKV_EPOCH);
        OK(hkv_fetch(s, 3, nullptr, 0, nullptr, 0, nullptr, &count, nullptr));
        REQUIRE(!count);
    }
    REQUIRE(fs::is_empty(dir));
    puts("PASS store widths=8192,4128,256,132 requests=8 unique=6 reads=2 rewind/stale/cleanup");
}

struct Metrics {
    double sum = 0;
    float peak = 0;
    size_t n = 0;
    void add(u16 a, u16 b, bool exact) {
        const float err = fabsf(fp(a) - fp(b));
        REQUIRE(exact ? a == b : err <= .016f);
        sum += err;
        peak = max(peak, err);
        ++n;
    }
};

static void pipeline(const fs::path& dir, u32 width) {
    constexpr u32 blocks = 608, cap = blocks * 4 + 3, stride = HKV_WIDE_STRIDE;
    mt19937 rng(8911);
    auto values = [&](size_t n) {
        vector<u16> v(n);
        for (auto& x : v) x = bf((int(rng() % 4097) - 2048) / 1024.f);
        return v;
    };
    auto k = values(cap * 512), v = values(cap * 512), pooled = values(blocks * 128);
    fill_n(k.begin(), 256, 0);
    fill_n(pooled.begin(), 128, 0);
    const u32 iw = width == HKV_KV_INT8 ? HKV_IDX_INT8 : HKV_IDX_BF16;
    vector<hkv::byte> rec(blocks * width), idx(blocks * iw);
    hkv_qwen_pack_t pack{k.data(), v.data(), cap, blocks, width, rec.data()};
    hkv_qwen_index_t index{pooled.data(), nullptr, nullptr, 0, 0, blocks, iw, 0, 0, idx.data()};
    OK(hkv_qwen_pack_cpu(&pack));
    OK(hkv_qwen_index_cpu(&index));
    if (width == HKV_KV_INT8) {
        REQUIRE(get16(rec.data() + 4096) == 1 && get16(idx.data() + 128) == 1);
        REQUIRE(all_of(rec.begin(), rec.begin() + 256, [](hkv::byte a) { return a == 0; }));
    }
    auto file = opened(dir, width), keys = opened(dir, iw);
    OK(hkv_append(file.get(), 1, 0, rec.data(), blocks));
    OK(hkv_append(keys.get(), 1, 0, idx.data(), blocks));
    vector<u32> all(blocks), unique_idx(blocks), idx_map(blocks);
    for (u32 i = 0; i < blocks; ++i) all[i] = blocks - 1 - i;
    u32 nu;
    vector<hkv::byte> fetched_idx(idx.size());
    OK(hkv_fetch(keys.get(), 1, all.data(), blocks, fetched_idx.data(), blocks, unique_idx.data(), &nu,
                 idx_map.data()));
    REQUIRE(fetched_idx == idx && nu == blocks);
    vector<float> iq(65 * 512);
    for (auto& x : iq) x = (int(rng() % 257) - 128) / 128.f;
    Metrics metrics, cold_error;
    hkv_qwen_state_t live{}, next{};
    auto run = [&](u32 end, u32 rows, u32 mode, bool spec, bool reset) {
        if (reset) live = {};
        const u32 offset = end - rows;
        vector<int32_t> ids(rows * stride, -1), counts(rows);
        const hkv_qwen_query_t q{iq.data(), fetched_idx.data(), rows, offset, blocks, iw};
        const hkv_qwen_policy_t p{q, 1, mode, 32, spec, stride, &live, &next, ids.data(), counts.data()};
        const auto bytes = hkv_qwen_policy_scratch_bytes(&p);
        vector<uint64_t> scratch((bytes + 7) / 8);
        const auto before = live;
        auto narrow = p;
        narrow.id_stride = 1;
        REQUIRE(hkv_qwen_policy_select_cpu(&narrow, scratch.data(), bytes) == HKV_CAPACITY);
        REQUIRE(hkv_qwen_policy_select_cpu(&p, scratch.data(), bytes - 1) == HKV_CAPACITY);
        OK(hkv_qwen_policy_select_cpu(&p, scratch.data(), bytes));
        REQUIRE(!memcmp(&before, &live, sizeof(live)));
        if (spec) {
            REQUIRE(!next.count);
            OK(hkv_qwen_policy_commit_cpu(&live, &next, 1, offset, rows, 0));
            REQUIRE(!memcmp(&before, &live, sizeof(live)));
            REQUIRE(hkv_qwen_policy_commit_cpu(&live, &next, 2, offset, rows, 1) == HKV_EPOCH);
            OK(hkv_qwen_policy_commit_cpu(&live, &next, 1, offset, rows, 2));
            REQUIRE(live.end == offset + 2 && !live.count);
        } else
            OK(hkv_qwen_policy_commit_cpu(&live, &next, 1, offset, rows, rows));
        if (end == 2048) REQUIRE(counts.back() == 2048);
        if (rows == 1 && !reset) REQUIRE(live.refresh_end < end);
        if (rows == 12 && !spec) REQUIRE(live.warm && live.count > 512);
        const u32 tail = end % 4, hot = end <= 2048 ? 0 : 7, first = end - tail - hot;
        vector<u32> req, remap(ids.size(), UINT32_MAX), cold_ids(blocks);
        for (u32 r = 0; r < rows; ++r) {
            const auto* row = ids.data() + r * stride;
            REQUIRE(counts[r] > 0 && counts[r] <= int(stride));
            for (int j = 0; j < counts[r]; ++j) {
                const u32 pos = u32(row[j]);
                REQUIRE(pos <= offset + r && (!j || row[j - 1] < row[j]));
                if (pos < first) {
                    remap[r * stride + j] = u32(req.size());
                    req.push_back(pos / 4);
                }
            }
        }
        vector<hkv::byte> cold(rec.size());
        vector<u32> slots(req.size());
        OK(hkv_fetch(file.get(), 1, req.data(), u32(req.size()), cold.data(), blocks, cold_ids.data(), &nu,
                     slots.data()));
        for (auto& slot : remap)
            if (slot != UINT32_MAX) slot = slots[slot];
        const u32 pitch = nu * 4 + hot + tail + 5;
        vector<u16> hk(7 * 512), hv(hk.size()), tk(tail * 512), tv(tk.size()), ck(pitch * 512), cv(ck.size());
        for (u32 h = 0; h < 2; ++h)
            for (u32 t = first; t < end; ++t) {
                const bool ring = t < end - tail;
                const u32 src = (h * cap + t) * 256;
                const u32 dst = (ring ? h * 7 + t % 7 : h * tail + t - (end - tail)) * 256;
                copy_n(k.data() + src, 256, (ring ? hk : tk).data() + dst);
                copy_n(v.data() + src, 256, (ring ? hv : tv).data() + dst);
            }
        vector<int32_t> local(ids.size()), n(rows), sparse(rows);
        int32_t status = -1;
        hkv_qwen_compact_t c{cold.data(),   cold_ids.data(),
                             remap.data(),  nu,
                             width,         hk.data(),
                             hv.data(),     first,
                             hot,           7,
                             tk.data(),     tv.data(),
                             end - tail,    tail,
                             ids.data(),    counts.data(),
                             rows,          offset,
                             stride,        pitch,
                             ck.data(),     cv.data(),
                             local.data(),  n.data(),
                             sparse.data(), &status};
        OK(hkv_qwen_compact_cpu(&c));
        REQUIRE(!status && n == counts);
        const auto direct = local;
        c.remap = nullptr;
        OK(hkv_qwen_compact_cpu(&c));
        REQUIRE(local == direct);
        vector<bool> seen(pitch);
        for (u32 r = 0; r < rows; ++r)
            for (int j = 0; j < n[r]; ++j) {
                const u32 at = r * stride + j, pos = ids[at], slot = local[at];
                REQUIRE(sparse[r] == 1 && slot < pitch - 5);
                if (pos < first)
                    REQUIRE(slot == remap[at] * 4 + pos % 4 && cold_ids[slot / 4] == pos / 4);
                else
                    REQUIRE(slot == nu * 4 + pos - first);
                if (seen[slot]) continue;
                seen[slot] = true;
                for (u32 h = 0; h < 2; ++h)
                    for (u32 d = 0; d < 256; ++d) {
                        const u32 src = (h * cap + pos) * 256 + d, dst = (h * pitch + slot) * 256 + d;
                        const bool exact = width == HKV_KV_BF16 || pos >= first;
                        metrics.add(k[src], ck[dst], exact);
                        metrics.add(v[src], cv[dst], exact);
                        if (!exact) {
                            cold_error.add(k[src], ck[dst], false);
                            cold_error.add(v[src], cv[dst], false);
                        }
                    }
            }
        c.cap = pitch - 6;
        REQUIRE(hkv_qwen_compact_cpu(&c) == HKV_CAPACITY);
        c.cap = pitch;
        c.remap = remap.data();
        remap[0] = nu;
        REQUIRE(hkv_qwen_compact_cpu(&c) == HKV_RANGE && status == HKV_RANGE);
        c.remap = nullptr;
        ids[0] = int(offset + 1);
        REQUIRE(hkv_qwen_compact_cpu(&c) == HKV_RANGE && status == HKV_RANGE);
    };
    run(2048, 4, HKV_MODE_HKV, false, true);
    run(2428, 1, HKV_MODE_HKV, false, true);
    run(2429, 1, HKV_MODE_HKV, false, false);
    run(2431, 12, HKV_MODE_HKV, false, true);
    run(2432, 4, HKV_MODE_HKV, true, true);
    run(2435, 65, HKV_MODE_HKV, false, true);
    run(2435, 4, HKV_MODE_EXACT, false, true);
    printf("PASS %s dense/decode/reuse/short/verify/long/exact checked=%zu max_abs=%.9g mean_abs=%.9g\n",
           width == 8192 ? "BF16" : "INT8", metrics.n, metrics.peak, metrics.sum / metrics.n);
    if (cold_error.n)
        printf("PASS INT8 cold-only checked=%zu max_abs=%.9g mean_abs=%.9g\n", cold_error.n, cold_error.peak,
               cold_error.sum / cold_error.n);
}

template <class T> static void read_vec(ifstream& f, vector<T>& v) {
    REQUIRE(f.read(reinterpret_cast<char*>(v.data()), v.size() * sizeof(T)));
}
template <class T> static void write_vec(ofstream& f, const vector<T>& v) {
    REQUIRE(f.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(T)));
}

// A binary pipe keeps the NumPy and C++ inputs identical, including BF16 bit patterns.
static void fixtures(const char* input, const char* output) {
    ifstream in(input, ios::binary);
    ofstream out(output, ios::binary);
    vector<u16> kv(4 * 12 * 256), raw(12 * 128);
    vector<float> weight(128);
    read_vec(in, kv);
    read_vec(in, raw);
    read_vec(in, weight);
    vector<hkv::byte> rec(3 * 4128);
    hkv_qwen_pack_t pk{kv.data(), kv.data() + 12 * 512, 12, 3, 4128, rec.data()};
    OK(hkv_qwen_pack_cpu(&pk));
    write_vec(out, rec);
    for (u32 iw : {256, 132}) {
        vector<hkv::byte> idx(3 * iw);
        hkv_qwen_index_t p{nullptr, raw.data(), weight.data(), 128, 11, 3, iw, 1.e7f, 1.e-6f, idx.data()};
        OK(hkv_qwen_index_cpu(&p));
        write_vec(out, idx);
    }
    hkv_qwen_state_t state{}, next{};
    while (in.peek() != EOF) {
        vector<u32> meta(9);
        read_vec(in, meta);
        const u32 rows = meta[0], offset = meta[1], blocks = meta[2], iw = meta[3];
        REQUIRE(rows && rows <= 2048 && blocks <= 8192 && idx_size(iw));
        if (meta[8]) state = {};
        vector<float> iq(rows * 512);
        vector<u16> pooled(blocks * 128);
        read_vec(in, iq);
        read_vec(in, pooled);
        vector<hkv::byte> idx(blocks * iw);
        hkv_qwen_index_t ix{pooled.data(), nullptr, nullptr, 0, 0, blocks, iw, 0, 0, idx.data()};
        OK(hkv_qwen_index_cpu(&ix));
        if (meta[8]) write_vec(out, idx);
        hkv_qwen_query_t q{iq.data(), idx.data(), rows, offset, blocks, iw};
        if (meta[8] && rows <= 4) {
            vector<float> sc(rows * blocks);
            OK(hkv_qwen_scores_cpu(&q, sc.data()));
            write_vec(out, sc);
        }
        vector<int32_t> ids(rows * HKV_WIDE_STRIDE, -1), counts(rows);
        const hkv_qwen_policy_t p{q,      1,     meta[4],    meta[5],      meta[6], HKV_WIDE_STRIDE,
                                  &state, &next, ids.data(), counts.data()};
        const auto bytes = hkv_qwen_policy_scratch_bytes(&p);
        vector<uint64_t> scratch((bytes + 7) / 8);
        OK(hkv_qwen_policy_select_cpu(&p, scratch.data(), bytes));
        OK(hkv_qwen_policy_commit_cpu(&state, &next, 1, offset, rows, meta[7]));
        write_vec(out, counts);
        write_vec(out, ids);
        write_vec(out, vector<u32>{state.end, state.refresh_end, state.count, state.warm});
    }
    out.close();
    REQUIRE(out.good());
}

int main(int argc, char** argv) try {
    if (argc == 4 && string(argv[1]) == "--fixtures") {
        fixtures(argv[2], argv[3]);
        return 0;
    }
    REQUIRE(argc == 1);
    const auto root =
        fs::absolute(fs::path(argv[0])).parent_path() / fs::u8path(u8"测试-" + to_string(random_device{}()));
    REQUIRE(fs::create_directory(root));
    files(root);
    pipeline(root, 8192);
    pipeline(root, 4128);
    REQUIRE(fs::is_empty(root) && fs::remove(root));
    puts("PASS test_bridge CPU only");
    return 0;
} catch (const exception& e) {
    fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
