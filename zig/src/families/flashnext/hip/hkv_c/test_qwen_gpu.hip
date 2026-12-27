// Standalone device qualification. Run only in an authorized GPU phase.
#include <hip/hip_runtime.h>
#include "hkv_codec.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using hkv::byte;
using hkv::u16;
using hkv::u32;
using std::vector;
#define CHECK(x)                                                                                                   \
    do {                                                                                                           \
        if (!(x)) {                                                                                                \
            std::fprintf(stderr, "FAIL %d %s\n", __LINE__, #x);                                                    \
            std::exit(1);                                                                                          \
        }                                                                                                          \
    } while (0)
#define HIP(x)                                                                                                     \
    do {                                                                                                           \
        hipError_t err = (x);                                                                                      \
        if (err != hipSuccess) {                                                                                   \
            std::fprintf(stderr, "HIP line %d %s\n", __LINE__, hipGetErrorString(err));                            \
            std::exit(1);                                                                                          \
        }                                                                                                          \
    } while (0)
#define OK(x) CHECK((x) == HKV_OK)

static hipStream_t stream;

template <typename T> struct Buffer {
    T* ptr = nullptr;
    size_t n;
    explicit Buffer(size_t count) : n(count) { HIP(hipMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T))); }
    explicit Buffer(const vector<T>& x) : Buffer(x.size()) { upload(x.data()); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { HIP(hipFree(ptr)); }
    void upload(const T* src) {
        HIP(hipMemcpyAsync(ptr, src, n * sizeof(T), hipMemcpyHostToDevice, stream));
        HIP(hipStreamSynchronize(stream));
    }
    vector<T> read() const {
        vector<T> dst(n);
        HIP(hipMemcpyAsync(dst.data(), ptr, n * sizeof(T), hipMemcpyDeviceToHost, stream));
        HIP(hipStreamSynchronize(stream));
        return dst;
    }
    void equals(const vector<T>& expected) const {
        const auto actual = read();
        CHECK(expected.size() == n);
        for (size_t i = 0; i < n; ++i) {
            if (actual[i] != expected[i]) {
                std::fprintf(stderr, "mismatch[%zu] gpu=%.9g cpu=%.9g\n", i, double(actual[i]),
                             double(expected[i]));
                std::exit(1);
            }
        }
    }
};

static vector<u16> values(size_t n) {
    static std::mt19937 seed(8911);
    vector<u16> x(n);
    for (auto& a : x) a = hkv::bf(float(int(seed() % 4097) - 2048) / 1024.f);
    return x;
}

static void kv(u32 width) {
    constexpr u32 cap = 15, blocks = 3, pitch = 19;
    auto k = values(512 * cap), v = values(k.size());
    std::fill_n(k.begin(), 256, 0);
    Buffer<u16> dk(k), dv(v);
    vector<byte> records(blocks * width);
    Buffer<byte> dr(records.size());
    hkv_qwen_pack_t cpu{k.data(), v.data(), cap, blocks, width, records.data()};
    hkv_qwen_pack_t gpu{dk.ptr, dv.ptr, cap, blocks, width, dr.ptr};
    OK(hkv_qwen_pack_cpu(&cpu));
    for (int pass = 0; pass < 5; ++pass) {
        OK(hkv_qwen_pack_hip(&gpu, stream));
        dr.equals(records);
    }
    dk.equals(k);
    dv.equals(v);
    auto hk = values(512 * 5), hv = values(hk.size()), tk = values(512 * 3), tv = values(tk.size());
    Buffer<u16> dhk(hk), dhv(hv), dtk(tk), dtv(tv);
    vector<u32> b{1, 4, 7}, map{1, 0, 2, 0, 0, 0, 0, 1, 2, 0, 0, 0};
    vector<int32_t> ids{17, 4, 31, 33, 36, 37, 5, 16, 28, 35, 37, 38}, n{6, 6};
    Buffer<u32> db(b), dm(map);
    Buffer<int32_t> di(ids), dn(n);
    vector<u16> ck(512 * pitch, 0xabcd), cv(ck);
    Buffer<u16> dck(ck), dcv(cv);
    vector<int32_t> local(12), count(2), sparse(2);
    int32_t status;
    Buffer<int32_t> dl(12), dc(2), ds(2), rc(1);
    hkv_qwen_compact_t c{records.data(),
                         b.data(),
                         map.data(),
                         blocks,
                         width,
                         hk.data(),
                         hv.data(),
                         32,
                         4,
                         5,
                         tk.data(),
                         tv.data(),
                         36,
                         3,
                         ids.data(),
                         n.data(),
                         2,
                         37,
                         6,
                         pitch,
                         ck.data(),
                         cv.data(),
                         local.data(),
                         count.data(),
                         sparse.data(),
                         &status};
    hkv_qwen_compact_t g{dr.ptr, db.ptr,  dm.ptr,  blocks,  width,  dhk.ptr, dhv.ptr, 32,    4,
                         5,      dtk.ptr, dtv.ptr, 36,      3,      di.ptr,  dn.ptr,  2,     37,
                         6,      pitch,   dck.ptr, dcv.ptr, dl.ptr, dc.ptr,  ds.ptr,  rc.ptr};
    OK(hkv_qwen_compact_cpu(&c));
    for (int pass = 0; pass < 2; ++pass) {
        if (pass) g.remap = nullptr;
        OK(hkv_qwen_compact_hip(&g, stream));
        CHECK(rc.read()[0] == HKV_OK);
        dck.equals(ck);
        dcv.equals(cv);
        dl.equals(local);
        dc.equals(count);
        ds.equals(sparse);
    }
    ids[0] = 38;
    di.upload(ids.data());
    OK(hkv_qwen_compact_hip(&g, stream));
    CHECK(rc.read()[0] == HKV_RANGE && dc.read()[0] == 0);
    std::printf("PASS GPU KV width=%u pack x5 and compact cold/hot/tail, remap and negative control\n", width);
}

static void raw_index() {
    constexpr u32 n = 3;
    auto x = values(n * 4 * 640);
    vector<float> scale(128);
    for (u32 i = 0; i < 128; ++i) scale[i] = 1.f + float(i) / 256.f;
    Buffer<float> dw(scale);
    Buffer<u16> dx(x);
    for (u32 width : {132, 256}) {
        vector<byte> idx(n * width);
        Buffer<byte> di(idx.size());
        hkv_qwen_index_t cpu{nullptr, x.data() + 512, scale.data(), 640, 11, n, width, 1.e7f, 1.e-6f, idx.data()};
        hkv_qwen_index_t gpu{nullptr, dx.ptr + 512, dw.ptr, 640, 11, n, width, 1.e7f, 1.e-6f, di.ptr};
        OK(hkv_qwen_index_cpu(&cpu));
        OK(hkv_qwen_index_hip(&gpu, stream));
        di.equals(idx);
    }
    dx.equals(x);
    std::puts("PASS GPU raw strided index mean/RMSNorm/RoPE BF16/INT8");
}

static void compare_state(const Buffer<hkv_qwen_state_t>& d, const hkv_qwen_state_t& ref) {
    const auto h = d.read();
    CHECK(h[0].epoch == ref.epoch && h[0].end == ref.end && h[0].refresh_end == ref.refresh_end);
    CHECK(h[0].warm == ref.warm && h[0].count == ref.count);
    CHECK(std::equal(ref.blocks, ref.blocks + ref.count, h[0].blocks));
}

static void selection(u32 width) {
    constexpr u32 nb = 2304, stride = HKV_WIDE_STRIDE;
    auto pooled = values(nb * 128);
    std::fill_n(pooled.begin(), 128, 0);
    Buffer<u16> dp(pooled);
    vector<byte> index(nb * width);
    Buffer<byte> di(index.size());
    hkv_qwen_index_t ci{pooled.data(), nullptr, nullptr, 0, 0, nb, width, 0, 0, index.data()};
    hkv_qwen_index_t gi{dp.ptr, nullptr, nullptr, 0, 0, nb, width, 0, 0, di.ptr};
    OK(hkv_qwen_index_cpu(&ci));
    OK(hkv_qwen_index_hip(&gi, stream));
    di.equals(index);
    auto qbits = values(65 * 512);
    vector<float> iq(qbits.size());
    std::transform(qbits.begin(), qbits.end(), iq.begin(), hkv::fp);
    Buffer<float> dq(iq);
    hkv_qwen_state_t live{}, pending{};
    Buffer<hkv_qwen_state_t> d_live(1), d_pending(1);
    Buffer<int32_t> rc(1);
    auto test = [&](u32 start, u32 rows, u32 mode, bool spec, u32 accepted, bool reset) {
        if (reset) {
            live = {};
            d_live.upload(&live);
        }
        hkv_qwen_query_t q{iq.data(), index.data(), rows, start, nb, width},
            gq{dq.ptr, di.ptr, rows, start, nb, width};
        if (rows <= 4) {
            vector<float> sc(rows * nb);
            Buffer<float> dsc(sc.size());
            OK(hkv_qwen_scores_cpu(&q, sc.data()));
            OK(hkv_qwen_scores_hip(&gq, dsc.ptr, stream));
            const auto actual = dsc.read();
            float peak = 0;
            for (size_t i = 0; i < sc.size(); ++i) {
                if (std::isinf(sc[i]))
                    CHECK(actual[i] == sc[i]);
                else {
                    CHECK(std::isfinite(actual[i]));
                    peak = std::max(peak, std::abs(actual[i] - sc[i]));
                }
            }
            std::printf("scores width=%u offset=%u rows=%u max_abs=%.9g\n", width, start, rows, peak);
            CHECK(peak == 0.f);
        }
        vector<int32_t> ids(rows * stride, -1), counts(rows);
        Buffer<int32_t> dids(ids), dn(rows);
        hkv_qwen_policy_t p{q, 9, mode, 16, spec, stride, &live, &pending, ids.data(), counts.data()};
        hkv_qwen_policy_t g{gq, 9, mode, 16, spec, stride, d_live.ptr, d_pending.ptr, dids.ptr, dn.ptr};
        const auto bytes = hkv_qwen_policy_scratch_bytes(&p);
        vector<uint64_t> scratch((bytes + 7) / 8);
        Buffer<uint64_t> temp(scratch.size());
        OK(hkv_qwen_policy_select_cpu(&p, scratch.data(), bytes));
        OK(hkv_qwen_policy_select_hip(&g, temp.ptr, bytes, stream));
        dids.equals(ids);
        dn.equals(counts);
        compare_state(d_live, live);
        compare_state(d_pending, pending);
        OK(hkv_qwen_policy_commit_cpu(&live, &pending, 9, start, rows, accepted));
        OK(hkv_qwen_policy_commit_hip(d_live.ptr, d_pending.ptr, 9, start, rows, accepted, rc.ptr, stream));
        CHECK(rc.read()[0] == HKV_OK);
        compare_state(d_live, live);
    };
    test(2, 4, 0, false, 4, true);
    test(2046, 4, 0, false, 4, true);
    test(4500, 1, 1, false, 1, true);
    test(4501, 1, 1, false, 1, false);
    test(4502, 4, 1, true, 0, false);
    test(4502, 4, 1, true, 2, false);
    test(4504, 1, 1, false, 1, false);
    test(9000, 64, 1, false, 64, true);
    test(9064, 1, 1, false, 1, false);
    test(9001, 65, 1, false, 65, true);
    test(9000, 4, 0, false, 4, true);
    di.equals(index);
    dq.equals(iq);
    std::printf("PASS GPU index width=%u scores, exact, four HKV paths, speculative isolation and commit\n", width);
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int device;
    HIP(hipGetDevice(&device));
    hipDeviceProp_t prop{};
    HIP(hipGetDeviceProperties(&prop, device));
    std::printf("HIP device=%d name=%s arch=%s memory=%zu\n", device, prop.name, prop.gcnArchName,
                prop.totalGlobalMem);
    CHECK(std::strncmp(prop.gcnArchName, "gfx1201", 7) == 0);
    HIP(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    kv(HKV_KV_BF16);
    kv(HKV_KV_INT8);
    raw_index();
    selection(HKV_IDX_BF16);
    selection(HKV_IDX_INT8);
    HIP(hipStreamDestroy(stream));
    std::puts("PASS test_qwen_gpu");
    return 0;
}
