// Build offline. Running this program requires separate device authorization.
#include "test_hkv_fixture.hpp"

// P=2080 is resident at R64. At R16/R32 the host admission test sends this position to eager.
static void resident_replay(u32 n, u32 bank, u32 width) {
    constexpr u32 pitch = 4228, stage_rows = 12, hot_rows = 512;
    const u32 stride = bank ? 2560 : 4608;
    vector<float> keys(n * 512), norm(128, 1.f);
    vector<u16> values(keys.size()), idx(n * 640, bf(1.f)), raw(stage_rows * 128, bf(1.f));
    vector<u16> stage(stage_rows * 1024), hot(hot_rows * 1024), slot(stride * 1024);
    vector<u32> blocks(512), meta(n + 1);
    vector<int> ids(n * pitch, -1), flags(n, -1);
    vector<byte> trial(2 * width, 0xcd);
    Dev<float> dk(keys.size()), dn(norm);
    Dev<u16> dv(values.size()), di(idx), dr(raw), ds(stage.size()), dh(hot.size()), dw(slot.size()), pool(256);
    Dev<u32> db(blocks.size()), dp(meta.size());
    Dev<int> dl(ids.size()), counts(n), listed(n);
    Dev<byte> dt(trial.size()), records(2 * 4128), table(600 * width);

    HkvParams p{};
    p.dev_pos = dp.ptr; p.rows = p.length = n; p.stage_rows = stage_rows; p.hot_rows = hot_rows;
    p.ik_norm = dn.ptr; p.eps = 1.e-6f; p.theta = 1.f; p.rotary = 64;
    p.stride = stride; p.count = p.skip = 512; p.pitch = pitch;
    p.index_bytes = width; p.record_bytes = 4128;
    p.stage = ds.ptr; p.raw = dr.ptr; p.keys = dk.ptr; p.values = dv.ptr; p.idx = di.ptr;
    p.trial = dt.ptr; p.pooled = pool.ptr; p.hot = dh.ptr; p.slot = dw.ptr; p.blocks = db.ptr;
    p.ids = dl.ptr; p.counts = counts.ptr; p.listed = listed.ptr;
    p.records = records.ptr; p.index = table.ptr;
    auto clear = [&]() {
        ds.write(stage); dr.write(raw); dh.write(hot); dw.write(slot); dt.write(trial);
        dl.write(ids); counts.write(flags); listed.write(flags);
    };
    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    for (u32 pos : {2080u, 2081u, 2084u, 2087u, 2210u}) {
        const u32 ranked = pos < 2112 ? 512 : 544;
        const u32 full = (pos + n) / 4 - ranked, done = (pos % 4 + n) / 4;
        std::iota(meta.begin(), meta.end() - 1, pos);
        meta[n] = ranked;
        std::iota(blocks.begin(), blocks.end(), (ranked - 512) / 2);
        for (float& x : keys) x = sample();
        for (auto* v : {&values, &stage, &hot, &slot}) for (u16& x : *v) x = bf(sample());
        dk.write(keys); dv.write(values); db.write(blocks); dp.write(meta);
        clear();
        if (!exec) {
            HIP(hipStreamBeginCapture(queue, hipStreamCaptureModeThreadLocal));
            RUN(stage_kv_idx, n, 1, 256, p);
            RUN(pack_index, (n + 3) / 4, 1, 256, p);
            RUN(gather, 64 + 3 + n + 3, 4, 256, p);
            RUN(build_nonrefresh_ids, n, 1, 256, p);
            HIP(hipStreamEndCapture(queue, &graph));
            HIP(hipGraphInstantiateWithFlags(&exec, graph, 0));
        }
        HIP(hipGraphLaunch(exec, queue));
        const auto graph_stage = ds.read(), graph_raw = dr.read(), graph_slot = dw.read();
        const auto graph_ids = dl.read(), graph_counts = counts.read(), graph_listed = listed.read();
        const auto packed = dt.read();
        CHECK(dh.read() == hot);
        for (u32 r = 0; r < n; ++r) {
            const u32 end = pos + r + 1, m = 4 * (512 + end / 4 - ranked);
            CHECK(graph_counts[r] == int(m + end % 4) && graph_listed[r] == 1);
            for (u32 j = 0; j < m; ++j) CHECK(graph_ids[r * pitch + j] == int(j));
            const u32 tail = 4 * (512 + full + end / 4 - pos / 4);
            for (u32 j = 0; j < end % 4; ++j) CHECK(graph_ids[r * pitch + m + j] == int(tail + j));
        }
        const auto pooled = done ? pool.read(done * 128) : vector<u16>{};
        for (u32 b = 0; b < done; ++b) {
            // Unit keys, unit scale and theta=1 give a direct check on the global RoPE position.
            const float a = float((pos / 4 + b) * 4);
            CHECK(fabsf(fp(pooled[b * 128]) - (cosf(a) - sinf(a))) < .01f);
            CHECK(fabsf(fp(pooled[b * 128 + 32]) - (cosf(a) + sinf(a))) < .01f);
        }
        HkvParams eager = p;
        eager.dev_pos = nullptr; eager.pos = pos; eager.ranked = ranked;
        auto keep = [&](u32 accept) {
            HkvParams k = eager;
            k.count = (pos % 4 + accept) / 4;
            if (k.count) {
                RUN(pack_committed_blocks, k.count, 16, 256, k);
                if ((pos + accept) % 4) RUN(keep_tail, (pos + accept) % 4, 1, 256, k);
            }
        };
        const u32 accept = n == 1 || pos == 2087 ? n : n / 2;
        keep(accept);
        const auto graph_hot = dh.read(), graph_tail = ds.read();
        clear();
        RUN(stage_kv_idx, n, 1, 256, eager);
        if (done) RUN(pack_index, done, 1, 128, eager);
        RUN(gather, full * 4 + pos % 4 + n, 4, 256, eager);
        RUN(build_nonrefresh_ids, n, 1, 256, eager);
        CHECK(ds.read() == graph_stage && dr.read() == graph_raw && dw.read() == graph_slot);
        CHECK(dt.read() == packed && dl.read() == graph_ids && counts.read() == graph_counts);
        CHECK(listed.read() == graph_listed);
        keep(accept);
        CHECK(dh.read() == graph_hot && ds.read() == graph_tail);
    }
    HIP(hipGraphExecDestroy(exec));
    HIP(hipGraphDestroy(graph));
    std::printf("PASS dev_pos_nonrefresh_replay rows=%u bank=%u index_bytes=%u\n", n, bank, width);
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
    for (u32 bank : {0u, 1u}) for (u32 width : {132u, 256u})
        for (u32 n : {1u, 6u, 8u}) resident_replay(n, bank, width);
    HIP(hipStreamDestroy(queue));
    std::puts("PASS test_graph_gpu");
    return 0;
}
