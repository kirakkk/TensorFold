#include "hkv_abi.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct hkv_store {
    FILE* file = nullptr;
    fs::path path;
    uint32_t width = 0;
    hkv_store_stats_t stats{};
    ~hkv_store() {
        if (!file) return;
        std::fclose(file);
#ifdef _WIN32
        // D opens a delete-on-close file with the Windows CRT.
#else
        std::error_code ec;
        fs::remove(path, ec);
#endif
    }
    bool seek(uint64_t block) {
        std::clearerr(file);
#ifdef _WIN32
        return _fseeki64(file, static_cast<int64_t>(block * width), SEEK_SET) == 0;
#else
        return fseeko(file, static_cast<off_t>(block * width), SEEK_SET) == 0;
#endif
    }
};

extern "C" int hkv_open(const char* dir, const char* tag, uint32_t width, uint32_t flags, hkv_store_t** out) {
    if (!out) return HKV_INVALID;
    *out = nullptr;
    if (!dir || !*dir || !tag || !*tag || flags ||
        (width != HKV_KV_BF16 && width != HKV_KV_INT8 && width != HKV_IDX_BF16 && width != HKV_IDX_INT8))
        return HKV_INVALID;
    try {
        const std::string label(tag);
        if (label.size() > 128 || label.find_first_of("/\\:*?\"<>|") != std::string::npos) return HKV_INVALID;
        auto s = std::make_unique<hkv_store>();
        s->width = width;
        s->stats.epoch = 1;
        static std::atomic<uint64_t> counter{0};
        const std::string stem = "hkv-" + label + "-" +
                                 std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "-";
        for (int attempt = 0; attempt < 32; ++attempt) {
            s->path = fs::u8path(dir) / fs::u8path(stem + std::to_string(counter++) + ".tmp");
#ifdef _WIN32
            _wfopen_s(&s->file, s->path.c_str(), L"w+bxD");
#else
            s->file = std::fopen(s->path.c_str(), "w+bx");
#endif
            if (s->file) {
                *out = s.release();
                return HKV_OK;
            }
            if (errno != EEXIST) return HKV_IO;
        }
        return HKV_IO;
    } catch (const std::bad_alloc&) {
        return HKV_MEMORY;
    } catch (...) {
        return HKV_IO;
    }
}

extern "C" int hkv_append(hkv_store_t* s, uint64_t epoch, uint64_t first, const void* data, uint32_t n) {
    if (!s) return HKV_INVALID;
    auto& st = s->stats;
    if (epoch != st.epoch) return HKV_EPOCH;
    if (first != st.archived_blocks || first + n > UINT64_C(4294967296)) return HKV_RANGE;
    if (!n) return HKV_OK;
    if (!data) return HKV_INVALID;
    const uint64_t bytes = uint64_t(n) * s->width;
    if (!s->seek(first) || std::fwrite(data, 1, bytes, s->file) != bytes || std::fflush(s->file)) return HKV_IO;
    st.archived_blocks += n;
    st.file_bytes = std::max(st.file_bytes, st.archived_blocks * s->width);
    st.bytes_written += bytes;
    return HKV_OK;
}

extern "C" int hkv_fetch(hkv_store_t* s, uint64_t epoch, const uint32_t* req, uint32_t n, void* out,
                         uint32_t capacity, uint32_t* blocks, uint32_t* count, uint32_t* remap) {
    if (!s || !count) return HKV_INVALID;
    *count = 0;
    auto& st = s->stats;
    if (epoch != st.epoch) return HKV_EPOCH;
    if (n == 0) {
        ++st.fetch_calls;
        return HKV_OK;
    }
    if (!req || !out || !blocks || !remap) return HKV_INVALID;
    try {
        std::vector<uint32_t> sorted(req, req + n);
        std::sort(sorted.begin(), sorted.end());
        if (sorted.back() >= st.archived_blocks) return HKV_RANGE;
        sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
        if (sorted.size() > capacity) return HKV_CAPACITY;
        uint32_t runs = 0;
        for (size_t i = 0; i < sorted.size();) {
            size_t end = i + 1;
            while (end < sorted.size() && sorted[end] - sorted[end - 1] == 1) ++end;
            const size_t bytes = (end - i) * s->width;
            auto* dst = static_cast<unsigned char*>(out) + i * s->width;
            if (!s->seek(sorted[i]) || std::fread(dst, 1, bytes, s->file) != bytes) return HKV_IO;
            ++runs;
            i = end;
        }
        for (uint32_t i = 0; i < n; ++i) {
            remap[i] = uint32_t(std::lower_bound(sorted.begin(), sorted.end(), req[i]) - sorted.begin());
        }
        std::copy(sorted.begin(), sorted.end(), blocks);
        *count = uint32_t(sorted.size());
        ++st.fetch_calls;
        st.req_blocks_total += n;
        st.unique_blocks_read += *count;
        st.coalesced_reads += runs;
        st.bytes_read += sorted.size() * s->width;
        return HKV_OK;
    } catch (...) {
        return HKV_MEMORY;
    }
}

extern "C" int hkv_rewind(hkv_store_t* s, uint64_t keep, uint64_t* epoch) {
    if (!s || !epoch) return HKV_INVALID;
    if (keep > s->stats.archived_blocks || s->stats.epoch == UINT64_MAX) return HKV_RANGE;
    s->stats.archived_blocks = keep;
    *epoch = ++s->stats.epoch;
    return HKV_OK;
}

extern "C" int hkv_get_stats(const hkv_store_t* s, hkv_store_stats_t* out) {
    if (!s || !out) return HKV_INVALID;
    *out = s->stats;
    return HKV_OK;
}

extern "C" void hkv_close(hkv_store_t* s) {
    delete s;
}
