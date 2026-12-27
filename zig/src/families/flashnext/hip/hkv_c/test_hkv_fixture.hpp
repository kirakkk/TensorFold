#pragma once
// Compile offline. This program itself requires a separately admitted device run.
#include "hkv_kernels.hip"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>
using std::vector;

#define CHECK(e) do { if (!(e)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #e); std::exit(1); } } while (0)
#define HIP(e) do { auto rc = (e); if (rc != hipSuccess) { \
    std::fprintf(stderr, "FAIL HIP line %d: %s\n", __LINE__, hipGetErrorString(rc)); std::exit(1); } } while (0)
#define RUN(name, nx, ny, nt, a) do { \
    hkv_##name##_kernel<<<dim3(nx, ny), nt, 0, queue>>>(a); HIP(hipGetLastError()); } while (0)

static hipStream_t queue;
static std::mt19937 rng(59731);
static float sample() { return float(int(rng() % 131071) - 65535) / 32768.f; }

template<class T> struct Dev {
    T* ptr;
    size_t n;
    explicit Dev(size_t count) : n(count) { HIP(hipMalloc((void**)&ptr, n * sizeof(T))); }
    explicit Dev(const vector<T>& v) : Dev(v.size()) { write(v); }
    Dev(const Dev&) = delete;
    ~Dev() { HIP(hipFree(ptr)); }
    void write(const vector<T>& v) {
        CHECK(n == v.size());
        HIP(hipMemcpyAsync(ptr, v.data(), n * sizeof(T), hipMemcpyHostToDevice, queue));
        HIP(hipStreamSynchronize(queue));
    }
    vector<T> read(size_t limit = SIZE_MAX) const {
        vector<T> v(std::min(n, limit));
        HIP(hipMemcpyAsync(v.data(), ptr, v.size() * sizeof(T), hipMemcpyDeviceToHost, queue));
        HIP(hipStreamSynchronize(queue));
        return v;
    }
};
