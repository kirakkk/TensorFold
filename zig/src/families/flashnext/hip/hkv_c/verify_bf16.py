"""Run production BF16 indexing, gather, packing and radix bodies on CPU with clang++."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent


def host_source():
    # Preserve the actual device entry bodies. Supply HIP intrinsics in the host harness.
    src = (HERE / "hkv_kernels.hip").read_text(encoding="utf-8")
    include = '#include "hkv_gpu.hip"'
    if src.count(include) != 1:
        raise ValueError("changed HkvParams includes")
    src = src.replace(include, '#include "hkv_policy.hpp"\nusing namespace hkv;')
    # This fixture passes pre-pooled BF16 keys. Trap any unexpected graph-side pooling.
    pool = '#include "../../../../../kernels/hip/flashnext/index_pool.hpp"'
    if src.count(pool) != 1:
        raise ValueError("changed device pool include")
    src = src.replace(pool, 'template<class... T> void fn_idx_pool_block(T...) { std::abort(); }')
    rank = (HERE / "hkv_rank.hpp").read_text(encoding="utf-8")
    # Model each barrier and prefix scan across all 256 CPU coroutines.
    rank = rank[:rank.index("__device__ u32 prefix256(")] + rank[rank.index("__device__ u32 bits("):]
    for name in ("top", "question_union"):
        entry = f"HKV_ENTRY({name})"
        begin = rank.index(entry)
        end = rank.index("\n}", begin)
        code = rank[begin:end].replace(entry, f"Lane hkv_{name}_kernel(HkvParams p)")
        code = code.replace("return;", "co_return;").replace("__syncthreads()", "co_await barrier()")
        code = code.replace("prefix256(", "co_await Scan(")
        rank = rank[:begin] + code + rank[end:]
    return src.replace('#include "hkv_rank.hpp"', rank)


def main():
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        (tmp / "kernel_host.hpp").write_text(host_source(), encoding="utf-8")
        exe = tmp / "bf16_cpu.exe"
        subprocess.run(["clang++", "-std=c++20", "-O2", "-ffp-contract=off", "-Wall", "-Wextra",
                        "-Werror", "-I", str(HERE), "-I", str(tmp), str(HERE / "test_bf16_cpu.cpp"),
                        "-o", str(exe)], check=True, cwd=tmp)
        subprocess.run([str(exe)], check=True, cwd=tmp)


if __name__ == "__main__":
    main()
