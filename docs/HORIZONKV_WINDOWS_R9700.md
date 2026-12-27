# HorizonKV on Windows 11 and Radeon AI PRO R9700

[中文](HORIZONKV_WINDOWS_R9700_ZH.md) · [Launcher](../scripts/start_hkv_windows.ps1) · [Benchmark inputs](../scripts/hkv_requests.py)

This branch runs Qwen4-35B-A3B EXL3 on one 32 GB R9700 (`gfx1201`). HorizonKV (HKV) keeps a small active set for ten sparse attention (QSA) layers and retrieves older blocks from local storage. It is opt-in. **`hkv=off` leaves native attention in place.**

Start with **GraphDraft at 32K** to check your installation. For long retrieval, use **Graph at 400K or 1M**. The largest measured request had 960,000 input tokens in a 1,048,576-token window. The model returned all eight facts late and failed the first-answer test. Window capacity, recall and answer order are separate results.

## Build from source

Use Windows 11 x64, a driver for the R9700, the AMD ROCm HIP SDK with `gfx1201` support (tested with 7.2 and AMD Clang 21), Zig **0.17.0**, and Visual Studio 2022 C++ Build Tools with the Windows SDK. Open **Developer PowerShell for VS 2022** for x64 at the repository root. Make `zig` available on `PATH`. Use a short checkout path if other tools still enforce Windows path limits.

```powershell
# If the installer did not set HIP_PATH, set it to your SDK root.
if (!$env:HIP_PATH) { $env:HIP_PATH = Join-Path $env:ProgramFiles 'AMD\ROCm\7.2' }
$env:PATH = "$env:HIP_PATH\bin;$env:PATH"
zig version
zig build native-hip -Dhip=true -Dhip-arch=gfx1201 -Doptimize=ReleaseSafe -j8
```

The output is `zig-out\native-hip\bin\tensorfold-native.exe`. Lower `-j8` if host memory is tight. The build discovers the compiler via `HIP_PATH`, `ROCM_PATH` or `PATH`. In the Windows SDK it calls the Clang next to `hipcc.exe` directly to preserve paths with spaces. It looks for `ocml.bc` in `amdgcn\bitcode` and `lib\llvm\amdgcn\bitcode`. For a nonstandard SDK, pass `-Dhipcc=...` and `-Dhip-device-lib=...`.

A clean build compiles **33 base HIP groups and one module containing 16 HKV kernels**, then embeds the 34 images in the executable. No prebuilt device cache, weights or running GPU are needed for compilation. For serving, keep the SDK runtime DLLs on `PATH`. If detection fails, set `TENSORFOLD_HIP` to the full path of the installed HIP runtime DLL.

## Choose a profile

Obtain the target checkpoint and optional 4-bit DFlash2 drafter separately, subject to their own licenses. Point to local directories containing `config.json` and weights. Use a local NVMe volume supporting 4 KiB aligned unbuffered transfers. Keep the resolved cold path below 160 UTF-8 bytes. Reserve at least **25 GiB free on that volume for 1M**. A 32 GB host had little margin while loading, so leave headroom for the OS and mapped weights.

```powershell
$env:TF_MODEL_DIR = '.\models\qwen4-exl3'
$env:TF_DRAFTER_DIR = '.\models\dflash2-4bit'
$env:TF_HKV_DIR = '.\cold'
Get-Help .\scripts\start_hkv_windows.ps1 -Full
.\scripts\start_hkv_windows.ps1 -Mode GraphDraft -Window 32 -PrintCommand
.\scripts\start_hkv_windows.ps1 -Mode GraphDraft -Window 128 -PrintCommand
.\scripts\start_hkv_windows.ps1 -Mode Graph -Window 400 -PrintCommand
.\scripts\start_hkv_windows.ps1 -Mode Graph -Window 1024 -PrintCommand
```

Preview is the default. Replace `-PrintCommand` with **`-Serve`** to start a foreground server and use the GPU. The default bind is `127.0.0.1:8910`. `-HostAddr` and `-Port` change it. Avoid exposing an unauthenticated service. `-ModelPath`, `-DrafterPath`, `-ColdDir` and `-ExePath` override discovery. Without `TF_HKV_DIR` the launcher uses `tensorfold-hkv-cold` under the system temporary directory. KV data can contain sensitive information. Use private local storage.

| Profile | Window in units of 1,024 | KV / index | When to use |
| --- | --- | --- | --- |
| Off | 32, 64, 128, 256, 400, 1024 | Native | Control without drafts. Large windows can fail admission. |
| GraphDraft | 32, 64, 128, 256 | INT8 / BF16 | Linear DFlash2. Only the 32K test established full greedy parity. |
| Graph | 32, 64, 128, 256 | INT8 / BF16 | Single-step control for the smaller presets. |
| Graph | 400, 1024 | INT8 / INT8 | Recommended long-context profiles, no drafter. |

64K is an unmeasured preset. The launcher warns on GraphDraft at 400K and rejects it at 1M. With HKV use one GPU (`world=1`), `--parallel 1` and one linear request. Tree drafts and multi-request `qsa_batch` are guarded and unsupported. This port does not qualify other checkpoints, GPUs or concurrent workloads.

## How the working set is built

1. **Commit four tokens at a time.** Each token has K0, K1, V0 and V1, each 256 elements. A BF16 block occupies 8 KiB. An INT8 block has a 4 KiB data page and 16 FP16 scales (32 B). The Windows store groups 128 scale records per 4 KiB page. A separate search index uses 256 B per block in BF16 or 132 B in INT8.
2. **Keep recent rows on device.** The hot ring and uncommitted tail stay available while older complete blocks move to disk. `OVERLAPPED` reads use an IO completion port (IOCP), queue depth 64 and `FILE_FLAG_NO_BUFFERING`. Batching and deduplication reduce redundant cold reads.
3. **Rank and gather.** The [16 kernels](../zig/src/families/flashnext/hip/hkv_c/hkv_kernels.hip) stage, pack, score, select, expand, rerank, unpack and gather on one ordered HIP stream. The resident fast path needs no explicit stream synchronization between these launches. Refresh and cold misses can still wait for I/O or host decisions.
4. **Share prefill scratch.** The ten QSA layers reuse one workspace. Chunks cover up to 1,024 rows. For long INT8 prompts the final two 64-row slices get separate exact question scoring, including at split boundaries. This preserves opportunities to select facts for both parts of the question.
5. **Verify and replay.** Linear DFlash2 stages speculative rows and commits only the accepted prefix. Eligible non-refresh steps read `dev_pos` on device so the same graph can replay at new positions. Refreshes, cold work and ineligible shapes use the ordinary path.

The usual sparse selection budget is **512 blocks (2,048 tokens)** plus recent/partial rows. Question expansion and grouped prefill can use larger unions. This favors locating records or code in long inputs. It offers no dense, million-token whole-document coverage guarantee.

## Policy reference

Pass comma-separated pairs to `--policy`. HKV requires `kv=device` and disables generic graphs. A typical long preset is `kv=device,graphs=off,hkv=int8,hkv_layer_mask=all,hkv_hot_tokens=512,hkv_refresh_interval=32,hkv_index_mode=int8,hkv_graphs=nonrefresh`.

| Key | Meaning |
| --- | --- |
| `hkv` | `off` (default), `shadow` (retain native attention and mirror storage), `bf16` (compact BF16 blocks), `int8` (quantized blocks). |
| `hkv_layer_mask` | `all` by default, or zero-based model layer IDs joined by `+`, e.g. `3+7+39`. Only QSA layers participate. |
| `hkv_hot_tokens` | Default 512. Positive multiple of four. More resident rows consume more device memory. |
| `hkv_refresh_interval` | Default 32, accepted range 1–2048. Reuse ranked blocks between refreshes. The INT8 device path requires an interval ≤128 and at least interval + 4 hot rows. |
| `hkv_index_mode` | `bf16` by default. `int8` requires `hkv=int8` and reduces index storage. |
| `hkv_graphs` | `off` by default. `drafter` enables draft replay in compact modes. `nonrefresh` permits eligible dynamic-position INT8 replay. |
| `hkv_dir` / `TF_HKV_DIR` | Local cold storage directory. Prefer the environment variable for paths that include commas. |
| `hkv_trace` | Optional diagnostic trace file. Leave unset during timing. |

In a direct invocation, `TF_POLICY` is applied after the CLI. `TF_HKV_MODE`, `TF_HKV_DIR`, `TF_HKV_HOT_TOKENS`, `TF_HKV_REFRESH_INTERVAL`, `TF_HKV_INDEX_MODE`, `TF_HKV_LAYER_MASK`, `TF_HKV_TRACE` and `TF_HKV_GRAPHS` then override individual fields. The launcher isolates these overrides and restores them after the child exits.

## What was measured

These are individual pre-release hardware observations. The community build was checked offline. No fresh throughput measurement or statistical confidence interval is implied.

- Windows 11, AMD Ryzen 9 5950X, 32 GB DDR4-3200, one AMD Radeon AI PRO R9700 32 GB (`gfx1201`, factory 300 W).
- Local NVMe SSD for the cold store, SATA SSD for the model and memory-mapped per-layer embeddings (PLE). The host n-gram table maps roughly 38.1 GiB.
- Qwen4-35B-A3B-EXL3-4.36bpw-v3, optional DFlash2 4-bit, one request at a time, greedy decoding, seed 1234, `ignore_eos=true`, prompt cache and checkpoint slots disabled.

| Window | Input tokens | Output | Profile | QSA saved | TTFT (s) | Decode (tok/s) | First lines |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 32K | 3,617 | 512 | GraphDraft | 67.8% | 1.020 | 119.9 | 4/4 |
| 128K | 32,768 | 512 | GraphDraft | 89.7% | 11.472 | 52.5 | 8/8 |
| 256K | 65,024 | 512 | GraphDraft | 93.3% | 22.561 | 56.7 | 8/8 |
| 400K | 119,808 | 512 | Graph | 96.1% | 35.430 | 62.3 | 8/8 |
| 1M | 524,288 | 256 | Graph | 97.5% | 328.190 | 62.0 | 8/8 |
| 1M | 960,000 | 256 | Graph | 97.5% | 331.855 | 73.3 | **0/8** |

**Memory.** QSA saved is `1 − resident QSA bytes / native QSA bytes` at the same capacity. At 1M this was 548,654,080 versus 22,147,330,560 bytes. The shared temporary workspace has a separate calculated upper bound of 72,931,328 bytes. Whole-card dedicated memory peaked at **25.11 GiB** in Windows DXGI/WDDM sampling (about 200 ms intervals), with 23.16 GiB attributed to the engine. The lowest observed free system RAM including load was 389.52 MiB. The native control with a 30.71 GiB device budget admitted at most **371,146 tokens**. It refused 1M at preflight, before a full allocation.

**Time.** Time to first token (TTFT) excludes model startup. At 400K, prefill of about 120K tokens took about 35.4 s to the first token. Sustained decode is (output count − 1) divided by server decode seconds. At `--context 1048576` one process served the 524,288 and 960,000 token prompts sequentially with no prefix hit. Their prefill times were 328.183 and 331.847 s, cold footprints 5.04 and 9.23 GiB, and each replayed 243 of 255 decode steps. Different inputs and warm storage make these timings unsuitable for linear extrapolation.

**Quality.** The 32K drafted and single-step outputs matched **512/512 greedy token IDs**. There was no paired ID check for 128K or 256K. At 400K the separate drafted run returned 8/8 facts at 58.1 tok/s but matched only **90/512 IDs**, first differing at zero-based position 86. Use Graph there. At 960,000 input tokens the first eight lines contained **0/8** required records. Lines 13–20 contained all **8/8** in order. This missed the predefined first-answer threshold of 6/8.

## Reproduce the retrieval probes

The [request generator](../scripts/hkv_requests.py) reconstructs deterministic synthetic prompts with scattered key/value records and verifies the SHA-256 of each token list. It uses the checkpoint's token IDs directly. Use `32K`, `128K`, `256K` or `400K` for the corresponding window and `512K` then `960K` for the same 1M server. Each case has the exact input count in the table. The first command below only writes a new file. **The curl command sends an inference request** to a server already started with `-Serve`.

```powershell
python scripts/hkv_requests.py 32K --output request.json
curl.exe --fail --no-buffer -H 'Content-Type: application/json' --data-binary '@request.json' http://127.0.0.1:8910/v1/completions -o answer.sse
python scripts/hkv_requests.py 32K --stream answer.sse
```

Use fresh filenames for each case. The scorer expects a complete TensorFold v1 token stream. `first_lines` counts the expected key/value pairs in the first four or eight lines, `ordered` checks their sequence, and `anywhere` also counts later exact lines. To score plain completion text alone, use `--score answer.txt`. For the 32K control, switch the server to Graph, generate with `--plain` and compare `token_sha256` for all 512 IDs. Save the server timing counters and sample system memory separately. A matching fact count alone cannot establish speculative equivalence.

## Offline checks

After building the native executable, use the same x64 developer shell with Python 3 and NumPy (tested with Python 3.13 and NumPy 2.2.6). These commands compile device tests as files, run CPU checks and inspect embedded code. They never launch the server or a GPU test.

```powershell
$hip = 'zig/src/families/flashnext/hip'
$hc = "$hip/hkv_c"
zig build test-hkv-host test-draft-hip-host hkv-hip-build -Dhip=true -Dhip-arch=gfx1201 -Doptimize=ReleaseSafe
zig test "$hip/hkv_bridge.zig" -O Debug
zig test "$hip/hkv_bridge.zig" -O ReleaseSafe
& "$hc/build_offline.ps1"
python "$hc/test_cpu.py"
python "$hc/verify_bf16.py"
python "$hc/verify_images.py"
python "$hc/verify_graph.py"
python "$hc/verify_1m.py"
.\scripts\test_hkv_windows.ps1
```

The host tests cover selection, commit and rollback, IOCP and layout bounds. The differential checks exercise C++/NumPy and a BF16 CPU simulation. Image checks compare embedded device code and entry points. Only hardware execution can validate driver behavior and decoded outputs.

## Credits and license scope

This is a fork of [Ash Hart's TensorFold](https://github.com/ashhart/TensorFold/tree/c05d9ff3b879b94d2c7c0d35967b5b1536eeb7e0) (Apache-2.0, with earlier MIT notices). The R9700 foundation derives from [Jay Leaton's 18 HIP patches](https://github.com/jayleaton/qwen4-35b-a3b-tensorfold/tree/09ad58c8ed8d79bdac98261b3f67f19c7f8245de/r9700/patches/hip) at `09ad58c8`, under TensorFold's terms. His own recipe tools and documentation are MIT. The block layout and retrieval policy follow [Ash Hart's HorizonKV](https://github.com/ashhart/HKV/tree/2cef2c7a1019070f5b498ab75566572eb8b85f57) at `2cef2c7a` (MIT). See [LICENSE](../LICENSE), [NOTICE](../NOTICE) and [third-party notices](../THIRD_PARTY_NOTICES.md) for attribution and component-specific terms.
