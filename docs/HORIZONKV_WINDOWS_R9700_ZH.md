# Windows 11 与 Radeon AI PRO R9700 上的 HorizonKV

[English](HORIZONKV_WINDOWS_R9700.md) · [启动脚本](../scripts/start_hkv_windows.ps1) · [生成测试输入](../scripts/hkv_requests.py)

本分支在一张 32 GB 的 R9700（`gfx1201`）上运行 Qwen4-35B-A3B EXL3。HorizonKV（HKV）为 10 个稀疏注意力层（QSA）保留较小的活跃工作集，需要时从本地存储调回历史块。**默认 `hkv=off`，沿用原生注意力路径。**

初次验证建议用 **32K GraphDraft**。长文本定位建议用 **400K 或 1M Graph**。最大实测输入为 960,000 个 token，配置窗口为 1,048,576 个 token。模型最终找全了八条事实，但未通过首答测试。窗口能否分配、事实能否找回和回答顺序是否正确，需要分开看。

## 从源码构建

准备 Windows 11 x64、适配 R9700 的驱动、支持 `gfx1201` 的 AMD ROCm HIP SDK（实测 7.2、AMD Clang 21）、Zig **0.17.0** 和带 Windows SDK 的 Visual Studio 2022 C++ Build Tools。在仓库根目录打开 **VS 2022 x64 开发者 PowerShell**，保证 `PATH` 中能找到 `zig`。如果其他工具仍有 Windows 路径长度限制，建议使用短检出路径。

```powershell
# 安装程序未设置 HIP_PATH 时，请按本机 SDK 根目录填写。
if (!$env:HIP_PATH) { $env:HIP_PATH = Join-Path $env:ProgramFiles 'AMD\ROCm\7.2' }
$env:PATH = "$env:HIP_PATH\bin;$env:PATH"
zig version
zig build native-hip -Dhip=true -Dhip-arch=gfx1201 -Doptimize=ReleaseSafe -j8
```

产物为 `zig-out\native-hip\bin\tensorfold-native.exe`。主机内存紧张时可降低 `-j8` 的并行度。构建系统按 `HIP_PATH`、`ROCM_PATH`、`PATH` 查找编译器。Windows 下直接调用与 `hipcc.exe` 同目录的 Clang，避免 SDK 路径中的空格被拆开。设备库依次检查 `amdgcn\bitcode` 和 `lib\llvm\amdgcn\bitcode` 内的 `ocml.bc`。自定义安装可用 `-Dhipcc=...` 和 `-Dhip-device-lib=...` 显式指定。

空缓存构建会从源码编译 **33 组基础 HIP 内核和 1 个含 16 个 HKV 内核的模块**，共 34 个镜像嵌入可执行文件。编译无需预制设备缓存、模型权重或运行 GPU。启动服务时应让 `PATH` 包含 SDK 运行库目录。若自动查找失败，可把 `TENSORFOLD_HIP` 设为已安装 HIP 运行库 DLL 的完整路径。

## 选择运行档位

请按各自许可另行取得目标模型和可选的 4-bit DFlash2 草稿模型。路径指向包含 `config.json` 和权重的本地目录。冷存储建议选择支持 4 KiB 对齐无缓冲读写的本地 NVMe 卷。解析后的冷目录路径要短于 160 个 UTF-8 字节。**1M 档请在该卷至少留出 25 GiB**。参考机器只有 32 GB 内存，加载时余量很小，请为操作系统和权重映射留足空间。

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

默认只预览。将 `-PrintCommand` 换成 **`-Serve`** 才会在前台启动服务并使用 GPU。默认绑定 `127.0.0.1:8910`，可用 `-HostAddr` 和 `-Port` 修改。避免把未鉴权的服务暴露到外部网络。`-ModelPath`、`-DrafterPath`、`-ColdDir` 和 `-ExePath` 可覆盖自动发现的值。未设置 `TF_HKV_DIR` 时，脚本使用系统临时目录下的 `tensorfold-hkv-cold`。KV 数据可能含有敏感信息，请使用私有本地目录。

| 模式 | 窗口（单位为 1,024 token） | KV / 索引 | 使用建议 |
| --- | --- | --- | --- |
| Off | 32、64、128、256、400、1024 | 原生 | 无草稿对照。大窗口可能在准入时被拒绝。 |
| GraphDraft | 32、64、128、256 | INT8 / BF16 | 线性 DFlash2。仅 32K 样本验证了贪心输出逐 token 一致。 |
| Graph | 32、64、128、256 | INT8 / BF16 | 中短窗口单步对照。 |
| Graph | 400、1024 | INT8 / INT8 | 超长上下文推荐档，关闭草稿。 |

64K 是未单独测速的预设。脚本会对 400K GraphDraft 发出警告，并拒绝 1M GraphDraft。启用 HKV 时限单卡（`world=1`）、单并发（`--parallel 1`）和线性请求。树形草稿（`tree`）与多请求 `qsa_batch` 会被显式拦截。其他权重、显卡与并发场景尚未验证。

## 工作集与数据路径

1. **每四个 token 提交一个块。** 每个 token 包含 K0、K1、V0、V1 四段，每段 256 个元素。BF16 块为 8 KiB。INT8 块含 4 KiB 数据页和 16 个 FP16 缩放因子（32 B）。Windows 冷库把 128 条缩放记录合为一页 4 KiB。独立检索索引每块占 256 B（BF16）或 132 B（INT8）。
2. **近期数据留在显存。** 热环和未提交尾部可直接读取，较早的完整块转入冷库。Windows 使用 `OVERLAPPED`、I/O 完成端口（IOCP）、队列深度 64 和 `FILE_FLAG_NO_BUFFERING`，通过批量读取和去重减少重复访问。
3. **打分、重排与解包。** [16 个设备内核](../zig/src/families/flashnext/hip/hkv_c/hkv_kernels.hip)在同一条有序 HIP 流上完成暂存、打包、打分、筛选、扩展、精排、解包和收集。数据已驻留的快速路径在这些提交之间无需显式流同步。刷新和冷库未命中仍可能等待 I/O 或主机决策。
4. **预填共享工作区。** 10 层复用同一份临时空间，预填分段最多 1,024 行。较长 INT8 提示的末尾 2×64 行分别做精确问题打分，即使遇到分段边界也保留两段问题各自选中事实块的机会。
5. **投机验证与图重放。** 线性 DFlash2 先暂存候选行，只提交接受的前缀。符合条件的非刷新步从设备读取动态 `dev_pos`，同一张图可以在不同位置重放。刷新、冷读和不满足条件的形状走普通路径。

常规稀疏召回预算为 **512 个块（2,048 token）**，另有近期行和不完整尾块。问题扩展与合并预填的候选并集可以更大。该机制适合超长文本中的记录定位和代码检索，不能保证像稠密注意力一样覆盖百万 token 全文，也不能据此推断全文归纳能力。

## 策略参数

`--policy` 接受逗号分隔的键值对。HKV 要求 `kv=device` 并关闭普通图开关。典型长窗口配置为 `kv=device,graphs=off,hkv=int8,hkv_layer_mask=all,hkv_hot_tokens=512,hkv_refresh_interval=32,hkv_index_mode=int8,hkv_graphs=nonrefresh`。

| 键 | 含义 |
| --- | --- |
| `hkv` | 默认 `off`。`shadow` 保留原生注意力并镜像存储。`bf16` 使用紧凑 BF16 块。`int8` 使用量化块。 |
| `hkv_layer_mask` | 默认 `all`。也可用 `+` 连接从零开始的模型层号，如 `3+7+39`。只作用于 QSA 层。 |
| `hkv_hot_tokens` | 默认 512，必须是 4 的正整数倍。增加热区会占用更多显存。 |
| `hkv_refresh_interval` | 默认 32，允许 1–2048。两次刷新之间复用排序结果。INT8 设备路径要求间隔不超过 128，热区至少为间隔加 4。 |
| `hkv_index_mode` | 默认 `bf16`。`int8` 需要 `hkv=int8`，可降低索引占用。 |
| `hkv_graphs` | 默认 `off`。`drafter` 在紧凑模式启用草稿重放。`nonrefresh` 允许符合条件的 INT8 步按动态位置重放。 |
| `hkv_dir` / `TF_HKV_DIR` | 本地冷存储目录。路径包含逗号时建议使用环境变量。 |
| `hkv_trace` | 可选诊断跟踪文件。计时时建议留空。 |

直接运行时，`TF_POLICY` 在命令行之后生效。随后 `TF_HKV_MODE`、`TF_HKV_DIR`、`TF_HKV_HOT_TOKENS`、`TF_HKV_REFRESH_INTERVAL`、`TF_HKV_INDEX_MODE`、`TF_HKV_LAYER_MASK`、`TF_HKV_TRACE`、`TF_HKV_GRAPHS` 分别覆盖对应字段。启动脚本会隔离这些覆盖值，子进程退出后恢复原环境。

## 硬件实测

下表为发布前开发版本的单次实测值。社区分支只做离线复核，未重新上卡测速，也没有统计置信区间。

- Windows 11、AMD Ryzen 9 5950X、32 GB DDR4-3200、单张 AMD Radeon AI PRO R9700 32 GB（`gfx1201`，出厂 300 W）。
- NVMe SSD 存放冷库，SATA SSD 存放模型与内存映射的逐层嵌入（PLE）。主机 n-gram 表映射约 38.1 GiB。
- Qwen4-35B-A3B-EXL3-4.36bpw-v3，可选 DFlash2 4-bit。单请求、贪心解码、随机种子 1234、`ignore_eos=true`，关闭提示缓存和检查点槽。

| 窗口 | 输入 token | 输出 token | 模式 | QSA 节省 | 首 token 延迟（秒） | 持续解码（tok/s） | 首答 |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 32K | 3,617 | 512 | GraphDraft | 67.8% | 1.020 | 119.9 | 4/4 |
| 128K | 32,768 | 512 | GraphDraft | 89.7% | 11.472 | 52.5 | 8/8 |
| 256K | 65,024 | 512 | GraphDraft | 93.3% | 22.561 | 56.7 | 8/8 |
| 400K | 119,808 | 512 | Graph | 96.1% | 35.430 | 62.3 | 8/8 |
| 1M | 524,288 | 256 | Graph | 97.5% | 328.190 | 62.0 | 8/8 |
| 1M | 960,000 | 256 | Graph | 97.5% | 331.855 | 73.3 | **0/8** |

**内存。** QSA 节省比例按同窗口的 `1 − QSA 常驻字节数 / 原生 QSA 字节数` 计算。1M 档两者分别为 548,654,080 和 22,147,330,560 字节。共享临时工作区另计，计算上界为 72,931,328 字节。Windows DXGI/WDDM 约每 200 ms 采样一次，整卡专用显存峰值为 **25.11 GiB**，引擎进程峰值为 23.16 GiB。含加载阶段在内，系统可用物理内存最低为 389.52 MiB。原生对照在 30.71 GiB 可用设备预算下，准入上限为 **371,146 token**。1M 在预检时即遭拒绝，未发生分配后的显存耗尽。

**用时。** 首 token 延迟（TTFT）不含模型启动。400K 档预填约 120K 输入到首 token 用了约 35.4 秒。持续解码速率为（输出数 − 1）除以服务端解码秒数。设置 `--context 1048576` 后，同一进程先后接收 524,288 和 960,000 个 token 的输入，均无前缀命中。两次预填分别为 328.183、331.847 秒，冷库分别占 5.04、9.23 GiB。每次 255 个解码步中有 243 步重放图。输入内容与存储预热状态不同，不能据此线性外推。

**质量。** 32K 草稿与单步的贪心输出 **512/512 个 token ID 一致**。128K、256K 没有做配对 ID 检验。400K 单独测试草稿时虽然事实召回 8/8，速度为 58.1 tok/s，但仅 **90/512 个 ID 一致**，从零计数的首个分歧位置为 86，因此推荐 Graph。960,000 输入时首八行 **0/8**，第 13–20 行才依次出现完整的 **8/8**。该请求没有通过预定的首答 6/8 门槛。

## 复现事实召回测试

[请求生成器](../scripts/hkv_requests.py)使用目标模型的 token ID 生成确定性合成提示，分散插入键值记录，并校验 token 列表的 SHA-256。`32K`、`128K`、`256K`、`400K` 对应同名窗口。`512K`、`960K` 应在同一 1M 服务中顺序运行。各档输入长度见上表。以下第一条命令仅写入新文件。**curl 会向已用 `-Serve` 启动的服务发送实际推理请求。**

```powershell
python scripts/hkv_requests.py 32K --output request.json
curl.exe --fail --no-buffer -H 'Content-Type: application/json' --data-binary '@request.json' http://127.0.0.1:8910/v1/completions -o answer.sse
python scripts/hkv_requests.py 32K --stream answer.sse
```

各次测试请使用不同的文件名。评分器要求完整的 TensorFold v1 token 流。`first_lines` 统计首四行或首八行内的准确键值，`ordered` 检查顺序，`anywhere` 也计入稍后出现的完整正确行。只有生成正文时可用 `--score answer.txt`。要复核 32K 单步对照，请将服务切换至 Graph，生成请求时加 `--plain`，再对比全部 512 个 ID 的 `token_sha256`。另行记录服务端计时和系统内存采样。仅比较事实数量无法验证投机等价性。

## 离线验证

完成原生程序构建后，在同一 x64 开发者终端准备 Python 3 和 NumPy（实测 Python 3.13、NumPy 2.2.6）。以下命令编译设备测试产物，运行 CPU 检查并读取嵌入代码。不会启动服务或 GPU 测试程序。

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

主机测试覆盖选择、提交与回滚、IOCP 和布局边界。对拍部分包含 C++/NumPy 与 BF16 CPU 模拟。镜像检查核对设备代码和入口符号。驱动行为与实际生成结果仍须通过硬件验证。

## 署名与许可范围

本分支基于 [Ash Hart 的 TensorFold](https://github.com/ashhart/TensorFold/tree/c05d9ff3b879b94d2c7c0d35967b5b1536eeb7e0)（Apache-2.0，保留较早版本的 MIT 声明）。R9700 基线采用 [Jay Leaton 的 18 个 HIP 补丁](https://github.com/jayleaton/qwen4-35b-a3b-tensorfold/tree/09ad58c8ed8d79bdac98261b3f67f19c7f8245de/r9700/patches/hip)（`09ad58c8`），补丁沿用 TensorFold 的许可条款。其配方工具与文档另按 MIT 许可。块格式和分层召回策略参考 [Ash Hart 的 HorizonKV](https://github.com/ashhart/HKV/tree/2cef2c7a1019070f5b498ab75566572eb8b85f57)（`2cef2c7a`，MIT）。各组件署名及适用条款见 [LICENSE](../LICENSE)、[NOTICE](../NOTICE) 与[第三方声明](../THIRD_PARTY_NOTICES.md)。
