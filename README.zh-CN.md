# LongCatNative (`lcatrt`)

<p align="center">
  <a href="README.md">English</a> | <strong>简体中文</strong>
</p>

<p align="center">
  <a href="https://www.nuget.org/packages/LongCatNetRuntime"><img src="https://img.shields.io/nuget/v/LongCatNetRuntime?label=NuGet&logo=nuget" alt="NuGet Version" /></a>
  <a href="https://github.com/dongfangzhizhu/LongCatNative/actions/workflows/publish-nuget.yml"><img src="https://github.com/dongfangzhizhu/LongCatNative/actions/workflows/publish-nuget.yml/badge.svg" alt="Publish NuGet" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0" /></a>
</p>

**LongCatNative** 是 **不依赖 Python / PyTorch** 的原生 C11/CUDA 推理引擎、**.NET 8 P/Invoke SDK（`LongCatNetRuntime`）** 以及 **ASP.NET Core WebUI**，与 [`ComfyUI_LongCat-Video-Avatar`](https://github.com/meituan-longcat/LongCat-Video)（LongCat 1.6 Avatar + RealESRGAN x2 + MuseTalk 1.5）实现完整功能对齐与极限性能优化。

```text
浏览器 ──HTTP──▶ ASP.NET Core WebUI ──P/Invoke──▶ lcatrt.dll / liblcatrt.so ──▶ CUDA (SM89) / FFmpeg (NVENC)
                (中英文自动适配)      (JSON ABI)   (C11 + CUDA, 零 Python/PyTorch)
```

---

## 核心特性

- **零 Python / 零 PyTorch 运行时**：单一原生动态库（`lcatrt.dll` / `liblcatrt.so`），提供稳定的版本化 C ABI（`LCATRT_ABI_VERSION = 1`）。
- **与 `ComfyUI_LongCat-Video-Avatar` 完整功能对齐**：
  - **四种生成模式**：
    1. `premium` — LongCat 1.6 顶配画质（8 步 Dense、`Shift=7`、`SplitSigmas(4)`、高 4 步 DMD → 低 4 步 OPSD LoRA）
    2. `sol` — LongCat 1.6 均衡加速（8 步 + 分块稀疏 `sol_attn`）
    3. `lowres_sr` — 低分极速 + 2× RealESRGAN RRDBNet 超分（全模式均支持 `enable_sr_after`）
    4. `schema_a` — 极速口播（可复用 LongCat 短动作底片 + MuseTalk 1.5 UNet & SD-VAE）
  - **多段续帧（`previous_frames` + `reference_latent`）**：续接段真实使用 Wan2.1 VAE 编码上一段末帧作 `cond_latents`，首图经 `ref` 通道传入，确保长视频动作连贯与身份一致。
  - **1–3 人对话模式**：支持超 30 秒多窗口 Whisper large-v3、MultiTalk 音频注入、1–3 人掩码（`[s1, s2, bg, s3]`，缺省 SAM3 掩码自动回退几何区域）、GPU 原生 `speaker_attn_map` 与 `ref_mask_frame_range`，以及 `concat` 串联对话 / `amix` 并行混音。
  - **全栈原生推理引擎**：UMT5-XXL（`cosine = 0.999999989`）、Whisper large-v3、LongCat 48 层 INT8 ConvRot DiT + BF16 LoRA、Wan2.1 3D VAE 编解码器、RealESRGAN x2、MuseTalk 1.5 UNet 与 SD-VAE。
- **极限性能优化（`v0.1.0` — 冷热全面反超 ComfyUI，Windows + Linux 全栈对齐）**：
  - **端到端冷热双反超 ComfyUI（RTX 4090 24 GB，480×832，5 秒 / 2 段 × 93 帧，SOL 8 步）**：轮询墙钟 **`113.28 s` 冷态 / `98.85 s` 热态**（引擎实耗 **`111.82 s` / `97.39 s`**），全面反超 ComfyUI（`116.30 s` / `103.75 s`）—— 相比 `m11f` 基线提速 **3.38×（冷）/ 4.56×（热）**，相比初版提速 **31×–36×**，峰值显存仅 **`21.42 GB`**，画质 **`PSNR = 39.97 dB / SSIM = 0.9683`**。
  - **SM89 v2 INT8 MMA + 融合 BF16 LoRA-Up Epilogue（`lcat_i8mm_kernel`）**：XOR 无 Bank 冲突 Swizzle、`ldmatrix.m8n8.x4`、3 阶段 48 KB `cp.async` 流水、8 行 L2 CTA Swizzle 以及融合 BF16 LoRA-Up 尾声 —— 实测 **494–509 TOPS**（达到 cuBLAS INT8 的 **2.7×–3.0×**），单作业消除 7,680 次 `lora_up` GEMM 与 ~5–7 TB HBM 读写，配合 1.07 GB 连续 LoRA GPU Slab 批量加载。
  - **SM89 SageAttention2 + 头连续分块稀疏 `sol_attn`**：Smooth-K 分块 INT8 QK（`mma.m16n8k32.s8`，660 TOPS）+ 两级 FP16/FP32 PV（330 TFLOPS）+ 共享内存紧凑 SOL 索引 —— 实测 **257 TFLOPS**（稠密 `146.7 → 82.9 ms`，SOL `~50 → 23.4 ms`）。
  - **Step 0 延迟异步常驻 + 双流 Pinned 预取（Win32 & POSIX `pthread`）**：`43/48` 层 INT8 权重在 Step 0 边算边 DMA 异步填充（`setup 6.38 s → 0.61 s`），剩余流送层通过后台线程 + `g_copy_stream` 与计算 **100% 重叠（`0.0 ms` 等待）**，Windows 与 Linux 行为一致，内置共享 GPU 显存安全余量保护。
  - **全链原生 BF16 激活与算子深度融合**：激活显存池峰值从 **`8.86 GB → 2.41–3.06 GB`**，融合 `RMSNorm + 3D RoPE`（`2.64×`）、单遍融合 `LayerNorm + AdaLN + 256-pt WHT + INT8 量化`、段级 Text Cross-Attn KV 缓存（`2.0×`）以及 `cond_cache` 命中跳过 `x_cond` 冗余 FFN 计算。
  - **cuDNN 9 NDHWC FP16 Wan2.1 3D VAE + 跨段句柄缓存**：运行时动态加载 cuDNN 9（Windows `LoadLibraryA` / Linux `dlopen`），93 帧解码 **`45.1 s → 4.0 s/段`**（反超 ComfyUI 23%+）；跨段/跨作业复用已加载解码器（第 2 段与热态零重载），FP16 转换后立即释放 F32 权重再省 `410 MB` 显存。
  - **全链路编码器、超分与封装提速**：零拷贝 `mmap` **Whisper large-v3**（`4.80 s → 1.13 s`，`4.25×`，SM80+ `fa2_f16_d64`）、**UMT5-XXL**（`6.61 s → 1.91 s`，`3.46×`）、全 GPU 常驻 **RealESRGAN x2**（`321.7 ms`，`cos = 1.000000000`）、**MuseTalk 1.5** 及 **NVENC 流式 RGB24 MP4 编码**。
- **中英文双语 WebUI**：默认英文，若系统/浏览器语言为中文则自动切换为简体中文，右上角支持一键切换 `EN / 中文`。

---

## 性能实测数据（`v0.1.0`，RTX 4090 24 GB / SM89）

### 端到端对比（480×832，5 秒音频，2 段 × 93 帧，SOL 8 步 + Bypass LoRA）

| 指标 / 阶段 | LongCatNative 原基线 (`m11f`) | **LongCatNative `v0.1.0`（冷 / 热）** | ComfyUI 参考（冷 / 热） | 相对原基线 / ComfyUI |
|---|---|---|---|---|
| **端到端轮询墙钟** | `383.44 s` / `451.17 s` | **`113.28 s` / `98.85 s`** | `116.30 s` / `103.75 s` | **3.38× / 4.56×** · **冷态快 3.02 s，热态快 4.90 s（破百秒！）** |
| **端到端引擎实耗 (`elapsed_ms`)** | `~381 s` / `~449 s` | **`111.82 s` / `97.39 s`** | `116.30 s` / `103.75 s` | **冷态快 4.48 s，热态快 6.36 s** |
| **DiT 采样（16 次 × 48 层）** | `292 s` | **`89.0 s` / `83.1 s`**（SOL `4.40 s/步`） | `98.33 s` / `90.73 s` | **3.51×** · **冷态快 9.3 s，热态快 7.6 s** |
| **Wan2.1 VAE 解码（2 段 × 93 帧）** | `44–90 s` | **`8.0 s`**（`4.0 s/段`，缓存命中 `0 s` 加载） | `11.21 s` / `10.34 s` | **5.5–11×** · **反超 ComfyUI 23%+** |
| **峰值显存 / 权重常驻** | `23.7 GB`（20/48，rep2 换页） | **`21.42 GB`**（43/48 延迟常驻 + 5 零等待流送） | `~22.0 GB` | **PASS**（`≤ 24 GB`，热态零退化） |
| **画质一致性（Windows）** | 原生基线（125 帧） | **`PSNR = 39.97 dB / SSIM = 0.9683`** | — | **PASS**（`≥ 35 dB`） |
| **Linux CUDA 13.0 全栈验证** | 存在 OOM/`popen`/无 cuDNN/无预取 | **48 层 2 段 E2E + `.NET Smoke` 全 PASS**（POSIX 预取 `0.0 ms`，缓存 `vae_load 0.1 s`） | — | **vs 基线 `PSNR 39.46 dB`** · **vs Windows `41.37 dB`** |

### 核心算子与模块实测

| 模块 / 基准 | 优化前 / 参考路径 | 优化后（`v0.1.0`） | 加速比 / 精度 | 回退环境变量 |
|---|---|---|---|---|
| INT8 W8A8 Linear + 融合 LoRA (`lcat_i8mm`) | cuBLAS INT8 (`170–182 TOPS`) | **`494–509 TOPS`**（SM89 v2 + 融合尾声） | **2.7–3.0×** cuBLAS，与参考 0 偏差 | `LCAT_DIT_I8=0` |
| 稠密 / SOL 注意力 (`35,880 × 37,440`) | `146.7 ms` / `~50 ms`（BF16 FA2） | **`82.9 ms` / `23.4 ms`**（SM89 Sage2） | **1.77× / 2.1×**（`257 TFLOPS`），`cos=0.9999998` | `LCAT_ATTN_SAGE=0` |
| Wan2.1 3D VAE 解码（93 帧） | `45.1 s`（F32 逐卷积） | **`4.0 s/段`**（cuDNN 9 NDHWC FP16 + 缓存） | **5.7×–11×**，`cos = 0.999999906` | `LCAT_VAE_NOCACHE=1` |
| Whisper large-v3 音频编码 | `4.80 s` | **`1.13 s`**（`fa2_f16_d64` + `mmap` + FP16） | **4.25×**（Attn 47×），`cos = 0.9999995` | `LCAT_ATTN_FLASH=0` |
| UMT5-XXL 文本编码（冷态） | `6.61 s` | **`1.91 s`**（`mmap` + 查表 + BF16 TC） | **3.46×**，`cos = 0.9999806` | `LCAT_UMT5_F32=1` |
| 双流异步权重预取 | `22–26 ms/层` 阻塞 H2D | **`0.0 ms/层`**（Win32 / POSIX `pthread`） | **100% 重叠**，输出比特级一致 | `LCAT_DIT_PREFETCH=0` |
| RealESRGAN x2 (`lcat_l2_test`, 含加载) | `445.4 ms`（逐层 PCIe） | **`321.7 ms`**（全 GPU 常驻） | **1.38×**，`cos = 1.000000000` | `LCAT_SR_LEGACY=1` |
| 视频封装编码 (`src/lcat_media.c`) | `libx264` CPU | 自动 `h264_nvenc` 流式编码 | 零超大 F32 帧缓冲 | `LCAT_FFMPEG_CPU=1` |

完整性能分析与逐轮迭代记录见 [docs/PERF_GAP_DEEP_ANALYSIS.md](docs/PERF_GAP_DEEP_ANALYSIS.md)，功能对齐审计见 [docs/PARITY.md](docs/PARITY.md)，可复用的 Python→原生 C/CUDA 迁移与优化手册见 [docs/PYTHON_TO_NATIVE_CUDA_PLAYBOOK.md](docs/PYTHON_TO_NATIVE_CUDA_PLAYBOOK.md)。

---

## 快速开始

### 1. 通过 NuGet 安装 .NET SDK

```bash
dotnet add package LongCatNetRuntime
```

```csharp
using LongCatNetRuntime;

using var runtime = LcatRuntime.Create(new LcatRuntimeOptions
{
    ModelDir = "C:/AI_Models/LongCat",
    WorkDir = "./work"
});

Console.WriteLine(runtime.DeviceInfoJson);
Console.WriteLine(runtime.ModelInfoJson);

var progress = new Progress<LcatProgress>(p =>
    Console.WriteLine($"[{p.Phase}] {p.Completed}/{p.Total}"));

var result = await runtime.GenerateAsync(new LcatGenerateRequest
{
    Mode = "sol",
    ImagePath = "portrait.png",
    AudioPath = "speech.wav",
    Width = 480,
    Height = 832,
    Seed = 42,
    UseBypassLora = true,
    DryRun = false
}, progress);

Console.WriteLine($"输出文件: {result.Output}");
```

> **原生库查找顺序**：`LCATRT_NATIVE_DIR` → 程序目录 → `runtimes/<rid>/native/` → 上级目录 `dist/<rid>/` → 当前工作目录 → 系统加载器。
> NuGet 包默认内置跨平台 CPU-fallback 原生库（`win-x64`、`linux-x64`）。如需完整 GPU 加速推理，请按下方步骤编译 CUDA 原生库，并将 `LCATRT_NATIVE_DIR` 指向 `dist/win-x64-cuda`（或将 `lcatrt.dll` / `liblcatrt.so` 置于程序目录）。

### 2. 从源码构建并启动 WebUI

#### Windows（推荐 CUDA 构建）

需要 Visual Studio 2022（MSVC + Windows SDK）、CUDA Toolkit（12.x / 13.x）、CMake、Ninja、.NET 8 SDK 以及 `PATH` 中的 FFmpeg。

```bat
:: 完整构建 CUDA 原生引擎（产物输出至 dist\win-x64-cuda\lcatrt.dll）
scripts\build-native-cuda.cmd

:: 开发阶段增量编译 CUDA 目标
scripts\build-native-cuda-inc.cmd all

:: 启动 ASP.NET Core WebUI（默认 http://127.0.0.1:7868/）
scripts\run-webui.cmd
```

若仅需 CPU-fallback 构建（无需 CUDA Toolkit）：

```bat
scripts\build.cmd
scripts\run-webui.cmd
```

#### Linux / WSL（CUDA 12.x / 13.x 或纯 CPU）

需要 GCC/Clang、CMake、Ninja、.NET 8 SDK、FFmpeg；启用 GPU 加速需安装 CUDA Toolkit 及与 CUDA 主版本匹配的 cuDNN 9（将 `libcudnn.so.9` 与 `libcudnn_cnn.so.9` 加入 `LD_LIBRARY_PATH`）。

```bash
bash scripts/build.sh
bash scripts/run-webui.sh
```

WebUI 默认监听 `http://127.0.0.1:7868/`。支持命令行参数：`--port`、`--host`、`--model-dir`、`--musetalk-dir`、`--work-dir`、`--ffmpeg`、`--verbose`。

---

## 模型权重目录结构

默认按 `LCATRT_MODEL_DIR`、`--model-dir` 或 `C:/AI_Models/LongCat` 自动发现权重：

```text
<model_dir>/
├── diffusion_models/longcat-avatar-1.6_int8_convrot.safetensors   (~15.9 GB)
├── text_encoders/umt5_xxl_int8_convrot.safetensors                 (~5.3 GB)
├── audio_encoders/whisper_large_v3_encoder_fp16.safetensors        (~1.2 GB)
├── loras/longcat-avatar-1.6_dmd_lora_rank128_bf16.safetensors      (~1.2 GB)
├── loras/longcat-avatar-1.6_opsd_lora_rank128_bf16.safetensors     (~1.2 GB)
├── vae/wan_2.1_vae.safetensors                                     (~243 MB)
└── upscale_models/RealESRGAN_x2plus.pth                            (可选，2× 超分)
```

MuseTalk 1.5 模型权重（`unet`、`sd-vae`）通过 `--musetalk-dir` 或 `LCATRT_MUSETALK_DIR` 指定。本仓库不包含模型权重文件，请遵循各上游模型许可。

---

## C ABI 用法

```c
#include "lcatrt.h"

lcatrt_handle *h = NULL;
char err[512] = {0};
lcatrt_create("{\"work_dir\":\"./work\"}", &h, err, sizeof(err));

char *dev = lcatrt_device_info(h);
char *mdl = lcatrt_model_info(h);

lcatrt_callbacks cb = { on_progress, NULL, NULL };
char *out = NULL;
lcatrt_generate(h, "{\"mode\":\"sol\",\"image_path\":\"ref.png\",\"audio_path\":\"speech.wav\"}", &cb, &out);

lcatrt_free_string(out);
lcatrt_free_string(mdl);
lcatrt_free_string(dev);
lcatrt_destroy(h);
```

---

## WebUI JSON API

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/api/health`、`/api/config`、`/api/status` | 健康检查、构建/CUDA 能力、GPU 设备与权重清单 |
| `POST` | `/api/generate` | 提交生成任务（返回 `202 Accepted` 与 `JobView`） |
| `GET` | `/api/jobs`、`/api/jobs/{id}` | 任务列表与实时进度、阶段、日志 |
| `POST` | `/api/jobs/{id}/cancel` | 协作式取消排队或运行中的任务 |
| `GET` | `/api/history` | 最近 60 条历史记录 |
| `POST` | `/api/upload` | 上传参考图、音频、掩码、底片视频或 `face_cache.bin`（≤512 MB） |
| `POST` | `/api/media/probe` | FFprobe 媒体信息探测 |
| `POST` | `/api/tensor/info` | 检查 safetensors 头并验证 ConvRot 张量加载 |
| `POST` | `/api/text/encode`、`/api/text/selftest` | 原生 UMT5-XXL 文本编码与数值对齐自检 |

---

## 目录结构

| 路径 | 说明 |
|---|---|
| `include/lcatrt.h` | 稳定 C11 ABI（`LCATRT_ABI_VERSION = 1`） |
| `src/` | 运行时入口、模型发现、设备探测、FFmpeg 媒体管线 |
| `native/engine/` | CUDA 算子（SM89 FA2 / Sol-Attn）、DiT、UMT5、Whisper、Wan2.1 VAE、RealESRGAN、MuseTalk |
| `native/tests/` | 34+ 项原生对齐、单元测试、性能基准与真实 MP4 回归测试 |
| `dotnet/src/LongCatNetRuntime/` | `.NET 8` P/Invoke SDK 与 NuGet 打包配置 |
| `dotnet/src/LongCatNetRuntime.WebUI/` | ASP.NET Core WebUI（支持中英文自动切换） |
| `scripts/` | Windows（`cmd`）与 Linux（`sh`）构建、测试与启动脚本 |
| `docs/` | 性能深度分析（[PERF_GAP_DEEP_ANALYSIS.md](docs/PERF_GAP_DEEP_ANALYSIS.md)）、Python→原生迁移复用手册（[PYTHON_TO_NATIVE_CUDA_PLAYBOOK.md](docs/PYTHON_TO_NATIVE_CUDA_PLAYBOOK.md)）、对齐审计（[PARITY.md](docs/PARITY.md)）、[ROADMAP.md](docs/ROADMAP.md)、[MANUAL_TEST.md](docs/MANUAL_TEST.md)、[RELEASE_NOTES.md](docs/RELEASE_NOTES.md) |
| `.github/workflows/publish-nuget.yml` | 跨平台原生编译 + NuGet Trusted Publishing（OIDC）自动发布工作流 |

---

## NuGet 自动发布（Trusted Publishing / OIDC）

`LongCatNetRuntime` 通过 GitHub Actions **Trusted Publishing**（`.github/workflows/publish-nuget.yml`，使用 `NuGet/login@v1`）免密发布至 NuGet.org，无需在仓库中存放长期 API Key。

1. 登录 [nuget.org](https://www.nuget.org) → **Trusted Publishing**，添加策略：
   - **Repository Owner**：`dongfangzhizhu`
   - **Repository Name**：`LongCatNative`
   - **Workflow File Name**：`publish-nuget.yml`
2. （可选）若你的 NuGet.org 用户名不是 `dongfangzhizhu`，请在 GitHub 仓库 `Settings → Secrets and variables → Actions → Variables` 中新增变量 `NUGET_USER`。
3. 推送版本标签（`git tag v0.1.0 && git push origin v0.1.0`）、发布 GitHub Release，或手动触发 `workflow_dispatch` 即可自动构建并发布。

---

## 许可与致谢

- 本项目源码：**Apache-2.0**（[LICENSE](LICENSE)）
- 第三方声明：[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)（`cJSON` MIT、ConvRot Hadamard 反量化算法）
- 功能对齐参考：`ComfyUI_LongCat-Video-Avatar`
- 模型权重不包含在仓库中，请遵循各上游许可协议。
