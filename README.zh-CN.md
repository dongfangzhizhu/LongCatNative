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
- **极限性能优化（Windows 优先，兼顾 Linux）**：
  - 手写 **SM89 Tensor-Core FlashAttention-2**（`mma.sync.aligned.m16n8k16`、`ldmatrix.x4`、`cp.async`、XOR-swizzled SMEM、F32 在线 softmax）—— RTX 4090 实测 **4.19× 加速**（~155 TFLOPS，超过硬件理论峰值 90%）。
  - **SM89 Tensor-Core Block-Sparse `sol_attn`**：CTA 级一次性 pooled 项累加 + 仅对精确块跑 FA2 + 持久 GPU scratch。
  - **DiT 跨步权重池持久化与跨层显存驻留**：12–15 GB I8 权重跨 8 步常驻显存（VAE 加载前自动释放防止 24 GB OOM），激活跨 48 层常驻 GPU（消除每步 ~58 GB PCIe 往返与跨步 ~120 GB 重载）。
  - **GPU 缓存原始 BF16 Tensor-Core LoRA**：直接对 raw BF16 权重 `CUBLAS_OP_T` 融合 `beta=1.0`，零 CPU 反量化与转置。
  - **全 GPU 常驻 RealESRGAN x2**（351 层卷积一次性常驻显存、单缓冲零拷贝 RDB、与 spandrel 像素级精确一致）+ **MuseTalk UNet / SD-VAE GPU 常驻** + **NVENC 流式 RGB24 MP4 编码**。
- **中英文双语 WebUI**：默认英文，若系统/浏览器语言为中文则自动切换为简体中文，右上角支持一键切换 `EN / 中文`。

---

## 性能实测数据（RTX 4090 / Windows / SM89）

| 模块 / 基准 | 优化前 / 参考路径 | 优化后 | 加速比 / 精度 | 回退环境变量 |
|---|---|---|---|---|
| Self-Attention (`seq=8192, H=32, D=128`) | `31.0 ms` (cuBLAS tiled) | **`7.4 ms`** (SM89 FA2) | **4.19×** (~150 TFLOPS) | `LCAT_ATTN_FLASH=0` |
| Self-Attention (`seq=16384, H=32, D=128`) | `100.6 ms` | **`28.6 ms`** | **3.52×** (~155 TFLOPS) | `LCAT_DIT_ATTN=f32` |
| 分块稀疏 `sol_attn` (`lcat_l1_test`) | F32 参考路径 | SM89 TC `sol_fa2` | `cos = 0.9999985` | `LCAT_SOL_F32=1` |
| DiT 跨步权重持久化（2 层测试） | `3384.0 ms` | **`2752.5 ms`** | **1.23×**（48 层×8 步收益更大） | `LCAT_DIT_PERSIST_CACHE=0` |
| BF16 Tensor-Core LoRA (`lcat_j3_test`) | CPU F32 + H2D | GPU raw BF16 TC | `max ≤ 1.08e-5` | `LCAT_LORA_F32=1` |
| Wan2.1 VAE 解码 (`lcat_k3_test`) | 逐卷积分配 F32 | 持久 scratch + TF32 | `cos = 0.999999991` | `LCAT_VAE_F32=1` |
| RealESRGAN x2 (`lcat_l2_test`, 含加载) | `445.4 ms` (逐层 PCIe) | **`321.7 ms`** (全 GPU 常驻) | **1.38×**, `cos = 1.000000000` | `LCAT_SR_LEGACY=1` |
| 视频封装编码 (`src/lcat_media.c`) | `libx264` CPU | 自动 `h264_nvenc` 流式编码 | 零超大 F32 帧缓冲 | `LCAT_FFMPEG_CPU=1` |

完整功能对齐审计与验证记录见 [docs/PARITY.md](docs/PARITY.md)。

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

#### Linux / WSL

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
| `docs/` | 对齐审计（[PARITY.md](docs/PARITY.md)）、[ROADMAP.md](docs/ROADMAP.md)、[MANUAL_TEST.md](docs/MANUAL_TEST.md)、[RELEASE_NOTES.md](docs/RELEASE_NOTES.md) |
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
