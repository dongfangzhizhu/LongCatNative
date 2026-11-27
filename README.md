# LongCatNative (`lcatrt`)

参照 [`h3-dotnet-runtime`](../h3-dotnet-runtime) 的架构，把 `ComfyUI_LongCat-Video-Avatar`
重新实现为 **不依赖 Python 的原生 C 动态库 + .NET P/Invoke 封装 + ASP.NET Core WebUI**。

```
浏览器 ──HTTP──▶ ASP.NET Core WebUI ──P/Invoke──▶ lcatrt.dll / liblcatrt.so ──▶ CUDA / FFmpeg
              (四模式表单/作业队列)   (JSON ABI)   (C11, 无 Python/PyTorch/Gradio)
```

## 交付状态（务必先读）

本项目是 **Python-free 的原生运行时**：C/CUDA 推理引擎 + .NET P/Invoke 封装 +
ASP.NET Core WebUI。四种模式的 `Generate(dry_run=false)` 都能产出真实 H.264/AAC MP4；
平台编译仍覆盖 MSVC/MinGW 与 Linux，但真实推理依赖 CUDA kernel。

| 层 | 状态 |
|---|---|
| C ABI (`include/lcatrt.h`) | ✅ 完成，稳定 JSON 契约（v1，新增字段均为 additive） |
| 跨平台构建（Win MSVC/MinGW + Linux gcc） | ✅ 双平台实测编译 + smoke 通过 |
| 生命周期 / 设备发现（nvidia-smi） | ✅ 真实可用（实测识别 RTX 4090 24GB） |
| safetensors 头部解析 / 权重清单 / mmap | ✅ 真实可用（实测列出 15.97GB 主模型等 9 项） |
| FFmpeg 探测 / 音频裁剪 / H.264+AAC 封装 | ✅ 真实可用 |
| 四模式阶段编排 + 进度回调 + 取消 | ✅ 真实可用 |
| .NET P/Invoke 封装（SafeHandle/async） | ✅ 完成，smoke 通过 |
| WebUI（对齐 Gradio 四模式六分辨率） | ✅ 完成，默认真实出片（D7） |
| M1 基础算子层 + M1.5 CUDA 算子层 | ✅ 完成（GPU↔CPU 数值对齐） |
| M2a UMT5 SentencePiece tokenizer | ✅ 完成（token ID 与 sentencepiece 0.2.0 一致） |
| DiT 48 层 / Whisper large-v3 / Wan2.1 VAE / 采样器 | ✅ 完成，已接入端到端出片 |
| MuseTalk 1.5 UNet / SD-VAE / RealESRGAN x2 | ✅ 完成，模式 3/4 真实出片 |
| 24GB 显存调度（DiT 常驻 + VAE 用完即释） | ✅ 完成（K6） |

> 开发路线与 h3 算子复用审计见 [`docs/ROADMAP.md`](docs/ROADMAP.md)；
> M1 之前需移植的完整算子清单见 [`docs/ENGINE_TODO.md`](docs/ENGINE_TODO.md)；
> 发布说明与验收清单见 [`docs/RELEASE_NOTES.md`](docs/RELEASE_NOTES.md)；
> **人工测试怎么跑、该看到什么见 [`docs/MANUAL_TEST.md`](docs/MANUAL_TEST.md)**。

**已知边界**：UMT5 完整 24 层对 ComfyUI 的全局 cosine 已收敛至 0.999999989
（24 层逐层 1.000000000；G6c 修 F16 subnormal 解码、G6d 修逐层 relative
attention bias）；CPU-only 构建可通过大部分算子与边界测试，但 Whisper 编码
依赖 CUDA kernel，模式 4 与音频相关链路只在 CUDA 构建上运行；模式 4 所需的 68 点、
BiSeNet jaw mask、底片 latent 以及模式 3 双人 SAM3 文本掩码属于外部预处理边界，
native 侧只消费版本化缓存。所有边界都会在结果 JSON 中如实声明，不伪造对齐或出片。

## 目录

| 路径 | 内容 |
|---|---|
| `include/lcatrt.h` | 稳定 C ABI：JSON 进/出、进度回调、取消、媒体工具 |
| `src/` | ABI 实现、模型发现、设备查询、FFmpeg 工具、流水线规划 |
| `native/engine/lcat_engine.h` | **算子契约**：DiT/编码器/VAE/超分/基础 kernel 的函数表 |
| `native/engine/lcat_engine.c` | 算子 TODO 清单（诚实标注） |
| `native/third_party/cJSON` | MIT 许可 JSON 库 |
| `dotnet/src/LongCatNetRuntime` | P/Invoke 封装 + NuGet 包 |
| `dotnet/src/LongCatNetRuntime.WebUI` | ASP.NET Core WebUI + 原生 JS 前端 |
| `scripts/` | Windows / Linux 构建与启动脚本 |
| `dist/win-x64`, `dist/linux-x64` | 平台原生产物 |

## 快速开始

### Windows

```bat
scripts\build.cmd
scripts\run-webui.cmd
```

带 CUDA kernel 的 Windows 构建（MSVC + nvcc，输出到 `dist/win-x64-cuda`）：

```bat
scripts\build-native-cuda.cmd
```

该脚本会显式组装 MSVC/SDK 环境并运行 GPU↔CPU 对齐测试；若安全策略拦截
`reg.exe`，需在安全中心放行后重试，或手工运行同一脚本。

四模式真实出片回归（需先完成 CUDA 构建，并准备仓库外的 MuseTalk face cache）：

```bat
scripts\test-all-modes.cmd
```

该测试在单个进程内以 `dry_run=false` 跑完模式 1/2/3/4，并逐模式用 ffprobe
校验 codec、分辨率、帧数与时长；可用 `LCAT_M3_FACE_DIR` 指向 face cache 目录，
`LCAT_M3_ONLY=4` 只跑指定模式。

### Linux / WSL

```bash
bash scripts/build.sh
bash scripts/run-webui.sh
```

WebUI 默认 `http://127.0.0.1:7868/`。命令行参数：`--port`、`--host`、`--model-dir`、
`--musetalk-dir`、`--work-dir`、`--ffmpeg`。

### 权重发现

默认查找 `C:/AI_Models/LongCat`，缺失时回退到
`D:/AI/convert/digitalhuman/ComfyUI_LongCat-Video-Avatar/ComfyUI/models`。
可用 `--model-dir` 或环境变量 `LCATRT_MODEL_DIR` 覆盖。必需组件：

```
diffusion_models/longcat-avatar-1.6_int8_convrot.safetensors   15.9 GB
text_encoders/umt5_xxl_int8_convrot.safetensors                 5.3 GB
audio_encoders/whisper_large_v3_encoder_fp16.safetensors         1.2 GB
loras/longcat-avatar-1.6_{dmd,opsd}_lora_rank128_bf16           各 1.2 GB
vae/wan_2.1_vae.safetensors                                      243 MB
```

运行时会逐项打印解析路径与大小。MuseTalk 与 RealESRGAN 模型用各自目录。

## WebUI（对齐现有 Gradio）

四模式（与 `webui_fast.py` 一一对应）：

1. 模式 1：LongCat 1.6 顶配画质（8 步 Dense）
2. 模式 2：LongCat 1.6 均衡加速（8 步 + sol_attn）
3. 模式 3：低分极速 + 2× 超分（自动降 384×672 / 672×384）
4. 模式 4：极速口播（LongCat 短底片 + MuseTalk 1.5）

六分辨率、种子、Bypass LoRA、2× 超分、方案 A 底片复用/时长、双人双音频、
日志区全部对齐。同时具备 h3 风格的作业队列、进度/ETA、取消、历史、上传 API。

### JSON API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health`、`/api/config`、`/api/status` | 健康/配置/设备+模型+流水线 |
| POST | `/api/generate` | 入队，返回 `JobView`（202） |
| GET | `/api/jobs`、`/api/jobs/{id}` | 作业列表/详情（进度、日志、阶段） |
| POST | `/api/jobs/{id}/cancel` | 取消 |
| GET | `/api/history` | 历史（最多 60 条） |
| POST | `/api/upload` | 上传参考图/音频/底片（≤512MB） |
| POST | `/api/media/probe` | ffprobe 媒体信息 |
| POST | `/api/tensor/info` | 检查 safetensors 并验证张量可加载（M1 ConvRot 诊断） |
| POST | `/api/text/encode` | 原生 UMT5-XXL 文本编码（`{"text":...,"maxLen":512}`，返回形状/统计） |
| GET | `/api/config` 的 `kernel_selftest` / `cuda_info` | 原生算子自检与 CUDA 编译/设备状态 |

## C ABI 用法

```c
lcatrt_handle *h = NULL;
lcatrt_create("{\"work_dir\":\"./work\"}", &h, err, sizeof(err));
char *dev = lcatrt_device_info(h);   // 真实 GPU 信息
char *mdl = lcatrt_model_info(h);    // 权重清单
char *plan = lcatrt_pipeline_info(h);// 四模式阶段计划
lcatrt_callbacks cb = {on_progress, NULL, NULL};
char *out = NULL;
lcatrt_generate(h, "{\"mode\":\"sol\",\"dry_run\":true}", &cb, &out);
lcatrt_free_string(out); lcatrt_free_string(plan);
lcatrt_destroy(h);
```

## .NET 用法

```csharp
using var rt = LcatRuntime.Create(new LcatRuntimeOptions { WorkDir = "./work" });
Console.WriteLine(rt.DeviceInfoJson);
var progress = new Progress<LcatProgress>(p => Console.WriteLine($"{p.Phase} {p.Completed}/{p.Total}"));
var result = await rt.GenerateAsync(new LcatGenerateRequest
{
    Mode = "schema_a", Width = 480, Height = 832,
    AudioPath = "speech.wav", DryRun = true
}, progress);
Console.WriteLine(result.RawJson);   // 含 stages / todo

// M2：CUDA 构建上可用原生 UMT5 编码器（CPU fallback 返回 UNSUPPORTED）
float[] cond = rt.EncodeText(
    "C:/AI_Models/LongCat/text_encoders/umt5_xxl_int8_convrot.safetensors",
    "a smiling woman in a red dress", maxLen: 512);   // [512,4096]
```

原生库查找顺序：`LCATRT_NATIVE_DIR` → 程序目录 → `runtimes/<rid>/native/` →
上级 `dist/<rid>/` → CWD → 系统加载器。

## 验证记录

- Windows（MinGW-w64 + Ninja）：`lcatrt.dll` / smoke `ALL PASS`
- Linux（WSL Debian + gcc）：`liblcatrt.so` / smoke `ALL PASS`
- Windows CUDA 构建（MSVC + nvcc 13.3，SM89）：`lcatrt.dll` / smoke `ALL PASS`；
  `lcat_cuda_test` 全部 GPU↔CPU 对齐通过（最大误差 2.86e-06）
- CPU fallback 构建：`lcat_ops_test` ALL PASS；`lcat_cuda_test` SKIP（明确报告 CUDA 未编译）
- .NET：`dotnet build` 0 warning / 0 error；`LongCatSmoke` `DOTNET SMOKE ALL PASS`
  （含 P/Invoke 进度回调、`cuda_info`、诚实 TODO）
- WebUI：`/`、`/app.css` 200；`/api/config`、`/api/status` 正常；
  POST `/api/generate` → 作业完成 → 阶段计划/日志/历史全部正确
- M2：`lcat_tokenizer_test` ALL PASS（token ID 与 SentencePiece 参考一致）；
  `lcat_umt5_test` 真实权重 ALL PASS（设备端流式权重路径 5.17 s，
  形状/有限性/padding 检查；G8 优化细节见 `docs/RELEASE_NOTES.md`）；
  逐层与 ComfyUI 对齐详见 `docs/ROADMAP.md`（完整 24 层数值尚未收敛）
- 四模式真实出片：`scripts\test-all-modes.cmd`（CUDA 构建）逐模式校验 H.264/AAC、
  帧数/时长；独立的 `lcat_k5_test`（模式 1/2/3）与 `lcat_l5c_mp4_test`（模式 4）
  亦为 ALL PASS。完整数据与已知缺口见 `docs/RELEASE_NOTES.md`

## 许可与来源

- 本项目代码：Apache-2.0
- `native/third_party/cJSON.c/.h`：MIT（来自 h3-dotnet-runtime 的 vendored 副本）
- 架构参考：`h3-dotnet-runtime`；功能参考：`ComfyUI_LongCat-Video-Avatar`
- 模型权重不在仓库中，遵循各自上游许可
