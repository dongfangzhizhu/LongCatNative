# LongCatNative (`lcatrt`)

<p align="center">
  <strong>English</strong> | <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="https://www.nuget.org/packages/LongCatNetRuntime"><img src="https://img.shields.io/nuget/v/LongCatNetRuntime?label=NuGet&logo=nuget" alt="NuGet Version" /></a>
  <a href="https://github.com/dongfangzhizhu/LongCatNative/actions/workflows/publish-nuget.yml"><img src="https://github.com/dongfangzhizhu/LongCatNative/actions/workflows/publish-nuget.yml/badge.svg" alt="Publish NuGet" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0" /></a>
</p>

**LongCatNative** is a **Python-free** native C11/CUDA inference engine, **.NET 8 P/Invoke SDK (`LongCatNetRuntime`)**, and **ASP.NET Core WebUI** implementing full functional parity with [`ComfyUI_LongCat-Video-Avatar`](https://github.com/meituan-longcat/LongCat-Video) (LongCat 1.6 Avatar + RealESRGAN x2 + MuseTalk 1.5).

```text
Browser ──HTTP──▶ ASP.NET Core WebUI ──P/Invoke──▶ lcatrt.dll / liblcatrt.so ──▶ CUDA (SM89) / FFmpeg (NVENC)
                  (EN/ZH Auto i18n)     (JSON ABI)   (C11 + CUDA, Zero Python/PyTorch)
```

---

## Highlights

- **Zero Python / Zero PyTorch Runtime**: Single native shared library (`lcatrt.dll` / `liblcatrt.so`) with a stable versioned C ABI (`LCATRT_ABI_VERSION = 1`).
- **Full Functional Parity with `ComfyUI_LongCat-Video-Avatar`**:
  - **4 Generation Modes**:
    1. `premium` — LongCat 1.6 Premium Quality (8-step Dense, `Shift=7`, `SplitSigmas(4)`, DMD high-4 → OPSD low-4 LoRA)
    2. `sol` — LongCat 1.6 Balanced Acceleration (8-step + block-sparse `sol_attn`)
    3. `lowres_sr` — Fast Low-Res + 2× RealESRGAN RRDBNet Super-Resolution (`enable_sr_after` supported across all modes)
    4. `schema_a` — Ultra-Fast Lip-Sync (reusable LongCat motion base clip + MuseTalk 1.5 UNet & SD-VAE)
  - **Multi-Segment Continuation**: True `previous_frames` + `reference_latent` continuation (re-encodes trailing frames via Wan2.1 VAE encoder as `cond_latents`, passes reference portrait via `ref` channel).
  - **1–3 Speaker Dialogue**: Multi-window Whisper large-v3 (>30 s), MultiTalk audio injection, 1–3 speaker masks (`[s1, s2, bg, s3]`, automatic fallback spatial regions when SAM3 masks are omitted), GPU `speaker_attn_map` & `ref_mask_frame_range`, and `concat` / `amix` soundtrack merging.
  - **Full Native Model Stack**: UMT5-XXL (`cosine = 0.999999989`), Whisper large-v3, LongCat 48-layer INT8 ConvRot DiT + BF16 LoRA, Wan2.1 3D VAE Encoder & Decoder, RealESRGAN x2, MuseTalk 1.5 UNet & SD-VAE.
- **Extreme Performance Engineering (Windows-First + Linux)**:
  - Hand-written **SM89 Tensor-Core FlashAttention-2** (`mma.sync.aligned.m16n8k16`, `ldmatrix.x4`, `cp.async`, XOR-swizzled SMEM, online F32 softmax) — **4.19× speedup** (~155 TFLOPS on RTX 4090, >90% of hardware peak).
  - **SM89 Tensor-Core Block-Sparse `sol_attn`** with CTA-level pooled accumulation and persistent GPU scratch.
  - **Cross-Step DiT Weight Pool Persistence** (12–15 GB resident INT8 layers across all 8 steps, auto-released before VAE load) & cross-block GPU activation residency (eliminates ~58 GB/step PCIe traffic and ~120 GB weight reloads).
  - **GPU-Cached Raw BF16 Tensor-Core LoRA** (`CUBLAS_OP_T` fused `beta=1.0`, zero CPU dequant/transpose).
  - **Full GPU-Resident RealESRGAN x2** (all 351 conv layers resident in VRAM, single zero-copy RDB buffer, exact F32 match with spandrel) & **GPU-Resident MuseTalk UNet / SD-VAE** + **NVENC streaming RGB24 MP4 encoding**.
- **Bilingual WebUI**: Defaults to **English** and automatically switches to **Simplified Chinese** when the browser/OS language is Chinese, with an instant `EN / 中文` toggle in the top bar.

---

## Performance Benchmarks (RTX 4090, Windows, SM89)

| Component / Benchmark | Reference / Legacy | Optimized | Speedup / Accuracy | Fallback Toggle |
|---|---|---|---|---|
| Self-Attention (`seq=8192, H=32, D=128`) | `31.0 ms` (cuBLAS tiled) | **`7.4 ms`** (SM89 FA2) | **4.19×** (~150 TFLOPS) | `LCAT_ATTN_FLASH=0` |
| Self-Attention (`seq=16384, H=32, D=128`) | `100.6 ms` | **`28.6 ms`** | **3.52×** (~155 TFLOPS) | `LCAT_DIT_ATTN=f32` |
| Block-Sparse `sol_attn` (`lcat_l1_test`) | F32 reference | SM89 TC `sol_fa2` | `cos = 0.9999985` | `LCAT_SOL_F32=1` |
| DiT Multi-Step Persistence (2-layer bench) | `3384.0 ms` | **`2752.5 ms`** | **1.23×** (scales hugely on 48L × 8 steps) | `LCAT_DIT_PERSIST_CACHE=0` |
| BF16 Tensor-Core LoRA (`lcat_j3_test`) | CPU F32 + H2D | GPU raw BF16 TC | `max ≤ 1.08e-5` | `LCAT_LORA_F32=1` |
| Wan2.1 VAE Decoder (`lcat_k3_test`) | Per-conv alloc F32 | Persistent scratch + TF32 | `cos = 0.999999991` | `LCAT_VAE_F32=1` |
| RealESRGAN x2 (`lcat_l2_test`, incl. load) | `445.4 ms` (per-conv PCIe) | **`321.7 ms`** (all-GPU) | **1.38×**, `cos = 1.000000000` | `LCAT_SR_LEGACY=1` |
| Video Encoding (`src/lcat_media.c`) | `libx264` CPU | Auto `h264_nvenc` streaming | Zero giant F32 frame buffers | `LCAT_FFMPEG_CPU=1` |

See [docs/PARITY.md](docs/PARITY.md) for the complete parity audit and verification numbers.

---

## Quick Start

### 1. Install the .NET SDK via NuGet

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

Console.WriteLine($"Output: {result.Output}");
```

> **Native library resolution order**: `LCATRT_NATIVE_DIR` → application directory → `runtimes/<rid>/native/` → `dist/<rid>/` in parent directories → CWD → OS loader.
> The NuGet package ships portable CPU-fallback native libraries (`win-x64`, `linux-x64`) out of the box. For full GPU inference, build the CUDA native library below and point `LCATRT_NATIVE_DIR` to `dist/win-x64-cuda` (or place `lcatrt.dll` / `liblcatrt.so` beside your executable).

### 2. Build from Source & Launch WebUI

#### Windows (CUDA — Recommended)

Requires Visual Studio 2022 (MSVC + Windows SDK), CUDA Toolkit (12.x / 13.x), CMake, Ninja, .NET 8 SDK, and FFmpeg on `PATH`.

```bat
:: Build CUDA native runtime (outputs to dist\win-x64-cuda\lcatrt.dll)
scripts\build-native-cuda.cmd

:: Incremental CUDA rebuild during development
scripts\build-native-cuda-inc.cmd all

:: Run ASP.NET Core WebUI (http://127.0.0.1:7868/)
scripts\run-webui.cmd
```

For CPU-only Windows build (no CUDA toolkit required):

```bat
scripts\build.cmd
scripts\run-webui.cmd
```

#### Linux / WSL

```bash
bash scripts/build.sh
bash scripts/run-webui.sh
```

WebUI defaults to `http://127.0.0.1:7868/`. Supported CLI options: `--port`, `--host`, `--model-dir`, `--musetalk-dir`, `--work-dir`, `--ffmpeg`, `--verbose`.

---

## Model Weights Layout

By default `lcatrt` searches `LCATRT_MODEL_DIR`, `--model-dir`, or `C:/AI_Models/LongCat`:

```text
<model_dir>/
├── diffusion_models/longcat-avatar-1.6_int8_convrot.safetensors   (~15.9 GB)
├── text_encoders/umt5_xxl_int8_convrot.safetensors                 (~5.3 GB)
├── audio_encoders/whisper_large_v3_encoder_fp16.safetensors        (~1.2 GB)
├── loras/longcat-avatar-1.6_dmd_lora_rank128_bf16.safetensors      (~1.2 GB)
├── loras/longcat-avatar-1.6_opsd_lora_rank128_bf16.safetensors     (~1.2 GB)
├── vae/wan_2.1_vae.safetensors                                     (~243 MB)
└── upscale_models/RealESRGAN_x2plus.pth                            (optional, 2× SR)
```

MuseTalk 1.5 weights (`unet`, `sd-vae`) are located via `--musetalk-dir` / `LCATRT_MUSETALK_DIR`. Model weights are **not** included in this repository and remain subject to their respective upstream licenses.

---

## C ABI Example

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

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health`, `/api/config`, `/api/status` | Health, build/CUDA capabilities, device & discovered models |
| `POST` | `/api/generate` | Enqueue generation job (returns `202 Accepted` + `JobView`) |
| `GET` | `/api/jobs`, `/api/jobs/{id}` | Job list / live progress, phase, and logs |
| `POST` | `/api/jobs/{id}/cancel` | Cooperatively cancel queued or running job |
| `GET` | `/api/history` | Recent job history (up to 60 items) |
| `POST` | `/api/upload` | Upload image, audio, mask, base video, or `face_cache.bin` (≤512 MB) |
| `POST` | `/api/media/probe` | FFprobe media metadata |
| `POST` | `/api/tensor/info` | Inspect safetensors header & verify ConvRot tensor load |
| `POST` | `/api/text/encode`, `/api/text/selftest` | Native UMT5-XXL encoding and numeric alignment self-test |

---

## Repository Structure

| Path | Description |
|---|---|
| `include/lcatrt.h` | Stable C11 ABI (`LCATRT_ABI_VERSION = 1`) |
| `src/` | Runtime entry point, model discovery, device probe, FFmpeg media pipeline |
| `native/engine/` | CUDA kernels (SM89 FA2, Sol-Attn), DiT, UMT5, Whisper, Wan2.1 VAE, RealESRGAN, MuseTalk |
| `native/tests/` | 34+ native alignment, unit, benchmark, and end-to-end MP4 tests |
| `dotnet/src/LongCatNetRuntime/` | `.NET 8` P/Invoke SDK & NuGet package definition |
| `dotnet/src/LongCatNetRuntime.WebUI/` | ASP.NET Core WebUI with automatic EN/ZH i18n |
| `scripts/` | Windows (`cmd`) & Linux (`sh`) build, test, and run scripts |
| `docs/` | Parity audit ([PARITY.md](docs/PARITY.md)), [ROADMAP.md](docs/ROADMAP.md), [MANUAL_TEST.md](docs/MANUAL_TEST.md), [RELEASE_NOTES.md](docs/RELEASE_NOTES.md) |
| `.github/workflows/publish-nuget.yml` | Cross-platform native build + NuGet Trusted Publishing (OIDC) workflow |

---

## NuGet Publishing (Trusted Publishing / OIDC)

`LongCatNetRuntime` is published to NuGet.org via GitHub Actions **Trusted Publishing** (`.github/workflows/publish-nuget.yml`) using `NuGet/login@v1` — no long-lived API keys stored in GitHub Secrets.

1. On [nuget.org](https://www.nuget.org) → **Trusted Publishing**, add a policy with:
   - **Repository Owner**: `dongfangzhizhu`
   - **Repository Name**: `LongCatNative`
   - **Workflow File Name**: `publish-nuget.yml`
2. (Optional) If your NuGet.org username differs from `dongfangzhizhu`, set the repository variable `NUGET_USER` in GitHub Settings → Actions → Variables.
3. Push a version tag (`git tag v0.1.0 && git push origin v0.1.0`), publish a GitHub Release, or trigger the workflow manually via `workflow_dispatch`.

---

## License & Acknowledgements

- Project source code: **Apache-2.0** ([LICENSE](LICENSE))
- Third-party notices: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) (`cJSON` MIT, ConvRot Hadamard dequantization)
- Functional reference: `ComfyUI_LongCat-Video-Avatar`
- Model weights are not bundled and remain governed by their upstream licenses.
