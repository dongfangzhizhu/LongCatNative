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
- **Extreme Performance Engineering (`v0.1.0` — Surpasses ComfyUI Cold & Warm, Windows + Linux Parity)**:
  - **End-to-End ComfyUI Surpass (RTX 4090 24 GB, 480×832, 5 s / 2×93 frames, SOL 8 steps)**: **`113.28 s` cold / `98.85 s` warm** wall (**`111.82 s` / `97.39 s`** engine elapsed) vs ComfyUI `116.30 s` / `103.75 s` — **3.38× (cold) / 4.56× (warm)** over the `m11f` baseline, **31×–36×** over the initial port, peak VRAM **`21.42 GB`**, **`PSNR = 39.97 dB / SSIM = 0.9683`**.
  - **SM89 v2 INT8 MMA + Fused BF16 LoRA-Up Epilogue (`lcat_i8mm_kernel`)**: XOR bank-conflict-free swizzle, `ldmatrix.m8n8.x4`, 3-stage 48 KB `cp.async` pipeline, 8-row L2 CTA swizzle, and fused BF16 LoRA-Up epilogue — **494–509 TOPS** (`2.7×–3.0×` cuBLAS INT8), eliminating 7,680 `lora_up` GEMMs and ~5–7 TB HBM traffic per job, paired with a 1.07 GB contiguous LoRA GPU slab.
  - **SM89 SageAttention2 + Head-Major Block-Sparse `sol_attn`**: Smooth-K per-block INT8 QK (`mma.m16n8k32.s8`, 660 TOPS) + two-level FP16/FP32 PV (`330 TFLOPS`) + compact shared-memory SOL index — **257 TFLOPS** (`146.7 → 82.9 ms` dense; `~50 → 23.4 ms` SOL).
  - **Lazy Async-Fill Residency + Dual-Stream Pinned Prefetch (Win32 & POSIX `pthread`)**: `43/48` INT8 DiT layers lazily DMA-filled during Step 0 (`setup 6.38 s → 0.61 s`) while the remaining streaming layers overlap PCIe H2D with GPU compute at **`0.0 ms`** wait on both Windows and Linux, with automatic shared-GPU VRAM headroom protection.
  - **Native BF16 Activation Pipeline & Fused DiT Ops**: Activation pool peak reduced **`8.86 GB → 2.41–3.06 GB`**, fused `RMSNorm + 3D RoPE` (`2.64×`), single-pass `LayerNorm + AdaLN + 256-pt WHT + INT8 quant`, segment-level Text Cross-Attn KV cache (`2.0×`), and `cond_cache` skip of redundant `x_cond` FFN passes.
  - **cuDNN 9 NDHWC FP16 Wan2.1 3D VAE + Cross-Segment Cache**: Runtime-loaded cuDNN 9 (`LoadLibraryA` on Windows / `dlopen` on Linux) accelerates 93-frame decode from **`45.1 s → 4.0 s/seg`** (23% faster than ComfyUI), with handle-level cross-segment/cross-job caching (`0 s` reload) and `-410 MB` VRAM after FP16 conversion.
  - **Accelerated Encoders, SR & Video I/O**: Zero-copy `mmap` **Whisper large-v3** (`4.80 s → 1.13 s`, `4.25×` with SM80+ `fa2_f16_d64`), **UMT5-XXL** (`6.61 s → 1.91 s`, `3.46×`), all-GPU **RealESRGAN x2** (`321.7 ms`, `cos = 1.000000000`), **MuseTalk 1.5**, and **NVENC streaming RGB24 MP4 encoding**.
- **Bilingual WebUI**: Defaults to **English** and automatically switches to **Simplified Chinese** when the browser/OS language is Chinese, with an instant `EN / 中文` toggle in the top bar.

---

## Performance Benchmarks (`v0.1.0`, RTX 4090 24 GB, SM89)

### End-to-End Comparison (480×832, 5 s Audio, 2 Segments × 93 Frames, SOL 8 Steps + Bypass LoRA)

| Metric / Stage | LongCatNative Baseline (`m11f`) | **LongCatNative `v0.1.0` (Cold / Warm)** | ComfyUI Reference (Cold / Warm) | vs Baseline / vs ComfyUI |
|---|---|---|---|---|
| **End-to-End Poll Wall** | `383.44 s` / `451.17 s` | **`113.28 s` / `98.85 s`** | `116.30 s` / `103.75 s` | **3.38× / 4.56×** · **-3.02 s cold / -4.90 s warm (sub-100 s!)** |
| **End-to-End Engine Elapsed** | `~381 s` / `~449 s` | **`111.82 s` / `97.39 s`** | `116.30 s` / `103.75 s` | **-4.48 s cold / -6.36 s warm** |
| **DiT Sampling (16 × 48L)** | `292 s` | **`89.0 s` / `83.1 s`** (SOL `4.40 s/step`) | `98.33 s` / `90.73 s` | **3.51×** · **-9.3 s cold / -7.6 s warm** |
| **Wan2.1 VAE Decode (2 × 93f)** | `44–90 s` | **`8.0 s`** (`4.0 s/seg`, `0 s` cached load) | `11.21 s` / `10.34 s` | **5.5–11×** · **23% faster than ComfyUI** |
| **Peak VRAM / Residency** | `23.7 GB` (20/48, rep2 paged) | **`21.42 GB`** (43/48 lazy + 5 zero-wait stream) | `~22.0 GB` | **PASS** (`≤ 24 GB`, zero warm degradation) |
| **Video Quality (Windows)** | Reference (`125 frames`) | **`PSNR = 39.97 dB / SSIM = 0.9683`** | — | **PASS** (`≥ 35 dB`) |
| **Linux CUDA 13.0 Parity** | OOM / `popen` / no cuDNN / no prefetch | **48L 2-seg E2E + `.NET Smoke` PASS** (`0.0 ms` POSIX prefetch, `0.1 s` cached `vae_load`) | — | **`PSNR = 39.46 dB`** vs baseline · **`41.37 dB`** vs Windows |

### Kernel & Module Benchmarks

| Component / Benchmark | Before / Reference | Optimized (`v0.1.0`) | Speedup / Accuracy | Fallback Toggle |
|---|---|---|---|---|
| INT8 W8A8 Linear + Fused LoRA (`lcat_i8mm`) | cuBLAS INT8 (`170–182 TOPS`) | **`494–509 TOPS`** (SM89 v2 + LoRA epilogue) | **2.7–3.0×** cuBLAS, `0` diff vs ref | `LCAT_DIT_I8=0` |
| Dense / SOL Attention (`35,880 × 37,440`) | `146.7 ms` / `~50 ms` (BF16 FA2) | **`82.9 ms` / `23.4 ms`** (SM89 Sage2) | **1.77× / 2.1×** (`257 TFLOPS`), `cos=0.9999998` | `LCAT_ATTN_SAGE=0` |
| Wan2.1 3D VAE Decoder (93 frames) | `45.1 s` (F32 per-conv) | **`4.0 s/seg`** (cuDNN 9 NDHWC FP16 + cache) | **5.7×–11×**, `cos = 0.999999906` | `LCAT_VAE_NOCACHE=1` |
| Whisper large-v3 Audio Encoder | `4.80 s` | **`1.13 s`** (`fa2_f16_d64` + `mmap` + FP16) | **4.25×** (Attn 47×), `cos = 0.9999995` | `LCAT_ATTN_FLASH=0` |
| UMT5-XXL Text Encoder (Cold) | `6.61 s` | **`1.91 s`** (`mmap` + LUT + BF16 TC) | **3.46×**, `cos = 0.9999806` | `LCAT_UMT5_F32=1` |
| Dual-Stream Async Weight Prefetch | `22–26 ms/layer` blocking H2D | **`0.0 ms/layer`** (Win32 / POSIX `pthread`) | **100% overlap**, bit-identical output | `LCAT_DIT_PREFETCH=0` |
| RealESRGAN x2 (`lcat_l2_test`, incl. load) | `445.4 ms` (per-conv PCIe) | **`321.7 ms`** (all-GPU resident) | **1.38×**, `cos = 1.000000000` | `LCAT_SR_LEGACY=1` |
| Video Encoding (`src/lcat_media.c`) | `libx264` CPU | Auto `h264_nvenc` streaming | Zero giant F32 frame buffers | `LCAT_FFMPEG_CPU=1` |

See [docs/PERF_GAP_DEEP_ANALYSIS.md](docs/PERF_GAP_DEEP_ANALYSIS.md) for the full optimization timeline, [docs/PARITY.md](docs/PARITY.md) for the parity audit, and [docs/PYTHON_TO_NATIVE_CUDA_PLAYBOOK.md](docs/PYTHON_TO_NATIVE_CUDA_PLAYBOOK.md) for the reusable Python-to-native CUDA migration playbook.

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

#### Linux / WSL (CUDA 12.x / 13.x or CPU-Only)

Requires GCC/Clang, CMake, Ninja, .NET 8 SDK, FFmpeg, and (for GPU) CUDA Toolkit + cuDNN 9 (`libcudnn.so.9` + `libcudnn_cnn.so.9` matching your CUDA major version on `LD_LIBRARY_PATH`).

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
| `docs/` | Performance deep-dive ([PERF_GAP_DEEP_ANALYSIS.md](docs/PERF_GAP_DEEP_ANALYSIS.md)), reusable migration playbook ([PYTHON_TO_NATIVE_CUDA_PLAYBOOK.md](docs/PYTHON_TO_NATIVE_CUDA_PLAYBOOK.md)), [PARITY.md](docs/PARITY.md), [ROADMAP.md](docs/ROADMAP.md), [MANUAL_TEST.md](docs/MANUAL_TEST.md), [RELEASE_NOTES.md](docs/RELEASE_NOTES.md) |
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
