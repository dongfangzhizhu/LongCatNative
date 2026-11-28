# LongCatNetRuntime

Python-free **.NET 8** P/Invoke wrapper around `lcatrt.dll` / `liblcatrt.so`, the native C11/CUDA runtime for the **LongCat 1.6 Video Avatar** pipeline.

```text
C# / ASP.NET Core ──▶ LongCatNetRuntime.dll ──▶ lcatrt.dll / liblcatrt.so ──▶ CUDA / FFmpeg
                      (SafeHandle, async)        (C ABI v1: JSON in/out)
```

## Capabilities

- **Four generation modes** aligned with `ComfyUI_LongCat-Video-Avatar`:
  - `premium` (8-step Dense, DMD → OPSD LoRA)
  - `sol` (8-step + block-sparse `sol_attn`)
  - `lowres_sr` (low-res + 2× RealESRGAN RRDBNet)
  - `schema_a` (LongCat motion base clip + MuseTalk 1.5 lip-sync)
- **Multi-segment continuation** (`previous_frames` + `reference_latent`) and **1–3 speaker dialogue** (multi-window Whisper large-v3, optional SAM3 masks, `concat`/`amix` audio mixing).
- **Full native inference stack** (when backed by CUDA-enabled `lcatrt`): SM89 Tensor-Core FlashAttention-2 & Sol-Attn, UMT5-XXL, Whisper large-v3, Wan2.1 3D VAE Encoder/Decoder, RealESRGAN x2, MuseTalk 1.5 UNet/SD-VAE, NVENC streaming MP4 encoding.
- **Runtime utilities**: device & safetensors weight discovery, FFmpeg/ffprobe media inspection, audio trimming, direct UMT5 text encoding (`EncodeText`), cooperative cancellation, and `IProgress<LcatProgress>`.

## Usage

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
    Console.WriteLine($"{p.Phase} {p.Completed}/{p.Total}"));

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

Console.WriteLine(result.Output);
```

## Native Library Resolution & CUDA Acceleration

Lookup order:

1. `LCATRT_NATIVE_DIR` environment variable
2. Application base directory (`AppContext.BaseDirectory`)
3. `runtimes/<rid>/native/` (bundled by this NuGet package for `win-x64` and `linux-x64`)
4. `dist/<rid>/` in parent directories
5. Current working directory / OS loader

The NuGet package bundles portable CPU-fallback native libraries (`win-x64` and `linux-x64`) with zero external CUDA runtime dependencies. For full GPU inference, build the CUDA-enabled native library from [LongCatNative](https://github.com/dongfangzhizhu/LongCatNative) (`scripts/build-native-cuda.cmd` on Windows) and set `LCATRT_NATIVE_DIR` or copy `lcatrt.dll` / `liblcatrt.so` next to your application binary.
