# LongCatNetRuntime

Python-free .NET 8 P/Invoke wrapper around `lcatrt.dll` / `liblcatrt.so`, the
native runtime for the LongCat 1.6 Avatar pipeline.

```
C# / browser --> LongCatNetRuntime.dll --> lcatrt.dll / liblcatrt.so
                  (SafeHandle, async)      (C ABI: JSON in / JSON out)
```

## What works today

- Native library lifecycle, ABI version check, device discovery (`nvidia-smi`)
- Model discovery: locates and parses safetensors headers for the 5 LongCat
  weights, DMD/OPSD LoRAs, Wan VAE, RealESRGAN and MuseTalk UNet
- Deterministic four-mode pipeline plan with weighted stages
- FFmpeg/ffprobe media probes and 24 kHz mono audio trim
- Cooperative cancellation, progress callbacks, `IProgress<T>`, async API

## What is pending

The heavy tensor kernels (LongCat DiT, UMT5, Whisper, Wan VAE, MuseTalk UNet,
RealESRGAN) are declared in `lcat_engine.h` but not implemented in this build.
Calling `Generate` with `DryRun = false` returns `Unsupported` with an explicit
message; use `DryRun = true` to inspect the full execution plan. See
`docs/ENGINE_TODO.md` in the source repository.

## Usage

```csharp
using LongCatNetRuntime;

using var runtime = LcatRuntime.Create(new LcatRuntimeOptions { WorkDir = "./work" });
Console.WriteLine(runtime.DeviceInfoJson);
Console.WriteLine(runtime.ModelInfoJson);

var progress = new Progress<LcatProgress>(p => Console.WriteLine($"{p.Phase} {p.Completed}/{p.Total}"));
var result = await runtime.GenerateAsync(new LcatGenerateRequest
{
    Mode = "sol", Width = 480, Height = 832, Seed = 42,
    AudioPath = "speech.wav", DryRun = true
}, progress);
Console.WriteLine(result.RawJson);
```

Native library lookup: `LCATRT_NATIVE_DIR` → app base → `runtimes/<rid>/native/`
→ `dist/<rid>/` in parent directories → CWD → OS loader. Both `win-x64` and
`linux-x64` native assets ship in the NuGet package.
