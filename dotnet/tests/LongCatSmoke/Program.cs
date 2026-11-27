using System.Text.Json;
using LongCatNetRuntime;

Console.WriteLine($"lcatrt version={LcatRuntime.Version} abi={LcatRuntime.AbiVersion}");
Console.WriteLine($"build={LcatRuntime.BuildInfoJson}");

using var runtime = LcatRuntime.Create(new LcatRuntimeOptions
{
    WorkDir = Path.Combine(AppContext.BaseDirectory, "work"),
    Verbose = false
});

Directory.CreateDirectory(Path.Combine(AppContext.BaseDirectory, "work"));

using var doc = JsonDocument.Parse(runtime.ModelInfoJson);
var root = doc.RootElement;
Console.WriteLine($"core_ready={root.GetProperty("core_ready")} " +
                  $"lora_ready={root.GetProperty("lora_ready")} " +
                  $"sr_ready={root.GetProperty("sr_ready")} " +
                  $"musetalk_ready={root.GetProperty("musetalk_ready")}");
Console.WriteLine($"device={runtime.DeviceInfoJson}");

var progress = new Progress<LcatProgress>(p =>
    Console.WriteLine($"  progress {p.Phase} {p.Completed}/{p.Total}"));

var result = await runtime.GenerateAsync(new LcatGenerateRequest
{
    Mode = "schema_a",
    Width = 480,
    Height = 832,
    Seed = 42,
    BaseClipSec = 6,
    DryRun = true
}, progress);

Console.WriteLine($"result: mode={result.Mode} stages={result.Stages.Count} dryRun={result.DryRun}");
if (result.Stages.Count < 2) throw new Exception("expected multiple stages in schema_a dry run");

// Real generation through the managed API.  Modes 1/2/3 have been delivered
// (K5/L5), so this must now actually produce an MP4 instead of raising
// Unsupported.  Work is bounded the same way the native regressions bound it
// (dit_layers=2, segment_frames=9, text_max_len=160): the full 48-layer /
// 93-frame / 512-token path takes tens of minutes for a sub-second clip, so a
// smoke test that always ran it would be useless.  Set LCAT_SMOKE_FULL=1 to run
// the unbounded configuration instead.
var inputDir = Path.Combine(AppContext.BaseDirectory, "work", "smoke");
Directory.CreateDirectory(inputDir);
var ppmPath = Path.Combine(inputDir, "smoke_input.ppm");
var wavPath = Path.Combine(inputDir, "smoke_input.wav");
WritePpm(ppmPath, 32, 32);
WriteWav(wavPath, 16000, 0.4);

bool full = Environment.GetEnvironmentVariable("LCAT_SMOKE_FULL") == "1";
var mp4Path = Path.Combine(inputDir, full ? "smoke_sol_full.mp4" : "smoke_sol.mp4");
if (File.Exists(mp4Path)) File.Delete(mp4Path);

var real = await runtime.GenerateAsync(new LcatGenerateRequest
{
    Mode = "sol",
    ImagePath = ppmPath,
    AudioPath = wavPath,
    Width = 32,
    Height = 32,
    BaseClipSec = 0.4,
    Seed = 42,
    DitLayers = full ? null : 2,
    SegmentFrames = full ? null : 9,
    OverlapFrames = full ? 13 : 1,
    TextMaxLen = full ? null : 160,
    OutputPath = mp4Path,
    DryRun = false
}, progress);

Console.WriteLine($"real generate: ditLayers={(full ? 48 : 2)} bounded={!full}");

if (real.DryRun) throw new Exception("real generate reported dryRun=true");
if (real.Mode != "sol") throw new Exception($"unexpected mode '{real.Mode}'");
var mp4 = new FileInfo(real.Output);
if (!mp4.Exists || mp4.Length < 4096)
    throw new Exception($"real generate produced no usable MP4 at '{real.Output}'");

var probe = JsonDocument.Parse(runtime.ProbeMedia(real.Output).RawJson).RootElement;
string probeText = probe.GetRawText();
if (!probeText.Contains("h264") || !probeText.Contains("aac"))
    throw new Exception($"generated MP4 is missing h264/aac streams: {probeText}");
Console.WriteLine($"real generate OK: {real.Output} ({mp4.Length} bytes, {real.ElapsedMs:F0} ms)");
Console.WriteLine($"  probe: {probeText[..Math.Min(200, probeText.Length)]}");

static void WritePpm(string path, int w, int h)
{
    using var fs = File.Create(path);
    using var bw = new BinaryWriter(fs);
    bw.Write(System.Text.Encoding.ASCII.GetBytes($"P6\n{w} {h}\n255\n"));
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
        {
            bw.Write((byte)(x * 255 / (w - 1)));
            bw.Write((byte)(y * 255 / (h - 1)));
            bw.Write((byte)((x + y) * 255 / (2 * (w - 1))));
        }
}

static void WriteWav(string path, int rate, double seconds)
{
    int samples = (int)(rate * seconds);
    using var fs = File.Create(path);
    using var bw = new BinaryWriter(fs);
    bw.Write("RIFF"u8.ToArray());
    bw.Write(36 + samples * 2);
    bw.Write("WAVE"u8.ToArray());
    bw.Write("fmt "u8.ToArray());
    bw.Write(16);
    bw.Write((short)1);
    bw.Write((short)1);
    bw.Write(rate);
    bw.Write(rate * 2);
    bw.Write((short)2);
    bw.Write((short)16);
    bw.Write("data"u8.ToArray());
    bw.Write(samples * 2);
    for (int i = 0; i < samples; ++i)
    {
        double t = (double)i / rate;
        bw.Write((short)(Math.Sin(2.0 * Math.PI * 220.0 * t) * 12000.0));
    }
}

// M1 kernel diagnostics surfaced through the managed API.
var selftest = JsonDocument.Parse(LcatRuntime.KernelSelftestJson).RootElement;
if (!selftest.GetProperty("ok").GetBoolean())
    throw new Exception("native kernel selftest failed");
Console.WriteLine($"kernel selftest: ok, {selftest.GetProperty("checks").GetArrayLength()} checks pass");

string weight = @"C:\AI_Models\LongCat\diffusion_models\longcat-avatar-1.6_int8_convrot.safetensors";
if (File.Exists(weight))
{
    var info = JsonDocument.Parse(runtime.TensorInfo(weight, "blocks.0.audio_cross_attn.kv_linear.weight").RawJson).RootElement;
    if (!info.GetProperty("f32_readable").GetBoolean())
        throw new Exception("real ConvRot tensor not readable");
    Console.WriteLine($"tensor info: {info.GetProperty("tensor_count")} tensors, rms={info.GetProperty("rms"):F5}");
}

Console.WriteLine("DOTNET SMOKE ALL PASS");
