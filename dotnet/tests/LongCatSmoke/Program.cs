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

try
{
    await runtime.GenerateAsync(new LcatGenerateRequest { Mode = "sol", DryRun = false }, progress);
    throw new Exception("real generate should have thrown Unsupported");
}
catch (LcatRuntimeException ex) when (ex.Status == LcatStatus.Unsupported)
{
    Console.WriteLine($"honest TODO confirmed: {ex.Message[..Math.Min(120, ex.Message.Length)]}");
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
