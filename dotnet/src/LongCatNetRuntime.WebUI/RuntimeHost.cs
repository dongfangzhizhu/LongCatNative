using System.Text.Json;
using LongCatNetRuntime;

namespace LongCatNetRuntime.WebUI;

/// <summary>Owns the single native runtime for the WebUI process.</summary>
public sealed class RuntimeHost : IDisposable
{
    private readonly LcatRuntime _runtime;
    private readonly object _gate = new();

    public RuntimeHost(WebUiOptions options)
    {
        Directory.CreateDirectory(options.WorkDir);
        _runtime = LcatRuntime.Create(new LcatRuntimeOptions
        {
            WorkDir = Path.GetFullPath(options.WorkDir),
            ModelDir = string.IsNullOrWhiteSpace(options.ModelDir) ? null : options.ModelDir,
            MuseTalkDir = string.IsNullOrWhiteSpace(options.MuseTalkDir) ? null : options.MuseTalkDir,
            Ffmpeg = options.Ffmpeg,
            Verbose = options.Verbose
        });
    }

    public string DeviceJson { get { lock (_gate) return _runtime.DeviceInfoJson; } }
    public string ModelsJson { get { lock (_gate) return _runtime.ModelInfoJson; } }
    public string PipelineJson { get { lock (_gate) return _runtime.PipelineInfoJson; } }

    public LcatGenerateResult Generate(LcatGenerateRequest req, IProgress<LcatProgress> progress,
                                       CancellationToken ct)
    {
        lock (_gate) return _runtime.Generate(req, progress, ct);
    }

    public LcatMediaInfo Probe(string path) { lock (_gate) return _runtime.ProbeMedia(path); }
    public LcatMediaInfo TensorInfo(string path, string? tensor) { lock (_gate) return _runtime.TensorInfo(path, tensor); }
    public void TrimAudio(string input, string output, double seconds)
    {
        lock (_gate) _runtime.TrimAudio(input, output, seconds);
    }

    public void Dispose() => _runtime.Dispose();
}
