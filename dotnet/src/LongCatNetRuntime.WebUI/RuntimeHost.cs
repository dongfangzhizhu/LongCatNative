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

    /// <summary>Run the UMT5 encoder and return summary statistics (not raw floats).</summary>
    public object EncodeText(string modelPath, string text, int maxLen)
    {
        lock (_gate)
        {
            var started = System.Diagnostics.Stopwatch.StartNew();
            float[] values = _runtime.EncodeText(modelPath, text, maxLen);
            started.Stop();
            double sumSq = 0;
            int finite = 0, nonzeroRows = 0;
            var first = new float[Math.Min(8, values.Length)];
            for (int i = 0; i < values.Length; ++i)
            {
                float v = values[i];
                if (float.IsFinite(v)) { finite++; sumSq += v * v; }
                if (i < first.Length) first[i] = v;
            }
            for (int row = 0; row < maxLen; ++row)
            {
                int baseIdx = row * 4096;
                for (int d = 0; d < 4096; ++d)
                    if (values[baseIdx + d] != 0f) { nonzeroRows++; break; }
            }
            return new
            {
                shape = new[] { 1, maxLen, 4096 },
                finite = finite == values.Length,
                rms = Math.Sqrt(sumSq / Math.Max(1, finite)),
                activeRows = nonzeroRows,
                elapsedMs = started.ElapsedMilliseconds,
                first = first
            };
        }
    }

    public LcatMediaInfo Probe(string path) { lock (_gate) return _runtime.ProbeMedia(path); }
    public LcatMediaInfo TensorInfo(string path, string? tensor) { lock (_gate) return _runtime.TensorInfo(path, tensor); }
    public void TrimAudio(string input, string output, double seconds)
    {
        lock (_gate) _runtime.TrimAudio(input, output, seconds);
    }

    public void WriteMp4(string output, float[] rgbF32, int frames,
                         int width, int height, int fps, string? audioPath = null)
    {
        lock (_gate) _runtime.WriteMp4(output, rgbF32, frames, width, height, fps, audioPath);
    }

    public void Dispose() => _runtime.Dispose();
}
