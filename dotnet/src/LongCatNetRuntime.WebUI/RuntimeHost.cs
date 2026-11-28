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

    /// <summary>D8: run the M2 encoder on a fixed prompt and produce a numeric
    /// alignment report. Live statistics are always measured; when a ComfyUI F32
    /// conditioning dump is supplied, element-wise max/RMS/cosine are computed
    /// on the server and only the numbers are returned (never the raw tensor).
    /// Recorded development milestones are included but clearly labelled.</summary>
    public object TextSelftest(string modelPath, string text, int maxLen, string? referencePath)
    {
        const int dim = 4096;
        lock (_gate)
        {
            var started = System.Diagnostics.Stopwatch.StartNew();
            float[] values = _runtime.EncodeText(modelPath, text, maxLen);
            started.Stop();

            double sumSq = 0, min = double.MaxValue, max = double.MinValue;
            int finite = 0, activeRows = 0;
            for (int i = 0; i < values.Length; ++i)
            {
                float v = values[i];
                if (float.IsFinite(v))
                {
                    finite++;
                    sumSq += v * v;
                    if (v < min) min = v;
                    if (v > max) max = v;
                }
            }
            for (int row = 0; row < maxLen; ++row)
            {
                int offset = row * dim;
                for (int d = 0; d < dim; ++d)
                    if (values[offset + d] != 0f) { activeRows++; break; }
            }
            double rms = Math.Sqrt(sumSq / Math.Max(1, finite));
            var first = new float[Math.Min(8, values.Length)];
            Array.Copy(values, first, first.Length);

            object? alignment = null;
            if (!string.IsNullOrWhiteSpace(referencePath) && File.Exists(referencePath))
            {
                long expectedBytes = (long)maxLen * dim * sizeof(float);
                var info = new FileInfo(referencePath);
                if (info.Length != expectedBytes)
                {
                    alignment = new { available = false, error = $"reference size {info.Length} != {expectedBytes}" };
                }
                else
                {
                    float[] reference = new float[values.Length];
                    byte[] raw = new byte[expectedBytes];
                    using (var fs = new FileStream(referencePath, FileMode.Open, FileAccess.Read))
                    {
                        int total = 0;
                        while (total < raw.Length)
                        {
                            int read = fs.Read(raw, total, raw.Length - total);
                            if (read == 0) break;
                            total += read;
                        }
                        if (total != raw.Length)
                            alignment = new { available = false, error = "short reference read" };
                        else
                            Buffer.BlockCopy(raw, 0, reference, 0, raw.Length);
                    }
                    if (alignment is null)
                    {
                        double dot = 0, refSq = 0, errSq = 0, maxAbs = 0;
                        for (int i = 0; i < values.Length; ++i)
                        {
                            double a = values[i], b = reference[i], delta = a - b;
                            dot += a * b; refSq += b * b; errSq += delta * delta;
                            double ad = Math.Abs(delta);
                            if (ad > maxAbs) maxAbs = ad;
                        }
                        double cosine = dot / Math.Max(1e-12, Math.Sqrt(sumSq * refSq));
                        alignment = new
                        {
                            available = true,
                            path = referencePath,
                            elements = values.Length,
                            cosine,
                            maxAbsError = maxAbs,
                            rmsError = Math.Sqrt(errSq / values.Length),
                            referenceRms = Math.Sqrt(refSq / values.Length),
                            verdict = cosine >= 0.999 ? "aligned" : "divergent"
                        };
                    }
                }
            }

            // Values recorded during G2/G5/G6a/G6b development. Reported as
            // provenance only — live numbers above are measured on this run.
            var recorded = new object[]
            {
                new { name = "tokenizer_ids", metric = "exact match", note = "G2: CN/EN token IDs match reference" },
                new { name = "wi_0_dequant", metric = "5.96e-07 max abs", note = "G6a: 41.94M elements, weights are not the bias" },
                new { name = "block0", metric = "cosine 1.0", note = "G6b: first block matches" },
                new { name = "single_layer_injection", metric = "cosine 1.0001", note = "G6b: one layer injected into ComfyUI" },
                new { name = "full_24_layers", metric = "cosine 0.999999989", note = "G6c/G6d: full 24-layer alignment (F16 subnormals + per-layer relative bias)" }
            };

            return new
            {
                shape = new[] { 1, maxLen, dim },
                finite = finite == values.Length,
                rms,
                min,
                max,
                activeRows,
                elapsedMs = started.ElapsedMilliseconds,
                first = first,
                liveAlignment = alignment,
                recordedMilestones = recorded,
                note = "Live stats come from this native encode. When referencePath is set to a ComfyUI F32 dump, cosine/max/RMS errors are computed live; recorded milestones are development provenance, not re-measured."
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
