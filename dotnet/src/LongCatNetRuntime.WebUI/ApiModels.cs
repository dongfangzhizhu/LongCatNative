using System.Text.Json.Serialization;

namespace LongCatNetRuntime.WebUI;

/// <summary>POST /api/generate body — mirrors webui_fast.py's Gradio inputs.</summary>
public sealed class GenerateApiRequest
{
    public string Mode { get; set; } = "sol";
    public string? ImagePath { get; set; }
    public string? AudioPath { get; set; }
    public string? Audio2Path { get; set; }
    public string? Audio3Path { get; set; }
    public string? Mask1Path { get; set; }
    public string? Mask2Path { get; set; }
    public string? Mask3Path { get; set; }
    /// <summary>Positive prompt. Empty keeps the checkpoint default.</summary>
    public string? Prompt { get; set; }
    /// <summary>1..3 speakers; audio3_path implies 3.</summary>
    public int? Speakers { get; set; }
    public double AudioStrength { get; set; } = 1.0;
    public int RefFrameIndex { get; set; } = 10;
    public int RefMaskFrameRange { get; set; }
    public int VideoFrameOffset { get; set; }
    public string? LongCatCache { get; set; }
    public string? LongCatCacheDtype { get; set; }
    public string? BaseVideoPath { get; set; }
    public string? FaceCachePath { get; set; }
    public double BaseClipSec { get; set; } = 8.0;
    public int Width { get; set; } = 480;
    public int Height { get; set; } = 832;
    public long Seed { get; set; } = 42;
    public bool Dual { get; set; }
    public bool DualAudioConcat { get; set; }
    public bool UseBypassLora { get; set; } = true;
    public double? DmdLoraStrength { get; set; }
    public double? OpsdLoraStrength { get; set; }
    public bool EnableSrAfter { get; set; }
    /// <summary>Keep in step with the engine default (1) and the reference
    /// workflow: 13 frames of overlap on a 33-frame segment leaves only 20 new
    /// frames per segment and amplifies cross-segment re-encode drift.</summary>
    public int OverlapFrames { get; set; } = 1;
    public double SolTau { get; set; } = 1.3;
    public double SolStartPercent { get; set; } = 0.15;
    public string? SolDenseBlocks { get; set; }
    public int? SolMinTokens { get; set; }
    public bool DryRun { get; set; } = false;
    /// <summary>Optional depth/length overrides. Leave null for the full model
    /// (48 DiT layers, 25-frame segments, 512-token text).</summary>
    public int? DitLayers { get; set; }
    public int? Fps { get; set; }
    public int? SegmentFrames { get; set; }
    public int? TextMaxLen { get; set; }

    public LcatGenerateRequest ToNative(string outputPath) => new()
    {
        Mode = Mode, ImagePath = ImagePath, AudioPath = AudioPath,
        Audio2Path = Audio2Path, Audio3Path = Audio3Path,
        Mask1Path = Mask1Path, Mask2Path = Mask2Path, Mask3Path = Mask3Path,
        Prompt = string.IsNullOrWhiteSpace(Prompt) ? null : Prompt.Trim(),
        Speakers = Speakers, AudioStrength = AudioStrength,
        RefFrameIndex = RefFrameIndex, RefMaskFrameRange = RefMaskFrameRange,
        VideoFrameOffset = VideoFrameOffset,
        LongCatCache = LongCatCache, LongCatCacheDtype = LongCatCacheDtype,
        BaseVideoPath = BaseVideoPath, FaceCachePath = FaceCachePath,
        BaseClipSec = BaseClipSec, Width = Width, Height = Height, Seed = Seed,
        Dual = Dual, DualAudioConcat = DualAudioConcat,
        UseBypassLora = UseBypassLora, DmdLoraStrength = DmdLoraStrength,
        OpsdLoraStrength = OpsdLoraStrength, EnableSrAfter = EnableSrAfter,
        OverlapFrames = OverlapFrames, SolTau = SolTau,
        SolStartPercent = SolStartPercent, SolDenseBlocks = SolDenseBlocks,
        SolMinTokens = SolMinTokens,
        DitLayers = DitLayers, Fps = Fps, SegmentFrames = SegmentFrames,
        TextMaxLen = TextMaxLen,
        OutputPath = outputPath, DryRun = DryRun
    };
}

public sealed class JobProgressView
{
    [JsonPropertyName("phase")] public string Phase { get; set; } = "";
    [JsonPropertyName("completed")] public int Completed { get; set; }
    [JsonPropertyName("total")] public int Total { get; set; }
    [JsonPropertyName("fraction")] public double Fraction { get; set; }
    [JsonPropertyName("overall")] public double Overall { get; set; }
    [JsonPropertyName("elapsedMs")] public long ElapsedMs { get; set; }
    [JsonPropertyName("etaMs")] public long? EtaMs { get; set; }
}

public sealed class JobView
{
    [JsonPropertyName("id")] public string Id { get; set; } = "";
    [JsonPropertyName("status")] public string Status { get; set; } = "";  // queued/running/completed/failed/cancelled
    [JsonPropertyName("mode")] public string Mode { get; set; } = "";
    [JsonPropertyName("request")] public GenerateApiRequest Request { get; set; } = new();
    [JsonPropertyName("createdAt")] public string CreatedAt { get; set; } = "";
    [JsonPropertyName("startedAt")] public string? StartedAt { get; set; }
    [JsonPropertyName("finishedAt")] public string? FinishedAt { get; set; }
    [JsonPropertyName("progress")] public JobProgressView Progress { get; set; } = new();
    [JsonPropertyName("result")] public object? Result { get; set; }
    [JsonPropertyName("error")] public string? Error { get; set; }
    [JsonPropertyName("videoUrl")] public string? VideoUrl { get; set; }
    [JsonPropertyName("log")] public List<string> Log { get; set; } = [];
    [JsonPropertyName("queuePosition")] public int QueuePosition { get; set; }
}

public sealed class JobSummary
{
    [JsonPropertyName("id")] public string Id { get; set; } = "";
    [JsonPropertyName("status")] public string Status { get; set; } = "";
    [JsonPropertyName("mode")] public string Mode { get; set; } = "";
    [JsonPropertyName("createdAt")] public string CreatedAt { get; set; } = "";
    [JsonPropertyName("videoUrl")] public string? VideoUrl { get; set; }
    [JsonPropertyName("error")] public string? Error { get; set; }
}

public sealed class UploadResponse
{
    [JsonPropertyName("path")] public string Path { get; set; } = "";
    [JsonPropertyName("name")] public string Name { get; set; } = "";
    [JsonPropertyName("size")] public long Size { get; set; }
    [JsonPropertyName("url")] public string Url { get; set; } = "";
}

public sealed class ConfigResponse
{
    [JsonPropertyName("version")] public string Version { get; set; } = "";
    [JsonPropertyName("abi")] public int Abi { get; set; }
    [JsonPropertyName("modes")] public string[] Modes { get; set; } = [];
    [JsonPropertyName("resolutions")] public object[] Resolutions { get; set; } = [];
    [JsonPropertyName("dry_run_default")] public bool DryRunDefault { get; set; }
    [JsonPropertyName("engine_kernels_available")] public bool EngineKernelsAvailable { get; set; }
    [JsonPropertyName("kernel_selftest")] public object? KernelSelftest { get; set; }
    [JsonPropertyName("cuda_info")] public object? CudaInfo { get; set; }
}

public sealed class StatusResponse
{
    [JsonPropertyName("device")] public object Device { get; set; } = new();
    [JsonPropertyName("models")] public object Models { get; set; } = new();
    [JsonPropertyName("pipeline")] public object Pipeline { get; set; } = new();
    [JsonPropertyName("busy")] public bool Busy { get; set; }
}

/// <summary>POST /api/text/selftest body — runs the M2 UMT5 encoder and reports
/// numeric alignment statistics. ReferencePath is optional: when it points to a
/// ComfyUI F32 conditioning dump ([maxLen,4096] float32), a live element-wise
/// comparison is added; otherwise a recorded baseline fingerprint is used.</summary>
public sealed class TextSelftestRequest
{
    public string? Text { get; set; }
    public int MaxLen { get; set; } = 512;
    public string? Model { get; set; }
    public string? ReferencePath { get; set; }
}
