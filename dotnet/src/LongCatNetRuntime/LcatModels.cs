using System.Text.Json;
using System.Text.Json.Serialization;

namespace LongCatNetRuntime;

/// <summary>Native runtime creation options.</summary>
public sealed class LcatRuntimeOptions
{
    public string? ModelDir { get; init; }
    public string? MuseTalkDir { get; init; }
    public string? WorkDir { get; init; }
    public string? Ffmpeg { get; init; }
    public string Device { get; init; } = "cuda";
    public bool Verbose { get; init; }

    public string ToJson()
    {
        var d = new Dictionary<string, object?> { ["device"] = Device, ["verbose"] = Verbose };
        if (!string.IsNullOrWhiteSpace(ModelDir)) d["model_dir"] = ModelDir;
        if (!string.IsNullOrWhiteSpace(MuseTalkDir)) d["musetalk_dir"] = MuseTalkDir;
        if (!string.IsNullOrWhiteSpace(WorkDir)) d["work_dir"] = WorkDir;
        if (!string.IsNullOrWhiteSpace(Ffmpeg)) d["ffmpeg"] = Ffmpeg;
        return JsonSerializer.Serialize(d, JsonOpts);
    }

    internal static readonly JsonSerializerOptions JsonOpts = new()
    {
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull
    };
}

/// <summary>One generation request; field names match webui_fast.py.</summary>
public sealed class LcatGenerateRequest
{
    public string Mode { get; set; } = "sol";           // premium | sol | lowres_sr | schema_a
    public string? ImagePath { get; set; }
    public string? AudioPath { get; set; }
    public string? Audio2Path { get; set; }
    public string? Audio3Path { get; set; }
    public string? Mask1Path { get; set; }
    public string? Mask2Path { get; set; }
    public string? Mask3Path { get; set; }
    /// <summary>Positive prompt for UMT5. Null keeps the checkpoint's built-in
    /// description, exactly like webui_fast.py leaving the box empty.
    /// The negative prompt of the Gradio UI is intentionally absent: the
    /// reference workflow samples with cfg=1, so its unconditional branch is
    /// never evaluated and a negative prompt cannot change the result.</summary>
    public string? Prompt { get; set; }
    /// <summary>1..3. Overrides <see cref="Dual"/>; audio3_path implies 3.</summary>
    public int? Speakers { get; set; }
    public double AudioStrength { get; set; } = 1.0;
    public int RefFrameIndex { get; set; } = 10;
    public int RefMaskFrameRange { get; set; }
    /// <summary>Frame of the full video this request starts at; it selects the
    /// audio window (<c>get_audio_embeds(encoded, off, off + length)</c>), so a
    /// caller driving an outer loop passes <c>iteration * (segment - overlap)</c>.</summary>
    public int VideoFrameOffset { get; set; }
    /// <summary>LongCatCache equivalent: <c>auto</c> | <c>gpu</c> | <c>cpu</c> |
    /// <c>off</c>.  The clean condition frames' K/V are cached across sampling
    /// steps; <c>off</c> recomputes them every step.  Nothing is written to
    /// disk, so the residency options only differ in where the cache lives.</summary>
    public string? LongCatCache { get; set; }
    /// <summary><c>default</c> (lossless F32) | <c>int8</c> | <c>int4</c> cache
    /// storage precision.  int8 halves and int4 quarters the footprint.</summary>
    public string? LongCatCacheDtype { get; set; }
    public string? BaseVideoPath { get; set; }
    /* L5c: external face preprocessing artifact (68pt + jaw mask + SD-VAE
     * base latents) produced by work/reference_l5c.py. */
    public string? FaceCachePath { get; set; }
    public double BaseClipSec { get; set; } = 8.0;
    public int Width { get; set; } = 480;
    public int Height { get; set; } = 832;
    public long Seed { get; set; } = 42;
    public bool Dual { get; set; }
    public bool UseBypassLora { get; set; } = true;
    public bool EnableSrAfter { get; set; }
    /// <summary>Frames re-sampled from the previous segment.  The engine default
    /// is 1: the reference workflow uses a single overlap frame, and 13 makes
    /// every 33-frame segment advance only 20 frames, which multiplies the
    /// cross-segment re-encode drift (docs/QUALITY.md §7.4).</summary>
    public int OverlapFrames { get; set; } = 1;
    public double SolTau { get; set; } = 1.3;
    public double SolStartPercent { get; set; } = 0.15;
    public string? SolDenseBlocks { get; set; }
    public int? SolMinTokens { get; set; }
    public bool DualAudioConcat { get; set; }
    public double? DmdLoraStrength { get; set; }
    public double? OpsdLoraStrength { get; set; }
    /* Depth/length knobs.  These mirror the native request fields one-for-one so
     * a caller can request the reduced-work configuration the native regression
     * tests use (dit_layers=2, segment_frames=9, text_max_len=160) instead of
     * always paying for the full 48-layer / 33-frame / 512-token path. */
    public int? DitLayers { get; set; }
    public int? Fps { get; set; }
    public int? SegmentFrames { get; set; }
    public int? TextMaxLen { get; set; }
    public string? OutputPath { get; set; }
    public bool DryRun { get; set; }

    public string ToJson()
    {
        var d = new Dictionary<string, object?>
        {
            ["mode"] = Mode,
            ["width"] = Width,
            ["height"] = Height,
            ["seed"] = Seed,
            ["dual"] = Dual,
            ["dual_audio_concat"] = DualAudioConcat,
            ["use_bypass_lora"] = UseBypassLora,
            ["enable_sr_after"] = EnableSrAfter,
            ["base_clip_sec"] = BaseClipSec,
            ["overlap_frames"] = OverlapFrames,
            ["sol_tau"] = SolTau,
            ["sol_start_percent"] = SolStartPercent,
            ["audio_strength"] = AudioStrength,
            ["ref_frame_index"] = RefFrameIndex,
            ["ref_mask_frame_range"] = RefMaskFrameRange,
            ["video_frame_offset"] = VideoFrameOffset,
            ["dry_run"] = DryRun
        };
        if (ImagePath is not null) d["image_path"] = ImagePath;
        if (AudioPath is not null) d["audio_path"] = AudioPath;
        if (Audio2Path is not null) d["audio2_path"] = Audio2Path;
        if (Audio3Path is not null) d["audio3_path"] = Audio3Path;
        if (Mask1Path is not null) d["mask_1_path"] = Mask1Path;
        if (Mask2Path is not null) d["mask_2_path"] = Mask2Path;
        if (Mask3Path is not null) d["mask_3_path"] = Mask3Path;
        if (Prompt is not null) d["prompt"] = Prompt;
        if (LongCatCache is not null) d["longcat_cache"] = LongCatCache;
        if (LongCatCacheDtype is not null) d["longcat_cache_dtype"] = LongCatCacheDtype;
        if (SolDenseBlocks is not null) d["sol_dense_blocks"] = SolDenseBlocks;
        if (SolMinTokens is int smt) d["sol_min_tokens"] = smt;
        if (DmdLoraStrength is double dmd) d["dmd_lora_strength"] = dmd;
        if (OpsdLoraStrength is double opsd) d["opsd_lora_strength"] = opsd;
        if (Speakers is int sp) d["speakers"] = sp;
        if (BaseVideoPath is not null) d["base_video_path"] = BaseVideoPath;
        if (FaceCachePath is not null) d["face_cache_path"] = FaceCachePath;
        if (OutputPath is not null) d["output_path"] = OutputPath;
        if (DitLayers is int dl) d["dit_layers"] = dl;
        if (Fps is int fps) d["fps"] = fps;
        if (SegmentFrames is int sf) d["segment_frames"] = sf;
        if (TextMaxLen is int tl) d["text_max_len"] = tl;
        return JsonSerializer.Serialize(d, LcatRuntimeOptions.JsonOpts);
    }
}

/// <summary>Result returned by <c>LcatRuntime.Generate</c>.</summary>
public sealed class LcatGenerateResult
{
    [JsonPropertyName("status")] public string Status { get; set; } = "";
    [JsonPropertyName("mode")] public string Mode { get; set; } = "";
    [JsonPropertyName("output")] public string Output { get; set; } = "";
    [JsonPropertyName("width")] public int Width { get; set; }
    [JsonPropertyName("height")] public int Height { get; set; }
    [JsonPropertyName("seed")] public long Seed { get; set; }
    [JsonPropertyName("elapsed_ms")] public double ElapsedMs { get; set; }
    [JsonPropertyName("bytes")] public long Bytes { get; set; }
    [JsonPropertyName("content_type")] public string ContentType { get; set; } = "";
    [JsonPropertyName("dry_run")] public bool DryRun { get; set; }
    [JsonPropertyName("stages")] public List<LcatStage> Stages { get; set; } = new();
    [JsonPropertyName("todo")] public List<LcatTodo> Todo { get; set; } = new();

    [JsonIgnore] public string RawJson { get; private set; } = "";

    public static LcatGenerateResult Parse(string json)
    {
        var result = JsonSerializer.Deserialize<LcatGenerateResult>(json, JsonOpts)
                     ?? throw new LcatRuntimeException("empty generate result");
        result.RawJson = json;
        return result;
    }

    internal static readonly JsonSerializerOptions JsonOpts = new()
    {
        PropertyNameCaseInsensitive = true,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull
    };
}

public sealed class LcatStage
{
    [JsonPropertyName("phase")] public string Phase { get; set; } = "";
    [JsonPropertyName("label")] public string Label { get; set; } = "";
    [JsonPropertyName("weight")] public double Weight { get; set; }
    [JsonPropertyName("engine_call")] public string EngineCall { get; set; } = "";
    [JsonPropertyName("params")] public JsonElement Params { get; set; }
}

public sealed class LcatTodo
{
    [JsonPropertyName("op")] public string Op { get; set; } = "";
    [JsonPropertyName("why")] public string Why { get; set; } = "";
}

/// <summary>A progress update from a native stage callback.</summary>
public readonly record struct LcatProgress(string Phase, int Completed, int Total)
{
    public double Fraction => Total > 0
        ? Math.Clamp(Completed / (double)Total, 0.0, 1.0)
        : 0.0;
}

/// <summary>ffprobe result (kept as raw JSON so callers can pick fields).</summary>
public sealed record LcatMediaInfo(string RawJson);
