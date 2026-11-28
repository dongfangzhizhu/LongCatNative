namespace LongCatNetRuntime.WebUI;

/// <summary>All WebUI paths/knobs, configurable via appsettings.json or CLI.</summary>
public sealed class WebUiOptions
{
    public string Host { get; set; } = "127.0.0.1";
    public int Port { get; set; } = 7868;
    public string WorkDir { get; set; } = "work";
    public string ModelDir { get; set; } = "";
    public string MuseTalkDir { get; set; } = "";
    public string Ffmpeg { get; set; } = "ffmpeg";
    public bool Verbose { get; set; }
    public bool DryRunDefault { get; set; } = false;  // real generation by default; opt-in plan-only
    public bool PreferBypassLora { get; set; } = true;

    public string UploadDir => Path.Combine(WorkDir, "uploads");
    public string OutputDir => Path.Combine(WorkDir, "outputs");
    public string HistoryPath => Path.Combine(WorkDir, "history.json");

    public static readonly string[] Modes =
    [
        "premium", "sol", "lowres_sr", "schema_a"
    ];

    public static readonly (string Label, int W, int H)[] Resolutions =
    [
        ("480×832 Portrait (Default)", 480, 832),
        ("832×480 Landscape", 832, 480),
        ("768×512 Landscape", 768, 512),
        ("512×768 Portrait", 512, 768),
        ("384×672 Portrait (Fast)", 384, 672),
        ("672×384 Landscape (Fast)", 672, 384)
    ];
}
