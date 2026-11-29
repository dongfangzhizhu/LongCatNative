using System.Text.Json;
using LongCatNetRuntime;
using LongCatNetRuntime.WebUI;
using Microsoft.AspNetCore.StaticFiles;
using Microsoft.Extensions.FileProviders;

// Resolve paths relative to the application so the UI starts from any CWD.
AppContext.SetSwitch("System.Globalization.Invariant", false);
string baseDir = AppContext.BaseDirectory;
var options = new WebUiOptions();
if (!Path.IsPathRooted(options.WorkDir))
    options.WorkDir = Path.Combine(baseDir, options.WorkDir);
Directory.CreateDirectory(options.WorkDir);
Directory.CreateDirectory(options.UploadDir);
Directory.CreateDirectory(options.OutputDir);

var builder = WebApplication.CreateBuilder(new WebApplicationOptions
{
    Args = args,
    ContentRootPath = baseDir,
    WebRootPath = Path.Combine(baseDir, "wwwroot")
});

// CLI switches mirror the reference project (--port / --host / --model-dir ...).
var mappings = new Dictionary<string, string>
{
    ["--port"] = "WebUI:Port", ["--host"] = "WebUI:Host",
    ["--model-dir"] = "WebUI:ModelDir", ["--musetalk-dir"] = "WebUI:MuseTalkDir",
    ["--work-dir"] = "WebUI:WorkDir", ["--ffmpeg"] = "WebUI:Ffmpeg",
    ["--verbose"] = "WebUI:Verbose"
};
builder.Configuration.AddCommandLine(args, mappings);
builder.Configuration.GetSection("WebUI").Bind(options);

if (!Path.IsPathRooted(options.WorkDir))
    options.WorkDir = Path.Combine(baseDir, options.WorkDir);
Directory.CreateDirectory(options.WorkDir);
Directory.CreateDirectory(options.UploadDir);
Directory.CreateDirectory(options.OutputDir);

// Fail loud instead of surprising the user at Generate time: without the CUDA
// build every real generation aborts with lcatrt status -5.
try
{
    using var buildDoc = JsonDocument.Parse(LcatRuntime.BuildInfoJson);
    var root = buildDoc.RootElement;
    bool cudaBuild = root.TryGetProperty("cuda_build", out var cb) && cb.GetBoolean();
    bool kernels = root.TryGetProperty("kernels_available", out var kv) && kv.GetBoolean();
    if (!cudaBuild || !kernels)
    {
        Console.Error.WriteLine("[WARN] the loaded native library has no compiled CUDA kernels;");
        Console.Error.WriteLine("[WARN] real generation will fail with lcatrt status -5.");
        Console.Error.WriteLine("[WARN] fix: scripts\\build-native-cuda.cmd, then set LCATRT_NATIVE_DIR");
        Console.Error.WriteLine("[WARN] to the dist\\win-x64-cuda folder (or copy lcatrt.dll next to this exe).");
    }
}
catch (Exception ex) { Console.Error.WriteLine($"[WARN] native library probe failed: {ex.Message}"); }

builder.WebHost.UseUrls($"http://{options.Host}:{options.Port}");
builder.WebHost.ConfigureKestrel(k => k.Limits.MaxRequestBodySize = 512L * 1024 * 1024);
builder.Services.ConfigureHttpJsonOptions(o =>
    o.SerializerOptions.DefaultIgnoreCondition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull);

var runtimeHost = new RuntimeHost(options);
var history = new HistoryStore(options);
var jobs = new JobManager(runtimeHost, options, history);
builder.Services.AddSingleton(options);
builder.Services.AddSingleton(runtimeHost);
builder.Services.AddSingleton(history);
builder.Services.AddSingleton(jobs);

var app = builder.Build();
app.UseDefaultFiles();
app.UseStaticFiles();

// Serve generated outputs and uploaded assets from the work directory.
var outputProvider = new PhysicalFileProvider(options.OutputDir) { UseActivePolling = true };
var uploadProvider = new PhysicalFileProvider(options.UploadDir) { UseActivePolling = true };
app.UseStaticFiles(new StaticFileOptions
{
    FileProvider = outputProvider, RequestPath = "/files/outputs",
    ContentTypeProvider = new FileExtensionContentTypeProvider()
});
app.UseStaticFiles(new StaticFileOptions
{
    FileProvider = uploadProvider, RequestPath = "/files/uploads",
    ContentTypeProvider = new FileExtensionContentTypeProvider()
});

app.Lifetime.ApplicationStopping.Register(() => { jobs.Dispose(); runtimeHost.Dispose(); });

JsonElement ParseObj(object json) => JsonDocument.Parse((string)json).RootElement.Clone();

app.MapGet("/api/health", () => Results.Ok(new { status = "ok", at = DateTime.UtcNow }));

app.MapGet("/api/config", () =>
{
    using var build = JsonDocument.Parse(LcatRuntime.BuildInfoJson);
    bool kernels = build.RootElement.TryGetProperty("kernels_available", out var k) && k.GetBoolean();
    return Results.Ok(new ConfigResponse
    {
        Version = LcatRuntime.Version,
        Abi = LcatRuntime.AbiVersion,
        Modes = WebUiOptions.Modes,
        Resolutions = WebUiOptions.Resolutions.Select(r => new { label = r.Label, width = r.W, height = r.H }).ToArray(),
        DryRunDefault = options.DryRunDefault,
        EngineKernelsAvailable = kernels,
        KernelSelftest = JsonDocument.Parse(LcatRuntime.KernelSelftestJson).RootElement.Clone(),
        CudaInfo = JsonDocument.Parse(LcatRuntime.CudaInfoJson).RootElement.Clone()
    });
});

app.MapGet("/api/status", () =>
{
    try
    {
        return Results.Ok(new StatusResponse
        {
            Device = ParseObj(runtimeHost.DeviceJson),
            Models = ParseObj(runtimeHost.ModelsJson),
            Pipeline = ParseObj(runtimeHost.PipelineJson),
            Busy = jobs.List().Any(j => j.Status == "running" || j.Status == "queued")
        });
    }
    catch (Exception ex) { return Results.Problem(ex.Message); }
});

app.MapPost("/api/generate", (GenerateApiRequest req, JobManager mgr) =>
{
    try
    {
        var job = mgr.Submit(req);
        return Results.Accepted($"/api/jobs/{job.Id}", job);
    }
    catch (ArgumentException ex) { return Results.BadRequest(new { error = ex.Message }); }
});

app.MapGet("/api/jobs", (JobManager mgr) => Results.Ok(mgr.List()));

app.MapGet("/api/jobs/{id}", (string id, JobManager mgr) =>
    mgr.Get(id) is { } job ? Results.Ok(job) : Results.NotFound(new { error = "job not found" }));

app.MapPost("/api/jobs/{id}/cancel", (string id, JobManager mgr) =>
    mgr.Cancel(id) ? Results.Ok(new { cancelled = true }) : Results.NotFound(new { error = "job not found" }));

app.MapGet("/api/history", (HistoryStore h) => Results.Ok(h.List()));

app.MapPost("/api/upload", async (IFormFile file, WebUiOptions opt) =>
{
    if (file is null || file.Length == 0) return Results.BadRequest(new { error = "empty file" });
    if (file.Length > 512L * 1024 * 1024) return Results.BadRequest(new { error = "file too large (512 MB max)" });
    try
    {
        Directory.CreateDirectory(opt.UploadDir);
        string name = $"{Guid.NewGuid():N}"[..8] + "_" + Path.GetFileName(file.FileName);
        string path = Path.Combine(opt.UploadDir, name);
        await using (var stream = File.Create(path)) await file.CopyToAsync(stream);
        return Results.Ok(new UploadResponse
        {
            Path = path, Name = file.FileName, Size = file.Length,
            Url = $"/files/uploads/{Uri.EscapeDataString(name)}"
        });
    }
    catch (Exception ex)
    {
        return Results.Problem($"upload failed: {ex.GetType().Name}: {ex.Message}",
                               statusCode: StatusCodes.Status500InternalServerError);
    }
}).DisableAntiforgery();

app.MapPost("/api/preload", (RuntimeHost host) =>
{
    var t = System.Diagnostics.Stopwatch.StartNew();
    _ = host.ModelsJson; _ = host.DeviceJson;
    return Results.Ok(new { elapsedMs = t.ElapsedMilliseconds });
});

app.MapPost("/api/model/refresh", (RuntimeHost host) =>
{
    try
    {
        using var doc = JsonDocument.Parse(host.ModelsJson);
        var root = doc.RootElement;
        return Results.Ok(new
        {
            usable = root.TryGetProperty("core_ready", out var c) && c.GetBoolean(),
            loraReady = root.TryGetProperty("lora_ready", out var l) && l.GetBoolean(),
            srReady = root.TryGetProperty("sr_ready", out var s) && s.GetBoolean(),
            musetalkReady = root.TryGetProperty("musetalk_ready", out var m) && m.GetBoolean()
        });
    }
    catch (Exception ex) { return Results.Ok(new { usable = false, error = ex.Message }); }
});

app.MapPost("/api/tensor/info", async (HttpContext ctx, RuntimeHost host) =>
{
    try
    {
        using var doc = await JsonDocument.ParseAsync(ctx.Request.Body);
        var body = doc.RootElement;
        string? path = body.TryGetProperty("path", out var p) ? p.GetString() : null;
        string? tensor = body.TryGetProperty("tensor", out var t) ? t.GetString() : null;
        if (string.IsNullOrWhiteSpace(path)) return Results.BadRequest(new { error = "path required" });
        return Results.Ok(JsonDocument.Parse(host.TensorInfo(path!, tensor).RawJson).RootElement);
    }
    catch (Exception ex) { return Results.BadRequest(new { error = ex.Message }); }
});

app.MapPost("/api/media/probe", async (HttpContext ctx, RuntimeHost host) =>
{
    try
    {
        using var doc = await JsonDocument.ParseAsync(ctx.Request.Body);
        var body = doc.RootElement;
        string? path = body.TryGetProperty("path", out var p) ? p.GetString() : null;
        if (string.IsNullOrWhiteSpace(path)) return Results.BadRequest(new { error = "path required" });
        return Results.Ok(JsonDocument.Parse(host.Probe(path).RawJson).RootElement);
    }
    catch (Exception ex) { return Results.BadRequest(new { error = ex.Message }); }
});

app.MapPost("/api/text/encode", async (HttpContext ctx, RuntimeHost host, WebUiOptions opt) =>
{
    try
    {
        using var doc = await JsonDocument.ParseAsync(ctx.Request.Body);
        var body = doc.RootElement;
        string text = body.TryGetProperty("text", out var t) ? t.GetString() ?? "" : "";
        if (string.IsNullOrWhiteSpace(text)) return Results.BadRequest(new { error = "text required" });
        string model = body.TryGetProperty("model", out var m) && m.ValueKind == JsonValueKind.String && !string.IsNullOrWhiteSpace(m.GetString())
            ? m.GetString()!
            : Path.Combine(string.IsNullOrWhiteSpace(opt.ModelDir) ? "C:/AI_Models/LongCat" : opt.ModelDir,
                           "text_encoders/umt5_xxl_int8_convrot.safetensors");
        int maxLen = body.TryGetProperty("maxLen", out var l) && l.TryGetInt32(out int n) ? n : 512;
        return Results.Ok(await Task.Run(() => host.EncodeText(model, text, maxLen)));
    }
    catch (Exception ex) { return Results.BadRequest(new { error = ex.Message }); }
});

// D8: M2 encoder self-test with numeric alignment report. Runs on a background
// thread (a full 24-layer encode takes seconds) and returns statistics only.
app.MapPost("/api/text/selftest", async (TextSelftestRequest req, RuntimeHost host, WebUiOptions opt) =>
{
    try
    {
        string text = string.IsNullOrWhiteSpace(req.Text)
            ? "a smiling woman in a red dress, cinematic lighting" : req.Text!;
        string model = string.IsNullOrWhiteSpace(req.Model)
            ? Path.Combine(string.IsNullOrWhiteSpace(opt.ModelDir) ? "C:/AI_Models/LongCat" : opt.ModelDir,
                           "text_encoders/umt5_xxl_int8_convrot.safetensors")
            : req.Model!;
        int maxLen = req.MaxLen < 2 ? 512 : req.MaxLen;
        string? reference = string.IsNullOrWhiteSpace(req.ReferencePath) ? null : req.ReferencePath;
        return Results.Ok(await Task.Run(() => host.TextSelftest(model, text, maxLen, reference)));
    }
    catch (Exception ex) { return Results.BadRequest(new { error = ex.Message }); }
});

Console.WriteLine($"LongCatNative WebUI -> http://{options.Host}:{options.Port}/");
Console.WriteLine($"  workdir : {options.WorkDir}");
Console.WriteLine($"  modeldir: {options.ModelDir} (native auto-discovers the rest)");
Console.WriteLine($"  dry-run : {options.DryRunDefault} (real generation by default; plan-only is opt-in)");

app.Run();
