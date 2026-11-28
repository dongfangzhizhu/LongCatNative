using System.Collections.Concurrent;
using System.Threading.Channels;
using LongCatNetRuntime;

namespace LongCatNetRuntime.WebUI;

/// <summary>
/// Single-consumer job queue with progress aggregation and cancellation,
/// mirroring the h3-dotnet-runtime JobManager pattern but adapted to the
/// four LongCat modes and native stage phases.
/// </summary>
public sealed class JobManager : IDisposable
{
    private sealed class Job
    {
        public required JobView View { get; init; }
        public required GenerateApiRequest ApiRequest { get; init; }
        public required CancellationTokenSource Cts { get; init; }
        public double StageFraction;
        public double Overall;
        public long StartedMs;
    }

    private readonly Channel<Job> _queue = Channel.CreateUnbounded<Job>(
        new UnboundedChannelOptions { SingleReader = true, SingleWriter = false });
    private readonly ConcurrentDictionary<string, Job> _jobs = new();
    private readonly RuntimeHost _host;
    private readonly WebUiOptions _options;
    private readonly HistoryStore _history;
    private readonly CancellationTokenSource _shutdown = new();
    private readonly Task _worker;
    private readonly object _overallGate = new();
    private double _overallHighWater;

    public JobManager(RuntimeHost host, WebUiOptions options, HistoryStore history)
    {
        _host = host; _options = options; _history = history;
        _worker = Task.Factory.StartNew(WorkerLoopAsync, CancellationToken.None,
            TaskCreationOptions.LongRunning | TaskCreationOptions.DenyChildAttach,
            TaskScheduler.Default).Unwrap();
    }

    public JobView Submit(GenerateApiRequest req)
    {
        if (string.IsNullOrWhiteSpace(req.Mode)) throw new ArgumentException("mode is required");
        if (req.Width < 64 || req.Height < 64 || req.Width > 2048 || req.Height > 2048)
            throw new ArgumentException("width/height out of range (64..2048)");

        string id = Guid.NewGuid().ToString("N")[..10];
        var job = new Job
        {
            View = new JobView
            {
                Id = id, Status = "queued", Mode = req.Mode, Request = req,
                CreatedAt = DateTime.UtcNow.ToString("O"),
                Log = [$"[{DateTime.Now:HH:mm:ss}] Job queued ({req.Mode}, {req.Width}×{req.Height})"]
            },
            ApiRequest = req,
            Cts = new CancellationTokenSource()
        };
        _jobs[id] = job;
        _history.Add(job.View);
        _queue.Writer.TryWrite(job);
        return job.View;
    }

    public JobView? Get(string idOrPrefix)
    {
        if (_jobs.TryGetValue(idOrPrefix, out var exact)) return Clone(exact);
        var matches = _jobs.Values.Where(j => j.View.Id.StartsWith(idOrPrefix, StringComparison.OrdinalIgnoreCase)).ToList();
        return matches.Count == 1 ? Clone(matches[0]) : null;
    }

    public List<JobView> List() => _jobs.Values.OrderByDescending(j => j.View.CreatedAt).Select(Clone).ToList();

    public bool Cancel(string idOrPrefix)
    {
        Job? job = null;
        if (!_jobs.TryGetValue(idOrPrefix, out job))
        {
            var matches = _jobs.Values.Where(j => j.View.Id.StartsWith(idOrPrefix, StringComparison.OrdinalIgnoreCase)).ToList();
            if (matches.Count == 1) job = matches[0];
        }
        if (job is null) return false;
        job.Cts.Cancel();
        lock (job) if (job.View.Status == "queued") job.View.Status = "cancelled";
        return true;
    }

    private static JobView Clone(Job j)
    {
        lock (j)
        {
            return new JobView
            {
                Id = j.View.Id, Status = j.View.Status, Mode = j.View.Mode,
                Request = j.View.Request, CreatedAt = j.View.CreatedAt,
                StartedAt = j.View.StartedAt, FinishedAt = j.View.FinishedAt,
                Progress = j.View.Progress, Result = j.View.Result, Error = j.View.Error,
                VideoUrl = j.View.VideoUrl, Log = [.. j.View.Log],
                QueuePosition = j.View.QueuePosition
            };
        }
    }

    private async Task WorkerLoopAsync()
    {
        await foreach (var job in _queue.Reader.ReadAllAsync(_shutdown.Token))
        {
            try { await RunJob(job); }
            catch (OperationCanceledException) { Finish(job, "cancelled", "Cancelled"); }
            catch (Exception ex) { Finish(job, "failed", ex.Message); }
        }
    }

    private async Task RunJob(Job job)
    {
        var req = job.ApiRequest;
        string outDir = Path.Combine(_options.OutputDir, job.View.Id);
        Directory.CreateDirectory(outDir);
        string output = Path.Combine(outDir, "result.mp4");
        job.StartedMs = Environment.TickCount64;

        lock (job)
        {
            job.View.Status = "running";
            job.View.StartedAt = DateTime.UtcNow.ToString("O");
            job.View.QueuePosition = 0;
            Log(job, $"Started [{req.Mode}] {req.Width}×{req.Height}, seed={req.Seed}");
        }
        _history.Update(job.View.Id, "running", null);

        var progress = new Progress<LcatProgress>(p =>
        {
            double stageFrac = Math.Clamp(p.Fraction, 0, 1);
            job.StageFraction = stageFrac;
            double stageWeight = 1.0; // native emits phases sequentially; overall = monotonic max
            double candidate = stageFrac * stageWeight;
            lock (_overallGate)
            {
                if (candidate > _overallHighWater) _overallHighWater = candidate;
            }
            long elapsed = Environment.TickCount64 - job.StartedMs;
            long? eta = candidate > 0.02 ? (long)(elapsed / candidate * (1 - candidate)) : null;
            lock (job)
            {
                job.Overall = Math.Max(job.Overall, Math.Min(_overallHighWater, 0.999));
                job.View.Progress = new JobProgressView
                {
                    Phase = p.Phase, Completed = p.Completed, Total = p.Total,
                    Fraction = stageFrac, Overall = job.Overall,
                    ElapsedMs = elapsed, EtaMs = eta
                };
                if (p.Completed == 100) Log(job, $"Stage completed: {p.Phase}");
            }
        });

        var nativeReq = req.ToNative(output);
        // Native Generate blocks on its internal thread; hop to a task so the
        // single consumer loop stays responsive to cancellation/shutdown.
        LcatGenerateResult result = await Task.Run(
            () => _host.Generate(nativeReq, progress, job.Cts.Token), job.Cts.Token);

        lock (job)
        {
            job.View.Status = "completed";
            job.View.FinishedAt = DateTime.UtcNow.ToString("O");
            job.View.Result = result;
            job.View.Progress = new JobProgressView { Phase = "done", Completed = 100, Total = 100, Fraction = 1, Overall = 1, ElapsedMs = Environment.TickCount64 - job.StartedMs };
            job.View.VideoUrl = result.DryRun ? null : $"/files/outputs/{job.View.Id}/{Path.GetFileName(result.Output)}";
            Log(job, result.DryRun
                ? $"Plan generated (dry-run, {result.Stages.Count} stages); no video written"
                : $"Completed: {result.Output}");
        }
        _history.Update(job.View.Id, "completed", job.View.VideoUrl);
    }

    private static void Log(Job job, string message)
    {
        job.View.Log.Add($"[{DateTime.Now:HH:mm:ss}] {message}");
        if (job.View.Log.Count > 200) job.View.Log.RemoveAt(0);
    }

    private void Finish(Job job, string status, string message)
    {
        lock (job)
        {
            job.View.Status = status;
            job.View.Error = message;
            job.View.FinishedAt = DateTime.UtcNow.ToString("O");
            Log(job, message);
        }
        _history.Update(job.View.Id, status, null);
    }

    public void Dispose()
    {
        _shutdown.Cancel();
        try { _worker.Wait(TimeSpan.FromSeconds(2)); } catch { /* best effort */ }
        foreach (var job in _jobs.Values) job.Cts.Dispose();
    }
}
