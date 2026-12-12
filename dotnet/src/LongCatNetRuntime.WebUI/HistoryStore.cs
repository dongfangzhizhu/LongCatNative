using System.Text.Json;

namespace LongCatNetRuntime.WebUI;

/// <summary>Append-only job history persisted as JSON (best effort).</summary>
public sealed class HistoryStore
{
    private readonly string _path;
    private readonly List<JobSummary> _items = [];
    private readonly object _gate = new();

    public HistoryStore(WebUiOptions options)
    {
        _path = options.HistoryPath;
        Directory.CreateDirectory(Path.GetDirectoryName(_path)!);
        if (File.Exists(_path))
        {
            try
            {
                var loaded = JsonSerializer.Deserialize<List<JobSummary>>(File.ReadAllText(_path));
                if (loaded is not null) _items.AddRange(loaded);
            }
            catch { /* corrupt history: start fresh */ }
        }
    }

    public void Add(JobView job)
    {
        lock (_gate)
        {
            _items.Insert(0, new JobSummary
            {
                Id = job.Id, Status = job.Status, Mode = job.Mode,
                CreatedAt = job.CreatedAt, VideoUrl = job.VideoUrl
            });
            if (_items.Count > 60) _items.RemoveRange(60, _items.Count - 60);
            Save();
        }
    }

    public void Update(string id, string status, string? videoUrl, string? error = null)
    {
        lock (_gate)
        {
            var item = _items.FirstOrDefault(x => x.Id == id);
            if (item is not null) { item.Status = status; item.VideoUrl = videoUrl; item.Error = error; Save(); }
        }
    }

    public List<JobSummary> List()
    {
        lock (_gate) return [.. _items];
    }

    private void Save()
    {
        try { File.WriteAllText(_path, JsonSerializer.Serialize(_items)); }
        catch { /* history is non-critical */ }
    }
}
