using System.Runtime.InteropServices;
using System.Text.Json;

namespace LongCatNetRuntime;

/// <summary>
/// Managed entry point for the Python-free LongCat native runtime. One
/// instance owns one engine context; calls on the same instance are serialized
/// by the native layer.
/// </summary>
public sealed class LcatRuntime : IDisposable
{
    private readonly LcatRuntimeHandle _handle;
    private int _disposed;

    private LcatRuntime(LcatRuntimeHandle handle) => _handle = handle;

    public static string Version => NativeMethods.ReadString(NativeMethods.Version());
    public static int AbiVersion => NativeMethods.AbiVersion();
    public static string BuildInfoJson => NativeMethods.TakeString(NativeMethods.BuildInfo()) ?? "{}";

    /// <summary>Initialize the native runtime and discover model weights.</summary>
    public static LcatRuntime Create(LcatRuntimeOptions? options = null)
    {
        if (AbiVersion != 1)
            throw new LcatRuntimeException($"native lcatrt ABI {AbiVersion} is incompatible (expected 1)");

        nint errorBuffer = Marshal.AllocHGlobal(1024);
        try
        {
            Marshal.WriteByte(errorBuffer, 0, 0);
            int status = NativeMethods.Create(options?.ToJson() ?? "{}",
                out nint handle, errorBuffer, 1024);
            if (status != 0)
                throw new LcatRuntimeException((LcatStatus)status,
                    Marshal.PtrToStringUTF8(errorBuffer) ?? "unknown error");
            return new LcatRuntime(new LcatRuntimeHandle(handle));
        }
        finally { Marshal.FreeHGlobal(errorBuffer); }
    }

    public string DeviceInfoJson =>
        NativeMethods.TakeString(NativeMethods.DeviceInfo(Handle)) ?? "{}";

    public string ModelInfoJson =>
        NativeMethods.TakeString(NativeMethods.ModelInfo(Handle)) ?? "{}";

    public string PipelineInfoJson =>
        NativeMethods.TakeString(NativeMethods.PipelineInfo(Handle)) ?? "{}";

    /// <summary>Run native operator self-tests; returns a JSON document.</summary>
    public static string KernelSelftestJson =>
        NativeMethods.TakeString(NativeMethods.KernelSelftest()) ?? "{}";

    /// <summary>CUDA compilation/runtime capability; returns a JSON document.</summary>
    public static string CudaInfoJson =>
        NativeMethods.TakeString(NativeMethods.CudaInfo()) ?? "{}";

    /// <summary>Inspect a safetensors file and optionally verify one tensor loads as F32.</summary>
    public LcatMediaInfo TensorInfo(string path, string? tensorName = null)
    {
        int rc = NativeMethods.TensorInfo(path, tensorName, out nint json);
        if (rc != 0) throw new LcatRuntimeException((LcatStatus)rc, NativeMethods.ReadString(NativeMethods.LastError(Handle)));
        return new LcatMediaInfo(NativeMethods.TakeString(json) ?? "{}");
    }

    public LcatMediaInfo ProbeMedia(string path)
    {
        int rc = NativeMethods.ProbeMedia(Handle, path, out nint json);
        if (rc != 0) throw new LcatRuntimeException((LcatStatus)rc, NativeMethods.ReadString(NativeMethods.LastError(Handle)));
        return new LcatMediaInfo(NativeMethods.TakeString(json) ?? "{}");
    }

    public void TrimAudio(string input, string output, double seconds)
    {
        nint errorBuffer = Marshal.AllocHGlobal(1024);
        try
        {
            Marshal.WriteByte(errorBuffer, 0, 0);
            int rc = NativeMethods.TrimAudio(Handle, input, output, seconds, errorBuffer, 1024);
            if (rc != 0)
                throw new LcatRuntimeException((LcatStatus)rc,
                    Marshal.PtrToStringUTF8(errorBuffer) ?? "ffmpeg trim failed");
        }
        finally { Marshal.FreeHGlobal(errorBuffer); }
    }

    /// <summary>Encode [frames,3,height,width] F32 RGB frames into H.264 MP4.</summary>
    public void WriteMp4(string outputPath, float[] rgbF32,
                         int frames, int width, int height, int fps,
                         string? audioPath = null)
    {
        if (rgbF32 is null) throw new ArgumentNullException(nameof(rgbF32));
        int expected = checked(frames * 3 * height * width);
        if (rgbF32.Length < expected)
            throw new ArgumentException($"RGB buffer has {rgbF32.Length} floats, need {expected}", nameof(rgbF32));

        nint errorBuffer = Marshal.AllocHGlobal(1024);
        try
        {
            Marshal.WriteByte(errorBuffer, 0, 0);
            int rc = NativeMethods.WriteMp4(Handle, outputPath, rgbF32,
                frames, width, height, fps, audioPath, errorBuffer, 1024);
            if (rc != 0)
                throw new LcatRuntimeException((LcatStatus)rc,
                    Marshal.PtrToStringUTF8(errorBuffer) ?? "ffmpeg encode failed");
        }
        finally { Marshal.FreeHGlobal(errorBuffer); }
    }

    /// <summary>Encode a prompt with UMT5-XXL into [maxLen, 4096] floats.
    /// This is a long-running CUDA operation; callers should run it off the UI thread.</summary>
    public float[] EncodeText(string modelPath, string text, int maxLen = 512)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelPath);
        ArgumentNullException.ThrowIfNull(text);
        if (maxLen < 2) throw new ArgumentOutOfRangeException(nameof(maxLen));
        const int dim = 4096;
        var result = new float[maxLen * dim];
        nint buffer = Marshal.AllocHGlobal(result.Length * sizeof(float));
        nint errorBuffer = Marshal.AllocHGlobal(1024);
        try
        {
            Marshal.WriteByte(errorBuffer, 0, 0);
            int rc = NativeMethods.EncodeText(modelPath, text, maxLen,
                buffer, errorBuffer, 1024);
            if (rc != 0)
                throw new LcatRuntimeException((LcatStatus)rc,
                    Marshal.PtrToStringUTF8(errorBuffer) ?? "UMT5 encoding failed");
            Marshal.Copy(buffer, result, 0, result.Length);
            return result;
        }
        finally
        {
            Marshal.FreeHGlobal(buffer);
            Marshal.FreeHGlobal(errorBuffer);
        }
    }

    public void Cancel() => Check(NativeMethods.Cancel(Handle));

    public bool IsCancelled => NativeMethods.IsCancelled(Handle) != 0;

    /// <summary>Run generation synchronously. Use GenerateAsync from UI code.</summary>
    public LcatGenerateResult Generate(LcatGenerateRequest request,
        IProgress<LcatProgress>? progress = null,
        CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed != 0, this);
        ArgumentNullException.ThrowIfNull(request);

        NativeMethods.ProgressCallback progressCallback = (phasePtr, completed, total, _) =>
        {
            try
            {
                if (cancellationToken.IsCancellationRequested) return 1;
                progress?.Report(new LcatProgress(NativeMethods.ReadString(phasePtr), completed, total));
                return 0;
            }
            catch { return 0; }  // never let a managed exception cross the native boundary
        };
        NativeMethods.FrameCallback frameCallback = (_, _) => 0;

        var callbacks = new NativeMethods.NativeCallbacks
        {
            OnProgress = Marshal.GetFunctionPointerForDelegate(progressCallback),
            OnFrame = Marshal.GetFunctionPointerForDelegate(frameCallback),
            Opaque = nint.Zero
        };

        using CancellationTokenRegistration reg = cancellationToken.Register(static state =>
        {
            try { ((LcatRuntime)state!).Cancel(); }
            catch (ObjectDisposedException) { }
        }, this);

        bool addRef = false;
        _handle.DangerousAddRef(ref addRef);
        try
        {
            int status = NativeMethods.Generate(Handle, request.ToJson(), ref callbacks, out nint resultPtr);
            GC.KeepAlive(progressCallback);
            GC.KeepAlive(frameCallback);

            if (status != 0)
            {
                string message = NativeMethods.ReadString(NativeMethods.LastError(Handle));
                if (string.IsNullOrEmpty(message)) message = NativeMethods.ReadString(NativeMethods.StatusText(status));
                if (status == (int)LcatStatus.Cancelled)
                    throw new OperationCanceledException(message, cancellationToken);
                throw new LcatRuntimeException((LcatStatus)status, message);
            }
            string json = NativeMethods.TakeString(resultPtr)
                ?? throw new LcatRuntimeException("native library returned no result");
            return LcatGenerateResult.Parse(json);
        }
        finally { if (addRef) _handle.DangerousRelease(); }
    }

    public Task<LcatGenerateResult> GenerateAsync(LcatGenerateRequest request,
        IProgress<LcatProgress>? progress = null,
        CancellationToken cancellationToken = default) =>
        Task.Factory.StartNew(() => Generate(request, progress, cancellationToken),
            cancellationToken,
            TaskCreationOptions.LongRunning | TaskCreationOptions.DenyChildAttach,
            TaskScheduler.Default);

    private nint Handle
    {
        get
        {
            ObjectDisposedException.ThrowIf(_disposed != 0, this);
            return _handle.DangerousGetHandle();
        }
    }

    private void Check(int status)
    {
        if (status == 0) return;
        string message = NativeMethods.ReadString(NativeMethods.LastError(Handle));
        if (string.IsNullOrEmpty(message)) message = NativeMethods.ReadString(NativeMethods.StatusText(status));
        throw new LcatRuntimeException((LcatStatus)status, message);
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _handle.Dispose();
        GC.SuppressFinalize(this);
    }
}
