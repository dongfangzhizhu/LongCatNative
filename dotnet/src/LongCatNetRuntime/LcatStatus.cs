namespace LongCatNetRuntime;

/// <summary>Mirror of the native <c>lcatrt_status</c> enum.</summary>
public enum LcatStatus
{
    Ok = 0,
    InvalidArgument = -1,
    InvalidJson = -2,
    Model = -3,
    Device = -4,
    Generate = -5,
    Busy = -6,
    Cancelled = -7,
    OutOfMemory = -8,
    Unsupported = -9,
    Thread = -10,
    Ffmpeg = -11
}

/// <summary>Exception thrown for any non-OK native status.</summary>
public sealed class LcatRuntimeException : Exception
{
    public LcatStatus Status { get; }

    public LcatRuntimeException(LcatStatus status, string message)
        : base($"{message} (lcatrt status {(int)status}: {status})") => Status = status;

    public LcatRuntimeException(string message) : base(message) => Status = LcatStatus.Ok;
}
