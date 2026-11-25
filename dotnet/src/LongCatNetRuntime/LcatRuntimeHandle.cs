using Microsoft.Win32.SafeHandles;

namespace LongCatNetRuntime;

/// <summary>Owns the native <c>lcatrt_handle</c>.</summary>
internal sealed class LcatRuntimeHandle : SafeHandleZeroOrMinusOneIsInvalid
{
    internal LcatRuntimeHandle() : base(ownsHandle: true) { }
    internal LcatRuntimeHandle(nint handle) : base(ownsHandle: true) => SetHandle(handle);

    protected override bool ReleaseHandle()
    {
        NativeMethods.Destroy(handle);
        return true;
    }
}
