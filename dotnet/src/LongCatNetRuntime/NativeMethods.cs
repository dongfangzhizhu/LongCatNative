using System.Reflection;
using System.Runtime.InteropServices;

namespace LongCatNetRuntime;

/// <summary>Raw C ABI bindings. All entry points are cdecl + UTF-8, matching include/lcatrt.h.</summary>
internal static class NativeMethods
{
    private const string Library = "lcatrt";

    static NativeMethods() => NativeLibrary.SetDllImportResolver(typeof(NativeMethods).Assembly, ResolveLibrary);

    /// <summary>
    /// Locate lcatrt.dll / liblcatrt.so. Search order:
    /// LCATRT_NATIVE_DIR → app base → runtimes/&lt;rid&gt;/native → dist/&lt;rid&gt;-cuda → dist/&lt;rid&gt; in parents
    /// → CWD → OS loader. Throws with every attempted path listed on failure.
    /// </summary>
    private static nint ResolveLibrary(string name, Assembly asm, DllImportSearchPath? searchPath)
    {
        if (name != Library) return nint.Zero;
        string file = OperatingSystem.IsWindows() ? "lcatrt.dll" : "liblcatrt.so";
        var tried = new List<string>();

        nint Try(string? path)
        {
            if (string.IsNullOrEmpty(path)) return nint.Zero;
            tried.Add(path);
            try { return NativeLibrary.TryLoad(path, out nint h) ? h : nint.Zero; }
            catch (DllNotFoundException) { return nint.Zero; }
            catch (BadImageFormatException) { return nint.Zero; }
        }

        string? explicitDir = Environment.GetEnvironmentVariable("LCATRT_NATIVE_DIR");
        nint handle = Try(explicitDir is null ? null : Path.Combine(explicitDir, file));
        if (handle != nint.Zero) return handle;

        handle = Try(Path.Combine(AppContext.BaseDirectory, file));
        if (handle != nint.Zero) return handle;

        foreach (string rid in Rids)
        {
            handle = Try(Path.Combine(AppContext.BaseDirectory, "runtimes", rid, "native", file));
            if (handle != nint.Zero) return handle;
        }

        DirectoryInfo? dir = new(AppContext.BaseDirectory);
        for (int depth = 0; depth < 8 && dir is not null; depth++, dir = dir.Parent)
            foreach (string rid in Rids)
            {
                // dist\<rid>-cuda holds the build with the CUDA kernels compiled in;
                // dist\<rid> is the CPU-only fallback, which makes Generate() fail with
                // status -5 ("CUDA kernels are not compiled into this build"). Prefer
                // the GPU drop so a missing app-local copy cannot silently degrade.
                handle = Try(Path.Combine(dir.FullName, "dist", rid + "-cuda", file));
                if (handle != nint.Zero) return handle;

                handle = Try(Path.Combine(dir.FullName, "dist", rid, file));
                if (handle != nint.Zero) return handle;
            }

        handle = Try(Path.Combine(Directory.GetCurrentDirectory(), file));
        if (handle != nint.Zero) return handle;

        try { if (NativeLibrary.TryLoad(file, asm, searchPath, out handle)) return handle; }
        catch (DllNotFoundException) { }
        catch (BadImageFormatException) { }

        throw new DllNotFoundException(
            $"cannot load native {file}. Tried:{Environment.NewLine}  " +
            string.Join(Environment.NewLine + "  ", tried) + Environment.NewLine +
            "Set LCATRT_NATIVE_DIR to the directory containing the native library.");
    }

    private static readonly string[] Rids = BuildRids();

    private static string[] BuildRids()
    {
        var rids = new List<string>();
        string current = RuntimeInformation.RuntimeIdentifier;
        if (!string.IsNullOrEmpty(current)) rids.Add(current);
        string arch = RuntimeInformation.ProcessArchitecture switch
        {
            Architecture.X64 => "x64",
            Architecture.Arm64 => "arm64",
            _ => "x64"
        };
        string family = OperatingSystem.IsWindows() ? "win" : OperatingSystem.IsLinux() ? "linux" : "osx";
        rids.Add(family + "-" + arch);
        return rids.Distinct(StringComparer.OrdinalIgnoreCase).ToArray();
    }

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int ProgressCallback(nint phaseUtf8, int completed, int total, nint opaque);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate int FrameCallback(nint frame, nint opaque);

    [StructLayout(LayoutKind.Sequential)]
    internal struct NativeFrame
    {
        public int Width, Height, Stride;
        public nint Rgb;
        public int FrameIndex, FrameCount, StageIndex, StageCount;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct NativeCallbacks
    {
        public nint OnProgress, OnFrame, Opaque;
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl, EntryPoint = "lcatrt_version")]
    internal static extern nint Version();

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl, EntryPoint = "lcatrt_abi_version")]
    internal static extern int AbiVersion();

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl, EntryPoint = "lcatrt_status_text")]
    internal static extern nint StatusText(int status);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl, EntryPoint = "lcatrt_build_info")]
    internal static extern nint BuildInfo();

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl, EntryPoint = "lcatrt_free_string")]
    internal static extern void FreeString(nint text);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl, EntryPoint = "lcatrt_create")]
    internal static extern int Create(
        [MarshalAs(UnmanagedType.LPUTF8Str)] string? optionsJson,
        out nint handle, nint errorBuffer, nuint errorSize);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl, EntryPoint = "lcatrt_destroy")]
    internal static extern void Destroy(nint handle);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl, EntryPoint = "lcatrt_last_error")]
    internal static extern nint LastError(nint handle);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl, EntryPoint = "lcatrt_device_info")]
    internal static extern nint DeviceInfo(nint handle);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl, EntryPoint = "lcatrt_model_info")]
    internal static extern nint ModelInfo(nint handle);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl, EntryPoint = "lcatrt_pipeline_info")]
    internal static extern nint PipelineInfo(nint handle);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl, EntryPoint = "lcatrt_generate")]
    internal static extern int Generate(nint handle,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string requestJson,
        ref NativeCallbacks callbacks, out nint outJson);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl, EntryPoint = "lcatrt_cancel")]
    internal static extern int Cancel(nint handle);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl, EntryPoint = "lcatrt_is_cancelled")]
    internal static extern int IsCancelled(nint handle);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl, EntryPoint = "lcatrt_probe_media")]
    internal static extern int ProbeMedia(nint handle,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string path, out nint outJson);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl, EntryPoint = "lcatrt_trim_audio")]
    internal static extern int TrimAudio(nint handle,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string input,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string output,
        double seconds, nint errorBuffer, nuint errorSize);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl, EntryPoint = "lcatrt_write_mp4")]
    internal static extern int WriteMp4(nint handle,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string outputPath,
        [In] float[] rgbF32, int frames, int width, int height, int fps,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string? audioPath,
        nint errorBuffer, nuint errorSize);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl, EntryPoint = "lcatrt_kernel_selftest")]
    internal static extern nint KernelSelftest();

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl, EntryPoint = "lcatrt_cuda_info")]
    internal static extern nint CudaInfo();

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl, EntryPoint = "lcatrt_tensor_info")]
    internal static extern int TensorInfo(
        [MarshalAs(UnmanagedType.LPUTF8Str)] string path,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string? tensorName,
        out nint outJson);

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl, EntryPoint = "lcatrt_encode_text")]
    internal static extern int EncodeText(
        [MarshalAs(UnmanagedType.LPUTF8Str)] string modelPath,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string text,
        int maxLen, nint outFloats, nint errorBuffer, nuint errorSize);

    internal static string ReadString(nint p) => p == nint.Zero ? "" : Marshal.PtrToStringUTF8(p) ?? "";

    internal static string? TakeString(nint p)
    {
        if (p == nint.Zero) return null;
        try { return Marshal.PtrToStringUTF8(p); }
        finally { FreeString(p); }
    }
}
