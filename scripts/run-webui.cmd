@echo off
chcp 65001 >nul
setlocal
pushd "%~dp0.."
set ROOT=%CD%
if not exist "dotnet\src\LongCatNetRuntime.WebUI\bin\Release\net8.0\LongCatNetRuntime.WebUI.exe" (
  echo WebUI not built. Run scripts\build.cmd first.
  popd & exit /b 1
)
cd /d "dotnet\src\LongCatNetRuntime.WebUI\bin\Release\net8.0"
rem Real generation needs the CUDA kernel build (Whisper/MuseTalk/VAE all use it).
rem dist\win-x64 is the CPU-only drop used by build-native.cmd, so prefer the CUDA
rem drop when it exists and only fall back to CPU-only otherwise.
if exist "%ROOT%\dist\win-x64-cuda\lcatrt.dll" (
  set LCATRT_NATIVE_DIR=%ROOT%\dist\win-x64-cuda
  echo [INFO] native library: dist\win-x64-cuda ^(CUDA^)
) else (
  set LCATRT_NATIVE_DIR=%ROOT%\dist\win-x64
  echo [WARN] CUDA native library not found, using CPU-only dist\win-x64
  echo [WARN] real generation will fail; run scripts\build-native-cuda.cmd first
)
LongCatNetRuntime.WebUI.exe --port 7868 --work-dir "%ROOT%\work" %*
popd
