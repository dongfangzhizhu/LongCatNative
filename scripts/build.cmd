@echo off
chcp 65001 >nul
setlocal
pushd "%~dp0.."
set ROOT=%CD%

call scripts\build-native.cmd
if errorlevel 1 goto :fail

dotnet build dotnet\LongCatNative.sln -c Release
if errorlevel 1 goto :fail

rem Stage the native DLL next to every managed executable that loads it.
rem Prefer the CUDA drop: real generation (Whisper / MuseTalk / VAE / DiT) needs
rem the CUDA kernels, and dist\win-x64 is the CPU-only build.
rem build-cuda\bin is the newest CUDA artifact; dist\win-x64-cuda is the staged copy.
set NATIVE_DIR=dist\win-x64
if exist build-cuda\bin\lcatrt.dll set NATIVE_DIR=build-cuda\bin
if not exist build-cuda\bin\lcatrt.dll if exist dist\win-x64-cuda\lcatrt.dll set NATIVE_DIR=dist\win-x64-cuda
if "%NATIVE_DIR%"=="dist\win-x64" echo [WARN] no CUDA native found; staging the CPU-only build - Generate() will fail with status -5
echo [INFO] staging %NATIVE_DIR%\lcatrt.dll
for %%D in (
  "dotnet\tests\LongCatSmoke\bin\Release\net8.0"
  "dotnet\src\LongCatNetRuntime.WebUI\bin\Release\net8.0"
  "dotnet\src\LongCatNetRuntime.WebUI\bin\Debug\net8.0"
) do (
  if exist %%D copy /Y %NATIVE_DIR%\lcatrt.dll %%D\ >nul
)
echo [OK] full build complete
popd
exit /b 0
:fail
echo [FAIL] build failed
popd
exit /b 1
