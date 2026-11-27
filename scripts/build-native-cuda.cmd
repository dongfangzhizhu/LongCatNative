@echo off
chcp 65001 >nul
setlocal EnableExtensions
pushd "%~dp0.."
set ROOT=%CD%

rem Build lcatrt.dll with MSVC + NVCC so the CUDA kernels are compiled in.
rem This script assembles MSVC/SDK paths directly: it does not call vcvars64
rem (which can be blocked by policy) and it explicitly selects the MSVC rc/mt
rem so a MinGW `rc.exe` earlier on PATH cannot poison CMake's compiler check.

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto :novs
set "VSDIR="
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR goto :novs

set "VCTOOLS="
for /f "delims=" %%d in ('dir /b /ad "%VSDIR%\VC\Tools\MSVC" 2^>nul') do set "VCTOOLS=%VSDIR%\VC\Tools\MSVC\%%d"
if not defined VCTOOLS goto :novs

set "SDKDIR=%ProgramFiles(x86)%\Windows Kits\10"
set "SDKVER="
for /f "delims=" %%v in ('dir /b /ad "%SDKDIR%\Include" 2^>nul') do set "SDKVER=%%v"
if not defined SDKVER goto :nosdk

set "CL_EXE=%VCTOOLS%\bin\Hostx64\x64\cl.exe"
set "RC_EXE=%SDKDIR%\bin\%SDKVER%\x64\rc.exe"
set "MT_EXE=%SDKDIR%\bin\%SDKVER%\x64\mt.exe"
if not exist "%CL_EXE%" goto :novs
if not exist "%RC_EXE%" goto :nosdk

rem CMake cache files are CMake code: backslashes in paths must be normalised.
set "CL_EXE=%CL_EXE:\=/%"
set "RC_EXE=%RC_EXE:\=/%"
set "MT_EXE=%MT_EXE:\=/%"

set "PATH=%VCTOOLS%\bin\Hostx64\x64;%SDKDIR%\bin\%SDKVER%\x64;%PATH%"
set "INCLUDE=%VCTOOLS%\include;%SDKDIR%\Include\%SDKVER%\ucrt;%SDKDIR%\Include\%SDKVER%\um;%SDKDIR%\Include\%SDKVER%\shared;%INCLUDE%"
set "LIB=%VCTOOLS%\lib\x64;%SDKDIR%\Lib\%SDKVER%\ucrt\x64;%SDKDIR%\Lib\%SDKVER%\um\x64;%LIB%"

echo [INFO] MSVC tools: %VCTOOLS%
echo [INFO] Windows SDK: %SDKVER%

if exist build-cuda rd /s /q build-cuda
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_C_COMPILER="%CL_EXE%" -DCMAKE_CXX_COMPILER="%CL_EXE%" ^
  -DCMAKE_CUDA_HOST_COMPILER="%CL_EXE%" -DCMAKE_CUDA_COMPILER=nvcc ^
  -DCMAKE_RC_COMPILER="%RC_EXE%" -DCMAKE_MT="%MT_EXE%" ^
  -DLCAT_CUDA_ARCHITECTURES=89
if errorlevel 1 goto :fail
cmake --build build-cuda --target lcatrt lcatrt_smoke lcat_ops_test lcat_cuda_test lcat_tokenizer_test lcat_umt5_test lcat_dit_test lcat_dit_full_test lcat_audio_test lcat_dit_align_test lcat_whisper_test lcat_i2_test lcat_i3_test lcat_j1_test lcat_j2_test lcat_j3_test lcat_j4_test lcat_j5_test lcat_j6_test lcat_j7_test lcat_l1_test lcat_l2_test lcat_l3_test lcat_l4_test lcat_f8_test lcat_g6b_test lcat_l5_vae_test lcat_l5b_test lcat_l5c_test lcat_l5c_mp4_test lcat_m3_test lcat_k1_test lcat_k2_test lcat_k3_test lcat_k4_test lcat_k5_test lcat_weight_dump lcat_dev_ops_test lcat_rope_bench lcat_attn_bench lcat_convrot_bf16_test lcat_wdeq_bench --parallel
if errorlevel 1 goto :fail

build-cuda\bin\lcat_ops_test.exe
if errorlevel 1 goto :fail
build-cuda\bin\lcat_cuda_test.exe
if errorlevel 1 goto :fail
build-cuda\bin\lcat_tokenizer_test.exe
if errorlevel 1 goto :fail

if not exist dist\win-x64-cuda mkdir dist\win-x64-cuda
copy /Y build-cuda\bin\lcatrt.dll dist\win-x64-cuda\ >nul
copy /Y build-cuda\bin\lcat_cuda_test.exe dist\win-x64-cuda\ >nul
echo [OK] CUDA native: dist\win-x64-cuda\lcatrt.dll
popd
exit /b 0

:novs
echo [FAIL] Visual Studio C++ tools not found by vswhere.exe
popd
exit /b 1
:nosdk
echo [FAIL] Windows 10 SDK not found under %ProgramFiles(x86)%\Windows Kits\10
popd
exit /b 1
:fail
echo [FAIL] CUDA native build or test failed
popd
exit /b 1
