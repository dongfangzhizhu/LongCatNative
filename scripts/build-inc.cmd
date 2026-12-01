@echo off
chcp 65001 >nul
setlocal EnableExtensions
pushd "%~dp0.."

rem Incremental CUDA build.  Same MSVC/SDK environment as
rem build-native-cuda.cmd, but it reuses the existing build-cuda tree instead
rem of wiping it, so a single changed .cu/.c file costs a compile + link
rem rather than a full reconfigure.
rem
rem   scripts\build-inc.cmd lcat_wdeq_bench
rem   scripts\build-inc.cmd                 (builds every target)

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

set "PATH=%VCTOOLS%\bin\Hostx64\x64;%SDKDIR%\bin\%SDKVER%\x64;%PATH%"
set "INCLUDE=%VCTOOLS%\include;%SDKDIR%\Include\%SDKVER%\ucrt;%SDKDIR%\Include\%SDKVER%\um;%SDKDIR%\Include\%SDKVER%\shared;%INCLUDE%"
set "LIB=%VCTOOLS%\lib\x64;%SDKDIR%\Lib\%SDKVER%\ucrt\x64;%SDKDIR%\Lib\%SDKVER%\um\x64;%LIB%"

if not exist build-cuda\build.ninja goto :noconfig

if "%~1"=="" (
  cmake --build build-cuda --parallel
) else (
  cmake --build build-cuda --target %* --parallel
)
if errorlevel 1 goto :fail
popd
exit /b 0

:noconfig
echo [FAIL] build-cuda is not configured; run scripts\build-native-cuda.cmd first
popd
exit /b 1
:novs
echo [FAIL] Visual Studio C++ tools not found by vswhere.exe
popd
exit /b 1
:nosdk
echo [FAIL] Windows 10 SDK not found
popd
exit /b 1
:fail
echo [FAIL] build failed
popd
exit /b 1
