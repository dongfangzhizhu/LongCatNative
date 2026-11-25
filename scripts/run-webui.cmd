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
set LCATRT_NATIVE_DIR=%ROOT%\dist\win-x64
LongCatNetRuntime.WebUI.exe --port 7868 --work-dir "%ROOT%\work" %*
popd
