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
for %%D in (
  "dotnet\tests\LongCatSmoke\bin\Release\net8.0"
  "dotnet\src\LongCatNetRuntime.WebUI\bin\Release\net8.0"
) do (
  if exist %%D copy /Y dist\win-x64\lcatrt.dll %%D\ >nul
)
echo [OK] full build complete
popd
exit /b 0
:fail
echo [FAIL] build failed
popd
exit /b 1
