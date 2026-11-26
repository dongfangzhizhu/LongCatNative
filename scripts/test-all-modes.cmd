@echo off
chcp 65001 >nul
setlocal EnableExtensions
pushd "%~dp0.."

rem M3 four-mode end-to-end regression.  Requires a CUDA build because the
rem MuseTalk Whisper tiny path uses CUDA kernels (same boundary as L5b/L5c):
rem   scripts\build-native-cuda.cmd
set LCAT_M3_OUT_DIR=work\m3
if not defined LCAT_M3_FACE_DIR set LCAT_M3_FACE_DIR=D:\AI\convert\digitalhuman\work\l5c

echo [INFO] M3 output: %CD%\%LCAT_M3_OUT_DIR%
echo [INFO] M3 face cache: %LCAT_M3_FACE_DIR%
build-cuda\bin\lcat_m3_test.exe
if errorlevel 1 goto :fail
echo [OK] all four modes produced real MP4 with correct frame count/duration
popd
exit /b 0
:fail
echo [FAIL] four-mode regression failed
popd
exit /b 1
