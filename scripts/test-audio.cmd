@echo off
chcp 65001 >nul
setlocal EnableExtensions
pushd "%~dp0..\.."
set WS=%CD%
popd
pushd "%~dp0.."
set BIN=build-cuda\bin

if not exist "%BIN%\lcat_whisper_test.exe" goto :nobuild
if not exist "%BIN%\lcat_i2_test.exe" goto :nobuild
if not exist "%BIN%\lcat_i3_test.exe" goto :nobuild
if not exist "%BIN%\lcat_audio_test.exe" goto :nobuild

echo [INFO] I1 Whisper: 1 layer
set LCAT_WHISPER_REF=%WS%/work/h7_ref_1layer
set WHISPER_LAYERS=1
"%BIN%\lcat_whisper_test.exe"
if errorlevel 1 goto :fail

echo [INFO] I1 Whisper: 32 layers
set LCAT_WHISPER_REF=%WS%/work/h7_ref
set WHISPER_LAYERS=32
"%BIN%\lcat_whisper_test.exe"
if errorlevel 1 goto :fail

echo [INFO] I2 hidden to MultiTalk projection
set LCAT_WHISPER_REF=%WS%/work/h7_ref
set LCAT_I2_REF=%WS%/work/h7_ref_i2
"%BIN%\lcat_i2_test.exe"
if errorlevel 1 goto :fail

echo [INFO] I3 two-speaker concat after projection
set LCAT_WHISPER_REF=%WS%/work/h7_ref
set LCAT_I3_REF=%WS%/work/h7_ref_i3
"%BIN%\lcat_i3_test.exe"
if errorlevel 1 goto :fail

echo [INFO] H4 audio chain regression
"%BIN%\lcat_audio_test.exe"
if errorlevel 1 goto :fail

echo [OK] audio encoder suite passed
popd
exit /b 0

:nobuild
echo [FAIL] CUDA audio tests not built; run scripts\build-native-cuda.cmd first
popd
exit /b 1

:fail
echo [FAIL] audio encoder suite failed
popd
exit /b 1
