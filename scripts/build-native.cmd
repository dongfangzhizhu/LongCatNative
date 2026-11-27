@echo off
chcp 65001 >nul
setlocal
pushd "%~dp0.."
set ROOT=%CD%

rem Build the native lcatrt.dll with MSVC or MinGW through CMake/Ninja.
rem Unlike h3rt this layer needs no CUDA toolkit: device info uses nvidia-smi
rem at runtime and the operator contract is pure C.
if exist build\ninja rd /s /q build
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
if errorlevel 1 goto :fail
cmake --build build --target lcatrt lcatrt_smoke lcat_ops_test lcat_whisper_test lcat_i2_test lcat_i3_test lcat_j1_test lcat_j2_test lcat_j3_test lcat_j4_test lcat_j5_test lcat_j6_test lcat_j7_test lcat_l1_test lcat_l2_test lcat_l3_test lcat_l4_test lcat_f8_test lcat_g6b_test lcat_l5_vae_test lcat_l5b_test lcat_l5c_test lcat_l5c_mp4_test lcat_m3_test lcat_k1_test lcat_k2_test lcat_k3_test lcat_k4_test lcat_k5_test lcat_rope_bench lcat_attn_bench lcat_convrot_bf16_test lcat_wdeq_bench --parallel
if errorlevel 1 goto :fail

if not exist dist\win-x64 mkdir dist\win-x64
copy /Y build\bin\lcatrt.dll dist\win-x64\ >nul
copy /Y build\bin\lcatrt_smoke.exe dist\win-x64\ >nul
echo [OK] native: dist\win-x64\lcatrt.dll
popd
exit /b 0
:fail
echo [FAIL] native build failed
popd
exit /b 1
