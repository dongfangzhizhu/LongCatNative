# lcatrt - Python-free native runtime for the LongCat 1.6 Avatar pipeline.
# Cross-platform C shared library consumed by .NET P/Invoke.
#
# Windows CPU build (MSVC or MinGW, from an appropriate shell):
#   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
#   cmake --build build --target lcatrt lcatrt_smoke lcat_ops_test lcat_cuda_test
#
# Windows CUDA build (vcvars64 + Ninja + nvcc):
#   scripts\build-native-cuda.cmd
#
# Linux / WSL (gcc; CUDA is used automatically when nvcc works):
#   cmake -S . -B build-linux -G Ninja -DCMAKE_BUILD_TYPE=Release
#   cmake --build build-linux --target lcatrt lcatrt_smoke lcat_ops_test lcat_cuda_test
#
# CUDA is optional: without a working toolkit lcat_cuda_stub.c keeps the build
# CPU-only and every GPU API reports that kernels are not compiled in.
cmake_minimum_required(VERSION 3.25)
project(lcatrt VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(E "${CMAKE_CURRENT_SOURCE_DIR}")

option(LCAT_ENABLE_CUDA "Build CUDA kernels when a working CUDA toolkit is available" ON)
set(LCAT_CUDA_ARCHITECTURES "89" CACHE STRING
    "CUDA architecture list for LongCat kernels (89 = RTX 4090 / Ada)")
set(CMAKE_CUDA_ARCHITECTURES "${LCAT_CUDA_ARCHITECTURES}" CACHE STRING "" FORCE)

set(LCAT_CUDA_FOUND 0)
if(LCAT_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        find_package(CUDAToolkit QUIET)
        if(CUDAToolkit_FOUND)
            set(LCAT_CUDA_FOUND 1)
        endif()
    endif()
endif()

message(STATUS "LongCat CUDA kernels: ${LCAT_CUDA_FOUND} (arch=${LCAT_CUDA_ARCHITECTURES})")

# --- engine static library: shared by the DLL and standalone test binaries --
set(LCAT_ENGINE_SOURCES
    "${E}/native/engine/lcat_engine.c"
    "${E}/native/engine/lcat_tensor.c"
    "${E}/native/engine/lcat_spiece.c"
    "${E}/native/engine/lcat_umt5.c"
    "${E}/native/engine/lcat_dit.c"
    "${E}/native/engine/lcat_dit_full.c"
    "${E}/native/engine/lcat_dit_audio.c"
    "${E}/native/engine/lcat_whisper.c"
    "${E}/native/engine/lcat_sampler.c"
    "${E}/native/engine/lcat_rng.c"
    "${E}/native/engine/lcat_sol_attn.c"
    "${E}/native/engine/lcat_realesrgan.c"
    "${E}/native/engine/lcat_musetalk.c"
    "${E}/native/engine/lcat_lora.c"
    "${E}/native/engine/lcat_segment.c"
    "${E}/native/engine/lcat_vae.c"
    "${E}/native/engine/lcat_vae_ops.c"
    "${E}/native/engine/lcat_vae_decoder.c"
    "${E}/native/engine/lcat_vae_encoder.c"
    "${E}/native/engine/lcat_sd_vae.c"
    "${E}/native/engine/lcat_whisper_tiny.c"
    "${E}/native/engine/lcat_face_blend.c"
    "${E}/native/third_party/cJSON.c")

if(LCAT_CUDA_FOUND)
    list(APPEND LCAT_ENGINE_SOURCES "${E}/native/engine/lcat_cuda.cu")
else()
    list(APPEND LCAT_ENGINE_SOURCES "${E}/native/engine/lcat_cuda_stub.c")
endif()

add_library(lcat_engine STATIC ${LCAT_ENGINE_SOURCES})
# lcat_rng.c mirrors torch's normal_fill_AVX2 kernel, which only exists on an
# AVX2 build; without the flag it falls back to the scalar path and the noise
# no longer matches ComfyUI's.  Keep this file's codegen fixed.
if(MSVC)
    set_source_files_properties("${E}/native/engine/lcat_rng.c"
        PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
else()
    set_source_files_properties("${E}/native/engine/lcat_rng.c"
        PROPERTIES COMPILE_OPTIONS "-mavx2")
endif()
target_include_directories(lcat_engine PUBLIC
    "${E}/include" "${E}/src" "${E}/native/engine" "${E}/native/third_party")
target_compile_definitions(lcat_engine PUBLIC CJSON_HIDE_SYMBOLS=1)
if(LCAT_CUDA_FOUND)
    target_compile_definitions(lcat_engine PUBLIC LCAT_HAVE_CUDA=1)
    target_compile_options(lcat_engine PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--extra-device-vectorization>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:-O3>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/utf-8>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>,$<CONFIG:Release>>:-Xcompiler=/O2,/Oi,/Ot,/arch:AVX2>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Xcompiler=-O3,-fPIC>)
    target_link_libraries(lcat_engine PUBLIC
        CUDA::cudart CUDA::cublas CUDA::cublasLt)
    set_target_properties(lcat_engine PROPERTIES
        CUDA_ARCHITECTURES "${LCAT_CUDA_ARCHITECTURES}")
endif()
if(MSVC)
    target_compile_options(lcat_engine PRIVATE
        $<$<COMPILE_LANGUAGE:C>:/utf-8>
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
        $<$<AND:$<COMPILE_LANGUAGE:C>,$<CONFIG:Release>>:/O2;/Ob2;/Oi;/Ot;/arch:AVX2>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:/O2;/Ob2;/Oi;/Ot;/arch:AVX2>)
else()
    target_compile_options(lcat_engine PRIVATE
        $<$<COMPILE_LANGUAGE:C>:-O3>
        $<$<COMPILE_LANGUAGE:C>:-ffp-contract=fast>
        $<$<COMPILE_LANGUAGE:C>:-Wall>
        $<$<COMPILE_LANGUAGE:C>:-Wextra>)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
        target_compile_options(lcat_engine PRIVATE
            $<$<COMPILE_LANGUAGE:C>:-mavx2;-mfma>)
    endif()
    # G8: threaded ConvRot dequantization uses pthreads on POSIX.
    find_package(Threads QUIET)
    if(Threads_FOUND)
        target_link_libraries(lcat_engine PUBLIC Threads::Threads)
    endif()
endif()
if(NOT WIN32)
    target_compile_definitions(lcat_engine PRIVATE _GNU_SOURCE)
    target_link_libraries(lcat_engine PUBLIC m)
endif()

# --- C ABI shared library --------------------------------------------------
set(LCAT_SOURCES
    "${E}/src/lcatrt.c"
    "${E}/src/lcat_util.c"
    "${E}/src/lcat_model.c"
    "${E}/src/lcat_device.c"
    "${E}/src/lcat_media.c"
    "${E}/src/lcat_pipeline.c")

add_library(lcatrt SHARED ${LCAT_SOURCES})
target_link_libraries(lcatrt PRIVATE lcat_engine)
target_include_directories(lcatrt PUBLIC "${E}/include")
target_compile_definitions(lcatrt PRIVATE LCATRT_BUILDING_DLL=1)

if(WIN32)
    target_sources(lcatrt PRIVATE "${E}/src/lcatrt.def")
    target_compile_definitions(lcatrt PRIVATE
        _CRT_SECURE_NO_WARNINGS _CRT_SECURE_NO_DEPRECATE
        _CRT_NONSTDC_NO_DEPRECATE WIN32_LEAN_AND_MEAN NOMINMAX)
    if(MSVC)
        target_compile_options(lcatrt PRIVATE /utf-8 /W3
            $<$<CONFIG:Release>:/O2;/Ob2;/Oi;/Ot;/arch:AVX2>)
    else()
        target_compile_options(lcatrt PRIVATE -O3 -mavx2 -mfma -Wall -Wextra)
    endif()
else()
    target_compile_definitions(lcatrt PRIVATE _GNU_SOURCE)
    target_compile_options(lcatrt PRIVATE -O3 -ffp-contract=fast -Wall -Wextra)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
        target_compile_options(lcatrt PRIVATE -mavx2 -mfma)
    endif()
    target_link_libraries(lcatrt PRIVATE m pthread dl)
endif()

set_target_properties(lcatrt PROPERTIES
    OUTPUT_NAME "lcatrt"
    C_VISIBILITY_PRESET hidden
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
# On Windows the ABI file is lcatrt.dll (matching src/lcatrt.def and the .NET
# DllImport name). MinGW otherwise adds a "lib" prefix, breaking the import
# library's recorded DLL name.
if(WIN32)
    set_target_properties(lcatrt PROPERTIES PREFIX "")
endif()

# --- C ABI smoke test ------------------------------------------------------
add_executable(lcatrt_smoke "${E}/native/tests/lcatrt_smoke.c")
target_link_libraries(lcatrt_smoke PRIVATE lcatrt)
set_target_properties(lcatrt_smoke PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- headless end-to-end run, for A/B against the Python reference ---------
add_executable(lcat_e2e_run "${E}/native/tests/lcat_e2e_run.c")
target_link_libraries(lcat_e2e_run PRIVATE lcatrt)
set_target_properties(lcat_e2e_run PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- M11i: in-place LoRA fold on a ConvRot int8 weight ---------------------
add_executable(lcat_fold_i8_test "${E}/native/tests/lcat_fold_i8_test.c")
target_link_libraries(lcat_fold_i8_test PRIVATE lcat_engine)
set_target_properties(lcat_fold_i8_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- M1 operator unit tests: ConvRot dequant + CPU reference operators ------
add_executable(lcat_ops_test "${E}/native/tests/lcat_ops_test.c")
target_link_libraries(lcat_ops_test PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_ops_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- CUDA/CPU numerical alignment tests ------------------------------------
add_executable(lcat_cuda_test "${E}/native/tests/lcat_cuda_test.c")
target_link_libraries(lcat_cuda_test PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_cuda_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- M2a SentencePiece tokenizer test --------------------------------------
add_executable(lcat_tokenizer_test "${E}/native/tests/lcat_tokenizer_test.c")
target_link_libraries(lcat_tokenizer_test PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_tokenizer_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- M2 UMT5 encoder smoke test -------------------------------------------
add_executable(lcat_umt5_test "${E}/native/tests/lcat_umt5_test.c")
target_link_libraries(lcat_umt5_test PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_umt5_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- H2 DiT single-block smoke test ---------------------------------------
add_executable(lcat_dit_test "${E}/native/tests/lcat_dit_test.c")
target_link_libraries(lcat_dit_test PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_dit_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- H3 full two-stream DiT smoke test ------------------------------------
add_executable(lcat_dit_full_test "${E}/native/tests/lcat_dit_full_test.c")
target_link_libraries(lcat_dit_full_test PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_dit_full_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- H4 audio chain smoke test --------------------------------------------
add_executable(lcat_audio_test "${E}/native/tests/lcat_audio_test.c")
target_link_libraries(lcat_audio_test PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_audio_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- H6 single-step DiT alignment test -------------------------------------
add_executable(lcat_dit_align_test "${E}/native/tests/lcat_dit_align_test.c")
target_link_libraries(lcat_dit_align_test PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_dit_align_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- I1 Whisper large-v3 encoder test --------------------------------------
add_executable(lcat_whisper_test "${E}/native/tests/lcat_whisper_test.c")
target_link_libraries(lcat_whisper_test PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_whisper_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- I2 Whisper hidden -> MultiTalk audio projection test -------------------
add_executable(lcat_i2_test "${E}/native/tests/lcat_i2_test.c")
target_link_libraries(lcat_i2_test PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_i2_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- I3 two-speaker audio concat test ---------------------------------------
add_executable(lcat_i3_test "${E}/native/tests/lcat_i3_test.c")
target_link_libraries(lcat_i3_test PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_i3_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- J1 scheduler / split sigmas test ---------------------------------------
add_executable(lcat_j1_test "${E}/native/tests/lcat_j1_test.c")
target_link_libraries(lcat_j1_test PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_j1_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- J2 OPSD 4-step sampling test -------------------------------------------
add_executable(lcat_j2_test "${E}/native/tests/lcat_j2_test.c")
target_link_libraries(lcat_j2_test PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_j2_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- J3 DMD 4-step sampling test -------------------------------------------
add_executable(lcat_j3_test "${E}/native/tests/lcat_j3_test.c")
target_link_libraries(lcat_j3_test PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_j3_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- J4 generic Euler sampler test -----------------------------------------
add_executable(lcat_j4_test "${E}/native/tests/lcat_j4_test.c")
target_link_libraries(lcat_j4_test PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_j4_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- J5 LoRA module table / bypass delta test ------------------------------
add_executable(lcat_j5_test "${E}/native/tests/lcat_j5_test.c")
target_link_libraries(lcat_j5_test PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_j5_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- J6 segment planner test -----------------------------------------------
add_executable(lcat_j6_test "${E}/native/tests/lcat_j6_test.c")
target_link_libraries(lcat_j6_test PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_j6_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- J7 per-step sampler log alignment test --------------------------------
add_executable(lcat_j7_test "${E}/native/tests/lcat_j7_test.c")
target_link_libraries(lcat_j7_test PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_j7_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- L1 Sol-Attn block-sparse attention test --------------------------------
add_executable(lcat_l1_test "${E}/native/tests/lcat_l1_test.c")
target_link_libraries(lcat_l1_test PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_l1_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- torch.randn parity test (seed -> noise mapping) ------------------------
add_executable(lcat_rng_test "${E}/native/tests/lcat_rng_test.c")
target_link_libraries(lcat_rng_test PRIVATE lcat_engine)
set_target_properties(lcat_rng_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- L2 RealESRGAN x2 super-resolution test --------------------------------
add_executable(lcat_l2_test "${E}/native/tests/lcat_l2_test.c")
target_link_libraries(lcat_l2_test PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_l2_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- L3 MuseTalk 1.5 UNet alignment test -----------------------------------
add_executable(lcat_l3_test "${E}/native/tests/lcat_l3_test.c")
target_link_libraries(lcat_l3_test PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_l3_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- L4 dual-speaker SAM3 mask boundary test -------------------------------
add_executable(lcat_l4_test
    "${E}/native/tests/lcat_l4_test.c"
    "${E}/src/lcat_media.c"
    "${E}/src/lcat_util.c")
target_include_directories(lcat_l4_test PRIVATE "${E}/src")
target_link_libraries(lcat_l4_test PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_l4_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- L5a SD-VAE decoder alignment test -------------------------------------
add_executable(lcat_l5_vae_test "${E}/native/tests/lcat_l5_vae_test.c")
target_link_libraries(lcat_l5_vae_test PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_l5_vae_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- L5b MuseTalk Whisper tiny / 50 fps audio prompt test ------------------
add_executable(lcat_l5b_test "${E}/native/tests/lcat_l5b_test.c")
target_link_libraries(lcat_l5b_test PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_l5b_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- L5c external face boundary / blending test ----------------------------
add_executable(lcat_l5c_test "${E}/native/tests/lcat_l5c_test.c")
target_link_libraries(lcat_l5c_test PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_l5c_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

add_executable(lcat_l5c_mp4_test "${E}/native/tests/lcat_l5c_mp4_test.c")
target_link_libraries(lcat_l5c_mp4_test PRIVATE lcatrt)
set_target_properties(lcat_l5c_mp4_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- M3 all-four-modes real MP4 regression test ----------------------------
add_executable(lcat_m3_test "${E}/native/tests/lcat_m3_test.c")
target_link_libraries(lcat_m3_test PRIVATE lcatrt)
set_target_properties(lcat_m3_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- F8 safetensors mmap readpath test -------------------------------------
add_executable(lcat_f8_test "${E}/native/tests/lcat_f8_test.c")
target_link_libraries(lcat_f8_test PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_f8_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- G6b F16 subnormal conversion regression -------------------------------
add_executable(lcat_g6b_test "${E}/native/tests/lcat_g6b_test.c")
target_link_libraries(lcat_g6b_test PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_g6b_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- K1 Wan2.1 VAE contract test -------------------------------------------
add_executable(lcat_k1_test "${E}/native/tests/lcat_k1_test.c")
target_link_libraries(lcat_k1_test PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_k1_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- K2 Wan VAE Conv3d / RMSNorm kernel alignment test ---------------------
add_executable(lcat_k2_test "${E}/native/tests/lcat_k2_test.c")
target_link_libraries(lcat_k2_test PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_k2_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- K3 Wan2.1 VAE latent -> RGB alignment test ----------------------------
add_executable(lcat_k3_test "${E}/native/tests/lcat_k3_test.c")
target_link_libraries(lcat_k3_test PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_k3_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- M9 Wan2.1 VAE encoder alignment test ----------------------------------
add_executable(lcat_vae_encoder_test "${E}/native/tests/lcat_vae_encoder_test.c")
target_link_libraries(lcat_vae_encoder_test PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_vae_encoder_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- M9k VAE encode benchmark (real trim_image shape, timing only) ----------
add_executable(lcat_enc_bench "${E}/native/tests/lcat_enc_bench.c")
target_link_libraries(lcat_enc_bench PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_enc_bench PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- M8c VAE decode benchmark (real latent shapes, timing only) -------------
add_executable(lcat_vae_bench "${E}/native/tests/lcat_vae_bench.c")
target_link_libraries(lcat_vae_bench PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_vae_bench PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- M8e device-resident DiT op correctness and speed ----------------------
add_executable(lcat_dev_ops_test "${E}/native/tests/lcat_dev_ops_test.c")
target_link_libraries(lcat_dev_ops_test PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_dev_ops_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- M8e RoPE-table upload microbenchmark ----------------------------------
add_executable(lcat_rope_bench "${E}/native/tests/lcat_rope_bench.c")
target_link_libraries(lcat_rope_bench PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_rope_bench PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- M8h tensor-core attention sweep microbenchmark ------------------------
add_executable(lcat_attn_bench "${E}/native/tests/lcat_attn_bench.c")
target_link_libraries(lcat_attn_bench PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_attn_bench PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- M8q standalone cublas bf16 GEMM throughput benchmark -------------------
add_executable(lcat_gemm_bench "${E}/native/tests/lcat_gemm_bench.c")
target_link_libraries(lcat_gemm_bench PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_gemm_bench PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- M11a ConvRot int8 W8A8 (comfy_kitchen.int8_linear parity) -------------
add_executable(lcat_w8a8_test "${E}/native/tests/lcat_w8a8_test.c")
target_link_libraries(lcat_w8a8_test PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_w8a8_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- M11g int8 mma.sync GEMM vs cuBLAS vs bf16 at DiT shapes ---------------
add_executable(lcat_i8mm_test "${E}/native/tests/lcat_i8mm_test.c")
target_link_libraries(lcat_i8mm_test PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_i8mm_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- M8i ConvRot -> bf16 device weight correctness -------------------------
add_executable(lcat_convrot_bf16_test "${E}/native/tests/lcat_convrot_bf16_test.c")
target_link_libraries(lcat_convrot_bf16_test PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_convrot_bf16_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- M8k device-dequant staging microbenchmark -----------------------------
add_executable(lcat_wdeq_bench "${E}/native/tests/lcat_wdeq_bench.c")
target_link_libraries(lcat_wdeq_bench PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_wdeq_bench PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- M2-1 FFN device-chain breakdown (GEMM floor vs LoRA vs elementwise) ---
add_executable(lcat_ffn_bench "${E}/native/tests/lcat_ffn_bench.c")
target_link_libraries(lcat_ffn_bench PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_ffn_bench PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- K4 FFmpeg H.264 MP4 writer test ---------------------------------------
add_executable(lcat_k4_test "${E}/native/tests/lcat_k4_test.c")
target_link_libraries(lcat_k4_test PRIVATE lcatrt)
set_target_properties(lcat_k4_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- K5 modes 1/2 end-to-end MP4 test --------------------------------------
add_executable(lcat_k5_test "${E}/native/tests/lcat_k5_test.c")
target_link_libraries(lcat_k5_test PRIVATE lcatrt)
set_target_properties(lcat_k5_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- Diagnostic: dump one tensor as F32 -----------------------------------
add_executable(lcat_weight_dump "${E}/native/tests/lcat_weight_dump.c")
target_link_libraries(lcat_weight_dump PRIVATE lcat_engine lcatrt)
set_target_properties(lcat_weight_dump PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

install(TARGETS lcatrt LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
