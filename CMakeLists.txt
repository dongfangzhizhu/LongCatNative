# lcatrt - Python-free native runtime for the LongCat 1.6 Avatar pipeline.
# Cross-platform C shared library consumed by .NET P/Invoke.
#
# Windows (MSVC, from a vcvars64 shell):
#   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
#   cmake --build build --target lcatrt lcatrt_smoke
# Linux / WSL (gcc):
#   cmake -S . -B build-linux -G Ninja -DCMAKE_BUILD_TYPE=Release
#   cmake --build build-linux --target lcatrt lcatrt_smoke
#
# No CUDA toolkit is required to build this layer: device info is queried via
# nvidia-smi at runtime and the inference operator contract is pure C.
cmake_minimum_required(VERSION 3.25)
project(lcatrt VERSION 0.1.0 LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(E "${CMAKE_CURRENT_SOURCE_DIR}")

set(LCAT_SOURCES
    "${E}/src/lcatrt.c"
    "${E}/src/lcat_util.c"
    "${E}/src/lcat_model.c"
    "${E}/src/lcat_device.c"
    "${E}/src/lcat_media.c"
    "${E}/src/lcat_pipeline.c"
    "${E}/native/engine/lcat_engine.c"
    "${E}/native/engine/lcat_tensor.c"
    "${E}/native/third_party/cJSON.c")

add_library(lcatrt SHARED ${LCAT_SOURCES})
target_include_directories(lcatrt PUBLIC "${E}/include")
target_include_directories(lcatrt PRIVATE
    "${E}/src" "${E}/native/engine" "${E}/native/third_party")
target_compile_definitions(lcatrt PRIVATE LCATRT_BUILDING_DLL=1 CJSON_HIDE_SYMBOLS=1)

if(WIN32)
    target_sources(lcatrt PRIVATE "${E}/src/lcatrt.def")
    target_compile_definitions(lcatrt PRIVATE
        _CRT_SECURE_NO_WARNINGS _CRT_SECURE_NO_DEPRECATE
        _CRT_NONSTDC_NO_DEPRECATE WIN32_LEAN_AND_MEAN NOMINMAX)
    # MSVC: /openmp not needed; keep strings UTF-8.
    if(MSVC)
        target_compile_options(lcatrt PRIVATE /utf-8 /W3)
    else()
        target_compile_options(lcatrt PRIVATE -O2 -Wall -Wextra)
    endif()
else()
    target_compile_definitions(lcatrt PRIVATE _GNU_SOURCE)
    target_compile_options(lcatrt PRIVATE -O2 -Wall -Wextra)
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

# --- C ABI smoke test -----------------------------------------------------
add_executable(lcatrt_smoke "${E}/native/tests/lcatrt_smoke.c")
target_link_libraries(lcatrt_smoke PRIVATE lcatrt)
set_target_properties(lcatrt_smoke PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# --- M1 operator unit tests: ConvRot dequant + CPU reference operators -----
add_executable(lcat_ops_test
    "${E}/native/tests/lcat_ops_test.c"
    "${E}/native/engine/lcat_tensor.c"
    "${E}/native/third_party/cJSON.c")
target_link_libraries(lcat_ops_test PRIVATE lcatrt)
target_compile_definitions(lcat_ops_test PRIVATE CJSON_HIDE_SYMBOLS=1)
target_include_directories(lcat_ops_test PRIVATE
    "${E}/native/engine" "${E}/native/third_party")
if(NOT WIN32)
    target_link_libraries(lcat_ops_test PRIVATE m)
endif()
set_target_properties(lcat_ops_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

install(TARGETS lcatrt LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
