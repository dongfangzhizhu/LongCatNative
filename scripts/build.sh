#!/usr/bin/env bash
# Cross-platform build for Linux / WSL. Produces dist/linux-x64/liblcatrt.so.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

rm -rf build-linux
cmake -S . -B build-linux -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-linux --target lcatrt lcatrt_smoke --parallel "$(nproc)"

mkdir -p dist/linux-x64
cp build-linux/bin/liblcatrt.so dist/linux-x64/
cp build-linux/bin/lcatrt_smoke dist/linux-x64/

echo "[OK] native: dist/linux-x64/liblcatrt.so"
( cd build-linux/bin && LD_LIBRARY_PATH=. ./lcatrt_smoke | tail -1 )

export LCATRT_NATIVE_DIR="$ROOT/dist/linux-x64"
dotnet build dotnet/LongCatNative.sln -c Release
cp dist/linux-x64/liblcatrt.so dotnet/tests/LongCatSmoke/bin/Release/net8.0/
cp dist/linux-x64/liblcatrt.so dotnet/src/LongCatNetRuntime.WebUI/bin/Release/net8.0/
echo "[OK] full build complete"
