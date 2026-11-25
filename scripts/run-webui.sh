#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export LCATRT_NATIVE_DIR="$ROOT/dist/linux-x64"
cd "$ROOT/dotnet/src/LongCatNetRuntime.WebUI/bin/Release/net8.0"
exec dotnet LongCatNetRuntime.WebUI.dll --port 7868 --work-dir "$ROOT/work" "$@"
