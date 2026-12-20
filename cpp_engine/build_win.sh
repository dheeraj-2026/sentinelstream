#!/usr/bin/env bash
# Build libsentinel.dll with MSYS2 UCRT64 (g++ + OpenMP, fully static so ctypes can
# load it without MSYS2 on PATH). Run from an "MSYS2 UCRT64" shell:
#   bash cpp_engine/build_win.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

g++ -O3 -std=c++17 -fopenmp -shared -static \
    -o "$HERE/libsentinel.dll" "$HERE/feature_extractor.cpp"

echo "Built $HERE/libsentinel.dll"
