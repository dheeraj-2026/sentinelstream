#!/usr/bin/env bash
# Build libsentinel.so (g++ + OpenMP, position-independent shared object).
#   bash cpp_engine/build_linux.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

g++ -O3 -std=c++17 -fopenmp -fPIC -shared \
    -o "$HERE/libsentinel.so" "$HERE/feature_extractor.cpp"

echo "Built $HERE/libsentinel.so"
