#!/bin/bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:-$SCRIPT_DIR/out}"
JAVA_HOME="${JAVA_HOME:-/cvmfs/oasis.opensciencegrid.org/jlab/hallb/clas12/sw/almalinux9-gcc11/local/jdk/21.0.13.1p2}"
ARCH_FLAGS="${WARP_ARCH_FLAGS:--march=native}"
mkdir -p "$OUT_DIR"
g++ -O3 -std=c++20 $ARCH_FLAGS -fno-math-errno -fno-trapping-math -fPIC -shared \
    -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" \
    "$SCRIPT_DIR/coatjava_warp.cpp" \
    -o "$OUT_DIR/libcoatjava_warp.so"
ls -lh "$OUT_DIR/libcoatjava_warp.so"
