#!/bin/bash
# Compiles band_moe.cu to band_moe/libband.so (install.sh does this for you).
#   ./build.sh            for the GPU in this machine
#   ./build.sh 86         for one architecture: 80 A100, 86 RTX 30, 89 RTX 40, 120 RTX 50, 121 DGX Spark
# NVCC=/path/to/nvcc picks another compiler.
set -e
cd "$(dirname "$0")"
ARCH=${1:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')}
[ "$ARCH" -ge 80 ] 2>/dev/null || { echo "needs an NVIDIA card with architecture 8.0 (RTX 30 / A100) or newer, found '$ARCH'"; exit 1; }
. ./find_nvcc.sh "$ARCH"
"$NVCC" -O3 -std=c++17 -gencode "arch=compute_$ARCH,code=sm_$ARCH" -shared -Xcompiler -fPIC -o ../libband.so band_moe.cu
echo "built band_moe/libband.so for sm_$ARCH with $NVCC"
