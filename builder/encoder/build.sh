#!/bin/bash
# ./build.sh EXLLAMAV3_SOURCE_DIR [arch]   (source tree of ExLlamaV3 1.7.6; its kernel headers are included, not copied)
# PYTHON=... picks the interpreter whose PyTorch headers are used.
set -e
SRC=$(cd "$1" && pwd)/exllamav3/exllamav3_ext/quant
cd "$(dirname "$0")"
[ -f "$SRC/quantize_tiles_optimized.cuh" ] || { echo "no ExLlamaV3 source tree at $1"; exit 1; }
ARCH=${2:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')}
. ../../band_moe/csrc/find_nvcc.sh "$ARCH"
TORCH=$(${PYTHON:-python} -c 'import torch, os; print(os.path.dirname(torch.__file__))')/include
"$NVCC" -O3 -std=c++17 -diag-suppress 20012 -gencode "arch=compute_$ARCH,code=sm_$ARCH" -shared -Xcompiler -fPIC -I . -I "$SRC" -I "$TORCH" -o libencoder.so encoder.cu
echo "built builder/encoder/libencoder.so for sm_$ARCH"
