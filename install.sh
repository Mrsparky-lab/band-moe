#!/bin/bash
# Installs everything into ./.venv and runs the self-test. Needs Linux, an NVIDIA driver (580 or newer), Python 3.12 to
# 3.14 with venv and header files, git and a C++ compiler. NVIDIA's CUDA compiler is installed into .venv too; nothing outside this folder
# is changed. Compiling ExLlamaV3 takes most of the time; MAX_JOBS=4 ./install.sh uses fewer processors.
# For the automatic checks, on machines without a card: NO_CARD=1 builds for RTX 30 and skips the tests that need a card;
# NO_ENGINE=1 also leaves ExLlamaV3 out. Both are useless for running the model.
set -eo pipefail
[ -z "$NO_CARD" ] || ARCH=${ARCH:-8.6}
cd "$(dirname "$0")"
if [ -d /usr/lib/wsl/lib ]; then    # Linux inside Windows (WSL2), see WINDOWS.md; not tested yet
    PATH=$PATH:/usr/lib/wsl/lib     # where Windows puts nvidia-smi
    case $PWD in /mnt/*) echo "this folder is on a Windows drive, which is slow from Linux: clone it into your Linux home folder instead"; exit 1;; esac
    # WSL gets half of the memory: about 3 GB for each compiler
    jobs=$(awk '/MemTotal/ {n = int($2 / 3000000); print n < 1 ? 1 : n}' /proc/meminfo)
    [ "$jobs" -lt "$(nproc)" ] || jobs=$(nproc)
    export MAX_JOBS=${MAX_JOBS:-$jobs}
fi
for tool in git g++ $([ -n "$NO_CARD" ] || echo nvidia-smi) "${PYTHON:-python3}"; do
    command -v "$tool" > /dev/null || { echo "$tool is missing, please install it first"; exit 1; }
done
"${PYTHON:-python3}" -c 'import sys; sys.exit(not (3, 12) <= sys.version_info[:2] <= (3, 14))' ||
    { echo "needs Python 3.12 to 3.14; choose one with PYTHON=/path/to/python3.12 ./install.sh"; exit 1; }
"${PYTHON:-python3}" -c 'import os, sys, sysconfig; sys.exit(not os.path.exists(os.path.join(sysconfig.get_paths()["include"], "Python.h")))' ||
    { echo "Python's header files are missing: on Ubuntu and Debian, sudo apt install python3-dev python3-venv"; exit 1; }
ARCH=${ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' ')}   # for example 8.6
"${PYTHON:-python3}" -m venv .venv
. .venv/bin/activate
pip install --upgrade pip setuptools wheel ninja
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt

if [ -z "$NVCC" ]; then
    CUDA_HOME=$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/nvidia/cu13
    NVCC=$CUDA_HOME/bin/nvcc
    # names that compilers expect and the packages leave out
    [ -e "$CUDA_HOME/lib64" ] || ln -s lib "$CUDA_HOME/lib64"
    [ -e "$CUDA_HOME/lib/libcudart.so" ] || ln -s libcudart.so.13 "$CUDA_HOME/lib/libcudart.so"
    # glibc 2.42 and newer declare rsqrt differently from CUDA 13.0's header. Adapt our copy of that header if it clashes.
    T=$(mktemp -d)
    printf '#include <cmath>\n__global__ void k(float* a) { a[0] = expf(a[1]); }\n' > "$T/t.cu"
    try() { "$NVCC" -std=c++17 -c -o "$T/t.o" "$T/t.cu" > "$T/log" 2>&1; }
    if ! try; then
        sed -i -E 's/^(extern .* rsqrtf?\((double|float) x\));/\1 noexcept(true);/' "$CUDA_HOME/include/crt/math_functions.h"
        try || { cat "$T/log"; echo "the CUDA compiler does not work with this system's C++ compiler"; exit 1; }
    fi
    rm -r "$T"
else
    CUDA_HOME=$(dirname "$(dirname "$(readlink -f "$NVCC")")")
fi
export NVCC CUDA_HOME

if [ -z "$NO_ENGINE" ]; then
    [ -d third_party/exllamav3 ] || git clone --depth 1 --branch v1.7.6 https://github.com/turboderp-org/exllamav3 third_party/exllamav3
    TORCH_CUDA_ARCH_LIST=$ARCH pip install --no-build-isolation ./third_party/exllamav3
fi
band_moe/csrc/build.sh "${ARCH//./}"
python tests/selftest.py ${NO_CARD:+--cpu}
