#!/bin/bash
# Builds llama.cpp b13809 with our Metal kernels into mac/llama.cpp and runs the self-test. Needs a Mac with Apple silicon
# and Apple's command line tools (xcode-select --install). Nothing outside this folder is changed.
set -eo pipefail
cd "$(dirname "$0")"
[ "$(uname -sm)" = "Darwin arm64" ] || { echo "this is for Macs with Apple silicon; on Linux with NVIDIA use ../install.sh"; exit 1; }
xcode-select -p > /dev/null 2>&1 || { echo "Apple's command line tools are missing: run  xcode-select --install"; exit 1; }
COMMIT=836b3d2dc0e0247302759e9afa6eedb00b78f383   # release b13809
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q cmake ninja huggingface_hub numpy safetensors
if [ ! -d llama.cpp ]; then
    git init -q llama.cpp.new
    git -C llama.cpp.new remote add origin https://github.com/ggml-org/llama.cpp
    git -C llama.cpp.new fetch -q --depth 1 origin $COMMIT
    git -C llama.cpp.new checkout -q FETCH_HEAD
    git -C llama.cpp.new apply "$PWD/llama.cpp-b13809.patch"
    mv llama.cpp.new llama.cpp
fi
export PATH="$PWD/.venv/bin:$PATH"
cmake -S llama.cpp -B llama.cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_NUMBER=13809 > llama.cpp/configure.log
ninja -C llama.cpp/build llama-server llama-bench | tail -1
B=llama.cpp/build/bin
clang++ -O2 -std=c++17 -I llama.cpp/ggml/include selftest.cpp -L $B -lggml -lggml-base -lggml-metal -lggml-cpu -Wl,-rpath,"$PWD/$B" -o selftest
[ -n "$NO_GPU" ] || ./selftest selftest.gguf
