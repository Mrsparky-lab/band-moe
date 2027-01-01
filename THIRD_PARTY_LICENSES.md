# Third-party code

## ExLlamaV3

<https://github.com/turboderp-org/exllamav3>, used at version 1.7.6.

- `builder/encoder/trellis_search.cuh` is derived from its trellis solvers.
- `band_moe/csrc/band_moe.cu` uses its `mul1` codebook and tile bit layout, and multiplies with the tensor cores the way its kernels do.
- The installer downloads ExLlamaV3 itself; it is not copied into this repository.

    MIT License
    
    Copyright (c) 2025 Turboderp
    
    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:
    
    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.
    
    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
## llama.cpp

<https://github.com/ggml-org/llama.cpp>, MIT licence, Copyright (c) 2023-2026 The ggml authors.

- `builder/capture/imatrix_dump_patch.py` inserts our own lines into its `tools/imatrix/imatrix.cpp`. No llama.cpp code is copied here.
- `mac/llama.cpp-b13809.patch` adds our lines to release b13809. Like every patch it quotes a few lines of the original around each change.
  `mac/install.sh` downloads llama.cpp itself.

    MIT License

    Copyright (c) 2023-2026 The ggml authors

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

## NVIDIA CUDA compiler and libraries

`install.sh` downloads them from PyPI (`cuda-toolkit` 13.0.3) under NVIDIA's own licence. They are not part of this repository. On systems
with glibc 2.42 or newer the installer adds `noexcept(true)` to two lines of the downloaded `crt/math_functions.h`, in `.venv` only.
