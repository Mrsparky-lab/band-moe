// SPDX-License-Identifier: Apache-2.0
// Trellis encoder as a plain shared library. Rates 1 to 3 use trellis_search.cuh; 4 and 5 bits use
// ExLlamaV3's own kernels, included from its source tree.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cuda_fp16.h>
#include "quantize_tiles_optimized.cuh"
#include "trellis_search.cuh"

typedef void (*Kernel)(const float*, float*, uint16_t*, half*, uint16_t*, const half2*, int);

struct Choice {
    Kernel kernel;
    int shared;   // bytes of shared memory
    long history; // bytes of history per tile position
};

static bool choose(int k2, Choice& c) {
    auto two = [](int ka, int kb) { return ((65536 >> ka) + (65536 >> kb)) * 2; };
    auto grouped = [](int k) { return (65536 >> (k / 2)) * 2 * 2 + 512 + 64 + 128; };
    switch (k2) {
    case 2: c = {search_kernel<1, 1, 4>, 65536, 4096}; return true;
    case 3: c = {search_kernel<1, 2, 4>, two(1, 2), 4096}; return true;
    case 4: c = {search_kernel<2, 2, 2>, two(2, 2), 4096}; return true;
    case 5: c = {search_kernel<2, 3, 4>, two(2, 3), 4096}; return true;
    case 6: c = {search_kernel<3, 3, 4>, two(3, 3), 4096}; return true;
    case 8: c = {quantize_tiles_optimized_kernel<4, 2, 256, true>, grouped(8), qt_history_stride(4, 2, true)}; return true;
    case 10: c = {quantize_tiles_optimized_kernel<5, 2, 256, true>, grouped(10), qt_history_stride(5, 2, true)}; return true;
    }
    return false;
}

// in [n,256] float -> out [n,256] codebook values, win [n,256] 16-bit windows. n = 0 returns the scratch size in
// bytes. A negative result is an error.
extern "C" long band_encode(const float* in, float* out, uint16_t* win, long n, int k2, void* scratch, long scratch_bytes) {
    Choice c;
    if (!choose(k2, c)) return -1;
    if (cudaFuncSetAttribute(c.kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, c.shared)) return -2;
    cudaFuncAttributes a;
    if (cudaFuncGetAttributes(&a, c.kernel)) return -3;
    int blocks, dev;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, c.kernel, a.maxThreadsPerBlock, c.shared)) return -4;
    cudaDeviceProp p;
    if (cudaGetDevice(&dev) || cudaGetDeviceProperties(&p, dev)) return -5;
    long wave = (long)blocks * p.multiProcessorCount * 4;
    if (!n) return wave * 256 * c.history;
    wave = std::min(wave, scratch_bytes / (256 * c.history)); // blocks index the scratch memory by blockIdx
    if (wave < 1) return -6;
    for (long i = 0; i < n; i += wave) {
        int m = (int)std::min(wave, n - i);
        c.kernel<<<m, a.maxThreadsPerBlock, c.shared, 0>>>(in + 256 * i, out + 256 * i, win + 256 * i, nullptr,
                                                           (uint16_t*)scratch, nullptr, 256);
        if (cudaPeekAtLastError()) {
            fprintf(stderr, "encoder launch: %s\n", cudaGetErrorString(cudaGetLastError()));
            return -7;
        }
    }
    return wave;
}
