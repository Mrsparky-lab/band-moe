#pragma once
// SPDX-License-Identifier: Apache-2.0 AND MIT
// Tail-biting trellis search for 1 to 3 bits. Derived from ExLlamaV3's grouped and fractional solvers
// (MIT, Copyright (c) 2025 Turboderp, see THIRD_PARTY_LICENSES.md): the same search with the same results,
// but the winning branches are recorded with fewer instructions.
//
// costs are nonnegative fp16, so as packed 16-bit integers  (best + 0x7fff - cand)  has its top bit set exactly when
// cand < best (no borrow between halves): one integer add gives the winner of both lanes, one half2 min gives the cost;
// ties keep the lowest branch, as in the original.
#include "quantize_tiles_optimized.cuh"
#define SEARCH_THREADS 1024
union H2 {
    half2 h;
    uint32_t u;
};
__device__ __forceinline__ uint32_t f_lt(half2 best, half2 cand) {
    H2 a, b;
    a.h = best;
    b.h = cand;
    return a.u + 0x7fff7fffu - b.u;
}
__device__ __forceinline__ uint32_t f_sel(uint32_t m, uint32_t a, uint32_t b) {
    return (m & a) | (~m & b);
} // bitwise, only bits 15 and 31 matter
template <int LV> struct Node {
    half2 c;
    uint32_t b[LV];
};
template <> struct Node<0> {
    half2 c;
};
// recursive tournament over branches b0..b0+2^LV-1 for V pairs at once; predecessor costs are loaded once per branch
template <int LV, int KIN, int KOUT, int V> struct Tour {
    static __device__ __forceinline__ void run(int b0, int edge, int g, half2 x, const half* __restrict__ costs,
                                               const half2 (&val)[32], Node<LV> (&o)[V]) {
        Node<LV - 1> l[V], r[V];
        Tour<LV - 1, KIN, KOUT, V>::run(b0, edge, g, x, costs, val, l);
        Tour<LV - 1, KIN, KOUT, V>::run(b0 + (1 << (LV - 1)), edge, g, x, costs, val, r);
#pragma unroll
        for (int j = 0; j < V; ++j) {
            uint32_t m = f_lt(l[j].c, r[j].c);
            o[j].c = __hmin2(l[j].c, r[j].c);
            o[j].b[LV - 1] = m;
            if constexpr (LV > 1) {
#pragma unroll
                for (int k = 0; k < LV - 1; ++k)
                    o[j].b[k] = f_sel(m, r[j].b[k], l[j].b[k]);
            }
        }
    }
};
template <int KIN, int KOUT, int V> struct Tour<0, KIN, KOUT, V> {
    static __device__ __forceinline__ void run(int b, int edge, int g, half2 x, const half* __restrict__ costs,
                                               const half2 (&val)[32], Node<0> (&o)[V]) {
        constexpr int edges = 65536 >> KOUT, groups = edges / (2 * V * SEARCH_THREADS), NP = (2 * V) >> KIN;
        const int p = (b * edges + edge) >> KIN;
#pragma unroll
        for (int j = 0; j < V; ++j) {
            half2 old;
            if constexpr (NP <= 1)
                old = __half2half2(costs[p]);
            else {
                half2 w = reinterpret_cast<const half2*>(costs)[(p >> 1) + (((2 * j) >> KIN) >> 1)];
                old = (((2 * j) >> KIN) & 1) ? __high2half2(w) : __low2half2(w);
            }
            half2 d = __hsub2(val[(b * groups + g) * V + j], x);
            o[j].c = __hfma2(d, d, old);
        }
    }
};
template <int KIN, int KOUT, int V, bool TRACE>
__device__ __forceinline__ uint32_t f_step(half2 x, const half* __restrict__ costs, half* __restrict__ next,
                                           const half2 (&val)[32]) {
    constexpr int edges = 65536 >> KOUT, groups = edges / (2 * V * SEARCH_THREADS);
    static_assert(groups >= 1);
    uint32_t h = 0;
    constexpr bool INP = KIN == 1 && KOUT == 1;
    half2 pend[INP ? groups * V : 1]; // 1 bit: one shared buffer (64 KB), new costs wait in registers
#pragma unroll
    for (int g = 0; g < groups; ++g) {
        const int edge = (g * SEARCH_THREADS + threadIdx.x) * 2 * V;
        if constexpr (TRACE) {
            Node<KOUT> o[V];
            Tour<KOUT, KIN, KOUT, V>::run(0, edge, g, x, costs, val, o);
#pragma unroll
            for (int j = 0; j < V; ++j) {
                if constexpr (INP)
                    pend[g * V + j] = o[j].c;
                else
                    reinterpret_cast<half2*>(next + edge)[j] = o[j].c;
#pragma unroll
                for (int k = 0; k < KOUT; ++k)
                    h = f_sel(0x80008000u, o[j].b[k], h >> 1);
            }
        } else {
            half2 best[V];
#pragma unroll
            for (int b = 0; b < (1 << KOUT); ++b) {
                Node<0> o[V];
                Tour<0, KIN, KOUT, V>::run(b, edge, g, x, costs, val, o);
#pragma unroll
                for (int j = 0; j < V; ++j)
                    best[j] = b ? __hmin2(best[j], o[j].c) : o[j].c;
            }
#pragma unroll
            for (int j = 0; j < V; ++j)
                if constexpr (INP)
                    pend[g * V + j] = best[j];
                else
                    reinterpret_cast<half2*>(next + edge)[j] = best[j];
        }
    }
    if constexpr (INP) {
        __syncthreads();
#pragma unroll
        for (int g = 0; g < groups; ++g)
#pragma unroll
            for (int j = 0; j < V; ++j)
                reinterpret_cast<half2*>(next + (g * SEARCH_THREADS + threadIdx.x) * 2 * V)[j] = pend[g * V + j];
    }
    return h;
}
template <int KOUT, int V>
__device__ __forceinline__ uint32_t f_win(const uint32_t* __restrict__ hist, int i, uint32_t edge) {
    constexpr int M = (32 >> KOUT) * KOUT;
    int pair = edge >> 1, j = pair % V, t = (pair / V) % SEARCH_THREADS, g = pair / V / SEARCH_THREADS,
        q = (g * V + j) * KOUT;
    uint32_t w = hist[i * SEARCH_THREADS + t] >> ((edge & 1) * 16 + 16 - M + q);
    return ((w & ((1u << KOUT) - 1)) << (16 - KOUT)) | edge;
}
// KA bits at even positions, KB at odd ones
template <int KA, int KB, int V>
__global__ __launch_bounds__(SEARCH_THREADS, 1) void search_kernel(const float* __restrict__ in,
                                                                   float* __restrict__ out, uint16_t* __restrict__ ids,
                                                                   half*, uint16_t* __restrict__ hs, const half2*, const int) {
    constexpr int N = 65536 >> KA;
    extern __shared__ uint32_t shared[];
    half *wide = reinterpret_cast<half*>(shared), *nar = wide + (KA == 1 && KB == 1 ? 0 : N);
    const int t = threadIdx.x, base = blockIdx.x * 256;
    uint32_t* hist = reinterpret_cast<uint32_t*>(hs) + (size_t)base * SEARCH_THREADS;
    half2 val[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        uint32_t s = 2 * (((j / V) * SEARCH_THREADS + t) * V + (j % V));
        val[j] = decode_3inst_2<2>(s, s + 1);
    }
    for (int pass = 0; pass < 2; ++pass) {
        const int start = pass ? (int)shared[0] : 0;
        if (pass)
            __syncthreads();
        for (int i = t; i < N / 2; i += SEARCH_THREADS) {
            uint32_t a = !pass || start == i * 2 ? 0 : 0x7c00, b = !pass || start == i * 2 + 1 ? 0 : 0x7c00;
            shared[i] = a | (b << 16);
        }
        __syncthreads();
#pragma unroll 1
        for (int i = pass ? 0 : 0; i < (pass ? 256 : 256); i += 2) {
            const int r = i ^ (pass ? 0 : 128);
            half2 x0 = __half2half2(__float2half_rn(in[base + r])),
                  x1 = __half2half2(__float2half_rn(in[base + r + 1]));
            if (pass || i >= 128) {
                hist[r * SEARCH_THREADS + t] = f_step<KA, KB, V, true>(x0, wide, nar, val);
                __syncthreads();
                hist[(r + 1) * SEARCH_THREADS + t] = f_step<KB, KA, V, true>(x1, nar, wide, val);
                __syncthreads();
            } else {
                f_step<KA, KB, V, false>(x0, wide, nar, val);
                __syncthreads();
                f_step<KB, KA, V, false>(x1, nar, wide, val);
                __syncthreads();
            }
        }
        if (!pass) {
            uint32_t best = 0x7c00ffffu;
            for (int e = t; e < N; e += SEARCH_THREADS) {
                unsigned v = e & 1023,
                         rank = ((__brev(v >> 5) >> 27) << 10) | ((__brev(v & 31) >> 27) << 5) | (e >> 10);
                best = min(best, ((uint32_t)__half_as_ushort(wide[e]) << 16) | rank);
            }
            best = qt_warp_min(best);
            __syncthreads();
            if ((t & 31) == 0)
                shared[t >> 5] = best;
            __syncthreads();
            if (t < 32) {
                best = qt_warp_min(shared[t]);
                if (t == 0) {
                    unsigned rank = best & 65535,
                             v = ((__brev(rank >> 10) >> 27) << 5) | (__brev((rank >> 5) & 31) >> 27);
                    uint32_t edge = best >= 0x7c000000u ? 0 : (((rank & 31) << 10) | v);
#pragma unroll 1
                    for (int i = 126; i >= 0; i -= 2) {
                        edge = f_win<KA, V>(hist, i + 1, edge) >> KB;
                        edge = f_win<KB, V>(hist, i, edge) >> KA;
                    }
                    shared[0] = edge;
                }
            }
        } else if (t == 0) {
            uint32_t edge = start;
#pragma unroll 1
            for (int i = 254; i >= 0; i -= 2) {
                uint32_t c = f_win<KA, V>(hist, i + 1, edge);
                shared[i + 1] = c;
                edge = c >> KB;
                c = f_win<KB, V>(hist, i, edge);
                shared[i] = c;
                edge = c >> KA;
            }
        }
        __syncthreads();
    }
    if (t < 256) {
        uint32_t c = shared[t];
        ids[base + t] = (uint16_t)c;
        out[base + t] = __half2float(decode_3inst<2>(c));
    }
}
