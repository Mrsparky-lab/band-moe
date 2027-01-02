// CUDA kernels for the "band" expert format (see FORMAT.md). Plain C interface, used by kernels.py through ctypes.
// SPDX-License-Identifier: Apache-2.0
//
// The codebook (mul1, 16-bit window) is ExLlamaV3's. The prompt path multiplies with the tensor cores
// (mma m16n8k16) the way ExLlamaV3's kernels do. ExLlamaV3 is MIT, Copyright (c) 2025 Turboderp:
// see THIRD_PARTY_LICENSES.md.
//
// Writing path (few tokens):  kR rotate input -> kA gate/up -> kB activation + down -> kO weighted sum
// Prompt path (many tokens):  kRh rotate -> kPA gate/up -> kPH activation -> kPB down -> kPG weighted sum
// kD unpacks whole experts and is only used by the tests.
#include <cuda_fp16.h>
#ifdef __CUDACC_RTC__ // compiled on the spot by runtime.py (Windows): kernels only, no C++ compiler and no host headers
using uint8_t = unsigned char;
using uint32_t = unsigned int;
using int64_t = long long;
#else
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#endif
#define MUL 0x83DCD12Du
#define KS 8  // k-splits of a gate/up unit
#define NS 16 // n-splits of a down unit
#define H 2048
#define I 512
struct BandLayer {
    const uint32_t* tr;
    const int64_t* off;
    const uint8_t* k2;
    const uint8_t* cs[3];
    const uint8_t* rs[3];
    const float* rng;
    float go[11];
};
struct BandCall {
    const half* x;
    const float* sgn;
    const int64_t* sel;
    const half* rw;
    const float* add;
    const float* zg;
    float* out;
    float* xr;
    float* pa;
    float* pb;
    int m;
    int topk;
};
__device__ __forceinline__ float scale(const float* rng, int e, int j, int q) {
    return exp2f(rng[(e * 6 + j) * 2] + rng[(e * 6 + j) * 2 + 1] * (float)q);
}
// constants of the EXL3 mul1 codebook: value = ((1024 + bytesum) * CB + BIAS)
#define CB_K 0.006767272949f
#define CB_B (1024.f * CB_K - 10.3828125f)
template <int K2> struct Tile { // lane-constant metadata for 8 consecutive ring positions 8*lane .. 8*lane+7
    int w0, w1, w2, o;
    static constexpr int NW = 4 * K2, R = 128 * K2;
    static __device__ constexpr int end(int j) {
        return (j >> 1) * K2 + ((j & 1) ? K2 : (K2 >> 1));
    }
    __device__ __forceinline__ Tile(int lane) {
        int s = (4 * lane * K2 + end(0) - 16 + R) % R;
        w0 = s >> 5;
        o = s & 31;
        w1 = (w0 + 1) % NW;
        w2 = (w0 + 2) % NW;
    }
    template <int J> static __device__ __forceinline__ float val(uint32_t A, uint32_t B) {
        constexpr int d = end(J) - end(0);
        uint32_t w;
        if constexpr (d <= 16)
            w = (A >> (16 - d)) & 0xffffu;
        else if constexpr (d < 32)
            w = __funnelshift_l(B, A, d) >> 16;
        else
            w = (d == 32 ? B >> 16 : (B << (d - 32)) >> 16);
        return __uint_as_float(__dp4a(w * MUL, 0x01010101u, 0x4B000000u)) - 8388608.f;
    }
    __device__ __forceinline__ void words(const uint32_t* t, uint32_t& A, uint32_t& B) const {
        uint32_t a = t[w0], b = t[w1];
        A = __funnelshift_l(b, a, o);
        if constexpr (K2 == 10) {
            uint32_t c = t[w2];
            B = __funnelshift_l(c, b, o);
        } else
            B = b << o;
    }
};
template <int K2>
__device__ __forceinline__ float dot8(const Tile<K2>& T, const uint32_t* t, const float4& x0, const float4& x1,
                                      float acc) {
    uint32_t A, B;
    T.words(t, A, B);
    acc = fmaf(x0.x, Tile<K2>::template val<0>(A, B), acc);
    acc = fmaf(x0.y, Tile<K2>::template val<1>(A, B), acc);
    acc = fmaf(x0.z, Tile<K2>::template val<2>(A, B), acc);
    acc = fmaf(x0.w, Tile<K2>::template val<3>(A, B), acc);
    acc = fmaf(x1.x, Tile<K2>::template val<4>(A, B), acc);
    acc = fmaf(x1.y, Tile<K2>::template val<5>(A, B), acc);
    acc = fmaf(x1.z, Tile<K2>::template val<6>(A, B), acc);
    acc = fmaf(x1.w, Tile<K2>::template val<7>(A, B), acc);
    return acc;
}
#define SWITCH_K2(k, F)                                                                                                \
    switch (k) {                                                                                                       \
    case 2:                                                                                                            \
        F(2);                                                                                                          \
        break;                                                                                                         \
    case 3:                                                                                                            \
        F(3);                                                                                                          \
        break;                                                                                                         \
    case 4:                                                                                                            \
        F(4);                                                                                                          \
        break;                                                                                                         \
    case 5:                                                                                                            \
        F(5);                                                                                                          \
        break;                                                                                                         \
    case 6:                                                                                                            \
        F(6);                                                                                                          \
        break;                                                                                                         \
    case 8:                                                                                                            \
        F(8);                                                                                                          \
        break;                                                                                                         \
    case 10:                                                                                                           \
        F(10);                                                                                                         \
        break;                                                                                                         \
    default:                                                                                                           \
        break;                                                                                                         \
    }
// ---- R: xr = (x*sgn) H_2048 / sqrt(2048), one block per token
__global__ __launch_bounds__(512) void kR(BandCall c) {
    __shared__ float s[H];
    int t = threadIdx.x, m = blockIdx.x;
    for (int i = 0; i < 4; i++) {
        int j = t + 512 * i;
        s[j] = __half2float(c.x[m * H + j]) * c.sgn[j] * 0.0220970869f;
    }
    for (int st = 1; st < 1024; st <<= 2) {
        __syncthreads();
        int lo = t & (st - 1), b = ((t - lo) << 2) | lo;
        float p = s[b], q = s[b + st], r = s[b + 2 * st], v = s[b + 3 * st];
        float pq = p + q, pm = p - q, rv = r + v, rm = r - v;
        s[b] = pq + rv;
        s[b + st] = pm + rm;
        s[b + 2 * st] = pq - rv;
        s[b + 3 * st] = pm - rm;
    }
    __syncthreads();
    {
        float p = s[t], q = s[t + 1024], r = s[t + 512], v = s[t + 1536];
        float* o = c.xr + m * H;
        o[t] = p + q;
        o[t + 1024] = p - q;
        o[t + 512] = r + v;
        o[t + 1536] = r - v;
    }
}
// ---- A: gate/up partial sums. block = (slot, gate|up, band, ksplit): 8 row tiles x 32 col tiles, one warp per row
// tile
template <int K2>
__device__ __forceinline__ float runA(const uint32_t* base, const float* xs, const float* sx, int warp, int lane) {
    Tile<K2> T(lane);
    float acc = 0.f, sb = 0.f;
    const uint32_t* t = base + (size_t)warp * 128 * 4 * K2;
    int g = lane & 1;
#pragma unroll 1
    for (int c = 0; c < 128 / KS; c++) {
        const float4* X = (const float4*)(xs + c * 16 + g * 8);
        acc = dot8<K2>(T, t + c * 4 * K2, X[0], X[1], acc);
        sb += sx[c * 2 + g];
    }
    return CB_K * acc + CB_B * sb;
}
__global__ __launch_bounds__(256) void kA(BandLayer L, BandCall c) {
    constexpr int NC = H / KS;
    __shared__ float xs[NC];
    __shared__ float sx[NC / 8];
    int b = blockIdx.x, ks = b % KS;
    b /= KS;
    int band = b & 3;
    b >>= 2;
    int p = b & 1, slot = b >> 1;
    int tok = slot / c.topk;
    int e = (int)c.sel[slot];
    float* out = c.pa + (((size_t)(slot * 2 + p) * 4 + band) * KS + ks) * 128;
    int t = threadIdx.x;
    int k = L.k2[e * 12 + 4 * p + band];
    if (!k) {
        if (t < 128)
            out[t] = 0.f;
        return;
    }
    const float* x = c.xr + tok * H + ks * NC;
    for (int i = 0; i < NC / 256; i++) {
        int j = t + 256 * i;
        xs[j] = x[j] * scale(L.rng, e, 2 * p, (p ? L.cs[1] : L.cs[0])[e * 128 + (ks * NC + j) / 16]);
    }
    __syncthreads();
    if (t < NC / 8) {
        float v = 0;
        for (int i = 0; i < 8; i++)
            v += xs[t * 8 + i];
        sx[t] = v;
    }
    __syncthreads();
    const uint32_t* base = L.tr + (L.off[e * 12 + 4 * p + band] >> 2) + (size_t)ks * (128 / KS) * 4 * k;
    int w = t >> 5, l = t & 31;
    float v = 0;
#define FA(K) v = L.go[K] * runA<K>(base, xs, sx, w, l)
    SWITCH_K2(k, FA)
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    if (!(l & 1))
        out[w * 16 + (l >> 1)] = v;
}
// ---- B: activation + down partial sums. block = (slot, band, nsplit): 16 row tiles x 8 col tiles
template <int K2> __device__ __forceinline__ float runB(const uint32_t* t, const float* h, const float* sx, int lane) {
    Tile<K2> T(lane);
    float acc = 0.f, sb = 0.f;
    int g = lane & 1;
#pragma unroll 1
    for (int c = 0; c < 8; c++) {
        const float4* X = (const float4*)(h + c * 16 + g * 8);
        acc = dot8<K2>(T, t + c * 4 * K2, X[0], X[1], acc);
        sb += sx[c * 2 + g];
    }
    return CB_K * acc + CB_B * sb;
}
__global__ __launch_bounds__(256) void kB(BandLayer L, BandCall c) {
    __shared__ float h[128];
    __shared__ float sx[16];
    int b = blockIdx.x, ns = b % NS;
    b /= NS;
    int band = b & 3, slot = b >> 2;
    int e = (int)c.sel[slot];
    int t = threadIdx.x;
    int k = L.k2[e * 12 + 8 + band];
    float* out = c.pb + ((size_t)slot * 4 + band) * H + ns * (H / NS);
    if (!k) {
        if (t < H / NS) // this block owns H / NS outputs; more would wipe the results of the next one
            out[t] = 0.f;
        return;
    }
    if (t < 128) {
        int col = band * 128 + t, n = I - 1 - col, nb = n >> 7, ni = n & 127;
        float g = 0, u = 0;
        const float* P = c.pa + (size_t)slot * 2 * 4 * KS * 128;
        for (int s = 0; s < KS; s++) {
            g += P[(nb * KS + s) * 128 + ni];
            u += P[((4 + nb) * KS + s) * 128 + ni];
        }
        g *= scale(L.rng, e, 1, L.rs[0][e * I + n]);
        u *= scale(L.rng, e, 3, L.rs[1][e * I + n]);
        h[t] = g / (1.f + expf(-g)) * u * scale(L.rng, e, 4, L.cs[2][e * 32 + col / 16]);
    }
    __syncthreads();
    if (t < 16) {
        float v = 0;
        for (int i = 0; i < 8; i++)
            v += h[t * 8 + i];
        sx[t] = v;
    }
    __syncthreads();
    int w = t >> 5, l = t & 31;
    const uint32_t* base = L.tr + (L.off[e * 12 + 8 + band] >> 2) + (size_t)ns * (1024 / NS) * 4 * k;
    for (int r = 0; r < 16 / NS; r++) {
        float v = 0;
        int rt = w * (16 / NS) + r;
        const uint32_t* tp = base + (size_t)rt * 8 * 4 * k;
#define FB(K) v = L.go[K] * runB<K>(tp, h, sx, l)
        SWITCH_K2(k, FB)
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (!(l & 1))
            out[rt * 16 + (l >> 1)] = v;
    }
}
// ---- O: weighted sum over the token's experts, optional add (shared expert)
__global__ void kO(BandLayer L, BandCall c) {
    int m = blockIdx.y, r = blockIdx.x * 256 + threadIdx.x;
    float a = 0;
    for (int s = 0; s < c.topk; s++) {
        int slot = m * c.topk + s;
        int e = (int)c.sel[slot];
        const float* P = c.pb + (size_t)slot * 4 * H + r;
        a += (P[0] + P[H] + P[2 * H] + P[3 * H]) * scale(L.rng, e, 5, L.rs[2][e * H + r]) * __half2float(c.rw[slot]);
    }
    c.out[(size_t)m * H + r] =
        a + (c.add ? c.add[(size_t)m * H + r] * (c.zg ? 1.f / (1.f + expf(-c.zg[m])) : 1.f) : 0.f);
}
// ---- D: decode one expert to dense fp16 with all scales (stored domains). block = (unit, 128 tiles)
template <int K2> __device__ __forceinline__ void run8(const Tile<K2>& T, const uint32_t* t, float* v) {
    uint32_t A, B;
    T.words(t, A, B);
    v[0] = Tile<K2>::template val<0>(A, B);
    v[1] = Tile<K2>::template val<1>(A, B);
    v[2] = Tile<K2>::template val<2>(A, B);
    v[3] = Tile<K2>::template val<3>(A, B);
    v[4] = Tile<K2>::template val<4>(A, B);
    v[5] = Tile<K2>::template val<5>(A, B);
    v[6] = Tile<K2>::template val<6>(A, B);
    v[7] = Tile<K2>::template val<7>(A, B);
}
__global__ __launch_bounds__(256) void kD(BandLayer L, const int* ex, half* W) { // W [n, 3, 512*2048]
    int b = blockIdx.x, part = b & 7;
    b >>= 3;
    int u = b % 12, i = b / 12, e = ex[i], p = u >> 2, band = u & 3;
    int k = L.k2[e * 12 + u];
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    half* o = W + (size_t)(i * 3 + p) * (I * H);
    const uint32_t* base = L.tr + (L.off[e * 12 + u] >> 2);
    int j = 2 * p;
    for (int q = 0; q < 16; q++) {
        int ti = part * 128 + w * 16 + q;
        int rt, ct;
        if (p < 2) {
            rt = band * 8 + ti / 128;
            ct = ti % 128;
        } else {
            rt = ti / 8;
            ct = band * 8 + ti % 8;
        }
        int row = rt * 16 + (l >> 1), col = ct * 16 + (l & 1) * 8, C = p < 2 ? H : I;
        float v[8], go = 0.f;
        if (k) {
            const uint32_t* t = base + (size_t)ti * 4 * k;
#define FD(K)                                                                                                          \
    run8<K>(Tile<K>(l), t, v);                                                                                         \
    go = L.go[K]
            SWITCH_K2(k, FD)
            float s = go *
                      scale(L.rng, e, j,
                            (p == 0   ? L.cs[0]
                             : p == 1 ? L.cs[1]
                                      : L.cs[2])[e * (C / 16) + ct]) *
                      scale(L.rng, e, j + 1,
                            (p == 0   ? L.rs[0]
                             : p == 1 ? L.rs[1]
                                      : L.rs[2])[e * (p < 2 ? I : H) + row]);
            for (int z = 0; z < 8; z++)
                v[z] = (v[z] * CB_K + CB_B) * s;
        } else
            for (int z = 0; z < 8; z++)
                v[z] = 0.f;
        half2* d = (half2*)(o + (size_t)row * C + col);
        for (int z = 0; z < 4; z++)
            d[z] = __floats2half2_rn(v[2 * z], v[2 * z + 1]);
    }
}

// ==== prompt path: each tile is decoded ONCE into shared memory and multiplied with up to 64 tokens by the tensor
// cores (mma m16n8k16, as ExLlamaV3's kernels do). chunk = up to 64 rows (token assignments) of one expert. Rows are
// the assignments sorted by expert.
#define PR 64
#define PC 4 // tile columns per stage
struct BandPrompt {
    const half* xr;
    const int* tok;
    const half* rw;
    const int* chunk; /* [n][3]: expert, first row, rows */
    float* gu;        /* [rows][2][512] */
    half* h;          /* [rows][512], stored order, scaled */
    float* d;         /* [rows][2048] */
    const int* inv;
    const float* add;
    const float* zg;
    float* out;
    int rows;
    int m;
    int topk;
    int nchunk;
};
__global__ __launch_bounds__(512) void kRh(const half* x, const float* sgn, half* o_) {
    __shared__ float s[H];
    int t = threadIdx.x, m = blockIdx.x;
    for (int i = 0; i < 4; i++) {
        int j = t + 512 * i;
        s[j] = __half2float(x[(size_t)m * H + j]) * sgn[j] * 0.0220970869f;
    }
    for (int st = 1; st < 1024; st <<= 2) {
        __syncthreads();
        int lo = t & (st - 1), b = ((t - lo) << 2) | lo;
        float p = s[b], q = s[b + st], r = s[b + 2 * st], v = s[b + 3 * st];
        float pq = p + q, pm = p - q, rv = r + v, rm = r - v;
        s[b] = pq + rv;
        s[b + st] = pm + rm;
        s[b + 2 * st] = pq - rv;
        s[b + 3 * st] = pm - rm;
    }
    __syncthreads();
    {
        float p = s[t], q = s[t + 1024], r = s[t + 512], v = s[t + 1536];
        half* o = o_ + (size_t)m * H;
        o[t] = __float2half(p + q);
        o[t + 1024] = __float2half(p - q);
        o[t + 512] = __float2half(r + v);
        o[t + 1536] = __float2half(r - v);
    }
}
__device__ __forceinline__ void mma16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                      uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// decode PC neighbouring tiles of one row tile into B[ct][n][k]
template <int K2> __device__ __forceinline__ void stageB(const uint32_t* t, half* B, int w, int lane, float go) {
    Tile<K2> T(lane);
    uint32_t A_[PC], B_[PC];
#pragma unroll
    for (int c = 0; c < PC; c++)
        T.words(t + c * 4 * K2, A_[c], B_[c]);
    int n = w * 16 + (lane >> 1), k = (lane & 1) * 8;
    float a = CB_K * go, b = CB_B * go;
#pragma unroll
    for (int c = 0; c < PC; c++) {
        half2* o = (half2*)(B + (c * 128 + n) * 16 + k);
        uint32_t A = A_[c], Bw = B_[c];
        o[0] = __floats2half2_rn(Tile<K2>::template val<0>(A, Bw) * a + b, Tile<K2>::template val<1>(A, Bw) * a + b);
        o[1] = __floats2half2_rn(Tile<K2>::template val<2>(A, Bw) * a + b, Tile<K2>::template val<3>(A, Bw) * a + b);
        o[2] = __floats2half2_rn(Tile<K2>::template val<4>(A, Bw) * a + b, Tile<K2>::template val<5>(A, Bw) * a + b);
        o[3] = __floats2half2_rn(Tile<K2>::template val<6>(A, Bw) * a + b, Tile<K2>::template val<7>(A, Bw) * a + b);
    }
}
// multiply the staged tiles: warp w owns outputs w*16 .. w*16+15; acc[mb][nb][4]
__device__ __forceinline__ void stageM(const half* A, const half* B, float acc[PR / 16][2][4], int mbs, int w,
                                       int lane) {
    int r = lane >> 2, k = (lane & 3) * 2;
#pragma unroll 1
    for (int c = 0; c < PC; c++) {
        uint32_t b[2][2];
#pragma unroll
        for (int nb = 0; nb < 2; nb++) {
            const half* p = B + (c * 128 + w * 16 + nb * 8 + r) * 16 + k;
            b[nb][0] = *(const uint32_t*)p;
            b[nb][1] = *(const uint32_t*)(p + 8);
        }
#pragma unroll
        for (int mb = 0; mb < PR / 16; mb++)
            if (mb < mbs) {
                const half* q = A + (c * PR + mb * 16 + r) * 16 + k;
                uint32_t a0 = *(const uint32_t*)q, a2 = *(const uint32_t*)(q + 8), a1 = *(const uint32_t*)(q + 128),
                         a3 = *(const uint32_t*)(q + 136);
                mma16(acc[mb][0], a0, a1, a2, a3, b[0][0], b[0][1]);
                mma16(acc[mb][1], a0, a1, a2, a3, b[1][0], b[1][1]);
            }
    }
}
#define ACC0                                                                                                           \
    float acc[PR / 16][2][4];                                                                                          \
    for (int i = 0; i < PR / 16; i++)                                                                                  \
        for (int j = 0; j < 2; j++)                                                                                    \
            for (int k_ = 0; k_ < 4; k_++)                                                                             \
                acc[i][j][k_] = 0.f;
// gate/up: block = (chunk, gate|up, band)
__global__ __launch_bounds__(256) void kPA(BandLayer L, BandPrompt c) {
    __shared__ __align__(16) half B[PC * 128 * 16];
    __shared__ __align__(16) half A[PC * PR * 16];
    __shared__ float cs[128];
    int b = blockIdx.x, band = b & 3, p = (b >> 2) & 1;
    const int* ch = c.chunk + (b >> 3) * 3;
    int e = ch[0], r0 = ch[1], nr = ch[2], t = threadIdx.x, w = t >> 5, l = t & 31;
    int k = L.k2[e * 12 + 4 * p + band];
    int mbs = (nr + 15) / 16;
    float* out = c.gu + ((size_t)r0 * 2 + p) * I + band * 128; // row stride 2*I
    if (!k) {
        for (int r = t / 128; r < nr; r += 2)
            out[(size_t)r * 2 * I + (t & 127)] = 0.f;
        return;
    }
    if (t < 128)
        cs[t] = scale(L.rng, e, 2 * p, (p ? L.cs[1] : L.cs[0])[e * 128 + t]);
    ACC0 const uint32_t* base = L.tr + (L.off[e * 12 + 4 * p + band] >> 2) + (size_t)w * 128 * 4 * k;
    for (int s = 0; s < 128; s += PC) {
        __syncthreads();
        for (int i = 0; i < PC * PR / 64; i++) {
            int j = (i << 6) + (t >> 2), ct = j / PR, r = j % PR, q = (t & 3) * 4; // 4 values per thread and step
            half2 v0 = __float2half2_rn(0.f), v1 = v0;
            if (r < nr) {
                const half2* X = (const half2*)(c.xr + (size_t)c.tok[r0 + r] * H + (s + ct) * 16 + q);
                half2 f = __float2half2_rn(cs[s + ct]);
                v0 = __hmul2(X[0], f);
                v1 = __hmul2(X[1], f);
            }
            half2* o = (half2*)(A + (ct * PR + r) * 16 + q);
            o[0] = v0;
            o[1] = v1;
        }
#define FPA(K) stageB<K>(base + (size_t)s * 4 * K, B, w, l, L.go[K])
        SWITCH_K2(k, FPA)
        __syncthreads();
        stageM(A, B, acc, mbs, w, l);
    }
    int r = l >> 2, n = w * 16 + (l & 3) * 2;
    const uint8_t* q = (p ? L.rs[1] : L.rs[0]) + e * I + band * 128 + n;
    float s0 = scale(L.rng, e, 2 * p + 1, q[0]), s1 = scale(L.rng, e, 2 * p + 1, q[1]),
          s2 = scale(L.rng, e, 2 * p + 1, q[8]), s3 = scale(L.rng, e, 2 * p + 1, q[9]);
    for (int mb = 0; mb < mbs; mb++)
        for (int hh = 0; hh < 2; hh++) {
            int row = mb * 16 + r + hh * 8;
            if (row < nr) {
                float* o = out + (size_t)row * 2 * I + n;
                o[0] = acc[mb][0][2 * hh] * s0;
                o[1] = acc[mb][0][2 * hh + 1] * s1;
                o[8] = acc[mb][1][2 * hh] * s2;
                o[9] = acc[mb][1][2 * hh + 1] * s3;
            }
        }
}
// activation, into the down projection's stored column order, column scale applied
__global__ __launch_bounds__(256) void kPH(BandLayer L, BandPrompt c) {
    const int* ch = c.chunk + blockIdx.x * 3;
    int e = ch[0], r0 = ch[1], nr = ch[2];
    for (int j = threadIdx.x; j < nr * I; j += 256) {
        int r = j / I, n = j % I, col = I - 1 - n;
        const float* g = c.gu + ((size_t)(r0 + r) * 2) * I + n;
        float v = g[0] / (1.f + expf(-g[0])) * g[I] * scale(L.rng, e, 4, L.cs[2][e * 32 + col / 16]);
        c.h[(size_t)(r0 + r) * I + col] = __float2half(fminf(fmaxf(v, -65000.f), 65000.f));
    }
}
// down: block = (chunk, 128 outputs), walks all four input bands, each with its own rate
__global__ __launch_bounds__(256) void kPB(BandLayer L, BandPrompt c) {
    __shared__ __align__(16) half B[PC * 128 * 16];
    __shared__ __align__(16) half A[PC * PR * 16];
    int part = blockIdx.x & 15;
    const int* ch = c.chunk + (blockIdx.x >> 4) * 3;
    int e = ch[0], r0 = ch[1], nr = ch[2], t = threadIdx.x, w = t >> 5, l = t & 31, mbs = (nr + 15) / 16;
    ACC0 for (int s = 0; s < 32; s += PC) {
        int band = s >> 3, k = L.k2[e * 12 + 8 + band];
        if (!k)
            continue;
        __syncthreads();
        for (int i = 0; i < PC * PR / 64; i++) {
            int j = (i << 6) + (t >> 2), ct = j / PR, r = j % PR, q = (t & 3) * 4;
            uint2 v = make_uint2(0, 0);
            if (r < nr)
                v = *(const uint2*)(c.h + (size_t)(r0 + r) * I + (s + ct) * 16 + q);
            *(uint2*)(A + (ct * PR + r) * 16 + q) = v;
        }
        const uint32_t* base = L.tr + (L.off[e * 12 + 8 + band] >> 2) + (size_t)((part * 8 + w) * 8 + (s & 7)) * 4 * k;
#define FPB(K) stageB<K>(base, B, w, l, L.go[K])
        SWITCH_K2(k, FPB)
        __syncthreads();
        stageM(A, B, acc, mbs, w, l);
    }
    int r = l >> 2, n = part * 128 + w * 16 + (l & 3) * 2;
    const uint8_t* q = L.rs[2] + e * H + n;
    float s0 = scale(L.rng, e, 5, q[0]), s1 = scale(L.rng, e, 5, q[1]), s2 = scale(L.rng, e, 5, q[8]),
          s3 = scale(L.rng, e, 5, q[9]);
    for (int mb = 0; mb < mbs; mb++)
        for (int hh = 0; hh < 2; hh++) {
            int row = mb * 16 + r + hh * 8;
            if (row < nr) {
                float f = __half2float(c.rw[r0 + row]);
                float* o = c.d + (size_t)(r0 + row) * H + n;
                o[0] = acc[mb][0][2 * hh] * s0 * f;
                o[1] = acc[mb][0][2 * hh + 1] * s1 * f;
                o[8] = acc[mb][1][2 * hh] * s2 * f;
                o[9] = acc[mb][1][2 * hh + 1] * s3 * f;
            }
        }
}
__global__ __launch_bounds__(256) void kPG(BandPrompt c) {
    int m = blockIdx.y, r = blockIdx.x * 256 + threadIdx.x;
    float a = 0;
    for (int s = 0; s < c.topk; s++)
        a += c.d[(size_t)c.inv[m * c.topk + s] * H + r];
    c.out[(size_t)m * H + r] =
        a + (c.add ? c.add[(size_t)m * H + r] * (c.zg ? 1.f / (1.f + expf(-c.zg[m])) : 1.f) : 0.f);
}
#ifndef __CUDACC_RTC__ // runtime.py starts the kernels itself; keep the two in step
#define CK(x)                                                                                                          \
    {                                                                                                                  \
        cudaError_t r_ = (x);                                                                                          \
        if (r_ != cudaSuccess) {                                                                                       \
            fprintf(stderr, "band_moe: %s line %d\n", cudaGetErrorString(r_), __LINE__);                               \
            return (int)r_;                                                                                            \
        }                                                                                                              \
    }
extern "C" int band_decode(const BandLayer* L, const BandCall* c, cudaStream_t s) {
    int slots = c->m * c->topk;
    kR<<<c->m, 512, 0, s>>>(*c);
    kA<<<slots * 2 * 4 * KS, 256, 0, s>>>(*L, *c);
    kB<<<slots * 4 * NS, 256, 0, s>>>(*L, *c);
    kO<<<dim3(H / 256, c->m), 256, 0, s>>>(*L, *c);
    CK(cudaGetLastError());
    return 0;
}
extern "C" int band_dense(const BandLayer* L, const int* ex, int n, half* W, cudaStream_t s) {
    kD<<<n * 12 * 8, 256, 0, s>>>(*L, ex, W);
    CK(cudaGetLastError());
    return 0;
}
extern "C" int band_rotate(const half* x, const float* sgn, half* o, int m, cudaStream_t s) {
    kRh<<<m, 512, 0, s>>>(x, sgn, o);
    CK(cudaGetLastError());
    return 0;
}
extern "C" int band_prompt(const BandLayer* L, const BandPrompt* c, cudaStream_t s) {
    kPA<<<c->nchunk * 8, 256, 0, s>>>(*L, *c);
    kPH<<<c->nchunk, 256, 0, s>>>(*L, *c);
    kPB<<<c->nchunk * 16, 256, 0, s>>>(*L, *c);
    for (int m = 0; m < c->m; m += 32768) {
        BandPrompt q = *c;
        int n = c->m - m < 32768 ? c->m - m : 32768;
        q.inv += m * c->topk;
        q.out += (size_t)m * H;
        if (q.add)
            q.add += (size_t)m * H;
        if (q.zg)
            q.zg += m;
        kPG<<<dim3(H / 256, n), 256, 0, s>>>(q);
    }
    CK(cudaGetLastError());
    return 0;
}
#endif
