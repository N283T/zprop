// Matrix products C = op(A) op(B) (+ bias | + C) on simdgroup matrices.
//
// Each threadgroup (4 simdgroups, 2 x 2) computes a 64 x 64 tile of C over
// a range of k (all of k, or one split of it). Tiles of op(A) (64 x 16) and
// op(B) (16 x 64) are staged in threadgroup memory; the next tile is read
// into registers while the current one is multiplied. Every read of A, B
// and C is checked against M, N and K (zero outside), every write against
// M and N.
//
// Without a split, each element of C is one chain of fused multiply-adds
// over k in order, starting from the bias, the old C or zero: the same
// arithmetic as the CPU's gemm.zig (the simdgroup multiply-accumulate
// accumulates its 8 products in order with single roundings; the tests
// compare the two bit for bit). A split-K product sums its partial
// products in split order (`gemm_reduce`). Either way a product gives the
// same bits on every run.
//
// The loops over fragments must be unrolled (`UNROLL`): left as loops, the
// fragment arrays are indexed dynamically, spill to memory, and the kernel
// runs four times slower.

#include <metal_stdlib>
using namespace metal;

#define UNROLL _Pragma("clang loop unroll(full)")

struct GemmParams {
    uint M, N, K;
    uint lda, ldb, ldc;
    // 0: C = AB, 1: C = AB + C, 2: C = AB + bias (per column).
    uint init;
    // Split-K: this many k per split (grid z); partial products go to P.
    uint k_per_split;
    uint splits;
};

constant constexpr uint BM = 64;
constant constexpr uint BN = 64;
constant constexpr uint BK = 16;
constant constexpr uint THREADS = 128;
constant constexpr uint A_PER = BM * BK / THREADS;
constant constexpr uint B_PER = BK * BN / THREADS;

template <bool TA>
inline float loadA(device const float *A, uint lda, uint M, uint kend, uint m, uint k) {
    if (m >= M || k >= kend) return 0.0f;
    return TA ? A[(ulong)k * lda + m] : A[(ulong)m * lda + k];
}

template <bool TB>
inline float loadB(device const float *B, uint ldb, uint kend, uint N, uint k, uint n) {
    if (k >= kend || n >= N) return 0.0f;
    return TB ? B[(ulong)n * ldb + k] : B[(ulong)k * ldb + n];
}

// Element i (0 .. 1024) of a tile in the order that reads memory
// contiguously: along k for a row-major A, along m for a transposed one
// (and likewise for B).
template <bool TA>
inline uint2 aCoord(uint i) {
    return TA ? uint2(i % BM, i / BM) : uint2(i / BK, i % BK);
}

template <bool TB>
inline uint2 bCoord(uint i) {
    return TB ? uint2(i % BK, i / BK) : uint2(i / BN, i % BN);
}

template <bool TA, bool TB>
inline void gemmTile(device const float *A, device const float *B, device float *C, device const float *bias,
                     device float *P, constant GemmParams &p, threadgroup float *mem,
                     uint3 tg, uint tid, uint sg) {
    threadgroup float *As = mem;                 // [2][BM][BK]
    threadgroup float *Bs = mem + 2 * BM * BK;   // [2][BK][BN]
    threadgroup float *st = mem + sg * 32 * 32;  // this simdgroup's 32 x 32 block (outside the k loop)
    const uint m0 = tg.y * BM;
    const uint n0 = tg.x * BN;
    const uint k_begin = tg.z * p.k_per_split;
    const uint k_end = min(p.K, k_begin + p.k_per_split);
    const uint sm = (sg / 2) * 32;
    const uint sn = (sg % 2) * 32;
    const uint lane = tid % 32;
    const bool split = p.splits > 1;

    // The accumulators start from the bias or the old C, or from zero (a
    // split-K partial always starts from zero).
    simdgroup_float8x8 acc[4][4];
    if (p.init == 0 || split) {
        UNROLL for (uint i = 0; i < 4; i++)
            UNROLL for (uint j = 0; j < 4; j++) acc[i][j] = simdgroup_float8x8(0.0f);
    } else {
        for (uint r = 0; r < 32; r++) {
            const uint m = m0 + sm + r, n = n0 + sn + lane;
            float v = 0.0f;
            if (m < p.M && n < p.N) v = p.init == 1 ? C[(ulong)m * p.ldc + n] : bias[n];
            st[r * 32 + lane] = v;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (uint i = 0; i < 4; i++)
            UNROLL for (uint j = 0; j < 4; j++) simdgroup_load(acc[i][j], st + (i * 8) * 32 + j * 8, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ra[A_PER];
    float rb[B_PER];
    uint k0 = k_begin;
    UNROLL for (uint j = 0; j < A_PER; j++) {
        const uint2 c = aCoord<TA>(tid + j * THREADS);
        ra[j] = loadA<TA>(A, p.lda, p.M, k_end, m0 + c.x, k0 + c.y);
    }
    UNROLL for (uint j = 0; j < B_PER; j++) {
        const uint2 c = bCoord<TB>(tid + j * THREADS);
        rb[j] = loadB<TB>(B, p.ldb, k_end, p.N, k0 + c.x, n0 + c.y);
    }
    uint buf = 0;
    for (; k0 < k_end; k0 += BK) {
        threadgroup float *as = As + buf * BM * BK;
        threadgroup float *bs = Bs + buf * BK * BN;
        UNROLL for (uint j = 0; j < A_PER; j++) {
            const uint2 c = aCoord<TA>(tid + j * THREADS);
            as[c.x * BK + c.y] = ra[j];
        }
        UNROLL for (uint j = 0; j < B_PER; j++) {
            const uint2 c = bCoord<TB>(tid + j * THREADS);
            bs[c.x * BN + c.y] = rb[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint k1 = k0 + BK;
        if (k1 < k_end) {
            UNROLL for (uint j = 0; j < A_PER; j++) {
                const uint2 c = aCoord<TA>(tid + j * THREADS);
                ra[j] = loadA<TA>(A, p.lda, p.M, k_end, m0 + c.x, k1 + c.y);
            }
            UNROLL for (uint j = 0; j < B_PER; j++) {
                const uint2 c = bCoord<TB>(tid + j * THREADS);
                rb[j] = loadB<TB>(B, p.ldb, k_end, p.N, k1 + c.x, n0 + c.y);
            }
        }
        UNROLL for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a[4];
            simdgroup_float8x8 b[4];
            UNROLL for (uint i = 0; i < 4; i++) simdgroup_load(a[i], as + (sm + i * 8) * BK + kk, BK);
            UNROLL for (uint j = 0; j < 4; j++) simdgroup_load(b[j], bs + kk * BN + sn + j * 8, BN);
            UNROLL for (uint i = 0; i < 4; i++)
                UNROLL for (uint j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        buf ^= 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Stage each simdgroup's 32 x 32 block, then write with bounds checks.
    UNROLL for (uint i = 0; i < 4; i++)
        UNROLL for (uint j = 0; j < 4; j++) simdgroup_store(acc[i][j], st + (i * 8) * 32 + j * 8, 32);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0; r < 32; r++) {
        const uint m = m0 + sm + r;
        const uint n = n0 + sn + lane;
        if (m >= p.M || n >= p.N) continue;
        const float v = st[r * 32 + lane];
        if (split) P[((ulong)tg.z * p.M + m) * p.N + n] = v;
        else C[(ulong)m * p.ldc + n] = v;
    }
}

#define GEMM_KERNEL(NAME, TA, TB)                                                                   \
    kernel void NAME(device const float *A [[buffer(0)]], device const float *B [[buffer(1)]],     \
                     device float *C [[buffer(2)]], device const float *bias [[buffer(3)]],         \
                     device float *P [[buffer(4)]], constant GemmParams &p [[buffer(5)]],           \
                     uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                     uint sg [[simdgroup_index_in_threadgroup]]) {                                  \
        threadgroup float mem[2 * BM * BK + 2 * BK * BN];                                          \
        gemmTile<TA, TB>(A, B, C, bias, P, p, mem, tg, tid, sg);                                    \
    }

GEMM_KERNEL(gemm_nn, false, false)
GEMM_KERNEL(gemm_nt, false, true)
GEMM_KERNEL(gemm_tn, true, false)
GEMM_KERNEL(gemm_tt, true, true)

// C = (bias | old C | 0) + the split-K partials in split order.
kernel void gemm_reduce(device const float *P [[buffer(0)]], device float *C [[buffer(1)]],
                        device const float *bias [[buffer(2)]], constant GemmParams &p [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]]) {
    const uint n = gid.x, m = gid.y;
    if (m >= p.M || n >= p.N) return;
    device float *c = C + (ulong)m * p.ldc + n;
    float v = p.init == 1 ? *c : (p.init == 2 ? bias[n] : 0.0f);
    const ulong mn = (ulong)p.M * p.N;
    for (uint s = 0; s < p.splits; s++) v += P[s * mn + (ulong)m * p.N + n];
    *c = v;
}
