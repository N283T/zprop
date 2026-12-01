// Matrix products C = op(A) op(B) (+ bias | + C) on simdgroup matrices.
//
// Each threadgroup (4 simdgroups, 2 x 2) computes a 64 x 64 tile of C over
// a range of k (all of k, or one split of it). Per 16 k, tiles of op(A)
// (64 x 16) and op(B) (16 x 64) are staged in threadgroup memory (rows
// padded by 4 floats), read from device memory as float4 where the whole
// tile lies inside the matrices and the leading dimension allows it, else
// element by element with bounds checks (zero outside). Results go
// straight to C for a tile inside it, else through an 8 x 8 staging area
// with bounds checks.
//
// Without a split, each element of C is one chain of fused multiply-adds
// over k in order, starting from the bias, the old C or zero: the same
// arithmetic as the CPU's gemm.zig (the simdgroup multiply-accumulate
// adds its 8 products in k order with single roundings; the tests compare
// the two bit for bit). A split-K product sums its partial products in
// split order (`gemm_reduce`). Either way a product gives the same bits on
// every run.
//
// The loops over fragments must be unrolled (`UNROLL`): left as loops, the
// fragment arrays are indexed dynamically, spill to memory, and the kernel
// runs four times slower. Tile sizes were chosen by measurement
// (`zig build bench-gpu`): 128 x 64, 64 x 128, 128 x 128 and BK = 32 were
// all slower on an M4.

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

template <uint BM, uint BN, uint BK, uint WM, uint WN>
struct G {
    enum : uint {
        THREADS = 32 * WM * WN,
        TM = BM / WM / 8,
        TN = BN / WN / 8,
        SA = BK + 4,
        SB = BN + 4,
        A_VEC = BM * BK / 4 / (32 * WM * WN),
        B_VEC = BK * BN / 4 / (32 * WM * WN),
        MEM = BM * (BK + 4) + BK * (BN + 4),
    };
};


template <bool TA, bool TB, uint BM, uint BN, uint BK, uint WM, uint WN>
inline void gemmTile(device const float *A, device const float *B, device float *C, device const float *bias,
                  device float *P, constant GemmParams &p, threadgroup float *mem,
                  uint3 tg, uint tid, uint sg) {
    typedef G<BM, BN, BK, WM, WN> g;
    threadgroup float *As = mem;
    threadgroup float *Bs = mem + BM * g::SA;
    const uint m0 = tg.y * BM, n0 = tg.x * BN;
    const uint k_begin = tg.z * p.k_per_split;
    const uint k_end = min(p.K, k_begin + p.k_per_split);
    const uint sm = (sg / WN) * (BM / WM), sn = (sg % WN) * (BN / WN);
    const uint lane = tid % 32;
    const bool split = p.splits > 1;
    simdgroup_float8x8 acc[g::TM][g::TN];
    UNROLL for (uint i = 0; i < g::TM; i++) UNROLL for (uint j = 0; j < g::TN; j++) acc[i][j] = simdgroup_float8x8(0.0f);
    const bool full_mn = m0 + BM <= p.M && n0 + BN <= p.N;
    // The accumulators start from the old C or the bias (a split-K partial
    // from zero).
    if (p.init == 1 && !split && full_mn) {
        UNROLL for (uint i = 0; i < g::TM; i++) UNROLL for (uint j = 0; j < g::TN; j++)
            simdgroup_load(acc[i][j], C, p.ldc, ulong2(n0 + sn + j * 8, m0 + sm + i * 8));
    } else if (p.init != 0 && !split) {
        // Through an 8 x 8 staging area per simdgroup, with bounds checks.
        threadgroup float *st = mem + sg * 64;
        UNROLL for (uint i = 0; i < g::TM; i++) UNROLL for (uint j = 0; j < g::TN; j++) {
            for (uint q = lane; q < 64; q += 32) {
                const uint m = m0 + sm + i * 8 + q / 8, n = n0 + sn + j * 8 + q % 8;
                float v = 0.0f;
                if (m < p.M && n < p.N) v = p.init == 1 ? C[(ulong)m * p.ldc + n] : bias[n];
                st[q] = v;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_load(acc[i][j], st, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const bool a_vec = p.lda % 4 == 0;
    const bool b_vec = (p.ldb % 4 == 0);
    for (uint k0 = k_begin; k0 < k_end; k0 += BK) {
        const bool full = full_mn && k0 + BK <= k_end;
        // A: element (m, k). Contiguous dim: k (TA false) or m (TA true).
        UNROLL for (uint v = 0; v < g::A_VEC; v++) {
            const uint i = (tid + v * g::THREADS) * 4;
            if (!TA) {
                const uint m = i / BK, k = i % BK;
                float4 x;
                if (full && a_vec) {
                    x = float4(*(device const packed_float4 *)(A + (ulong)(m0 + m) * p.lda + k0 + k));
                } else {
                    UNROLL for (uint c = 0; c < 4; c++) {
                        const uint mm = m0 + m, kk = k0 + k + c;
                        x[c] = (mm < p.M && kk < k_end) ? A[(ulong)mm * p.lda + kk] : 0.0f;
                    }
                }
                *(threadgroup float4 *)(As + m * g::SA + k) = x;
            } else {
                const uint m = i % BM, k = i / BM;
                float4 x;
                if (full && a_vec) {
                    x = float4(*(device const packed_float4 *)(A + (ulong)(k0 + k) * p.lda + m0 + m));
                } else {
                    UNROLL for (uint c = 0; c < 4; c++) {
                        const uint mm = m0 + m + c, kk = k0 + k;
                        x[c] = (mm < p.M && kk < k_end) ? A[(ulong)kk * p.lda + mm] : 0.0f;
                    }
                }
                UNROLL for (uint c = 0; c < 4; c++) As[(m + c) * g::SA + k] = x[c];
            }
        }
        // B: element (k, n). Contiguous: n (TB false) or k (TB true).
        UNROLL for (uint v = 0; v < g::B_VEC; v++) {
            const uint i = (tid + v * g::THREADS) * 4;
            if (!TB) {
                const uint k = i / BN, n = i % BN;
                float4 x;
                if (full && b_vec) {
                    x = float4(*(device const packed_float4 *)(B + (ulong)(k0 + k) * p.ldb + n0 + n));
                } else {
                    UNROLL for (uint c = 0; c < 4; c++) {
                        const uint kk = k0 + k, nn = n0 + n + c;
                        x[c] = (kk < k_end && nn < p.N) ? B[(ulong)kk * p.ldb + nn] : 0.0f;
                    }
                }
                *(threadgroup float4 *)(Bs + k * g::SB + n) = x;
            } else {
                const uint k = i % BK, n = i / BK;
                float4 x;
                if (full && b_vec) {
                    x = float4(*(device const packed_float4 *)(B + (ulong)(n0 + n) * p.ldb + k0 + k));
                } else {
                    UNROLL for (uint c = 0; c < 4; c++) {
                        const uint kk = k0 + k + c, nn = n0 + n;
                        x[c] = (kk < k_end && nn < p.N) ? B[(ulong)nn * p.ldb + kk] : 0.0f;
                    }
                }
                UNROLL for (uint c = 0; c < 4; c++) Bs[(k + c) * g::SB + n] = x[c];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        UNROLL for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a[g::TM], b[g::TN];
            UNROLL for (uint i = 0; i < g::TM; i++) simdgroup_load(a[i], As + (sm + i * 8) * g::SA + kk, g::SA);
            UNROLL for (uint j = 0; j < g::TN; j++) simdgroup_load(b[j], Bs + kk * g::SB + sn + j * 8, g::SB);
            UNROLL for (uint i = 0; i < g::TM; i++) UNROLL for (uint j = 0; j < g::TN; j++)
                simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Store: direct when inside, else through 8 x 8 staging.
    device float *out = split ? P + (ulong)tg.z * p.M * p.N : C;
    const uint ldo = split ? p.N : p.ldc;
    if (full_mn) {
        UNROLL for (uint i = 0; i < g::TM; i++) UNROLL for (uint j = 0; j < g::TN; j++)
            simdgroup_store(acc[i][j], out, ldo, ulong2(n0 + sn + j * 8, m0 + sm + i * 8));
        return;
    }
    threadgroup float *st = mem + sg * 64;
    UNROLL for (uint i = 0; i < g::TM; i++) UNROLL for (uint j = 0; j < g::TN; j++) {
        simdgroup_store(acc[i][j], st, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint q = lane; q < 64; q += 32) {
            const uint m = m0 + sm + i * 8 + q / 8, n = n0 + sn + j * 8 + q % 8;
            if (m < p.M && n < p.N) out[(ulong)m * ldo + n] = st[q];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define GEMM_KERNEL(NAME, TA, TB)                                                                   \
    kernel void NAME(device const float *A [[buffer(0)]], device const float *B [[buffer(1)]],     \
                     device float *C [[buffer(2)]], device const float *bias [[buffer(3)]],         \
                     device float *P [[buffer(4)]], constant GemmParams &p [[buffer(5)]],           \
                     uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
                     uint sg [[simdgroup_index_in_threadgroup]]) {                                  \
        threadgroup float mem[G<64, 64, 16, 2, 2>::MEM];                                           \
        gemmTile<TA, TB, 64, 64, 16, 2, 2>(A, B, C, bias, P, p, mem, tg, tid, sg);                  \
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
