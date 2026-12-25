// Matrix products C = op(A) op(B) (+ bias | + C) in CUDA.
//
// Each thread block (128 threads = 4 warps in 2 x 2) computes a 64 x 64
// tile of C over a range of k (all of k, or one split of it). Each thread
// accumulates an 8 x 4 sub-tile in 32 registers using explicit __fmaf_rn
// over k in strictly ascending order, so without split-K every element of
// C is one FMA chain matching CPU gemm.zig bit for bit.

// (common.cu comes first.)

struct GemmParams {
    u32 M, N, K;
    u32 lda, ldb, ldc;
    u32 init;
    u32 k_per_split;
    u32 splits;
    u32 epi;
};

#define GEMM_BM 64u
#define GEMM_BN 64u
#define GEMM_BK 16u
#define GEMM_THREADS 128u
#define GEMM_PAD 4u
#define GEMM_SA (GEMM_BM + GEMM_PAD)
#define GEMM_SB (GEMM_BN + GEMM_PAD)

template <bool TA, bool TB>
__device__ __forceinline__ void loadTiles(const float * __restrict__ A, const float * __restrict__ B, const GemmParams &p,
                                          u32 m0, u32 n0, u32 k0, u32 k_end,
                                          bool full_mn, bool a_vec, bool b_vec, u32 tid,
                                          float4 ra[2], float4 rb[2]) {
    const bool full = full_mn && k0 + GEMM_BK <= k_end;
    #pragma unroll
    for (u32 v = 0; v < 2; v++) {
        const u32 i = (tid + v * GEMM_THREADS) * 4u;
        float4 x;
        if (!TA) {
            const u32 m = i / GEMM_BK, k = i % GEMM_BK;
            if (full && a_vec) {
                x = *(const float4 *)(A + (u64)(m0 + m) * p.lda + k0 + k);
            } else {
                const u32 mm = m0 + m;
                const u32 kk0 = k0 + k;
                float arr[4];
                #pragma unroll
                for (u32 c = 0; c < 4; c++) {
                    const u32 kk = kk0 + c;
                    arr[c] = (mm < p.M && kk < k_end) ? A[(u64)mm * p.lda + kk] : 0.0f;
                }
                x = make_float4(arr[0], arr[1], arr[2], arr[3]);
            }
        } else {
            const u32 m = i % GEMM_BM, k = i / GEMM_BM;
            if (full && a_vec) {
                x = *(const float4 *)(A + (u64)(k0 + k) * p.lda + m0 + m);
            } else {
                const u32 kk = k0 + k;
                const u32 mm0 = m0 + m;
                float arr[4];
                #pragma unroll
                for (u32 c = 0; c < 4; c++) {
                    const u32 mm = mm0 + c;
                    arr[c] = (mm < p.M && kk < k_end) ? A[(u64)kk * p.lda + mm] : 0.0f;
                }
                x = make_float4(arr[0], arr[1], arr[2], arr[3]);
            }
        }
        ra[v] = x;
    }
    #pragma unroll
    for (u32 v = 0; v < 2; v++) {
        const u32 i = (tid + v * GEMM_THREADS) * 4u;
        float4 x;
        if (!TB) {
            const u32 k = i / GEMM_BN, n = i % GEMM_BN;
            if (full && b_vec) {
                x = *(const float4 *)(B + (u64)(k0 + k) * p.ldb + n0 + n);
            } else {
                const u32 kk = k0 + k;
                const u32 nn0 = n0 + n;
                float arr[4];
                #pragma unroll
                for (u32 c = 0; c < 4; c++) {
                    const u32 nn = nn0 + c;
                    arr[c] = (kk < k_end && nn < p.N) ? B[(u64)kk * p.ldb + nn] : 0.0f;
                }
                x = make_float4(arr[0], arr[1], arr[2], arr[3]);
            }
        } else {
            const u32 k = i % GEMM_BK, n = i / GEMM_BK;
            if (full && b_vec) {
                x = *(const float4 *)(B + (u64)(n0 + n) * p.ldb + k0 + k);
            } else {
                const u32 nn = n0 + n;
                const u32 kk0 = k0 + k;
                float arr[4];
                #pragma unroll
                for (u32 c = 0; c < 4; c++) {
                    const u32 kk = kk0 + c;
                    arr[c] = (kk < k_end && nn < p.N) ? B[(u64)nn * p.ldb + kk] : 0.0f;
                }
                x = make_float4(arr[0], arr[1], arr[2], arr[3]);
            }
        }
        rb[v] = x;
    }
}

template <bool TA, bool TB>
__device__ __forceinline__ void storeTiles(float As[GEMM_BK][GEMM_SA], float Bs[GEMM_BK][GEMM_SB],
                                           u32 tid, const float4 ra[2], const float4 rb[2]) {
    #pragma unroll
    for (u32 v = 0; v < 2; v++) {
        const u32 i = (tid + v * GEMM_THREADS) * 4u;
        if (!TA) {
            const u32 m = i / GEMM_BK, k = i % GEMM_BK;
            As[k + 0][m] = ra[v].x;
            As[k + 1][m] = ra[v].y;
            As[k + 2][m] = ra[v].z;
            As[k + 3][m] = ra[v].w;
        } else {
            const u32 m = i % GEMM_BM, k = i / GEMM_BM;
            *(float4 *)&As[k][m] = ra[v];
        }
    }
    #pragma unroll
    for (u32 v = 0; v < 2; v++) {
        const u32 i = (tid + v * GEMM_THREADS) * 4u;
        if (!TB) {
            const u32 k = i / GEMM_BN, n = i % GEMM_BN;
            *(float4 *)&Bs[k][n] = rb[v];
        } else {
            const u32 k = i % GEMM_BK, n = i / GEMM_BK;
            Bs[k + 0][n] = rb[v].x;
            Bs[k + 1][n] = rb[v].y;
            Bs[k + 2][n] = rb[v].z;
            Bs[k + 3][n] = rb[v].w;
        }
    }
}

template <bool TA, bool TB>
__device__ __forceinline__ void gemmTile(const float * __restrict__ A, const float * __restrict__ B, float *C, const float * __restrict__ bias,
                                         float * __restrict__ P, const GemmParams &p,
                                         const float * __restrict__ res, float *out2, float * __restrict__ mask,
                                         const float * __restrict__ q_buf, const Act &ep) {
    __shared__ float As[2][GEMM_BK][GEMM_SA];
    __shared__ float Bs[2][GEMM_BK][GEMM_SB];

    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 wm = warp >> 1;
    const u32 wn = warp & 1u;
    const u32 lm = lane >> 3;
    const u32 ln = lane & 7u;
    const u32 sm_base = wm * 32u + lm * 8u;
    const u32 sn_base = wn * 32u + ln * 4u;

    const u32 n0 = blockIdx.x * GEMM_BN;
    const u32 k_begin = blockIdx.z * p.k_per_split;
    const u32 k_end = u32_min(p.K, k_begin + p.k_per_split);
    const bool split = p.splits > 1;
    const bool a_vec = (p.lda % 4u == 0) && (((u64)A & 15ULL) == 0);
    const bool b_vec = (p.ldb % 4u == 0) && (((u64)B & 15ULL) == 0);
    const u32 m_tiles = (p.M + GEMM_BM - 1u) / GEMM_BM;

    for (u32 ty = blockIdx.y; ty < m_tiles; ty += gridDim.y) {
        const u32 m0 = ty * GEMM_BM;
        const bool full_mn = (m0 + GEMM_BM <= p.M) && (n0 + GEMM_BN <= p.N);

        float acc[8][4];
        if (!split && p.init == 1u) {
            #pragma unroll
            for (u32 ii = 0; ii < 8; ii++) {
                const u32 m = m0 + sm_base + ii;
                #pragma unroll
                for (u32 jj = 0; jj < 4; jj++) {
                    const u32 n = n0 + sn_base + jj;
                    acc[ii][jj] = (m < p.M && n < p.N) ? C[(u64)m * p.ldc + n] : 0.0f;
                }
            }
        } else if (!split && p.init == 2u) {
            #pragma unroll
            for (u32 jj = 0; jj < 4; jj++) {
                const u32 n = n0 + sn_base + jj;
                const float bv = (n < p.N) ? bias[n] : 0.0f;
                #pragma unroll
                for (u32 ii = 0; ii < 8; ii++) acc[ii][jj] = bv;
            }
        } else {
            #pragma unroll
            for (u32 ii = 0; ii < 8; ii++) {
                #pragma unroll
                for (u32 jj = 0; jj < 4; jj++) acc[ii][jj] = 0.0f;
            }
        }

        if (k_begin < k_end) {
            float4 ra[2], rb[2];
            loadTiles<TA, TB>(A, B, p, m0, n0, k_begin, k_end, full_mn, a_vec, b_vec, tid, ra, rb);
            u32 buf = 0;
            for (u32 k0 = k_begin; k0 < k_end; k0 += GEMM_BK) {
                storeTiles<TA, TB>(As[buf], Bs[buf], tid, ra, rb);
                __syncthreads();
                if (k0 + GEMM_BK < k_end)
                    loadTiles<TA, TB>(A, B, p, m0, n0, k0 + GEMM_BK, k_end, full_mn, a_vec, b_vec, tid, ra, rb);
                #pragma unroll
                for (u32 kk = 0; kk < GEMM_BK; kk++) {
                    const float4 a0 = *(const float4 *)&As[buf][kk][sm_base];
                    const float4 a1 = *(const float4 *)&As[buf][kk][sm_base + 4u];
                    const float4 bv = *(const float4 *)&Bs[buf][kk][sn_base];
                    const float ar[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                    const float br[4] = {bv.x, bv.y, bv.z, bv.w};
                    #pragma unroll
                    for (u32 ii = 0; ii < 8; ii++) {
                        #pragma unroll
                        for (u32 jj = 0; jj < 4; jj++) {
                            acc[ii][jj] = __fmaf_rn(ar[ii], br[jj], acc[ii][jj]);
                        }
                    }
                }
                buf ^= 1u;
            }
        }

        if (p.epi && !split) {
            #pragma unroll
            for (u32 ii = 0; ii < 8; ii++) {
                const u32 m = m0 + sm_base + ii;
                if (m < p.M) {
                    #pragma unroll
                    for (u32 jj = 0; jj < 4; jj++) {
                        const u32 n = n0 + sn_base + jj;
                        if (n < p.N) {
                            const u64 at = (u64)m * p.ldc + n;
                            out2[at] = act_element(ep, q_buf, res, C, mask, at, acc[ii][jj]);
                        }
                    }
                }
            }
        } else {
            float *out = split ? P + (u64)blockIdx.z * p.M * p.N : C;
            const u32 ldo = split ? p.N : p.ldc;
            const bool out_vec = (ldo % 4u == 0) && (((u64)out & 15ULL) == 0);
            if (full_mn && out_vec) {
                #pragma unroll
                for (u32 ii = 0; ii < 8; ii++) {
                    *(float4 *)(out + (u64)(m0 + sm_base + ii) * ldo + n0 + sn_base) =
                        make_float4(acc[ii][0], acc[ii][1], acc[ii][2], acc[ii][3]);
                }
            } else {
                #pragma unroll
                for (u32 ii = 0; ii < 8; ii++) {
                    const u32 m = m0 + sm_base + ii;
                    if (m < p.M) {
                        #pragma unroll
                        for (u32 jj = 0; jj < 4; jj++) {
                            const u32 n = n0 + sn_base + jj;
                            if (n < p.N) out[(u64)m * ldo + n] = acc[ii][jj];
                        }
                    }
                }
            }
        }

        if (ty + gridDim.y < m_tiles) __syncthreads();
    }
}

#define GEMM_KERNEL(NAME, TA, TB)                                                                   \
    extern "C" __global__ void NAME(const float * __restrict__ A, const float * __restrict__ B, float *C, const float * __restrict__ bias, \
                                    float * __restrict__ P, GemmParams p, const float * __restrict__ res, float *out2,          \
                                    float * __restrict__ mask, const float * __restrict__ q_buf, Act ep) {                      \
        gemmTile<TA, TB>(A, B, C, bias, P, p, res, out2, mask, q_buf, ep);                          \
    }

GEMM_KERNEL(gemm_nn, false, false)
GEMM_KERNEL(gemm_nt, false, true)
GEMM_KERNEL(gemm_tn, true, false)
GEMM_KERNEL(gemm_tt, true, true)

// --- 128x128x16 exact FP32 kernel -----------------------------------------

#define G128_BM 128u
#define G128_BN 128u
#define G128_BK 16u
#define G128_THREADS 256u
#define G128_SA (G128_BM + GEMM_PAD)
#define G128_SB (G128_BN + GEMM_PAD)

template <bool TA, bool TB>
__device__ __forceinline__ void loadTiles128(const float * __restrict__ A, const float * __restrict__ B, const GemmParams &p,
                                             u32 m0, u32 n0, u32 k0, u32 k_end,
                                             bool full_mn, bool a_vec, bool b_vec, u32 tid,
                                             float4 ra[2], float4 rb[2]) {
    const bool full = full_mn && k0 + G128_BK <= k_end;
    #pragma unroll
    for (u32 v = 0; v < 2; v++) {
        const u32 i = (tid + v * G128_THREADS) * 4u;
        float4 x;
        if (!TA) {
            const u32 m = i / G128_BK, k = i % G128_BK;
            if (full && a_vec) {
                x = *(const float4 *)(A + (u64)(m0 + m) * p.lda + k0 + k);
            } else {
                const u32 mm = m0 + m, kk0 = k0 + k;
                float arr[4];
                #pragma unroll
                for (u32 c = 0; c < 4; c++) {
                    const u32 kk = kk0 + c;
                    arr[c] = (mm < p.M && kk < k_end) ? A[(u64)mm * p.lda + kk] : 0.0f;
                }
                x = make_float4(arr[0], arr[1], arr[2], arr[3]);
            }
        } else {
            const u32 m = i % G128_BM, k = i / G128_BM;
            if (full && a_vec) {
                x = *(const float4 *)(A + (u64)(k0 + k) * p.lda + m0 + m);
            } else {
                const u32 kk = k0 + k, mm0 = m0 + m;
                float arr[4];
                #pragma unroll
                for (u32 c = 0; c < 4; c++) {
                    const u32 mm = mm0 + c;
                    arr[c] = (mm < p.M && kk < k_end) ? A[(u64)kk * p.lda + mm] : 0.0f;
                }
                x = make_float4(arr[0], arr[1], arr[2], arr[3]);
            }
        }
        ra[v] = x;
    }
    #pragma unroll
    for (u32 v = 0; v < 2; v++) {
        const u32 i = (tid + v * G128_THREADS) * 4u;
        float4 x;
        if (!TB) {
            const u32 k = i / G128_BN, n = i % G128_BN;
            if (full && b_vec) {
                x = *(const float4 *)(B + (u64)(k0 + k) * p.ldb + n0 + n);
            } else {
                const u32 kk = k0 + k, nn0 = n0 + n;
                float arr[4];
                #pragma unroll
                for (u32 c = 0; c < 4; c++) {
                    const u32 nn = nn0 + c;
                    arr[c] = (kk < k_end && nn < p.N) ? B[(u64)kk * p.ldb + nn] : 0.0f;
                }
                x = make_float4(arr[0], arr[1], arr[2], arr[3]);
            }
        } else {
            const u32 k = i % G128_BK, n = i / G128_BK;
            if (full && b_vec) {
                x = *(const float4 *)(B + (u64)(n0 + n) * p.ldb + k0 + k);
            } else {
                const u32 nn = n0 + n, kk0 = k0 + k;
                float arr[4];
                #pragma unroll
                for (u32 c = 0; c < 4; c++) {
                    const u32 kk = kk0 + c;
                    arr[c] = (kk < k_end && nn < p.N) ? B[(u64)nn * p.ldb + kk] : 0.0f;
                }
                x = make_float4(arr[0], arr[1], arr[2], arr[3]);
            }
        }
        rb[v] = x;
    }
}

template <bool TA, bool TB>
__device__ __forceinline__ void storeTiles128(float As[G128_BK][G128_SA], float Bs[G128_BK][G128_SB],
                                              u32 tid, const float4 ra[2], const float4 rb[2]) {
    #pragma unroll
    for (u32 v = 0; v < 2; v++) {
        const u32 i = (tid + v * G128_THREADS) * 4u;
        if (!TA) {
            const u32 m = i / G128_BK, k = i % G128_BK;
            As[k + 0][m] = ra[v].x;
            As[k + 1][m] = ra[v].y;
            As[k + 2][m] = ra[v].z;
            As[k + 3][m] = ra[v].w;
        } else {
            const u32 m = i % G128_BM, k = i / G128_BM;
            *(float4 *)&As[k][m] = ra[v];
        }
    }
    #pragma unroll
    for (u32 v = 0; v < 2; v++) {
        const u32 i = (tid + v * G128_THREADS) * 4u;
        if (!TB) {
            const u32 k = i / G128_BN, n = i % G128_BN;
            *(float4 *)&Bs[k][n] = rb[v];
        } else {
            const u32 k = i % G128_BK, n = i / G128_BK;
            Bs[k + 0][n] = rb[v].x;
            Bs[k + 1][n] = rb[v].y;
            Bs[k + 2][n] = rb[v].z;
            Bs[k + 3][n] = rb[v].w;
        }
    }
}

template <bool TA, bool TB>
__device__ __forceinline__ void gemmTile128(const float * __restrict__ A, const float * __restrict__ B, float *C, const float * __restrict__ bias,
                                            float * __restrict__ P, const GemmParams &p,
                                            const float * __restrict__ res, float *out2, float * __restrict__ mask,
                                            const float * __restrict__ q_buf, const Act &ep) {
    __shared__ float As[2][G128_BK][G128_SA];
    __shared__ float Bs[2][G128_BK][G128_SB];

    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 wm = warp >> 1;      // 0..3
    const u32 wn = warp & 1u;      // 0..1
    const u32 lm = lane >> 3;      // 0..3
    const u32 ln = lane & 7u;      // 0..7
    const u32 sm_base = wm * 32u + lm * 8u;
    const u32 sn_base = wn * 64u + ln * 8u;

    const u32 n0 = blockIdx.x * G128_BN;
    const u32 k_begin = blockIdx.z * p.k_per_split;
    const u32 k_end = u32_min(p.K, k_begin + p.k_per_split);
    const bool split = p.splits > 1;
    const bool a_vec = (p.lda % 4u == 0) && (((u64)A & 15ULL) == 0);
    const bool b_vec = (p.ldb % 4u == 0) && (((u64)B & 15ULL) == 0);
    const u32 m_tiles = (p.M + G128_BM - 1u) / G128_BM;

    for (u32 ty = blockIdx.y; ty < m_tiles; ty += gridDim.y) {
        const u32 m0 = ty * G128_BM;
        const bool full_mn = (m0 + G128_BM <= p.M) && (n0 + G128_BN <= p.N);

        float acc[8][8];
        if (!split && p.init == 1u) {
            #pragma unroll
            for (u32 ii = 0; ii < 8; ii++) {
                const u32 m = m0 + sm_base + ii;
                #pragma unroll
                for (u32 jj = 0; jj < 8; jj++) {
                    const u32 n = n0 + sn_base + jj;
                    acc[ii][jj] = (m < p.M && n < p.N) ? C[(u64)m * p.ldc + n] : 0.0f;
                }
            }
        } else if (!split && p.init == 2u) {
            #pragma unroll
            for (u32 jj = 0; jj < 8; jj++) {
                const u32 n = n0 + sn_base + jj;
                const float bv = (n < p.N) ? bias[n] : 0.0f;
                #pragma unroll
                for (u32 ii = 0; ii < 8; ii++) acc[ii][jj] = bv;
            }
        } else {
            #pragma unroll
            for (u32 ii = 0; ii < 8; ii++) {
                #pragma unroll
                for (u32 jj = 0; jj < 8; jj++) acc[ii][jj] = 0.0f;
            }
        }

        if (k_begin < k_end) {
            float4 ra[2], rb[2];
            loadTiles128<TA, TB>(A, B, p, m0, n0, k_begin, k_end, full_mn, a_vec, b_vec, tid, ra, rb);
            u32 buf = 0;
            for (u32 k0 = k_begin; k0 < k_end; k0 += G128_BK) {
                storeTiles128<TA, TB>(As[buf], Bs[buf], tid, ra, rb);
                __syncthreads();
                if (k0 + G128_BK < k_end)
                    loadTiles128<TA, TB>(A, B, p, m0, n0, k0 + G128_BK, k_end, full_mn, a_vec, b_vec, tid, ra, rb);
                #pragma unroll
                for (u32 kk = 0; kk < G128_BK; kk++) {
                    const float4 a0 = *(const float4 *)&As[buf][kk][sm_base];
                    const float4 a1 = *(const float4 *)&As[buf][kk][sm_base + 4u];
                    const float4 b0 = *(const float4 *)&Bs[buf][kk][sn_base];
                    const float4 b1 = *(const float4 *)&Bs[buf][kk][sn_base + 4u];
                    const float ar[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                    const float br[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
                    #pragma unroll
                    for (u32 ii = 0; ii < 8; ii++) {
                        #pragma unroll
                        for (u32 jj = 0; jj < 8; jj++) {
                            acc[ii][jj] = __fmaf_rn(ar[ii], br[jj], acc[ii][jj]);
                        }
                    }
                }
                buf ^= 1u;
            }
        }

        if (p.epi && !split) {
            #pragma unroll
            for (u32 ii = 0; ii < 8; ii++) {
                const u32 m = m0 + sm_base + ii;
                if (m < p.M) {
                    #pragma unroll
                    for (u32 jj = 0; jj < 8; jj++) {
                        const u32 n = n0 + sn_base + jj;
                        if (n < p.N) {
                            const u64 at = (u64)m * p.ldc + n;
                            out2[at] = act_element(ep, q_buf, res, C, mask, at, acc[ii][jj]);
                        }
                    }
                }
            }
        } else {
            float *out = split ? P + (u64)blockIdx.z * p.M * p.N : C;
            const u32 ldo = split ? p.N : p.ldc;
            const bool out_vec = (ldo % 4u == 0) && (((u64)out & 15ULL) == 0);
            if (full_mn && out_vec) {
                #pragma unroll
                for (u32 ii = 0; ii < 8; ii++) {
                    const u64 row_off = (u64)(m0 + sm_base + ii) * ldo + n0 + sn_base;
                    *(float4 *)(out + row_off) = make_float4(acc[ii][0], acc[ii][1], acc[ii][2], acc[ii][3]);
                    *(float4 *)(out + row_off + 4u) = make_float4(acc[ii][4], acc[ii][5], acc[ii][6], acc[ii][7]);
                }
            } else {
                #pragma unroll
                for (u32 ii = 0; ii < 8; ii++) {
                    const u32 m = m0 + sm_base + ii;
                    if (m < p.M) {
                        #pragma unroll
                        for (u32 jj = 0; jj < 8; jj++) {
                            const u32 n = n0 + sn_base + jj;
                            if (n < p.N) out[(u64)m * ldo + n] = acc[ii][jj];
                        }
                    }
                }
            }
        }

        if (ty + gridDim.y < m_tiles) __syncthreads();
    }
}

#define GEMM128_KERNEL(NAME, TA, TB)                                                                \
    extern "C" __global__ void NAME(const float * __restrict__ A, const float * __restrict__ B, float *C, const float * __restrict__ bias, \
                                    float * __restrict__ P, GemmParams p, const float * __restrict__ res, float *out2,          \
                                    float * __restrict__ mask, const float * __restrict__ q_buf, Act ep) {                      \
        gemmTile128<TA, TB>(A, B, C, bias, P, p, res, out2, mask, q_buf, ep);                       \
    }

GEMM128_KERNEL(gemm_nn_128, false, false)
GEMM128_KERNEL(gemm_nt_128, false, true)
GEMM128_KERNEL(gemm_tn_128, true, false)
GEMM128_KERNEL(gemm_tt_128, true, true)

// --- Tensor Core GEMM (SM80+, TF32 and BF16 via inline PTX) --------------

__device__ __forceinline__ u32 swiz16(u32 row, u32 chunk) {
    return chunk ^ ((row >> 1) & 3u);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ u32 smem_u32(const void *p) {
    u32 addr;
    asm("{ .reg .u64 u; cvta.to.shared.u64 u, %1; cvt.u32.u64 %0, u; }" : "=r"(addr) : "l"(p));
    return addr;
}

__device__ __forceinline__ u32 f32x2_to_bf16x2(float lo, float hi) {
    u32 out;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ u32 f32_to_tf32(float x) {
    u32 out;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(out) : "f"(x));
    return out;
}

// 4x4 in-register transpose across 4 consecutive lanes (kt = lane & 3).
// Before: lane kt holds (row 0..3) at column kt.
// After:  lane kt holds (col 0..3) at row kt.
__device__ __forceinline__ void transpose4x4_u32(u32 kt, u32 &t0, u32 &t1, u32 &t2, u32 &t3) {
    const u32 p0 = __shfl_xor_sync(0xffffffffu, (kt & 1u) ? t0 : t1, 1u);
    if (kt & 1u) t0 = p0; else t1 = p0;
    const u32 p1 = __shfl_xor_sync(0xffffffffu, (kt & 1u) ? t2 : t3, 1u);
    if (kt & 1u) t2 = p1; else t3 = p1;
    const u32 q0 = __shfl_xor_sync(0xffffffffu, (kt & 2u) ? t0 : t2, 2u);
    if (kt & 2u) t0 = q0; else t2 = q0;
    const u32 q1 = __shfl_xor_sync(0xffffffffu, (kt & 2u) ? t1 : t3, 2u);
    if (kt & 2u) t1 = q1; else t3 = q1;
}

template <u32 WM_TILES, u32 WN_TILES>
__device__ __forceinline__ void tcEpilogueInit(float acc[WM_TILES][WN_TILES][4], float *C, const float * __restrict__ bias,
                                               const GemmParams &p, u32 m0, u32 n0, u32 wm_base, u32 wn_base,
                                               u32 lane, bool split) {
    const u32 g = lane >> 2;
    const u32 tg = lane & 3u;
    if (!split && p.init == 1u) {
        #pragma unroll
        for (u32 mi = 0; mi < WM_TILES; mi++) {
            const u32 r0 = m0 + wm_base + mi * 16u + g;
            const u32 r1 = r0 + 8u;
            #pragma unroll
            for (u32 ni = 0; ni < WN_TILES; ni++) {
                const u32 c0 = n0 + wn_base + ni * 8u + tg * 2u;
                const u32 c1 = c0 + 1u;
                acc[mi][ni][0] = (r0 < p.M && c0 < p.N) ? C[(u64)r0 * p.ldc + c0] : 0.0f;
                acc[mi][ni][1] = (r0 < p.M && c1 < p.N) ? C[(u64)r0 * p.ldc + c1] : 0.0f;
                acc[mi][ni][2] = (r1 < p.M && c0 < p.N) ? C[(u64)r1 * p.ldc + c0] : 0.0f;
                acc[mi][ni][3] = (r1 < p.M && c1 < p.N) ? C[(u64)r1 * p.ldc + c1] : 0.0f;
            }
        }
    } else if (!split && p.init == 2u) {
        #pragma unroll
        for (u32 ni = 0; ni < WN_TILES; ni++) {
            const u32 c0 = n0 + wn_base + ni * 8u + tg * 2u;
            const u32 c1 = c0 + 1u;
            const float b0 = (c0 < p.N) ? bias[c0] : 0.0f;
            const float b1 = (c1 < p.N) ? bias[c1] : 0.0f;
            #pragma unroll
            for (u32 mi = 0; mi < WM_TILES; mi++) {
                acc[mi][ni][0] = b0;
                acc[mi][ni][1] = b1;
                acc[mi][ni][2] = b0;
                acc[mi][ni][3] = b1;
            }
        }
    } else {
        #pragma unroll
        for (u32 mi = 0; mi < WM_TILES; mi++) {
            #pragma unroll
            for (u32 ni = 0; ni < WN_TILES; ni++) {
                acc[mi][ni][0] = 0.0f;
                acc[mi][ni][1] = 0.0f;
                acc[mi][ni][2] = 0.0f;
                acc[mi][ni][3] = 0.0f;
            }
        }
    }
}

template <u32 WM_TILES, u32 WN_TILES>
__device__ __forceinline__ void tcEpilogueStore(const float acc[WM_TILES][WN_TILES][4], float *C, float * __restrict__ P,
                                                const GemmParams &p, const float * __restrict__ res, float *out2,
                                                float * __restrict__ mask, const float * __restrict__ q_buf, const Act &ep,
                                                u32 m0, u32 n0, u32 wm_base, u32 wn_base, u32 lane, bool full_mn, bool split) {
    const u32 g = lane >> 2;
    const u32 tg = lane & 3u;
    if (p.epi && !split) {
        #pragma unroll
        for (u32 mi = 0; mi < WM_TILES; mi++) {
            const u32 r0 = m0 + wm_base + mi * 16u + g;
            const u32 r1 = r0 + 8u;
            #pragma unroll
            for (u32 ni = 0; ni < WN_TILES; ni++) {
                const u32 c0 = n0 + wn_base + ni * 8u + tg * 2u;
                const u32 c1 = c0 + 1u;
                if (r0 < p.M) {
                    if (c0 < p.N) { const u64 at = (u64)r0 * p.ldc + c0; out2[at] = act_element(ep, q_buf, res, C, mask, at, acc[mi][ni][0]); }
                    if (c1 < p.N) { const u64 at = (u64)r0 * p.ldc + c1; out2[at] = act_element(ep, q_buf, res, C, mask, at, acc[mi][ni][1]); }
                }
                if (r1 < p.M) {
                    if (c0 < p.N) { const u64 at = (u64)r1 * p.ldc + c0; out2[at] = act_element(ep, q_buf, res, C, mask, at, acc[mi][ni][2]); }
                    if (c1 < p.N) { const u64 at = (u64)r1 * p.ldc + c1; out2[at] = act_element(ep, q_buf, res, C, mask, at, acc[mi][ni][3]); }
                }
            }
        }
    } else {
        float *out = split ? P + (u64)blockIdx.z * p.M * p.N : C;
        const u32 ldo = split ? p.N : p.ldc;
        const bool out_vec2 = (ldo % 2u == 0) && (((u64)out & 7ULL) == 0);
        if (full_mn && out_vec2) {
            #pragma unroll
            for (u32 mi = 0; mi < WM_TILES; mi++) {
                const u32 r0 = m0 + wm_base + mi * 16u + g;
                const u32 r1 = r0 + 8u;
                #pragma unroll
                for (u32 ni = 0; ni < WN_TILES; ni++) {
                    const u32 c0 = n0 + wn_base + ni * 8u + tg * 2u;
                    *(float2 *)(out + (u64)r0 * ldo + c0) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
                    *(float2 *)(out + (u64)r1 * ldo + c0) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
        } else {
            #pragma unroll
            for (u32 mi = 0; mi < WM_TILES; mi++) {
                const u32 r0 = m0 + wm_base + mi * 16u + g;
                const u32 r1 = r0 + 8u;
                #pragma unroll
                for (u32 ni = 0; ni < WN_TILES; ni++) {
                    const u32 c0 = n0 + wn_base + ni * 8u + tg * 2u;
                    const u32 c1 = c0 + 1u;
                    if (r0 < p.M) {
                        if (c0 < p.N) out[(u64)r0 * ldo + c0] = acc[mi][ni][0];
                        if (c1 < p.N) out[(u64)r0 * ldo + c1] = acc[mi][ni][1];
                    }
                    if (r1 < p.M) {
                        if (c0 < p.N) out[(u64)r1 * ldo + c0] = acc[mi][ni][2];
                        if (c1 < p.N) out[(u64)r1 * ldo + c1] = acc[mi][ni][3];
                    }
                }
            }
        }
    }
}

// BF16 register-staged loads + XOR-swizzled SMEM stores.
template <bool TRANS_GMEM, u32 ROWS, u32 THREADS>
__device__ __forceinline__ void loadRegsBf16(const float * __restrict__ src, u32 ld, u32 base0, u32 limit,
                                             u32 k0, u32 k_end, bool full_dim, bool vec, u32 tid,
                                             float4 f0_out[2], float4 f1_out[2]) {
    const bool full = full_dim && (k0 + 32u <= k_end);
    #pragma unroll
    for (u32 v = 0; v < 2; v++) {
        const u32 idx = tid + v * THREADS;
        if (!TRANS_GMEM) {
            const u32 row = idx >> 2;
            const u32 c = idx & 3u;
            const u32 rr = base0 + row;
            const u32 kk0 = k0 + c * 8u;
            if (full && vec) {
                f0_out[v] = *(const float4 *)(src + (u64)rr * ld + kk0);
                f1_out[v] = *(const float4 *)(src + (u64)rr * ld + kk0 + 4u);
            } else {
                float arr[8];
                #pragma unroll
                for (u32 j = 0; j < 8; j++) {
                    const u32 kk = kk0 + j;
                    arr[j] = (rr < limit && kk < k_end) ? src[(u64)rr * ld + kk] : 0.0f;
                }
                f0_out[v] = make_float4(arr[0], arr[1], arr[2], arr[3]);
                f1_out[v] = make_float4(arr[4], arr[5], arr[6], arr[7]);
            }
        } else {
            // Warp-tiled 8x4 layout: 8 contiguous float4s (128B cache line) along row
            // x 4 consecutive k-pairs per warp, enabling 4x4 warp-shuffle transpose
            // and conflict-free 128-bit uint4 SMEM stores.
            constexpr u32 ROW_BLOCKS = ROWS / 32u;
            const u32 warp = tid >> 5;
            const u32 lane = tid & 31u;
            const u32 w_row = warp % ROW_BLOCKS;
            const u32 w_k = warp / ROW_BLOCKS;
            const u32 r4 = lane >> 2;
            const u32 kt = lane & 3u;
            const u32 row = w_row * 32u + r4 * 4u;
            const u32 k_chunk = v * 2u + w_k;
            const u32 rr0 = base0 + row;
            const u32 kk = k0 + k_chunk * 8u + kt * 2u;
            if (full && vec) {
                f0_out[v] = *(const float4 *)(src + (u64)kk * ld + rr0);
                f1_out[v] = *(const float4 *)(src + (u64)(kk + 1u) * ld + rr0);
            } else {
                float a0[4], a1[4];
                #pragma unroll
                for (u32 i = 0; i < 4; i++) {
                    const u32 rr = rr0 + i;
                    a0[i] = (rr < limit && kk < k_end) ? src[(u64)kk * ld + rr] : 0.0f;
                    a1[i] = (rr < limit && (kk + 1u) < k_end) ? src[(u64)(kk + 1u) * ld + rr] : 0.0f;
                }
                f0_out[v] = make_float4(a0[0], a0[1], a0[2], a0[3]);
                f1_out[v] = make_float4(a1[0], a1[1], a1[2], a1[3]);
            }
        }
    }
}

template <bool TRANS_GMEM, u32 ROWS, u32 THREADS>
__device__ __forceinline__ void storeSmemBf16(u32 tid, const float4 f0_in[2], const float4 f1_in[2], u16 smem[ROWS][32]) {
    #pragma unroll
    for (u32 v = 0; v < 2; v++) {
        const float4 f0 = f0_in[v];
        const float4 f1 = f1_in[v];
        if (!TRANS_GMEM) {
            const u32 idx = tid + v * THREADS;
            const u32 row = idx >> 2;
            const u32 c = idx & 3u;
            const uint4 packed = make_uint4(
                f32x2_to_bf16x2(f0.x, f0.y),
                f32x2_to_bf16x2(f0.z, f0.w),
                f32x2_to_bf16x2(f1.x, f1.y),
                f32x2_to_bf16x2(f1.z, f1.w)
            );
            *(uint4 *)&smem[row][swiz16(row, c) * 8u] = packed;
        } else {
            constexpr u32 ROW_BLOCKS = ROWS / 32u;
            const u32 warp = tid >> 5;
            const u32 lane = tid & 31u;
            const u32 w_row = warp % ROW_BLOCKS;
            const u32 w_k = warp / ROW_BLOCKS;
            const u32 r4 = lane >> 2;
            const u32 kt = lane & 3u;
            const u32 row = w_row * 32u + r4 * 4u + kt;
            const u32 c = v * 2u + w_k;
            u32 t0 = f32x2_to_bf16x2(f0.x, f1.x);
            u32 t1 = f32x2_to_bf16x2(f0.y, f1.y);
            u32 t2 = f32x2_to_bf16x2(f0.z, f1.z);
            u32 t3 = f32x2_to_bf16x2(f0.w, f1.w);
            transpose4x4_u32(kt, t0, t1, t2, t3);
            *(uint4 *)&smem[row][swiz16(row, c) * 8u] = make_uint4(t0, t1, t2, t3);
        }
    }
}

template <bool TA, bool TB, u32 BM, u32 BN, u32 WM, u32 WN>
__device__ __forceinline__ void gemmBf16Tile(const float * __restrict__ A, const float * __restrict__ B, float *C, const float * __restrict__ bias,
                                              float * __restrict__ P, const GemmParams &p,
                                              const float * __restrict__ res, float *out2, float * __restrict__ mask,
                                              const float * __restrict__ q_buf, const Act &ep) {
    constexpr u32 BK = 32u;
    constexpr u32 THREADS = WM * WN * 32u;
    constexpr u32 WM_TILES = (BM / WM) / 16u;
    constexpr u32 WN_TILES = (BN / WN) / 8u;
    constexpr u32 WN_PAIRS = WN_TILES / 2u;

    __shared__ u16 As[2][BM][32];
    __shared__ u16 Bs[2][BN][32];

    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 wm = warp / WN;
    const u32 wn = warp % WN;
    const u32 wm_base = wm * (BM / WM);
    const u32 wn_base = wn * (BN / WN);

    const u32 n0 = blockIdx.x * BN;
    const u32 k_begin = blockIdx.z * p.k_per_split;
    const u32 k_end = u32_min(p.K, k_begin + p.k_per_split);
    const bool split = p.splits > 1;
    const bool a_vec = (p.lda % 4u == 0) && (((u64)A & 15ULL) == 0);
    const bool b_vec = (p.ldb % 4u == 0) && (((u64)B & 15ULL) == 0);
    const u32 m_tiles = (p.M + BM - 1u) / BM;

    for (u32 ty = blockIdx.y; ty < m_tiles; ty += gridDim.y) {
        const u32 m0 = ty * BM;
        const bool full_m = (m0 + BM <= p.M);
        const bool full_n = (n0 + BN <= p.N);
        const bool full_mn = full_m && full_n;

        float acc[WM_TILES][WN_TILES][4];
        tcEpilogueInit<WM_TILES, WN_TILES>(acc, C, bias, p, m0, n0, wm_base, wn_base, lane, split);

        if (k_begin < k_end) {
            float4 ra0[2], ra1[2], rb0[2], rb1[2];
            loadRegsBf16<TA, BM, THREADS>(A, p.lda, m0, p.M, k_begin, k_end, full_m, a_vec, tid, ra0, ra1);
            loadRegsBf16<!TB, BN, THREADS>(B, p.ldb, n0, p.N, k_begin, k_end, full_n, b_vec, tid, rb0, rb1);
            storeSmemBf16<TA, BM, THREADS>(tid, ra0, ra1, As[0]);
            storeSmemBf16<!TB, BN, THREADS>(tid, rb0, rb1, Bs[0]);
            __syncthreads();

            u32 buf = 0;
            for (u32 k0 = k_begin; k0 < k_end; k0 += BK) {
                const u32 next = buf ^ 1u;
                const bool has_next = (k0 + BK < k_end);
                if (has_next) {
                    loadRegsBf16<TA, BM, THREADS>(A, p.lda, m0, p.M, k0 + BK, k_end, full_m, a_vec, tid, ra0, ra1);
                    loadRegsBf16<!TB, BN, THREADS>(B, p.ldb, n0, p.N, k0 + BK, k_end, full_n, b_vec, tid, rb0, rb1);
                }

                #pragma unroll
                for (u32 ki = 0; ki < 2u; ki++) {
                    u32 fa[WM_TILES][4];
                    #pragma unroll
                    for (u32 mi = 0; mi < WM_TILES; mi++) {
                        const u32 ar = wm_base + mi * 16u + (lane & 15u);
                        const u32 ac = ki * 2u + (lane >> 4);
                        const u32 a_addr = smem_u32(&As[buf][ar][swiz16(ar, ac) * 8u]);
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(fa[mi][0]), "=r"(fa[mi][1]), "=r"(fa[mi][2]), "=r"(fa[mi][3])
                                     : "r"(a_addr));
                    }
                    #pragma unroll
                    for (u32 ni2 = 0; ni2 < WN_PAIRS; ni2++) {
                        u32 b0, b1, b2, b3;
                        const u32 br = wn_base + ni2 * 16u + ((lane >> 4) * 8u) + (lane & 7u);
                        const u32 bc = ki * 2u + ((lane >> 3) & 1u);
                        const u32 b_addr = smem_u32(&Bs[buf][br][swiz16(br, bc) * 8u]);
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                                     : "r"(b_addr));
                        #pragma unroll
                        for (u32 mi = 0; mi < WM_TILES; mi++) {
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                         : "+f"(acc[mi][ni2 * 2u][0]), "+f"(acc[mi][ni2 * 2u][1]),
                                           "+f"(acc[mi][ni2 * 2u][2]), "+f"(acc[mi][ni2 * 2u][3])
                                         : "r"(fa[mi][0]), "r"(fa[mi][1]), "r"(fa[mi][2]), "r"(fa[mi][3]),
                                           "r"(b0), "r"(b1));
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                         : "+f"(acc[mi][ni2 * 2u + 1u][0]), "+f"(acc[mi][ni2 * 2u + 1u][1]),
                                           "+f"(acc[mi][ni2 * 2u + 1u][2]), "+f"(acc[mi][ni2 * 2u + 1u][3])
                                         : "r"(fa[mi][0]), "r"(fa[mi][1]), "r"(fa[mi][2]), "r"(fa[mi][3]),
                                           "r"(b2), "r"(b3));
                        }
                    }
                }
                if (has_next) {
                    storeSmemBf16<TA, BM, THREADS>(tid, ra0, ra1, As[next]);
                    storeSmemBf16<!TB, BN, THREADS>(tid, rb0, rb1, Bs[next]);
                    __syncthreads();
                }
                buf = next;
            }
        }

        tcEpilogueStore<WM_TILES, WN_TILES>(acc, C, P, p, res, out2, mask, q_buf, ep, m0, n0, wm_base, wn_base, lane, full_mn, split);
        if (ty + gridDim.y < m_tiles) __syncthreads();
    }
}

// TF32 register-staged loads + XOR-swizzled SMEM stores.
template <bool TRANS_GMEM, u32 ROWS, u32 THREADS>
__device__ __forceinline__ void loadRegsTf32(const float * __restrict__ src, u32 ld, u32 base0, u32 limit,
                                             u32 k0, u32 k_end, bool full_dim, bool vec, u32 tid,
                                             float4 f_out[2]) {
    const bool full = full_dim && (k0 + 16u <= k_end);
    #pragma unroll
    for (u32 v = 0; v < 2; v++) {
        const u32 idx = tid + v * THREADS;
        if (!TRANS_GMEM) {
            const u32 row = idx >> 2;
            const u32 c = idx & 3u;
            const u32 rr = base0 + row;
            const u32 kk0 = k0 + c * 4u;
            if (full && vec) {
                f_out[v] = *(const float4 *)(src + (u64)rr * ld + kk0);
            } else {
                float arr[4];
                #pragma unroll
                for (u32 j = 0; j < 4; j++) {
                    const u32 kk = kk0 + j;
                    arr[j] = (rr < limit && kk < k_end) ? src[(u64)rr * ld + kk] : 0.0f;
                }
                f_out[v] = make_float4(arr[0], arr[1], arr[2], arr[3]);
            }
        } else {
            constexpr u32 ROW_BLOCKS = ROWS / 32u;
            const u32 warp = tid >> 5;
            const u32 lane = tid & 31u;
            const u32 w_row = warp % ROW_BLOCKS;
            const u32 w_k = warp / ROW_BLOCKS;
            const u32 r4 = lane >> 2;
            const u32 kt = lane & 3u;
            const u32 row = w_row * 32u + r4 * 4u;
            const u32 k_chunk = v * 2u + w_k;
            const u32 rr0 = base0 + row;
            const u32 kk = k0 + k_chunk * 4u + kt;
            if (full && vec) {
                f_out[v] = *(const float4 *)(src + (u64)kk * ld + rr0);
            } else {
                float arr[4];
                #pragma unroll
                for (u32 i = 0; i < 4; i++) {
                    const u32 rr = rr0 + i;
                    arr[i] = (rr < limit && kk < k_end) ? src[(u64)kk * ld + rr] : 0.0f;
                }
                f_out[v] = make_float4(arr[0], arr[1], arr[2], arr[3]);
            }
        }
    }
}

template <bool TRANS_GMEM, u32 ROWS, u32 THREADS>
__device__ __forceinline__ void storeSmemTf32(u32 tid, const float4 f_in[2], u32 smem[ROWS][16]) {
    #pragma unroll
    for (u32 v = 0; v < 2; v++) {
        const float4 f = f_in[v];
        if (!TRANS_GMEM) {
            const u32 idx = tid + v * THREADS;
            const u32 row = idx >> 2;
            const u32 c = idx & 3u;
            *(uint4 *)&smem[row][swiz16(row, c) * 4u] = make_uint4(
                f32_to_tf32(f.x), f32_to_tf32(f.y), f32_to_tf32(f.z), f32_to_tf32(f.w)
            );
        } else {
            constexpr u32 ROW_BLOCKS = ROWS / 32u;
            const u32 warp = tid >> 5;
            const u32 lane = tid & 31u;
            const u32 w_row = warp % ROW_BLOCKS;
            const u32 w_k = warp / ROW_BLOCKS;
            const u32 r4 = lane >> 2;
            const u32 kt = lane & 3u;
            const u32 row = w_row * 32u + r4 * 4u + kt;
            const u32 c = v * 2u + w_k;
            u32 t0 = f32_to_tf32(f.x);
            u32 t1 = f32_to_tf32(f.y);
            u32 t2 = f32_to_tf32(f.z);
            u32 t3 = f32_to_tf32(f.w);
            transpose4x4_u32(kt, t0, t1, t2, t3);
            *(uint4 *)&smem[row][swiz16(row, c) * 4u] = make_uint4(t0, t1, t2, t3);
        }
    }
}

template <bool TA, bool TB, u32 BM, u32 BN, u32 WM, u32 WN>
__device__ __forceinline__ void gemmTf32Tile(const float * __restrict__ A, const float * __restrict__ B, float *C, const float * __restrict__ bias,
                                              float * __restrict__ P, const GemmParams &p,
                                              const float * __restrict__ res, float *out2, float * __restrict__ mask,
                                              const float * __restrict__ q_buf, const Act &ep) {
    constexpr u32 BK = 16u;
    constexpr u32 THREADS = WM * WN * 32u;
    constexpr u32 WM_TILES = (BM / WM) / 16u;
    constexpr u32 WN_TILES = (BN / WN) / 8u;
    constexpr u32 WN_PAIRS = WN_TILES / 2u;

    __shared__ u32 As[2][BM][16];
    __shared__ u32 Bs[2][BN][16];

    const u32 tid = threadIdx.x;
    const u32 warp = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 wm = warp / WN;
    const u32 wn = warp % WN;
    const u32 wm_base = wm * (BM / WM);
    const u32 wn_base = wn * (BN / WN);

    const u32 n0 = blockIdx.x * BN;
    const u32 k_begin = blockIdx.z * p.k_per_split;
    const u32 k_end = u32_min(p.K, k_begin + p.k_per_split);
    const bool split = p.splits > 1;
    const bool a_vec = (p.lda % 4u == 0) && (((u64)A & 15ULL) == 0);
    const bool b_vec = (p.ldb % 4u == 0) && (((u64)B & 15ULL) == 0);
    const u32 m_tiles = (p.M + BM - 1u) / BM;

    for (u32 ty = blockIdx.y; ty < m_tiles; ty += gridDim.y) {
        const u32 m0 = ty * BM;
        const bool full_m = (m0 + BM <= p.M);
        const bool full_n = (n0 + BN <= p.N);
        const bool full_mn = full_m && full_n;

        float acc[WM_TILES][WN_TILES][4];
        tcEpilogueInit<WM_TILES, WN_TILES>(acc, C, bias, p, m0, n0, wm_base, wn_base, lane, split);

        if (k_begin < k_end) {
            float4 ra[2], rb[2];
            loadRegsTf32<TA, BM, THREADS>(A, p.lda, m0, p.M, k_begin, k_end, full_m, a_vec, tid, ra);
            loadRegsTf32<!TB, BN, THREADS>(B, p.ldb, n0, p.N, k_begin, k_end, full_n, b_vec, tid, rb);
            storeSmemTf32<TA, BM, THREADS>(tid, ra, As[0]);
            storeSmemTf32<!TB, BN, THREADS>(tid, rb, Bs[0]);
            __syncthreads();

            u32 buf = 0;
            for (u32 k0 = k_begin; k0 < k_end; k0 += BK) {
                const u32 next = buf ^ 1u;
                const bool has_next = (k0 + BK < k_end);
                if (has_next) {
                    loadRegsTf32<TA, BM, THREADS>(A, p.lda, m0, p.M, k0 + BK, k_end, full_m, a_vec, tid, ra);
                    loadRegsTf32<!TB, BN, THREADS>(B, p.ldb, n0, p.N, k0 + BK, k_end, full_n, b_vec, tid, rb);
                }

                #pragma unroll
                for (u32 ki = 0; ki < 2u; ki++) {
                    u32 fa[WM_TILES][4];
                    #pragma unroll
                    for (u32 mi = 0; mi < WM_TILES; mi++) {
                        const u32 ar = wm_base + mi * 16u + (lane & 15u);
                        const u32 ac = ki * 2u + (lane >> 4);
                        const u32 a_addr = smem_u32(&As[buf][ar][swiz16(ar, ac) * 4u]);
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(fa[mi][0]), "=r"(fa[mi][1]), "=r"(fa[mi][2]), "=r"(fa[mi][3])
                                     : "r"(a_addr));
                    }
                    #pragma unroll
                    for (u32 ni2 = 0; ni2 < WN_PAIRS; ni2++) {
                        u32 b0, b1, b2, b3;
                        const u32 br = wn_base + ni2 * 16u + ((lane >> 4) * 8u) + (lane & 7u);
                        const u32 bc = ki * 2u + ((lane >> 3) & 1u);
                        const u32 b_addr = smem_u32(&Bs[buf][br][swiz16(br, bc) * 4u]);
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                                     : "r"(b_addr));
                        #pragma unroll
                        for (u32 mi = 0; mi < WM_TILES; mi++) {
                            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                         : "+f"(acc[mi][ni2 * 2u][0]), "+f"(acc[mi][ni2 * 2u][1]),
                                           "+f"(acc[mi][ni2 * 2u][2]), "+f"(acc[mi][ni2 * 2u][3])
                                         : "r"(fa[mi][0]), "r"(fa[mi][1]), "r"(fa[mi][2]), "r"(fa[mi][3]),
                                           "r"(b0), "r"(b1));
                            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                         : "+f"(acc[mi][ni2 * 2u + 1u][0]), "+f"(acc[mi][ni2 * 2u + 1u][1]),
                                           "+f"(acc[mi][ni2 * 2u + 1u][2]), "+f"(acc[mi][ni2 * 2u + 1u][3])
                                         : "r"(fa[mi][0]), "r"(fa[mi][1]), "r"(fa[mi][2]), "r"(fa[mi][3]),
                                           "r"(b2), "r"(b3));
                        }
                    }
                }
                if (has_next) {
                    storeSmemTf32<TA, BM, THREADS>(tid, ra, As[next]);
                    storeSmemTf32<!TB, BN, THREADS>(tid, rb, Bs[next]);
                    __syncthreads();
                }
                buf = next;
            }
        }

        tcEpilogueStore<WM_TILES, WN_TILES>(acc, C, P, p, res, out2, mask, q_buf, ep, m0, n0, wm_base, wn_base, lane, full_mn, split);
        if (ty + gridDim.y < m_tiles) __syncthreads();
    }
}

#define TC_KERNEL(NAME, FN, TA, TB, BM, BN, WM, WN)                                                 \
    extern "C" __global__ void NAME(const float * __restrict__ A, const float * __restrict__ B, float *C, const float * __restrict__ bias, \
                                    float * __restrict__ P, GemmParams p, const float * __restrict__ res, float *out2,          \
                                    float * __restrict__ mask, const float * __restrict__ q_buf, Act ep) {                      \
        FN<TA, TB, BM, BN, WM, WN>(A, B, C, bias, P, p, res, out2, mask, q_buf, ep);                \
    }

#else

#define TC_KERNEL(NAME, FN, TA, TB, BM, BN, WM, WN)                                                 \
    extern "C" __global__ void NAME(const float * __restrict__ A, const float * __restrict__ B, float *C, const float * __restrict__ bias, \
                                    float * __restrict__ P, GemmParams p, const float * __restrict__ res, float *out2,          \
                                    float * __restrict__ mask, const float * __restrict__ q_buf, Act ep) {                      \
        gemmTile<TA, TB>(A, B, C, bias, P, p, res, out2, mask, q_buf, ep);                          \
    }

#endif

TC_KERNEL(gemm_nn_tf32, gemmTf32Tile, false, false, 128u, 128u, 4u, 2u)
TC_KERNEL(gemm_nt_tf32, gemmTf32Tile, false, true,  128u, 128u, 4u, 2u)
TC_KERNEL(gemm_tn_tf32, gemmTf32Tile, true,  false, 128u, 128u, 4u, 2u)
TC_KERNEL(gemm_tt_tf32, gemmTf32Tile, true,  true,  128u, 128u, 4u, 2u)
TC_KERNEL(gemm_nn_tf32_64, gemmTf32Tile, false, false, 64u, 64u, 2u, 2u)
TC_KERNEL(gemm_nt_tf32_64, gemmTf32Tile, false, true,  64u, 64u, 2u, 2u)
TC_KERNEL(gemm_tn_tf32_64, gemmTf32Tile, true,  false, 64u, 64u, 2u, 2u)
TC_KERNEL(gemm_tt_tf32_64, gemmTf32Tile, true,  true,  64u, 64u, 2u, 2u)

TC_KERNEL(gemm_nn_bf16, gemmBf16Tile, false, false, 128u, 128u, 4u, 2u)
TC_KERNEL(gemm_nt_bf16, gemmBf16Tile, false, true,  128u, 128u, 4u, 2u)
TC_KERNEL(gemm_tn_bf16, gemmBf16Tile, true,  false, 128u, 128u, 4u, 2u)
TC_KERNEL(gemm_tt_bf16, gemmBf16Tile, true,  true,  128u, 128u, 4u, 2u)
TC_KERNEL(gemm_nn_bf16_64, gemmBf16Tile, false, false, 64u, 64u, 2u, 2u)
TC_KERNEL(gemm_nt_bf16_64, gemmBf16Tile, false, true,  64u, 64u, 2u, 2u)
TC_KERNEL(gemm_tn_bf16_64, gemmBf16Tile, true,  false, 64u, 64u, 2u, 2u)
TC_KERNEL(gemm_tt_bf16_64, gemmBf16Tile, true,  true,  64u, 64u, 2u, 2u)

// C = (bias | old C | 0) + the split-K partials in split order.
extern "C" __global__ void gemm_reduce(const float * __restrict__ P, float *C, const float * __restrict__ bias, GemmParams p) {
    const u32 n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= p.N) return;
    const u64 mn = (u64)p.M * p.N;
    for (u32 m = blockIdx.y * blockDim.y + threadIdx.y; m < p.M; m += gridDim.y * blockDim.y) {
        float *c = C + (u64)m * p.ldc + n;
        float v = p.init == 1u ? *c : (p.init == 2u ? bias[n] : 0.0f);
        for (u32 s = 0; s < p.splits; s++) v += P[(u64)s * mn + (u64)m * p.N + n];
        *c = v;
    }
}
