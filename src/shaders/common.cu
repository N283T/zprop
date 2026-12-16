// Definitions shared by gemm.cu and kernels.cu (compiled as one NVRTC
// translation unit with --fmad=false, this file first).

typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

__device__ __forceinline__ u32 u32_min(u32 a, u32 b) { return a < b ? a : b; }
__device__ __forceinline__ u64 u64_min(u64 a, u64 b) { return a < b ? a : b; }
__device__ __forceinline__ bool is_nan(float x) { return x != x; }
__device__ __forceinline__ bool is_finite(float x) {
    return (__float_as_uint(x) & 0x7f800000u) != 0x7f800000u;
}
__device__ __forceinline__ float neg_inf() { return -__uint_as_float(0x7f800000u); }

// --- activations and dropout ------------------------------------------

// kind: 0 relu, 1 leaky relu / prelu (slope q), 2 elu (alpha q), 3 tanh,
// 4 selu, 5 prelu with one slope per column (q_buf[col]).
// Matches gpu.ActParams byte-for-byte.
struct Act {
    u32 n;
    u32 kind;
    float q;
    u32 q_from_buf;
    u32 q_index;
    u32 cols;
    u32 has_res;
    u32 has_drop;
    float rate;
    u32 key_lo;
    u32 key_hi;
    u32 write_x;
};

__device__ __forceinline__ float act_of(u32 kind, float q, float x) {
    switch (kind) {
        case 0: return x > 0.0f ? x : 0.0f;
        case 1:
        case 5: return x > 0.0f ? x : x * q;
        case 2: return x > 0.0f ? x : q * expm1f(x);
        case 3: return tanhf(x);
        case 6: return x >= 0.0f ? x / (1.0f + expf(-x)) : (x * expf(x)) / (1.0f + expf(x));
        case 7: return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
        case 8: return x;
        default: {
            const float scale = 1.0507009873554804934193349852946f;
            const float alpha = 1.6732632423543772848170429916717f;
            return x > 0.0f ? scale * x : scale * alpha * expm1f(x);
        }
    }
}

__device__ __forceinline__ float grad_of(u32 kind, float q, float x, float y) {
    switch (kind) {
        case 0: return x > 0.0f ? 1.0f : 0.0f;
        case 1:
        case 5: return x > 0.0f ? 1.0f : q;
        case 2: return x > 0.0f ? 1.0f : y + q;
        case 6: {
            if (!isfinite(x)) return isnan(x) ? x : (x > 0.0f ? 1.0f : 0.0f);
            const float ex = x >= 0.0f ? expf(-x) : expf(x);
            const float sig = x >= 0.0f ? 1.0f / (1.0f + ex) : ex / (1.0f + ex);
            return sig * (1.0f + x * (1.0f - sig));
        }
        case 7: {
            if (!isfinite(x)) return isnan(x) ? x : (x > 0.0f ? 1.0f : 0.0f);
            const float cdf = 0.5f * (1.0f + erff(x * 0.70710678118654752440f));
            const float pdf = 0.39894228040143267794f * expf(-0.5f * x * x);
            return cdf + x * pdf;
        }
        case 8: return 1.0f;
        default: return 1.0f - y * y;
    }
}

__device__ __forceinline__ u64 splitmix(u64 x) {
    x = x + 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// rng.Dropout.uniform: the same masks as the CPU.
__device__ __forceinline__ float dropout_uniform(u64 key, u64 i) {
    const u64 h = splitmix(key + i * 0xd1b54a32d192ed03ULL);
    return (float)(h >> 40) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float slope(const Act &p, const float *q_buf, u32 i) {
    if (p.kind == 5) return q_buf[i % p.cols];
    return p.q_from_buf ? q_buf[p.q_index] : p.q;
}

__device__ __forceinline__ float act_element(const Act &p, const float *q_buf, const float *res,
                                               float *x, float *mask, u64 i, float v) {
    if (p.has_res) {
        v = res[i] + v;
        if (p.write_x) x[i] = v;
    } else if (p.write_x) {
        x[i] = v;
    }
    float y = act_of(p.kind, slope(p, q_buf, (u32)i), v);
    if (p.has_drop) {
        const u64 key = ((u64)p.key_hi << 32) | (u64)p.key_lo;
        const float f = dropout_uniform(key, i) >= p.rate ? 1.0f / (1.0f - p.rate) : 0.0f;
        mask[i] = f;
        y = y * f;
    }
    return y;
}
