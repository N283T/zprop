// Definitions shared by gemm.metal and kernels.metal (the library is the
// three files concatenated, this one first).

#include <metal_stdlib>
using namespace metal;

// The CPU code does not fuse a multiply and an add; neither do the
// kernels (a product's simdgroup multiply-accumulate is a fused chain on
// both sides).
#pragma METAL fp contract(off)

#define UNROLL _Pragma("clang loop unroll(full)")

// --- activations and dropout ------------------------------------------

// kind: 0 relu, 1 leaky relu / prelu (slope q), 2 elu (alpha q), 3 tanh,
// 4 selu, 5 prelu with one slope per column (q_buf[col]).
struct Act {
    uint n;
    uint kind;
    float q;
    uint q_from_buf;   // slope from q_buf[q_index] (trained PReLU)
    uint q_index;
    uint cols;         // kind 5
    uint has_res;
    uint has_drop;
    float rate;
    uint key_lo, key_hi;
    // Write the pre-activation back to x (with has_res); ReLU's backward
    // pass reads the output instead (x > 0 exactly when relu(x) > 0).
    uint write_x;
};

inline float erf_approx(float x) {
    const float ax = fabs(x);
    if (ax < 1e-4f) return 1.1283791670955126f * x;
    if (ax > 6.0f) return x >= 0.0f ? 1.0f : -1.0f;
    const float t = 1.0f / (1.0f + 0.3275911f * ax);
    const float p = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    const float y = 1.0f - p * exp(-ax * ax);
    return x >= 0.0f ? y : -y;
}

inline float act_of(uint kind, float q, float x) {
    switch (kind) {
        case 0: return x > 0.0f ? x : 0.0f;
        case 1: case 5: return x > 0.0f ? x : x * q;
        case 2: return x > 0.0f ? x : q * (exp(x) - 1.0f);
        case 3: return precise::tanh(x);
        case 6: return x >= 0.0f ? x / (1.0f + exp(-x)) : (x * exp(x)) / (1.0f + exp(x));
        case 7: return 0.5f * x * (1.0f + erf_approx(x * 0.70710678118654752440f));
        case 8: return x;
        default: {
            const float scale = 1.0507009873554804934193349852946f;
            const float alpha = 1.6732632423543772848170429916717f;
            return x > 0.0f ? scale * x : scale * alpha * (exp(x) - 1.0f);
        }
    }
}

inline float grad_of(uint kind, float q, float x, float y) {
    switch (kind) {
        case 0: return x > 0.0f ? 1.0f : 0.0f;
        case 1: case 5: return x > 0.0f ? 1.0f : q;
        case 2: return x > 0.0f ? 1.0f : y + q;
        case 6: {
            if (!isfinite(x)) return isnan(x) ? x : (x > 0.0f ? 1.0f : 0.0f);
            const float ex = x >= 0.0f ? exp(-x) : exp(x);
            const float sig = x >= 0.0f ? 1.0f / (1.0f + ex) : ex / (1.0f + ex);
            return sig * (1.0f + x * (1.0f - sig));
        }
        case 7: {
            if (!isfinite(x)) return isnan(x) ? x : (x > 0.0f ? 1.0f : 0.0f);
            const float cdf = 0.5f * (1.0f + erf_approx(x * 0.70710678118654752440f));
            const float pdf = 0.39894228040143267794f * exp(-0.5f * x * x);
            return cdf + x * pdf;
        }
        case 8: return 1.0f;
        default: return 1.0f - y * y;
    }
}

inline ulong splitmix(ulong x) {
    x = x + 0x9e3779b97f4a7c15ul;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ul;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebul;
    return x ^ (x >> 31);
}

// rng.Dropout.uniform: the same masks as the CPU.
inline float dropout_uniform(ulong key, ulong i) {
    const ulong h = splitmix(key + i * 0xd1b54a32d192ed03ul);
    return float(h >> 40) * 0x1p-24f;
}

inline float slope(constant Act &p, device const float *q_buf, uint i) {
    if (p.kind == 5) return q_buf[i % p.cols];
    return p.q_from_buf ? q_buf[p.q_index] : p.q;
}

// One element of `act_fwd`'s work, shared with the products' epilogue:
// v (the value, i its index in a matrix of `p.cols`... see `slope`) plus
// the residual, the pre-activation written back when asked, the activation
// and dropout. Returns the output.
inline float act_element(constant Act &p, device const float *q_buf, device const float *res,
                         device float *x, device float *mask, ulong i, float v) {
    if (p.has_res) {
        v = res[i] + v;
        if (p.write_x) x[i] = v;
    } else if (p.write_x) {
        x[i] = v;
    }
    float y = act_of(p.kind, slope(p, q_buf, (uint)i), v);
    if (p.has_drop) {
        const ulong key = (ulong(p.key_hi) << 32) | ulong(p.key_lo);
        const float f = dropout_uniform(key, i) >= p.rate ? 1.0f / (1.0f - p.rate) : 0.0f;
        mask[i] = f;
        y = y * f;
    }
    return y;
}

