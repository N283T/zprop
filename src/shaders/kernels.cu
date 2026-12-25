// Element-wise, gather, and reduction kernels for the MPNN's forward and
// backward passes, loss, and Adam in CUDA (counterparts of kernels.metal).
// Every reduction runs over fixed chunks combined in order, so a run gives
// the same bits every time. Every index is bounds-checked.

// (common.cu comes first.)

// --- small helpers -------------------------------------------------------

struct N1 { u32 n; float value; };

extern "C" __global__ void fill(float *out, N1 p) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.n) out[i] = p.value;
}

extern "C" __global__ void copy(float * __restrict__ out, const float * __restrict__ in, N1 p) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.n) out[i] = in[i];
}

struct RowsW { u32 rows; u32 w; u32 n_src; };

// out[r] = src[idx[r]] (rows of width w).
extern "C" __global__ void gather_rows(float * __restrict__ out, const float * __restrict__ src, const u32 * __restrict__ idx, RowsW p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= p.w) return;
    for (u32 r = blockIdx.y * blockDim.y + threadIdx.y; r < p.rows; r += gridDim.y * blockDim.y) {
        const u32 s = idx[r];
        if (s < p.n_src) out[(u64)r * p.w + c] = src[(u64)s * p.w + c];
    }
}

struct BuildX { u32 ne; u32 dv; u32 de; u32 n_atoms; };

// X[e] = [V[src e] | E[e]] (E only when de > 0).
extern "C" __global__ void build_x(float * __restrict__ x, const float * __restrict__ V, const float * __restrict__ E, const u32 * __restrict__ src, BuildX p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 w = p.dv + p.de;
    if (c >= w) return;
    for (u32 e = blockIdx.y * blockDim.y + threadIdx.y; e < p.ne; e += gridDim.y * blockDim.y) {
        float v;
        if (c < p.dv) {
            const u32 a = src[e];
            v = a < p.n_atoms ? V[(u64)a * p.dv + c] : 0.0f;
        } else {
            v = E[(u64)e * p.de + (c - p.dv)];
        }
        x[(u64)e * w + c] = v;
    }
}

struct Concat { u32 rows; u32 wa; u32 wb; };

// out[r] = [A[r] | B[r]].
extern "C" __global__ void concat_rows(float * __restrict__ out, const float * __restrict__ A, const float * __restrict__ B, Concat p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 w = p.wa + p.wb;
    if (c >= w) return;
    for (u32 r = blockIdx.y * blockDim.y + threadIdx.y; r < p.rows; r += gridDim.y * blockDim.y) {
        out[(u64)r * w + c] = c < p.wa ? A[(u64)r * p.wa + c] : B[(u64)r * p.wb + (c - p.wa)];
    }
}

// --- activations and dropout (helpers in common.cu) ---------------------

extern "C" __global__ void act_fwd(float *out, float *x, const float *res, float *mask,
                                   const float *q_buf, Act p) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n) return;
    float v = x[i];
    if (p.has_res) {
        v = res[i] + v;
        if (p.write_x) x[i] = v;
    }
    float y = act_of(p.kind, slope(p, q_buf, i), v);
    if (p.has_drop) {
        const u64 key = ((u64)p.key_hi << 32) | (u64)p.key_lo;
        const float f = dropout_uniform(key, i) >= p.rate ? 1.0f / (1.0f - p.rate) : 0.0f;
        mask[i] = f;
        y = y * f;
    }
    out[i] = y;
}

struct ActBwd {
    u32 n;
    u32 kind;
    float q;
    u32 q_from_buf;
    u32 q_index;
    u32 has_mask;
    u32 acc_mode;
    u32 prelu;
    u32 src_mode;
    u32 w;
    u32 n_idx;
    u32 n_rev;
};

extern "C" __global__ void act_bwd(float *d, const float *pre, const float *post, const float *mask,
                                   float *acc, float *parts, const float *q_buf, ActBwd p,
                                   const float *s, const u32 *idx, const float *h2, const u32 *rev) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n) return;
    const float q = p.q_from_buf ? q_buf[p.q_index] : p.q;
    float g;
    if (p.src_mode == 0u) {
        g = d[i];
    } else {
        const u32 e = i / p.w, c = i % p.w;
        if (p.src_mode == 1u) {
            const u32 a = u32_min(idx[e], p.n_idx - 1u), r = u32_min(rev[e], p.n_rev - 1u);
            g = s[(u64)a * p.w + c] - h2[(u64)r * p.w + c];
        } else if (p.src_mode == 2u) {
            const u32 a = u32_min(idx[e], p.n_idx - 1u);
            g = s[(u64)a * p.w + c];
        } else {
            const u32 r = u32_min(rev[e], p.n_rev - 1u);
            g = (s[i] + s[(u64)r * p.w + c]) / 2.0f;
        }
    }
    if (p.has_mask) g = g * mask[i];
    const float x = pre[i];
    if (p.prelu) parts[i] = !(x > 0.0f) ? x * g : 0.0f;
    float y = 0.0f;
    if (p.kind == 2u || p.kind == 3u) y = p.has_mask ? act_of(p.kind, q, x) : post[i];
    g = g * grad_of(p.kind, q, x, y);
    d[i] = g;
    if (p.acc_mode == 1u) acc[i] = g + acc[i];
    else if (p.acc_mode == 2u) acc[i] = g;
}

// --- message passing -------------------------------------------------------

struct Undirected { u32 ne; u32 w; };

extern "C" __global__ void undirected_avg(float * __restrict__ out, const float * __restrict__ h, const u32 * __restrict__ rev, Undirected p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= p.w) return;
    for (u32 e = blockIdx.y * blockDim.y + threadIdx.y; e < p.ne; e += gridDim.y * blockDim.y) {
        const u32 r = u32_min(rev[e], p.ne - 1u);
        out[(u64)e * p.w + c] = (h[(u64)e * p.w + c] + h[(u64)r * p.w + c]) / 2.0f;
    }
}

struct GatherSum { u32 rows; u32 w; u32 n_list; u32 n_src; };

extern "C" __global__ void gather_sum(float * __restrict__ out, const float * __restrict__ h, const u32 * __restrict__ start, const u32 * __restrict__ list, GatherSum p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= p.w) return;
    for (u32 r = blockIdx.y * blockDim.y + threadIdx.y; r < p.rows; r += gridDim.y * blockDim.y) {
        const u32 lo = u32_min(start[r], p.n_list), hi = u32_min(start[r + 1u], p.n_list);
        float s = 0.0f;
        for (u32 k = lo; k < hi; k++) {
            const u32 e = list[k];
            if (e < p.n_src) s += h[(u64)e * p.w + c];
        }
        out[(u64)r * p.w + c] = s;
    }
}

struct EdgeDiff { u32 ne; u32 w; u32 n_atoms; };

extern "C" __global__ void edge_diff(float * __restrict__ out, const float * __restrict__ s, const u32 * __restrict__ idx, const float * __restrict__ h, const u32 * __restrict__ rev, EdgeDiff p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= p.w) return;
    for (u32 e = blockIdx.y * blockDim.y + threadIdx.y; e < p.ne; e += gridDim.y * blockDim.y) {
        const u32 a = u32_min(idx[e], p.n_atoms - 1u);
        const u32 r = u32_min(rev[e], p.ne - 1u);
        out[(u64)e * p.w + c] = s[(u64)a * p.w + c] - h[(u64)r * p.w + c];
    }
}

// --- aggregation -------------------------------------------------------------

struct Agg { u32 n_mols; u32 w; u32 kind; float norm; u32 n_atoms; };

extern "C" __global__ void aggregate_fwd(float * __restrict__ out, const float * __restrict__ a, const u32 * __restrict__ mol_start, Agg p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= p.w) return;
    for (u32 m = blockIdx.y * blockDim.y + threadIdx.y; m < p.n_mols; m += gridDim.y * blockDim.y) {
        const u32 lo = u32_min(mol_start[m], p.n_atoms), hi = u32_min(mol_start[m + 1u], p.n_atoms);
        float s = 0.0f;
        for (u32 i = lo; i < hi; i++) s += a[(u64)i * p.w + c];
        if (p.kind == 2u) s = s / p.norm;
        else if (p.kind == 0u && hi > lo) s = s / (float)(hi - lo);
        out[(u64)m * p.w + c] = s;
    }
}

extern "C" __global__ void aggregate_bwd(float * __restrict__ out, const float * __restrict__ dg, const u32 * __restrict__ mol_start, const u32 * __restrict__ batch, Agg p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= p.w) return;
    for (u32 i = blockIdx.y * blockDim.y + threadIdx.y; i < p.n_atoms; i += gridDim.y * blockDim.y) {
        const u32 m = u32_min(batch[i], p.n_mols - 1u);
        const float v = dg[(u64)m * p.w + c];
        float o = v;
        if (p.kind == 2u) o = v / p.norm;
        else if (p.kind == 0u) o = v / (float)(mol_start[m + 1u] - mol_start[m]);
        out[(u64)i * p.w + c] = o;
    }
}

// --- reductions ----------------------------------------------------------------

struct ColSum { u32 rows; u32 w; u32 accumulate; };

extern "C" __global__ void colsum(float *out, const float *m, ColSum p) {
    __shared__ float part[16][32];
    const u32 j = blockIdx.x * 32u + threadIdx.x;
    float s = 0.0f;
    if (j < p.w)
        for (u32 r = threadIdx.y; r < p.rows; r += 16u) s += m[(u64)r * p.w + j];
    part[threadIdx.y][threadIdx.x] = s;
    __syncthreads();
    if (threadIdx.y == 0 && j < p.w) {
        float t = 0.0f;
        for (u32 l = 0; l < 16u; l++) t += part[l][threadIdx.x];
        out[j] = p.accumulate ? out[j] + t : t;
    }
}

struct SumParts { u32 n; u32 chunk; u32 out_index; u32 square; u32 accumulate; };

extern "C" __global__ void sum_partials(float *out, const float *in, SumParts p, const float *scale) {
    __shared__ float part[256];
    const u32 g = blockIdx.x;
    const u32 t = threadIdx.x;
    const u64 lo = (u64)g * p.chunk;
    const u64 hi = u64_min((u64)p.n, lo + p.chunk);
    const float sc = p.square == 2u ? scale[2] : 1.0f;
    float s = 0.0f;
    for (u64 i = lo + t; i < hi; i += 256u) {
        const float v = in[i] * sc;
        s += p.square ? v * v : v;
    }
    part[t] = s;
    for (u32 stride = 128u; stride > 0; stride >>= 1) {
        __syncthreads();
        if (t < stride) part[t] = part[t] + part[t + stride];
    }
    if (t == 0) out[p.out_index + g] = p.accumulate ? out[p.out_index + g] + part[0] : part[0];
}

extern "C" __global__ void max_abs_partials(float *out, const float *in, SumParts p) {
    __shared__ float part[256];
    const u32 g = blockIdx.x;
    const u32 t = threadIdx.x;
    const u64 lo = (u64)g * p.chunk;
    const u64 hi = u64_min((u64)p.n, lo + p.chunk);
    float m = 0.0f;
    for (u64 i = lo + t; i < hi; i += 256u) {
        const float a = fabsf(in[i]);
        if (a > m) m = a;
    }
    part[t] = m;
    for (u32 stride = 128u; stride > 0; stride >>= 1) {
        __syncthreads();
        if (t < stride && part[t + stride] > part[t]) part[t] = part[t + stride];
    }
    if (t == 0) out[p.out_index + g] = part[0];
}

extern "C" __global__ void norm_scale(float *norm) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i != 0) return;
    const float m = norm[1];
    int e = 0;
    if (is_finite(m) && m > 0.0f) frexpf(m, &e);
    norm[2] = ldexpf(1.0f, -e);
    norm[3] = ldexpf(1.0f, e);
}

// --- batch normalization ---------------------------------------------------------

struct Bn { u32 n; u32 w; u32 gamma_off; u32 beta_off; };

extern "C" __global__ void bn_train(const float * __restrict__ x, float * __restrict__ y,
                                    float * __restrict__ xhat, float * __restrict__ inv,
                                    float * __restrict__ run_mean, float * __restrict__ run_var,
                                    const float * __restrict__ params, Bn p) {
    __shared__ float part[16][32];
    __shared__ float s_mean[32];
    __shared__ float s_inv[32];
    const u32 tx = threadIdx.x;
    const u32 ty = threadIdx.y;
    const u32 j = blockIdx.x * 32u + tx;
    const bool valid = j < p.w;
    const float nf = (float)p.n;

    float s = 0.0f;
    if (valid) {
        for (u32 i = ty; i < p.n; i += 16u) s += x[(u64)i * p.w + j];
    }
    part[ty][tx] = s;
    __syncthreads();
    if (ty == 0u) {
        float tot = 0.0f;
        for (u32 l = 0u; l < 16u; l++) tot += part[l][tx];
        s_mean[tx] = tot / nf;
    }
    __syncthreads();
    const float mean = s_mean[tx];

    float v = 0.0f;
    if (valid) {
        for (u32 i = ty; i < p.n; i += 16u) {
            const float d = x[(u64)i * p.w + j] - mean;
            v += d * d;
        }
    }
    part[ty][tx] = v;
    __syncthreads();
    if (ty == 0u) {
        float tot_v = 0.0f;
        for (u32 l = 0u; l < 16u; l++) tot_v += part[l][tx];
        const float variance = tot_v / nf;
        const float invstd = 1.0f / sqrtf(variance + 1e-5f);
        s_inv[tx] = invstd;
        if (valid) {
            inv[j] = invstd;
            const float unbiased = p.n > 1u ? tot_v / (nf - 1.0f) : variance;
            run_mean[j] = (1.0f - 0.1f) * run_mean[j] + 0.1f * mean;
            run_var[j] = (1.0f - 0.1f) * run_var[j] + 0.1f * unbiased;
        }
    }
    __syncthreads();
    const float invstd = s_inv[tx];
    if (valid) {
        const float gamma = params[p.gamma_off + j];
        const float beta = params[p.beta_off + j];
        for (u32 i = ty; i < p.n; i += 16u) {
            const u64 idx = (u64)i * p.w + j;
            const float xh = (x[idx] - mean) * invstd;
            xhat[idx] = xh;
            y[idx] = xh * gamma + beta;
        }
    }
}

struct BnEval { u32 n; u32 w; u32 gamma_off; u32 beta_off; u32 folded; };

extern "C" __global__ void bn_eval(const float *x, float *y, const float *a, const float *b,
                                   const float *params, BnEval p) {
    const u32 j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= p.w) return;
    float al, be;
    if (p.folded) {
        al = a[j];
        be = b[j];
    } else {
        const float invstd = 1.0f / sqrtf(b[j] + 1e-5f);
        al = invstd * params[p.gamma_off + j];
        be = params[p.beta_off + j] - a[j] * al;
    }
    for (u32 i = blockIdx.y * blockDim.y + threadIdx.y; i < p.n; i += gridDim.y * blockDim.y) {
        y[(u64)i * p.w + j] = x[(u64)i * p.w + j] * al + be;
    }
}

extern "C" __global__ void bn_bwd(const float * __restrict__ dy, float * __restrict__ dx,
                                  const float * __restrict__ xhat, const float * __restrict__ inv,
                                  const float * __restrict__ params, float * __restrict__ grad, Bn p) {
    __shared__ float part_w[16][32];
    __shared__ float part_b[16][32];
    const u32 tx = threadIdx.x;
    const u32 ty = threadIdx.y;
    const u32 j = blockIdx.x * 32u + tx;
    const bool valid = j < p.w;
    const float nf = (float)p.n;

    float sw = 0.0f, sb = 0.0f;
    if (valid) {
        for (u32 i = ty; i < p.n; i += 16u) {
            const u64 idx = (u64)i * p.w + j;
            const float d = dy[idx];
            sw += d * xhat[idx];
            sb += d;
        }
    }
    part_w[ty][tx] = sw;
    part_b[ty][tx] = sb;
    __syncthreads();
    if (ty == 0u) {
        float tot_w = 0.0f, tot_b = 0.0f;
        for (u32 l = 0u; l < 16u; l++) {
            tot_w += part_w[l][tx];
            tot_b += part_b[l][tx];
        }
        if (valid) {
            grad[p.gamma_off + j] = tot_w;
            grad[p.beta_off + j] = tot_b;
            const float gamma = params[p.gamma_off + j];
            part_w[0][tx] = gamma * tot_w / nf;
            part_b[0][tx] = gamma * tot_b / nf;
        } else {
            part_w[0][tx] = 0.0f;
            part_b[0][tx] = 0.0f;
        }
    }
    __syncthreads();
    if (valid) {
        const float gamma = params[p.gamma_off + j];
        const float invj = inv[j];
        const float mean_dxx = part_w[0][tx];
        const float mean_dx = part_b[0][tx];
        for (u32 i = ty; i < p.n; i += 16u) {
            const u64 idx = (u64)i * p.w + j;
            const float dxv = gamma * dy[idx];
            dx[idx] = invj * (dxv - mean_dx - xhat[idx] * mean_dxx);
        }
    }
}

// --- loss ----------------------------------------------------------------------

struct Loss { u32 n; u32 t; u32 k; u32 kind; float inv_n; u32 want_grad; };

extern "C" __global__ void loss_fwd(const float *out, const float *y, const float *rw, const float *tw,
                                    float *d_out, float *parts, Loss p) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n * p.t) return;
    const u32 b = i / p.t, kk = i % p.t;
    const float target = y[i];
    const u32 width = p.kind == 2u ? p.k : 1u;
    if (is_nan(target)) {
        parts[i] = 0.0f;
        if (p.want_grad)
            for (u32 j = 0; j < width; j++) d_out[(u64)i * width + j] = 0.0f;
        return;
    }
    const float f = rw[b] * tw[kk];
    if (p.kind == 0u) {
        const float diff = out[i] - target;
        parts[i] = diff * diff * f;
        if (p.want_grad) d_out[i] = 2.0f * diff * f * p.inv_n;
    } else if (p.kind == 1u) {
        const float z = out[i];
        const float l = fmaxf(z, 0.0f) - z * target + logf(1.0f + expf(-fabsf(z)));
        parts[i] = l * f;
        if (p.want_grad) d_out[i] = (1.0f / (1.0f + expf(-z)) - target) * f * p.inv_n;
    } else {
        const float *row = out + (u64)i * p.k;
        const u32 c = u32_min((u32)target, p.k - 1u);
        float mx = neg_inf();
        for (u32 j = 0; j < p.k; j++) mx = fmaxf(mx, row[j]);
        float s = 0.0f;
        for (u32 j = 0; j < p.k; j++) s += expf(row[j] - mx);
        const float lse = mx + logf(s);
        parts[i] = (lse - row[c]) * f;
        if (p.want_grad)
            for (u32 j = 0; j < p.k; j++) {
                const float sm = expf(row[j] - lse);
                d_out[(u64)i * p.k + j] = (sm - (j == c ? 1.0f : 0.0f)) * f * p.inv_n;
            }
    }
}

// --- Adam ------------------------------------------------------------------------

struct Adam {
    u32 n;
    float w1, b2, w2, step_size, bc2_sqrt;
    u32 has_clip;
    float clip;
};

extern "C" __global__ void adam(float *params, const float *grad, float *m, float *v,
                                const float *norm, Adam p) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n) return;
    float g = grad[i];
    if (p.has_clip) {
        const float nrm = sqrtf(norm[0]) * norm[3];
        const float coef = is_nan(nrm) ? 1.0f : fminf(1.0f, p.clip / (nrm + 1e-6f));
        g = g * coef;
    }
    const float mm = __fmaf_rn(p.w1, g - m[i], m[i]);
    m[i] = mm;
    float vv = v[i] * p.b2;
    vv = vv + p.w2 * g * g;
    v[i] = vv;
    const float denom = sqrtf(vv) / p.bc2_sqrt + 1e-8f;
    params[i] = params[i] + p.step_size * mm / denom;
}

// --- attentive aggregation (inference) -----------------------------------------

extern "C" __global__ void attentive_weights(float *l, N1 p) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.n) l[i] = expf(l[i]);
}

extern "C" __global__ void attentive_sum(float *z, const float *h, const float *wts,
                                         const u32 *mol_start, Agg p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= p.w) return;
    for (u32 m = blockIdx.y * blockDim.y + threadIdx.y; m < p.n_mols; m += gridDim.y * blockDim.y) {
        const u32 lo = u32_min(mol_start[m], p.n_atoms), hi = u32_min(mol_start[m + 1u], p.n_atoms);
        float s = 0.0f;
        for (u32 i = lo; i < hi; i++) s += wts[i];
        float o = 0.0f;
        for (u32 i = lo; i < hi; i++) o += (wts[i] / s) * h[(u64)i * p.w + c];
        z[(u64)m * p.w + c] = o;
    }
}
