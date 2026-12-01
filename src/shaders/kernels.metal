// The element-wise, gather and reduction kernels of the MPNN's forward
// and backward passes, the loss and Adam (the GPU counterparts of
// net.zig, loss.zig and train.zig). Each thread computes its outputs in a
// fixed order, and every reduction runs over fixed chunks combined in
// order, so a kernel gives the same bits on every run. Every index is
// checked against the sizes it is given.

// (common.metal comes first: metal_stdlib, fp contract(off), the
// activations and the dropout hash.)

// --- small helpers -------------------------------------------------------

struct N1 { uint n; float value; };

kernel void fill(device float *out [[buffer(0)]], constant N1 &p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i < p.n) out[i] = p.value;
}

kernel void copy(device float *out [[buffer(0)]], device const float *in [[buffer(1)]], constant N1 &p [[buffer(2)]],
                 uint i [[thread_position_in_grid]]) {
    if (i < p.n) out[i] = in[i];
}

struct RowsW { uint rows; uint w; uint n_src; };

// out[r] = src[idx[r]] (rows of width w).
kernel void gather_rows(device float *out [[buffer(0)]], device const float *src [[buffer(1)]],
                        device const uint *idx [[buffer(2)]], constant RowsW &p [[buffer(3)]],
                        uint2 g [[thread_position_in_grid]]) {
    const uint c = g.x, r = g.y;
    if (r >= p.rows || c >= p.w) return;
    const uint s = idx[r];
    if (s >= p.n_src) return;
    out[(ulong)r * p.w + c] = src[(ulong)s * p.w + c];
}

struct BuildX { uint ne; uint dv; uint de; uint n_atoms; };

// X[e] = [V[src e] | E[e]] (E only when de > 0).
kernel void build_x(device float *x [[buffer(0)]], device const float *V [[buffer(1)]],
                    device const float *E [[buffer(2)]], device const uint *src [[buffer(3)]],
                    constant BuildX &p [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    const uint c = g.x, e = g.y;
    const uint w = p.dv + p.de;
    if (e >= p.ne || c >= w) return;
    float v;
    if (c < p.dv) {
        const uint a = src[e];
        v = a < p.n_atoms ? V[(ulong)a * p.dv + c] : 0.0f;
    } else {
        v = E[(ulong)e * p.de + (c - p.dv)];
    }
    x[(ulong)e * w + c] = v;
}

struct Concat { uint rows; uint wa; uint wb; };

// out[r] = [A[r] | B[r]].
kernel void concat_rows(device float *out [[buffer(0)]], device const float *A [[buffer(1)]],
                        device const float *B [[buffer(2)]], constant Concat &p [[buffer(3)]],
                        uint2 g [[thread_position_in_grid]]) {
    const uint c = g.x, r = g.y;
    const uint w = p.wa + p.wb;
    if (r >= p.rows || c >= w) return;
    out[(ulong)r * w + c] = c < p.wa ? A[(ulong)r * p.wa + c] : B[(ulong)r * p.wb + (c - p.wa)];
}

// --- activations and dropout (helpers in common.metal) ------------------

// x = res + x (when has_res, written back: the pre-activation), out =
// drop(act(x)), mask = the dropout factors.
kernel void act_fwd(device float *out [[buffer(0)]], device float *x [[buffer(1)]],
                    device const float *res [[buffer(2)]], device float *mask [[buffer(3)]],
                    device const float *q_buf [[buffer(4)]], constant Act &p [[buffer(5)]],
                    uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    float v = x[i];
    if (p.has_res) {
        v = res[i] + v;
        if (p.write_x) x[i] = v;
    }
    float y = act_of(p.kind, slope(p, q_buf, i), v);
    if (p.has_drop) {
        const ulong key = (ulong(p.key_hi) << 32) | ulong(p.key_lo);
        const float f = dropout_uniform(key, i) >= p.rate ? 1.0f / (1.0f - p.rate) : 0.0f;
        mask[i] = f;
        y = y * f;
    }
    out[i] = y;
}

struct ActBwd {
    uint n;
    uint kind;
    float q;
    uint q_from_buf;
    uint q_index;
    uint has_mask;
    // 0: no residual; 1: acc = d + acc; 2: acc = d (its first writer).
    uint acc_mode;
    uint prelu;   // write each element's share of the PReLU gradient to parts
    // Where the incoming gradient comes from (element i = row e, column c
    // of a w-wide matrix): 0 d[i] itself; 1 s[idx e] - h2[rev e] (the
    // message passing's backward step); 2 s[idx e] (a gather); 3
    // (s[e] + s[rev e]) / 2 (the undirected average). Fusing these into
    // the activation's backward pass saves writing and reading d.
    uint src_mode;
    uint w;
    uint n_idx;   // rows of s (for idx)
    uint n_rev;   // rows of h2 and s (for rev)
};

// g = incoming gradient (src_mode); g = g * mask; parts[i] = (x <= 0 or
// NaN) ? x * g : 0; d[i] = g * act'(x); acc as acc_mode says.
kernel void act_bwd(device float *d [[buffer(0)]], device const float *pre [[buffer(1)]],
                    device const float *post [[buffer(2)]], device const float *mask [[buffer(3)]],
                    device float *acc [[buffer(4)]], device float *parts [[buffer(5)]],
                    device const float *q_buf [[buffer(6)]], constant ActBwd &p [[buffer(7)]],
                    device const float *s [[buffer(8)]], device const uint *idx [[buffer(9)]],
                    device const float *h2 [[buffer(10)]], device const uint *rev [[buffer(11)]],
                    uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    const float q = p.q_from_buf ? q_buf[p.q_index] : p.q;
    float g;
    if (p.src_mode == 0) {
        g = d[i];
    } else {
        const uint e = i / p.w, c = i % p.w;
        if (p.src_mode == 1) {
            const uint a = min(idx[e], p.n_idx - 1), r = min(rev[e], p.n_rev - 1);
            g = s[(ulong)a * p.w + c] - h2[(ulong)r * p.w + c];
        } else if (p.src_mode == 2) {
            const uint a = min(idx[e], p.n_idx - 1);
            g = s[(ulong)a * p.w + c];
        } else {
            const uint r = min(rev[e], p.n_rev - 1);
            g = (s[i] + s[(ulong)r * p.w + c]) / 2.0f;
        }
    }
    if (p.has_mask) g = g * mask[i];
    const float x = pre[i];
    if (p.prelu) parts[i] = !(x > 0.0f) ? x * g : 0.0f;
    // Only ELU's and tanh's derivatives use the output; with dropout the
    // stored output is masked, so it is recomputed.
    float y = 0.0f;
    if (p.kind == 2 || p.kind == 3) y = p.has_mask ? act_of(p.kind, q, x) : post[i];
    g = g * grad_of(p.kind, q, x, y);
    d[i] = g;
    if (p.acc_mode == 1) acc[i] = g + acc[i];
    else if (p.acc_mode == 2) acc[i] = g;
}

// --- message passing -------------------------------------------------------

struct Undirected { uint ne; uint w; };

kernel void undirected_avg(device float *out [[buffer(0)]], device const float *h [[buffer(1)]],
                           device const uint *rev [[buffer(2)]], constant Undirected &p [[buffer(3)]],
                           uint2 g [[thread_position_in_grid]]) {
    const uint c = g.x, e = g.y;
    if (e >= p.ne || c >= p.w) return;
    const uint r = min(rev[e], p.ne - 1);
    out[(ulong)e * p.w + c] = (h[(ulong)e * p.w + c] + h[(ulong)r * p.w + c]) / 2.0f;
}

struct GatherSum { uint rows; uint w; uint n_list; uint n_src; };

// out[r] = sum of h[list[start[r] .. start[r+1]]], in list order.
kernel void gather_sum(device float *out [[buffer(0)]], device const float *h [[buffer(1)]],
                       device const uint *start [[buffer(2)]], device const uint *list [[buffer(3)]],
                       constant GatherSum &p [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    const uint c = g.x, r = g.y;
    if (r >= p.rows || c >= p.w) return;
    const uint lo = min(start[r], p.n_list), hi = min(start[r + 1], p.n_list);
    float s = 0.0f;
    for (uint k = lo; k < hi; k++) {
        const uint e = list[k];
        if (e < p.n_src) s += h[(ulong)e * p.w + c];
    }
    out[(ulong)r * p.w + c] = s;
}

struct EdgeDiff { uint ne; uint w; uint n_atoms; };

// out[e] = s[idx e] - h[rev e].
kernel void edge_diff(device float *out [[buffer(0)]], device const float *s [[buffer(1)]],
                      device const uint *idx [[buffer(2)]], device const float *h [[buffer(3)]],
                      device const uint *rev [[buffer(4)]], constant EdgeDiff &p [[buffer(5)]],
                      uint2 g [[thread_position_in_grid]]) {
    const uint c = g.x, e = g.y;
    if (e >= p.ne || c >= p.w) return;
    const uint a = min(idx[e], p.n_atoms - 1);
    const uint r = min(rev[e], p.ne - 1);
    out[(ulong)e * p.w + c] = s[(ulong)a * p.w + c] - h[(ulong)r * p.w + c];
}

// --- aggregation -------------------------------------------------------------

// kind: 0 mean, 1 sum, 2 norm.
struct Agg { uint n_mols; uint w; uint kind; float norm; uint n_atoms; };

kernel void aggregate_fwd(device float *out [[buffer(0)]], device const float *a [[buffer(1)]],
                          device const uint *mol_start [[buffer(2)]], constant Agg &p [[buffer(3)]],
                          uint2 g [[thread_position_in_grid]]) {
    const uint c = g.x, m = g.y;
    if (m >= p.n_mols || c >= p.w) return;
    const uint lo = min(mol_start[m], p.n_atoms), hi = min(mol_start[m + 1], p.n_atoms);
    float s = 0.0f;
    for (uint i = lo; i < hi; i++) s += a[(ulong)i * p.w + c];
    if (p.kind == 2) s = s / p.norm;
    else if (p.kind == 0 && hi > lo) s = s / float(hi - lo);
    out[(ulong)m * p.w + c] = s;
}

// Every atom gets its molecule's gradient (batch[i]: the molecule of atom i).
kernel void aggregate_bwd(device float *out [[buffer(0)]], device const float *dg [[buffer(1)]],
                          device const uint *mol_start [[buffer(2)]], device const uint *batch [[buffer(3)]],
                          constant Agg &p [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    const uint c = g.x, i = g.y;
    if (i >= p.n_atoms || c >= p.w) return;
    const uint m = min(batch[i], p.n_mols - 1);
    const float v = dg[(ulong)m * p.w + c];
    float o = v;
    if (p.kind == 2) o = v / p.norm;
    else if (p.kind == 0) o = v / float(mol_start[m + 1] - mol_start[m]);
    out[(ulong)i * p.w + c] = o;
}

// --- reductions ----------------------------------------------------------------

struct ColSum { uint rows; uint w; uint accumulate; };

// out[j] (+)= sum over rows of m[:, j]. Threadgroups of 32 columns x 16
// row lanes: lane l sums rows l, l + 16, ... in order, then the 16 partial
// sums are added in lane order.
kernel void colsum(device float *out [[buffer(0)]], device const float *m [[buffer(1)]],
                   constant ColSum &p [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                   uint2 lid [[thread_position_in_threadgroup]]) {
    threadgroup float part[16][32];
    const uint j = tg.x * 32 + lid.x;
    float s = 0.0f;
    if (j < p.w)
        for (uint r = lid.y; r < p.rows; r += 16) s += m[(ulong)r * p.w + j];
    part[lid.y][lid.x] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid.y == 0 && j < p.w) {
        float t = 0.0f;
        for (uint l = 0; l < 16; l++) t += part[l][lid.x];
        out[j] = p.accumulate ? out[j] + t : t;
    }
}

// square: 0 the values, 1 their squares, 2 the squares of the values
// times scale[2] (an exact power of two, `norm_scale`).
struct SumParts { uint n; uint chunk; uint out_index; uint square; uint accumulate; };

// Threadgroup g (256 threads) sums in[g * chunk ..][0 .. chunk] (squares
// when `square`) into out[out_index + g]: thread t takes elements t,
// t + 256, ... of the chunk in order, then the 256 sums are added as a
// fixed tree. A second call over the partials gives the total.
kernel void sum_partials(device float *out [[buffer(0)]], device const float *in [[buffer(1)]],
                         constant SumParts &p [[buffer(2)]], device const float *scale [[buffer(3)]],
                         uint g [[threadgroup_position_in_grid]],
                         uint t [[thread_position_in_threadgroup]]) {
    threadgroup float part[256];
    const ulong lo = (ulong)g * p.chunk;
    const ulong hi = min((ulong)p.n, lo + p.chunk);
    const float sc = p.square == 2 ? scale[2] : 1.0f;
    float s = 0.0f;
    for (ulong i = lo + t; i < hi; i += 256) {
        const float v = in[i] * sc;
        s += p.square ? v * v : v;
    }
    part[t] = s;
    for (uint stride = 128; stride > 0; stride /= 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < stride) part[t] = part[t] + part[t + stride];
    }
    if (t == 0) out[p.out_index + g] = p.accumulate ? out[p.out_index + g] + part[0] : part[0];
}

// out[out_index + g] = the largest |x| of in[g * chunk ..][0 .. chunk]
// (NaN ignored; a maximum is the same in any order). Two calls, as
// `sum_partials`, give the largest of all.
kernel void max_abs_partials(device float *out [[buffer(0)]], device const float *in [[buffer(1)]],
                             constant SumParts &p [[buffer(2)]], uint g [[threadgroup_position_in_grid]],
                             uint t [[thread_position_in_threadgroup]]) {
    threadgroup float part[256];
    const ulong lo = (ulong)g * p.chunk;
    const ulong hi = min((ulong)p.n, lo + p.chunk);
    float m = 0.0f;
    for (ulong i = lo + t; i < hi; i += 256) {
        const float a = fabs(in[i]);
        if (a > m) m = a;
    }
    part[t] = m;
    for (uint stride = 128; stride > 0; stride /= 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < stride && part[t + stride] > part[t]) part[t] = part[t + stride];
    }
    if (t == 0) out[p.out_index + g] = part[0];
}

// The gradient norm's scale: from norm[1] = the largest |g|, norm[2] =
// 2^-e and norm[3] = 2^e with the largest |g| in [2^(e-1), 2^e) (1 and 1
// when it is 0 or not finite). Squares of g * 2^-e cannot overflow; for
// gradients whose squares fit in float32 the scaled sum is the unscaled
// sum times 2^-2e exactly, so the norm has the same bits as without.
kernel void norm_scale(device float *norm [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i != 0) return;
    const float m = norm[1];
    int e = 0;
    if (isfinite(m) && m > 0.0f) frexp(m, e);
    norm[2] = ldexp(1.0f, -e);
    norm[3] = ldexp(1.0f, e);
}

// --- batch normalization ---------------------------------------------------------

struct Bn { uint n; uint w; uint gamma_off; uint beta_off; };

// Training mode (torch's BatchNorm1d, eps 1e-5, momentum 0.1): batch
// statistics (biased variance), running statistics updated with the
// unbiased variance; one thread per column.
kernel void bn_train(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                     device float *xhat [[buffer(2)]], device float *inv [[buffer(3)]],
                     device float *run_mean [[buffer(4)]], device float *run_var [[buffer(5)]],
                     device const float *params [[buffer(6)]], constant Bn &p [[buffer(7)]],
                     uint j [[thread_position_in_grid]]) {
    if (j >= p.w) return;
    const float nf = float(p.n);
    float s = 0.0f;
    for (uint i = 0; i < p.n; i++) s += x[(ulong)i * p.w + j];
    const float mean = s / nf;
    float v = 0.0f;
    for (uint i = 0; i < p.n; i++) {
        const float d = x[(ulong)i * p.w + j] - mean;
        v += d * d;
    }
    const float variance = v / nf;
    const float invstd = 1.0f / sqrt(variance + 1e-5f);
    inv[j] = invstd;
    const float gamma = params[p.gamma_off + j], beta = params[p.beta_off + j];
    for (uint i = 0; i < p.n; i++) {
        const float xh = (x[(ulong)i * p.w + j] - mean) * invstd;
        xhat[(ulong)i * p.w + j] = xh;
        y[(ulong)i * p.w + j] = xh * gamma + beta;
    }
    const float unbiased = p.n > 1 ? v / (nf - 1.0f) : variance;
    run_mean[j] = (1.0f - 0.1f) * run_mean[j] + 0.1f * mean;
    run_var[j] = (1.0f - 0.1f) * run_var[j] + 0.1f * unbiased;
}

struct BnEval { uint n; uint w; uint gamma_off; uint beta_off; uint folded; };

// Evaluation: running statistics (`folded`: a and b are already
// alpha = invstd * gamma and beta - mean * alpha, as model.zig keeps them).
kernel void bn_eval(device const float *x [[buffer(0)]], device float *y [[buffer(1)]],
                    device const float *a [[buffer(2)]], device const float *b [[buffer(3)]],
                    device const float *params [[buffer(4)]], constant BnEval &p [[buffer(5)]],
                    uint2 g [[thread_position_in_grid]]) {
    const uint j = g.x, i = g.y;
    if (i >= p.n || j >= p.w) return;
    float al, be;
    if (p.folded) {
        al = a[j];
        be = b[j];
    } else {
        const float invstd = 1.0f / sqrt(b[j] + 1e-5f);
        al = invstd * params[p.gamma_off + j];
        be = params[p.beta_off + j] - a[j] * al;
    }
    y[(ulong)i * p.w + j] = x[(ulong)i * p.w + j] * al + be;
}

kernel void bn_bwd(device const float *dy [[buffer(0)]], device float *dx [[buffer(1)]],
                   device const float *xhat [[buffer(2)]], device const float *inv [[buffer(3)]],
                   device const float *params [[buffer(4)]], device float *grad [[buffer(5)]],
                   constant Bn &p [[buffer(6)]], uint j [[thread_position_in_grid]]) {
    if (j >= p.w) return;
    const float nf = float(p.n);
    float sw = 0.0f, sb = 0.0f;
    for (uint i = 0; i < p.n; i++) {
        const float d = dy[(ulong)i * p.w + j];
        sw += d * xhat[(ulong)i * p.w + j];
        sb += d;
    }
    grad[p.gamma_off + j] = sw;
    grad[p.beta_off + j] = sb;
    const float gamma = params[p.gamma_off + j];
    const float mean_dx = gamma * sb / nf;
    const float mean_dxx = gamma * sw / nf;
    for (uint i = 0; i < p.n; i++) {
        const float dxv = gamma * dy[(ulong)i * p.w + j];
        dx[(ulong)i * p.w + j] = inv[j] * (dxv - mean_dx - xhat[(ulong)i * p.w + j] * mean_dxx);
    }
}

// --- loss ----------------------------------------------------------------------

// kind: 0 mse, 1 bce, 2 ce (k classes).
struct Loss { uint n; uint t; uint k; uint kind; float inv_n; uint want_grad; };

// One thread per (row, task): its loss share (0 for a missing target) into
// parts, its gradient into d_out (scaled by 1/N).
kernel void loss_fwd(device const float *out [[buffer(0)]], device const float *y [[buffer(1)]],
                     device const float *rw [[buffer(2)]], device const float *tw [[buffer(3)]],
                     device float *d_out [[buffer(4)]], device float *parts [[buffer(5)]],
                     constant Loss &p [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n * p.t) return;
    const uint b = i / p.t, kk = i % p.t;
    const float target = y[i];
    const uint width = p.kind == 2 ? p.k : 1;
    if (isnan(target)) {
        parts[i] = 0.0f;
        if (p.want_grad)
            for (uint j = 0; j < width; j++) d_out[(ulong)i * width + j] = 0.0f;
        return;
    }
    const float f = rw[b] * tw[kk];
    if (p.kind == 0) {
        const float diff = out[i] - target;
        parts[i] = diff * diff * f;
        if (p.want_grad) d_out[i] = 2.0f * diff * f * p.inv_n;
    } else if (p.kind == 1) {
        const float z = out[i];
        const float l = max(z, 0.0f) - z * target + log(1.0f + exp(-fabs(z)));
        parts[i] = l * f;
        if (p.want_grad) d_out[i] = (1.0f / (1.0f + exp(-z)) - target) * f * p.inv_n;
    } else {
        device const float *row = out + (ulong)i * p.k;
        const uint c = min(uint(target), p.k - 1);
        float mx = -INFINITY;
        for (uint j = 0; j < p.k; j++) mx = max(mx, row[j]);
        float s = 0.0f;
        for (uint j = 0; j < p.k; j++) s += exp(row[j] - mx);
        const float lse = mx + log(s);
        parts[i] = (lse - row[c]) * f;
        if (p.want_grad)
            for (uint j = 0; j < p.k; j++) {
                const float sm = exp(row[j] - lse);
                d_out[(ulong)i * p.k + j] = (sm - (j == c ? 1.0f : 0.0f)) * f * p.inv_n;
            }
    }
}

// --- Adam ------------------------------------------------------------------------

struct Adam {
    uint n;
    float w1, b2, w2, step_size, bc2_sqrt;
    uint has_clip;
    float clip;
};

// torch's Adam (see train.adamStep); with clipping, the gradient is first
// scaled by min(1, clip / (norm + 1e-6)), norm = sqrt(norm[0]) * norm[3]
// (`norm_scale`). As on the CPU (train.clipGradients): a NaN norm (a NaN
// gradient) leaves the gradient unscaled, an infinite norm scales it by 0
// (an infinite element becomes NaN); either way the weights become NaN and
// the run stops at the end of the epoch on its non-finite loss.
kernel void adam(device float *params [[buffer(0)]], device const float *grad [[buffer(1)]],
                 device float *m [[buffer(2)]], device float *v [[buffer(3)]],
                 device const float *norm [[buffer(4)]], constant Adam &p [[buffer(5)]],
                 uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    float g = grad[i];
    if (p.has_clip) {
        const float nrm = sqrt(norm[0]) * norm[3];
        const float coef = isnan(nrm) ? 1.0f : min(1.0f, p.clip / (nrm + 1e-6f));
        g = g * coef;
    }
    const float mm = fma(p.w1, g - m[i], m[i]);
    m[i] = mm;
    float vv = v[i] * p.b2;
    vv = vv + p.w2 * g * g;
    v[i] = vv;
    const float denom = sqrt(vv) / p.bc2_sqrt + 1e-8f;
    params[i] = params[i] + p.step_size * mm / denom;
}

// --- attentive aggregation (inference) -----------------------------------------

kernel void attentive_weights(device float *l [[buffer(0)]], constant N1 &p [[buffer(1)]],
                              uint i [[thread_position_in_grid]]) {
    if (i < p.n) l[i] = exp(l[i]);
}

// z[m] = sum over the atoms i of m of (w_i / sum w) h_i, w = exp(logit).
kernel void attentive_sum(device float *z [[buffer(0)]], device const float *h [[buffer(1)]],
                          device const float *wts [[buffer(2)]], device const uint *mol_start [[buffer(3)]],
                          constant Agg &p [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    const uint c = g.x, m = g.y;
    if (m >= p.n_mols || c >= p.w) return;
    const uint lo = min(mol_start[m], p.n_atoms), hi = min(mol_start[m + 1], p.n_atoms);
    float s = 0.0f;
    for (uint i = lo; i < hi; i++) s += wts[i];
    float o = 0.0f;
    for (uint i = lo; i < hi; i++) o += (wts[i] / s) * h[(ulong)i * p.w + c];
    z[(ulong)m * p.w + c] = o;
}
