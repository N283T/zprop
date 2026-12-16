// Kernels for JK-DMPNN, VN-DMPNN, ModernDMPNN, RMSNorm, LayerNorm, and learned
// readouts (PNA, GatedAttn, GeM) in CUDA. Deterministic execution (no atomics).

struct ArchAddVec { u32 n; u32 accum; };

extern "C" __global__ void add_vec(float *dst, const float *a, const float *b, ArchAddVec p) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.n) return;
    if (p.accum) {
        dst[i] = dst[i] + a[i];
    } else {
        dst[i] = a[i] + b[i];
    }
}

struct ArchScatterAdd { u32 rows; u32 w; u32 n_src; };

extern "C" __global__ void scatter_add_idx(float * __restrict__ dst, const float * __restrict__ src,
                                           const u32 * __restrict__ idx, ArchScatterAdd p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= p.w) return;
    for (u32 r = blockIdx.y * blockDim.y + threadIdx.y; r < p.rows; r += gridDim.y * blockDim.y) {
        const u32 s = idx[r];
        if (s < p.n_src) dst[(u64)r * p.w + c] += src[(u64)s * p.w + c];
    }
}

struct ArchMolMean { u32 n_atoms; u32 w; u32 n_mols; };

extern "C" __global__ void atom_mol_mean_add(float * __restrict__ dst, const float * __restrict__ d_mol,
                                             const u32 * __restrict__ mol_start, const u32 * __restrict__ batch,
                                             ArchMolMean p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= p.w) return;
    for (u32 a = blockIdx.y * blockDim.y + threadIdx.y; a < p.n_atoms; a += gridDim.y * blockDim.y) {
        const u32 m = batch[a];
        if (m < p.n_mols) {
            const u32 cnt = mol_start[m + 1] - mol_start[m];
            if (cnt > 0) dst[(u64)a * p.w + c] += d_mol[(u64)m * p.w + c] / (float)cnt;
        }
    }
}

struct ArchEdgeToMol { u32 n_mols; u32 w; };

extern "C" __global__ void edge_to_mol_sum(float * __restrict__ out_mol, const float * __restrict__ in_edge,
                                           const u32 * __restrict__ mol_start, const u32 * __restrict__ out_start,
                                           const u32 * __restrict__ out_list, ArchEdgeToMol p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= p.w) return;
    for (u32 m = blockIdx.y * blockDim.y + threadIdx.y; m < p.n_mols; m += gridDim.y * blockDim.y) {
        float acc = 0.0f;
        const u32 a0 = mol_start[m], a1 = mol_start[m + 1];
        for (u32 a = a0; a < a1; a++) {
            const u32 e0 = out_start[a], e1 = out_start[a + 1];
            for (u32 k = e0; k < e1; k++) {
                acc += in_edge[(u64)out_list[k] * p.w + c];
            }
        }
        out_mol[(u64)m * p.w + c] = acc;
    }
}

struct ArchConcatMp { u32 rows; u32 dv; u32 dh; u32 has_b; u32 has_c; u32 n_mols; };

extern "C" __global__ void concat_mp_out(float * __restrict__ out, const float * __restrict__ V,
                                         const float * __restrict__ A, const float * __restrict__ B,
                                         const float * __restrict__ C, const u32 * __restrict__ batch,
                                         ArchConcatMp p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 w = p.dv + p.dh * (1 + p.has_b + p.has_c);
    if (c >= w) return;
    for (u32 r = blockIdx.y * blockDim.y + threadIdx.y; r < p.rows; r += gridDim.y * blockDim.y) {
        float v = 0.0f;
        if (c < p.dv) {
            v = V[(u64)r * p.dv + c];
        } else if (c < p.dv + p.dh) {
            v = A[(u64)r * p.dh + (c - p.dv)];
        } else if (p.has_b && c < p.dv + 2 * p.dh) {
            v = B[(u64)r * p.dh + (c - p.dv - p.dh)];
        } else {
            const u32 col = c - p.dv - (1 + p.has_b) * p.dh;
            const u32 m = batch[r];
            v = m < p.n_mols ? C[(u64)m * p.dh + col] : 0.0f;
        }
        out[(u64)r * w + c] = v;
    }
}

extern "C" __global__ void split_mp_out(float * __restrict__ dA, float * __restrict__ dB, float * __restrict__ dGa,
                                        const float * __restrict__ dcm, ArchConcatMp p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= p.dh) return;
    const u32 w = p.dv + p.dh * (1 + p.has_b + p.has_c);
    for (u32 r = blockIdx.y * blockDim.y + threadIdx.y; r < p.rows; r += gridDim.y * blockDim.y) {
        const u64 base = (u64)r * w + p.dv;
        dA[(u64)r * p.dh + c] = dcm[base + c];
        if (p.has_b) dB[(u64)r * p.dh + c] = dcm[base + p.dh + c];
        if (p.has_c) dGa[(u64)r * p.dh + c] = dcm[base + (1 + p.has_b) * p.dh + c];
    }
}

// --- RMSNorm & LayerNorm ----------------------------------------------------

struct ArchNorm { u32 rows; u32 dim; };

extern "C" __global__ void rmsnorm_fwd(float * __restrict__ out, float * __restrict__ rrms_out,
                                       const float * __restrict__ x, const float * __restrict__ w,
                                       ArchNorm p) {
    __shared__ float smem[256];
    const u32 tid = threadIdx.x;
    for (u32 r = blockIdx.x; r < p.rows; r += gridDim.x) {
        const float *rx = x + (u64)r * p.dim;
        float *ro = out + (u64)r * p.dim;
        float sq = 0.0f;
        for (u32 j = tid; j < p.dim; j += 256) {
            const float v = rx[j];
            sq += v * v;
        }
        smem[tid] = sq;
        __syncthreads();
        for (u32 s = 128; s > 0; s >>= 1) {
            if (tid < s) smem[tid] += smem[tid + s];
            __syncthreads();
        }
        const float rr = rsqrtf(smem[0] / (float)p.dim + 1e-6f);
        if (tid == 0) rrms_out[r] = rr;
        for (u32 j = tid; j < p.dim; j += 256) {
            ro[j] = rx[j] * rr * w[j];
        }
        __syncthreads();
    }
}

extern "C" __global__ void rmsnorm_bwd_dx(float * __restrict__ dx, const float * __restrict__ dy,
                                          const float * __restrict__ x, const float * __restrict__ w,
                                          const float * __restrict__ rrms, ArchNorm p) {
    __shared__ float smem[256];
    const u32 tid = threadIdx.x;
    for (u32 r = blockIdx.x; r < p.rows; r += gridDim.x) {
        const float *rx = x + (u64)r * p.dim;
        const float *rdy = dy + (u64)r * p.dim;
        float *rdx = dx + (u64)r * p.dim;
        const float rr = rrms[r];
        float dot = 0.0f;
        for (u32 j = tid; j < p.dim; j += 256) {
            dot += rdy[j] * w[j] * (rx[j] * rr);
        }
        smem[tid] = dot;
        __syncthreads();
        for (u32 s = 128; s > 0; s >>= 1) {
            if (tid < s) smem[tid] += smem[tid + s];
            __syncthreads();
        }
        const float c = smem[0] / (float)p.dim;
        for (u32 j = tid; j < p.dim; j += 256) {
            const float xh = rx[j] * rr;
            rdx[j] = rr * (rdy[j] * w[j] - xh * c);
        }
        __syncthreads();
    }
}

struct ArchNormParts { u32 rows; u32 dim; u32 n_chunks; u32 accum; };

extern "C" __global__ void rmsnorm_bwd_dw_parts(float * __restrict__ parts, const float * __restrict__ dy,
                                                const float * __restrict__ x, const float * __restrict__ rrms,
                                                ArchNormParts p) {
    const u32 j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= p.dim) return;
    for (u32 ch = blockIdx.y * blockDim.y + threadIdx.y; ch < p.n_chunks; ch += gridDim.y * blockDim.y) {
        const u32 r0 = ch * 64;
        const u32 r1 = r0 + 64 < p.rows ? r0 + 64 : p.rows;
        float s = 0.0f;
        for (u32 r = r0; r < r1; r++) {
            s += dy[(u64)r * p.dim + j] * (x[(u64)r * p.dim + j] * rrms[r]);
        }
        parts[(u64)ch * p.dim + j] = s;
    }
}

extern "C" __global__ void reduce_dw_chunks(float * __restrict__ dw, const float * __restrict__ parts, ArchNormParts p) {
    const u32 j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= p.dim) return;
    float s = p.accum ? dw[j] : 0.0f;
    for (u32 ch = 0; ch < p.n_chunks; ch++) s += parts[(u64)ch * p.dim + j];
    dw[j] = s;
}

extern "C" __global__ void layernorm_fwd(float * __restrict__ out, float * __restrict__ mean_out,
                                         float * __restrict__ rstd_out, const float * __restrict__ x,
                                         const float * __restrict__ gamma, const float * __restrict__ beta,
                                         ArchNorm p) {
    __shared__ float smem[256];
    const u32 tid = threadIdx.x;
    for (u32 r = blockIdx.x; r < p.rows; r += gridDim.x) {
        const float *rx = x + (u64)r * p.dim;
        float *ro = out + (u64)r * p.dim;
        float s = 0.0f;
        for (u32 j = tid; j < p.dim; j += 256) s += rx[j];
        smem[tid] = s;
        __syncthreads();
        for (u32 st = 128; st > 0; st >>= 1) {
            if (tid < st) smem[tid] += smem[tid + st];
            __syncthreads();
        }
        const float mu = smem[0] / (float)p.dim;
        __syncthreads();
        float sq = 0.0f;
        for (u32 j = tid; j < p.dim; j += 256) {
            const float d = rx[j] - mu;
            sq += d * d;
        }
        smem[tid] = sq;
        __syncthreads();
        for (u32 st = 128; st > 0; st >>= 1) {
            if (tid < st) smem[tid] += smem[tid + st];
            __syncthreads();
        }
        const float rs = rsqrtf(smem[0] / (float)p.dim + 1e-5f);
        if (tid == 0) {
            mean_out[r] = mu;
            rstd_out[r] = rs;
        }
        for (u32 j = tid; j < p.dim; j += 256) {
            ro[j] = ((rx[j] - mu) * rs) * gamma[j] + beta[j];
        }
        __syncthreads();
    }
}

extern "C" __global__ void layernorm_bwd_dx(float * __restrict__ dx, const float * __restrict__ dy,
                                            const float * __restrict__ x, const float * __restrict__ gamma,
                                            const float * __restrict__ mean, const float * __restrict__ rstd,
                                            ArchNorm p) {
    __shared__ float smem1[256];
    __shared__ float smem2[256];
    const u32 tid = threadIdx.x;
    for (u32 r = blockIdx.x; r < p.rows; r += gridDim.x) {
        const float *rx = x + (u64)r * p.dim;
        const float *rdy = dy + (u64)r * p.dim;
        float *rdx = dx + (u64)r * p.dim;
        const float mu = mean[r], rs = rstd[r];
        float sg = 0.0f, sgxh = 0.0f;
        for (u32 j = tid; j < p.dim; j += 256) {
            const float xh = (rx[j] - mu) * rs;
            const float gg = rdy[j] * gamma[j];
            sg += gg;
            sgxh += gg * xh;
        }
        smem1[tid] = sg;
        smem2[tid] = sgxh;
        __syncthreads();
        for (u32 st = 128; st > 0; st >>= 1) {
            if (tid < st) {
                smem1[tid] += smem1[tid + st];
                smem2[tid] += smem2[tid + st];
            }
            __syncthreads();
        }
        const float mg = smem1[0] / (float)p.dim;
        const float mgxh = smem2[0] / (float)p.dim;
        for (u32 j = tid; j < p.dim; j += 256) {
            const float xh = (rx[j] - mu) * rs;
            rdx[j] = rs * (rdy[j] * gamma[j] - mg - xh * mgxh);
        }
        __syncthreads();
    }
}

extern "C" __global__ void layernorm_bwd_dg_db_parts(float * __restrict__ pg, float * __restrict__ pb,
                                                     const float * __restrict__ dy, const float * __restrict__ x,
                                                     const float * __restrict__ mean, const float * __restrict__ rstd,
                                                     ArchNormParts p) {
    const u32 j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= p.dim) return;
    for (u32 ch = blockIdx.y * blockDim.y + threadIdx.y; ch < p.n_chunks; ch += gridDim.y * blockDim.y) {
        const u32 r0 = ch * 64;
        const u32 r1 = r0 + 64 < p.rows ? r0 + 64 : p.rows;
        float sg = 0.0f, sb = 0.0f;
        for (u32 r = r0; r < r1; r++) {
            const float g = dy[(u64)r * p.dim + j];
            const float xh = (x[(u64)r * p.dim + j] - mean[r]) * rstd[r];
            sg += g * xh;
            sb += g;
        }
        pg[(u64)ch * p.dim + j] = sg;
        pb[(u64)ch * p.dim + j] = sb;
    }
}

// --- Hop Softmax & JK combine -----------------------------------------------

struct ArchHop { u32 depth; u32 dh; };

extern "C" __global__ void hop_softmax_fwd(float * __restrict__ w_out, const float * __restrict__ logits, ArchHop p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= p.dh) return;
    float mx = logits[c];
    for (u32 t = 1; t < p.depth; t++) {
        const float v = logits[t * p.dh + c];
        if (v > mx) mx = v;
    }
    float s = 0.0f;
    for (u32 t = 0; t < p.depth; t++) {
        const float e = expf(logits[t * p.dh + c] - mx);
        w_out[t * p.dh + c] = e;
        s += e;
    }
    const float inv = 1.0f / s;
    for (u32 t = 0; t < p.depth; t++) w_out[t * p.dh + c] *= inv;
}

extern "C" __global__ void hop_softmax_bwd(float * __restrict__ d_logits, const float * __restrict__ d_w,
                                           const float * __restrict__ w, ArchHop p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= p.dh) return;
    float dot = 0.0f;
    for (u32 t = 0; t < p.depth; t++) dot += d_w[t * p.dh + c] * w[t * p.dh + c];
    for (u32 t = 0; t < p.depth; t++) {
        const float wt = w[t * p.dh + c];
        d_logits[t * p.dh + c] += wt * (d_w[t * p.dh + c] - dot);
    }
}

struct ArchJk { u32 na; u32 dh; u32 depth; u32 arg; };

extern "C" __global__ void jk_combine_fwd(float * __restrict__ m_jk, const float * __restrict__ hop_atoms,
                                          const float * __restrict__ hop_w, ArchJk p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= p.dh) return;
    const u64 stride = (u64)p.na * p.dh;
    for (u32 a = blockIdx.y * blockDim.y + threadIdx.y; a < p.na; a += gridDim.y * blockDim.y) {
        float s = 0.0f;
        for (u32 t = 0; t < p.depth; t++) {
            s += hop_atoms[t * stride + (u64)a * p.dh + c] * hop_w[t * p.dh + c];
        }
        m_jk[(u64)a * p.dh + c] = s;
    }
}

extern "C" __global__ void jk_combine_bwd_dhop_parts(float * __restrict__ parts, const float * __restrict__ d_mjk,
                                                     const float * __restrict__ hop_atoms, ArchJk p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= p.dh) return;
    const u32 t = p.arg;
    const u32 n_chunks = (p.na + 63) / 64;
    const u64 stride = (u64)p.na * p.dh;
    for (u32 ch = blockIdx.y * blockDim.y + threadIdx.y; ch < n_chunks; ch += gridDim.y * blockDim.y) {
        const u32 a0 = ch * 64;
        const u32 a1 = a0 + 64 < p.na ? a0 + 64 : p.na;
        float s = 0.0f;
        for (u32 a = a0; a < a1; a++) {
            s += d_mjk[(u64)a * p.dh + c] * hop_atoms[t * stride + (u64)a * p.dh + c];
        }
        parts[(u64)ch * p.dh + c] = s;
    }
}

extern "C" __global__ void jk_atoms_bwd(float * __restrict__ ds, const float * __restrict__ d_mjk,
                                        const float * __restrict__ hop_w, const float * __restrict__ d_h0a, ArchJk p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= p.dh) return;
    const u32 t = p.arg;
    const float hw = hop_w[t * p.dh + c];
    for (u32 a = blockIdx.y * blockDim.y + threadIdx.y; a < p.na; a += gridDim.y * blockDim.y) {
        const float base = t == 0 ? d_h0a[(u64)a * p.dh + c] : 0.0f;
        ds[(u64)a * p.dh + c] = base + d_mjk[(u64)a * p.dh + c] * hw;
    }
}

// --- Learned Readouts (PNA, GatedAttn, GeM) ---------------------------------

struct ArchPna { u32 nm; u32 dh; u32 arg; };

extern "C" __global__ void pna_stats_fwd(float * __restrict__ sum_b, float * __restrict__ mean_b,
                                         float * __restrict__ max_b, float * __restrict__ sd_b,
                                         const float * __restrict__ a_out, const u32 * __restrict__ mol_start,
                                         ArchPna p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= p.dh) return;
    for (u32 m = blockIdx.y * blockDim.y + threadIdx.y; m < p.nm; m += gridDim.y * blockDim.y) {
        const u32 lo = mol_start[m], hi = mol_start[m + 1];
        const u32 n = hi - lo;
        const float cnt = (float)(n > 0 ? n : 1);
        float s = 0.0f;
        float mx = n > 0 ? a_out[(u64)lo * p.dh + c] : 0.0f;
        for (u32 i = lo; i < hi; i++) {
            const float v = a_out[(u64)i * p.dh + c];
            s += v;
            if (p.arg && v > mx) mx = v;
        }
        const float mu = s / cnt;
        sum_b[(u64)m * p.dh + c] = s;
        mean_b[(u64)m * p.dh + c] = mu;
        if (p.arg) {
            max_b[(u64)m * p.dh + c] = mx;
            float sq = 0.0f;
            for (u32 i = lo; i < hi; i++) {
                const float d = a_out[(u64)i * p.dh + c] - mu;
                sq += d * d;
            }
            const float v = sq / cnt;
            sd_b[(u64)m * p.dh + c] = sqrtf((v > 0.0f ? v : 0.0f) + 1e-5f);
        }
    }
}

extern "C" __global__ void pna_asinh_fwd(float * __restrict__ out, const float * __restrict__ sum_b, ArchPna p) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.nm) out[i] = asinhf(sum_b[i] / 40.0f);
}

extern "C" __global__ void pna_asinh_bwd(float * __restrict__ dsum, const float * __restrict__ d_asinh,
                                         const float * __restrict__ sum_b, ArchPna p) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.nm) {
        const float u = sum_b[i] / 40.0f;
        dsum[i] = d_asinh[i] / (40.0f * sqrtf(1.0f + u * u));
    }
}

extern "C" __global__ void pna_pack_fwd(float * __restrict__ feat, const float * __restrict__ mn,
                                        const float * __restrict__ sum_b, const float * __restrict__ mxn,
                                        const float * __restrict__ sdn, const float * __restrict__ lns,
                                        const u32 * __restrict__ mol_start, ArchPna p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= p.dh) return;
    const u32 mult = p.arg <= 1 ? (p.arg == 0 ? 2 : 4) : (p.arg == 2 ? 4 : 5);
    const u32 w = mult * p.dh;
    const float inv_log26 = 1.0f / logf(26.0f);
    const float inv_asinh1 = 1.0f / asinhf(1.0f);
    for (u32 m = blockIdx.y * blockDim.y + threadIdx.y; m < p.nm; m += gridDim.y * blockDim.y) {
        const u32 n = mol_start[m + 1] - mol_start[m];
        const float cnt = (float)(n > 0 ? n : 1);
        const u64 idx = (u64)m * p.dh + c;
        const u64 dst = (u64)m * w + c;
        const float mv = mn[idx];
        feat[dst] = mv;
        if (p.arg == 0) {
            feat[dst + p.dh] = sum_b[idx] / 20.0f;
        } else if (p.arg == 1) {
            feat[dst + p.dh] = sum_b[idx] / 20.0f;
            feat[dst + 2 * p.dh] = mxn[idx];
            feat[dst + 3 * p.dh] = sdn[idx];
        } else {
            feat[dst + p.dh] = mv * log1pf(cnt) * inv_log26;
            if (p.arg == 2) {
                feat[dst + 2 * p.dh] = mxn[idx];
                feat[dst + 3 * p.dh] = sdn[idx];
            } else {
                float s_val;
                if (p.arg == 3) s_val = sum_b[idx] / 20.0f;
                else if (p.arg == 4) s_val = 2.0f * asinhf(sum_b[idx] / 40.0f);
                else s_val = 0.5f * lns[idx] * (asinhf(cnt / 25.0f) * inv_asinh1);
                feat[dst + 2 * p.dh] = s_val;
                feat[dst + 3 * p.dh] = mxn[idx];
                feat[dst + 4 * p.dh] = sdn[idx];
            }
        }
    }
}

extern "C" __global__ void pna_unpack_bwd(float * __restrict__ dmn, float * __restrict__ dmxn,
                                          float * __restrict__ dsdn, float * __restrict__ dsum,
                                          float * __restrict__ dlns, const float * __restrict__ d_feat,
                                          const float * __restrict__ sum_b, const u32 * __restrict__ mol_start,
                                          ArchPna p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= p.dh) return;
    const u32 mult = p.arg <= 1 ? (p.arg == 0 ? 2 : 4) : (p.arg == 2 ? 4 : 5);
    const u32 w = mult * p.dh;
    const float inv_log26 = 1.0f / logf(26.0f);
    const float inv_asinh1 = 1.0f / asinhf(1.0f);
    for (u32 m = blockIdx.y * blockDim.y + threadIdx.y; m < p.nm; m += gridDim.y * blockDim.y) {
        const u32 n = mol_start[m + 1] - mol_start[m];
        const float cnt = (float)(n > 0 ? n : 1);
        const u64 idx = (u64)m * p.dh + c;
        const u64 src = (u64)m * w + c;
        if (p.arg == 0) {
            dmn[idx] = d_feat[src];
            dsum[idx] = d_feat[src + p.dh] / 20.0f;
        } else if (p.arg == 1) {
            dmn[idx] = d_feat[src];
            dsum[idx] = d_feat[src + p.dh] / 20.0f;
            dmxn[idx] = d_feat[src + 2 * p.dh];
            dsdn[idx] = d_feat[src + 3 * p.dh];
        } else {
            dmn[idx] = d_feat[src] + d_feat[src + p.dh] * (log1pf(cnt) * inv_log26);
            if (p.arg == 2) {
                dmxn[idx] = d_feat[src + 2 * p.dh];
                dsdn[idx] = d_feat[src + 3 * p.dh];
                dsum[idx] = 0.0f;
            } else {
                const float df_s = d_feat[src + 2 * p.dh];
                if (p.arg == 3) {
                    dsum[idx] = df_s / 20.0f;
                } else if (p.arg == 4) {
                    const float u = sum_b[idx] / 40.0f;
                    dsum[idx] = df_s / (20.0f * sqrtf(1.0f + u * u));
                } else {
                    dlns[idx] = df_s * (0.5f * asinhf(cnt / 25.0f) * inv_asinh1);
                }
                dmxn[idx] = d_feat[src + 3 * p.dh];
                dsdn[idx] = d_feat[src + 4 * p.dh];
            }
        }
    }
}

struct ArchPnaAtoms { u32 na; u32 nm; u32 dh; u32 need_pna; };

extern "C" __global__ void pna_atoms_bwd(float * __restrict__ d_ao, const float * __restrict__ a_out,
                                         const u32 * __restrict__ batch, const u32 * __restrict__ mol_start,
                                         const float * __restrict__ mean_b, const float * __restrict__ max_b,
                                         const float * __restrict__ sd_b, const float * __restrict__ d_mean,
                                         const float * __restrict__ d_sum, const float * __restrict__ d_mx,
                                         const float * __restrict__ d_sd, ArchPnaAtoms p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= p.dh) return;
    for (u32 a = blockIdx.y * blockDim.y + threadIdx.y; a < p.na; a += gridDim.y * blockDim.y) {
        const u32 m = batch[a];
        const u32 lo = mol_start[m], hi = mol_start[m + 1];
        const float cnt = (float)((hi - lo) > 0 ? (hi - lo) : 1);
        const u64 midx = (u64)m * p.dh + c;
        float g = d_mean[midx] / cnt + d_sum[midx];
        if (p.need_pna) {
            const float hv = a_out[(u64)a * p.dh + c];
            const float mx = max_b[midx];
            if (hv == mx) {
                u32 ties = 0;
                for (u32 i = lo; i < hi; i++) {
                    if (a_out[(u64)i * p.dh + c] == mx) ties++;
                }
                if (ties > 0) g += d_mx[midx] / (float)ties;
            }
            const float sd = sd_b[midx];
            g += (d_sd[midx] / (cnt * sd)) * (hv - mean_b[midx]);
        }
        d_ao[(u64)a * p.dh + c] = g;
    }
}

struct ArchGated { u32 nm; u32 na; u32 dh; };

extern "C" __global__ void gated_attn_pool_fwd(float * __restrict__ feat, float * __restrict__ alpha,
                                               float * __restrict__ smax, const float * __restrict__ scores,
                                               const float * __restrict__ val, const float * __restrict__ a_out,
                                               const float * __restrict__ sum_b, const u32 * __restrict__ mol_start,
                                               ArchGated p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= p.dh) return;
    const u32 head_dim = p.dh / 4;
    const u32 h = c / head_dim;
    const bool is_head_lead = (c == h * head_dim);
    for (u32 m = blockIdx.y * blockDim.y + threadIdx.y; m < p.nm; m += gridDim.y * blockDim.y) {
        const u32 lo = mol_start[m], hi = mol_start[m + 1];
        const u64 out_base = (u64)m * (2 * p.dh);
        feat[out_base + p.dh + c] = sum_b[(u64)m * p.dh + c] / 20.0f;
        if (lo == hi) {
            feat[out_base + c] = 0.0f;
            continue;
        }
        float mx = scores[(u64)lo * 4 + h];
        for (u32 i = lo + 1; i < hi; i++) {
            const float sv = scores[(u64)i * 4 + h];
            if (sv > mx) mx = sv;
        }
        if (is_head_lead) smax[m * 4 + h] = mx;
        float s_exp = 0.0f;
        for (u32 i = lo; i < hi; i++) {
            float diff = scores[(u64)i * 4 + h] - mx;
            if (diff < -20.0f) diff = -20.0f;
            if (diff > 20.0f) diff = 20.0f;
            s_exp += expf(diff);
        }
        const float inv_e = 1.0f / (s_exp > 1e-8f ? s_exp : 1e-8f);
        float pool = 0.0f;
        for (u32 i = lo; i < hi; i++) {
            float diff = scores[(u64)i * 4 + h] - mx;
            if (diff < -20.0f) diff = -20.0f;
            if (diff > 20.0f) diff = 20.0f;
            const float wt = expf(diff) * inv_e;
            if (is_head_lead) alpha[(u64)i * 4 + h] = wt;
            pool += wt * val[(u64)i * p.dh + c];
        }
        feat[out_base + c] = pool;
    }
}

extern "C" __global__ void gated_attn_val_bwd(float * __restrict__ d_val, const float * __restrict__ d_feat,
                                              const float * __restrict__ alpha, const u32 * __restrict__ batch,
                                              ArchGated p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= p.dh) return;
    const u32 head_dim = p.dh / 4;
    const u32 h = c / head_dim;
    for (u32 a = blockIdx.y * blockDim.y + threadIdx.y; a < p.na; a += gridDim.y * blockDim.y) {
        const u32 m = batch[a];
        d_val[(u64)a * p.dh + c] = d_feat[(u64)m * (2 * p.dh) + c] * alpha[(u64)a * 4 + h];
    }
}

extern "C" __global__ void gated_attn_scores_bwd(float * __restrict__ d_scores, const float * __restrict__ d_feat,
                                                 const float * __restrict__ alpha, const float * __restrict__ scores,
                                                 const float * __restrict__ smax, const float * __restrict__ val,
                                                 const u32 * __restrict__ mol_start, ArchGated p) {
    const u32 h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= 4) return;
    const u32 head_dim = p.dh / 4;
    for (u32 m = blockIdx.y * blockDim.y + threadIdx.y; m < p.nm; m += gridDim.y * blockDim.y) {
        const u32 lo = mol_start[m], hi = mol_start[m + 1];
        if (lo == hi) continue;
        const float *dp = d_feat + (u64)m * (2 * p.dh) + h * head_dim;
        float dot = 0.0f;
        for (u32 i = lo; i < hi; i++) {
            float d_al = 0.0f;
            const float *vr = val + (u64)i * p.dh + h * head_dim;
            for (u32 k = 0; k < head_dim; k++) d_al += dp[k] * vr[k];
            dot += alpha[(u64)i * 4 + h] * d_al;
        }
        const float mx = smax[m * 4 + h];
        for (u32 i = lo; i < hi; i++) {
            const float diff = scores[(u64)i * 4 + h] - mx;
            if (diff >= -20.0f && diff <= 20.0f) {
                float d_al = 0.0f;
                const float *vr = val + (u64)i * p.dh + h * head_dim;
                for (u32 k = 0; k < head_dim; k++) d_al += dp[k] * vr[k];
                d_scores[(u64)i * 4 + h] = alpha[(u64)i * 4 + h] * (d_al - dot);
            } else {
                d_scores[(u64)i * 4 + h] = 0.0f;
            }
        }
    }
}

struct ArchGem { u32 nm; u32 dh; u32 n_chunks; };

extern "C" __global__ void gem_pool_fwd(float * __restrict__ feat, float * __restrict__ sp,
                                        float * __restrict__ msp, float * __restrict__ gem_out,
                                        const float * __restrict__ a_out, const float * __restrict__ sum_b,
                                        const float * __restrict__ p_logit, const u32 * __restrict__ mol_start,
                                        ArchGem p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= p.dh) return;
    const float sig = 1.0f / (1.0f + expf(-p_logit[c]));
    const float pv = 1.0f + 4.0f * sig;
    const float inv_p = 1.0f / pv;
    for (u32 m = blockIdx.y * blockDim.y + threadIdx.y; m < p.nm; m += gridDim.y * blockDim.y) {
        const u32 lo = mol_start[m], hi = mol_start[m + 1];
        const float cnt = (float)((hi - lo) > 0 ? (hi - lo) : 1);
        float sum_sp = 0.0f;
        for (u32 i = lo; i < hi; i++) {
            const float hv = a_out[(u64)i * p.dh + c];
            const float sgn = hv > 0.0f ? 1.0f : (hv < 0.0f ? -1.0f : 0.0f);
            const float sv = sgn * powf(fabsf(hv) + 1e-4f, pv);
            sp[(u64)i * p.dh + c] = sv;
            sum_sp += sv;
        }
        const float msv = sum_sp / cnt;
        const float msgn = msv > 0.0f ? 1.0f : (msv < 0.0f ? -1.0f : 0.0f);
        const float gv = msgn * powf(fabsf(msv) + 1e-6f, inv_p);
        msp[(u64)m * p.dh + c] = msv;
        gem_out[(u64)m * p.dh + c] = gv;
        feat[(u64)m * (2 * p.dh) + c] = gv;
        feat[(u64)m * (2 * p.dh) + p.dh + c] = sum_b[(u64)m * p.dh + c] / 20.0f;
    }
}

extern "C" __global__ void gem_pool_bwd(float * __restrict__ d_ao, float * __restrict__ d_pl_chunks,
                                        const float * __restrict__ a_out, const float * __restrict__ d_feat,
                                        const float * __restrict__ p_logit, const float * __restrict__ sp,
                                        const float * __restrict__ msp, const float * __restrict__ gem_out,
                                        const u32 * __restrict__ mol_start, ArchGem p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= p.dh) return;
    const float sig = 1.0f / (1.0f + expf(-p_logit[c]));
    const float pv = 1.0f + 4.0f * sig;
    const float inv_p = 1.0f / pv;
    const float dp_scale = 4.0f * sig * (1.0f - sig);
    for (u32 ch = blockIdx.y * blockDim.y + threadIdx.y; ch < p.n_chunks; ch += gridDim.y * blockDim.y) {
        const u32 m0 = ch * 64;
        const u32 m1 = m0 + 64 < p.nm ? m0 + 64 : p.nm;
        float dp = 0.0f;
        for (u32 m = m0; m < m1; m++) {
            const u32 lo = mol_start[m], hi = mol_start[m + 1];
            const float cnt = (float)((hi - lo) > 0 ? (hi - lo) : 1);
            const float dgm = d_feat[(u64)m * (2 * p.dh) + c];
            const float sum_g = d_feat[(u64)m * (2 * p.dh) + p.dh + c] / 20.0f;
            const float msv = msp[(u64)m * p.dh + c];
            const float sm = fabsf(msv) + 1e-6f;
            const float gv = gem_out[(u64)m * p.dh + c];
            dp += dgm * gv * logf(sm) * (-inv_p * inv_p);
            const float d_msp = msv == 0.0f ? 0.0f : dgm * inv_p * powf(sm, inv_p - 1.0f);
            const float d_sp_scale = d_msp / cnt;
            for (u32 i = lo; i < hi; i++) {
                const float hv = a_out[(u64)i * p.dh + c];
                const float sa = fabsf(hv) + 1e-4f;
                dp += d_sp_scale * sp[(u64)i * p.dh + c] * logf(sa);
                const float d_h = hv != 0.0f ? d_sp_scale * pv * powf(sa, pv - 1.0f) : 0.0f;
                d_ao[(u64)i * p.dh + c] = sum_g + d_h;
            }
        }
        d_pl_chunks[(u64)ch * p.dh + c] = dp * dp_scale;
    }
}
