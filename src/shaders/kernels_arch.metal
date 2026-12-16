// Kernels for JK-DMPNN, VN-DMPNN, ModernDMPNN, RMSNorm, LayerNorm, and learned
// readouts (PNA, GatedAttn, GeM) in Metal. Deterministic execution (no atomics).

struct ArchAddVec { uint n; uint accum; };

kernel void add_vec(device float *dst [[buffer(0)]], device const float *a [[buffer(1)]],
                    device const float *b [[buffer(2)]], constant ArchAddVec &p [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    if (p.accum) {
        dst[i] = dst[i] + a[i];
    } else {
        dst[i] = a[i] + b[i];
    }
}

struct ArchScatterAdd { uint rows; uint w; uint n_src; };

kernel void scatter_add_idx(device float *dst [[buffer(0)]], device const float *src [[buffer(1)]],
                            device const uint *idx [[buffer(2)]], constant ArchScatterAdd &p [[buffer(3)]],
                            uint2 g [[thread_position_in_grid]]) {
    const uint c = g.x, r = g.y;
    if (r >= p.rows || c >= p.w) return;
    const uint s = idx[r];
    if (s < p.n_src) dst[(ulong)r * p.w + c] += src[(ulong)s * p.w + c];
}

struct ArchMolMean { uint n_atoms; uint w; uint n_mols; };

kernel void atom_mol_mean_add(device float *dst [[buffer(0)]], device const float *d_mol [[buffer(1)]],
                              device const uint *mol_start [[buffer(2)]], device const uint *batch [[buffer(3)]],
                              constant ArchMolMean &p [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    const uint c = g.x, a = g.y;
    if (a >= p.n_atoms || c >= p.w) return;
    const uint m = batch[a];
    if (m < p.n_mols) {
        const uint cnt = mol_start[m + 1] - mol_start[m];
        if (cnt > 0) dst[(ulong)a * p.w + c] += d_mol[(ulong)m * p.w + c] / float(cnt);
    }
}

struct ArchEdgeToMol { uint n_mols; uint w; };

kernel void edge_to_mol_sum(device float *out_mol [[buffer(0)]], device const float *in_edge [[buffer(1)]],
                            device const uint *mol_start [[buffer(2)]], device const uint *out_start [[buffer(3)]],
                            device const uint *out_list [[buffer(4)]], constant ArchEdgeToMol &p [[buffer(5)]],
                            uint2 g [[thread_position_in_grid]]) {
    const uint c = g.x, m = g.y;
    if (m >= p.n_mols || c >= p.w) return;
    float acc = 0.0f;
    const uint a0 = mol_start[m], a1 = mol_start[m + 1];
    for (uint a = a0; a < a1; a++) {
        const uint e0 = out_start[a], e1 = out_start[a + 1];
        for (uint k = e0; k < e1; k++) acc += in_edge[(ulong)out_list[k] * p.w + c];
    }
    out_mol[(ulong)m * p.w + c] = acc;
}

struct ArchConcatMp { uint rows; uint dv; uint dh; uint has_b; uint has_c; uint n_mols; };

kernel void concat_mp_out(device float *out [[buffer(0)]], device const float *V [[buffer(1)]],
                          device const float *A [[buffer(2)]], device const float *B [[buffer(3)]],
                          device const float *C [[buffer(4)]], device const uint *batch [[buffer(5)]],
                          constant ArchConcatMp &p [[buffer(6)]], uint2 g [[thread_position_in_grid]]) {
    const uint c = g.x, r = g.y;
    const uint w = p.dv + p.dh * (1 + p.has_b + p.has_c);
    if (r >= p.rows || c >= w) return;
    float v = 0.0f;
    if (c < p.dv) {
        v = V[(ulong)r * p.dv + c];
    } else if (c < p.dv + p.dh) {
        v = A[(ulong)r * p.dh + (c - p.dv)];
    } else if (p.has_b && c < p.dv + 2 * p.dh) {
        v = B[(ulong)r * p.dh + (c - p.dv - p.dh)];
    } else {
        const uint col = c - p.dv - (1 + p.has_b) * p.dh;
        const uint m = batch[r];
        v = m < p.n_mols ? C[(ulong)m * p.dh + col] : 0.0f;
    }
    out[(ulong)r * w + c] = v;
}

kernel void split_mp_out(device float *dA [[buffer(0)]], device float *dB [[buffer(1)]],
                         device float *dGa [[buffer(2)]], device const float *dcm [[buffer(3)]],
                         constant ArchConcatMp &p [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    const uint c = g.x, r = g.y;
    if (r >= p.rows || c >= p.dh) return;
    const uint w = p.dv + p.dh * (1 + p.has_b + p.has_c);
    const ulong base = (ulong)r * w + p.dv;
    dA[(ulong)r * p.dh + c] = dcm[base + c];
    if (p.has_b) dB[(ulong)r * p.dh + c] = dcm[base + p.dh + c];
    if (p.has_c) dGa[(ulong)r * p.dh + c] = dcm[base + (1 + p.has_b) * p.dh + c];
}

// --- RMSNorm & LayerNorm ----------------------------------------------------

struct ArchNorm { uint rows; uint dim; };

kernel void rmsnorm_fwd(device float *out [[buffer(0)]], device float *rrms_out [[buffer(1)]],
                        device const float *x [[buffer(2)]], device const float *w [[buffer(3)]],
                        constant ArchNorm &p [[buffer(4)]],
                        uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint ngrp [[threadgroups_per_grid]]) {
    threadgroup float smem[256];
    for (uint r = bid; r < p.rows; r += ngrp) {
        device const float *rx = x + (ulong)r * p.dim;
        device float *ro = out + (ulong)r * p.dim;
        float sq = 0.0f;
        for (uint j = tid; j < p.dim; j += 256) {
            const float v = rx[j];
            sq += v * v;
        }
        smem[tid] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128; s > 0; s >>= 1) {
            if (tid < s) smem[tid] += smem[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float rr = rsqrt(smem[0] / float(p.dim) + 1e-6f);
        if (tid == 0) rrms_out[r] = rr;
        for (uint j = tid; j < p.dim; j += 256) ro[j] = rx[j] * rr * w[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void rmsnorm_bwd_dx(device float *dx [[buffer(0)]], device const float *dy [[buffer(1)]],
                           device const float *x [[buffer(2)]], device const float *w [[buffer(3)]],
                           device const float *rrms [[buffer(4)]], constant ArchNorm &p [[buffer(5)]],
                           uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint ngrp [[threadgroups_per_grid]]) {
    threadgroup float smem[256];
    for (uint r = bid; r < p.rows; r += ngrp) {
        device const float *rx = x + (ulong)r * p.dim;
        device const float *rdy = dy + (ulong)r * p.dim;
        device float *rdx = dx + (ulong)r * p.dim;
        const float rr = rrms[r];
        float dot = 0.0f;
        for (uint j = tid; j < p.dim; j += 256) dot += rdy[j] * w[j] * (rx[j] * rr);
        smem[tid] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128; s > 0; s >>= 1) {
            if (tid < s) smem[tid] += smem[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float c = smem[0] / float(p.dim);
        for (uint j = tid; j < p.dim; j += 256) {
            const float xh = rx[j] * rr;
            rdx[j] = rr * (rdy[j] * w[j] - xh * c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct ArchNormParts { uint rows; uint dim; uint n_chunks; uint accum; };

kernel void rmsnorm_bwd_dw_parts(device float *parts [[buffer(0)]], device const float *dy [[buffer(1)]],
                                 device const float *x [[buffer(2)]], device const float *rrms [[buffer(3)]],
                                 constant ArchNormParts &p [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    const uint j = g.x, ch = g.y;
    if (j >= p.dim || ch >= p.n_chunks) return;
    const uint r0 = ch * 64, r1 = min(r0 + 64, p.rows);
    float s = 0.0f;
    for (uint r = r0; r < r1; r++) s += dy[(ulong)r * p.dim + j] * (x[(ulong)r * p.dim + j] * rrms[r]);
    parts[(ulong)ch * p.dim + j] = s;
}

kernel void reduce_dw_chunks(device float *dw [[buffer(0)]], device const float *parts [[buffer(1)]],
                             constant ArchNormParts &p [[buffer(2)]], uint j [[thread_position_in_grid]]) {
    if (j >= p.dim) return;
    float s = p.accum ? dw[j] : 0.0f;
    for (uint ch = 0; ch < p.n_chunks; ch++) s += parts[(ulong)ch * p.dim + j];
    dw[j] = s;
}

kernel void layernorm_fwd(device float *out [[buffer(0)]], device float *mean_out [[buffer(1)]],
                          device float *rstd_out [[buffer(2)]], device const float *x [[buffer(3)]],
                          device const float *gamma [[buffer(4)]], device const float *beta [[buffer(5)]],
                          constant ArchNorm &p [[buffer(6)]],
                          uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint ngrp [[threadgroups_per_grid]]) {
    threadgroup float smem[256];
    for (uint r = bid; r < p.rows; r += ngrp) {
        device const float *rx = x + (ulong)r * p.dim;
        device float *ro = out + (ulong)r * p.dim;
        float s = 0.0f;
        for (uint j = tid; j < p.dim; j += 256) s += rx[j];
        smem[tid] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = 128; st > 0; st >>= 1) {
            if (tid < st) smem[tid] += smem[tid + st];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float mu = smem[0] / float(p.dim);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sq = 0.0f;
        for (uint j = tid; j < p.dim; j += 256) {
            const float d = rx[j] - mu;
            sq += d * d;
        }
        smem[tid] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = 128; st > 0; st >>= 1) {
            if (tid < st) smem[tid] += smem[tid + st];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float rs = rsqrt(smem[0] / float(p.dim) + 1e-5f);
        if (tid == 0) {
            mean_out[r] = mu;
            rstd_out[r] = rs;
        }
        for (uint j = tid; j < p.dim; j += 256) ro[j] = ((rx[j] - mu) * rs) * gamma[j] + beta[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void layernorm_bwd_dx(device float *dx [[buffer(0)]], device const float *dy [[buffer(1)]],
                             device const float *x [[buffer(2)]], device const float *gamma [[buffer(3)]],
                             device const float *mean [[buffer(4)]], device const float *rstd [[buffer(5)]],
                             constant ArchNorm &p [[buffer(6)]],
                             uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                             uint ngrp [[threadgroups_per_grid]]) {
    threadgroup float smem1[256];
    threadgroup float smem2[256];
    for (uint r = bid; r < p.rows; r += ngrp) {
        device const float *rx = x + (ulong)r * p.dim;
        device const float *rdy = dy + (ulong)r * p.dim;
        device float *rdx = dx + (ulong)r * p.dim;
        const float mu = mean[r], rs = rstd[r];
        float sg = 0.0f, sgxh = 0.0f;
        for (uint j = tid; j < p.dim; j += 256) {
            const float xh = (rx[j] - mu) * rs;
            const float gg = rdy[j] * gamma[j];
            sg += gg;
            sgxh += gg * xh;
        }
        smem1[tid] = sg;
        smem2[tid] = sgxh;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = 128; st > 0; st >>= 1) {
            if (tid < st) {
                smem1[tid] += smem1[tid + st];
                smem2[tid] += smem2[tid + st];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float mg = smem1[0] / float(p.dim);
        const float mgxh = smem2[0] / float(p.dim);
        for (uint j = tid; j < p.dim; j += 256) {
            const float xh = (rx[j] - mu) * rs;
            rdx[j] = rs * (rdy[j] * gamma[j] - mg - xh * mgxh);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void layernorm_bwd_dg_db_parts(device float *pg [[buffer(0)]], device float *pb [[buffer(1)]],
                                      device const float *dy [[buffer(2)]], device const float *x [[buffer(3)]],
                                      device const float *mean [[buffer(4)]], device const float *rstd [[buffer(5)]],
                                      constant ArchNormParts &p [[buffer(6)]], uint2 g [[thread_position_in_grid]]) {
    const uint j = g.x, ch = g.y;
    if (j >= p.dim || ch >= p.n_chunks) return;
    const uint r0 = ch * 64, r1 = min(r0 + 64, p.rows);
    float sg = 0.0f, sb = 0.0f;
    for (uint r = r0; r < r1; r++) {
        const float gv = dy[(ulong)r * p.dim + j];
        const float xh = (x[(ulong)r * p.dim + j] - mean[r]) * rstd[r];
        sg += gv * xh;
        sb += gv;
    }
    pg[(ulong)ch * p.dim + j] = sg;
    pb[(ulong)ch * p.dim + j] = sb;
}

// --- Hop Softmax & JK combine -----------------------------------------------

struct ArchHop { uint depth; uint dh; };

kernel void hop_softmax_fwd(device float *w_out [[buffer(0)]], device const float *logits [[buffer(1)]],
                            constant ArchHop &p [[buffer(2)]], uint c [[thread_position_in_grid]]) {
    if (c >= p.dh) return;
    float mx = logits[c];
    for (uint t = 1; t < p.depth; t++) mx = max(mx, logits[t * p.dh + c]);
    float s = 0.0f;
    for (uint t = 0; t < p.depth; t++) {
        const float e = exp(logits[t * p.dh + c] - mx);
        w_out[t * p.dh + c] = e;
        s += e;
    }
    const float inv = 1.0f / s;
    for (uint t = 0; t < p.depth; t++) w_out[t * p.dh + c] *= inv;
}

kernel void hop_softmax_bwd(device float *d_logits [[buffer(0)]], device const float *d_w [[buffer(1)]],
                            device const float *w [[buffer(2)]], constant ArchHop &p [[buffer(3)]],
                            uint c [[thread_position_in_grid]]) {
    if (c >= p.dh) return;
    float dot = 0.0f;
    for (uint t = 0; t < p.depth; t++) dot += d_w[t * p.dh + c] * w[t * p.dh + c];
    for (uint t = 0; t < p.depth; t++) {
        const float wt = w[t * p.dh + c];
        d_logits[t * p.dh + c] += wt * (d_w[t * p.dh + c] - dot);
    }
}

struct ArchJk { uint na; uint dh; uint depth; uint arg; };

kernel void jk_combine_fwd(device float *m_jk [[buffer(0)]], device const float *hop_atoms [[buffer(1)]],
                           device const float *hop_w [[buffer(2)]], constant ArchJk &p [[buffer(3)]],
                           uint2 g [[thread_position_in_grid]]) {
    const uint c = g.x, a = g.y;
    if (a >= p.na || c >= p.dh) return;
    const ulong stride = (ulong)p.na * p.dh;
    float s = 0.0f;
    for (uint t = 0; t < p.depth; t++) s += hop_atoms[t * stride + (ulong)a * p.dh + c] * hop_w[t * p.dh + c];
    m_jk[(ulong)a * p.dh + c] = s;
}

kernel void jk_combine_bwd_dhop_parts(device float *parts [[buffer(0)]], device const float *d_mjk [[buffer(1)]],
                                      device const float *hop_atoms [[buffer(2)]], constant ArchJk &p [[buffer(3)]],
                                      uint2 g [[thread_position_in_grid]]) {
    const uint c = g.x, ch = g.y;
    const uint n_chunks = (p.na + 63) / 64;
    if (c >= p.dh || ch >= n_chunks) return;
    const uint t = p.arg;
    const ulong stride = (ulong)p.na * p.dh;
    const uint a0 = ch * 64, a1 = min(a0 + 64, p.na);
    float s = 0.0f;
    for (uint a = a0; a < a1; a++) s += d_mjk[(ulong)a * p.dh + c] * hop_atoms[t * stride + (ulong)a * p.dh + c];
    parts[(ulong)ch * p.dh + c] = s;
}

kernel void jk_atoms_bwd(device float *ds [[buffer(0)]], device const float *d_mjk [[buffer(1)]],
                         device const float *hop_w [[buffer(2)]], device const float *d_h0a [[buffer(3)]],
                         constant ArchJk &p [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    const uint c = g.x, a = g.y;
    if (a >= p.na || c >= p.dh) return;
    const uint t = p.arg;
    const float base = t == 0 ? d_h0a[(ulong)a * p.dh + c] : 0.0f;
    ds[(ulong)a * p.dh + c] = base + d_mjk[(ulong)a * p.dh + c] * hop_w[t * p.dh + c];
}

// --- Learned Readouts (PNA, GatedAttn, GeM) ---------------------------------

struct ArchPna { uint nm; uint dh; uint arg; };

kernel void pna_stats_fwd(device float *sum_b [[buffer(0)]], device float *mean_b [[buffer(1)]],
                          device float *max_b [[buffer(2)]], device float *sd_b [[buffer(3)]],
                          device const float *a_out [[buffer(4)]], device const uint *mol_start [[buffer(5)]],
                          constant ArchPna &p [[buffer(6)]], uint2 g [[thread_position_in_grid]]) {
    const uint c = g.x, m = g.y;
    if (m >= p.nm || c >= p.dh) return;
    const uint lo = mol_start[m], hi = mol_start[m + 1];
    const uint n = hi - lo;
    const float cnt = float(n > 0 ? n : 1);
    float s = 0.0f;
    float mx = n > 0 ? a_out[(ulong)lo * p.dh + c] : 0.0f;
    for (uint i = lo; i < hi; i++) {
        const float v = a_out[(ulong)i * p.dh + c];
        s += v;
        if (p.arg && v > mx) mx = v;
    }
    const float mu = s / cnt;
    sum_b[(ulong)m * p.dh + c] = s;
    mean_b[(ulong)m * p.dh + c] = mu;
    if (p.arg) {
        max_b[(ulong)m * p.dh + c] = mx;
        float sq = 0.0f;
        for (uint i = lo; i < hi; i++) {
            const float d = a_out[(ulong)i * p.dh + c] - mu;
            sq += d * d;
        }
        sd_b[(ulong)m * p.dh + c] = sqrt(max(sq / cnt, 0.0f) + 1e-5f);
    }
}

kernel void pna_asinh_fwd(device float *out [[buffer(0)]], device const float *sum_b [[buffer(1)]],
                          constant ArchPna &p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < p.nm) out[i] = asinh(sum_b[i] / 40.0f);
}

kernel void pna_asinh_bwd(device float *dsum [[buffer(0)]], device const float *d_asinh [[buffer(1)]],
                          device const float *sum_b [[buffer(2)]], constant ArchPna &p [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    if (i < p.nm) {
        const float u = sum_b[i] / 40.0f;
        dsum[i] = d_asinh[i] / (40.0f * sqrt(1.0f + u * u));
    }
}

kernel void pna_pack_fwd(device float *feat [[buffer(0)]], device const float *mn [[buffer(1)]],
                         device const float *sum_b [[buffer(2)]], device const float *mxn [[buffer(3)]],
                         device const float *sdn [[buffer(4)]], device const float *lns [[buffer(5)]],
                         device const uint *mol_start [[buffer(6)]], constant ArchPna &p [[buffer(7)]],
                         uint2 g [[thread_position_in_grid]]) {
    const uint c = g.x, m = g.y;
    if (m >= p.nm || c >= p.dh) return;
    const uint mult = p.arg <= 1 ? (p.arg == 0 ? 2 : 4) : (p.arg == 2 ? 4 : 5);
    const uint w = mult * p.dh;
    const float inv_log26 = 1.0f / log(26.0f);
    const float inv_asinh1 = 1.0f / asinh(1.0f);
    const uint n = mol_start[m + 1] - mol_start[m];
    const float cnt = float(n > 0 ? n : 1);
    const ulong idx = (ulong)m * p.dh + c;
    const ulong dst = (ulong)m * w + c;
    const float mv = mn[idx];
    feat[dst] = mv;
    if (p.arg == 0) {
        feat[dst + p.dh] = sum_b[idx] / 20.0f;
    } else if (p.arg == 1) {
        feat[dst + p.dh] = sum_b[idx] / 20.0f;
        feat[dst + 2 * p.dh] = mxn[idx];
        feat[dst + 3 * p.dh] = sdn[idx];
    } else {
        feat[dst + p.dh] = mv * log(1.0f + cnt) * inv_log26;
        if (p.arg == 2) {
            feat[dst + 2 * p.dh] = mxn[idx];
            feat[dst + 3 * p.dh] = sdn[idx];
        } else {
            float s_val;
            if (p.arg == 3) s_val = sum_b[idx] / 20.0f;
            else if (p.arg == 4) s_val = 2.0f * asinh(sum_b[idx] / 40.0f);
            else s_val = 0.5f * lns[idx] * (asinh(cnt / 25.0f) * inv_asinh1);
            feat[dst + 2 * p.dh] = s_val;
            feat[dst + 3 * p.dh] = mxn[idx];
            feat[dst + 4 * p.dh] = sdn[idx];
        }
    }
}

kernel void pna_unpack_bwd(device float *dmn [[buffer(0)]], device float *dmxn [[buffer(1)]],
                           device float *dsdn [[buffer(2)]], device float *dsum [[buffer(3)]],
                           device float *dlns [[buffer(4)]], device const float *d_feat [[buffer(5)]],
                           device const float *sum_b [[buffer(6)]], device const uint *mol_start [[buffer(7)]],
                           constant ArchPna &p [[buffer(8)]], uint2 g [[thread_position_in_grid]]) {
    const uint c = g.x, m = g.y;
    if (m >= p.nm || c >= p.dh) return;
    const uint mult = p.arg <= 1 ? (p.arg == 0 ? 2 : 4) : (p.arg == 2 ? 4 : 5);
    const uint w = mult * p.dh;
    const float inv_log26 = 1.0f / log(26.0f);
    const float inv_asinh1 = 1.0f / asinh(1.0f);
    const uint n = mol_start[m + 1] - mol_start[m];
    const float cnt = float(n > 0 ? n : 1);
    const ulong idx = (ulong)m * p.dh + c;
    const ulong src = (ulong)m * w + c;
    if (p.arg == 0) {
        dmn[idx] = d_feat[src];
        dsum[idx] = d_feat[src + p.dh] / 20.0f;
    } else if (p.arg == 1) {
        dmn[idx] = d_feat[src];
        dsum[idx] = d_feat[src + p.dh] / 20.0f;
        dmxn[idx] = d_feat[src + 2 * p.dh];
        dsdn[idx] = d_feat[src + 3 * p.dh];
    } else {
        dmn[idx] = d_feat[src] + d_feat[src + p.dh] * (log(1.0f + cnt) * inv_log26);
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
                dsum[idx] = df_s / (20.0f * sqrt(1.0f + u * u));
            } else {
                dlns[idx] = df_s * (0.5f * asinh(cnt / 25.0f) * inv_asinh1);
            }
            dmxn[idx] = d_feat[src + 3 * p.dh];
            dsdn[idx] = d_feat[src + 4 * p.dh];
        }
    }
}

struct ArchPnaAtoms { uint na; uint nm; uint dh; uint need_pna; };

kernel void pna_atoms_bwd(device float *d_ao [[buffer(0)]], device const float *a_out [[buffer(1)]],
                          device const uint *batch [[buffer(2)]], device const uint *mol_start [[buffer(3)]],
                          device const float *mean_b [[buffer(4)]], device const float *max_b [[buffer(5)]],
                          device const float *sd_b [[buffer(6)]], device const float *d_mean [[buffer(7)]],
                          device const float *d_sum [[buffer(8)]], device const float *d_mx [[buffer(9)]],
                          device const float *d_sd [[buffer(10)]], constant ArchPnaAtoms &p [[buffer(11)]],
                          uint2 g [[thread_position_in_grid]]) {
    const uint c = g.x, a = g.y;
    if (a >= p.na || c >= p.dh) return;
    const uint m = batch[a];
    const uint lo = mol_start[m], hi = mol_start[m + 1];
    const float cnt = float((hi - lo) > 0 ? (hi - lo) : 1);
    const ulong midx = (ulong)m * p.dh + c;
    float gv = d_mean[midx] / cnt + d_sum[midx];
    if (p.need_pna) {
        const float hv = a_out[(ulong)a * p.dh + c];
        const float mx = max_b[midx];
        if (hv == mx) {
            uint ties = 0;
            for (uint i = lo; i < hi; i++) if (a_out[(ulong)i * p.dh + c] == mx) ties++;
            if (ties > 0) gv += d_mx[midx] / float(ties);
        }
        const float sd = sd_b[midx];
        gv += (d_sd[midx] / (cnt * sd)) * (hv - mean_b[midx]);
    }
    d_ao[(ulong)a * p.dh + c] = gv;
}

struct ArchGated { uint nm; uint na; uint dh; };

kernel void gated_attn_pool_fwd(device float *feat [[buffer(0)]], device float *alpha [[buffer(1)]],
                                device float *smax [[buffer(2)]], device const float *scores [[buffer(3)]],
                                device const float *val [[buffer(4)]], device const float *a_out [[buffer(5)]],
                                device const float *sum_b [[buffer(6)]], device const uint *mol_start [[buffer(7)]],
                                constant ArchGated &p [[buffer(8)]], uint2 g [[thread_position_in_grid]]) {
    const uint c = g.x, m = g.y;
    if (m >= p.nm || c >= p.dh) return;
    const uint head_dim = p.dh / 4;
    const uint h = c / head_dim;
    const bool is_head_lead = (c == h * head_dim);
    const uint lo = mol_start[m], hi = mol_start[m + 1];
    const ulong out_base = (ulong)m * (2 * p.dh);
    feat[out_base + p.dh + c] = sum_b[(ulong)m * p.dh + c] / 20.0f;
    if (lo == hi) {
        feat[out_base + c] = 0.0f;
        return;
    }
    float mx = scores[(ulong)lo * 4 + h];
    for (uint i = lo + 1; i < hi; i++) mx = max(mx, scores[(ulong)i * 4 + h]);
    if (is_head_lead) smax[m * 4 + h] = mx;
    float s_exp = 0.0f;
    for (uint i = lo; i < hi; i++) {
        s_exp += exp(clamp(scores[(ulong)i * 4 + h] - mx, -20.0f, 20.0f));
    }
    const float inv_e = 1.0f / max(s_exp, 1e-8f);
    float pool = 0.0f;
    for (uint i = lo; i < hi; i++) {
        const float wt = exp(clamp(scores[(ulong)i * 4 + h] - mx, -20.0f, 20.0f)) * inv_e;
        if (is_head_lead) alpha[(ulong)i * 4 + h] = wt;
        pool += wt * val[(ulong)i * p.dh + c];
    }
    feat[out_base + c] = pool;
}

kernel void gated_attn_val_bwd(device float *d_val [[buffer(0)]], device const float *d_feat [[buffer(1)]],
                               device const float *alpha [[buffer(2)]], device const uint *batch [[buffer(3)]],
                               constant ArchGated &p [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    const uint c = g.x, a = g.y;
    if (a >= p.na || c >= p.dh) return;
    const uint head_dim = p.dh / 4;
    const uint h = c / head_dim;
    const uint m = batch[a];
    d_val[(ulong)a * p.dh + c] = d_feat[(ulong)m * (2 * p.dh) + c] * alpha[(ulong)a * 4 + h];
}

kernel void gated_attn_scores_bwd(device float *d_scores [[buffer(0)]], device const float *d_feat [[buffer(1)]],
                                  device const float *alpha [[buffer(2)]], device const float *scores [[buffer(3)]],
                                  device const float *smax [[buffer(4)]], device const float *val [[buffer(5)]],
                                  device const uint *mol_start [[buffer(6)]], constant ArchGated &p [[buffer(7)]],
                                  uint2 g [[thread_position_in_grid]]) {
    const uint h = g.x, m = g.y;
    if (m >= p.nm || h >= 4) return;
    const uint head_dim = p.dh / 4;
    const uint lo = mol_start[m], hi = mol_start[m + 1];
    if (lo == hi) return;
    device const float *dp = d_feat + (ulong)m * (2 * p.dh) + h * head_dim;
    float dot = 0.0f;
    for (uint i = lo; i < hi; i++) {
        float d_al = 0.0f;
        device const float *vr = val + (ulong)i * p.dh + h * head_dim;
        for (uint k = 0; k < head_dim; k++) d_al += dp[k] * vr[k];
        dot += alpha[(ulong)i * 4 + h] * d_al;
    }
    const float mx = smax[m * 4 + h];
    for (uint i = lo; i < hi; i++) {
        const float diff = scores[(ulong)i * 4 + h] - mx;
        if (diff >= -20.0f && diff <= 20.0f) {
            float d_al = 0.0f;
            device const float *vr = val + (ulong)i * p.dh + h * head_dim;
            for (uint k = 0; k < head_dim; k++) d_al += dp[k] * vr[k];
            d_scores[(ulong)i * 4 + h] = alpha[(ulong)i * 4 + h] * (d_al - dot);
        } else {
            d_scores[(ulong)i * 4 + h] = 0.0f;
        }
    }
}

struct ArchGem { uint nm; uint dh; uint n_chunks; };

kernel void gem_pool_fwd(device float *feat [[buffer(0)]], device float *sp [[buffer(1)]],
                         device float *msp [[buffer(2)]], device float *gem_out [[buffer(3)]],
                         device const float *a_out [[buffer(4)]], device const float *sum_b [[buffer(5)]],
                         device const float *p_logit [[buffer(6)]], device const uint *mol_start [[buffer(7)]],
                         constant ArchGem &p [[buffer(8)]], uint2 g [[thread_position_in_grid]]) {
    const uint c = g.x, m = g.y;
    if (m >= p.nm || c >= p.dh) return;
    const float sig = 1.0f / (1.0f + exp(-p_logit[c]));
    const float pv = 1.0f + 4.0f * sig;
    const float inv_p = 1.0f / pv;
    const uint lo = mol_start[m], hi = mol_start[m + 1];
    const float cnt = float((hi - lo) > 0 ? (hi - lo) : 1);
    float sum_sp = 0.0f;
    for (uint i = lo; i < hi; i++) {
        const float hv = a_out[(ulong)i * p.dh + c];
        const float sgn = hv > 0.0f ? 1.0f : (hv < 0.0f ? -1.0f : 0.0f);
        const float sv = sgn * pow(fabs(hv) + 1e-4f, pv);
        sp[(ulong)i * p.dh + c] = sv;
        sum_sp += sv;
    }
    const float msv = sum_sp / cnt;
    const float msgn = msv > 0.0f ? 1.0f : (msv < 0.0f ? -1.0f : 0.0f);
    const float gv = msgn * pow(fabs(msv) + 1e-6f, inv_p);
    msp[(ulong)m * p.dh + c] = msv;
    gem_out[(ulong)m * p.dh + c] = gv;
    feat[(ulong)m * (2 * p.dh) + c] = gv;
    feat[(ulong)m * (2 * p.dh) + p.dh + c] = sum_b[(ulong)m * p.dh + c] / 20.0f;
}

kernel void gem_pool_bwd(device float *d_ao [[buffer(0)]], device float *d_pl_chunks [[buffer(1)]],
                         device const float *a_out [[buffer(2)]], device const float *d_feat [[buffer(3)]],
                         device const float *p_logit [[buffer(4)]], device const float *sp [[buffer(5)]],
                         device const float *msp [[buffer(6)]], device const float *gem_out [[buffer(7)]],
                         device const uint *mol_start [[buffer(8)]], constant ArchGem &p [[buffer(9)]],
                         uint2 g [[thread_position_in_grid]]) {
    const uint c = g.x, ch = g.y;
    if (c >= p.dh || ch >= p.n_chunks) return;
    const float sig = 1.0f / (1.0f + exp(-p_logit[c]));
    const float pv = 1.0f + 4.0f * sig;
    const float inv_p = 1.0f / pv;
    const float dp_scale = 4.0f * sig * (1.0f - sig);
    const uint m0 = ch * 64, m1 = min(m0 + 64, p.nm);
    float dp = 0.0f;
    for (uint m = m0; m < m1; m++) {
        const uint lo = mol_start[m], hi = mol_start[m + 1];
        const float cnt = float((hi - lo) > 0 ? (hi - lo) : 1);
        const float dgm = d_feat[(ulong)m * (2 * p.dh) + c];
        const float sum_g = d_feat[(ulong)m * (2 * p.dh) + p.dh + c] / 20.0f;
        const float msv = msp[(ulong)m * p.dh + c];
        const float sm = fabs(msv) + 1e-6f;
        const float gv = gem_out[(ulong)m * p.dh + c];
        dp += dgm * gv * log(sm) * (-inv_p * inv_p);
        const float d_msp = msv == 0.0f ? 0.0f : dgm * inv_p * pow(sm, inv_p - 1.0f);
        const float d_sp_scale = d_msp / cnt;
        for (uint i = lo; i < hi; i++) {
            const float hv = a_out[(ulong)i * p.dh + c];
            const float sa = fabs(hv) + 1e-4f;
            dp += d_sp_scale * sp[(ulong)i * p.dh + c] * log(sa);
            const float d_h = hv != 0.0f ? d_sp_scale * pv * pow(sa, pv - 1.0f) : 0.0f;
            d_ao[(ulong)i * p.dh + c] = sum_g + d_h;
        }
    }
    d_pl_chunks[(ulong)ch * p.dh + c] = dp * dp_scale;
}
