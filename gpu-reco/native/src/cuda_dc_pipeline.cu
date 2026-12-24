#include "cuda_clas12_reco.cuh"
#include <cmath>

namespace clas12gpu {

// =========================================================================
// Kernel 1: Shared-memory DC segment clustering + 6-SL/5-SL MLTD combo builder
// 1 block per (event, sector), 6 * n_events blocks total
// =========================================================================
__global__ void k_dc_segments_and_combos(
    RawEventBatch raw, CalibDev cal,
    DCSegment* __restrict__ segs_out,
    int32_t* __restrict__ nseg_out,
    float* __restrict__ combo_feats,
    DCComboMeta* __restrict__ combo_meta,
    int32_t* __restrict__ sec_combos,
    int32_t* __restrict__ sec_ncombos,
    int32_t* __restrict__ ncombos_global,
    int max_combos)
{
    int blk = blockIdx.x;
    int ev  = blk / 6;
    int sec = blk % 6; // 0..5
    if (ev >= raw.n_events) return;

    __shared__ int16_t sm_tdc[36][112];
    int tid = threadIdx.x;
    for (int i = tid; i < 36 * 112; i += blockDim.x) {
        sm_tdc[i / 112][i % 112] = 32000;
    }
    __syncthreads();

    int h0 = raw.dc_tdc.offsets[ev];
    int h1 = raw.dc_tdc.offsets[ev + 1];
    for (int i = h0 + tid; i < h1; i += blockDim.x) {
        int s = raw.dc_tdc.sector[i] - 1;
        int l = raw.dc_tdc.layer[i] - 1;
        int w = raw.dc_tdc.component[i] - 1;
        int t = raw.dc_tdc.tdc[i];
        int ord = raw.dc_tdc.order[i];
        // Accept normal MC hits (order == 2 or 0) with valid TDC
        if (s == sec && l >= 0 && l < 36 && w >= 0 && w < 112 && t > -200 && t < 2500 && ord < 30) {
            if (t < sm_tdc[l][w]) sm_tdc[l][w] = (int16_t)t;
        }
    }
    __syncthreads();

    // 6 threads (tid = 0..5) each cluster one superlayer in parallel!
    if (tid < 6) {
        int sl = tid;
        int base_seg = (ev * 6 + sec) * 6 * MAX_SEG_PER_SL + sl * MAX_SEG_PER_SL;
        int nseg = 0;

        uint8_t col_mask[112];
        for (int w = 0; w < 112; ++w) {
            uint8_t m = 0;
            for (int ly = 0; ly < 6; ++ly) {
                if (sm_tdc[sl * 6 + ly][w] < 30000) m |= (1u << ly);
            }
            col_mask[w] = m;
        }

        int w = 0;
        while (w < 112 && nseg < MAX_SEG_PER_SL) {
            while (w < 112 && col_mask[w] == 0) ++w;
            if (w >= 112) break;
            int w_start = w;
            int last_hit_w = w;
            int gap = 0;
            while (w < 112) {
                if (col_mask[w] != 0) {
                    last_hit_w = w;
                    gap = 0;
                    ++w;
                } else {
                    ++gap;
                    if (gap > 2) break;
                    ++w;
                }
            }
            // FIX v2.0: exact exclusive end = last_hit_w + 1 (never drop last wire!)
            int w_end = last_hit_w + 1;
            // If overly wide merged cluster (> 7 wires), split cleanly into overlapping windows (prevents 2-track merging!)
            if (w_end - w_start > 7) {
                w_end = w_start + 7;
                w = w_start + 5;
            }

            // Build segment: fit local linear wire trajectory w(ly) from clean layers first, then pick closest hit!
            float l_sum_l = 0.f, l_sum_w = 0.f, l_sum_ll = 0.f, l_sum_lw = 0.f;
            int n_clean = 0;
            for (int ly = 0; ly < 6; ++ly) {
                int cnt_ly = 0, only_w = -1;
                for (int cw = w_start; cw < w_end; ++cw) {
                    if (sm_tdc[sl * 6 + ly][cw] < 30000) { ++cnt_ly; only_w = cw; }
                }
                if (cnt_ly == 1) {
                    float fl = (float)ly, fw = (float)only_w;
                    l_sum_l += fl; l_sum_w += fw; l_sum_ll += fl * fl; l_sum_lw += fl * fw;
                    ++n_clean;
                }
            }
            float w_a = 0.5f * (float)(w_start + w_end - 1), w_b = 0.f;
            if (n_clean >= 2) {
                float d = (float)n_clean * l_sum_ll - l_sum_l * l_sum_l;
                if (fabsf(d) > 1e-4f) {
                    w_b = ((float)n_clean * l_sum_lw - l_sum_l * l_sum_w) / d;
                    w_a = (l_sum_w - w_b * l_sum_l) / (float)n_clean;
                } else {
                    w_a = l_sum_w / (float)n_clean;
                }
            } else if (n_clean == 1) {
                w_a = l_sum_w;
            }
            DCSegment seg{};
            float sum_w = 0.f, sum_w_all = 0.f, sum_z = 0.f, sum_x = 0.f, sum_y = 0.f, sum_zz = 0.f, sum_zx = 0.f;
            int nh = 0, nh_all = 0;
            for (int ly = 0; ly < 6; ++ly) {
                float w_pred = w_a + w_b * (float)ly;
                int best_w = -1;
                float best_sc = 1e9f;
                int16_t best_t = 30000;
                for (int cw = w_start; cw < w_end; ++cw) {
                    int16_t t = sm_tdc[sl * 6 + ly][cw];
                    if (t >= 30000) continue;
                    // Strongly prefer wire closest to local line (1 wire offset >> 100 ns TDC tie-break!)
                    float sc = fabsf((float)cw - w_pred) + 0.0005f * fmaxf(0.f, (float)t);
                    if (sc < best_sc) { best_sc = sc; best_w = cw; best_t = t; }
                }
                if (best_w >= 0) {
                    seg.wires[ly] = (int16_t)(best_w + 1);
                    seg.tdcs[ly]  = best_t;
                    // Exact COATJAVA ClusterFinder / MeasVecsDoca: preserve adjacent double-hit wire in same layer!
                    int best_w2 = -1; int16_t best_t2 = 30000;
                    for (int dw = -1; dw <= 1; dw += 2) {
                        int cw2 = best_w + dw;
                        if (cw2 >= w_start && cw2 < w_end) {
                            int16_t t2 = sm_tdc[sl * 6 + ly][cw2];
                            if (t2 < 30000 && t2 < best_t2) { best_t2 = t2; best_w2 = cw2; }
                        }
                    }
                    if (best_w2 >= 0) {
                        seg.wires2[ly] = (int16_t)(best_w2 + 1); seg.tdcs2[ly] = best_t2;
                        sum_w_all += (float)(best_w2 + 1); ++nh_all;
                    }
                    const DCWireGeom& wg = cal.dc_wires[(sec * 36 + sl * 6 + ly) * 112 + best_w];
                    sum_w  += (float)(best_w + 1);
                    sum_w_all += (float)(best_w + 1); ++nh_all;
                    sum_z  += wg.z0;
                    sum_x  += wg.xm;
                    sum_y  += wg.ym;
                    sum_zz += wg.z0 * wg.z0;
                    sum_zx += wg.z0 * wg.xm;
                    ++nh;
                }
            }
            // COATJAVA MIN_HITS_IN_SEGMENT = 3!
            if (nh >= 3) {
                seg.n_hits = (uint8_t)nh;
                seg.avg_wire_norm = (sum_w_all / (float)nh_all) / 112.0f;
                float mz = sum_z / (float)nh, mx = sum_x / (float)nh, my = sum_y / (float)nh;
                float denom = sum_zz - (float)nh * mz * mz;
                seg.slope = (fabsf(denom) > 1e-4f) ? ((sum_zx - (float)nh * mz * mx) / denom) : 0.f;
                seg.intercept = mx - seg.slope * mz;
                seg.x_mid = mx; seg.y_mid = my; seg.z_mid = mz;
                segs_out[base_seg + nseg] = seg;
                ++nseg;
            }
        }
        nseg_out[(ev * 6 + sec) * 6 + sl] = nseg;
    }
    __syncthreads();

    // Thread 0 builds 6-SL (and 5-SL) combinations for MLTD!
    if (tid == 0) {
        int sec_key = ev * 6 + sec;
        int base_ns = sec_key * 6;
        int ns[6];
        int n_present = 0, miss_sl = -1;
        for (int sl = 0; sl < 6; ++sl) {
            ns[sl] = nseg_out[base_ns + sl];
            if (ns[sl] > 0) ++n_present;
            else miss_sl = sl;
        }
        if (n_present < 5) {
            sec_ncombos[sec_key] = 0;
            return;
        }

        int base_seg = sec_key * 6 * MAX_SEG_PER_SL;
        int emitted = 0;

        auto emit_combo = [&](const int8_t idx[6], int8_t msl) {
            if (emitted >= MAX_COMBO_PER_SEC) return;
            // Fast wire-slope pre-filter: adjacent superlayers in same region must be within +-20 wires
            for (int r = 0; r < 3; ++r) {
                int i0 = idx[2*r], i1 = idx[2*r+1];
                if (i0 >= 0 && i1 >= 0) {
                    float w0 = segs_out[base_seg + (2*r)*MAX_SEG_PER_SL + i0].avg_wire_norm;
                    float w1 = segs_out[base_seg + (2*r+1)*MAX_SEG_PER_SL + i1].avg_wire_norm;
                    if (fabsf(w0 - w1) > 0.22f) return;
                }
            }
            int cid = atomicAdd(ncombos_global, 1);
            if (cid >= max_combos) return;
            DCComboMeta cm{};
            cm.ev = ev; cm.sec = (int8_t)sec; cm.missing_sl = msl;
            for (int sl = 0; sl < 6; ++sl) {
                cm.seg_idx[sl] = idx[sl];
                combo_feats[cid * 6 + sl] = (idx[sl] >= 0)
                    ? segs_out[base_seg + sl * MAX_SEG_PER_SL + idx[sl]].avg_wire_norm : 0.0f;
            }
            combo_meta[cid] = cm;
            sec_combos[sec_key * MAX_COMBO_PER_SEC + emitted] = cid;
            ++emitted;
        };

        int lim[6];
        for (int sl = 0; sl < 6; ++sl) lim[sl] = (ns[sl] > 0) ? min(ns[sl], 10) : 1;

        auto emit_5sl_for = [&](int msl) {
            int l5[6];
            for (int sl = 0; sl < 6; ++sl) l5[sl] = (sl == msl) ? 1 : lim[sl];
            for (int a=0; a<l5[0] && emitted < MAX_COMBO_PER_SEC; ++a) {
                float wa = (msl != 0) ? segs_out[base_seg + 0*MAX_SEG_PER_SL + a].avg_wire_norm : 0.f;
                for (int b=0; b<l5[1] && emitted < MAX_COMBO_PER_SEC; ++b) {
                    float wb = (msl != 1) ? segs_out[base_seg + 1*MAX_SEG_PER_SL + b].avg_wire_norm : 0.f;
                    if (msl != 0 && msl != 1 && fabsf(wa - wb) > 0.22f) continue;
                    float wr1 = (msl == 0) ? wb : ((msl == 1) ? wa : 0.5f*(wa + wb));
                    for (int c=0; c<l5[2] && emitted < MAX_COMBO_PER_SEC; ++c) {
                        float wc = (msl != 2) ? segs_out[base_seg + 2*MAX_SEG_PER_SL + c].avg_wire_norm : 0.f;
                        for (int d=0; d<l5[3] && emitted < MAX_COMBO_PER_SEC; ++d) {
                            float wd = (msl != 3) ? segs_out[base_seg + 3*MAX_SEG_PER_SL + d].avg_wire_norm : 0.f;
                            if (msl != 2 && msl != 3 && fabsf(wc - wd) > 0.22f) continue;
                            float wr2 = (msl == 2) ? wd : ((msl == 3) ? wc : 0.5f*(wc + wd));
                            if (fabsf(wr2 - wr1) > 0.38f) continue;
                            for (int e=0; e<l5[4] && emitted < MAX_COMBO_PER_SEC; ++e) {
                                float we = (msl != 4) ? segs_out[base_seg + 4*MAX_SEG_PER_SL + e].avg_wire_norm : 0.f;
                                for (int f=0; f<l5[5] && emitted < MAX_COMBO_PER_SEC; ++f) {
                                    float wf = (msl != 5) ? segs_out[base_seg + 5*MAX_SEG_PER_SL + f].avg_wire_norm : 0.f;
                                    if (msl != 4 && msl != 5 && fabsf(we - wf) > 0.22f) continue;
                                    float wr3 = (msl == 4) ? wf : ((msl == 5) ? we : 0.5f*(we + wf));
                                    if (fabsf(wr3 - wr2) > 0.42f) continue;
                                    int8_t idx[6] = {(int8_t)a,(int8_t)b,(int8_t)c,(int8_t)d,(int8_t)e,(int8_t)f};
                                    idx[msl] = -1;
                                    emit_combo(idx, (int8_t)msl);
                                }
                            }
                        }
                    }
                }
            }
        };

        if (n_present == 6) {
            for (int a=0; a<lim[0] && emitted < MAX_COMBO_PER_SEC; ++a) {
                float wa = segs_out[base_seg + 0*MAX_SEG_PER_SL + a].avg_wire_norm;
                for (int b=0; b<lim[1] && emitted < MAX_COMBO_PER_SEC; ++b) {
                    if (fabsf(wa - segs_out[base_seg + 1*MAX_SEG_PER_SL + b].avg_wire_norm) > 0.22f) continue;
                    for (int c=0; c<lim[2] && emitted < MAX_COMBO_PER_SEC; ++c) {
                        float wc = segs_out[base_seg + 2*MAX_SEG_PER_SL + c].avg_wire_norm;
                        for (int d=0; d<lim[3] && emitted < MAX_COMBO_PER_SEC; ++d) {
                            if (fabsf(wc - segs_out[base_seg + 3*MAX_SEG_PER_SL + d].avg_wire_norm) > 0.22f) continue;
                            for (int e=0; e<lim[4] && emitted < MAX_COMBO_PER_SEC; ++e) {
                                float we = segs_out[base_seg + 4*MAX_SEG_PER_SL + e].avg_wire_norm;
                                for (int f=0; f<lim[5] && emitted < MAX_COMBO_PER_SEC; ++f) {
                                    if (fabsf(we - segs_out[base_seg + 5*MAX_SEG_PER_SL + f].avg_wire_norm) > 0.22f) continue;
                                    int8_t idx[6] = {(int8_t)a,(int8_t)b,(int8_t)c,(int8_t)d,(int8_t)e,(int8_t)f};
                                    emit_combo(idx, -1);
                                }
                            }
                        }
                    }
                }
            }
            // Also emit 5-SL candidates when all 6 SLs have >=1 segment (e.g. 5-SL proton alongside 6-SL electron or noise hit!)
            for (int msl = 0; msl < 6 && emitted < MAX_COMBO_PER_SEC; ++msl) {
                emit_5sl_for(msl);
            }
        } else if (n_present == 5) {
            for (int a=0; a<lim[0] && emitted < MAX_COMBO_PER_SEC; ++a) {
                float wa = (miss_sl != 0) ? segs_out[base_seg + 0*MAX_SEG_PER_SL + a].avg_wire_norm : 0.f;
                for (int b=0; b<lim[1] && emitted < MAX_COMBO_PER_SEC; ++b) {
                    if (miss_sl != 0 && miss_sl != 1 && fabsf(wa - segs_out[base_seg + 1*MAX_SEG_PER_SL + b].avg_wire_norm) > 0.22f) continue;
                    for (int c=0; c<lim[2] && emitted < MAX_COMBO_PER_SEC; ++c) {
                        float wc = (miss_sl != 2) ? segs_out[base_seg + 2*MAX_SEG_PER_SL + c].avg_wire_norm : 0.f;
                        for (int d=0; d<lim[3] && emitted < MAX_COMBO_PER_SEC; ++d) {
                            if (miss_sl != 2 && miss_sl != 3 && fabsf(wc - segs_out[base_seg + 3*MAX_SEG_PER_SL + d].avg_wire_norm) > 0.22f) continue;
                            for (int e=0; e<lim[4] && emitted < MAX_COMBO_PER_SEC; ++e) {
                                float we = (miss_sl != 4) ? segs_out[base_seg + 4*MAX_SEG_PER_SL + e].avg_wire_norm : 0.f;
                                for (int f=0; f<lim[5] && emitted < MAX_COMBO_PER_SEC; ++f) {
                                    if (miss_sl != 4 && miss_sl != 5 && fabsf(we - segs_out[base_seg + 5*MAX_SEG_PER_SL + f].avg_wire_norm) > 0.22f) continue;
                                    int8_t idx[6] = {(int8_t)a,(int8_t)b,(int8_t)c,(int8_t)d,(int8_t)e,(int8_t)f};
                                    idx[miss_sl] = -1;
                                    emit_combo(idx, (int8_t)miss_sl);
                                }
                            }
                        }
                    }
                }
            }
        }
        sec_ncombos[sec_key] = emitted;
    }
}

// Replace missing superlayer feature (0.0) with MLTD TrackFixer output before classification!
__global__ void k_dc_apply_fixer(
    int n_combos, const DCComboMeta* __restrict__ combo_meta,
    const float* __restrict__ fixed_feats, float* __restrict__ combo_feats)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_combos) return;
    int msl = combo_meta[tid].missing_sl;
    if (msl >= 0 && msl < 6) {
        combo_feats[tid * 6 + msl] = fixed_feats[tid * 6 + msl];
    }
}

// Helper: exact stereo cross intersection of two DC superlayers in tilted sector coords
__device__ bool intersect_stereo_cross(
    const CalibDev& cal, int sec, int r,
    const DCSegment& s1, const DCSegment& s2,
    float& cx, float& cy, float& cz, float& tx, float& ty)
{
    cz = 0.5f * (s1.z_mid + s2.z_mid);
    int w1 = max(0, min(111, (int)(s1.avg_wire_norm * 112.0f) - 1));
    int w2 = max(0, min(111, (int)(s2.avg_wire_norm * 112.0f) - 1));
    const DCWireGeom& g1 = cal.dc_wires[(sec * 36 + (2*r)*6 + 2) * 112 + w1];
    const DCWireGeom& g2 = cal.dc_wires[(sec * 36 + (2*r+1)*6 + 2) * 112 + w2];

    float x1 = s1.slope * cz + s1.intercept;
    float x2 = s2.slope * cz + s2.intercept;
    float t1 = g1.ux / (fabsf(g1.uy) > 1e-4f ? g1.uy : 1.0f);
    float t2 = g2.ux / (fabsf(g2.uy) > 1e-4f ? g2.uy : 1.0f);
    float dt = t1 - t2;
    if (fabsf(dt) < 1e-4f) return false;
    cy = (x2 - x1) / dt;
    cx = 0.5f * ((x1 + t1 * cy) + (x2 + t2 * cy));
    tx = 0.5f * (s1.slope + s2.slope);
    ty = (s2.slope - s1.slope) / dt;
    return true;
}

// =========================================================================
// Kernel 2: O(1) per-sector MLTD de-dup + physics-signed HB seed builder
// =========================================================================
__global__ void k_dc_select_and_seed_hb(
    RawEventBatch raw, MagFieldDev mf, CalibDev cal,
    const DCSegment* __restrict__ segs,
    const int32_t* __restrict__ nseg,
    const DCComboMeta* __restrict__ combo_meta,
    const int32_t* __restrict__ sec_combos,
    const int32_t* __restrict__ sec_ncombos,
    const float* __restrict__ cls_probs,
    const int8_t* __restrict__ cls_out,
    int n_combos,
    DCTrackInput* __restrict__ hb_in,
    FDTrackCand* __restrict__ fd_trks,
    int32_t* __restrict__ n_fd_trks,
    int32_t* __restrict__ ev_fd_ids,
    int32_t* __restrict__ ev_n_fd,
    int max_fd_trks)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_combos) return;

    float p1_me = cls_probs[tid * 3 + 1], p2_me = cls_probs[tid * 3 + 2];
    float prob = fmaxf(p1_me, p2_me);
    bool is_pos_me = (p2_me > p1_me);
    if (combo_meta[tid].missing_sl < 0) {
        if (prob < (is_pos_me ? 0.35f : 0.50f)) return;
    } else {
        if (prob < (is_pos_me ? 0.44f : 0.80f)) return;
    }

    const DCComboMeta& cm = combo_meta[tid];
    int ev = cm.ev, sec = cm.sec;
    int sec_key = ev * 6 + sec;
    int nsc = sec_ncombos[sec_key];
    const int32_t* sc_list = sec_combos + sec_key * MAX_COMBO_PER_SEC;

    // O(MAX_COMBO_PER_SEC) deterministic per-sector de-dup!
    for (int jj = 0; jj < nsc; ++jj) {
        int j = sc_list[jj];
        if (j == tid) continue;
        float op1 = cls_probs[j * 3 + 1], op2 = cls_probs[j * 3 + 2];
        float oprob = fmaxf(op1, op2);
        bool o_pos = (op2 > op1);
        if (combo_meta[j].missing_sl < 0) {
            if (oprob < (o_pos ? 0.35f : 0.50f)) continue;
        } else {
            if (oprob < (o_pos ? 0.44f : 0.80f)) continue;
        }
        // Prefer 6-SL over 5-SL when probabilities are close, else higher prob
        const DCComboMeta& o = combo_meta[j];
        float score_me = prob + (cm.missing_sl < 0 ? 0.05f : 0.0f);
        float score_o  = oprob + (o.missing_sl < 0 ? 0.05f : 0.0f);
        if (score_o > score_me || (score_o == score_me && j < tid)) {
            int shared = 0;
            for (int sl = 0; sl < 6; ++sl) {
                if (cm.seg_idx[sl] >= 0 && cm.seg_idx[sl] == o.seg_idx[sl]) ++shared;
            }
            if (shared >= 3) return;
        }
    }

    int base_seg = sec_key * 6 * MAX_SEG_PER_SL;
    float rx[3], ry[3], rz[3], rtx[3], rty[3];
    bool has_r[3] = {false, false, false};
    for (int r = 0; r < 3; ++r) {
        int i0 = cm.seg_idx[2*r], i1 = cm.seg_idx[2*r+1];
        if (i0 >= 0 && i1 >= 0) {
            has_r[r] = intersect_stereo_cross(cal, sec, r,
                segs[base_seg + (2*r)*MAX_SEG_PER_SL + i0],
                segs[base_seg + (2*r+1)*MAX_SEG_PER_SL + i1],
                rx[r], ry[r], rz[r], rtx[r], rty[r]);
        }
    }
    int n_r = (int)has_r[0] + (int)has_r[1] + (int)has_r[2];
    if (n_r < 2) return;
    if (!has_r[0]) {
        rz[0] = 0.5f * (cal.dc_zbounds[1] + cal.dc_zbounds[4]);
        float t = (rz[0] - rz[1]) / (rz[2] - rz[1]);
        ry[0] = ry[1] + t * (ry[2] - ry[1]);
        int i_ok = cm.seg_idx[0] >= 0 ? cm.seg_idx[0] : cm.seg_idx[1];
        int sl_ok = cm.seg_idx[0] >= 0 ? 0 : 1;
        const DCSegment& s = segs[base_seg + sl_ok * MAX_SEG_PER_SL + i_ok];
        rx[0] = s.slope * rz[0] + s.intercept;
        rtx[0] = s.slope; rty[0] = (ry[2] - ry[1]) / (rz[2] - rz[1]);
    } else if (!has_r[1]) {
        rz[1] = 0.5f * (cal.dc_zbounds[5] + cal.dc_zbounds[8]);
        float t = (rz[1] - rz[0]) / (rz[2] - rz[0]);
        ry[1] = ry[0] + t * (ry[2] - ry[0]);
        rx[1] = rx[0] + t * (rx[2] - rx[0]);
        rtx[1] = 0.5f * (rtx[0] + rtx[2]); rty[1] = (ry[2] - ry[0]) / (rz[2] - rz[0]);
    } else if (!has_r[2]) {
        rz[2] = 0.5f * (cal.dc_zbounds[9] + cal.dc_zbounds[12]);
        float t = (rz[2] - rz[0]) / (rz[1] - rz[0]);
        ry[2] = ry[0] + t * (ry[1] - ry[0]);
        int i_ok = cm.seg_idx[4] >= 0 ? cm.seg_idx[4] : cm.seg_idx[5];
        int sl_ok = cm.seg_idx[4] >= 0 ? 4 : 5;
        const DCSegment& s = segs[base_seg + sl_ok * MAX_SEG_PER_SL + i_ok];
        rx[2] = s.slope * rz[2] + s.intercept;
        rtx[2] = s.slope; rty[2] = (ry[1] - ry[0]) / (rz[1] - rz[0]);
    }

    // Physics-exact initial Q = q/p directly from Torus bending sign & ∫By*sqrt(1+tx^2) dz!
    // From rk4_eval: d(atan(tx))/dz = -Q * 0.0029979245 * sqrt(1+tx^2) * By
    float tx1 = (rx[1] - rx[0]) / (rz[1] - rz[0]);
    float tx3 = (rx[2] - rx[1]) / (rz[2] - rz[1]);
    float dth = atanf(tx3) - atanf(tx1);
    float bdl = 0.0f;
    for (int leg = 0; leg < 2; ++leg) {
        float dz_leg = (rz[leg + 1] - rz[leg]) / 4.0f;
        float tx_leg = (rx[leg + 1] - rx[leg]) / fmaxf(1.0f, rz[leg + 1] - rz[leg]);
        float sec_leg = sqrtf(1.0f + tx_leg * tx_leg);
        for (int s = 0; s < 4; ++s) {
            float frac = (s + 0.5f) / 4.0f;
            float sx = rx[leg] + frac * (rx[leg + 1] - rx[leg]);
            float sy = ry[leg] + frac * (ry[leg + 1] - ry[leg]);
            float sz = rz[leg] + frac * (rz[leg + 1] - rz[leg]);
            float bx, by, bz;
            magfield_tilted_T(mf, sec + 1, sx, sy, sz, bx, by, bz);
            bdl += by * dz_leg * sec_leg;
        }
    }
    float Q_est = 0.0f;
    if (fabsf(bdl) > 1e-3f) {
        Q_est = -dth / (0.0029979245f * bdl);
    }
    int8_t q_est = (Q_est >= 0.0f) ? +1 : -1;
    float p_est = (fabsf(Q_est) > 0.05f) ? (1.0f / fabsf(Q_est)) : 3.0f;
    // Safe HB seed floor >= 0.45 GeV prevents RK4 spiraling on strongly bent outbending protons (HB cov[24] converges down to 0.2 GeV!)
    p_est = fminf(11.0f, fmaxf(0.45f, p_est));

    // Pack all hits across present SLs sorted by layer 0..35
    DCTrackInput in{};
    FDTrackCand fc{};
    fc.ev = ev; fc.sec = (int8_t)(sec + 1); fc.q = q_est; fc.valid = 0;

    in.sector = sec + 1;
    in.is_tbt = 0;
    in.max_iter = 20;
    in.beta = 1.0;

    int nM = 0;
    const float cell_sz[6] = {0.77f, 0.79f, 1.27f, 1.33f, 1.84f, 1.92f};
    for (int sl = 0; sl < 6; ++sl) {
        int sidx = cm.seg_idx[sl];
        if (sidx < 0) continue;
        const DCSegment& s = segs[base_seg + sl * MAX_SEG_PER_SL + sidx];
        float unc = (cell_sz[sl] * cell_sz[sl]) / 12.0f;
        for (int ly = 0; ly < 6; ++ly) {
            if (s.wires[ly] <= 0 || nM >= 36) continue;
            int w = s.wires[ly] - 1;
            const DCWireGeom& wg = cal.dc_wires[(sec * 36 + sl * 6 + ly) * 112 + w];
            DCMeasLayer& ml = in.meas[nM];
            ml.z = wg.z0;
            ml.doca0 = 0.0f; ml.unc0 = unc;
            ml.x0_0 = wg.x0; ml.y0_0 = wg.y0; ml.ux0 = wg.ux; ml.uy0 = wg.uy;
            ml.doca1 = -99.0f; ml.unc1 = 1.0f;
            fc.hit_tdc[nM]   = s.tdcs[ly];
            fc.hit_sl[nM]    = (int8_t)sl;
            fc.hit_lay[nM]   = (int8_t)(sl * 6 + ly);
            fc.hit_wire[nM]  = (int16_t)w;
            fc.hit_wire2[nM] = s.wires2[ly];
            fc.hit_tdc2[nM]  = s.tdcs2[ly];
            ++nM;
        }
    }
    if (nM < 18) return;

    int tidx = atomicAdd(n_fd_trks, 1);
    if (tidx >= max_fd_trks) return;
    int ev_slot = atomicAdd(ev_n_fd + ev, 1);
    if (ev_slot < MAX_FD_TRK_PER_EV) {
        ev_fd_ids[ev * MAX_FD_TRK_PER_EV + ev_slot] = tidx;
    }

    in.n_meas = nM;
    fc.n_meas = (int8_t)nM;

    // Seed state at meas[0].z from R1 cross (use R1-to-R2 slope for ty to avoid noisy R1-only stereo ty!)
    float ty_seed = (ry[2] - ry[0]) / (rz[2] - rz[0]);
    float dz0 = in.meas[0].z - rz[0];
    in.x  = rx[0] + rtx[0] * dz0;
    in.y  = ry[0] + ty_seed * dz0;
    in.z  = in.meas[0].z;
    in.tx = rtx[0];
    in.ty = ty_seed;
    in.Q  = (double)q_est / (double)p_est;

    // Generous diagonal initial covariance for HB
    in.cov[0]  = 4.0;
    in.cov[6]  = 25.0;
    in.cov[12] = 0.05;
    in.cov[18] = 0.15;
    in.cov[24] = 0.5 * in.Q * in.Q + 0.05;

    hb_in[tidx] = in;
    fd_trks[tidx] = fc;
}

// =========================================================================
// Exact COATJAVA T2DFunctions.polyFcnMac + CorrectForB + bisection inverse!
// =========================================================================
__device__ __forceinline__ float dc_poly_fcn_mac(
    float x, float alpha_deg, float bfield, const DCT2DParam& tp, float dmax, int sl1)
{
    if (x > dmax) x = dmax;
    if (x <= 0.0f) return 0.0f;
    float cosA = cosf((30.0f - alpha_deg) * 0.0174532925f);
    float dmaxa = dmax * cosA;
    float xhat = x / fmaxf(dmaxa, 1e-4f);
    float v0 = fmaxf(tp.v0, 1e-4f);
    float vm = fmaxf(tp.vmid, 1e-4f);
    float R  = fminf(0.90f, fmaxf(0.10f, tp.R));
    float tmax = fmaxf(tp.tmax, 40.0f);

    float rcap = R * dmax;
    float delt = tmax - dmax / v0;
    float delv = 1.0f / vm - 1.0f / v0;
    float denom_r = 1.0f - 2.0f * R;
    if (fabsf(denom_r) < 1e-3f) denom_r = (denom_r >= 0.f ? 1e-3f : -1e-3f);
    float c = ((3.0f * delv) / rcap + (12.0f * R * R * delt) / (2.0f * denom_r * dmax * dmax))
              / (4.0f - (1.0f - 6.0f * R * R) / denom_r);
    float b = delv / (rcap * rcap) - (4.0f * c) / (3.0f * rcap);
    float d = 1.0f / v0;
    float dmaxa2 = dmaxa * dmaxa;
    float a = (tmax - b * dmaxa2 * dmaxa - c * dmaxa2 - d * dmaxa) / (dmaxa2 * dmaxa2);
    float t = (((a * x + b) * x + c) * x + d) * x;

    if (sl1 == 3 || sl1 == 4) {
        float xh2 = xhat * xhat;
        t += tp.delBf * bfield * bfield * tmax *
             (tp.b1 * xhat + tp.b2 * xh2 + tp.b3 * xh2 * xhat + tp.b4 * xh2 * xh2);
    }
    return t;
}

__device__ __forceinline__ float dc_t2d_invert(
    float t_drift, float alpha_deg, float bfield, const DCT2DParam& tp, float dmax, int sl1)
{
    if (t_drift <= 0.0f) return 0.0f;
    float cosA = cosf((30.0f - alpha_deg) * 0.0174532925f);
    float hi = dmax * cosA;
    float t_hi = dc_poly_fcn_mac(hi, alpha_deg, bfield, tp, dmax, sl1);
    if (t_drift >= t_hi) return hi;
    float lo = 0.0f;
    #pragma unroll
    for (int it = 0; it < 10; ++it) {
        float mid = 0.5f * (lo + hi);
        float tm = dc_poly_fcn_mac(mid, alpha_deg, bfield, tp, dmax, sl1);
        if (tm < t_drift) lo = mid; else hi = mid;
    }
    return 0.5f * (lo + hi);
}

// =========================================================================
// Kernel 3: Prepare TBT DCTrackInput from converged HB fits using exact T2D
// =========================================================================
__global__ void k_dc_prep_tbt(
    RawEventBatch raw, MagFieldDev mf, CalibDev cal,
    int n_hb,
    const DCTrackInput* __restrict__ hb_in,
    const DCTrackOutput* __restrict__ hb_out,
    FDTrackCand* __restrict__ fd_trks,
    DCTrackInput* __restrict__ tb_in,
    int32_t* __restrict__ tb_map,
    int32_t* __restrict__ n_tb)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_hb) return;

    const DCTrackOutput& ho = hb_out[i];
    if (ho.fit_failed || isnan(ho.chi2) || ho.chi2 > 20000.0 || fabs(ho.Qf) < 0.04 || fabs(ho.Qf) > 12.0) return;

    int tb_idx = atomicAdd(n_tb, 1);
    tb_map[tb_idx] = i;

    DCTrackInput in = hb_in[i];
    const FDTrackCand& fc = fd_trks[i];
    int sec0 = fc.sec - 1;
    // Exact 2*wpdist (cm) for SL 1..6 (matching COATJAVA Constants.wpdist)
    const float cell_sz[6] = {0.7722f, 0.7880f, 1.2614f, 1.3262f, 1.8424f, 1.9194f};

    in.is_tbt = 1;
    in.max_iter = (fabs(ho.Q0) > 0.70) ? 30 : 20;
    in.beta = 1.0;
    in.x = ho.x0; in.y = ho.y0; in.z = ho.z0;
    in.tx = ho.tx0; in.ty = ho.ty0; in.Q = ho.Q0;

    for (int k = 0; k < 25; ++k) in.cov[k] = 0.0;
    // Exact COATJAVA StateVecsDoca.initFromHB: free x,y,tx,ty (=1.0), tight Q prior (0.01/|Q|)^2!
    double f4 = (ho.Q0 < -0.75) ? (0.12 * fabs(ho.Q0)) : (0.01 / fmax(fabs(ho.Q0), 0.05));
    in.cov[0]  = 1.0;
    in.cov[6]  = 1.0;
    in.cov[12] = 1.0;
    in.cov[18] = 1.0;
    in.cov[24] = f4 * f4;

    // First compute unsigned drift distance d[k] via EXACT polyFcnMac + CorrectForB with exact T0(sec,sl)!
    float doca_mag[36];
    float h_perp[36];
    int8_t dh_sgn[36];
    for (int k = 0; k < in.n_meas; ++k) {
        int sl = fc.hit_sl[k];
        const DCT2DParam& tp = cal.dc_t2d[sec0 * 6 + sl];
        // Verified exact against COATJAVA TBHits: time = tdc - T0[sec,sl] (130,120,130,140,170,160 ns)
        float t_drift = (float)fc.hit_tdc[k] - tp.deltanm;

        float B = ho.traj_B[k];
        float alpha_rad = atanf(ho.traj_tx[k]);
        // Exact COATJAVA FittedHit.set_TimeToDistance (Region 2 torus Lorentz twist theta0 = acos(1 - 0.02*B))!
        if (sl == 2 || sl == 3) {
            float theta0 = acosf(fmaxf(-1.0f, fminf(1.0f, 1.0f - 0.02f * B)));
            float tor_sgn = (mf.t_scale > 0.0f) ? 1.0f : ((mf.t_scale < 0.0f) ? -1.0f : 0.0f);
            alpha_rad -= tor_sgn * theta0;
        }
        float alpha_deg = alpha_rad * 57.2957795f;
        float a_red = fabsf(alpha_deg);
        while (a_red > 60.0f) a_red -= 60.0f;
        if (a_red > 30.0f) a_red = 60.0f - a_red;
        float d = dc_t2d_invert(t_drift, a_red, B, tp, cell_sz[sl], sl + 1);
        doca_mag[k] = d;
        // Projected wire-plane perp coordinate along H0*x + H1*y - (H0*x0 + H1*y0)
        // Note: ho.traj_h0[k] = h_trk_wire = signed distance from wire to HB track!
        h_perp[k] = ho.traj_h0[k];
        // Exact COATJAVA FittedHit.get_PosErr() + CCDB /calibration/dc/signal_generation/doca_resolution (p1=0.16,p2=0.005,p3=0.1,p4=0.8)!
        float dmaxa = cell_sz[sl] * cosf((30.0f - a_red) * 0.0174532925f) * ((sl < 2) ? 1.038f : 1.030f);
        auto calc_doca_sig = [&](float dd) -> float {
            float x = dd / fmaxf(dmaxa, 0.5f);
            float x2 = x * x, x4 = x2 * x2, x8 = x4 * x4;
            return (0.16f + 0.005f / ((0.1f + x) * (0.1f + x)) + 0.8f * x8) * 0.1f;
        };
        float sig = calc_doca_sig(d);
        float h_cut_f = (ho.Q0 < -0.70) ? 1.48f : 1.72f;
        dh_sgn[k] = 0;
        if (fabsf(h_perp[k]) > h_cut_f * cell_sz[sl]) {
            in.meas[k].unc0 = 1e6f;
        } else {
            in.meas[k].unc0 = sig * sig;
        }
        // Populate exact COATJAVA MeasVecsDoca double-hit (doca1, unc1, wireLine1) with exact between-wires geometric L/R!
        if (fc.hit_wire2[k] > 0 && in.meas[k].unc0 < 1e4f) {
            float t2 = (float)fc.hit_tdc2[k] - tp.deltanm;
            float d2 = dc_t2d_invert(t2, a_red, B, tp, cell_sz[sl], sl + 1);
            float sig2 = calc_doca_sig(d2);
            int w2_0 = fc.hit_wire2[k] - 1;
            const DCWireGeom& wg2 = cal.dc_wires[(sec0 * 36 + (int)fc.hit_lay[k]) * 112 + w2_0];
            float su = (wg2.uy >= 0.0f) ? 1.0f : -1.0f;
            float H0 = -su * wg2.uy, H1 = su * wg2.ux;
            float dh = H0 * (wg2.x0 - in.meas[k].x0_0) + H1 * (wg2.y0 - in.meas[k].y0_0);
            float h_1 = h_perp[k] - dh;
            if (fabsf(h_1) <= h_cut_f * cell_sz[sl]) {
                in.meas[k].x0_1 = wg2.x0; in.meas[k].y0_1 = wg2.y0;
                in.meas[k].ux1  = wg2.ux; in.meas[k].uy1  = wg2.uy;
                in.meas[k].unc1 = sig2 * sig2;
                float wire_sep = fabsf(dh);
                if (wire_sep > 0.3f && (d + d2) >= 0.60f * wire_sep && (d + d2) <= 1.40f * wire_sep) {
                    int8_t s0 = (dh >= 0.0f) ? 1 : -1;
                    dh_sgn[k] = s0;
                    in.meas[k].doca1 = -(float)s0 * d2;
                } else {
                    in.meas[k].doca1 = ((h_1 >= 0.0f) ? 1.0f : -1.0f) * d2;
                }
            }
        }
    }

    // Exact COATJAVA 10.0.7 per-superlayer 2^nk L/R solver (ClusterFitter.isBrickWall + HB segment slope):
    //   1) isBrickWall (ClusterFitter.java:251-258): if nk==6 and all 6 hits share the same wire, require LRSum==0!
    //   2) Residual ys[j] = sgn*doca - h_perp with ZERO global offset anchor (w_a = 0, matching COATJAVA)
    //      and only a mild HB-segment slope prior (w_b * b^2 * Szz) against unphysical mirror reflections!
    for (int sl = 0; sl < 6; ++sl) {
        int ks[6]; int nk = 0;
        for (int k = 0; k < in.n_meas && nk < 6; ++k) {
            if (fc.hit_sl[k] == sl && in.meas[k].unc0 < 1e4f) ks[nk++] = k;
        }
        if (nk == 0) continue;
        if (nk < 3) {
            for (int j = 0; j < nk; ++j) {
                int k = ks[j];
                in.meas[k].doca0 = (h_perp[k] >= 0.0f ? 1.0f : -1.0f) * doca_mag[k];
            }
            continue;
        }
        bool is_brick_wall = (nk == 6);
        int w0_bw = fc.hit_wire[ks[0]];
        float zs[6], zm = 0.f;
        for (int j = 0; j < nk; ++j) {
            if (fc.hit_wire[ks[j]] != w0_bw) is_brick_wall = false;
            zs[j] = in.meas[ks[j]].z;
            zm += zs[j];
        }
        zm /= (float)nk;
        float Szz = 0.f;
        for (int j = 0; j < nk; ++j) { zs[j] -= zm; Szz += zs[j] * zs[j]; }
        float invSzz = (Szz > 1e-4f) ? (1.0f / Szz) : 0.0f;

        int nmask = 1 << nk;
        int best_mask = 0;
        float best_err = 1e30f;
        for (int mask = 0; mask < nmask; ++mask) {
            if (is_brick_wall && __popc(mask) != 3) continue;
            bool dh_ok = true;
            for (int j = 0; j < nk; ++j) {
                int8_t ds = dh_sgn[ks[j]];
                if (ds != 0) {
                    int8_t bs = ((mask >> j) & 1) ? 1 : -1;
                    if (bs != ds) { dh_ok = false; break; }
                }
            }
            if (!dh_ok) continue;
            float Sy = 0.f, Szy = 0.f, ys[6];
            for (int j = 0; j < nk; ++j) {
                float sgn = ((mask >> j) & 1) ? 1.0f : -1.0f;
                ys[j] = sgn * doca_mag[ks[j]] - h_perp[ks[j]];
                Sy += ys[j]; Szy += zs[j] * ys[j];
            }
            float a = Sy / (float)nk;
            float b = Szy * invSzz;
            float err = 0.008f * b * b * Szz;
            for (int j = 0; j < nk; ++j) {
                float r = ys[j] - (a + b * zs[j]);
                err += r * r;
            }
            if (err < best_err) { best_err = err; best_mask = mask; }
        }
        for (int j = 0; j < nk; ++j) {
            float sgn = ((best_mask >> j) & 1) ? 1.0f : -1.0f;
            in.meas[ks[j]].doca0 = sgn * doca_mag[ks[j]];
        }
    }
    tb_in[tb_idx] = in;
}

// Helper: rotate tilted sector coordinates -> CLAS12 Lab coordinates
__device__ __forceinline__ void tilted_to_lab(
    int sector, float tx_pos, float ty_pos, float tz_pos,
    float& lx, float& ly, float& lz)
{
    constexpr float COS25 = 0.9063077870366499f;
    constexpr float SIN25 = 0.4226182617406994f;
    float sx =  COS25 * tx_pos + SIN25 * tz_pos;
    float sy =  ty_pos;
    float sz = -SIN25 * tx_pos + COS25 * tz_pos;
    constexpr float C60[6] = {1.0f, 0.5f, -0.5f, -1.0f, -0.5f,  0.5f};
    constexpr float S60[6] = {0.0f, 0.8660254038f, 0.8660254038f, 0.0f, -0.8660254038f, -0.8660254038f};
    int s0 = (sector - 1) % 6;
    lx = C60[s0] * sx - S60[s0] * sy;
    ly = S60[s0] * sx + C60[s0] * sy;
    lz = sz;
}

// Helper: exact COATJAVA DCGeant4Factory.getTrajectorySurface(sec, SL{1,3,6}, L6) Trap3D distanceFromEdge!
__device__ __forceinline__ float dc_tilted_edge(int r, float txp, float typ) {
    constexpr float TX_MIN[3] = { -84.931f, -131.086f, -194.576f };
    constexpr float TX_MAX[3] = {  57.700f,   99.245f,  167.384f };
    constexpr float Y_LO[3]   = {   7.967f,    8.487f,   16.492f };
    constexpr float Y_HI[3]   = {  81.103f,  129.009f,  202.092f };
    float span_x = TX_MAX[r] - TX_MIN[r];
    float span_y = Y_HI[r] - Y_LO[r];
    float frac = (txp - TX_MIN[r]) / span_x;
    float y_wall = Y_LO[r] + frac * span_y;
    float cos_wall = span_x * rsqrtf(span_x * span_x + span_y * span_y);
    float d_side = (y_wall - fabsf(typ)) * cos_wall;
    float d_bot  = txp - TX_MIN[r];
    float d_top  = TX_MAX[r] - txp;
    return fminf(d_side, fminf(d_bot, d_top));
}

// =========================================================================
// Kernel 4: Swim converged TB tracks to beamline + DC R1/2/3 + FTOF + ECAL + HTCC
// =========================================================================
__global__ void k_dc_swim_surfaces(
    MagFieldDev mf, CalibDev cal,
    int n_tb,
    const int32_t* __restrict__ tb_map,
    const DCTrackOutput* __restrict__ tb_out,
    FDTrackCand* __restrict__ fd_trks)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tb) return;

    const DCTrackOutput& to = tb_out[idx];
    FDTrackCand& fc = fd_trks[tb_map[idx]];
    if (to.fit_failed || isnan(to.chi2) || to.ndf < 10 || (to.chi2 / (double)to.ndf) > 25000.0 || fabs(to.Q0) < 0.04 || fabs(to.Q0) > 12.0) return;

    int sec = fc.sec;
    int sec0 = sec - 1;
    float p = (float)(1.0 / fabs(to.Q0));
    int8_t q = (to.Q0 >= 0.0) ? +1 : -1;

    float lx0, ly0, lz0, ux0, uy0, uz0;
    tilted_to_lab(sec, (float)to.x0, (float)to.y0, (float)to.z0, lx0, ly0, lz0);
    float n0 = rsqrtf(1.0f + (float)(to.tx0*to.tx0 + to.ty0*to.ty0));
    tilted_to_lab(sec, (float)to.tx0 * n0, (float)to.ty0 * n0, n0, ux0, uy0, uz0);

    struct LabState { float x, y, z, ux, uy, uz, path; };
    LabState st_bwd{lx0, ly0, lz0, -ux0, -uy0, -uz0, 0.0f};
    float q_over_p_bwd = -(float)q / p;
    constexpr float K_C = 0.00299792458f;

    auto lab_accel = [&](float x, float y, float z, float ux, float uy, float uz, float qp,
                         float& ax, float& ay, float& az) {
        float bx, by, bz;
        magfield_lab_kG(mf, x, y, z, bx, by, bz);
        float c = qp * K_C * 0.1f; // kG -> Tesla
        ax = c * (uy * bz - uz * by);
        ay = c * (uz * bx - ux * bz);
        az = c * (ux * by - uy * bx);
    };

    // Exact COATJAVA Swim.BeamLineSwimStopper (accuracy = 0.0005 m = 0.05 cm, stops on first step where r > min!)
    float best_r2 = 1e12f;
    LabState best_st = st_bwd;
    bool crossed_min = false;

    for (int step = 0; step < 1200; ++step) {
        float r_cur = sqrtf((st_bwd.x - cal.xb)*(st_bwd.x - cal.xb) + (st_bwd.y - cal.yb)*(st_bwd.y - cal.yb));
        float h = (r_cur < 3.0f) ? 0.055f : ((r_cur < 25.0f) ? 0.25f : ((st_bwd.z < 100.0f) ? 1.2f : 2.0f));
        float a1x, a1y, a1z, a2x, a2y, a2z, a3x, a3y, a3z, a4x, a4y, a4z;
        lab_accel(st_bwd.x, st_bwd.y, st_bwd.z, st_bwd.ux, st_bwd.uy, st_bwd.uz, q_over_p_bwd, a1x, a1y, a1z);
        float u2x = st_bwd.ux + 0.5f*h*a1x, u2y = st_bwd.uy + 0.5f*h*a1y, u2z = st_bwd.uz + 0.5f*h*a1z;
        lab_accel(st_bwd.x + 0.5f*h*st_bwd.ux, st_bwd.y + 0.5f*h*st_bwd.uy, st_bwd.z + 0.5f*h*st_bwd.uz, u2x, u2y, u2z, q_over_p_bwd, a2x, a2y, a2z);
        float u3x = st_bwd.ux + 0.5f*h*a2x, u3y = st_bwd.uy + 0.5f*h*a2y, u3z = st_bwd.uz + 0.5f*h*a2z;
        lab_accel(st_bwd.x + 0.5f*h*u2x, st_bwd.y + 0.5f*h*u2y, st_bwd.z + 0.5f*h*u2z, u3x, u3y, u3z, q_over_p_bwd, a3x, a3y, a3z);
        float u4x = st_bwd.ux + h*a3x, u4y = st_bwd.uy + h*a3y, u4z = st_bwd.uz + h*a3z;
        lab_accel(st_bwd.x + h*u3x, st_bwd.y + h*u3y, st_bwd.z + h*u3z, u4x, u4y, u4z, q_over_p_bwd, a4x, a4y, a4z);

        st_bwd.x += (h/6.0f)*(st_bwd.ux + 2.0f*u2x + 2.0f*u3x + u4x);
        st_bwd.y += (h/6.0f)*(st_bwd.uy + 2.0f*u2y + 2.0f*u3y + u4y);
        st_bwd.z += (h/6.0f)*(st_bwd.uz + 2.0f*u2z + 2.0f*u3z + u4z);
        st_bwd.ux += (h/6.0f)*(a1x + 2.0f*a2x + 2.0f*a3x + a4x);
        st_bwd.uy += (h/6.0f)*(a1y + 2.0f*a2y + 2.0f*a3y + a4y);
        st_bwd.uz += (h/6.0f)*(a1z + 2.0f*a2z + 2.0f*a3z + a4z);
        float rn = rsqrtf(st_bwd.ux*st_bwd.ux + st_bwd.uy*st_bwd.uy + st_bwd.uz*st_bwd.uz);
        st_bwd.ux *= rn; st_bwd.uy *= rn; st_bwd.uz *= rn;
        st_bwd.path += h;

        float r2 = (st_bwd.x - cal.xb)*(st_bwd.x - cal.xb) + (st_bwd.y - cal.yb)*(st_bwd.y - cal.yb);
        if (st_bwd.z < 200.0f) {
            if (r2 < best_r2) { best_r2 = r2; best_st = st_bwd; }
            else { best_st = st_bwd; crossed_min = true; break; }
        }
        if (st_bwd.z < -60.0f) break;
    }

    float ux_fwd = -best_st.ux, uy_fwd = -best_st.uy, uz_fwd = -best_st.uz;
    float ds = 0.0f;
    if (!crossed_min) {
        float ut2 = ux_fwd*ux_fwd + uy_fwd*uy_fwd;
        ds = (ut2 > 1e-6f) ? -((best_st.x - cal.xb)*ux_fwd + (best_st.y - cal.yb)*uy_fwd) / ut2 : 0.0f;
        ds = fmaxf(-2.0f, fminf(2.0f, ds));
    }

    fc.vx = best_st.x + ds * ux_fwd;
    fc.vy = best_st.y + ds * uy_fwd;
    fc.vz = best_st.z + ds * uz_fwd;
    fc.px = p * ux_fwd;
    fc.py = p * uy_fwd;
    fc.pz = p * uz_fwd;
    fc.p  = p;
    fc.q  = q;
    fc.chi2 = (float)to.chi2;
    fc.ndf  = (int16_t)to.ndf;
    fc.path_vtx_dc1 = best_st.path - ds;
    if (fabsf(fc.vz) > 100.0f) return;

    // 3) Exact DC R1 (L6), R2 (L18), R3 (L36) trajectory planes & exact wire-trapezoid fiducial edge!
    int nM = fc.n_meas;
    float dpath0 = (float)to.dpath0;
    const int target_lay0[3] = {5, 17, 35};
    for (int r = 0; r < 3; ++r) {
        int lay0 = target_lay0[r];
        // Find measured hit closest to lay0
        int best_k = 0, best_dl = 99;
        for (int k = 0; k < nM; ++k) {
            int dl = abs((int)fc.hit_lay[k] - lay0);
            if (dl < best_dl) { best_dl = dl; best_k = k; }
        }
        float z_k   = cal.dc_wires[(sec0 * 36 + fc.hit_lay[best_k]) * 112 + fc.hit_wire[best_k]].z0;
        float z_tgt = cal.dc_wires[(sec0 * 36 + lay0) * 112 + 0].z0;
        float dz = z_tgt - z_k;
        float txp = to.traj_x[best_k] + to.traj_tx[best_k] * dz;
        float typ = to.traj_y[best_k] + to.traj_ty[best_k] * dz;
        float tzp = z_tgt;
        float lx, ly, lz, lcx, lcy, lcz;
        tilted_to_lab(sec, txp, typ, tzp, lx, ly, lz);
        float nt = rsqrtf(1.0f + to.traj_tx[best_k]*to.traj_tx[best_k] + to.traj_ty[best_k]*to.traj_ty[best_k]);
        tilted_to_lab(sec, to.traj_tx[best_k]*nt, to.traj_ty[best_k]*nt, nt, lcx, lcy, lcz);
        fc.dc_x[r] = lx; fc.dc_y[r] = ly; fc.dc_z[r] = lz;
        fc.dc_cx[r] = lcx; fc.dc_cy[r] = lcy; fc.dc_cz[r] = lcz;
        fc.dc_path[r] = fc.path_vtx_dc1 + (to.traj_path[best_k] - dpath0) + dz / nt;
        fc.dc_edge[r] = dc_tilted_edge(r, txp, typ);
    }

    // 4) Extrapolate straight from last DC layer to FTOF 1A/1B/2 & PCAL/ECIN/ECOUT!
    // FIX v2.0: subtract dpath0 (~250 cm backward sweep) from to.path_dc!!
    float lxf, lyf, lzf, uxf, uyf, uzf;
    tilted_to_lab(sec, (float)to.xf, (float)to.yf, (float)to.zf, lxf, lyf, lzf);
    float nf = rsqrtf(1.0f + (float)(to.txf*to.txf + to.tyf*to.tyf));
    tilted_to_lab(sec, (float)to.txf * nf, (float)to.tyf * nf, nf, uxf, uyf, uzf);
    float path_dc_end = fc.path_vtx_dc1 + (float)(to.path_dc - to.dpath0);

    auto intersect_plane = [&](float px, float py, float pz, float nx, float ny, float nz, int slot) {
        float denom = uxf*nx + uyf*ny + uzf*nz;
        if (fabsf(denom) < 1e-5f) { fc.det_ok[slot] = 0; return; }
        float t = ((px - lxf)*nx + (py - lyf)*ny + (pz - lzf)*nz) / denom;
        if (t < -50.0f || t > 400.0f) { fc.det_ok[slot] = 0; return; }
        fc.det_x[slot] = lxf + t * uxf;
        fc.det_y[slot] = lyf + t * uyf;
        fc.det_z[slot] = lzf + t * uzf;
        fc.det_path[slot] = path_dc_end + t;
        fc.det_ok[slot] = 1;
    };

    const int ftof_rep[3] = {0, 23, 85};
    // Exact FTOFFactory front-face -> paddle-center shift along outward panel normal (+5.05 cm)
    const float ftof_dn[3] = {2.5f, 5.05f, 2.5f};
    for (int pan = 0; pan < 3; ++pan) {
        const FTOFPaddleCalib& fp = cal.ftof[sec0 * 90 + ftof_rep[pan]];
        float dn = ftof_dn[pan];
        intersect_plane(fp.cx + dn*fp.nx, fp.cy + dn*fp.ny, fp.cz + dn*fp.nz, fp.nx, fp.ny, fp.nz, pan);
    }
    for (int c = 0; c < 3; ++c) {
        const ECALPlane& ep = cal.ec_planes[sec0 * 3 + c];
        intersect_plane(ep.px, ep.py, ep.pz, ep.nx, ep.ny, ep.nz, 3 + c);
    }
    fc.det_x[6] = fc.vx + 175.0f * ux_fwd;
    fc.det_y[6] = fc.vy + 175.0f * uy_fwd;
    fc.det_z[6] = fc.vz + 175.0f * uz_fwd;
    fc.det_path[6] = 175.0f;
    fc.det_ok[6] = 1;

    fc.valid = 1;
}

void launch_dc_segments_and_combos(
    const RawEventBatch& d_raw, const CalibDev& cal,
    DCSegment* d_segs, int32_t* d_nseg,
    float* d_combo_feats, DCComboMeta* d_combo_meta,
    int32_t* d_sec_combos, int32_t* d_sec_ncombos,
    int32_t* d_ncombos, int max_combos, cudaStream_t stream)
{
    int n_blocks = d_raw.n_events * 6;
    if (n_blocks <= 0) return;
    cudaMemsetAsync(d_ncombos, 0, sizeof(int32_t), stream);
    k_dc_segments_and_combos<<<n_blocks, 128, 0, stream>>>(
        d_raw, cal, d_segs, d_nseg, d_combo_feats, d_combo_meta,
        d_sec_combos, d_sec_ncombos, d_ncombos, max_combos);
}

void launch_dc_apply_fixer(
    int n_combos, const DCComboMeta* d_combo_meta,
    const float* d_fixed_feats, float* d_combo_feats, cudaStream_t stream)
{
    if (n_combos <= 0) return;
    k_dc_apply_fixer<<<(n_combos + 127) / 128, 128, 0, stream>>>(
        n_combos, d_combo_meta, d_fixed_feats, d_combo_feats);
}

void launch_dc_select_and_seed_hb(
    const RawEventBatch& d_raw, const MagFieldDev& mf, const CalibDev& cal,
    const DCSegment* d_segs, const int32_t* d_nseg,
    const DCComboMeta* d_combo_meta, const int32_t* d_sec_combos, const int32_t* d_sec_ncombos,
    const float* d_cls_probs, const int8_t* d_cls_out, int n_combos,
    DCTrackInput* d_hb_in, FDTrackCand* d_fd_trks, int32_t* d_n_fd_trks,
    int32_t* d_ev_fd_ids, int32_t* d_ev_n_fd,
    int max_fd_trks, cudaStream_t stream)
{
    cudaMemsetAsync(d_n_fd_trks, 0, sizeof(int32_t), stream);
    cudaMemsetAsync(d_ev_n_fd, 0, d_raw.n_events * sizeof(int32_t), stream);
    if (n_combos <= 0) return;
    k_dc_select_and_seed_hb<<<(n_combos + 127) / 128, 128, 0, stream>>>(
        d_raw, mf, cal, d_segs, d_nseg, d_combo_meta, d_sec_combos, d_sec_ncombos,
        d_cls_probs, d_cls_out, n_combos, d_hb_in, d_fd_trks, d_n_fd_trks,
        d_ev_fd_ids, d_ev_n_fd, max_fd_trks);
}

void launch_dc_prep_tbt(
    const RawEventBatch& d_raw, const MagFieldDev& mf, const CalibDev& cal,
    int n_hb, const DCTrackInput* d_hb_in, const DCTrackOutput* d_hb_out,
    FDTrackCand* d_fd_trks, DCTrackInput* d_tb_in, int32_t* d_tb_map, int32_t* d_n_tb,
    cudaStream_t stream)
{
    cudaMemsetAsync(d_n_tb, 0, sizeof(int32_t), stream);
    if (n_hb <= 0) return;
    k_dc_prep_tbt<<<(n_hb + 127) / 128, 128, 0, stream>>>(
        d_raw, mf, cal, n_hb, d_hb_in, d_hb_out, d_fd_trks, d_tb_in, d_tb_map, d_n_tb);
}

void launch_dc_swim_surfaces(
    const MagFieldDev& mf, const CalibDev& cal,
    int n_tb, const int32_t* d_tb_map, const DCTrackOutput* d_tb_out,
    FDTrackCand* d_fd_trks, cudaStream_t stream)
{
    if (n_tb <= 0) return;
    k_dc_swim_surfaces<<<(n_tb + 127) / 128, 128, 0, stream>>>(
        mf, cal, n_tb, d_tb_map, d_tb_out, d_fd_trks);
}

} // namespace clas12gpu
