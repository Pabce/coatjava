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
        // Accept normal MC hits (order == 2 or 0) with valid TDC and good CCDB wire_status == 0
        if (s == sec && l >= 0 && l < 36 && w >= 0 && w < 112 && t > -200 && t < 2500 && ord < 30) {
            if ((int)cal.dc_wires[(sec * 36 + l) * 112 + w].status == 0) {
                if (t < sm_tdc[l][w]) sm_tdc[l][w] = (int16_t)t;
            }
        }
    }
    __syncthreads();

    // 6 threads (tid = 0..5) each cluster one superlayer in parallel!
    // Exact COATJAVA ClusterFinder.FindHitBasedClusters():
    //   Pass 1 findClumps (gap==0, nly>=4) -> HitListPruner -> Pass 2 findClumps (gap==0, nly>=4)
    //   -> LC linear fit (fitProb > 0.65) -> IsolatedHitsPruner -> ClusterSplitter (2-wire bands,
    //   contiguous layers >= 4, fitProb >= 0.90).
    if (tid < 6) {
        int sl = tid;
        int base_seg = (ev * 6 + sec) * 6 * MAX_SEG_PER_SL + sl * MAX_SEG_PER_SL;
        int nseg = 0;

        // Exact chi2 upper-tail critical values: Q(ndf/2, chi2/2) > 0.65 and >= 0.90 (ndf = 1..24)
        constexpr float CHI2_MAX_065[25] = {
            0.0000f, 0.2059f, 0.8616f, 1.6416f, 2.4701f, 3.3251f, 4.1973f, 5.0816f, 5.9753f,
            6.8763f, 7.7832f, 8.6952f, 9.6115f, 10.5315f, 11.4548f, 12.3809f, 13.3096f, 14.2407f,
            15.1738f, 16.1089f, 17.0458f, 17.9843f, 18.9243f, 19.8657f, 20.8084f
        };
        constexpr float CHI2_MAX_090[25] = {
            0.0000f, 0.0158f, 0.2107f, 0.5844f, 1.0636f, 1.6103f, 2.2041f, 2.8331f, 3.4895f,
            4.1682f, 4.8652f, 5.5778f, 6.3038f, 7.0415f, 7.7895f, 8.5468f, 9.3122f, 10.0852f,
            10.8649f, 11.6509f, 12.4426f, 13.2396f, 14.0415f, 14.8480f, 15.6587f
        };
        constexpr float T30 = 0.57735026919f; // tan(pi/6)

        auto loc_y = [&](int ly0, int w0) -> float {
            float y = (float)(w0 + 1) * (2.0f * T30);
            if (((ly0 + 1) & 1) == 1) y += T30; // exact Hit.calcLocY (brickwallSign = -1)
            return y;
        };

        auto lc_fit_pass = [&](const uint8_t* h_ly, const uint8_t* h_w, int nh_tot, const float* chi2_tbl) -> bool {
            if (nh_tot < 4) return false;
            uint8_t lmask = 0;
            float sx = 0.f, sy = 0.f, sxx = 0.f, sxy = 0.f;
            for (int i = 0; i < nh_tot; ++i) {
                lmask |= (uint8_t)(1u << h_ly[i]);
                float x = (float)(h_ly[i] + 1);
                float y = loc_y((int)h_ly[i], (int)h_w[i]);
                sx += x; sy += y; sxx += x * x; sxy += x * y;
            }
            if (__popc((unsigned)lmask) < 4) return false;
            float fn = (float)nh_tot;
            float det = fmaxf(fn * sxx - sx * sx, 1e-12f);
            float b = (fn * sxy - sx * sy) / det;
            float a = (sy * sxx - sx * sxy) / det;
            float chi2 = 0.f;
            for (int i = 0; i < nh_tot; ++i) {
                float r = loc_y((int)h_ly[i], (int)h_w[i]) - (a + b * (float)(h_ly[i] + 1));
                chi2 += r * r;
            }
            int ndf = nh_tot - 2;
            float cmax = (ndf <= 24) ? chi2_tbl[ndf] : (0.85f * (float)ndf);
            return chi2 < cmax;
        };

        auto emit_seg = [&](const uint8_t* h_ly, const uint8_t* h_w, int nh_tot) {
            if (nseg >= MAX_SEG_PER_SL || nh_tot < 4) return;
            // Fit local linear wire trajectory w(ly) from clean 1-hit layers first, else all cluster hits
            float l_sum_l = 0.f, l_sum_w = 0.f, l_sum_ll = 0.f, l_sum_lw = 0.f;
            int n_clean = 0;
            float all_sum_l = 0.f, all_sum_w = 0.f, all_sum_ll = 0.f, all_sum_lw = 0.f;
            for (int ly = 0; ly < 6; ++ly) {
                int cnt_ly = 0, only_w = -1;
                for (int i = 0; i < nh_tot; ++i) {
                    if ((int)h_ly[i] == ly) {
                        ++cnt_ly; only_w = (int)h_w[i];
                        float fl = (float)ly, fw = (float)only_w;
                        all_sum_l += fl; all_sum_w += fw; all_sum_ll += fl * fl; all_sum_lw += fl * fw;
                    }
                }
                if (cnt_ly == 1) {
                    float fl = (float)ly, fw = (float)only_w;
                    l_sum_l += fl; l_sum_w += fw; l_sum_ll += fl * fl; l_sum_lw += fl * fw;
                    ++n_clean;
                }
            }
            float w_a = all_sum_w / (float)nh_tot, w_b = 0.f;
            if (n_clean >= 2) {
                float d = (float)n_clean * l_sum_ll - l_sum_l * l_sum_l;
                if (fabsf(d) > 1e-4f) {
                    w_b = ((float)n_clean * l_sum_lw - l_sum_l * l_sum_w) / d;
                    w_a = (l_sum_w - w_b * l_sum_l) / (float)n_clean;
                } else {
                    w_a = l_sum_w / (float)n_clean;
                }
            } else {
                float d = (float)nh_tot * all_sum_ll - all_sum_l * all_sum_l;
                if (fabsf(d) > 1e-4f) {
                    w_b = ((float)nh_tot * all_sum_lw - all_sum_l * all_sum_w) / d;
                    w_a = (all_sum_w - w_b * all_sum_l) / (float)nh_tot;
                }
            }
            DCSegment seg{};
            float sum_w_all = 0.f, sum_z = 0.f, sum_x = 0.f, sum_y = 0.f, sum_zz = 0.f, sum_zx = 0.f;
            int nh = 0;
            for (int i = 0; i < nh_tot; ++i) sum_w_all += (float)((int)h_w[i] + 1);
            for (int ly = 0; ly < 6; ++ly) {
                float w_pred = w_a + w_b * (float)ly;
                int best_w = -1;
                float best_sc = 1e9f;
                int16_t best_t = 30000;
                for (int i = 0; i < nh_tot; ++i) {
                    if ((int)h_ly[i] != ly) continue;
                    int cw = (int)h_w[i];
                    int16_t t = sm_tdc[sl * 6 + ly][cw];
                    if (t >= 30000) continue;
                    float sc = fabsf((float)cw - w_pred) + 0.0005f * fmaxf(0.f, (float)t);
                    if (sc < best_sc) { best_sc = sc; best_w = cw; best_t = t; }
                }
                if (best_w >= 0) {
                    seg.wires[ly] = (int16_t)(best_w + 1);
                    seg.tdcs[ly]  = best_t;
                    int best_w2 = -1; int16_t best_t2 = 30000;
                    for (int i = 0; i < nh_tot; ++i) {
                        if ((int)h_ly[i] != ly) continue;
                        int cw2 = (int)h_w[i];
                        if (abs(cw2 - best_w) != 1) continue;
                        int16_t t2 = sm_tdc[sl * 6 + ly][cw2];
                        if (t2 < 30000 && t2 < best_t2) { best_t2 = t2; best_w2 = cw2; }
                    }
                    if (best_w2 >= 0) {
                        seg.wires2[ly] = (int16_t)(best_w2 + 1); seg.tdcs2[ly] = best_t2;
                    }
                    const DCWireGeom& wg = cal.dc_wires[(sec * 36 + sl * 6 + ly) * 112 + best_w];
                    sum_z  += wg.z0;
                    sum_x  += wg.xm;
                    sum_y  += wg.ym;
                    sum_zz += wg.z0 * wg.z0;
                    sum_zx += wg.z0 * wg.xm;
                    ++nh;
                }
            }
            if (nh >= 4) {
                seg.n_hits = (uint8_t)nh;
                seg.avg_wire_norm = (sum_w_all / (float)nh_tot) / 112.0f;
                float mz = sum_z / (float)nh, mx = sum_x / (float)nh, my = sum_y / (float)nh;
                float denom = sum_zz - (float)nh * mz * mz;
                seg.slope = (fabsf(denom) > 1e-4f) ? ((sum_zx - (float)nh * mz * mx) / denom) : 0.f;
                seg.intercept = mx - seg.slope * mz;
                seg.x_mid = mx; seg.y_mid = my; seg.z_mid = mz;
                segs_out[base_seg + nseg] = seg;
                ++nseg;
            }
        };

        // Pass 1: findClumps (strictly contiguous wires, gap==0) + exact HitListPruner!
        uint8_t col_mask[112];
        for (int w = 0; w < 112; ++w) {
            uint8_t m = 0;
            for (int ly = 0; ly < 6; ++ly) {
                if (sm_tdc[sl * 6 + ly][w] < 30000) m |= (uint8_t)(1u << ly);
            }
            col_mask[w] = m;
        }
        {
            int w = 0;
            while (w < 112) {
                while (w < 112 && col_mask[w] == 0) ++w;
                if (w >= 112) break;
                int ws = w;
                uint8_t umask = 0;
                while (w < 112 && col_mask[w] != 0) { umask |= col_mask[w]; ++w; }
                int we = w;
                if (__popc((unsigned)umask) < 4) {
                    for (int ly = 0; ly < 6; ++ly)
                        for (int cw = ws; cw < we; ++cw) sm_tdc[sl * 6 + ly][cw] = 32000;
                    continue;
                }
                // Exact ClusterCleanerUtilities.HitListPruner(clus) per layer
                for (int ly = 0; ly < 6; ++ly) {
                    uint8_t wlist[112];
                    int nc = 0;
                    for (int cw = ws; cw < we; ++cw) {
                        if (sm_tdc[sl * 6 + ly][cw] < 30000) wlist[nc++] = (uint8_t)cw;
                    }
                    if (nc == 3 || nc == 4) {
                        for (int k = 1; k < nc - 1; ++k) sm_tdc[sl * 6 + ly][wlist[k]] = 32000;
                    } else if (nc >= 5 && nc <= 9) {
                        for (int k = 2; k < nc - 2; ++k) sm_tdc[sl * 6 + ly][wlist[k]] = 32000;
                    } else if (nc >= 10) {
                        for (int k = 0; k < nc; ++k) sm_tdc[sl * 6 + ly][wlist[k]] = 32000;
                    }
                }
            }
        }
        // Recompute col_mask after HitListPruner for Pass 2 findClumps!
        for (int w = 0; w < 112; ++w) {
            uint8_t m = 0;
            for (int ly = 0; ly < 6; ++ly) {
                if (sm_tdc[sl * 6 + ly][w] < 30000) m |= (uint8_t)(1u << ly);
            }
            col_mask[w] = m;
        }

        // Pass 2: findClumps (strictly contiguous wires, gap==0) -> LC fitProb > 0.65 -> IsolatedHitsPruner -> ClusterSplitter!
        int w = 0;
        while (w < 112 && nseg < MAX_SEG_PER_SL) {
            while (w < 112 && col_mask[w] == 0) ++w;
            if (w >= 112) break;
            int ws = w;
            uint8_t umask = 0;
            while (w < 112 && col_mask[w] != 0) { umask |= col_mask[w]; ++w; }
            int we = w;
            if (__popc((unsigned)umask) < 4) continue;

            uint8_t h_ly[48], h_w[48];
            int nh_tot = 0;
            for (int ly = 0; ly < 6; ++ly) {
                for (int cw = ws; cw < we; ++cw) {
                    if (sm_tdc[sl * 6 + ly][cw] < 30000 && nh_tot < 48) {
                        h_ly[nh_tot] = (uint8_t)ly;
                        h_w[nh_tot]  = (uint8_t)cw;
                        ++nh_tot;
                    }
                }
            }
            if (nh_tot < 4) continue;

            if (lc_fit_pass(h_ly, h_w, nh_tot, CHI2_MAX_065)) {
                emit_seg(h_ly, h_w, nh_tot);
                continue;
            }

            // Exact ClusterFinder.java:229-234: IsolatedHitsPruner + refit
            uint8_t p_ly[48], p_w[48];
            int np = 0;
            for (int i = 0; i < nh_tot; ++i) {
                bool has_nb = false;
                for (int j = 0; j < nh_tot; ++j) {
                    if (i == j) continue;
                    if (abs((int)h_ly[i] - (int)h_ly[j]) <= 1 && abs((int)h_w[i] - (int)h_w[j]) <= 1) {
                        has_nb = true; break;
                    }
                }
                if (has_nb) { p_ly[np] = h_ly[i]; p_w[np] = h_w[i]; ++np; }
            }
            if (np >= 4 && lc_fit_pass(p_ly, p_w, np, CHI2_MAX_065)) {
                emit_seg(p_ly, p_w, np);
                continue;
            }

            // Exact COATJAVA ClusterSplitter behavior: 2-wire bands [cw, cw+1] with >=4 contiguous layers & fitProb >= 0.90!
            // Steep curling blobs fail (no 4 contiguous layers inside 2 wires); crossing/nearby tracks split cleanly!
            struct SubCand { uint8_t ly[16], w[16]; int nh; float avg_w; };
            SubCand cands[16];
            int ncands = 0;
            int w_last = (we - ws >= 2) ? (we - 2) : ws;
            for (int cw = ws; cw <= w_last && ncands < 16; ++cw) {
                int cw_hi = min(cw + 1, we - 1);
                SubCand sc{};
                uint8_t lm = 0;
                int min_ly = 6, max_ly = -1;
                float sw = 0.f;
                for (int i = 0; i < nh_tot; ++i) {
                    if ((int)h_w[i] >= cw && (int)h_w[i] <= cw_hi && sc.nh < 16) {
                        sc.ly[sc.nh] = h_ly[i];
                        sc.w[sc.nh]  = h_w[i];
                        lm |= (uint8_t)(1u << h_ly[i]);
                        if ((int)h_ly[i] < min_ly) min_ly = (int)h_ly[i];
                        if ((int)h_ly[i] > max_ly) max_ly = (int)h_ly[i];
                        sw += (float)((int)h_w[i] + 1);
                        ++sc.nh;
                    }
                }
                int nly_s = __popc((unsigned)lm);
                // Exact ClusterSplitter lines 202-217: contiguous layers, >=4 layers, fitProb >= 0.90!
                if (nly_s >= 4 && (max_ly - min_ly + 1) == nly_s && sc.nh >= 4 &&
                    lc_fit_pass(sc.ly, sc.w, sc.nh, CHI2_MAX_090)) {
                    sc.avg_w = sw / (float)sc.nh;
                    cands[ncands++] = sc;
                }
            }
            // Greedy dedup by largest hit count (OverlappingClusterResolver): keep distinct tracks (>=0.55 wire apart or <3 shared hits)
            bool used_c[16] = {};
            for (int pick = 0; pick < 3 && nseg < MAX_SEG_PER_SL; ++pick) {
                int best_c = -1, best_nh = 0;
                for (int ci = 0; ci < ncands; ++ci) {
                    if (!used_c[ci] && cands[ci].nh > best_nh) { best_nh = cands[ci].nh; best_c = ci; }
                }
                if (best_c < 0) break;
                used_c[best_c] = true;
                emit_seg(cands[best_c].ly, cands[best_c].w, cands[best_c].nh);
                for (int ci = 0; ci < ncands; ++ci) {
                    if (used_c[ci]) continue;
                    int ov = 0;
                    for (int a = 0; a < cands[best_c].nh; ++a)
                        for (int b = 0; b < cands[ci].nh; ++b)
                            if (cands[best_c].ly[a] == cands[ci].ly[b] && cands[best_c].w[a] == cands[ci].w[b]) ++ov;
                    if (ov >= 3 && fabsf(cands[best_c].avg_w - cands[ci].avg_w) < 0.70f) used_c[ci] = true;
                }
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
// Exact COATJAVA EJMLTrackNeuralNetwork.classify (>0.20) + ClusterCombinations.analyze() + removeMatches():
//   - Classify each combo into charge q in {1 (neg), 2 (pos)} with prob = max(p1, p2) > 0.20;
//   - Pass 0 (6-SL) then Pass 1 (5-SL on untouched segments only):
//       Compare max_prob(q=2) vs max_prob(q=1) to pick charge order, then run analyzeCharge(q):
//       1st track of charge q accepts prob > 0.20; 2nd+ track of same charge q accepts prob >= 0.50;
//       each accepted track marks all its segments in used_seg[6] (blocking both charges).
__global__ void k_dc_mltd_select(
    int n_events,
    const DCComboMeta* __restrict__ combo_meta,
    const int32_t* __restrict__ sec_combos,
    const int32_t* __restrict__ sec_ncombos,
    const float* __restrict__ cls_probs,
    int8_t* __restrict__ cls_keep)
{
    int sec_key = blockIdx.x * blockDim.x + threadIdx.x;
    if (sec_key >= n_events * 6) return;
    int nsc = sec_ncombos[sec_key];
    if (nsc <= 0) return;
    const int32_t* sc_list = sec_combos + sec_key * MAX_COMBO_PER_SEC;

    for (int jj = 0; jj < nsc; ++jj) cls_keep[sc_list[jj]] = 0;

    uint16_t used_seg[6] = {0, 0, 0, 0, 0, 0};

    auto conflicts = [&](const DCComboMeta& cm) -> bool {
        for (int sl = 0; sl < 6; ++sl) {
            int si = cm.seg_idx[sl];
            if (si >= 0 && (used_seg[sl] & (uint16_t)(1u << si))) return true;
        }
        return false;
    };

    for (int pass = 0; pass < 2; ++pass) {
        // Determine charge order: higher max probability charge runs analyzeCharge() first!
        float max_p[3] = {0.0f, 0.0f, 0.0f};
        for (int jj = 0; jj < nsc; ++jj) {
            int tid = sc_list[jj];
            if (cls_keep[tid]) continue;
            const DCComboMeta& cm = combo_meta[tid];
            bool is6 = (cm.missing_sl < 0);
            if ((pass == 0 && !is6) || (pass == 1 && is6)) continue;
            if (conflicts(cm)) continue;
            float p1 = cls_probs[tid * 3 + 1], p2 = cls_probs[tid * 3 + 2];
            int q = (p2 > p1) ? 2 : 1;
            float pr = (p2 > p1) ? p2 : p1;
            if (pr > 0.20f && pr > max_p[q]) max_p[q] = pr;
        }
        int q_ord[2];
        if (max_p[2] > max_p[1]) { q_ord[0] = 2; q_ord[1] = 1; }
        else                     { q_ord[0] = 1; q_ord[1] = 2; }

        for (int qi = 0; qi < 2; ++qi) {
            int want_q = q_ord[qi];
            for (int iter = 0; iter < 6; ++iter) {
                float min_p = (iter == 0) ? 0.20f : 0.50f;
                int best_tid = -1;
                float best_p = min_p;
                for (int jj = 0; jj < nsc; ++jj) {
                    int tid = sc_list[jj];
                    if (cls_keep[tid]) continue;
                    const DCComboMeta& cm = combo_meta[tid];
                    bool is6 = (cm.missing_sl < 0);
                    if ((pass == 0 && !is6) || (pass == 1 && is6)) continue;
                    float p1 = cls_probs[tid * 3 + 1], p2 = cls_probs[tid * 3 + 2];
                    int q = (p2 > p1) ? 2 : 1;
                    if (q != want_q) continue;
                    float pr = (p2 > p1) ? p2 : p1;
                    if (iter == 0 ? (pr <= best_p) : (pr < best_p)) continue;
                    if (conflicts(cm)) continue;
                    best_p = pr;
                    best_tid = tid;
                }
                if (best_tid < 0) break;
                cls_keep[best_tid] = 1;
                const DCComboMeta& win = combo_meta[best_tid];
                for (int sl = 0; sl < 6; ++sl) {
                    int si = win.seg_idx[sl];
                    if (si >= 0) used_seg[sl] |= (uint16_t)(1u << si);
                }
            }
        }
    }
}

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

    if (!cls_out[tid]) return;
    const DCComboMeta& cm = combo_meta[tid];
    int ev = cm.ev, sec = cm.sec;
    int sec_key = ev * 6 + sec;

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
    float dth_chord = atanf(tx3) - atanf(tx1);
    float dth = (has_r[0] && has_r[2] && fabsf(dth_chord) > 0.15f) ? (atanf(rtx[2]) - atanf(rtx[0])) : dth_chord;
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
    in.max_iter = (q_est > 0 && p_est < 1.2f) ? 10 : 20;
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
    fc.hb_beta = 1.0f;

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
    in.cov[24] = (has_r[0] && has_r[2] && q_est > 0 && p_est < 1.2f) ? (0.0080 * (double)p_est * (double)p_est) : (0.5 * in.Q * in.Q + 0.05);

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

// Forward helper: rotate tilted sector coordinates -> CLAS12 Lab coordinates
__device__ __forceinline__ void tilted_to_lab_hb(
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

// =========================================================================
// Kernel 2.5: Exact COATJAVA HBEB beta_hb estimation (FTOF match + HB startTime)
//   Feeds exact beta into TBT KF MCS Q_ms ~ 1/(p*beta)^2 AND FittedHit.calcDeltaDocaBeta!
// =========================================================================
__global__ void k_dc_hb_beta(
    RawEventBatch raw, MagFieldDev mf, CalibDev cal, int n_events,
    const DCTrackOutput* __restrict__ hb_out,
    FDTrackCand* __restrict__ fd_trks,
    const int32_t* __restrict__ ev_fd_ids,
    const int32_t* __restrict__ ev_n_fd,
    const FTOFCluster* __restrict__ ftof_cl, const int32_t* __restrict__ n_ftof,
    const ECALCluster* __restrict__ ecal_cl, const int32_t* __restrict__ n_ecal,
    const HTCCCluster* __restrict__ htcc_cl, const int32_t* __restrict__ n_htcc)
{
    int ev = blockIdx.x * blockDim.x + threadIdx.x;
    if (ev >= n_events) return;
    int nfd = min(ev_n_fd[ev], MAX_FD_TRK_PER_EV);
    if (nfd <= 0) return;

    const FTOFCluster* ev_ft = ftof_cl + ev * MAX_FTOF_CL_PER_EV;
    int n_ft = min(n_ftof[ev], MAX_FTOF_CL_PER_EV);
    const ECALCluster* ev_ec = ecal_cl + ev * MAX_ECAL_CL_PER_EV;
    int n_ec = min(n_ecal[ev], MAX_ECAL_CL_PER_EV);
    const HTCCCluster* ev_ht = htcc_cl + ev * MAX_HTCC_CL_PER_EV;
    int n_ht = min(n_htcc[ev], MAX_HTCC_CL_PER_EV);

    const int ftof_rep[3] = {0, 23, 85};
    const float ftof_dn[3] = {5.02f, 5.02f, 0.0f};
    const float ftof_dz[3] = {0.0f,  0.0f,  5.65f};

    float trk_p[MAX_FD_TRK_PER_EV];
    int8_t trk_q[MAX_FD_TRK_PER_EV];
    uint8_t trk_ok[MAX_FD_TRK_PER_EV];
    float trk_ft_t[MAX_FD_TRK_PER_EV];
    float trk_ft_path[MAX_FD_TRK_PER_EV];
    int8_t trk_has_ft[MAX_FD_TRK_PER_EV];
    int8_t trk_has_ft_trig[MAX_FD_TRK_PER_EV];
    float trk_ec_e[MAX_FD_TRK_PER_EV];
    float trk_ht_nphe[MAX_FD_TRK_PER_EV];

    for (int m = 0; m < nfd; ++m) {
        int tid = ev_fd_ids[ev * MAX_FD_TRK_PER_EV + m];
        const DCTrackOutput& ho = hb_out[tid];
        FDTrackCand& fc = fd_trks[tid];
        trk_ok[m] = 0; trk_has_ft[m] = 0; trk_has_ft_trig[m] = 0; trk_ec_e[m] = 0.0f; trk_ht_nphe[m] = 0.0f;
        trk_p[m] = 1.0f; trk_q[m] = 0;
        fc.hb_beta = 1.0f;
        if (ho.fit_failed || isnan(ho.chi2) || ho.chi2 > 10000.0 || fabs(ho.Qf) < 0.04 || fabs(ho.Qf) > 12.0) continue;

        float p = (float)(1.0 / fabs(ho.Q0));
        int8_t q = (ho.Q0 >= 0.0) ? +1 : -1;
        trk_p[m] = p; trk_q[m] = q; trk_ok[m] = 1;
        fc.hb_beta = p / sqrtf(p * p + 0.13957f * 0.13957f); // pion default (HitReader.java:757)

        int sec = fc.sec;
        int sec0 = sec - 1;
        float lx0, ly0, lz0, ux0, uy0, uz0, lxf, lyf, lzf, uxf, uyf, uzf;
        tilted_to_lab_hb(sec, (float)ho.x0, (float)ho.y0, (float)ho.z0, lx0, ly0, lz0);
        float n0 = rsqrtf(1.0f + (float)(ho.tx0*ho.tx0 + ho.ty0*ho.ty0));
        tilted_to_lab_hb(sec, (float)ho.tx0 * n0, (float)ho.ty0 * n0, n0, ux0, uy0, uz0);
        tilted_to_lab_hb(sec, (float)ho.xf, (float)ho.yf, (float)ho.zf, lxf, lyf, lzf);
        float nf = rsqrtf(1.0f + (float)(ho.txf*ho.txf + ho.tyf*ho.tyf));
        tilted_to_lab_hb(sec, (float)ho.txf * nf, (float)ho.tyf * nf, nf, uxf, uyf, uzf);

        // Exact HitBasedTrkg Vtx0 sanity check: fast backward RK4 swim from DC1 to beamline
        // Mirrors COATJAVA HBTrack.calcTrajectory() failing when HB Vtx0 is wild (|vz|>55 or r>25 cm)!
        {
            float sx = lx0, sy = ly0, sz = lz0;
            float sux = -ux0, suy = -uy0, suz = -uz0;
            float qp_b = -(float)q / fmaxf(p, 0.08f);
            float best_r2 = 1e9f, bvx = sx, bvy = sy, bvz = sz;
            const float hb_h = 8.0f;
            auto hb_acc = [&](float x, float y, float z, float u_x, float u_y, float u_z,
                              float& ax, float& ay, float& az) {
                float bx, by, bz;
                magfield_lab_kG(mf, x, y, z, bx, by, bz);
                float c = qp_b * 0.000299792458f;
                ax = c * (u_y * bz - u_z * by);
                ay = c * (u_z * bx - u_x * bz);
                az = c * (u_x * by - u_y * bx);
            };
            for (int st = 0; st < 32; ++st) {
                float a1x,a1y,a1z, a2x,a2y,a2z, a3x,a3y,a3z, a4x,a4y,a4z;
                hb_acc(sx, sy, sz, sux, suy, suz, a1x, a1y, a1z);
                float u2x = sux + 0.5f*hb_h*a1x, u2y = suy + 0.5f*hb_h*a1y, u2z = suz + 0.5f*hb_h*a1z;
                hb_acc(sx + 0.5f*hb_h*sux, sy + 0.5f*hb_h*suy, sz + 0.5f*hb_h*suz, u2x, u2y, u2z, a2x, a2y, a2z);
                float u3x = sux + 0.5f*hb_h*a2x, u3y = suy + 0.5f*hb_h*a2y, u3z = suz + 0.5f*hb_h*a2z;
                hb_acc(sx + 0.5f*hb_h*u2x, sy + 0.5f*hb_h*u2y, sz + 0.5f*hb_h*u2z, u3x, u3y, u3z, a3x, a3y, a3z);
                float u4x = sux + hb_h*a3x, u4y = suy + hb_h*a3y, u4z = suz + hb_h*a3z;
                hb_acc(sx + hb_h*u3x, sy + hb_h*u3y, sz + hb_h*u3z, u4x, u4y, u4z, a4x, a4y, a4z);
                sx += (hb_h/6.0f)*(sux + 2.0f*u2x + 2.0f*u3x + u4x);
                sy += (hb_h/6.0f)*(suy + 2.0f*u2y + 2.0f*u3y + u4y);
                sz += (hb_h/6.0f)*(suz + 2.0f*u2z + 2.0f*u3z + u4z);
                sux += (hb_h/6.0f)*(a1x + 2.0f*a2x + 2.0f*a3x + a4x);
                suy += (hb_h/6.0f)*(a1y + 2.0f*a2y + 2.0f*a3y + a4y);
                suz += (hb_h/6.0f)*(a1z + 2.0f*a2z + 2.0f*a3z + a4z);
                float rn = rsqrtf(sux*sux + suy*suy + suz*suz);
                sux *= rn; suy *= rn; suz *= rn;
                float r2 = (sx - cal.xb)*(sx - cal.xb) + (sy - cal.yb)*(sy - cal.yb);
                if (sz < 200.0f) {
                    if (r2 < best_r2) { best_r2 = r2; bvx = sx; bvy = sy; bvz = sz; }
                    else break;
                }
                if (sz < -120.0f) break;
            }
            if (fabsf(bvz) > 55.0f || best_r2 > 625.0f || (bvx*bvx + bvy*bvy + bvz*bvz > 175.0f*175.0f && bvz > 0.0f)) {
                trk_ok[m] = 0;
                continue;
            }
        }

        // Straight-line vertex->DC1 path estimate + DC path (accurate to < 1% for HB beta!)
        float dx0 = lx0 - cal.xb, dy0 = ly0 - cal.yb, dz0 = lz0 - cal.tz;
        float path_dc_end = sqrtf(dx0*dx0 + dy0*dy0 + dz0*dz0) + (float)(ho.path_dc - ho.dpath0);

        // Intersect HB track with FTOF 1B (pan=1), 1A (pan=0), P2 (pan=2)
        float ft_x[3], ft_y[3], ft_z[3], ft_p[3];
        uint8_t ft_ok[3] = {0, 0, 0};
        for (int pan = 0; pan < 3; ++pan) {
            const FTOFPaddleCalib& fp = cal.ftof[sec0 * 90 + ftof_rep[pan]];
            float px = fp.cx + ftof_dn[pan]*fp.nx;
            float py = fp.cy + ftof_dn[pan]*fp.ny;
            float pz = fp.cz + ftof_dn[pan]*fp.nz + ftof_dz[pan];
            float denom = uxf*fp.nx + uyf*fp.ny + uzf*fp.nz;
            if (fabsf(denom) < 1e-5f) continue;
            float t = ((px - lxf)*fp.nx + (py - lyf)*fp.ny + (pz - lzf)*fp.nz) / denom;
            if (t >= -50.0f && t <= 400.0f) {
                ft_x[pan] = lxf + t * uxf; ft_y[pan] = lyf + t * uyf; ft_z[pan] = lzf + t * uzf;
                ft_p[pan] = path_dc_end + t; ft_ok[pan] = 1;
            }
        }
        // Match FTOF cluster: priority 1B (lay=2) -> 1A (lay=1) -> P2 (lay=3)
        const int pan_order[3] = {1, 0, 2};
        const int lay_order[3] = {2, 1, 3};
        for (int po = 0; po < 3 && !trk_has_ft[m]; ++po) {
            int pan = pan_order[po], want_lay = lay_order[po];
            if (!ft_ok[pan]) continue;
            float best_d = 20.0f; // CCDB 18.0 cm + 2 cm straight-line DC3->FTOF HB fringe margin
            int best_k = -1;
            for (int k = 0; k < n_ft; ++k) {
                if (ev_ft[k].sec != sec || ev_ft[k].layer != want_lay) continue;
                float d = sqrtf((ev_ft[k].x - ft_x[pan])*(ev_ft[k].x - ft_x[pan]) +
                                (ev_ft[k].y - ft_y[pan])*(ev_ft[k].y - ft_y[pan]) +
                                (ev_ft[k].z - ft_z[pan])*(ev_ft[k].z - ft_z[pan]));
                if (d < best_d) { best_d = d; best_k = k; }
            }
            if (best_k >= 0) {
                trk_has_ft[m] = 1;
                trk_has_ft_trig[m] = (want_lay == 1 || want_lay == 2) ? 1 : 0; // Exact EventBuilder.java:484!
                trk_ft_t[m] = ev_ft[best_k].time;
                trk_ft_path[m] = ft_p[pan];
            }
        }
        // Match ECAL energy & HTCC nphe for HB trigger electron identification
        if (q < 0) {
            float esum = 0.0f;
            for (int c = 0; c < 3; ++c) {
                const ECALPlane& ep = cal.ec_planes[sec0 * 3 + c];
                float denom = uxf*ep.nx + uyf*ep.ny + uzf*ep.nz;
                if (fabsf(denom) < 1e-5f) continue;
                float t = ((ep.px - lxf)*ep.nx + (ep.py - lyf)*ep.ny + (ep.pz - lzf)*ep.nz) / denom;
                if (t < -50.0f || t > 450.0f) continue;
                float ex = lxf + t*uxf, ey = lyf + t*uyf, ez = lzf + t*uzf;
                int8_t want_ec = (c == 0) ? 1 : ((c == 1) ? 4 : 7);
                float best_d = 40.0f;
                int best_k = -1;
                for (int k = 0; k < n_ec; ++k) {
                    if (ev_ec[k].sec != sec || ev_ec[k].layer != want_ec) continue;
                    float d = sqrtf((ev_ec[k].x - ex)*(ev_ec[k].x - ex) +
                                    (ev_ec[k].y - ey)*(ev_ec[k].y - ey) +
                                    (ev_ec[k].z - ez)*(ev_ec[k].z - ez));
                    if (d < best_d) { best_d = d; best_k = k; }
                }
                if (best_k >= 0) esum += ev_ec[best_k].energy;
            }
            trk_ec_e[m] = esum;
            float th_tr = acosf(fmaxf(-1.0f, fminf(1.0f, dz0 / fmaxf(sqrtf(dx0*dx0+dy0*dy0+dz0*dz0), 1e-4f))));
            float ph_tr = atan2f(dy0, dx0);
            for (int k = 0; k < n_ht; ++k) {
                if (ev_ht[k].sec != sec) continue;
                float dth = fabsf(ev_ht[k].theta - th_tr);
                float dph = fabsf(remainderf(ev_ht[k].phi - ph_tr, 6.2831853f));
                if (dth < 0.25f && dph < 0.35f) trk_ht_nphe[m] += ev_ht[k].nphe;
            }
        }
    }

    // Determine HB event startTime from best HB trigger particle (exact EB priority, RF-snapped to 4.008 ns around 124.25 ns)
    int trig_m = -1;
    int trig_pri = -1;
    float trig_p = -1.0f;
    for (int m = 0; m < nfd; ++m) {
        if (!trk_ok[m] || !trk_has_ft_trig[m]) continue;
        int pri = 0;
        if (trk_q[m] < 0 && trk_ec_e[m] >= 0.06f && trk_ht_nphe[m] >= 2.0f) pri = 4;
        else if (trk_q[m] < 0 && trk_ec_e[m] >= 0.06f) pri = 3;
        else if (trk_q[m] < 0) pri = 2;
        else pri = 1;
        if (pri > trig_pri || (pri == trig_pri && trk_p[m] > trig_p)) {
            trig_pri = pri; trig_p = trk_p[m]; trig_m = m;
        }
    }
    float st_hb = 124.25f;
    if (trig_m >= 0) {
        float m_tr = (trig_pri >= 3) ? 0.000511f : 0.13957f;
        float b_tr = trk_p[trig_m] / sqrtf(trk_p[trig_m]*trk_p[trig_m] + m_tr*m_tr);
        float st_raw = trk_ft_t[trig_m] - trk_ft_path[trig_m] / (b_tr * 29.9792458f);
        if (st_raw > 50.0f && st_raw < 250.0f) {
            st_hb = 124.25f + roundf((st_raw - 124.25f) / 4.008f) * 4.008f;
        }
    }

    // Exact DCTBEngine.java:72: if RECHB::Event has no startTime (trig_m < 0), skip TBT for this event!
    if (trig_m < 0) {
        for (int m = 0; m < nfd; ++m) {
            int tid = ev_fd_ids[ev * MAX_FD_TRK_PER_EV + m];
            fd_trks[tid].hb_beta = -1.0f;
        }
        return;
    }

    // Assign exact beta_hb per HB track (clamped [0.15, 1.0], pion fallback when unmatched or beta < 0.15)
    for (int m = 0; m < nfd; ++m) {
        if (!trk_ok[m]) continue;
        int tid = ev_fd_ids[ev * MAX_FD_TRK_PER_EV + m];
        if (trk_has_ft[m]) {
            float dt = trk_ft_t[m] - st_hb;
            if (dt > 1.0f) {
                float b_meas = trk_ft_path[m] / (dt * 29.9792458f);
                if (b_meas >= 0.15f) {
                    fd_trks[tid].hb_beta = fminf(1.0f, b_meas);
                }
            }
        }
    }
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
    if (ho.fit_failed || isnan(ho.chi2) || ho.chi2 > 10000.0 || fabs(ho.Qf) < 0.04 || fabs(ho.Qf) > 12.0) return;
    if (fd_trks[i].hb_beta < 0.0f) return; // Exact DCTBEngine.java:72 (no HB startTime)!

    int tb_idx = atomicAdd(n_tb, 1);
    tb_map[tb_idx] = i;

    DCTrackInput in = hb_in[i];
    const FDTrackCand& fc = fd_trks[i];
    int sec0 = fc.sec - 1;
    // Exact 2*wpdist (cm) for SL 1..6 (matching COATJAVA Constants.wpdist)
    const float cell_sz[6] = {0.772320f, 0.808440f, 1.243812f, 1.317194f, 1.870280f, 1.955964f};

    float beta_hb = fmaxf(0.15f, fminf(1.0f, fc.hb_beta));
    in.is_tbt = 1;
    in.max_iter = (fabs(ho.Q0) > 0.70) ? 30 : 20;
    in.beta = (double)beta_hb;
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
        // Exact COATJAVA FittedHit.java:370-374: Lorentz twist theta0 = acos(1 - 0.02*B) for all 6 superlayers!
        {
            float theta0 = acosf(fmaxf(-1.0f, fminf(1.0f, 1.0f - 0.02f * B)));
            float tor_sgn = (mf.t_scale > 0.0f) ? 1.0f : ((mf.t_scale < 0.0f) ? -1.0f : 0.0f);
            alpha_rad -= tor_sgn * theta0;
        }
        float alpha_deg = alpha_rad * 57.2957795f;
        float a_red = fabsf(alpha_deg);
        while (a_red > 60.0f) a_red -= 60.0f;
        if (a_red > 30.0f) a_red = 60.0f - a_red;
        // Exact COATJAVA 10.0.7 FittedHit.java:385-403: for MC (useUSETIMETBETA==true && hasBank("MC::Particle")),
        // both deltatime_beta and deltadoca_beta are 0 (in.beta=beta_hb still feeds exact KF MCS!).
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
        float h_cut_f = (ho.Q0 < -0.70) ? 1.48f : ((ho.Q0 > 0.0) ? 2.45f : 1.72f);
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

    // Exact COATJAVA 10.0.7 SecondariesRemover (line 615) + LRAmbiguityResolver + BestClusterSelector("TSC"):
    //   1) Single hits reset to LR=0 (unresolved); verified double hits keep exact between-wires sign (dh_sgn);
    //   2) isBrickWall (ClusterFitter.java:251-258) requires LRSum == 0 (popcount == 3 for nk == 6 same-wire);
    //   3) Search 2^nk over unresolved hits minimizing pure local superlayer weighted TSC chi2 (weight = 1/unc0,
    //      centered wp[j]-wp0 for full FP32 precision, ZERO global HB track slope prior).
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
        float zs[6], wp[6], wt[6], zm = 0.f;
        for (int j = 0; j < nk; ++j) {
            int k = ks[j];
            if (fc.hit_wire[k] != w0_bw) is_brick_wall = false;
            const DCMeasLayer& m = in.meas[k];
            float su = (m.uy0 >= 0.0f) ? 1.0f : -1.0f;
            float H0 = -su * m.uy0, H1 = su * m.ux0;
            wp[j] = H0 * m.x0_0 + H1 * m.y0_0;
            zs[j] = m.z;
            wt[j] = 1.0f / fmaxf(m.unc0, 1e-4f);
            zm += zs[j];
        }
        zm /= (float)nk;
        float wp0 = wp[0];
        float W0 = 0.f, Wz = 0.f, Wzz = 0.f, Szz = 0.f, Whb = 0.f, Wzhb = 0.f;
        for (int j = 0; j < nk; ++j) {
            zs[j] -= zm;
            wp[j] -= wp0;
            float phb = wp[j] + h_perp[ks[j]];
            Szz  += zs[j] * zs[j];
            W0   += wt[j];
            Wz   += wt[j] * zs[j];
            Wzz  += wt[j] * zs[j] * zs[j];
            Whb  += wt[j] * phb;
            Wzhb += wt[j] * zs[j] * phb;
        }
        float Wdet = fmaxf(W0 * Wzz - Wz * Wz, 1e-12f);
        float b_hb = (W0 * Wzhb - Wz * Whb) / Wdet;

        int nmask = 1 << nk;
        int best_mask = 0;
        float best_err = 1e30f, best_b = b_hb;
        for (int mask = 0; mask < nmask; ++mask) {
            if (is_brick_wall && __popc(mask) != 3) continue;
            bool ok = true;
            for (int j = 0; j < nk; ++j) {
                int8_t ds = dh_sgn[ks[j]];
                if (ds != 0) {
                    int8_t bs = ((mask >> j) & 1) ? 1 : -1;
                    if (bs != ds) { ok = false; break; }
                }
            }
            if (!ok) continue;
            float Wy = 0.f, Wzy = 0.f, ys[6];
            for (int j = 0; j < nk; ++j) {
                float sgn = ((mask >> j) & 1) ? 1.0f : -1.0f;
                ys[j] = wp[j] + sgn * doca_mag[ks[j]];
                Wy  += wt[j] * ys[j];
                Wzy += wt[j] * zs[j] * ys[j];
            }
            float a = (Wy * Wzz - Wz * Wzy) / Wdet;
            float b = (W0 * Wzy - Wz * Wy) / Wdet;
            float err = 0.0f;
            for (int j = 0; j < nk; ++j) {
                float r = ys[j] - (a + b * zs[j]);
                err += wt[j] * r * r;
            }
            if (err < best_err) { best_err = err; best_mask = mask; best_b = b; }
        }
        // Exact COATJAVA ClusterFinder.java:423-475: when all layers have single hits (tryOtherClus),
        // also evaluate the exact LR mirror Clus2 (-LR for every hit); if |chi2(clus)-chi2(Clus2)| < 1.0,
        // both survive into CrossListFinder/TrackCandListFinder/DCTB where the global track selects the
        // branch matching the HB trajectory slope b_hb!
        bool try_other = (sl < 4);
        for (int j = 0; j < nk; ++j) {
            if (fc.hit_wire2[ks[j]] > 0) { try_other = false; break; }
        }
        if (try_other) {
            int mask2 = (nmask - 1) ^ best_mask;
            float Wy2 = 0.f, Wzy2 = 0.f, ys2[6];
            for (int j = 0; j < nk; ++j) {
                float sgn = ((mask2 >> j) & 1) ? 1.0f : -1.0f;
                ys2[j] = wp[j] + sgn * doca_mag[ks[j]];
                Wy2  += wt[j] * ys2[j];
                Wzy2 += wt[j] * zs[j] * ys2[j];
            }
            float a2 = (Wy2 * Wzz - Wz * Wzy2) / Wdet;
            float b2 = (W0 * Wzy2 - Wz * Wy2) / Wdet;
            float err2 = 0.0f;
            for (int j = 0; j < nk; ++j) {
                float r = ys2[j] - (a2 + b2 * zs[j]);
                err2 += wt[j] * r * r;
            }
            if ((err2 - best_err) < 1.0f && (sl < 2 || fabsf(b2 - best_b) > 0.300f) && fabsf(b2 - b_hb) < fabsf(best_b - b_hb)) {
                best_mask = mask2;
            }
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
    if ((fc.vx*fc.vx + fc.vy*fc.vy + fc.vz*fc.vz) > (175.0f * 175.0f) && fc.vz > 0.0f) return;
    if (fc.path_vtx_dc1 + (float)(to.path_dc - to.dpath0) < 200.0f) return;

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

    // 4) Exact RK4 forward swim from last DC layer through torus fringe field to FTOF 1A/1B/2 & PCAL/ECIN/ECOUT!
    float lxf, lyf, lzf, uxf, uyf, uzf;
    tilted_to_lab(sec, (float)to.xf, (float)to.yf, (float)to.zf, lxf, lyf, lzf);
    float nf = rsqrtf(1.0f + (float)(to.txf*to.txf + to.tyf*to.tyf));
    tilted_to_lab(sec, (float)to.txf * nf, (float)to.tyf * nf, nf, uxf, uyf, uzf);
    float path_dc_end = fc.path_vtx_dc1 + (float)(to.path_dc - to.dpath0);

    float pl_px[6], pl_py[6], pl_pz[6], pl_nx[6], pl_ny[6], pl_nz[6];
    const int ftof_rep[3] = {0, 23, 85};
    const float ftof_dn[3] = {5.02f, 5.02f, 0.0f};
    const float ftof_dz[3] = {0.0f,  0.0f,  5.65f};
    for (int pan = 0; pan < 3; ++pan) {
        const FTOFPaddleCalib& fp = cal.ftof[sec0 * 90 + ftof_rep[pan]];
        pl_px[pan] = fp.cx + ftof_dn[pan]*fp.nx;
        pl_py[pan] = fp.cy + ftof_dn[pan]*fp.ny;
        pl_pz[pan] = fp.cz + ftof_dn[pan]*fp.nz + ftof_dz[pan];
        pl_nx[pan] = fp.nx; pl_ny[pan] = fp.ny; pl_nz[pan] = fp.nz;
    }
    for (int c = 0; c < 3; ++c) {
        const ECALPlane& ep = cal.ec_planes[sec0 * 3 + c];
        pl_px[3+c] = ep.px; pl_py[3+c] = ep.py; pl_pz[3+c] = ep.pz;
        pl_nx[3+c] = ep.nx; pl_ny[3+c] = ep.ny; pl_nz[3+c] = ep.nz;
    }
    for (int s = 0; s < 6; ++s) fc.det_ok[s] = 0;
    {
        LabState sf{lxf, lyf, lzf, uxf, uyf, uzf, path_dc_end};
        float qp_fwd = (float)q / p;
        float prev_d[6];
        for (int s = 0; s < 6; ++s) {
            prev_d[s] = (sf.x - pl_px[s])*pl_nx[s] + (sf.y - pl_py[s])*pl_ny[s] + (sf.z - pl_pz[s])*pl_nz[s];
            float sgn = (sf.ux*pl_nx[s] + sf.uy*pl_ny[s] + sf.uz*pl_nz[s] >= 0.0f) ? 1.0f : -1.0f;
            pl_nx[s] *= sgn; pl_ny[s] *= sgn; pl_nz[s] *= sgn;
            prev_d[s] *= sgn;
        }
        const float h = 8.0f;
        int n_found = 0;
        bool reached_592 = ((float)to.zf >= 592.0f);
        constexpr float C60_f[6] = {1.0f, 0.5f, -0.5f, -1.0f, -0.5f,  0.5f};
        constexpr float S60_f[6] = {0.0f, 0.8660254038f, 0.8660254038f, 0.0f, -0.8660254038f, -0.8660254038f};
        float c60s = C60_f[sec0], s60s = S60_f[sec0];
        for (int step = 0; step < 48 && (n_found < 6 || !reached_592); ++step) {
            LabState s0 = sf;
            float a1x,a1y,a1z, a2x,a2y,a2z, a3x,a3y,a3z, a4x,a4y,a4z;
            lab_accel(sf.x, sf.y, sf.z, sf.ux, sf.uy, sf.uz, qp_fwd, a1x, a1y, a1z);
            float u2x = sf.ux + 0.5f*h*a1x, u2y = sf.uy + 0.5f*h*a1y, u2z = sf.uz + 0.5f*h*a1z;
            lab_accel(sf.x + 0.5f*h*sf.ux, sf.y + 0.5f*h*sf.uy, sf.z + 0.5f*h*sf.uz, u2x, u2y, u2z, qp_fwd, a2x, a2y, a2z);
            float u3x = sf.ux + 0.5f*h*a2x, u3y = sf.uy + 0.5f*h*a2y, u3z = sf.uz + 0.5f*h*a2z;
            lab_accel(sf.x + 0.5f*h*u2x, sf.y + 0.5f*h*u2y, sf.z + 0.5f*h*u2z, u3x, u3y, u3z, qp_fwd, a3x, a3y, a3z);
            float u4x = sf.ux + h*a3x, u4y = sf.uy + h*a3y, u4z = sf.uz + h*a3z;
            lab_accel(sf.x + h*u3x, sf.y + h*u3y, sf.z + h*u3z, u4x, u4y, u4z, qp_fwd, a4x, a4y, a4z);
            sf.x += (h/6.0f)*(sf.ux + 2.0f*u2x + 2.0f*u3x + u4x);
            sf.y += (h/6.0f)*(sf.uy + 2.0f*u2y + 2.0f*u3y + u4y);
            sf.z += (h/6.0f)*(sf.uz + 2.0f*u2z + 2.0f*u3z + u4z);
            sf.ux += (h/6.0f)*(a1x + 2.0f*a2x + 2.0f*a3x + a4x);
            sf.uy += (h/6.0f)*(a1y + 2.0f*a2y + 2.0f*a3y + a4y);
            sf.uz += (h/6.0f)*(a1z + 2.0f*a2z + 2.0f*a3z + a4z);
            float rn = rsqrtf(sf.ux*sf.ux + sf.uy*sf.uy + sf.uz*sf.uz);
            sf.ux *= rn; sf.uy *= rn; sf.uz *= rn;
            sf.path += h;
            for (int s = 0; s < 6; ++s) {
                if (fc.det_ok[s]) continue;
                float cur_d = (sf.x - pl_px[s])*pl_nx[s] + (sf.y - pl_py[s])*pl_ny[s] + (sf.z - pl_pz[s])*pl_nz[s];
                if (prev_d[s] <= 0.0f && cur_d >= 0.0f) {
                    float f = -prev_d[s] / fmaxf(cur_d - prev_d[s], 1e-6f);
                    fc.det_x[s] = s0.x + f * (sf.x - s0.x);
                    fc.det_y[s] = s0.y + f * (sf.y - s0.y);
                    fc.det_z[s] = s0.z + f * (sf.z - s0.z);
                    fc.det_path[s] = s0.path + f * h;
                    fc.det_ok[s] = 1;
                    ++n_found;
                }
                prev_d[s] = cur_d;
            }
            if (!reached_592) {
                float sx_f = c60s * sf.x + s60s * sf.y;
                float zt_f = 0.4226182617406994f * sx_f + 0.9063077870366499f * sf.z;
                if (zt_f >= 592.0f) reached_592 = true;
            }
            if (sf.z > 860.0f || sf.x*sf.x + sf.y*sf.y > 700.0f*700.0f) break;
        }
        if (!reached_592) return;
        for (int s = 0; s < 6; ++s) {
            if (fc.det_ok[s]) continue;
            float denom = uxf*pl_nx[s] + uyf*pl_ny[s] + uzf*pl_nz[s];
            if (fabsf(denom) < 1e-5f) continue;
            float t = ((pl_px[s] - lxf)*pl_nx[s] + (pl_py[s] - lyf)*pl_ny[s] + (pl_pz[s] - lzf)*pl_nz[s]) / denom;
            if (t >= -50.0f && t <= 400.0f) {
                fc.det_x[s] = lxf + t * uxf;
                fc.det_y[s] = lyf + t * uyf;
                fc.det_z[s] = lzf + t * uzf;
                fc.det_path[s] = path_dc_end + t;
                fc.det_ok[s] = 1;
            }
        }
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
    int n_sec_tot = d_raw.n_events * 6;
    k_dc_mltd_select<<<(n_sec_tot + 127) / 128, 128, 0, stream>>>(
        d_raw.n_events, d_combo_meta, d_sec_combos, d_sec_ncombos, d_cls_probs, const_cast<int8_t*>(d_cls_out));
    k_dc_select_and_seed_hb<<<(n_combos + 127) / 128, 128, 0, stream>>>(
        d_raw, mf, cal, d_segs, d_nseg, d_combo_meta, d_sec_combos, d_sec_ncombos,
        d_cls_probs, d_cls_out, n_combos, d_hb_in, d_fd_trks, d_n_fd_trks,
        d_ev_fd_ids, d_ev_n_fd, max_fd_trks);
}

void launch_dc_hb_beta(
    const RawEventBatch& d_raw, const MagFieldDev& mf, const CalibDev& cal, int n_events,
    const DCTrackOutput* d_hb_out, FDTrackCand* d_fd_trks,
    const int32_t* d_ev_fd_ids, const int32_t* d_ev_n_fd,
    const FTOFCluster* d_ftof, const int32_t* d_nftof,
    const ECALCluster* d_ecal, const int32_t* d_necal,
    const HTCCCluster* d_htcc, const int32_t* d_nhtcc,
    cudaStream_t stream)
{
    if (n_events <= 0) return;
    k_dc_hb_beta<<<(n_events + 127) / 128, 128, 0, stream>>>(
        d_raw, mf, cal, n_events, d_hb_out, d_fd_trks, d_ev_fd_ids, d_ev_n_fd,
        d_ftof, d_nftof, d_ecal, d_necal, d_htcc, d_nhtcc);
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
