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

        auto lc_fit_eval = [&](const uint8_t* h_ly, const uint8_t* h_w, int nh_tot, const float* chi2_tbl,
                               float& slope_out, float& chi2_out) -> bool {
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
            slope_out = b;
            chi2_out = chi2;
            int ndf = nh_tot - 2;
            float cmax = (ndf <= 24) ? chi2_tbl[ndf] : (0.85f * (float)ndf);
            return chi2 < cmax;
        };
        auto lc_fit_pass = [&](const uint8_t* h_ly, const uint8_t* h_w, int nh_tot, const float* chi2_tbl) -> bool {
            float dummy_s = 0.f, dummy_c = 0.f;
            return lc_fit_eval(h_ly, h_w, nh_tot, chi2_tbl, dummy_s, dummy_c);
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
            int nh = 0, nly_fit = 0;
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
                    ++nly_fit;
                    int best_w2 = -1; int16_t best_t2 = 30000; int best_dw2 = 99;
                    for (int i = 0; i < nh_tot; ++i) {
                        if ((int)h_ly[i] != ly) continue;
                        int cw2 = (int)h_w[i];
                        int dw2 = abs(cw2 - best_w);
                        if (dw2 < 1 || dw2 > 2) continue;
                        int16_t t2 = sm_tdc[sl * 6 + ly][cw2];
                        if (t2 < 30000 && (dw2 < best_dw2 || (dw2 == best_dw2 && t2 < best_t2))) {
                            best_dw2 = dw2; best_t2 = t2; best_w2 = cw2;
                        }
                    }
                    const DCWireGeom& wg = cal.dc_wires[(sec * 36 + sl * 6 + ly) * 112 + best_w];
                    sum_z  += wg.z0;
                    sum_x  += wg.xm;
                    sum_y  += wg.ym;
                    sum_zz += wg.z0 * wg.z0;
                    sum_zx += wg.z0 * wg.xm;
                    ++nh;
                    if (best_w2 >= 0) {
                        seg.wires2[ly] = (int16_t)(best_w2 + 1); seg.tdcs2[ly] = best_t2;
                        // Exact COATJAVA ClusterFitter: include double-hit wire in TSC segment line fit!
                        const DCWireGeom& wg2 = cal.dc_wires[(sec * 36 + sl * 6 + ly) * 112 + best_w2];
                        sum_z  += wg2.z0;
                        sum_x  += wg2.xm;
                        sum_y  += wg2.ym;
                        sum_zz += wg2.z0 * wg2.z0;
                        sum_zx += wg2.z0 * wg2.xm;
                        ++nh;
                    }
                }
            }
            if (nly_fit >= 4) {
                seg.n_hits = (uint8_t)nly_fit;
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

            // Exact COATJAVA ClusterCleanerUtilities.ClusterSplitter (Hough transform N_t=180, N_r=130, R=[-130,130])
            // + exact OverlappingClusterResolver (ov >= 3 && |slope_a - slope_b| <= 0.20)!
            struct SubCand { uint64_t mask; uint8_t ly[16], w[16]; int nh; float slope, chi2; };
            SubCand cands[24];
            int ncands = 0;
            float hx_f[48], hy_f[48];
            for (int i = 0; i < nh_tot; ++i) {
                hx_f[i] = (float)(h_ly[i] + 1);
                hy_f[i] = loc_y((int)h_ly[i], (int)h_w[i]);
            }
            constexpr float DTH_H = 6.28318530718f / 180.0f;
            for (int jt = 0; jt < 180 && ncands < 24; ++jt) {
                float th = (0.5f + (float)jt) * DTH_H;
                float ct = cosf(th), st = sinf(th);
                int16_t jr_acc[48], jr_ext[48];
                for (int i = 0; i < nh_tot; ++i) {
                    jr_acc[i] = (int16_t)floorf(0.5f * (hx_f[i] * ct + hy_f[i] * st + 130.0f));
                    jr_ext[i] = (int16_t)floorf(0.5f * (hy_f[i] * st + 130.0f));
                }
                for (int i = 0; i < nh_tot && ncands < 24; ++i) {
                    int16_t jrp = jr_acc[i];
                    if (jrp < 0 || jrp >= 130) continue;
                    bool seen = false;
                    for (int k = 0; k < i; ++k) if (jr_acc[k] == jrp) { seen = true; break; }
                    if (seen) continue;
                    int cnt = 0;
                    for (int k = i; k < nh_tot; ++k) if (jr_acc[k] == jrp) ++cnt;
                    if (cnt < 4) continue;
                    // Extract exact COATJAVA ClusterSplitter subset (jr_ext == jrp)
                    uint64_t mask = 0;
                    uint8_t s_ly[16], s_w[16];
                    int s_nh = 0;
                    uint8_t lm = 0;
                    int min_ly = 6, max_ly = -1;
                    for (int k = 0; k < nh_tot; ++k) {
                        if (jr_ext[k] == jrp) {
                            mask |= (1ULL << k);
                            if (s_nh < 16) {
                                s_ly[s_nh] = h_ly[k];
                                s_w[s_nh]  = h_w[k];
                                lm |= (uint8_t)(1u << h_ly[k]);
                                if ((int)h_ly[k] < min_ly) min_ly = (int)h_ly[k];
                                if ((int)h_ly[k] > max_ly) max_ly = (int)h_ly[k];
                                ++s_nh;
                            }
                        }
                    }
                    int nly_s = __popc((unsigned)lm);
                    if (s_nh < 4 || nly_s < 4 || (max_ly - min_ly + 1) != nly_s) continue;
                    bool dup = false;
                    for (int ci = 0; ci < ncands; ++ci) if (cands[ci].mask == mask) { dup = true; break; }
                    if (dup) continue;
                    float sl_c = 0.f, c2_c = 0.f;
                    if (lc_fit_eval(s_ly, s_w, s_nh, CHI2_MAX_090, sl_c, c2_c)) {
                        SubCand sc{};
                        sc.mask = mask; sc.nh = s_nh; sc.slope = sl_c; sc.chi2 = c2_c;
                        for (int k = 0; k < s_nh; ++k) { sc.ly[k] = s_ly[k]; sc.w[k] = s_w[k]; }
                        cands[ncands++] = sc;
                    }
                }
            }
            // Exact OverlappingClusterResolver: for each candidate, pick best (largest nh, lowest chi2) among overlapping peers
            bool emitted_c[24] = {};
            for (int ci = 0; ci < ncands && nseg < MAX_SEG_PER_SL; ++ci) {
                int best_c = ci;
                for (int cj = 0; cj < ncands; ++cj) {
                    if (cj == ci) continue;
                    int ov = __popcll(cands[ci].mask & cands[cj].mask);
                    if (ov >= 3 && fabsf(cands[ci].slope - cands[cj].slope) <= 0.20f) {
                        if (cands[cj].nh > cands[best_c].nh ||
                            (cands[cj].nh == cands[best_c].nh && cands[cj].chi2 < cands[best_c].chi2)) {
                            best_c = cj;
                        }
                    }
                }
                if (!emitted_c[best_c]) {
                    emitted_c[best_c] = true;
                    emit_seg(cands[best_c].ly, cands[best_c].w, cands[best_c].nh);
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
            // Fast wire-slope pre-filter: adjacent superlayers in same region must be within +-31 wires
            for (int r = 0; r < 3; ++r) {
                int i0 = idx[2*r], i1 = idx[2*r+1];
                if (i0 >= 0 && i1 >= 0) {
                    float w0 = segs_out[base_seg + (2*r)*MAX_SEG_PER_SL + i0].avg_wire_norm;
                    float w1 = segs_out[base_seg + (2*r+1)*MAX_SEG_PER_SL + i1].avg_wire_norm;
                    if (fabsf(w0 - w1) > 0.28f) return;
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
        for (int sl = 0; sl < 6; ++sl) lim[sl] = (ns[sl] > 0) ? min(ns[sl], MAX_SEG_PER_SL) : 1;

        auto emit_5sl_for = [&](int msl) {
            int l5[6];
            for (int sl = 0; sl < 6; ++sl) l5[sl] = (sl == msl) ? 1 : lim[sl];
            for (int a=0; a<l5[0] && emitted < MAX_COMBO_PER_SEC; ++a) {
                float wa = (msl != 0) ? segs_out[base_seg + 0*MAX_SEG_PER_SL + a].avg_wire_norm : 0.f;
                for (int b=0; b<l5[1] && emitted < MAX_COMBO_PER_SEC; ++b) {
                    float wb = (msl != 1) ? segs_out[base_seg + 1*MAX_SEG_PER_SL + b].avg_wire_norm : 0.f;
                    if (msl != 0 && msl != 1 && fabsf(wa - wb) > 0.28f) continue;
                    float wr1 = (msl == 0) ? wb : ((msl == 1) ? wa : 0.5f*(wa + wb));
                    for (int c=0; c<l5[2] && emitted < MAX_COMBO_PER_SEC; ++c) {
                        float wc = (msl != 2) ? segs_out[base_seg + 2*MAX_SEG_PER_SL + c].avg_wire_norm : 0.f;
                        for (int d=0; d<l5[3] && emitted < MAX_COMBO_PER_SEC; ++d) {
                            float wd = (msl != 3) ? segs_out[base_seg + 3*MAX_SEG_PER_SL + d].avg_wire_norm : 0.f;
                            if (msl != 2 && msl != 3 && fabsf(wc - wd) > 0.28f) continue;
                            float wr2 = (msl == 2) ? wd : ((msl == 3) ? wc : 0.5f*(wc + wd));
                            if (fabsf(wr2 - wr1) > 0.58f) continue;
                            for (int e=0; e<l5[4] && emitted < MAX_COMBO_PER_SEC; ++e) {
                                float we = (msl != 4) ? segs_out[base_seg + 4*MAX_SEG_PER_SL + e].avg_wire_norm : 0.f;
                                for (int f=0; f<l5[5] && emitted < MAX_COMBO_PER_SEC; ++f) {
                                    float wf = (msl != 5) ? segs_out[base_seg + 5*MAX_SEG_PER_SL + f].avg_wire_norm : 0.f;
                                    if (msl != 4 && msl != 5 && fabsf(we - wf) > 0.28f) continue;
                                    float wr3 = (msl == 4) ? wf : ((msl == 5) ? we : 0.5f*(we + wf));
                                    if (fabsf(wr3 - wr2) > 0.65f) continue;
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
                    float wb = segs_out[base_seg + 1*MAX_SEG_PER_SL + b].avg_wire_norm;
                    if (fabsf(wa - wb) > 0.28f) continue;
                    float wr1 = 0.5f * (wa + wb);
                    for (int c=0; c<lim[2] && emitted < MAX_COMBO_PER_SEC; ++c) {
                        float wc = segs_out[base_seg + 2*MAX_SEG_PER_SL + c].avg_wire_norm;
                        for (int d=0; d<lim[3] && emitted < MAX_COMBO_PER_SEC; ++d) {
                            float wd = segs_out[base_seg + 3*MAX_SEG_PER_SL + d].avg_wire_norm;
                            if (fabsf(wc - wd) > 0.28f) continue;
                            float wr2 = 0.5f * (wc + wd);
                            if (fabsf(wr2 - wr1) > 0.58f) continue;
                            for (int e=0; e<lim[4] && emitted < MAX_COMBO_PER_SEC; ++e) {
                                float we = segs_out[base_seg + 4*MAX_SEG_PER_SL + e].avg_wire_norm;
                                for (int f=0; f<lim[5] && emitted < MAX_COMBO_PER_SEC; ++f) {
                                    float wf = segs_out[base_seg + 5*MAX_SEG_PER_SL + f].avg_wire_norm;
                                    if (fabsf(we - wf) > 0.28f) continue;
                                    float wr3 = 0.5f * (we + wf);
                                    if (fabsf(wr3 - wr2) > 0.65f) continue;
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
            emit_5sl_for(miss_sl);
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
    // Exact COATJAVA Cross.java:273-274: tanThX = seg2.slope, tanThY = atan2(y, z) (NOT noisy stereo (s2-s1)/dt!)
    tx = s2.slope;
    ty = atan2f(cy, cz);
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
    // Exact j4ml.clas12.tracking.ClusterCombinations.contains(int[]): missing SL stores id=0,
    // so two 5-SL tracks in the same sector missing the SAME superlayer conflict (0 == 0)!
    uint8_t used_msl = 0;

    auto conflicts = [&](const DCComboMeta& cm) -> bool {
        if (cm.missing_sl >= 0 && (used_msl & (uint8_t)(1u << cm.missing_sl))) return true;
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
                if (win.missing_sl >= 0) used_msl |= (uint8_t)(1u << win.missing_sl);
                for (int sl = 0; sl < 6; ++sl) {
                    int si = win.seg_idx[sl];
                    if (si >= 0) used_seg[sl] |= (uint16_t)(1u << si);
                }
            }
        }
    }
}

// Forward declaration for exact COATJAVA TrackCandListFinder.getTrackInitFit() & StateVecsDoca.init() RK4 swim
__device__ __noinline__ bool dc_swim_to_z_d(
    const MagFieldDev& mf, int sector,
    double& x, double& y, double& z, double& tx, double& ty, double Q, double z_target,
    double* out_ibdl = nullptr);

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

    // Exact COATJAVA PatternRec.RecomposeCrossList + CrossMaker.find_Crosses + RoadFinder.fitRoad!
    constexpr float COS25_C = 0.9063077870366499f;
    constexpr float SIN25_C = 0.4226182617406994f;
    constexpr float COS6_C  = 0.9945218953682733f;
    constexpr float SIN6_C  = 0.10452846326765347f;
    constexpr float RAD2DEG = 57.29577951308232f;
    const float cell_sz[6] = {0.672535f, 0.703983f, 1.083107f, 1.147011f, 1.628632f, 1.703239f};

    // Exact COATJAVA ClusterFitter.java:141 + Segment.java:320-368 fitPlane normal!
    auto dc_fitplane_n = [&](int sl, const DCSegment& s, float& nx, float& ny, float& nz) {
        float m = s.slope;
        float inv_n = rsqrtf(1.0f + m * m);
        // pointOnLine at first hit z0 (~s.z_mid), dirOfLine = (m/n, 0, 1/n); Segment takes end - origin!
        float z0 = s.z_mid;
        float x0 = m * z0 + s.intercept;
        float dx = m * inv_n - x0;
        float dz = inv_n - z0;
        float inv_d = rsqrtf(fmaxf(dx * dx + dz * dz, 1e-12f));
        dx *= inv_d; dz *= inv_d;
        float px = ((sl & 1) == 0 ? +SIN6_C : -SIN6_C);
        float py = COS6_C;
        nx = py * dz;
        ny = -px * dz;
        nz = -py * dx;
        float inv_pn = rsqrtf(fmaxf(nx * nx + ny * ny + nz * nz, 1e-12f));
        nx *= inv_pn; ny *= inv_pn; nz *= inv_pn;
    };

    int base_seg = sec_key * 6 * MAX_SEG_PER_SL;
    float rx[3], ry[3], rz[3], rtx[3], rty[3];
    bool has_r[3] = {false, false, false};
    for (int r = 0; r < 3; ++r) {
        int i0 = cm.seg_idx[2*r], i1 = cm.seg_idx[2*r+1];
        if (i0 >= 0 && i1 >= 0) {
            const DCSegment& s1 = segs[base_seg + (2*r)*MAX_SEG_PER_SL + i0];
            const DCSegment& s2 = segs[base_seg + (2*r+1)*MAX_SEG_PER_SL + i1];
            // Exact Segment.isCloseTo (DC_RSEG_A=0.18, DC_RSEG_B=5.0)
            float w1 = s1.avg_wire_norm * 112.0f;
            float w2 = s2.avg_wire_norm * 112.0f;
            if (fabsf(w1 - w2) >= 0.18f * w1 + 5.0f) continue;
            // Exact Segment.hasConsistentSlope (|angle(n1, n2) - 12 deg| < SEGMENTPLANESANGLE = 1.5 deg)
            float n1x, n1y, n1z, n2x, n2y, n2z;
            dc_fitplane_n(2 * r, s1, n1x, n1y, n1z);
            dc_fitplane_n(2 * r + 1, s2, n2x, n2y, n2z);
            float dot_n = n1x * n2x + n1y * n2y + n1z * n2z;
            float ang_deg = acosf(fminf(1.0f, fmaxf(-1.0f, dot_n))) * RAD2DEG;
            if (fabsf(ang_deg - 12.0f) >= 1.5f) continue;
            if (!intersect_stereo_cross(cal, sec, r, s1, s2, rx[r], ry[r], rz[r], rtx[r], rty[r])) continue;
            // Exact CrossMaker.find_Crosses sector fiducial cut: CS.x > 0 && |atan2(CS.y, CS.x)| < 32 deg!
            float csx = rx[r] * COS25_C + rz[r] * SIN25_C;
            if (csx <= 0.0f || fabsf(atan2f(ry[r], csx)) * RAD2DEG >= 32.0f) continue;
            has_r[r] = true;
        }
    }
    int n_r = (int)has_r[0] + (int)has_r[1] + (int)has_r[2];
    if (n_r < 2) return;
    if (n_r == 2) {
        // Exact PatternRec.RecomposeCrossList (PatternRec.java:65-111) + RoadFinder.fitRoad (fitPassingCut=1000, WChi2/NDF <= 1.0)
        bool road_ok = false;
        for (int par = 0; par < 2 && !road_ok; ++par) {
            int s0 = cm.seg_idx[0 + par], s1 = cm.seg_idx[2 + par], s2 = cm.seg_idx[4 + par];
            if (s0 < 0 || s1 < 0 || s2 < 0) continue;
            // Collect hits of the 3 same-stereo-parity segments & compute mean z for well-conditioned FP64 quadratic fit
            double hz[18], hx[18], he2[18], hw_dx[18], hw_x0[18];
            int16_t hw[18];
            int nh = 0;
            double z_mean = 0.0;
            int sls[3] = {0 + par, 2 + par, 4 + par};
            int sidxs[3] = {s0, s1, s2};
            for (int k = 0; k < 3; ++k) {
                int sl = sls[k];
                const DCSegment& sg = segs[base_seg + sl * MAX_SEG_PER_SL + sidxs[k]];
                double sig = (double)cell_sz[sl] / (3.4641016151377544 * (double)COS6_C);
                double e2 = sig * sig;
                for (int ly = 0; ly < 6 && nh < 18; ++ly) {
                    if (sg.wires[ly] <= 0) continue;
                    int w0 = sg.wires[ly] - 1;
                    int lbase = (sec * 36 + sl * 6 + ly) * 112;
                    const DCWireGeom& wg = cal.dc_wires[lbase + w0];
                    hz[nh] = (double)wg.z0;
                    hx[nh] = (double)wg.xm;
                    he2[nh] = e2;
                    hw[nh] = (int16_t)w0;
                    hw_x0[nh] = (double)cal.dc_wires[lbase].xm;
                    hw_dx[nh] = (double)(cal.dc_wires[lbase + 1].xm - cal.dc_wires[lbase].xm);
                    z_mean += hz[nh];
                    ++nh;
                }
            }
            if (nh <= 3) continue;
            z_mean /= (double)nh;
            double S4=0., S3=0., S2=0., S1=0., S0=0., B2=0., B1=0., B0=0.;
            for (int i = 0; i < nh; ++i) {
                double u = hz[i] - z_mean, u2 = u * u, iv = 1.0 / he2[i];
                S4 += u2 * u2 * iv; S3 += u2 * u * iv; S2 += u2 * iv; S1 += u * iv; S0 += iv;
                B2 += hx[i] * u2 * iv; B1 += hx[i] * u * iv; B0 += hx[i] * iv;
            }
            // Solve 3x3 symmetric normal equations via Cramers/cofactors
            double c00 = S2*S0 - S1*S1, c01 = -(S3*S0 - S1*S2), c02 = S3*S1 - S2*S2;
            double c11 = S4*S0 - S2*S2, c12 = -(S4*S1 - S3*S2), c22 = S4*S2 - S3*S3;
            double det = S4*c00 + S3*c01 + S2*c02;
            if (fabs(det) < 1e-18) continue;
            double invD = 1.0 / det;
            double a0 = (c00*B2 + c01*B1 + c02*B0) * invD;
            double a1 = (c01*B2 + c11*B1 + c12*B0) * invD;
            double a2 = (c02*B2 + c12*B1 + c22*B0) * invD;
            double qchi2 = 0.0, wchi2 = 0.0;
            for (int i = 0; i < nh; ++i) {
                double u = hz[i] - z_mean;
                double tx_q = a0 * u * u + a1 * u + a2;
                double r_x = tx_q - hx[i];
                qchi2 += (r_x * r_x) / he2[i];
                int cw = (fabs(hw_dx[i]) > 1e-6) ? (int)llrint((tx_q - hw_x0[i]) / hw_dx[i]) : (int)hw[i];
                if (cw < 0) cw = 0; if (cw > 111) cw = 111;
                double dw = (double)((int)hw[i] - cw);
                wchi2 += dw * dw;
            }
            double ndf_q = (double)(nh - 3);
            if (qchi2 > 0.0 && qchi2 < 1000.0 && (wchi2 / ndf_q) <= 1.0) {
                road_ok = true;
            }
        }
        if (!road_ok) return;
    }
    if (!has_r[0]) {
        rz[0] = 0.5f * (cal.dc_zbounds[1] + cal.dc_zbounds[4]);
        float t = (rz[0] - rz[1]) / (rz[2] - rz[1]);
        ry[0] = ry[1] + t * (ry[2] - ry[1]);
        int i_ok = cm.seg_idx[0] >= 0 ? cm.seg_idx[0] : cm.seg_idx[1];
        int sl_ok = cm.seg_idx[0] >= 0 ? 0 : 1;
        const DCSegment& s = segs[base_seg + sl_ok * MAX_SEG_PER_SL + i_ok];
        rx[0] = s.slope * rz[0] + s.intercept;
        rtx[0] = s.slope; rty[0] = (ry[2] - ry[1]) / (rz[2] - rz[1]);
        float csx = rx[0] * COS25_C + rz[0] * SIN25_C;
        if (csx <= 0.0f || fabsf(atan2f(ry[0], csx)) * RAD2DEG >= 40.0f) return;
    } else if (!has_r[1]) {
        rz[1] = 0.5f * (cal.dc_zbounds[5] + cal.dc_zbounds[8]);
        float t = (rz[1] - rz[0]) / (rz[2] - rz[0]);
        ry[1] = ry[0] + t * (ry[2] - ry[0]);
        rx[1] = rx[0] + t * (rx[2] - rx[0]);
        rtx[1] = 0.5f * (rtx[0] + rtx[2]); rty[1] = (ry[2] - ry[0]) / (rz[2] - rz[0]);
        float csx = rx[1] * COS25_C + rz[1] * SIN25_C;
        if (csx <= 0.0f || fabsf(atan2f(ry[1], csx)) * RAD2DEG >= 40.0f) return;
    } else if (!has_r[2]) {
        rz[2] = 0.5f * (cal.dc_zbounds[9] + cal.dc_zbounds[12]);
        float t = (rz[2] - rz[0]) / (rz[1] - rz[0]);
        ry[2] = ry[0] + t * (ry[1] - ry[0]);
        int i_ok = cm.seg_idx[4] >= 0 ? cm.seg_idx[4] : cm.seg_idx[5];
        int sl_ok = cm.seg_idx[4] >= 0 ? 4 : 5;
        const DCSegment& s = segs[base_seg + sl_ok * MAX_SEG_PER_SL + i_ok];
        rx[2] = s.slope * rz[2] + s.intercept;
        rtx[2] = s.slope; rty[2] = (ry[1] - ry[0]) / (rz[1] - rz[0]);
        float csx = rx[2] * COS25_C + rz[2] * SIN25_C;
        if (csx <= 0.0f || fabsf(atan2f(ry[2], csx)) * RAD2DEG >= 40.0f) return;
    }

    // Exact COATJAVA TrajectoryFinder.integralBdl() + TrackCandListFinder.getTrackInitFit() (4 segment-slope pairs + SEEDCUT=5000)!
    double iBdl_init = 0.0;
    {
        // Quadratic interpolation through the 3 region crosses (rz[0..2]) -> integral |dl x B| in T*cm
        double z0 = rz[0], z1 = rz[1], z2 = rz[2];
        auto lagrange = [&](double z, double v0, double v1, double v2) -> double {
            double l0 = ((z - z1) * (z - z2)) / ((z0 - z1) * (z0 - z2));
            double l1 = ((z - z0) * (z - z2)) / ((z1 - z0) * (z1 - z2));
            double l2 = ((z - z0) * (z - z1)) / ((z2 - z0) * (z2 - z1));
            return v0 * l0 + v1 * l1 + v2 * l2;
        };
        const int N_IB = 16;
        double dz_ib = (z2 - z0) / (double)N_IB;
        double px_p = rx[0], py_p = ry[0], pz_p = z0;
        for (int k = 1; k <= N_IB; ++k) {
            double zc = z0 + dz_ib * (double)k;
            double xc = lagrange(zc, rx[0], rx[1], rx[2]);
            double yc = lagrange(zc, ry[0], ry[1], ry[2]);
            float bx, by, bz;
            magfield_tilted_T(mf, sec + 1, (float)(0.5*(xc+px_p)), (float)(0.5*(yc+py_p)), (float)(0.5*(zc+pz_p)), bx, by, bz);
            double dlx = xc - px_p, dlz = zc - pz_p;
            double cx_b = -dlz * (double)by;
            double cy_b =  dlz * (double)bx - dlx * (double)bz;
            double cz_b =  dlx * (double)by;
            iBdl_init += sqrt(cx_b*cx_b + cy_b*cy_b + cz_b*cz_b);
            px_p = xc; py_p = yc; pz_p = zc;
        }
    }
    double th1_pair[2], th3_pair[2];
    {
        int i10 = cm.seg_idx[0], i11 = cm.seg_idx[1];
        double s10 = (i10 >= 0) ? (double)segs[base_seg + 0*MAX_SEG_PER_SL + i10].slope : (double)rtx[0];
        double s11 = (i11 >= 0) ? (double)segs[base_seg + 1*MAX_SEG_PER_SL + i11].slope : s10;
        if (i10 < 0) s10 = s11;
        th1_pair[0] = atan(s10); th1_pair[1] = atan(s11);

        int i30 = cm.seg_idx[4], i31 = cm.seg_idx[5];
        double s30 = (i30 >= 0) ? (double)segs[base_seg + 4*MAX_SEG_PER_SL + i30].slope : (double)rtx[2];
        double s31 = (i31 >= 0) ? (double)segs[base_seg + 5*MAX_SEG_PER_SL + i31].slope : s30;
        if (i30 < 0) s30 = s31;
        th3_pair[0] = atan(s30); th3_pair[1] = atan(s31);
    }
    double tor_sgn_d = (mf.t_scale >= 0.0f) ? 1.0 : -1.0;
    double thX0 = (double)rtx[0], thY0 = (double)rty[0];
    double y_fac = sqrt(fmax(0.0, (thX0*thX0 + thY0*thY0 + 1.0) / (thX0*thX0 + 1.0) - 1.0));
    auto calc_init_p = [&](double t1, double t3, double ibdl) -> double {
        double dt = t3 - t1;
        if (fabs(dt) < 1e-6) return 11.0;
        double pxz = fabs(0.00299792458 * ibdl / dt);
        double py  = y_fac * pxz;
        return sqrt(pxz * pxz + py * py);
    };
    auto calc_init_q = [&](double t1, double t3) -> int8_t {
        double dt = t3 - t1;
        double qs = (dt >= 0.0 ? 1.0 : -1.0) * (-tor_sgn_d);
        return (qs >= 0.0) ? (int8_t)+1 : (int8_t)-1;
    };

    double best_seed_chi2 = 1e30;
    double best_th1 = th1_pair[0], best_th3 = th3_pair[0], best_ibdl = iBdl_init;
    for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 2; ++b) {
            double p_try = calc_init_p(th1_pair[a], th3_pair[b], iBdl_init);
            if (!isfinite(p_try) || p_try < 0.05) continue;
            if (p_try > 11.0) p_try = 11.0;
            int8_t q_try = calc_init_q(th1_pair[a], th3_pair[b]);
            double tx_s = (double)rtx[0], ty_s = (double)rty[0];
            double x_s = (double)rx[0], y_s = (double)ry[0], z_s = (double)rz[0];
            double Q_s = (double)q_try / p_try;
            double ib1 = 0.0, ib2 = 0.0;
            if (!dc_swim_to_z_d(mf, sec + 1, x_s, y_s, z_s, tx_s, ty_s, Q_s, (double)rz[1], &ib1)) continue;
            double c2 = (x_s - (double)rx[1])*(x_s - (double)rx[1]) + (y_s - (double)ry[1])*(y_s - (double)ry[1]);
            if (!dc_swim_to_z_d(mf, sec + 1, x_s, y_s, z_s, tx_s, ty_s, Q_s, (double)rz[2], &ib2)) continue;
            c2 += (x_s - (double)rx[2])*(x_s - (double)rx[2]) + (y_s - (double)ry[2])*(y_s - (double)ry[2]);
            if (c2 < best_seed_chi2) {
                best_seed_chi2 = c2;
                best_th1 = th1_pair[a];
                best_th3 = th3_pair[b];
                best_ibdl = ib1 + ib2;
            }
        }
    }
    // Exact DCHBPostClusterAI.java:122: donotapplyCuts = true (NEVER apply SEEDCUT=5000 on AI/MLTD tracks!)
    if (best_ibdl <= 1e-6) best_ibdl = iBdl_init;
    if (best_ibdl <= 1e-6) return;
    int8_t q_est = calc_init_q(best_th1, best_th3);
    double p_est_d = calc_init_p(best_th1, best_th3, best_ibdl);
    if (p_est_d > 11.0) p_est_d = 11.0;
    if (p_est_d < 0.05) p_est_d = 0.05;
    float p_est = (float)p_est_d;

    // Pack all hits across present SLs sorted by layer 0..35
    DCTrackInput in{};
    FDTrackCand fc{};
    fc.ev = ev; fc.sec = (int8_t)(sec + 1); fc.q = q_est; fc.valid = 0;

    in.sector = sec + 1;
    in.is_tbt = 0;
    in.max_iter = 10; // Exact TrackCandListFinder.java:1160 kFit.totNumIter = 10!
    in.beta = 1.0;

    int nM = 0;
    // Exact Hit.calc_CellSize() = 0.5 * |xm(w=1) - xm(w=0)| (RoadFinder/HitReader: err = cell_size / sqrt(12))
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
            // Exact COATJAVA MeasVecsDoca.setMeasVecs: include double hits in HB KF!
            if (s.wires2[ly] > 0) {
                int w2 = s.wires2[ly] - 1;
                const DCWireGeom& wg2 = cal.dc_wires[(sec * 36 + sl * 6 + ly) * 112 + w2];
                ml.x0_1 = wg2.x0; ml.y0_1 = wg2.y0; ml.ux1 = wg2.ux; ml.uy1 = wg2.uy;
                ml.doca1 = 0.0f; ml.unc1 = unc;
            } else {
                ml.doca1 = -99.0f; ml.unc1 = 1.0f;
            }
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

    // Exact COATJAVA TrackCandListFinder.java:1152-1157 + StateVecsDoca.java:350-397 HB KF seeding:
    //   Prefer Region 2 cross (cr=1) unless pseudo-cross -> Region 1 cross (cr=0); swim backward to z0=meas[0].z!
    int cr = has_r[1] ? 1 : 0;
    double sx = (double)rx[cr], sy = (double)ry[cr], sz = (double)rz[cr];
    double stx = (double)rtx[cr], sty = (double)rty[cr];
    double sQ = (double)q_est / (double)p_est;
    double z0_hb = (double)in.meas[0].z;
    dc_swim_to_z_d(mf, sec + 1, sx, sy, sz, stx, sty, sQ, z0_hb);
    if (!isfinite(sx) || !isfinite(sy) || !isfinite(stx) || !isfinite(sty) ||
        fabs(sx) > 1000.0 || fabs(sy) > 1000.0 || fabs(stx) > 20.0 || fabs(sty) > 20.0) {
        return;
    }

    // Exact LineFitter slopeErr^2 & interceptErr^2 on R1 segments (SL0 & SL1) -> StateVecsDoca.init() diagonal cov!
    auto seg_fit_errs = [&](int sl, double& out_sl2, double& out_it2) -> bool {
        int sidx = cm.seg_idx[sl];
        if (sidx < 0) return false;
        const DCSegment& sg = segs[base_seg + sl * MAX_SEG_PER_SL + sidx];
        double sig = (double)cell_sz[sl] / (3.4641016151377544 * (double)COS6_C);
        double w = 1.0 / (sig * sig);
        double Sw = 0.0, Sz = 0.0, Szz = 0.0;
        for (int ly = 0; ly < 6; ++ly) {
            if (sg.wires[ly] <= 0) continue;
            int w0 = sg.wires[ly] - 1;
            double zi = (double)cal.dc_wires[(sec * 36 + sl * 6 + ly) * 112 + w0].z0;
            Sw += w; Sz += zi * w; Szz += zi * zi * w;
            if (sg.wires2[ly] > 0) {
                int w2 = sg.wires2[ly] - 1;
                double z2 = (double)cal.dc_wires[(sec * 36 + sl * 6 + ly) * 112 + w2].z0;
                Sw += w; Sz += z2 * w; Szz += z2 * z2 * w;
            }
        }
        double det = Sw * Szz - Sz * Sz;
        if (det < 1e-19) det = 1e-19;
        out_sl2 = Sw / det;
        out_it2 = Szz / det;
        return true;
    };
    double sl1_e2 = 0.0, it1_e2 = 0.0, sl2_e2 = 0.0, it2_e2 = 0.0;
    bool ok1 = seg_fit_errs(0, sl1_e2, it1_e2);
    bool ok2 = seg_fit_errs(1, sl2_e2, it2_e2);
    if (ok1 && !ok2) { sl2_e2 = sl1_e2; it2_e2 = it1_e2; }
    else if (!ok1 && ok2) { sl1_e2 = sl2_e2; it1_e2 = it2_e2; }
    else if (!ok1 && !ok2) { sl1_e2 = sl2_e2 = 2e-3; it1_e2 = it2_e2 = 100.0; }

    constexpr double CTAN6_2 = 9.514364454222585 * 9.514364454222585;
    double sum_sl2 = sl1_e2 + sl2_e2;
    double z_r1 = (double)rz[0];
    double eux2 = 0.25 * sum_sl2;
    double euy2 = 0.25 * CTAN6_2 * sum_sl2;
    double ex2  = 0.25 * (it1_e2 + it2_e2 + z_r1 * z_r1 * sum_sl2);
    double ey2  = 0.25 * CTAN6_2 * (it1_e2 + it2_e2 + z_r1 * z_r1 * sum_sl2);
    double epSq = 0.001 * (double)p_est * (double)p_est;

    int tidx = atomicAdd(n_fd_trks, 1);
    if (tidx >= max_fd_trks) return;
    int ev_slot = atomicAdd(ev_n_fd + ev, 1);
    if (ev_slot < MAX_FD_TRK_PER_EV) {
        ev_fd_ids[ev * MAX_FD_TRK_PER_EV + ev_slot] = tidx;
    }

    in.n_meas = nM;
    fc.n_meas = (int8_t)nM;
    fc.hb_beta = 1.0f;

    in.x  = sx;
    in.y  = sy;
    in.z  = z0_hb;
    in.tx = stx;
    in.ty = sty;
    in.Q  = sQ;

    in.cov[0]  = ex2;
    in.cov[6]  = ey2;
    in.cov[12] = eux2;
    in.cov[18] = euy2;
    in.cov[24] = epSq;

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

// Exact COATJAVA TimeToDistanceEstimator.interpolateOnGrid(): linear in B^2 on BfieldValues^2 = {0,1,2,3,4,5,6,7}
__device__ __forceinline__ float dc_t2d_invert_bgrid(
    float t_drift, float alpha_deg, float bfield, const DCT2DParam& tp, float dmax, int sl1)
{
    if (sl1 != 3 && sl1 != 4) return dc_t2d_invert(t_drift, alpha_deg, bfield, tp, dmax, sl1);
    float b2 = bfield * bfield;
    int ib = (int)floorf(b2);
    if (ib < 0) ib = 0;
    if (ib > 6) ib = 6;
    float f = fminf(1.0f, fmaxf(0.0f, b2 - (float)ib));
    float d1 = dc_t2d_invert(t_drift, alpha_deg, sqrtf((float)ib), tp, dmax, sl1);
    float d2 = dc_t2d_invert(t_drift, alpha_deg, sqrtf((float)(ib + 1)), tp, dmax, sl1);
    return d1 + f * (d2 - d1);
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

        float p = (float)(1.0 / fabs(ho.Qf));
        int8_t q = (ho.Qf >= 0.0) ? +1 : -1;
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

        // Exact COATJAVA TrackCandListFinder.java:423 + Trajectory.java:196-238:
        // DCHB calls 7-arg setTrackPars -> SwimToPlaneBoundary(0, (cos_s, sin_s, 0), -1) with _maxPathLength = 900 cm,
        // then HBEB Trajectory.SwimToSphere(175) requires |Vtx0| <= 175 cm to produce an FTOF trajectory!
        float hb_path_r3 = 0.0f;
        float hb_vtx_r2 = 0.0f;
        {
            constexpr float C60_hb[6] = {1.0f, 0.5f, -0.5f, -1.0f, -0.5f,  0.5f};
            constexpr float S60_hb[6] = {0.0f, 0.8660254038f, 0.8660254038f, 0.0f, -0.8660254038f, -0.8660254038f};
            float nx_pl = C60_hb[sec0], ny_pl = S60_hb[sec0];
            float sx = lxf, sy = lyf, sz = lzf;
            float sux = -uxf, suy = -uyf, suz = -uzf;
            float qp_b = -(float)q / fmaxf(p, 0.08f);
            float bvx = sx, bvy = sy, bvz = sz, bpath = 0.0f;
            float path_b = 0.0f;
            float prev_dot = sx * nx_pl + sy * ny_pl;
            auto hb_acc = [&](float x, float y, float z, float u_x, float u_y, float u_z,
                              float& ax, float& ay, float& az) {
                float bx, by, bz;
                magfield_lab_kG(mf, x, y, z, bx, by, bz);
                float c = qp_b * 0.000299792458f;
                ax = c * (u_y * bz - u_z * by);
                ay = c * (u_z * bx - u_x * bz);
                az = c * (u_x * by - u_y * bx);
            };
            for (int st = 0; st < 1200 && path_b < 900.0f; ++st) {
                float px0 = sx, py0 = sy, pz0 = sz, ppath = path_b;
                float hb_h = (sz < 150.0f) ? 0.5f : 1.5f;
                if (path_b + hb_h > 900.0f) hb_h = 900.0f - path_b;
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
                path_b += hb_h;
                float cur_dot = sx * nx_pl + sy * ny_pl;
                if (prev_dot > 0.0f && cur_dot <= 0.0f) {
                    float f = prev_dot / fmaxf(prev_dot - cur_dot, 1e-6f);
                    bvx = px0 + f * (sx - px0);
                    bvy = py0 + f * (sy - py0);
                    bvz = pz0 + f * (sz - pz0);
                    bpath = ppath + f * hb_h;
                    break;
                }
                prev_dot = cur_dot;
            }
            if (bpath <= 0.0f) { bvx = sx; bvy = sy; bvz = sz; bpath = path_b; }
            hb_path_r3 = bpath;
            hb_vtx_r2 = bvx*bvx + bvy*bvy + bvz*bvz;
            // Exact COATJAVA DCTBEngine/DCHB Vtx0.mag() > 500 cm cut (NOT |bvz|>55!)
            if (hb_vtx_r2 > 500.0f * 500.0f) {
                trk_ok[m] = 0;
                continue;
            }
        }

        // Exact Trajectory.java:196 SwimToSphere(175): Vtx0 fails HTCC sphere whenever |Vtx0| > 175 cm (regardless of z sign!)
        float dx0 = lx0 - cal.xb, dy0 = ly0 - cal.yb, dz0 = lz0 - cal.tz;
        float path_dc_end = hb_path_r3;
        bool hb_reaches_ftof = (hb_vtx_r2 <= 175.0f * 175.0f);

        // Intersect HB track with FTOF 1B (pan=1), 1A (pan=0), P2 (pan=2)
        float ft_x[3], ft_y[3], ft_z[3], ft_p[3];
        uint8_t ft_ok[3] = {0, 0, 0};
        if (hb_reaches_ftof) for (int pan = 0; pan < 3; ++pan) {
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
            float best_d = 18.0f; // Exact COATJAVA FTOF matching tolerance (prevents false HB triggers -> fake n_FD!)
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

// Exact FP64 backward/forward tilted-frame RK4 swim (matches COATJAVA RungeKuttaDoca.SwimToZ!)
// Used by k_dc_select_and_seed_hb (getTrackInitFit & StateVecsDoca.init) and k_dc_prep_tbt (initFromHB & F)!
__device__ __noinline__ bool dc_swim_to_z_d(
    const MagFieldDev& mf, int sector,
    double& x, double& y, double& z, double& tx, double& ty, double Q, double z_target,
    double* out_ibdl)
{
    constexpr double V_CONST = 0.0029979245;
    double qv = Q * V_CONST;
    float bxf, byf, bzf;
    magfield_tilted_T(mf, sector, (float)x, (float)y, (float)z, bxf, byf, bzf);
    double B = sqrt((double)bxf*bxf + (double)byf*byf + (double)bzf*bzf);
    double travel = (z_target > z) ? 1.0 : ((z_target < z) ? -1.0 : 0.0);
    if (out_ibdl) *out_ibdl = 0.0;
    if (travel == 0.0) return true;
    double stepSize = 1.0;
    double BatMeas = 0.0;
    double ibdl_acc = 0.0;

    auto eval_step = [&](double z0, double h, double x0, double y0, double tx0, double ty0,
                         double px, double py, double ptx, double pty,
                         double& kx, double& ky, double& ktx, double& kty, double& B_out,
                         double& bx_o, double& by_o, double& bz_o) {
        float bx, by, bz;
        magfield_tilted_T(mf, sector, (float)(x0 + h * px), (float)(y0 + h * py), (float)(z0 + h), bx, by, bz);
        double Bx = (double)bx, By = (double)by, Bz = (double)bz;
        bx_o = Bx; by_o = By; bz_o = Bz;
        B_out = sqrt(Bx*Bx + By*By + Bz*Bz);
        double ltx = tx0 + h * ptx;
        double lty = ty0 + h * pty;
        kx = ltx; ky = lty;
        double C = sqrt(1.0 + ltx*ltx + lty*lty);
        ktx = qv * C * (lty * (ltx * Bx + Bz) - (1.0 + ltx*ltx) * By);
        kty = qv * C * (-ltx * (lty * By + Bz) + (1.0 + lty*lty) * Bx);
    };

    int guard = 0;
    while (travel * z < travel * z_target && guard++ < 512) {
        double s = travel * stepSize;
        if (travel * (z + s) > travel * z_target) s = travel * fabs(z_target - z);
        double k1x,k1y,k1tx,k1ty, k2x,k2y,k2tx,k2ty, k3x,k3y,k3tx,k3ty, k4x,k4y,k4tx,k4ty, Blast = B;
        double bmx, bmy, bmz, bdx, bdy, bdz;
        eval_step(z, 0.0,     x, y, tx, ty, 0.0, 0.0, 0.0,  0.0,  k1x, k1y, k1tx, k1ty, Blast, bdx, bdy, bdz);
        eval_step(z, 0.5 * s, x, y, tx, ty, k1x, k1y, k1tx, k1ty, k2x, k2y, k2tx, k2ty, Blast, bmx, bmy, bmz);
        eval_step(z, 0.5 * s, x, y, tx, ty, k2x, k2y, k2tx, k2ty, k3x, k3y, k3tx, k3ty, Blast, bdx, bdy, bdz);
        eval_step(z, s,       x, y, tx, ty, k3x, k3y, k3tx, k3ty, k4x, k4y, k4tx, k4ty, Blast, bdx, bdy, bdz);
        double s6 = s * (1.0 / 6.0);
        double dx = s6 * (k1x  + 2.0*k2x  + 2.0*k3x  + k4x);
        double dy = s6 * (k1y  + 2.0*k2y  + 2.0*k3y  + k4y);
        x  += dx;
        y  += dy;
        tx += s6 * (k1tx + 2.0*k2tx + 2.0*k3tx + k4tx);
        ty += s6 * (k1ty + 2.0*k2ty + 2.0*k3ty + k4ty);
        z  += s;
        if (!isfinite(x) || !isfinite(y) || !isfinite(tx) || !isfinite(ty) || fabs(tx) > 25.0 || fabs(ty) > 25.0) {
            return false;
        }
        if (out_ibdl) {
            double cx_b = dy * bmz - s * bmy;
            double cy_b = s * bmx - dx * bmz;
            double cz_b = dx * bmy - dy * bmx;
            ibdl_acc += sqrt(cx_b*cx_b + cy_b*cy_b + cz_b*cz_b);
        }
        B = Blast;
        if (fabs(B - BatMeas) < 0.0001 && stepSize < 32.0) stepSize *= 2.0;
        BatMeas = B;
    }
    if (out_ibdl) *out_ibdl = ibdl_acc;
    return (guard < 512);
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

    DCTrackInput in = hb_in[i];
    FDTrackCand& fc = fd_trks[i];
    int sec0 = fc.sec - 1;
    // Exact COATJAVA 10.0.7 constants:
    //   dmax_t2d  = 2 * wpdist[sl] (TableLoader.calc_Time / Constants.wpdist)
    //   cell_size = 0.5 * |xm(w=1) - xm(w=0)| (Hit.calc_CellSize, used in FittedHit.get_PosErr & SecondariesRemover!)
    const float dmax_t2d[6]  = {0.772320f, 0.808440f, 1.243812f, 1.317194f, 1.870280f, 1.955964f};
    const float cell_size[6] = {0.672535f, 0.703983f, 1.083107f, 1.147011f, 1.628632f, 1.703239f};

    float beta_hb = fmaxf(0.15f, fminf(1.0f, fc.hb_beta));
    in.is_tbt = 1;
    in.max_iter = 30; // Exact KFitterDoca.totNumIter = 30
    in.beta = (double)beta_hb;
    in.x = ho.x0; in.y = ho.y0; in.z = ho.z0;
    in.tx = ho.tx0; in.ty = ho.ty0; in.Q = ho.Q0;

    for (int k = 0; k < 25; ++k) in.cov[k] = 0.0;
    // Initial placeholder; exact COATJAVA StateVecsDoca.initFromHB() + F() computed below once final z0 = in.meas[0].z is known!
    double f4 = 0.01 / fmax(fabs(ho.Qf), 0.05);
    in.cov[0]  = 1.0;
    in.cov[6]  = 1.0;
    in.cov[12] = 1.0;
    in.cov[18] = 1.0;
    in.cov[24] = f4 * f4;

    // 1) Compute exact unsigned drift distance d[k] via polyFcnMac + CorrectForB with exact T0(sec,sl),
    //    exact FittedHit.get_PosErr() using cell_size[sl] at trkAngle=0, and exact SecondariesRemover!
    float doca_mag[36];
    float h_perp[36];
    float doca2_mag[36];
    float sig2_arr[36];
    float dh_arr[36];
    float t_eff1_arr[36];
    float t_eff2_arr[36];
    float B_hit_arr[36];
    int8_t dh_sgn[36];
    uint8_t keep_hit[36];
    uint8_t has_ambig2[36];
    float tor_sgn = (mf.t_scale > 0.0f) ? 1.0f : ((mf.t_scale < 0.0f) ? -1.0f : 0.0f);

    auto reduce_alpha_deg = [](float alpha_rad) -> float {
        float a_red = fabsf(alpha_rad * 57.2957795f);
        while (a_red > 60.0f) a_red -= 60.0f;
        if (a_red > 30.0f) a_red = 60.0f - a_red;
        return a_red;
    };
    auto eval_doca_ang = [&](int sl, float t_eff_v, float trk_ang, float B_v) -> float {
        const DCT2DParam& tp = cal.dc_t2d[sec0 * 6 + sl];
        float dmax = dmax_t2d[sl];
        float theta0 = acosf(fmaxf(-1.0f, fminf(1.0f, 1.0f - 0.02f * B_v)));
        float a_red  = reduce_alpha_deg(atanf(trk_ang) - tor_sgn * theta0);
        float d_in   = dc_t2d_invert_bgrid(t_eff_v, a_red, B_v, tp, dmax, sl + 1);
        float db  = tp.distbeta * beta_hb * beta_hb;
        float db3 = db * db * db;
        float d3  = d_in * d_in * d_in;
        float ddb = (db3 + d3 > 1e-12f) ? (0.5f * db3 * d_in / (db3 + d3)) : 0.0f;
        return fmaxf(0.0f, d_in - ddb);
    };

    for (int k = 0; k < in.n_meas; ++k) {
        int sl = fc.hit_sl[k];
        const DCT2DParam& tp = cal.dc_t2d[sec0 * 6 + sl];
        float cs   = cell_size[sl];
        float t_drift = (float)fc.hit_tdc[k] - tp.deltanm;
        // Exact COATJAVA TableLoader.java:207-220 + TimeToDistanceEstimator.java:90 upper-edge 2-ns bin (+2 ns)
        // + ClusterFinder.java:376 RecomposeTrackClusters: initial doca evaluated at trkAngle = 1.0!
        float t_eff = (t_drift > 0.0f) ? (t_drift + 2.0f) : 0.0f;
        float B = ho.traj_B[k];
        t_eff1_arr[k] = t_eff;
        t_eff2_arr[k] = 0.0f;
        B_hit_arr[k]  = B;

        float d    = eval_doca_ang(sl, t_eff, 1.0f, B);
        float d_pe = eval_doca_ang(sl, t_eff, 0.0f, B);
        doca_mag[k] = d;
        h_perp[k]   = ho.traj_h0[k];

        // Exact COATJAVA FittedHit.get_PosErr() + CCDB doca_resolution (p1=0.16, p2=0.005, p3=0.1, p4=0.8, scale=1.0):
        // x = doca(trkAngle=0) / cell_size[sl] (NO cos(30-alpha), NO 1.038/1.030 fudge!)
        auto calc_doca_sig = [&](float dd_pe) -> float {
            float x = dd_pe / cs;
            float x2 = x * x, x4 = x2 * x2, x8 = x4 * x4;
            return (0.16f + 0.005f / ((0.1f + x) * (0.1f + x)) + 0.8f * x8) * 0.1f;
        };
        float sig = calc_doca_sig(d_pe);
        dh_sgn[k] = 0;
        has_ambig2[k] = 0;
        doca2_mag[k] = 0.0f;
        sig2_arr[k] = sig;
        dh_arr[k] = 0.0f;
        in.meas[k].doca1 = -99.0f;
        in.meas[k].unc1  = 1.0f;

        // Exact COATJAVA MeasVecsDoca.java:82-85: NEVER drop hits by |h_perp| > 2*dmax!
        keep_hit[k] = 1;
        in.meas[k].unc0 = sig * sig;

        // Exact COATJAVA ClusterCleanerUtilities.SecondariesRemover (lines 619-695, evaluated at trkAngle = 1.0):
        // Keep BOTH hits when confirmed between wires; otherwise flag layer as ambiguous {w0, w2}
        // for exact BestClusterSelector("LC") combinatorial selection below!
        if (fc.hit_wire2[k] > 0) {
            float t2     = (float)fc.hit_tdc2[k] - tp.deltanm;
            float t2_eff = (t2 > 0.0f) ? (t2 + 2.0f) : 0.0f;
            t_eff2_arr[k] = t2_eff;
            float d2     = eval_doca_ang(sl, t2_eff, 1.0f, B);
            float d2_pe  = eval_doca_ang(sl, t2_eff, 0.0f, B);
            float sig2   = calc_doca_sig(d2_pe);
            int w2_0 = fc.hit_wire2[k] - 1;
            const DCWireGeom& wg2 = cal.dc_wires[(sec0 * 36 + (int)fc.hit_lay[k]) * 112 + w2_0];
            float su = (wg2.uy >= 0.0f) ? 1.0f : -1.0f;
            float H0 = -su * wg2.uy, H1 = su * wg2.ux;
            float dh = H0 * (wg2.x0 - in.meas[k].x0_0) + H1 * (wg2.y0 - in.meas[k].y0_0);
            float wire_sep = fabsf(dh);
            float d_lo = fminf(d, d2), d_hi = fmaxf(d, d2);
            bool pass_between = ((d > 0.5f * cs && d2 > 0.5f * cs && (d + d2) > 1.6f * cs) ||
                                 (d_hi > 1e-4f && (d_lo / d_hi) >= 0.75f && (d + d2) >= 1.5f * cs));
            if (pass_between && wire_sep > 0.3f && abs(w2_0 - (int)fc.hit_wire[k]) == 1) {
                int8_t s0 = (dh >= 0.0f) ? 1 : -1;
                dh_sgn[k] = s0;
                doca2_mag[k] = d2;
                sig2_arr[k]  = sig2;
                dh_arr[k]    = dh;
                in.meas[k].x0_1  = wg2.x0; in.meas[k].y0_1 = wg2.y0;
                in.meas[k].ux1   = wg2.ux; in.meas[k].uy1  = wg2.uy;
                in.meas[k].unc1  = sig2 * sig2;
                in.meas[k].doca1 = -(float)s0 * d2;
            } else {
                has_ambig2[k] = 1;
                doca2_mag[k]  = d2;
                sig2_arr[k]   = sig2;
                dh_arr[k]     = dh;
            }
        }
    }

    // 2) Exact COATJAVA SecondariesRemover -> BestClusterSelector("LC") -> LRAmbiguityResolver -> Clus2 -> trkAngleFinal -> selectTimeBasedSegments:
    constexpr float T30_LC = 0.57735026919f;
    auto loc_y_lc = [&](int ly0, int w0) -> float {
        float y = (float)(w0 + 1) * (2.0f * T30_LC);
        if (((ly0 + 1) & 1) == 1) y += T30_LC;
        return y;
    };
    int n_valid_sl = 0;
    for (int sl = 0; sl < 6; ++sl) {
        float cs   = cell_size[sl];

        // 2a) Exact ClusterCleanerUtilities.SecondariesRemover + ClusterFitter.BestClusterSelector("LC"):
        //     Enumerate all 2^n_amb (<= 64) wire combinations for non-between-wires double-hit layers in this SL!
        int sl_ks[6]; int n_slk = 0;
        int amb_pos[6]; int n_amb = 0;
        for (int k = 0; k < in.n_meas && n_slk < 6; ++k) {
            if (fc.hit_sl[k] == sl && (keep_hit[k] || has_ambig2[k])) {
                if (has_ambig2[k]) amb_pos[n_amb++] = n_slk;
                sl_ks[n_slk++] = k;
            }
        }
        if (n_amb > 0 && n_slk >= 3) {
            int ncomb = 1 << n_amb;
            int best_cmask = 0;
            float best_lc_c2 = 1e30f;
            for (int cmask = 0; cmask < ncomb; ++cmask) {
                float sx = 0.f, sy = 0.f, sxx = 0.f, sxy = 0.f;
                float hx[12], hy[12];
                int nh_c = 0;
                for (int j = 0; j < n_slk; ++j) {
                    int k = sl_ks[j];
                    int ly_loc = (int)fc.hit_lay[k] - sl * 6;
                    float fx = (float)(ly_loc + 1);
                    int use_b = 0;
                    if (has_ambig2[k]) {
                        for (int a = 0; a < n_amb; ++a) {
                            if (amb_pos[a] == j) { use_b = (cmask >> a) & 1; break; }
                        }
                    }
                    int w_use = use_b ? ((int)fc.hit_wire2[k] - 1) : (int)fc.hit_wire[k];
                    float fy = loc_y_lc(ly_loc, w_use);
                    hx[nh_c] = fx; hy[nh_c] = fy; ++nh_c;
                    sx += fx; sy += fy; sxx += fx * fx; sxy += fx * fy;
                    if (dh_sgn[k] != 0 && fc.hit_wire2[k] > 0) {
                        // Confirmed between-wires double hit: BOTH hits belong to baseClusterHits!
                        float fy2 = loc_y_lc(ly_loc, (int)fc.hit_wire2[k] - 1);
                        hx[nh_c] = fx; hy[nh_c] = fy2; ++nh_c;
                        sx += fx; sy += fy2; sxx += fx * fx; sxy += fx * fy2;
                    }
                }
                float fn = (float)nh_c;
                float det = fmaxf(fn * sxx - sx * sx, 1e-12f);
                float slp = (fn * sxy - sx * sy) / det;
                float icp = (sy * sxx - sx * sxy) / det;
                float c2 = 0.f;
                for (int u = 0; u < nh_c; ++u) {
                    float r = hy[u] - (icp + slp * hx[u]);
                    c2 += r * r;
                }
                // Exact ClusterFitter.BestClusterSelector("LC"): strict < chisq with NO HB-track tie-breaker!
                if (c2 < best_lc_c2) {
                    best_lc_c2 = c2;
                    best_cmask = cmask;
                }
            }
            for (int a = 0; a < n_amb; ++a) {
                if ((best_cmask >> a) & 1) {
                    int k = sl_ks[amb_pos[a]];
                    int w2_0 = fc.hit_wire2[k] - 1;
                    const DCWireGeom& wg2 = cal.dc_wires[(sec0 * 36 + (int)fc.hit_lay[k]) * 112 + w2_0];
                    in.meas[k].x0_0 = wg2.x0;
                    in.meas[k].y0_0 = wg2.y0;
                    in.meas[k].ux0  = wg2.ux;
                    in.meas[k].uy0  = wg2.uy;
                    doca_mag[k]     = doca2_mag[k];
                    t_eff1_arr[k]   = t_eff2_arr[k];
                    h_perp[k]      -= dh_arr[k];
                    fc.hit_wire[k]  = (int16_t)w2_0;
                    fc.hit_tdc[k]   = fc.hit_tdc2[k];
                    keep_hit[k]     = 1;
                    in.meas[k].unc0 = sig2_arr[k] * sig2_arr[k];
                }
            }
        }

        int ks[6]; int nk = 0;
        for (int k = 0; k < in.n_meas && nk < 6; ++k) {
            if (fc.hit_sl[k] == sl && keep_hit[k]) ks[nk++] = k;
        }
        if (nk < 3) {
            for (int j = 0; j < nk; ++j) {
                keep_hit[ks[j]] = 0;
                in.meas[ks[j]].doca1 = -99.0f;
            }
            continue;
        }

        // Exact COATJAVA ClusterCleanerUtilities.LRAmbiguityResolver + ClusterFinder.java:423-510 (Clus2 + trkAngleFinal)!
        {
            constexpr float COS6_DC = 0.994521895f;
            bool is_brick_wall = (nk == 6);
            int w0_bw = fc.hit_wire[ks[0]];
            bool has_double_sl = false;
            float zs[6], wp[6], wt[6], wp2[6], wt2[6], zm = 0.f;
            int n_tot_pts = 0;
            for (int j = 0; j < nk; ++j) {
                int k = ks[j];
                if (fc.hit_wire[k] != w0_bw || dh_sgn[k] != 0) is_brick_wall = false;
                const DCMeasLayer& m = in.meas[k];
                float su = (m.uy0 >= 0.0f) ? 1.0f : -1.0f;
                float H0 = -su * m.uy0, H1 = su * m.ux0;
                wp[j] = H0 * m.x0_0 + H1 * m.y0_0;
                zs[j] = m.z;
                wt[j] = 1.0f / fmaxf(m.unc0, 1e-4f);
                zm += zs[j];
                ++n_tot_pts;
                if (dh_sgn[k] != 0) {
                    has_double_sl = true;
                    wp2[j] = wp[j] + dh_arr[k];
                    wt2[j] = 1.0f / fmaxf(in.meas[k].unc1, 1e-4f);
                    zm += zs[j];
                    ++n_tot_pts;
                } else {
                    wp2[j] = 0.f; wt2[j] = 0.f;
                }
            }
            zm /= (float)n_tot_pts;
            float wp0 = wp[0];
            float W0 = 0.f, Wz = 0.f, Wzz = 0.f;
            for (int j = 0; j < nk; ++j) {
                zs[j] -= zm;
                wp[j] -= wp0;
                W0  += wt[j];
                Wz  += wt[j] * zs[j];
                Wzz += wt[j] * zs[j] * zs[j];
                if (dh_sgn[ks[j]] != 0) {
                    wp2[j] -= wp0;
                    W0  += wt2[j];
                    Wz  += wt2[j] * zs[j];
                    Wzz += wt2[j] * zs[j] * zs[j];
                }
            }
            float Wdet = fmaxf(W0 * Wzz - Wz * Wz, 1e-12f);

            // Exact TSC weighted line fit: returns chisq and slope_TSC = d(x_wire + LR*doca/MPCorr)/dz!
            auto eval_tsc_fit = [&](const float* sgn_j, const float* d1_j, const float* d2_j, float trk_ang, float& out_slp) -> float {
                float cosTk = rsqrtf(trk_ang * trk_ang + 1.0f);
                float mp = (cosTk > 0.8f && cosTk <= 1.0f) ? cosTk : 1.0f;
                float scale_d = COS6_DC / mp;
                float Wy = 0.f, Wzy = 0.f, y1[6], y2[6];
                for (int j = 0; j < nk; ++j) {
                    y1[j] = wp[j] + sgn_j[j] * (d1_j[j] * scale_d);
                    Wy  += wt[j] * y1[j];
                    Wzy += wt[j] * zs[j] * y1[j];
                    if (dh_sgn[ks[j]] != 0) {
                        y2[j] = wp2[j] - sgn_j[j] * (d2_j[j] * scale_d);
                        Wy  += wt2[j] * y2[j];
                        Wzy += wt2[j] * zs[j] * y2[j];
                    }
                }
                float a = (Wy * Wzz - Wz * Wzy) / Wdet;
                float b = (W0 * Wzy - Wz * Wy) / Wdet;
                float err = 0.0f;
                for (int j = 0; j < nk; ++j) {
                    float r = y1[j] - (a + b * zs[j]);
                    err += wt[j] * r * r;
                    if (dh_sgn[ks[j]] != 0) {
                        float r2 = y2[j] - (a + b * zs[j]);
                        err += wt2[j] * r2 * r2;
                    }
                }
                out_slp = b / COS6_DC;
                return err;
            };

            // 2b) Exact LRAmbiguityResolver + Clus2 at trkAngle = 1.0 (MPCorr = 1.0)!
            float d1_init[6], d2_init[6];
            for (int j = 0; j < nk; ++j) {
                d1_init[j] = doca_mag[ks[j]];
                d2_init[j] = (dh_sgn[ks[j]] != 0) ? doca2_mag[ks[j]] : 0.0f;
            }
            int nmask = 1 << nk;
            int best_mask = 0;
            float best_err = 1e30f;
            for (int mask = 0; mask < nmask; ++mask) {
                if (is_brick_wall && __popc(mask) != 3) continue;
                bool ok = true;
                float sgn_try[6];
                for (int j = 0; j < nk; ++j) {
                    int8_t ds = dh_sgn[ks[j]];
                    int8_t bs = ((mask >> j) & 1) ? 1 : -1;
                    if (ds != 0 && bs != ds) { ok = false; break; }
                    sgn_try[j] = (float)bs;
                }
                if (!ok) continue;
                float dummy_slp = 0.f;
                float err = eval_tsc_fit(sgn_try, d1_init, d2_init, 1.0f, dummy_slp);
                if (err < best_err) { best_err = err; best_mask = mask; }
            }
            bool add_clus2 = false;
            if (!has_double_sl) {
                int flip_mask = (~best_mask) & (nmask - 1);
                if (!is_brick_wall || __popc(flip_mask) == 3) {
                    float sgn_fl[6], dummy_slp = 0.f;
                    for (int j = 0; j < nk; ++j) sgn_fl[j] = ((flip_mask >> j) & 1) ? 1.0f : -1.0f;
                    float flip_err = eval_tsc_fit(sgn_fl, d1_init, d2_init, 1.0f, dummy_slp);
                    if (fabsf(flip_err - best_err) < 1.0f) {
                        add_clus2 = true;
                    }
                }
            }

            // 2c) Exact ClusterFinder.java:478-510 trkAngleFinal iterative convergence per cluster!
            auto refine_trk_angle = [&](const float* sgn_j, float* out_d1, float* out_d2) {
                float d1_c[6], d2_c[6];
                for (int j = 0; j < nk; ++j) { d1_c[j] = d1_init[j]; d2_c[j] = d2_init[j]; }
                float slp_c = 1.0f;
                eval_tsc_fit(sgn_j, d1_c, d2_c, 1.0f, slp_c);
                for (int j = 0; j < nk; ++j) {
                    int k = ks[j];
                    d1_c[j] = eval_doca_ang(sl, t_eff1_arr[k], slp_c, B_hit_arr[k]);
                    if (dh_sgn[k] != 0) d2_c[j] = eval_doca_ang(sl, t_eff2_arr[k], slp_c, B_hit_arr[k]);
                }
                float prev_c2 = 1e30f;
                float trk_ang_final = 0.0f;
                for (int it = 0; it < 12; ++it) {
                    float next_slp = slp_c;
                    float c2 = eval_tsc_fit(sgn_j, d1_c, d2_c, slp_c, next_slp);
                    if (prev_c2 - c2 > 1e-6f) {
                        for (int j = 0; j < nk; ++j) {
                            int k = ks[j];
                            d1_c[j] = eval_doca_ang(sl, t_eff1_arr[k], next_slp, B_hit_arr[k]);
                            if (dh_sgn[k] != 0) d2_c[j] = eval_doca_ang(sl, t_eff2_arr[k], next_slp, B_hit_arr[k]);
                        }
                        trk_ang_final = next_slp;
                        slp_c = next_slp;
                        prev_c2 = c2;
                    } else {
                        break;
                    }
                }
                for (int j = 0; j < nk; ++j) {
                    int k = ks[j];
                    out_d1[j] = eval_doca_ang(sl, t_eff1_arr[k], trk_ang_final, B_hit_arr[k]);
                    if (dh_sgn[k] != 0) out_d2[j] = eval_doca_ang(sl, t_eff2_arr[k], trk_ang_final, B_hit_arr[k]);
                    else out_d2[j] = 0.0f;
                }
            };

            float sgn_best[6], d1_fin[6], d2_fin[6];
            for (int j = 0; j < nk; ++j) sgn_best[j] = ((best_mask >> j) & 1) ? 1.0f : -1.0f;
            refine_trk_angle(sgn_best, d1_fin, d2_fin);

            // Exact SegmentFinder.selectTimeBasedSegments (after FindTimeBasedClusters): AveDoca < 1.2 * AveCelSz!
            float sum_doca_sl = 0.0f;
            int n_doca_sl = 0;
            for (int j = 0; j < nk; ++j) {
                sum_doca_sl += d1_fin[j]; ++n_doca_sl;
                if (dh_sgn[ks[j]] != 0) { sum_doca_sl += d2_fin[j]; ++n_doca_sl; }
            }
            if (sum_doca_sl >= 1.2f * (float)n_doca_sl * cs) {
                for (int j = 0; j < nk; ++j) {
                    keep_hit[ks[j]] = 0;
                    in.meas[ks[j]].doca1 = -99.0f;
                }
                continue;
            }

            if (add_clus2) {
                float sgn_flip[6], d1_fl[6], d2_fl[6];
                for (int j = 0; j < nk; ++j) sgn_flip[j] = -sgn_best[j];
                refine_trk_angle(sgn_flip, d1_fl, d2_fl);
                // Exact COATJAVA ClusterFinder.java:434-474: primary cluster (clus, +sgn_best) is doca0, mirror (Clus2, -sgn_best) is doca1!
                for (int j = 0; j < nk; ++j) {
                    int k = ks[j];
                    in.meas[k].doca0 =  sgn_best[j] * d1_fin[j];
                    in.meas[k].x0_1  = in.meas[k].x0_0;
                    in.meas[k].y0_1  = in.meas[k].y0_0;
                    in.meas[k].ux1   = in.meas[k].ux0;
                    in.meas[k].uy1   = in.meas[k].uy0;
                    in.meas[k].unc1  = in.meas[k].unc0;
                    in.meas[k].doca1 = -sgn_best[j] * d1_fl[j];
                }
            } else {
                for (int j = 0; j < nk; ++j) {
                    int k = ks[j];
                    in.meas[k].doca0 = sgn_best[j] * d1_fin[j];
                    if (dh_sgn[k] != 0) {
                        in.meas[k].doca1 = -sgn_best[j] * d2_fin[j];
                    }
                }
            }
        }
        ++n_valid_sl;
    }

    // Compact kept hits so KF & NDF exclude dropped outliers cleanly (exact COATJAVA DCTBEngine >= 5 valid SLs!)
    int n_kept = 0;
    for (int k = 0; k < in.n_meas; ++k) {
        if (!keep_hit[k]) continue;
        if (n_kept != k) {
            in.meas[n_kept]      = in.meas[k];
            fc.hit_tdc[n_kept]   = fc.hit_tdc[k];
            fc.hit_sl[n_kept]    = fc.hit_sl[k];
            fc.hit_lay[n_kept]   = fc.hit_lay[k];
            fc.hit_wire[n_kept]  = fc.hit_wire[k];
            fc.hit_wire2[n_kept] = fc.hit_wire2[k];
            fc.hit_tdc2[n_kept]  = fc.hit_tdc2[k];
        }
        ++n_kept;
    }
    if (n_valid_sl < 5 || n_kept < 15) return; // Exact DCTBEngine.java:222!

    // Exact COATJAVA StateVecsDoca.initFromHB() + StateVecsDoca.F(sector, z0, HBFinalSV):
    //   Swim HB final state (ho.xf, yf, zf, txf, tyf, Qf) backward to z0 = in.meas[0].z AND compute exact
    //   torus magnetic-lens diagonal Jacobian F[0..3]^2 (e.g. F^2 = [1.72, 0.36, 1.47, 0.31] for inbending e-)!
    {
        double z0_t = (double)in.meas[0].z;
        double sx = ho.xf, sy = ho.yf, sz = ho.zf, stx = ho.txf, sty = ho.tyf, sQ = ho.Qf;
        dc_swim_to_z_d(mf, fc.sec, sx, sy, sz, stx, sty, sQ, z0_t);
        if (isfinite(sx) && isfinite(sy) && isfinite(stx) && isfinite(sty) &&
            fabs(sx) < 500.0 && fabs(sy) < 500.0 && fabs(stx) < 10.0 && fabs(sty) < 10.0) {
            in.x = sx; in.y = sy; in.z = z0_t; in.tx = stx; in.ty = sty; in.Q = sQ;
        } else if (fabs(z0_t - ho.z0) > 1e-4) {
            double dz_shift = z0_t - ho.z0;
            in.x = ho.x0 + ho.tx0 * dz_shift;
            in.y = ho.y0 + ho.ty0 * dz_shift;
            in.z = z0_t;
        }
        auto eval_F_diag = [&](int comp, double delta) -> double {
            double xp = ho.xf, yp = ho.yf, zp = ho.zf, txp = ho.txf, typ = ho.tyf;
            double xm = ho.xf, ym = ho.yf, zm = ho.zf, txm = ho.txf, tym = ho.tyf;
            if (comp == 0)      { xp  += 0.5 * delta; xm  -= 0.5 * delta; }
            else if (comp == 1) { yp  += 0.5 * delta; ym  -= 0.5 * delta; }
            else if (comp == 2) { txp += 0.5 * delta; txm -= 0.5 * delta; }
            else                { typ += 0.5 * delta; tym -= 0.5 * delta; }
            dc_swim_to_z_d(mf, fc.sec, xp, yp, zp, txp, typ, sQ, z0_t);
            dc_swim_to_z_d(mf, fc.sec, xm, ym, zm, txm, tym, sQ, z0_t);
            double diff = (comp == 0) ? (xp - xm) : ((comp == 1) ? (yp - ym) : ((comp == 2) ? (txp - txm) : (typ - tym)));
            double fv = diff / delta;
            double f2 = fv * fv;
            return (isfinite(f2) && f2 >= 1e-6) ? f2 : 1.0;
        };
        in.cov[0]  = eval_F_diag(0, 0.05);
        in.cov[6]  = eval_F_diag(1, 0.05);
        in.cov[12] = eval_F_diag(2, 0.001);
        in.cov[18] = eval_F_diag(3, 0.001);
        double f4_exact = 0.01 / fmax(fabs(sQ), 0.05);
        in.cov[24] = f4_exact * f4_exact;
    }
    in.n_meas = n_kept;
    fc.n_meas = (int8_t)n_kept;

    int tb_idx = atomicAdd(n_tb, 1);
    tb_map[tb_idx] = i;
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
    if (to.fit_failed || isnan(to.chi2) || to.ndf < 10 || (to.chi2 / (double)to.ndf) > 25000.0 || fabs(to.Qf) < 0.04 || fabs(to.Qf) > 12.0) return;

    int sec = fc.sec;
    int sec0 = sec - 1;
    // Exact DCTBEngine.java:241-243: use finalStateVec (to.xf/yf/zf/txf/tyf/Qf) consistently!
    double p_d = 1.0 / fabs(to.Qf);
    float p = (float)p_d;
    int8_t q = (to.Qf >= 0.0) ? +1 : -1;

    // Exact FP64 tilted -> Lab transform for backward beamline swim (matches COATJAVA Swim.SwimToBeamLine!)
    auto tilted_to_lab_d = [](int sector, double txp, double typ, double tzp,
                              double& lx, double& ly, double& lz) {
        constexpr double COS25 = 0.9063077870366499;
        constexpr double SIN25 = 0.4226182617406994;
        double sx =  COS25 * txp + SIN25 * tzp;
        double sy =  typ;
        double sz = -SIN25 * txp + COS25 * tzp;
        constexpr double C60[6] = {1.0, 0.5, -0.5, -1.0, -0.5,  0.5};
        constexpr double S60[6] = {0.0, 0.8660254037844386, 0.8660254037844386, 0.0, -0.8660254037844386, -0.8660254037844386};
        int s0 = (sector - 1) % 6;
        lx = C60[s0] * sx - S60[s0] * sy;
        ly = S60[s0] * sx + C60[s0] * sy;
        lz = sz;
    };

    // Exact COATJAVA TrackCandListFinder.java:543-553: swim backward from R3 (to.xf/yf/zf/txf/tyf/Qf) to beamline!
    double lx_r3, ly_r3, lz_r3, ux_r3, uy_r3, uz_r3;
    tilted_to_lab_d(sec, to.xf, to.yf, to.zf, lx_r3, ly_r3, lz_r3);
    double inv_nf = 1.0 / sqrt(1.0 + to.txf*to.txf + to.tyf*to.tyf);
    tilted_to_lab_d(sec, to.txf * inv_nf, to.tyf * inv_nf, inv_nf, ux_r3, uy_r3, uz_r3);

    struct LabStateD { double x, y, z, ux, uy, uz, path; };
    LabStateD st_bwd{lx_r3, ly_r3, lz_r3, -ux_r3, -uy_r3, -uz_r3, 0.0};
    double q_over_p_bwd = -(double)q / p_d;
    constexpr double K_CD = 0.000299792458; // 0.00299792458 * 0.1 (kG -> Tesla)
    double xb_d = (double)cal.xb, yb_d = (double)cal.yb;

    auto lab_accel_d = [&](double x, double y, double z, double ux, double uy, double uz, double qp,
                           double& ax, double& ay, double& az) {
        float bxf, byf, bzf;
        magfield_lab_kG(mf, (float)x, (float)y, (float)z, bxf, byf, bzf);
        double bx = (double)bxf, by = (double)byf, bz = (double)bzf;
        double c = qp * K_CD;
        ax = c * (uy * bz - uz * by);
        ay = c * (uz * bx - ux * bz);
        az = c * (ux * by - uy * bx);
    };

    auto rk4_step_d = [&](const LabStateD& s, double h, double qp) -> LabStateD {
        double a1x, a1y, a1z, a2x, a2y, a2z, a3x, a3y, a3z, a4x, a4y, a4z;
        lab_accel_d(s.x, s.y, s.z, s.ux, s.uy, s.uz, qp, a1x, a1y, a1z);
        double u2x = s.ux + 0.5*h*a1x, u2y = s.uy + 0.5*h*a1y, u2z = s.uz + 0.5*h*a1z;
        lab_accel_d(s.x + 0.5*h*s.ux, s.y + 0.5*h*s.uy, s.z + 0.5*h*s.uz, u2x, u2y, u2z, qp, a2x, a2y, a2z);
        double u3x = s.ux + 0.5*h*a2x, u3y = s.uy + 0.5*h*a2y, u3z = s.uz + 0.5*h*a2z;
        lab_accel_d(s.x + 0.5*h*u2x, s.y + 0.5*h*u2y, s.z + 0.5*h*u2z, u3x, u3y, u3z, qp, a3x, a3y, a3z);
        double u4x = s.ux + h*a3x, u4y = s.uy + h*a3y, u4z = s.uz + h*a3z;
        lab_accel_d(s.x + h*u3x, s.y + h*u3y, s.z + h*u3z, u4x, u4y, u4z, qp, a4x, a4y, a4z);

        LabStateD out;
        out.x  = s.x  + (h / 6.0) * (s.ux + 2.0*u2x + 2.0*u3x + u4x);
        out.y  = s.y  + (h / 6.0) * (s.uy + 2.0*u2y + 2.0*u3y + u4y);
        out.z  = s.z  + (h / 6.0) * (s.uz + 2.0*u2z + 2.0*u3z + u4z);
        out.ux = s.ux + (h / 6.0) * (a1x  + 2.0*a2x + 2.0*a3x + a4x);
        out.uy = s.uy + (h / 6.0) * (a1y  + 2.0*a2y + 2.0*a3y + a4y);
        out.uz = s.uz + (h / 6.0) * (a1z  + 2.0*a2z + 2.0*a3z + a4z);
        double inv_u = 1.0 / sqrt(out.ux*out.ux + out.uy*out.uy + out.uz*out.uz);
        out.ux *= inv_u; out.uy *= inv_u; out.uz *= inv_u;
        out.path = s.path + h;
        return out;
    };

    // Exact COATJAVA Swim.SwimToBeamLine + BeamLineSwimStopper + RungeKutta.uniformStep in FP64:
    //   Swimmer.java:832 uses ntotal=(int)(9.0/0.0005)=18000 -> h = 900.0 / 17999.0 cm!
    //   Stepping by 10*H_UNIT -> 4*H_UNIT -> 1*H_UNIT phase-locks our 0.05 cm grid identically to COATJAVA!
    constexpr double H_UNIT = 900.0 / 17999.0;
    double best_r2 = 1e20;
    LabStateD best_st = st_bwd;
    bool crossed_min = false;

    for (int step = 0; step < 2400 && st_bwd.path < 900.0; ++step) {
        double dx_c = st_bwd.x - xb_d, dy_c = st_bwd.y - yb_d;
        double r_cur = sqrt(dx_c*dx_c + dy_c*dy_c);
        double h = (r_cur < 3.0) ? H_UNIT : ((r_cur < 25.0) ? (4.0 * H_UNIT) : (10.0 * H_UNIT));
        st_bwd = rk4_step_d(st_bwd, h, q_over_p_bwd);

        double r2 = (st_bwd.x - xb_d)*(st_bwd.x - xb_d) + (st_bwd.y - yb_d)*(st_bwd.y - yb_d);
        if (st_bwd.z < 200.0) {
            if (r2 < best_r2) {
                best_r2 = r2;
                best_st = st_bwd;
            } else {
                // Exact BeamLineSwimStopper: return st.lastElement() (first 0.05 cm step where r > min)!
                best_st = st_bwd;
                crossed_min = true;
                break;
            }
        }
    }

    double ux_fwd = -best_st.ux, uy_fwd = -best_st.uy, uz_fwd = -best_st.uz;
    double ds = 0.0;
    if (!crossed_min) {
        double ut2 = ux_fwd*ux_fwd + uy_fwd*uy_fwd;
        ds = (ut2 > 1e-10) ? -((best_st.x - xb_d)*ux_fwd + (best_st.y - yb_d)*uy_fwd) / ut2 : 0.0;
        ds = fmax(-2.0, fmin(2.0, ds));
    }

    fc.vx = (float)(best_st.x + ds * ux_fwd);
    fc.vy = (float)(best_st.y + ds * uy_fwd);
    fc.vz = (float)(best_st.z + ds * uz_fwd);
    fc.px = (float)(p_d * ux_fwd);
    fc.py = (float)(p_d * uy_fwd);
    fc.pz = (float)(p_d * uz_fwd);
    fc.p  = p;
    fc.q  = q;
    fc.chi2 = (float)to.chi2;
    fc.ndf  = (int16_t)to.ndf;
    double path_r3 = best_st.path - ds;
    fc.path_vtx_dc1 = (float)(path_r3 - (to.path_dc - to.dpath0));
    // Exact DCTBEngine.java:254: Vtx0.mag() > 500 cm (NO artificial |vz|>100 cut!)
    if ((fc.vx*fc.vx + fc.vy*fc.vy + fc.vz*fc.vz) > (500.0f * 500.0f)) return;
    if ((fc.vx*fc.vx + fc.vy*fc.vy + fc.vz*fc.vz) > (175.0f * 175.0f) && fc.vz > 0.0f) return;
    if (path_r3 < 200.0) return;

    struct LabState { float x, y, z, ux, uy, uz, path; };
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
        const float h = 2.5f;
        int n_found = 0;
        bool reached_592 = ((float)to.zf >= 592.0f);
        constexpr float C60_f[6] = {1.0f, 0.5f, -0.5f, -1.0f, -0.5f,  0.5f};
        constexpr float S60_f[6] = {0.0f, 0.8660254038f, 0.8660254038f, 0.0f, -0.8660254038f, -0.8660254038f};
        float c60s = C60_f[sec0], s60s = S60_f[sec0];
        for (int step = 0; step < 150 && (n_found < 6 || !reached_592); ++step) {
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
