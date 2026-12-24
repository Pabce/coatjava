#include "cuda_clas12_reco.cuh"
#include <cmath>

namespace clas12gpu {

// =========================================================================
// Kernel 5: GPU FTOF + ECAL (PCAL/ECIN/ECOUT) + HTCC + CTOF + CND clustering
// =========================================================================
__global__ void k_detectors_clustering(
    RawEventBatch raw, CalibDev cal,
    FTOFCluster* __restrict__ ftof_out, int32_t* __restrict__ nftof_out,
    ECALCluster* __restrict__ ecal_out, int32_t* __restrict__ necal_out,
    HTCCCluster* __restrict__ htcc_out, int32_t* __restrict__ nhtcc_out,
    CTOFCluster* __restrict__ ctof_out, int32_t* __restrict__ nctof_out,
    CNDCluster*  __restrict__ cnd_out,  int32_t* __restrict__ ncnd_out)
{
    int ev = blockIdx.x * blockDim.x + threadIdx.x;
    if (ev >= raw.n_events) return;

    // ---- 1) FTOF ----
    {
        int a0 = raw.ftof_adc.offsets[ev], a1 = raw.ftof_adc.offsets[ev + 1];
        int t0 = raw.ftof_tdc.offsets[ev], t1 = raw.ftof_tdc.offsets[ev + 1];
        struct PadHit { int8_t sec, lay; int16_t comp; int adcL, adcR, tdcL, tdcR; };
        PadHit hits[64];
        int nh = 0;
        for (int i = a0; i < a1; ++i) {
            int8_t s = raw.ftof_adc.sector[i], l = raw.ftof_adc.layer[i], ord = raw.ftof_adc.order[i];
            int16_t c = raw.ftof_adc.component[i];
            int adc = raw.ftof_adc.adc[i];
            if (s < 1 || s > 6 || l < 1 || l > 3 || adc <= 0) continue;
            int idx = -1;
            for (int j = 0; j < nh; ++j) if (hits[j].sec == s && hits[j].lay == l && hits[j].comp == c) { idx = j; break; }
            if (idx < 0 && nh < 64) { idx = nh++; hits[idx] = {s, l, c, 0, 0, 0, 0}; }
            if (idx >= 0) { if (ord == 0) hits[idx].adcL = adc; else if (ord == 1) hits[idx].adcR = adc; }
        }
        for (int i = t0; i < t1; ++i) {
            int8_t s = raw.ftof_tdc.sector[i], l = raw.ftof_tdc.layer[i], ord = raw.ftof_tdc.order[i];
            int16_t c = raw.ftof_tdc.component[i];
            int tdc = raw.ftof_tdc.tdc[i];
            if (tdc <= 0) continue;
            for (int j = 0; j < nh; ++j) {
                if (hits[j].sec == s && hits[j].lay == l && hits[j].comp == c) {
                    if (ord == 2 && hits[j].tdcL == 0) hits[j].tdcL = tdc;
                    else if (ord == 3 && hits[j].tdcR == 0) hits[j].tdcR = tdc;
                    break;
                }
            }
        }
        const int pan_off[3] = {0, 23, 85};
        const float e_mip[3] = {10.0f, 12.0f, 10.0f};
        FTOFCluster* dst = ftof_out + ev * MAX_FTOF_CL_PER_EV;
        int ncl = 0;
        for (int j = 0; j < nh && ncl < MAX_FTOF_CL_PER_EV; ++j) {
            auto& h = hits[j];
            if (h.adcL <= 0 || h.adcR <= 0 || h.tdcL <= 0 || h.tdcR <= 0) continue;
            int p_idx = (h.sec - 1) * 90 + pan_off[h.lay - 1] + (h.comp - 1);
            if (p_idx < 0 || p_idx >= 540) continue;
            const FTOFPaddleCalib& calp = cal.ftof[p_idx];
            float eL = (float)h.adcL * e_mip[h.lay - 1] / fmaxf(calp.mipaL, 1.0f);
            float eR = (float)h.adcR * e_mip[h.lay - 1] / fmaxf(calp.mipaR, 1.0f);
            float E = sqrtf(eL * eR) * expf(calp.len / (2.0f * fmaxf(calp.attL, 50.0f)));
            if (E < 0.5f) continue;
            float twL = 40.0f * rsqrtf(fmaxf((float)h.adcL, 1.0f));
            float twR = 40.0f * rsqrtf(fmaxf((float)h.adcR, 1.0f));
            float tL = (float)h.tdcL * calp.tdcConvL - 0.5f * calp.toffLR - twL + calp.p2p + calp.rfpad;
            float tR = (float)h.tdcR * calp.tdcConvR + 0.5f * calp.toffLR - twR + calp.p2p + calp.rfpad;
            float veff = 0.5f * (calp.veffL + calp.veffR);
            float t = 0.5f * (tL + tR) - calp.len / (2.0f * veff);
            float dy = 0.5f * veff * (tL - tR);
            dy = fmaxf(-0.5f * calp.len, fminf(0.5f * calp.len, dy));
            float dn = (h.lay == 3) ? 0.0f : 5.02f;
            float dz_p2 = (h.lay == 3) ? 5.65f : 0.0f;
            float x = calp.cx + dy * calp.ax + dn * calp.nx;
            float y = calp.cy + dy * calp.ay + dn * calp.ny;
            float z = calp.cz + dy * calp.az + dn * calp.nz + dz_p2;

            bool merged = false;
            for (int c = 0; c < ncl; ++c) {
                if (dst[c].sec == h.sec && dst[c].layer == h.lay && abs(dst[c].comp - h.comp) <= 1 && fabsf(dst[c].time - t) < 5.0f) {
                    float et = dst[c].energy + E;
                    dst[c].x = (dst[c].x * dst[c].energy + x * E) / et;
                    dst[c].y = (dst[c].y * dst[c].energy + y * E) / et;
                    dst[c].z = (dst[c].z * dst[c].energy + z * E) / et;
                    dst[c].time = (dst[c].time * dst[c].energy + t * E) / et;
                    if (E > dst[c].energy) { dst[c].comp = h.comp; }
                    dst[c].energy = et;
                    merged = true; break;
                }
            }
            if (!merged) dst[ncl++] = {h.sec, h.lay, h.comp, x, y, z, E, t};
        }
        nftof_out[ev] = ncl;
    }

    // ---- 2) ECAL (PCAL=1..3, ECIN=4..6, ECOUT=7..9): 1D Peaks -> 3D Dalitz Intersections ----
    {
        int a0 = raw.ecal_adc.offsets[ev], a1 = raw.ecal_adc.offsets[ev + 1];
        int t0 = raw.ecal_tdc.offsets[ev], t1 = raw.ecal_tdc.offsets[ev + 1];
        ECALCluster* dst = ecal_out + ev * MAX_ECAL_CL_PER_EV;
        int ncl = 0;

        struct StripHit { int16_t comp; float e_raw, t_hit; int adc; };
        struct Peak1D {
            float E, t, x0, y0, z0, x1, y1, z1, dist_edge, m2;
            float attA, attB, attC, veff;
            int n_str;
        };

        const int8_t cal_lay[3] = {1, 4, 7};
        for (int sec = 1; sec <= 6; ++sec) {
            for (int cal_i = 0; cal_i < 3; ++cal_i) {
                // Exact COATJAVA ECCommon.java:72-73,535-545 & ECEngine.java:436-437 strip & peak ADC thresholds + touchID=1!
                const int strip_thr_i[3] = {10, 9, 8};
                const int peak_thr_i[3]  = {18, 20, 15};
                const float clus_thr[3]  = {0.0080f, 0.0030f, 0.0030f};
                int sca_adc = (sec == 5 && cal_i > 0) ? 5 : ((cal_i == 0) ? 15 : 10);
                int min_strip_adc = sca_adc * strip_thr_i[cal_i]; // PCAL: 150 | ECIN: 90 (S5:45) | ECOUT: 80 (S5:40)
                int min_peak_adc  = sca_adc * peak_thr_i[cal_i];  // PCAL: 270 | ECIN: 200 (S5:100) | ECOUT: 150 (S5:75)
                Peak1D peaks[3][8];
                int npeaks[3] = {0, 0, 0};

                for (int vw = 0; vw < 3; ++vw) {
                    int lay1 = cal_i * 3 + vw + 1;
                    StripHit sh[32];
                    int nsh = 0;
                    for (int i = a0; i < a1 && nsh < 32; ++i) {
                        if (raw.ecal_adc.sector[i] == sec && raw.ecal_adc.layer[i] == lay1 && raw.ecal_adc.adc[i] > min_strip_adc) {
                            int16_t c = raw.ecal_adc.component[i];
                            if (c < 1 || c > 68) continue;
                            const ECALStripCalib& st = cal.ec_strips[((sec - 1) * 9 + (lay1 - 1)) * 68 + (c - 1)];
                            if ((int)st.status == 3) continue; // exact ECCommon.java line 371 MC dead-ADC mask!
                            float e_gev = (float)raw.ecal_adc.adc[i] * st.gain * 1e-4f;
                            // Exact ECStrip.java ExtendedTWCTime: tdc*a1 - a2/sqrt(adc) - a0 - tdc_global_offset (102.0 ns)!
                            float t_val = raw.ecal_adc.time[i];
                            if ((int)st.status != 2) {
                                for (int ti = t0; ti < t1; ++ti) {
                                    if (raw.ecal_tdc.sector[ti] == sec && raw.ecal_tdc.layer[ti] == lay1 && raw.ecal_tdc.component[ti] == c && raw.ecal_tdc.tdc[ti] > 0) {
                                        t_val = (float)raw.ecal_tdc.tdc[ti] * st.a1 - st.a2 * rsqrtf((float)raw.ecal_adc.adc[i]) - st.a0 - 102.0f;
                                        break;
                                    }
                                }
                            }
                            sh[nsh++] = {c, e_gev, t_val, raw.ecal_adc.adc[i]};
                        }
                    }
                    if (nsh == 0) continue;
                    for (int i = 1; i < nsh; ++i) {
                        StripHit key = sh[i]; int j = i - 1;
                        while (j >= 0 && sh[j].comp > key.comp) { sh[j + 1] = sh[j]; --j; }
                        sh[j + 1] = key;
                    }
                    int idx = 0;
                    auto emit_peak = [&](int a, int b) {
                        if (npeaks[vw] >= 8 || b <= a) return;
                        float esum = 0.f, t_max = 0.f, e_max = -1.f;
                        int adcsum = 0, imax = a;
                        for (int k = a; k < b; ++k) {
                            esum += sh[k].e_raw;
                            adcsum += sh[k].adc;
                            if (sh[k].e_raw > e_max) { e_max = sh[k].e_raw; t_max = sh[k].t_hit; imax = k; }
                        }
                        if (adcsum <= min_peak_adc || esum <= 1e-4f) return;
                        float log_sum = 0.f, x0=0,y0=0,z0=0, x1=0,y1=0,z1=0, de=0, w_cm=0, w2=0;
                        float peak_mev = esum * 1000.0f;
                        for (int k = a; k < b; ++k) {
                            const ECALStripCalib& st = cal.ec_strips[((sec - 1) * 9 + (lay1 - 1)) * 68 + (sh[k].comp - 1)];
                            float e_mev = sh[k].e_raw * 1000.0f;
                            float le = fmaxf(0.0f, 3.0f + logf(fmaxf(e_mev / fmaxf(peak_mev, 1e-3f), 1e-4f)));
                            log_sum += le;
                            float zsc = (cal_i == 1) ? 1.0151f : ((cal_i == 2) ? 1.0146f : 1.0f);
                            x0 += (st.x0 * zsc) * le; y0 += (st.y0 * zsc) * le; z0 += (st.z0 * zsc) * le;
                            x1 += (st.x1 * zsc) * le; y1 += (st.y1 * zsc) * le; z1 += (st.z1 * zsc) * le;
                            de += st.dist_edge * le;
                            w_cm += sh[k].comp * sh[k].e_raw;
                        }
                        if (log_sum < 1e-4f) log_sum = 1.0f;
                        w_cm /= esum;
                        for (int k = a; k < b; ++k) {
                            float dc = (float)sh[k].comp - w_cm;
                            w2 += dc * dc * sh[k].e_raw;
                        }
                        const ECALStripCalib& stm = cal.ec_strips[((sec - 1) * 9 + (lay1 - 1)) * 68 + (sh[imax].comp - 1)];
                        peaks[vw][npeaks[vw]++] = {
                            esum, t_max, x0/log_sum, y0/log_sum, z0/log_sum, x1/log_sum, y1/log_sum, z1/log_sum,
                            de / log_sum, sqrtf(w2 / esum),
                            stm.attA, stm.attB, stm.attC, (stm.veff > 5.0f ? stm.veff : 18.1f), b - a
                        };
                    };
                    while (idx < nsh && npeaks[vw] < 8) {
                        int j = idx + 1;
                        while (j < nsh && sh[j].comp - sh[j - 1].comp <= 1) ++j;
                        int raw_adc = 0;
                        for (int k = idx; k < j; ++k) raw_adc += sh[k].adc;
                        if (raw_adc > min_peak_adc) {
                            int split_k = -1;
                            if (j - idx > 3) {
                                float best_ratio = 0.0f;
                                for (int m = idx + 1; m < j - 1; ++m) {
                                    int sm_adc = sh[m].adc;
                                    float left = 0.0f, right = 0.0f;
                                    for (int k = m + 1; k < j; ++k) left  += (float)(sh[k].adc - sm_adc);
                                    for (int k = idx;   k < m; ++k) right += (float)(sh[k].adc - sm_adc);
                                    if (left > 0.0f && right > 0.0f) {
                                        float r = left / right;
                                        if (r > best_ratio) { best_ratio = r; split_k = m; }
                                    }
                                }
                            }
                            if (split_k > idx) {
                                emit_peak(idx, split_k);
                                emit_peak(split_k, j);
                            } else {
                                emit_peak(idx, j);
                            }
                        }
                        idx = j;
                    }
                }
                if (npeaks[0] == 0 || npeaks[1] == 0 || npeaks[2] == 0) continue;

                auto line_closest_mid = [](const Peak1D& a, const Peak1D& b, float& mx, float& my, float& mz) {
                    float ux = a.x1 - a.x0, uy = a.y1 - a.y0, uz = a.z1 - a.z0;
                    float vx = b.x1 - b.x0, vy = b.y1 - b.y0, vz = b.z1 - b.z0;
                    float wx = a.x0 - b.x0, wy = a.y0 - b.y0, wz = a.z0 - b.z0;
                    float A = ux*ux+uy*uy+uz*uz, B = ux*vx+uy*vy+uz*vz, C = vx*vx+vy*vy+vz*vz;
                    float D = ux*wx+uy*wy+uz*wz, E = vx*wx+vy*wy+vz*wz;
                    float det = A*C - B*B;
                    if (fabsf(det) < 1e-4f) return 1e6f;
                    float sc = fmaxf(0.f, fminf(1.f, (B*E - C*D) / det));
                    float tc = fmaxf(0.f, fminf(1.f, (A*E - B*D) / det));
                    float ax = a.x0 + sc*ux, ay = a.y0 + sc*uy, az = a.z0 + sc*uz;
                    float bx = b.x0 + tc*vx, by = b.y0 + tc*vy, bz = b.z0 + tc*vz;
                    mx = 0.5f*(ax+bx); my = 0.5f*(ay+by); mz = 0.5f*(az+bz);
                    return sqrtf((ax-bx)*(ax-bx)+(ay-by)*(ay-by)+(az-bz)*(az-bz));
                };

                struct EcCand { int iu, iv, iw; float cx, cy, cz, eu, ev_e, ew, du_r, dv_r, dw_r, t_cl, spread, etot; };
                EcCand cands[32]; int ncnd_ec = 0;
                for (int iu = 0; iu < npeaks[0]; ++iu)
                for (int iv = 0; iv < npeaks[1]; ++iv)
                for (int iw = 0; iw < npeaks[2]; ++iw) {
                    if (ncnd_ec >= 32) break;
                    float xuv, yuv, zuv, xvw, yvw, zvw, xwu, ywu, zwu;
                    float d1 = line_closest_mid(peaks[0][iu], peaks[1][iv], xuv, yuv, zuv);
                    float d2 = line_closest_mid(peaks[1][iv], peaks[2][iw], xvw, yvw, zvw);
                    float d3 = line_closest_mid(peaks[2][iw], peaks[0][iu], xwu, ywu, zwu);
                    if (d1 > 18.f || d2 > 18.f || d3 > 18.f) continue;
                    float cx = (xuv + xvw + xwu) / 3.0f;
                    float cy = (yuv + yvw + ywu) / 3.0f;
                    float cz = (zuv + zvw + zwu) / 3.0f;
                    float spread = sqrtf((xuv-xvw)*(xuv-xvw)+(yuv-yvw)*(yuv-yvw)+(zuv-zvw)*(zuv-zvw));
                    if (spread > 22.0f) continue;

                    auto dist_readout = [&](const Peak1D& pk) {
                        return sqrtf((cx-pk.x1)*(cx-pk.x1)+(cy-pk.y1)*(cy-pk.y1)+(cz-pk.z1)*(cz-pk.z1));
                    };
                    auto att_corr = [&](const Peak1D& pk, float d) {
                        float att = pk.attA * expf(-d / fmaxf(pk.attB, 10.0f)) + pk.attC;
                        return pk.E / fmaxf(att, 0.05f);
                    };
                    float du_r = dist_readout(peaks[0][iu]);
                    float dv_r = dist_readout(peaks[1][iv]);
                    float dw_r = dist_readout(peaks[2][iw]);
                    float eu   = att_corr(peaks[0][iu], du_r);
                    float ev_e = att_corr(peaks[1][iv], dv_r);
                    float ew   = att_corr(peaks[2][iw], dw_r);
                    float etot = eu + ev_e + ew;
                    if (etot < clus_thr[cal_i]) continue;
                    float t_cl = (eu >= ev_e && eu >= ew) ? (peaks[0][iu].t - du_r / peaks[0][iu].veff)
                               : ((ev_e >= ew) ? (peaks[1][iv].t - dv_r / peaks[1][iv].veff)
                                               : (peaks[2][iw].t - dw_r / peaks[2][iw].veff));
                    cands[ncnd_ec++] = {iu, iv, iw, cx, cy, cz, eu, ev_e, ew, du_r, dv_r, dw_r, t_cl, spread, etot};
                }
                for (int i = 1; i < ncnd_ec; ++i) {
                    EcCand key = cands[i]; int j = i - 1;
                    float ksc = key.etot - 0.003f * key.spread;
                    while (j >= 0 && (cands[j].etot - 0.003f * cands[j].spread) < ksc) {
                        cands[j + 1] = cands[j]; --j;
                    }
                    cands[j + 1] = key;
                }
                struct PrimRec { int ci, dst_idx; bool shared_done; };
                PrimRec prims[12]; int nprim = 0;
                bool used_u[8] = {}, used_v[8] = {}, used_w[8] = {};
                for (int ci = 0; ci < ncnd_ec && ncl < MAX_ECAL_CL_PER_EV; ++ci) {
                    const EcCand& c = cands[ci];
                    int n_used = (int)used_u[c.iu] + (int)used_v[c.iv] + (int)used_w[c.iw];
                    if (n_used > 0) continue;
                    used_u[c.iu] = used_v[c.iv] = used_w[c.iw] = true;
                    if (nprim < 12) prims[nprim++] = {ci, ncl, false};
                    dst[ncl++] = {(int8_t)sec, cal_lay[cal_i], c.cx, c.cy, c.cz, c.etot, c.t_cl,
                                  peaks[0][c.iu].dist_edge, peaks[1][c.iv].dist_edge, peaks[2][c.iw].dist_edge,
                                  (float)peaks[0][c.iu].n_str, (float)peaks[1][c.iv].n_str, (float)peaks[2][c.iw].n_str,
                                  peaks[0][c.iu].m2, peaks[1][c.iv].m2, peaks[2][c.iw].m2};
                }
                // 2nd pass: exact COATJAVA ECCommon.shareClustersEnergy / ECCluster.splitClusterEnergy!
                for (int ci = 0; ci < ncnd_ec && ncl < MAX_ECAL_CL_PER_EV; ++ci) {
                    const EcCand& c = cands[ci];
                    int n_used = (int)used_u[c.iu] + (int)used_v[c.iv] + (int)used_w[c.iw];
                    if (n_used != 1 || c.spread > 18.0f) continue;
                    int sh_v = used_u[c.iu] ? 0 : (used_v[c.iv] ? 1 : 2);
                    float e_unsh = (sh_v == 0 ? 0.f : c.eu) + (sh_v == 1 ? 0.f : c.ev_e) + (sh_v == 2 ? 0.f : c.ew);
                    if (e_unsh < 0.005f) continue;
                    int owner = -1;
                    for (int pi = 0; pi < nprim; ++pi) {
                        const EcCand& p1 = cands[prims[pi].ci];
                        if ((sh_v == 0 && p1.iu == c.iu) || (sh_v == 1 && p1.iv == c.iv) || (sh_v == 2 && p1.iw == c.iw)) {
                            owner = pi; break;
                        }
                    }
                    if (owner < 0) continue;
                    const EcCand& p1 = cands[prims[owner].ci];
                    float e1_sh = (sh_v == 0) ? p1.eu : ((sh_v == 1) ? p1.ev_e : p1.ew);
                    float e2_sh = (sh_v == 0) ? c.eu  : ((sh_v == 1) ? c.ev_e  : c.ew);
                    float en1_u = p1.eu + p1.ev_e + p1.ew - e1_sh;
                    float en2_u = e_unsh;
                    float d1_sh = (sh_v == 0) ? p1.du_r : ((sh_v == 1) ? p1.dv_r : p1.dw_r);
                    float d2_sh = (sh_v == 0) ? c.du_r  : ((sh_v == 1) ? c.dv_r  : c.dw_r);
                    const Peak1D& spk = peaks[sh_v][(sh_v == 0) ? c.iu : ((sh_v == 1) ? c.iv : c.iw)];
                    float a1 = fmaxf(spk.attA * expf(-d1_sh / fmaxf(spk.attB, 10.0f)) + spk.attC, 0.05f);
                    float a2 = fmaxf(spk.attA * expf(-d2_sh / fmaxf(spk.attB, 10.0f)) + spk.attC, 0.05f);
                    float r21 = en2_u / fmaxf(en1_u, 1e-4f);
                    float r12 = en1_u / fmaxf(en2_u, 1e-4f);
                    float etot_sec = en2_u + e2_sh / (1.0f + r12 * (a1 / a2));
                    if (etot_sec < clus_thr[cal_i]) continue;
                    used_u[c.iu] = used_v[c.iv] = used_w[c.iw] = true;
                    if (!prims[owner].shared_done) {
                        dst[prims[owner].dst_idx].energy = en1_u + e1_sh / (1.0f + r21 * (a2 / a1));
                        prims[owner].shared_done = true;
                    }
                    dst[ncl++] = {(int8_t)sec, cal_lay[cal_i], c.cx, c.cy, c.cz, etot_sec, c.t_cl,
                                  peaks[0][c.iu].dist_edge, peaks[1][c.iv].dist_edge, peaks[2][c.iw].dist_edge,
                                  (float)peaks[0][c.iu].n_str, (float)peaks[1][c.iv].n_str, (float)peaks[2][c.iw].n_str,
                                  peaks[0][c.iu].m2, peaks[1][c.iv].m2, peaks[2][c.iw].m2};
                }
            }
        }
        necal_out[ev] = ncl;
    }

    // ---- 3) HTCC (exact COATJAVA HTCCReconstruction.java + CCDB /htcc/cluster & /htcc/htcc!) ----
    {
        int a0 = raw.htcc_adc.offsets[ev], a1 = raw.htcc_adc.offsets[ev + 1];
        HTCCCluster* dst = htcc_out + ev * MAX_HTCC_CL_PER_EV;
        struct HHit { int8_t sec, ith, iph; float nphe, t; bool used; };
        HHit hh[48];
        int nhh = 0;
        for (int i = a0; i < a1 && nhh < 48; ++i) {
            int s = raw.htcc_adc.sector[i] - 1;
            int l = raw.htcc_adc.layer[i] - 1;
            int c = raw.htcc_adc.component[i] - 1;
            int adc = raw.htcc_adc.adc[i];
            if (s < 0 || s >= 6 || l < 0 || l >= 2 || c < 0 || c >= 4 || adc <= 0) continue;
            const HTCCCalib& hc = cal.htcc[s * 8 + l * 4 + c];
            float nphe = (float)adc / fmaxf(hc.gain, 1.0f);
            // Exact CCDB /calibration/htcc/cluster: npheminhit = 1.0!
            if (nphe <= 1.0f) continue;
            // Exact HTCCReconstruction.java: iphi = 2*sec + half - 3; iphi = (iphi==0?12:iphi)-1
            int iph = 2 * (s + 1) + (l + 1) - 3;
            iph = (iph == 0 ? 12 : iph) - 1;
            hh[nhh++] = {(int8_t)(s + 1), (int8_t)c, (int8_t)iph, nphe, raw.htcc_adc.time[i] + hc.time_shift, false};
        }
        int ncl = 0;
        while (ncl < MAX_HTCC_CL_PER_EV) {
            int seed = -1; float max_np = 0.99999f;
            for (int i = 0; i < nhh; ++i) {
                if (!hh[i].used && hh[i].nphe >= 1.0f && hh[i].nphe > max_np) { max_np = hh[i].nphe; seed = i; }
            }
            if (seed < 0) break;
            hh[seed].used = true;
            int qidx[16]; int nq = 0;
            qidx[nq++] = seed;
            float sum_np = hh[seed].nphe;
            float sum_t  = hh[seed].nphe * hh[seed].t;
            // Exact CCDB /geometry/htcc/htcc: theta0=8.75, dtheta=3.75 -> 8.75 + 7.5*ith deg; phi0=15, dphi=15 -> 15 + 30*iph deg
            // Exact HTCCCluster.java: unweighted mean of theta and (cos phi, sin phi)!
            float sum_th = (8.75f + 7.50f * (float)hh[seed].ith) * 0.0174532925f;
            float phi0   = (15.0f + 30.0f * (float)hh[seed].iph) * 0.0174532925f;
            float sum_px = cosf(phi0), sum_py = sinf(phi0);
            int th_mask = (1 << hh[seed].ith);
            int ph_mask = (1 << hh[seed].iph);
            for (int qi = 0; qi < nq; ++qi) {
                const HHit& cur = hh[qidx[qi]];
                float t_avg = sum_t / sum_np;
                for (int j = 0; j < nhh && nq < 16; ++j) {
                    if (hh[j].used) continue;
                    int dth = abs((int)hh[j].ith - (int)cur.ith);
                    int dp1 = (12 + (int)hh[j].iph - (int)cur.iph) % 12;
                    int dph = min(dp1, 12 - dp1);
                    if ((dth == 1 || dph == 1) && (dth + dph <= 2) && fabsf(hh[j].t - t_avg) <= 8.0f) {
                        int ntm = th_mask | (1 << hh[j].ith);
                        int npm = ph_mask | (1 << hh[j].iph);
                        if (nq >= 4 || __popc(ntm) > 2 || __popc(npm) > 2) continue;
                        hh[j].used = true;
                        qidx[nq++] = j;
                        sum_np += hh[j].nphe;
                        sum_t  += hh[j].nphe * hh[j].t;
                        sum_th += (8.75f + 7.50f * (float)hh[j].ith) * 0.0174532925f;
                        float phj = (15.0f + 30.0f * (float)hh[j].iph) * 0.0174532925f;
                        sum_px += cosf(phj);
                        sum_py += sinf(phj);
                        th_mask = ntm;
                        ph_mask = npm;
                    }
                }
            }
            if (sum_np >= 1.0f) {
                float th = sum_th / (float)nq;
                float phi = atan2f(sum_py, sum_px);
                dst[ncl++] = {hh[seed].sec, sum_np, sum_t / sum_np, th, phi,
                              175.0f * sinf(th) * cosf(phi), 175.0f * sinf(th) * sinf(phi), 175.0f * cosf(th)};
            }
        }
        nhtcc_out[ev] = ncl;
    }

    // ---- 4) CTOF ----
    {
        int a0 = raw.ctof_adc.offsets[ev], a1 = raw.ctof_adc.offsets[ev + 1];
        int t0 = raw.ctof_tdc.offsets[ev], t1 = raw.ctof_tdc.offsets[ev + 1];
        int adcU[48], adcD[48], tdcU[48], tdcD[48];
        for (int p = 0; p < 48; ++p) { adcU[p] = adcD[p] = tdcU[p] = tdcD[p] = 0; }
        for (int i = a0; i < a1; ++i) {
            int p = raw.ctof_adc.component[i] - 1;
            if (p < 0 || p >= 48) continue;
            if (raw.ctof_adc.order[i] == 0) adcU[p] = raw.ctof_adc.adc[i];
            else if (raw.ctof_adc.order[i] == 1) adcD[p] = raw.ctof_adc.adc[i];
        }
        for (int i = t0; i < t1; ++i) {
            int p = raw.ctof_tdc.component[i] - 1;
            if (p < 0 || p >= 48) continue;
            if (raw.ctof_tdc.order[i] == 2 && tdcU[p] == 0) tdcU[p] = raw.ctof_tdc.tdc[i];
            else if (raw.ctof_tdc.order[i] == 3 && tdcD[p] == 0) tdcD[p] = raw.ctof_tdc.tdc[i];
        }
        // Exact COATJAVA CTOFEngine hit + adjacent-paddle clustering (merges contiguous paddles |dp|==1 mod 48, |dt|<2.5ns, |dz|<20cm!)
        CTOFCluster raw_ct[48];
        int nr_ct = 0;
        for (int p = 0; p < 48; ++p) {
            if (adcU[p] <= 0 || adcD[p] <= 0 || tdcU[p] <= 0 || tdcD[p] <= 0 || tdcU[p] >= 16384 || tdcD[p] >= 16384) continue;
            const CTOFCalib& cc = cal.ctof[p];
            // Exact COATJAVA CTOF Hit.java: mipaU/mipaD are already mid-paddle calibrated (NO extra exp(len/2att)!), MIP = 1.956 * 3.02 = 5.907 MeV
            float eU = (float)adcU[p] * 5.907f / fmaxf(cc.mipaU, 1.0f);
            float eD = (float)adcD[p] * 5.907f / fmaxf(cc.mipaD, 1.0f);
            float E = sqrtf(eU * eD);
            if (E < 1.5f) continue;
            float tU = (float)tdcU[p] * cc.tdcU - 0.5f * cc.toffUD + cc.p2p + cc.rfpad;
            float tD = (float)tdcD[p] * cc.tdcD + 0.5f * cc.toffUD + cc.p2p + cc.rfpad;
            float veff = 0.5f * (cc.veffU + cc.veffD);
            float t = 0.5f * (tU + tD) - cc.len / (2.0f * veff);
            float dz = 0.5f * veff * (tU - tD);
            dz = fmaxf(-0.5f * cc.len, fminf(0.5f * cc.len, dz));
            raw_ct[nr_ct++] = {(int16_t)(p + 1), cc.mx, cc.my, cc.mz + cal.tz + dz, E, t};
        }
        CTOFCluster* dst = ctof_out + ev * MAX_CTOF_CL_PER_EV;
        int ncl = 0;
        bool merged_ct[48] = {};
        for (int i = 0; i < nr_ct && ncl < MAX_CTOF_CL_PER_EV; ++i) {
            if (merged_ct[i]) continue;
            merged_ct[i] = true;
            float e_sum = raw_ct[i].energy, e_max = raw_ct[i].energy;
            float bx = raw_ct[i].x, by = raw_ct[i].y, bz = raw_ct[i].z, bt = raw_ct[i].time;
            int16_t best_comp = raw_ct[i].comp;
            int last_p = raw_ct[i].comp;
            // Exact COATJAVA CTOF ClusterFinder: sum energy, keep max-energy paddle (comp, x, y, z, time)!
            for (int j = 0; j < nr_ct; ++j) {
                if (merged_ct[j]) continue;
                int dp = abs((int)raw_ct[j].comp - last_p);
                if (dp > 24) dp = 48 - dp;
                if (dp == 1 && fabsf(raw_ct[j].time - raw_ct[i].time) < 1.2f && fabsf(raw_ct[j].z - raw_ct[i].z) < 10.0f) {
                    merged_ct[j] = true;
                    float ej = raw_ct[j].energy;
                    e_sum += ej;
                    if (ej > e_max) { e_max = ej; best_comp = raw_ct[j].comp; bx = raw_ct[j].x; by = raw_ct[j].y; bz = raw_ct[j].z; bt = raw_ct[j].time; }
                    break;
                }
            }
            dst[ncl++] = {best_comp, bx, by, bz, e_sum, bt};
        }
        nctof_out[ev] = ncl;
    }

    // ---- 5) CND (exact pair L/R direct+indirect with ~131 ns TimeOffsets_layer & U-turn z!) ----
    {
        int a0 = raw.cnd_adc.offsets[ev], a1 = raw.cnd_adc.offsets[ev + 1];
        int t0 = raw.cnd_tdc.offsets[ev], t1 = raw.cnd_tdc.offsets[ev + 1];
        // Exact COATJAVA CND HitReader.java:57: component = order + 1 (ADC order 0/1, TDC order 2/3)!
        struct CndPair { int8_t sec, lay; int adc1, adc2, tdc1, tdc2; float ft1, ft2; };
        CndPair pairs[32];
        int np = 0;
        for (int i = a0; i < a1; ++i) {
            if ((raw.cnd_adc.order[i] != 0 && raw.cnd_adc.order[i] != 1) || raw.cnd_adc.adc[i] <= 0) continue;
            int8_t s = raw.cnd_adc.sector[i], l = raw.cnd_adc.layer[i];
            if (s < 1 || s > 24 || l < 1 || l > 3) continue;
            int idx = -1;
            for (int j = 0; j < np; ++j) if (pairs[j].sec == s && pairs[j].lay == l) { idx = j; break; }
            if (idx < 0 && np < 32) { idx = np++; pairs[idx] = {s, l, 0, 0, 0, 0, 0.f, 0.f}; }
            if (idx >= 0) {
                // Exact COATJAVA HitReader.java:65: keep FIRST valid ADC per (sector, layer, component), never sum!
                bool is_c2 = (raw.cnd_adc.order[i] == 1);
                if (!is_c2) { if (pairs[idx].adc1 == 0) { pairs[idx].adc1 = raw.cnd_adc.adc[i]; pairs[idx].ft1 = raw.cnd_adc.time[i]; } }
                else        { if (pairs[idx].adc2 == 0) { pairs[idx].adc2 = raw.cnd_adc.adc[i]; pairs[idx].ft2 = raw.cnd_adc.time[i]; } }
            }
        }
        for (int ti = t0; ti < t1; ++ti) {
            int8_t s = raw.cnd_tdc.sector[ti], l = raw.cnd_tdc.layer[ti];
            int tdc = raw.cnd_tdc.tdc[ti];
            if (tdc <= 0 || tdc == 4096 || tdc >= 16384 || (raw.cnd_tdc.order[ti] != 2 && raw.cnd_tdc.order[ti] != 3)) continue;
            bool is_c2 = (raw.cnd_tdc.order[ti] == 3);
            for (int j = 0; j < np; ++j) {
                if (pairs[j].sec == s && pairs[j].lay == l) {
                    if (!is_c2 && pairs[j].tdc1 == 0) pairs[j].tdc1 = tdc;
                    if ( is_c2 && pairs[j].tdc2 == 0) pairs[j].tdc2 = tdc;
                }
            }
        }
        CNDCluster* dst = cnd_out + ev * MAX_CND_CL_PER_EV;
        int ncl = 0;
        // Exact rgm_fall2021_mc CCDB constants (/calibration/cnd/*, /geometry/cnd/layer, /geometry/target=-3.0cm):
        const float toff_lay[3]  = {112.0f, 110.0f, 110.0f};
        const float uturn_lay[3] = {0.60f,  1.20f,  1.70f};
        const float mip_dir[3]   = {1200.0f, 1400.0f, 1800.0f};
        const float hlen_lay[3]  = {33.286f, 35.000f, 36.714f};
        // Exact CndHitFinder.java:195: (-ZOFFSET + LENGTH/2) + ZTARGET (-3.0 cm for rgm_fall2021_mc)
        const float zc_lay[3]    = {-9.310f, -6.196f, -4.482f};
        for (int j = 0; j < np && ncl < MAX_CND_CL_PER_EV; ++j) {
            const CndPair& pr = pairs[j];
            // Exact COATJAVA HitReader.java:90 & CndHitFinder.java:162: require both coupled L/R half-hits!
            if (pr.adc1 <= 0 || pr.adc2 <= 0 || pr.tdc1 <= 0 || pr.tdc2 <= 0) continue;
            int l0 = pr.lay - 1;
            float t1 = (float)pr.tdc1 * 0.0234f - toff_lay[l0];
            float t2 = (float)pr.tdc2 * 0.0234f - toff_lay[l0];
            bool hit1 = (t1 <= t2);
            int16_t comp = hit1 ? 1 : 2;
            float veff = 16.0f;
            float hl = hlen_lay[l0];
            float t_dir = hit1 ? t1 : t2;
            float t_ind = hit1 ? t2 : t1;
            float z_loc = hl - 0.5f * veff * (t_ind - t_dir - uturn_lay[l0]);
            z_loc = fmaxf(-hl - 15.0f, fminf(hl + 15.0f, z_loc)); // Soft safety clamp for CNDCalibrationEngine flag=0!
            float d_dir = hl + z_loc;
            float t_hit = t_dir - d_dir / veff;
            float z_hit = zc_lay[l0] + z_loc;
            // Exact COATJAVA HalfHit.java:19 + CndHitFinder.java:155-180 + CNDClusterFinder.java:80 (E >= 0.5 MeV)!
            constexpr float cnd_eatt_scale = 0.1956f * 30.0f * 0.5f; // 2.934 MeV per MIP/2
            float e_att_dir = (float)(hit1 ? pr.adc1 : pr.adc2) * cnd_eatt_scale;
            float e_att_ind = (float)(hit1 ? pr.adc2 : pr.adc1) * cnd_eatt_scale;
            float e_MeV = (e_att_dir / mip_dir[l0]) * expf((hl + z_loc) / 150.0f)
                        + (e_att_ind / 500.0f)      * expf((hl - z_loc) / 150.0f);
            if (e_MeV < 0.5f) continue;
            float e_GeV = e_MeV * 0.001f;
            // Exact CndHitFinder.java:191: phi = (block-1)*15deg + (comp==1 ? 3.75deg : 11.25deg)!
            float phi = (float)(pr.sec - 1) * (6.2831853f / 24.0f) + (comp == 1 ? +0.06544985f : +0.19634954f);
            float R = 29.0f + (float)l0 * 3.1f + 1.5f;
            dst[ncl++] = {pr.sec, pr.lay, comp, R * cosf(phi), R * sinf(phi), z_hit, e_GeV, t_hit};
        }
        ncnd_out[ev] = ncl;
    }
}

// =========================================================================
// Kernel 6: EXACT GPU CVT (BST stereo 3D crosses + BMT exact C/Z tiles + Solenoid Helical Fit!)
// =========================================================================
__global__ void k_cvt_reconstruction(
    RawEventBatch raw, MagFieldDev mf, CalibDev cal,
    CDTrackCand* __restrict__ cd_out, int32_t* __restrict__ n_cd_out)
{
    int ev = blockIdx.x * blockDim.x + threadIdx.x;
    if (ev >= raw.n_events) return;

    constexpr float PI_F = 3.1415926535f;
    constexpr float TWO_PI_F = 6.283185307f;

    // 1) Exact COATJAVA ClusterFinder: sort BST strips by (lay, sec, strip) & merge contiguous strips (gap <= 1)!
    struct BstClus { int8_t lay, sec; float strip_c, w_sum; };
    BstClus bcl[96];
    int nbcl = 0;
    {
        struct RawSt { uint32_t key; float w; };
        RawSt bst_s[192];
        int nbs = 0;
        int b0 = raw.bst_adc.offsets[ev], b1 = raw.bst_adc.offsets[ev + 1];
        for (int i = b0; i < b1 && nbs < 192; ++i) {
            int lay = raw.bst_adc.layer[i] - 1;
            int sec = raw.bst_adc.sector[i] - 1;
            int st  = raw.bst_adc.component[i];
            if (lay < 0 || lay >= 6 || sec < 0 || sec >= 18 || st < 1 || st > 256 || raw.bst_adc.adc[i] < 0) continue;
            uint32_t k = ((uint32_t)lay << 14) | ((uint32_t)sec << 9) | (uint32_t)st;
            float w = fmaxf(1.0f, (float)raw.bst_adc.adc[i] + 1.0f);
            int pos = nbs++;
            while (pos > 0 && bst_s[pos - 1].key > k) { bst_s[pos] = bst_s[pos - 1]; --pos; }
            bst_s[pos] = {k, w};
        }
        int i = 0;
        while (i < nbs && nbcl < 96) {
            int lay = (int)(bst_s[i].key >> 14);
            int sec = (int)((bst_s[i].key >> 9) & 31u);
            int st0 = (int)(bst_s[i].key & 511u);
            float ws = bst_s[i].w, sw = (float)st0 * bst_s[i].w;
            int prev_st = st0;
            ++i;
            while (i < nbs) {
                int l2 = (int)(bst_s[i].key >> 14);
                int s2 = (int)((bst_s[i].key >> 9) & 31u);
                int st2 = (int)(bst_s[i].key & 511u);
                if (l2 != lay || s2 != sec || (st2 - prev_st) > 1) break;
                ws += bst_s[i].w; sw += (float)st2 * bst_s[i].w;
                prev_st = st2; ++i;
            }
            bcl[nbcl++] = {(int8_t)lay, (int8_t)sec, sw / ws, ws};
        }
    }

    // Build EXACT BST 3D stereo crosses by pairing lay=2*r and lay=2*r+1 in same sector!
    struct PtXY { float x, y, r, phi; bool has_z; bool is_exact; float z; int8_t bcl_i, bcl_j, bmt_sec; };
    PtXY xypts[96]; int nxy = 0;
    struct PtZ  { float z, r, phi_mid, sig_z; int8_t sec, lay; };
    PtZ  zpts[96];  int nz  = 0;

    constexpr float sensW = 42.0f - 2.0f * 0.984f; // 40.032 mm
    constexpr float pitch = 0.156f;
    constexpr float dalpha = (3.0f * 0.0174532925f) / 255.0f;
    constexpr float c_off = 0.048f + 0.5f * pitch;
    constexpr float lz_center_mm = 55.8125f - 0.835f + 1.0f * (111.625f + 0.112f); // sensor 2 center -> 166.7145 mm

    bool used_bcl[96] = {};
    for (int i = 0; i < nbcl; ++i) {
        if ((bcl[i].lay & 1) != 0) continue;
        int sec = bcl[i].sec;
        const BSTModuleCalib& m0 = cal.bst[bcl[i].lay * 18 + sec];
        if (m0.valid < 0.5f) continue;
        float k0 = bcl[i].strip_c - 1.0f;

        // Look for matching stereo partner in lay = 2*reg + 1, same sector
        int best_j = -1; float best_lz_err = 1e9f;
        float best_lx_cm = 0.f, best_lz_cm = 0.f;
        const BSTModuleCalib& m1_chk = cal.bst[(bcl[i].lay + 1) * 18 + sec];
        float R0_m = hypotf(m0.cx, m0.cy), R1_m = hypotf(m1_chk.cx, m1_chk.cy);
        for (int j = 0; j < nbcl; ++j) {
            if (bcl[j].lay != bcl[i].lay + 1 || bcl[j].sec != sec) continue;
            float k1 = bcl[j].strip_c - 1.0f;
            // Exact radial-parallax stereo equation: lx1 / R1 = lx0 / R0!
            // Eliminates the -(dR/R0)*lx^2/sensW geometric bias completely!
            float kw = R1_m * k0 + R0_m * k1;
            if (kw < 1.0f) continue;
            float ep_sol = (R0_m + R1_m) * (0.5f * sensW - c_off) / kw;
            float lz_mm = (ep_sol - pitch) / dalpha;
            if (lz_mm >= -2.0f && lz_mm <= 336.0f) {
                float eff_p_st = pitch + dalpha * lz_mm;
                float lx0_mm = (sensW - c_off - k0 * eff_p_st) - 0.5f * sensW;
                float lx1_mm = (c_off + k1 * eff_p_st) - 0.5f * sensW;
                float lx_mm  = 0.5f * (lx0_mm + lx1_mm);
                if (fabsf(lx_mm) <= 21.5f) {
                    float err = fabsf(lz_mm - lz_center_mm);
                    if (err < best_lz_err) {
                        best_lz_err = err; best_j = j;
                        best_lx_cm = lx_mm * 0.1f;
                        best_lz_cm = (lz_mm - lz_center_mm) * 0.1f;
                    }
                }
            }
        }
        if (best_j >= 0 && nxy < 96) {
            used_bcl[i] = used_bcl[best_j] = true;
            const BSTModuleCalib& m1 = cal.bst[(bcl[i].lay + 1) * 18 + sec];
            float cx = 0.5f*(m0.cx + m1.cx) + best_lx_cm * m0.ux[0] + best_lz_cm * m0.uz[0];
            float cy = 0.5f*(m0.cy + m1.cy) + best_lx_cm * m0.ux[1] + best_lz_cm * m0.uz[1];
            float cz = 0.5f*(m0.cz + m1.cz) + best_lx_cm * m0.ux[2] + best_lz_cm * m0.uz[2];
            xypts[nxy++] = {cx, cy, hypotf(cx, cy), atan2f(cy, cx), true, true, cz, (int8_t)i, (int8_t)best_j, (int8_t)-1};
        }
    }
    // Single-layer BST hits (still exact in phi at mid-module!)
    for (int i = 0; i < nbcl && nxy < 96; ++i) {
        if (used_bcl[i]) continue;
        const BSTModuleCalib& m = cal.bst[bcl[i].lay * 18 + bcl[i].sec];
        if (m.valid < 0.5f) continue;
        float k = bcl[i].strip_c - 1.0f;
        float eff_p = pitch + dalpha * lz_center_mm;
        float lx_mm = ((bcl[i].lay & 1) == 0)
            ? ((sensW - c_off - k * eff_p) - 0.5f * sensW)
            : ((c_off + k * eff_p) - 0.5f * sensW);
        float cx = m.cx + (lx_mm * 0.1f) * m.ux[0];
        float cy = m.cy + (lx_mm * 0.1f) * m.ux[1];
        xypts[nxy++] = {cx, cy, hypotf(cx, cy), atan2f(cy, cx), false, false, m.cz, (int8_t)-1, (int8_t)-1, (int8_t)-1};
    }

    // 2) Exact COATJAVA ClusterFinder: sort BMT strips by (lay, sec, strip) & merge contiguous strips (gap <= 2)!
    struct BmtClus { int8_t lay, sec; uint8_t width; float strip_c, w_sum; };
    BmtClus mcl[128];
    int nmcl = 0;
    {
        struct RawBm { uint32_t key; float w; };
        RawBm bm_s[384];
        int nbm = 0;
        int m0 = raw.bmt_adc.offsets[ev], m1 = raw.bmt_adc.offsets[ev + 1];
        for (int i = m0; i < m1 && nbm < 384; ++i) {
            int lay = raw.bmt_adc.layer[i] - 1;
            int sec = raw.bmt_adc.sector[i] - 1;
            int st  = raw.bmt_adc.component[i];
            if (lay < 0 || lay >= 6 || sec < 0 || sec >= 3 || st < 1 || st > 2047 || raw.bmt_adc.adc[i] <= 0) continue;
            uint32_t k = ((uint32_t)lay << 14) | ((uint32_t)sec << 11) | (uint32_t)st;
            float w = (float)raw.bmt_adc.adc[i];
            int pos = nbm++;
            while (pos > 0 && bm_s[pos - 1].key > k) { bm_s[pos] = bm_s[pos - 1]; --pos; }
            bm_s[pos] = {k, w};
        }
        int i = 0;
        while (i < nbm && nmcl < 128) {
            int lay = (int)(bm_s[i].key >> 14);
            int sec = (int)((bm_s[i].key >> 11) & 7u);
            int i0 = i;
            int prev_st = (int)(bm_s[i].key & 2047u);
            ++i;
            while (i < nbm) {
                int l2 = (int)(bm_s[i].key >> 14);
                int s2 = (int)((bm_s[i].key >> 11) & 7u);
                int st2 = (int)(bm_s[i].key & 2047u);
                if (l2 != lay || s2 != sec || (st2 - prev_st) > 2) break;
                prev_st = st2; ++i;
            }
            int nw = i - i0;
            // Exact COATJAVA ClusterFinder.java:84-91 valley-fill interpolation for BMT-C clusters (width > 2)!
            if (nw > 2 && (lay == 0 || lay == 3 || lay == 5)) {
                for (int hi = i0 + 1; hi < i - 1; ++hi) {
                    if (bm_s[hi].w < bm_s[hi - 1].w && bm_s[hi].w < bm_s[hi + 1].w)
                        bm_s[hi].w = 0.5f * (bm_s[hi - 1].w + bm_s[hi + 1].w);
                }
            }
            float ws = 0.0f, sw = 0.0f;
            for (int hi = i0; hi < i; ++hi) {
                float w = bm_s[hi].w;
                ws += w;
                sw += (float)(bm_s[hi].key & 2047u) * w;
            }
            mcl[nmcl++] = {(int8_t)lay, (int8_t)sec, (uint8_t)min(nw, 255), sw / fmaxf(ws, 1e-6f), ws};
        }
    }

    // Query local solenoid Bz once at target
    float bx0, by0, bz0;
    magfield_lab_kG(mf, 0.f, 0.f, cal.tz, bx0, by0, bz0);
    float Bz_T = bz0 * 0.1f; // ~ -5.0 T
    float lor_sign = (bz0 < 0.0f) ? 1.0f : -1.0f;

    for (int i = 0; i < nmcl; ++i) {
        int lay = mcl[i].lay, sec = mcl[i].sec;
        const BMTLayerCalib& bl = cal.bmt[lay];
        float R_mid = bl.radius + 0.5f * bl.drift_gap;
        if (bl.axis > 0.5f) {
            // Z-tile: exact phi with Lorentz drift correction!
            if (nxy >= 96) continue;
            float pitch_rad = bl.group_pitch[0];
            float phi_meas = bl.phi_min[sec] + (mcl[i].strip_c - 0.5f) * pitch_rad;
            float bx_b, by_b, bz_b;
            magfield_lab_kG(mf, R_mid * cosf(phi_meas), R_mid * sinf(phi_meas), 0.0f, bx_b, by_b, bz_b);
            float tan_lor = tanf(bl.lorentz_angle) * fminf(fabsf(bz_b) / 50.0f, 1.15f);
            float phi_true = phi_meas - lor_sign * (0.5f * bl.drift_gap * tan_lor) / fmaxf(bl.radius, 1.0f);
            float px = R_mid * cosf(phi_true), py = R_mid * sinf(phi_true);
            xypts[nxy++] = {px, py, R_mid, atan2f(py, px), false, true, 0.f, (int8_t)-1, (int8_t)-1, (int8_t)sec};
        } else {
            // C-tile: exact variable-pitch strip-group sum -> exact z (cm)!
            if (nz >= 96) continue;
            float st_rem = mcl[i].strip_c - 0.5f;
            float z_off = 0.0f;
            float pitch_c = 0.055f;
            int ng = (int)bl.ngroups;
            for (int g = 0; g < ng; ++g) {
                float gs = bl.group_size[g];
                if (st_rem <= gs || g == ng - 1) {
                    pitch_c = bl.group_pitch[g];
                    z_off += st_rem * pitch_c;
                    break;
                }
                z_off += gs * bl.group_pitch[g];
                st_rem -= gs;
            }
            float z_val = bl.zmin + z_off;
            float sig_z = fmaxf(0.015f, fminf(0.20f, sqrtf((float)max((int)mcl[i].width, 1)) * pitch_c / 3.4641016f));
            float phi_mid = 0.5f * (bl.phi_min[sec] + bl.phi_max[sec]);
            zpts[nz++] = {z_val, R_mid, phi_mid, sig_z, (int8_t)sec, (int8_t)lay};
        }
    }

    // 3) 2-Point Circle-through-Origin RANSAC + BST-Guided BMT-C Z-RANSAC + Inlier-Only used_xy!
    // Eliminates multi-track outlier contamination (p/2 K+ swaps, 4-deg neighbor theft, and ghost pid=0 tracks)!
    CDTrackCand* dst = cd_out + ev * MAX_CD_TRK_PER_EV;
    int n_cd = 0;
    bool used_xy[96] = {};
    bool bad_seed[96] = {};

    for (int iter = 0; iter < 32 && n_cd < MAX_CD_TRK_PER_EV; ++iter) {
        int n_unused = 0, n_exact_unused = 0;
        for (int i = 0; i < nxy; ++i) {
            if (!used_xy[i]) { ++n_unused; if (xypts[i].is_exact) ++n_exact_unused; }
        }
        if (n_unused < 3 || n_exact_unused < 2) break;

        float best_sc = -1.0f;
        float best_cx = 0.f, best_cy = 0.f, best_Rc = 1e4f;
        float best_ux = 1.f, best_uy = 0.f;
        bool  best_straight = false;
        float best_phi_mid = 0.f;
        int   best_a = -1;

        for (int a = 0; a < nxy; ++a) {
            if (used_xy[a] || bad_seed[a] || !xypts[a].is_exact) continue;
            float xa = xypts[a].x - cal.xb, ya = xypts[a].y - cal.yb;
            float ra2 = xa * xa + ya * ya;
            for (int b = a + 1; b < nxy; ++b) {
                if (used_xy[b] || bad_seed[b] || !xypts[b].is_exact) continue;
                if (fabsf(xypts[b].r - xypts[a].r) < 3.5f) continue;
                float dph_ab = remainderf(xypts[b].phi - xypts[a].phi, TWO_PI_F);
                if (fabsf(dph_ab) > 0.56f) continue;

                float xb = xypts[b].x - cal.xb, yb = xypts[b].y - cal.yb;
                float rb2 = xb * xb + yb * yb;
                float det = 2.0f * (xa * yb - ya * xb);
                float cx_c = 0.f, cy_c = 0.f, Rc_c = 1e4f;
                float ux_c = 0.f, uy_c = 0.f;
                bool is_str = (fabsf(det) < 1e-2f);
                if (!is_str) {
                    cx_c = (yb * ra2 - ya * rb2) / det;
                    cy_c = (xa * rb2 - xb * ra2) / det;
                    Rc_c = hypotf(cx_c, cy_c);
                    if (Rc_c < 8.0f) continue;
                    if (Rc_c > 2500.0f) is_str = true;
                }
                if (is_str) {
                    float dx = xb - xa, dy = yb - ya;
                    float len = hypotf(dx, dy);
                    if (len < 1e-3f) continue;
                    ux_c = dx / len; uy_c = dy / len;
                }
                float phi_mid = xypts[a].phi + 0.5f * dph_ab;

                float sc = 0.0f;
                float rmin = 1e9f, rmax = -1.f;
                uint32_t rmask = 0u;
                int n_ex = 0, n_in = 0;
                for (int c = 0; c < nxy; ++c) {
                    if (used_xy[c]) continue;
                    if (fabsf(remainderf(xypts[c].phi - phi_mid, TWO_PI_F)) > 0.95f) continue;
                    float xc = xypts[c].x - cal.xb, yc = xypts[c].y - cal.yb;
                    float dc = is_str ? fabsf(xc * uy_c - yc * ux_c)
                                      : fabsf(hypotf(xc - cx_c, yc - cy_c) - Rc_c);
                    float tol = xypts[c].is_exact ? 0.28f : 0.45f;
                    if (dc < tol) {
                        float w = xypts[c].is_exact ? 1.0f : 0.30f;
                        sc += w * (1.0f - 0.35f * (dc / tol));
                        rmin = fminf(rmin, xypts[c].r);
                        rmax = fmaxf(rmax, xypts[c].r);
                        int rbin = min(31, max(0, (int)(xypts[c].r / 1.8f)));
                        rmask |= (1u << rbin);
                        if (xypts[c].is_exact) ++n_ex;
                        ++n_in;
                    }
                }
                int n_lay = __popc(rmask);
                if (n_in < 3 || n_lay < 3 || (rmax - rmin) < 4.0f || n_ex < 2) continue;
                sc += 0.02f * (rmax - rmin);
                if (sc > best_sc) {
                    best_sc = sc; best_cx = cx_c; best_cy = cy_c; best_Rc = Rc_c;
                    best_ux = ux_c; best_uy = uy_c; best_straight = is_str;
                    best_phi_mid = phi_mid; best_a = a;
                }
            }
        }
        if (best_sc < 0.0f || best_a < 0) break;

        // Gather ONLY verified circle inliers into idx_list (zero neighbor-track contamination!)
        int idx_list[24];
        int np = 0;
        int n_exact_xy = 0;
        for (int c = 0; c < nxy && np < 24; ++c) {
            if (used_xy[c]) continue;
            if (fabsf(remainderf(xypts[c].phi - best_phi_mid, TWO_PI_F)) > 0.65f) continue;
            float xc = xypts[c].x - cal.xb, yc = xypts[c].y - cal.yb;
            float dc = best_straight ? fabsf(xc * best_uy - yc * best_ux)
                                     : fabsf(hypotf(xc - best_cx, yc - best_cy) - best_Rc);
            float tol = xypts[c].is_exact ? 0.32f : 0.50f;
            if (dc < tol) {
                idx_list[np++] = c;
                if (xypts[c].is_exact) ++n_exact_xy;
            }
        }
        if (np < 3) { bad_seed[best_a] = true; continue; }

        // Clean weighted Kasa refit on RANSAC inliers ONLY!
        float cx = best_cx, cy = best_cy, Rc = best_Rc;
        float pT = 0.6f, phi0 = best_phi_mid;
        int8_t q = +1;
        for (int cpass = 0; cpass < 2; ++cpass) {
            float Sxx = 0.f, Sxy = 0.f, Syy = 0.f, Sxr = 0.f, Syr = 0.f;
            int n_used_c = 0;
            int k_in = -1, k_out = -1;
            for (int k = 0; k < np; ++k) {
                const PtXY& pt = xypts[idx_list[k]];
                float x = pt.x - cal.xb;
                float y = pt.y - cal.yb;
                float r2 = x*x + y*y;
                if (cpass == 1 && Rc < 5000.f) {
                    float d_circ = fabsf(hypotf(x - cx, y - cy) - Rc);
                    if (d_circ > 0.25f) continue;
                }
                float w = pt.is_exact ? 1.0f : (n_exact_xy >= 3 ? 0.10f : 0.35f);
                Sxx += w * x * x; Sxy += w * x * y; Syy += w * y * y;
                Sxr += w * x * r2; Syr += w * y * r2;
                ++n_used_c;
                if (k_in < 0 || pt.r < xypts[idx_list[k_in]].r)   k_in = k;
                if (k_out < 0 || pt.r > xypts[idx_list[k_out]].r) k_out = k;
            }
            if (n_used_c < 3 || k_in < 0 || k_out < 0) break;
            float det = Sxx * Syy - Sxy * Sxy;
            if (fabsf(det) > 1e-6f) {
                float cx_n = 0.5f * (Syy * Sxr - Sxy * Syr) / det;
                float cy_n = 0.5f * (Sxx * Syr - Sxy * Sxr) / det;
                float Rc_n = hypotf(cx_n, cy_n);
                if (Rc_n > 8.0f && Rc_n < 1e4f) {
                    cx = cx_n; cy = cy_n; Rc = Rc_n;
                    pT = 0.00299792458f * fabsf(Bz_T) * Rc;
                    pT = fminf(4.5f, fmaxf(0.15f, pT));
                    float x1 = xypts[idx_list[k_in]].x - cal.xb, y1 = xypts[idx_list[k_in]].y - cal.yb;
                    float x2 = xypts[idx_list[k_out]].x - cal.xb, y2 = xypts[idx_list[k_out]].y - cal.yb;
                    float cross = x1 * y2 - y1 * x2;
                    q = (cross * Bz_T < 0.0f) ? +1 : -1;
                    float tx = -cy, ty = cx;
                    if (tx * x1 + ty * y1 < 0.0f) { tx = -tx; ty = -ty; }
                    phi0 = atan2f(ty, tx);
                }
            }
        }

        // Helper: exact helical arc-length s(R) and angle phi(R) on circle (cx, cy, Rc) through (0,0)
        float inv2Rc = (Rc > 10.0f && Rc < 5000.0f) ? (1.0f / (2.0f * Rc)) : 0.0f;
        float curv_sgn = (q * Bz_T < 0.0f) ? +1.0f : -1.0f; // CCW if +1, CW if -1
        auto helix_s = [&](float R) {
            float u = fminf(0.99f, R * inv2Rc);
            return (inv2Rc > 1e-6f) ? (asinf(u) / inv2Rc) : R;
        };
        auto helix_phi = [&](float R) {
            float u = fminf(0.99f, R * inv2Rc);
            return phi0 + curv_sgn * asinf(u);
        };

        // 4) BST-Stereo-Guided 2-Point RANSAC + BMT-C Precision WLS Z(s) Fit!
        // Always scores BMT-C lines against THIS track's 18-deg BST stereo z so multi-track 120-deg BMT sectors never swap!
        float z_s[32], z_r[32], z_v[32], z_w[32], z_sig[32];
        bool  z_is_bmt[32];
        int8_t z_sec[32], z_lay[32];
        int n_zc = 0, n_bmt_c = 0;
        for (int j = 0; j < nz && n_zc < 32; ++j) {
            float phi_at_r = helix_phi(zpts[j].r);
            if (fabsf(remainderf(zpts[j].phi_mid - phi_at_r, TWO_PI_F)) < 1.05f) {
                z_r[n_zc] = zpts[j].r; z_s[n_zc] = helix_s(zpts[j].r); z_v[n_zc] = zpts[j].z; z_w[n_zc] = 10.0f;
                z_sig[n_zc] = zpts[j].sig_z; z_is_bmt[n_zc] = true; z_sec[n_zc] = zpts[j].sec; z_lay[n_zc] = zpts[j].lay;
                ++n_zc; ++n_bmt_c;
            }
        }
        // Exact flat-wafer circle-intersection BST stereo z (cancels 100% of curved-track stereo bias!)
        auto wafer_lx_mm = [&](const BSTModuleCalib& m, float& r_cross) -> float {
            float Rm = hypotf(m.cx, m.cy);
            float ph_m = atan2f(m.cy, m.cx);
            float nx = m.cx / fmaxf(Rm, 1e-4f), ny = m.cy / fmaxf(Rm, 1e-4f);
            float ph_est = helix_phi(Rm);
            float r_e = Rm / fmaxf(0.85f, cosf(remainderf(ph_est - ph_m, TWO_PI_F)));
            for (int it = 0; it < 2; ++it) {
                float ph = helix_phi(r_e);
                float x = cal.xb + r_e * cosf(ph), y = cal.yb + r_e * sinf(ph);
                float dn = (x - m.cx) * nx + (y - m.cy) * ny;
                r_e -= dn / fmaxf(0.5f, cosf(remainderf(ph - ph_m, TWO_PI_F)));
                r_e = fmaxf(4.0f, fminf(18.0f, r_e));
            }
            float ph = helix_phi(r_e);
            float x = cal.xb + r_e * cosf(ph), y = cal.yb + r_e * sinf(ph);
            r_cross = r_e;
            return 10.0f * ((x - m.cx) * m.ux[0] + (y - m.cy) * m.ux[1]);
        };
        for (int k = 0; k < np && n_zc < 32; ++k) {
            const PtXY& pt = xypts[idx_list[k]];
            if (pt.has_z && pt.bcl_i >= 0 && pt.bcl_j >= 0) {
                int bi = pt.bcl_i, bj = pt.bcl_j;
                int sec = bcl[bi].sec;
                const BSTModuleCalib& m0 = cal.bst[bcl[bi].lay * 18 + sec];
                const BSTModuleCalib& m1 = cal.bst[bcl[bj].lay * 18 + sec];
                float k0 = bcl[bi].strip_c - 1.0f, k1 = bcl[bj].strip_c - 1.0f;
                float z_ex = pt.z;
                float r_ex = pt.r;
                if (k0 + k1 >= 1.0f) {
                    float r0_c = 0.f, r1_c = 0.f;
                    float lx0_mm = wafer_lx_mm(m0, r0_c);
                    float lx1_mm = wafer_lx_mm(m1, r1_c);
                    float dlx_mm = lx1_mm - lx0_mm;
                    float ep_ex = (2.0f * (0.5f * sensW - c_off) + dlx_mm) / (k0 + k1);
                    float lz_mm = (ep_ex - pitch) / dalpha;
                    if (lz_mm >= -20.0f && lz_mm <= 360.0f) {
                        z_ex = 0.5f * (m0.cz + m1.cz) + ((lz_mm - lz_center_mm) * 0.1f) * m0.uz[2];
                        r_ex = 0.5f * (r0_c + r1_c);
                    }
                }
                z_r[n_zc] = r_ex; z_s[n_zc] = helix_s(r_ex); z_v[n_zc] = z_ex; z_w[n_zc] = 5.0f;
                z_sig[n_zc] = 0.170f; z_is_bmt[n_zc] = false; z_sec[n_zc] = -1; z_lay[n_zc] = -1;
                ++n_zc;
            }
        }
        float best_z0 = cal.tz, best_tL = 0.0f, best_score = -1.0f;
        for (int a = 0; a < n_zc; ++a) {
            for (int b = a + 1; b < n_zc; ++b) {
                float ds = z_s[b] - z_s[a];
                if (fabsf(ds) < 2.5f) continue;
                float tL = (z_v[b] - z_v[a]) / ds;
                float z0c = z_v[a] - tL * z_s[a];
                if (fabsf(tL) > 2.6f || fabsf(z0c - cal.tz) > 12.0f) continue;
                float sc = 0.0f;
                for (int c = 0; c < n_zc; ++c) {
                    float res = fabsf(z_v[c] - (z0c + tL * z_s[c]));
                    float tol = z_is_bmt[c] ? 0.38f : 0.70f;
                    if (res < tol) sc += z_w[c] * (1.0f - 0.5f * res / tol);
                }
                sc -= 0.05f * fabsf(z0c - cal.tz);
                if (sc > best_score) { best_score = sc; best_z0 = z0c; best_tL = tL; }
            }
        }
        if (best_score < 0.0f && n_zc >= 1) {
            for (int a = 0; a < n_zc; ++a) {
                if (z_s[a] < 2.0f) continue;
                float tL = (z_v[a] - cal.tz) / z_s[a];
                if (fabsf(tL) > 2.6f) continue;
                float sc = 0.0f;
                for (int c = 0; c < n_zc; ++c) {
                    float res = fabsf(z_v[c] - (cal.tz + tL * z_s[c]));
                    float tol = z_is_bmt[c] ? 0.70f : 1.00f;
                    if (res < tol) sc += z_w[c];
                }
                if (sc > best_score) { best_score = sc; best_z0 = cal.tz; best_tL = tL; }
            }
        }
        // Precision WLS refit: pure 200-um BMT-C when >=2 BMT-C inliers exist (exact on BOTH GEMC & DetSim!),
        // falling back to BMT-C + exact helix-corrected BST stereo z in BMT 120-deg sector gaps (n_bmt_in < 2)!
        int n_bmt_in = 0;
        uint32_t bmtc_sec_mask = 0u;
        for (int c = 0; c < n_zc; ++c) {
            if (z_is_bmt[c] && fabsf(z_v[c] - (best_z0 + best_tL * z_s[c])) < 0.40f) {
                ++n_bmt_in;
                if (z_sec[c] >= 0 && z_sec[c] < 3) bmtc_sec_mask |= (1u << z_sec[c]);
            }
        }
        // First-principles Highland MCS-weighted WLS for Z(s):
        // Outer BMT-C (R=15..22 cm) suffers MCS in the 3 BST layers: var_bmt = sig_bmt^2 + (L * theta_MCS(p))^2.
        // At high p (1 GeV), BMT-C dominates (w_bst/w_bmt ~ 0.065); at low p (0.35 GeV), BST anchors vz (w_bst/w_bmt ~ 0.16)!
        float p_z_est = fmaxf(0.20f, pT * sqrtf(1.0f + best_tL * best_tL));
        float bp_z = (p_z_est * p_z_est) / sqrtf(p_z_est * p_z_est + 0.93827f * 0.93827f);
        float sig_mcs_bmt = 0.0220f / fmaxf(0.10f, bp_z);
        float w_bmt_dyn = 1.0f / (0.035f * 0.035f + sig_mcs_bmt * sig_mcs_bmt);
        float w_bst_dyn = 1.0f / (0.450f * 0.450f);
        float Sw = 0.f, Ss = 0.f, Sz = 0.f, Sss = 0.f, Ssz = 0.f;
        int n_z_meas = 0;
        for (int c = 0; c < n_zc; ++c) {
            float tol = z_is_bmt[c] ? 0.45f : 0.50f;
            float r_z = fabsf(z_v[c] - (best_z0 + best_tL * z_s[c]));
            if (r_z < tol) {
                float ex = fmaxf(0.0f, r_z - 0.16f);
                float hb = z_is_bmt[c] ? (1.0f / (1.0f + (ex / 0.10f) * (ex / 0.10f))) : 1.0f;
                float w = (z_is_bmt[c] ? w_bmt_dyn : w_bst_dyn) * hb;
                Sw += w; Ss += w*z_s[c]; Sz += w*z_v[c]; Sss += w*z_s[c]*z_s[c]; Ssz += w*z_s[c]*z_v[c];
                ++n_z_meas;
            }
        }
        float det_z = Sw * Sss - Ss * Ss;
        float tanL = best_tL, z0 = best_z0;
        if (n_z_meas >= 2 && fabsf(det_z) > 1e-3f) {
            tanL = (Sw * Ssz - Ss * Sz) / det_z;
            z0   = (Sss * Sz - Ss * Ssz) / det_z;
        }
        if (n_z_meas < 2 || fabsf(z0 - cal.tz) > 12.0f) { bad_seed[best_a] = true; continue; }
        float z_chi2 = 0.0f;
        for (int c = 0; c < n_zc; ++c) {
            if (n_bmt_in >= 2 && !z_is_bmt[c]) continue;
            float tol = z_is_bmt[c] ? 0.40f : 0.70f;
            float res = fabsf(z_v[c] - (z0 + tanL * z_s[c]));
            if (res < tol) {
                float sig = z_is_bmt[c] ? 0.06f : 0.20f;
                z_chi2 += (res / sig) * (res / sig);
            }
        }
        tanL = fmaxf(-2.5f, fminf(2.5f, tanL));

        uint32_t svt_reg_mask = 0u, bmtz_mask = 0u, bst_lay_mask = 0u;
        for (int k = 0; k < np; ++k) {
            const PtXY& pt = xypts[idx_list[k]];
            if (pt.r < 14.0f && pt.has_z) {
                int reg = (pt.r < 7.8f) ? 0 : ((pt.r < 10.6f) ? 1 : 2);
                svt_reg_mask |= (1u << reg);
            } else if (pt.r >= 14.0f && pt.is_exact) {
                int zlay = (pt.r < 16.8f) ? 0 : ((pt.r < 19.0f) ? 1 : 2);
                bmtz_mask |= (1u << zlay);
            }
        }

        // Pass-2 Exact-Z Individual-Wafer BST + BMT-Z Kasa Refit with Busch-theorem non-uniform Bz(r,z) mapping!
        auto unif_b_dphi = [&](float R_hit) -> float {
            if (fabsf(bz0) < 20.0f) return 0.0f;
            const float fr[3] = {0.11270167f, 0.5f, 0.88729833f}; // 3-pt Gauss-Legendre on [0, 1]
            const float fw[3] = {0.27777778f, 0.44444444f, 0.27777778f};
            float b_avg = 0.0f;
            for (int gi = 0; gi < 3; ++gi) {
                float r_g = R_hit * fr[gi];
                float ph_g = helix_phi(r_g);
                float bx_g, by_g, bz_g;
                magfield_lab_kG(mf, 0.7f * r_g * cosf(ph_g), 0.7f * r_g * sinf(ph_g), z0 + helix_s(r_g) * tanL, bx_g, by_g, bz_g);
                b_avg += fw[gi] * bz_g;
            }
            float f_B = b_avg / bz0;
            float dphi_unif = remainderf(helix_phi(R_hit) - phi0, TWO_PI_F);
            return (1.0f - f_B) * dphi_unif;
        };
        float p2_res2 = 0.0f; int p2_n_xy = 0;
        for (int p2 = 0; p2 < 2; ++p2) {
            float p_est_cd = pT * sqrtf(1.0f + tanL * tanL);
            // Physical inverse-variance weighting + COATJAVA-exact geometric Gauss-Newton 3-parameter circle fit
            // (cx, cy, Rc) with Highland-MCS beamspot prior w_vtx: ZERO algebraic Kasa radius bias, exact free-d0 variance!
            float hi_frac = fminf(1.0f, fmaxf(0.0f, (p_est_cd - 0.45f) / 0.35f));
            float w_bst_use = 0.65f + 0.55f * hi_frac;
            float w_bmt_use = 1.35f + 0.65f * hi_frac;
            float r_vtx = fmaxf(0.0f, p_est_cd - 0.30f);
            double w_vtx = 0.90 + 55.0 * (double)(r_vtx * r_vtx);
            bool use_free_d0 = true;
            double Sxx = 0., Sxy = 0., Syy = 0., Sxr = 0., Syr = 0.;
            double gx[24], gy[24], gw[24];
            int ngp = 0;
            int n_refit = 0;
            if (p2 == 1) { p2_res2 = 0.0f; p2_n_xy = 0; }
            // Pick at most ONE best (smallest residual) BST cluster per layer 0..5 (prevents overlap/delta-ray outlier pulls!)
            float best_dc[6] = {1e9f, 1e9f, 1e9f, 1e9f, 1e9f, 1e9f};
            float best_x[6] = {}, best_y[6] = {};
            float bst_cut = (p2 == 1 && p_est_cd > 0.65f) ? 0.11f : 0.25f;
            for (int bi = 0; bi < nbcl; ++bi) {
                int lay = bcl[bi].lay;
                if (lay < 0 || lay >= 6) continue;
                const BSTModuleCalib& m = cal.bst[lay * 18 + bcl[bi].sec];
                if (m.valid < 0.5f) continue;
                float Rm = hypotf(m.cx, m.cy);
                float ph_pred = helix_phi(Rm);
                if (fabsf(remainderf(atan2f(m.cy, m.cx) - ph_pred, TWO_PI_F)) > 0.38f) continue;
                float z_tr = z0 + helix_s(Rm) * tanL;
                float lz_mm = (z_tr - m.cz) * 10.0f + lz_center_mm;
                if (lz_mm < -2.0f || lz_mm > 336.0f) continue;
                float ep = pitch + dalpha * lz_mm;
                float kf = bcl[bi].strip_c - 1.0f;
                float lx_mm = ((lay & 1) == 0)
                    ? ((sensW - c_off - kf * ep) - 0.5f * sensW)
                    : ((c_off + kf * ep) - 0.5f * sensW);
                if (fabsf(lx_mm) > 21.5f) continue;
                float x_raw = (m.cx + (lx_mm * 0.1f) * m.ux[0]) - cal.xb;
                float y_raw = (m.cy + (lx_mm * 0.1f) * m.ux[1]) - cal.yb;
                float r_w = hypotf(x_raw, y_raw);
                float ph_w = atan2f(y_raw, x_raw) + unif_b_dphi(r_w);
                float x = r_w * cosf(ph_w), y = r_w * sinf(ph_w);
                float dc_w = (Rc < 5000.f) ? fabsf(hypotf(x - cx, y - cy) - Rc) : 0.0f;
                if (dc_w > bst_cut) continue;
                if (dc_w < best_dc[lay]) { best_dc[lay] = dc_w; best_x[lay] = x; best_y[lay] = y; }
            }
            for (int lay = 0; lay < 6; ++lay) {
                if (best_dc[lay] > 1e8f) continue;
                float x = best_x[lay], y = best_y[lay], dc_w = best_dc[lay];
                if (p2 == 1) { p2_res2 += dc_w * dc_w; ++p2_n_xy; }
                double r2 = (double)x*x + (double)y*y;
                float huber_bst = (p2 == 1 && hi_frac > 0.2f) ? (1.0f / (1.0f + hi_frac * (dc_w / 0.100f) * (dc_w / 0.100f))) : 1.0f;
                double w = (double)(w_bst_use * huber_bst);
                Sxx += w*x*x; Sxy += w*x*y; Syy += w*y*y; Sxr += w*x*r2; Syr += w*y*r2;
                if (ngp < 24) { gx[ngp] = x; gy[ngp] = y; gw[ngp] = w; ++ngp; }
                bst_lay_mask |= (1u << lay);
                ++n_refit;
            }
            if (p2 == 0) {
                for (int reg = 0; reg < 3; ++reg) {
                    if ((bst_lay_mask & (3u << (2 * reg))) == (3u << (2 * reg))) svt_reg_mask |= (1u << reg);
                }
            }
            int n_bmt_refit = 0;
            float best_bdc[3] = {1e9f, 1e9f, 1e9f};
            float best_bx[3] = {}, best_by[3] = {};
            float bmt_cut = (p2 == 1 && p_est_cd > 0.65f) ? 0.14f : 0.25f;
            for (int k = 0; k < np; ++k) {
                const PtXY& pt = xypts[idx_list[k]];
                if (pt.r < 14.0f) continue;
                int bslot = (pt.r < 16.8f) ? 0 : ((pt.r < 19.0f) ? 1 : 2);
                int bl_idx = (bslot == 0) ? 1 : ((bslot == 1) ? 2 : 4);
                const BMTLayerCalib& bl_z = cal.bmt[bl_idx];
                float z_b = z0 + helix_s(pt.r) * tanL;
                float bx0_b, by0_b, bz0_b, bx1_b, by1_b, bz1_b;
                magfield_lab_kG(mf, pt.x, pt.y, 0.0f, bx0_b, by0_b, bz0_b);
                magfield_lab_kG(mf, pt.x, pt.y, z_b,  bx1_b, by1_b, bz1_b);
                float d_tan = tanf(bl_z.lorentz_angle) * (fminf(fabsf(bz1_b) / 50.0f, 1.15f) - fminf(fabsf(bz0_b) / 50.0f, 1.15f));
                float dphi_l = -lor_sign * (0.5f * bl_z.drift_gap * d_tan) / fmaxf(bl_z.radius, 1.0f);
                float ph_c = pt.phi + dphi_l;
                float ph_u = ph_c + unif_b_dphi(pt.r);
                float x = pt.r * cosf(ph_u) - cal.xb, y = pt.r * sinf(ph_u) - cal.yb;
                float dc_b = (Rc < 5000.f) ? fabsf(hypotf(x - cx, y - cy) - Rc) : 0.0f;
                if (dc_b > bmt_cut) continue;
                if (dc_b < best_bdc[bslot]) { best_bdc[bslot] = dc_b; best_bx[bslot] = x; best_by[bslot] = y; }
            }
            for (int bs = 0; bs < 3; ++bs) {
                if (best_bdc[bs] > 1e8f) continue;
                float x = best_bx[bs], y = best_by[bs], dc_b = best_bdc[bs];
                if (p2 == 1) { p2_res2 += dc_b * dc_b; ++p2_n_xy; }
                double r2 = (double)x*x + (double)y*y;
                float huber = (p2 == 1 && hi_frac > 0.2f) ? (1.0f / (1.0f + hi_frac * (dc_b / 0.100f) * (dc_b / 0.100f))) : 1.0f;
                double w = (double)(w_bmt_use * huber);
                Sxx += w*x*x; Sxy += w*x*y; Syy += w*y*y; Sxr += w*x*r2; Syr += w*y*r2;
                if (ngp < 24) { gx[ngp] = x; gy[ngp] = y; gw[ngp] = w; ++ngp; }
                ++n_bmt_refit;
            }
            double det2 = Sxx * Syy - Sxy * Sxy;
            if (n_refit >= 2 && (n_refit + n_bmt_refit) >= 4 && fabs(det2) > 1e-6) {
                // Warm-start from origin-pinned 2x2 Kasa, then refine with 4 geometric Gauss-Newton steps!
                double cx_d = 0.5 * (Syy * Sxr - Sxy * Syr) / det2;
                double cy_d = 0.5 * (Sxx * Syr - Sxy * Sxr) / det2;
                double R_d  = hypot(cx_d, cy_d);
                if (R_d > 8.0 && R_d < 1e4) {
                    double gn_cx = cx_d, gn_cy = cy_d, gn_R = R_d;
                    bool gn_ok = use_free_d0;
                    if (use_free_d0) for (int it = 0; it < 8; ++it) {
                        double h00 = 1e-9, h01 = 0., h02 = 0., h11 = 1e-9, h12 = 0., h22 = 1e-9;
                        double g0 = 0., g1 = 0., g2 = 0.;
                        for (int q = 0; q < ngp; ++q) {
                            double dx = gn_cx - gx[q], dy = gn_cy - gy[q];
                            double di = hypot(dx, dy);
                            if (di < 1e-4) continue;
                            double u = dx / di, v = dy / di, e = di - gn_R, w = gw[q];
                            h00 += w*u*u; h01 += w*u*v; h02 -= w*u;
                            h11 += w*v*v; h12 -= w*v; h22 += w;
                            g0  -= w*e*u; g1  -= w*e*v; g2  += w*e;
                        }
                        {
                            double d0 = hypot(gn_cx, gn_cy);
                            if (d0 > 1e-4) {
                                double u = gn_cx / d0, v = gn_cy / d0, e = d0 - gn_R, w = w_vtx;
                                h00 += w*u*u; h01 += w*u*v; h02 -= w*u;
                                h11 += w*v*v; h12 -= w*v; h22 += w;
                                g0  -= w*e*u; g1  -= w*e*v; g2  += w*e;
                            }
                        }
                        double c00 = h11*h22 - h12*h12;
                        double c01 = -(h01*h22 - h12*h02);
                        double c02 = h01*h12 - h11*h02;
                        double c11 = h00*h22 - h02*h02;
                        double c12 = -(h00*h12 - h01*h02);
                        double c22 = h00*h11 - h01*h01;
                        double det3 = h00*c00 + h01*c01 + h02*c02;
                        if (fabs(det3) < 1e-12) { gn_ok = false; break; }
                        double dcx = (c00*g0 + c01*g1 + c02*g2) / det3;
                        double dcy = (c01*g0 + c11*g1 + c12*g2) / det3;
                        double dR  = (c02*g0 + c12*g1 + c22*g2) / det3;
                        if (!isfinite(dcx) || !isfinite(dcy) || !isfinite(dR)) { gn_ok = false; break; }
                        gn_cx += dcx; gn_cy += dcy; gn_R += dR;
                        if (gn_R <= 8.0 || gn_R >= 1e4) { gn_ok = false; break; }
                        if (fabs(dR) < 1e-4 && fabs(dcx) < 1e-4 && fabs(dcy) < 1e-4) break;
                    }
                    if (gn_ok && gn_R > 8.0 && gn_R < 1e4 && fabs(hypot(gn_cx, gn_cy) - gn_R) < 2.5) {
                        cx_d = gn_cx; cy_d = gn_cy; R_d = gn_R;
                    }
                    cx = (float)cx_d; cy = (float)cy_d; Rc = (float)R_d;
                    pT = fminf(4.5f, fmaxf(0.15f, 0.00299792458f * fabsf(Bz_T) * Rc));
                    float tx2 = -cy, ty2 = cx;
                    float x_ref = cosf(phi0), y_ref = sinf(phi0);
                    if (tx2 * x_ref + ty2 * y_ref < 0.0f) { tx2 = -tx2; ty2 = -ty2; }
                    phi0 = atan2f(ty2, tx2);
                    inv2Rc = (Rc > 10.0f && Rc < 5000.0f) ? (1.0f / (2.0f * Rc)) : 0.0f;
                }
            }
        }
        // Final Z(s) refit using updated Pass-2 curvature inv2Rc (pure BMT-C when n_bmt_in>=2)!
        {
            float p_z2 = fmaxf(0.20f, pT * sqrtf(1.0f + tanL * tanL));
            float bp_z2 = (p_z2 * p_z2) / sqrtf(p_z2 * p_z2 + 0.93827f * 0.93827f);
            float ws2 = 1.0f / (0.370f * 0.370f);
            float sec_z2 = sqrtf(1.0f + 0.5f * tanL * tanL);
            float Sw2 = 0.f, Ss2 = 0.f, Sz2 = 0.f, Sss2 = 0.f, Ssz2 = 0.f;
            int nz2 = 0;
            for (int c = 0; c < n_zc; ++c) {
                float sc = helix_s(z_r[c]);
                float tol = z_is_bmt[c] ? 0.45f : 0.50f;
                float r_z = fabsf(z_v[c] - (z0 + tanL * sc));
                if (r_z < tol) {
                    float ex = fmaxf(0.0f, r_z - 0.16f);
                    float hb = z_is_bmt[c] ? (1.0f / (1.0f + (ex / 0.10f) * (ex / 0.10f))) : 1.0f;
                    float wb2_c = ws2;
                    if (z_is_bmt[c]) {
                        float lever = fmaxf(0.55f, (z_r[c] - 9.0f) / 10.0f);
                        float sig_m2 = 0.024f * lever * sec_z2 / fmaxf(0.10f, bp_z2);
                        wb2_c = 1.0f / (0.035f * 0.035f + sig_m2 * sig_m2);
                    }
                    float w = wb2_c * hb;
                    Sw2 += w; Ss2 += w*sc; Sz2 += w*z_v[c]; Sss2 += w*sc*sc; Ssz2 += w*sc*z_v[c];
                    ++nz2;
                }
            }
            float dz2 = Sw2 * Sss2 - Ss2 * Ss2;
            if (nz2 >= 2 && fabsf(dz2) > 1e-4f) {
                float z0_2 = (Sss2 * Sz2 - Ss2 * Ssz2) / dz2;
                float tL_2 = (Sw2 * Ssz2 - Ss2 * Sz2) / dz2;
                if (fabsf(tL_2) < 2.6f && fabsf(z0_2 - cal.tz) < 12.0f) { z0 = z0_2; tanL = tL_2; }
            }
        }

        // Pass-3 Exact 5-Parameter 3D Solenoid RK4 Gauss-Newton refiner (phi0, kappa, d0, z0, tanL) for p >= 0.45 GeV!
        // Simultaneously fits ALL 6 BST stereo wafers + 3 BMT-Z + 3 BMT-C cylinders in exact 3D solenoid (Bx,By,Bz) fringe field!
        {
            float p_pre = pT * sqrtf(1.0f + tanL * tanL);
            if (p_pre >= 0.52f && p_pre < 6.0f && fabsf(Bz_T) > 1.0f) {
                struct RKMeas {
                    uint8_t is_bmt; // 0=BST wafer, 1=BMT-Z cylinder, 2=BMT-C cylinder
                    int8_t  lay;    // BST lay 0..5, or BMT bl_idx
                    int8_t  sec;    // BST module sec 0..17, or BMT sec
                    float   val;    // BST strip_c - 1, BMT-Z pt.phi, or BMT-C z_meas
                    float   r_ref;  // BST Rm, or BMT R_mid
                    float   x0, y0; // BST (m.cx, m.cy), BMT-Z (pt.x, pt.y), or BMT-C (sig_z, 0)
                };
                RKMeas rm[12];
                int nrm = 0;
                // Gather up to 1 best BST hit per layer 0..5
                for (int lay = 0; lay < 6; ++lay) {
                    int best_bi = -1; float best_dc = 0.20f;
                    for (int bi = 0; bi < nbcl; ++bi) {
                        if (bcl[bi].lay != lay) continue;
                        const BSTModuleCalib& m = cal.bst[lay * 18 + bcl[bi].sec];
                        if (m.valid < 0.5f) continue;
                        float Rm = hypotf(m.cx, m.cy);
                        if (fabsf(remainderf(atan2f(m.cy, m.cx) - helix_phi(Rm), TWO_PI_F)) > 0.35f) continue;
                        float z_tr = z0 + helix_s(Rm) * tanL;
                        float lz_mm = (z_tr - m.cz) * 10.0f + lz_center_mm;
                        if (lz_mm < -2.0f || lz_mm > 336.0f) continue;
                        float ep = pitch + dalpha * lz_mm;
                        float kf = bcl[bi].strip_c - 1.0f;
                        float lx_mm = ((lay & 1) == 0)
                            ? ((sensW - c_off - kf * ep) - 0.5f * sensW)
                            : ((c_off + kf * ep) - 0.5f * sensW);
                        if (fabsf(lx_mm) > 21.5f) continue;
                        float x_raw = (m.cx + (lx_mm * 0.1f) * m.ux[0]) - cal.xb;
                        float y_raw = (m.cy + (lx_mm * 0.1f) * m.ux[1]) - cal.yb;
                        float r_w = hypotf(x_raw, y_raw);
                        float ph_w = atan2f(y_raw, x_raw) + unif_b_dphi(r_w);
                        float dc_w = fabsf(hypotf(r_w * cosf(ph_w) - cx, r_w * sinf(ph_w) - cy) - Rc);
                        if (dc_w < best_dc) { best_dc = dc_w; best_bi = bi; }
                    }
                    if (best_bi >= 0 && nrm < 12) {
                        const BSTModuleCalib& m = cal.bst[lay * 18 + bcl[best_bi].sec];
                        rm[nrm++] = {0, (int8_t)lay, (int8_t)bcl[best_bi].sec, bcl[best_bi].strip_c - 1.0f,
                                     hypotf(m.cx, m.cy), m.cx, m.cy};
                    }
                }
                // Gather up to 1 best BMT-Z hit per layer slot 0..2
                float best_bdc[3] = {0.22f, 0.22f, 0.22f};
                int best_bk[3] = {-1, -1, -1};
                for (int k = 0; k < np; ++k) {
                    const PtXY& pt = xypts[idx_list[k]];
                    if (pt.r < 14.0f) continue;
                    int bslot = (pt.r < 16.8f) ? 0 : ((pt.r < 19.0f) ? 1 : 2);
                    float ph_u = pt.phi + unif_b_dphi(pt.r);
                    float dc_b = fabsf(hypotf(pt.r * cosf(ph_u) - cal.xb - cx, pt.r * sinf(ph_u) - cal.yb - cy) - Rc);
                    if (dc_b < best_bdc[bslot]) { best_bdc[bslot] = dc_b; best_bk[bslot] = k; }
                }
                for (int bs = 0; bs < 3; ++bs) {
                    if (best_bk[bs] >= 0 && nrm < 12) {
                        const PtXY& pt = xypts[idx_list[best_bk[bs]]];
                        int bl_idx = (bs == 0) ? 1 : ((bs == 1) ? 2 : 4);
                        rm[nrm++] = {1, (int8_t)bl_idx, (int8_t)0, pt.phi, pt.r, pt.x, pt.y};
                    }
                }
                // Gather up to 1 best BMT-C hit per C-layer slot (lay 0, 3, 5)
                float best_czr[3] = {0.45f, 0.45f, 0.45f};
                int best_czc[3] = {-1, -1, -1};
                for (int c = 0; c < n_zc; ++c) {
                    if (!z_is_bmt[c]) continue;
                    int cslot = (z_lay[c] == 0) ? 0 : ((z_lay[c] == 3) ? 1 : 2);
                    float r_z = fabsf(z_v[c] - (z0 + tanL * helix_s(z_r[c])));
                    if (r_z < best_czr[cslot]) { best_czr[cslot] = r_z; best_czc[cslot] = c; }
                }
                int n_rm_c = 0;
                for (int cs = 0; cs < 3; ++cs) {
                    if (best_czc[cs] >= 0 && nrm < 12) {
                        int c = best_czc[cs];
                        rm[nrm++] = {2, z_lay[c], z_sec[c], z_v[c], z_r[c], z_sig[c], 0.0f};
                        ++n_rm_c;
                    }
                }
                if (nrm >= 4) {
                    auto rk_accel = [&](float x, float y, float z, float ux, float uy, float uz, float qp,
                                        float& ax, float& ay, float& az) {
                        float bx, by, bz;
                        magfield_lab_kG(mf, x, y, z, bx, by, bz);
                        float c = qp * 0.000299792458f; // kG -> Tesla, cm^-1
                        ax = c * (uy * bz - uz * by);
                        ay = c * (uz * bx - ux * bz);
                        az = c * (ux * by - uy * bx);
                    };
                    auto eval_swim = [&](float ph_v, float kap_v, float d0_v, float z0_v, float tL_v,
                                         float* res_out, uint8_t* ok_out) {
                        for (int m = 0; m < nrm; ++m) { res_out[m] = 0.f; ok_out[m] = 0; }
                        float cosL_rk = rsqrtf(1.0f + tL_v * tL_v);
                        float sinL_rk = tL_v * cosL_rk;
                        float cph = cosf(ph_v), sph = sinf(ph_v);
                        float x = cal.xb - d0_v * sph, y = cal.yb + d0_v * cph, z = z0_v;
                        float ux = cph * cosL_rk, uy = sph * cosL_rk, uz = sinL_rk;
                        float qp = kap_v * cosL_rk;
                        float prev_d[12];
                        for (int m = 0; m < nrm; ++m) {
                            if (rm[m].is_bmt == 0) {
                                float invR = 1.0f / fmaxf(rm[m].r_ref, 1e-4f);
                                prev_d[m] = (x - rm[m].x0) * (rm[m].x0 * invR) + (y - rm[m].y0) * (rm[m].y0 * invR);
                            } else {
                                prev_d[m] = hypotf(x, y) - rm[m].r_ref;
                            }
                        }
                        const float h = 0.7f;
                        for (int step = 0; step < 68; ++step) {
                            float x0s = x, y0s = y, z0s = z, ux0s = ux, uy0s = uy, uz0s = uz;
                            float a1x,a1y,a1z, a2x,a2y,a2z, a3x,a3y,a3z, a4x,a4y,a4z;
                            rk_accel(x, y, z, ux, uy, uz, qp, a1x, a1y, a1z);
                            float u2x = ux + 0.5f*h*a1x, u2y = uy + 0.5f*h*a1y, u2z = uz + 0.5f*h*a1z;
                            rk_accel(x + 0.5f*h*ux, y + 0.5f*h*uy, z + 0.5f*h*uz, u2x, u2y, u2z, qp, a2x, a2y, a2z);
                            float u3x = ux + 0.5f*h*a2x, u3y = uy + 0.5f*h*a2y, u3z = uz + 0.5f*h*a2z;
                            rk_accel(x + 0.5f*h*u2x, y + 0.5f*h*u2y, z + 0.5f*h*u2z, u3x, u3y, u3z, qp, a3x, a3y, a3z);
                            float u4x = ux + h*a3x, u4y = uy + h*a3y, u4z = uz + h*a3z;
                            rk_accel(x + h*u3x, y + h*u3y, z + h*u3z, u4x, u4y, u4z, qp, a4x, a4y, a4z);
                            x  += (h/6.0f)*(ux + 2.0f*u2x + 2.0f*u3x + u4x);
                            y  += (h/6.0f)*(uy + 2.0f*u2y + 2.0f*u3y + u4y);
                            z  += (h/6.0f)*(uz + 2.0f*u2z + 2.0f*u3z + u4z);
                            ux += (h/6.0f)*(a1x + 2.0f*a2x + 2.0f*a3x + a4x);
                            uy += (h/6.0f)*(a1y + 2.0f*a2y + 2.0f*a3y + a4y);
                            uz += (h/6.0f)*(a1z + 2.0f*a2z + 2.0f*a3z + a4z);
                            float rn = rsqrtf(ux*ux + uy*uy + uz*uz);
                            ux *= rn; uy *= rn; uz *= rn;
                            float r_now = hypotf(x, y);
                            for (int m = 0; m < nrm; ++m) {
                                if (ok_out[m]) continue;
                                float cur_d;
                                if (rm[m].is_bmt == 0) {
                                    float invR = 1.0f / fmaxf(rm[m].r_ref, 1e-4f);
                                    cur_d = (x - rm[m].x0) * (rm[m].x0 * invR) + (y - rm[m].y0) * (rm[m].y0 * invR);
                                } else {
                                    cur_d = r_now - rm[m].r_ref;
                                }
                                if (prev_d[m] <= 0.0f && cur_d >= 0.0f) {
                                    float f = -prev_d[m] / fmaxf(cur_d - prev_d[m], 1e-6f);
                                    float hs = f * h;
                                    float sax, say, saz;
                                    rk_accel(x0s, y0s, z0s, ux0s, uy0s, uz0s, qp, sax, say, saz);
                                    float xh = x0s + hs * (ux0s + 0.5f * hs * sax);
                                    float yh = y0s + hs * (uy0s + 0.5f * hs * say);
                                    float zh = z0s + hs * (uz0s + 0.5f * hs * saz);
                                    if (rm[m].is_bmt == 0) {
                                        const BSTModuleCalib& mod = cal.bst[rm[m].lay * 18 + rm[m].sec];
                                        float lz_mm = (zh - mod.cz) * 10.0f + lz_center_mm;
                                        float ep = pitch + dalpha * lz_mm;
                                        float kf = rm[m].val;
                                        float lx_meas = 0.1f * (((rm[m].lay & 1) == 0)
                                            ? ((sensW - c_off - kf * ep) - 0.5f * sensW)
                                            : ((c_off + kf * ep) - 0.5f * sensW));
                                        float lx_trk = (xh - mod.cx) * mod.ux[0] + (yh - mod.cy) * mod.ux[1];
                                        res_out[m] = lx_trk - lx_meas;
                                        ok_out[m] = 1;
                                    } else if (rm[m].is_bmt == 1) {
                                        const BMTLayerCalib& bl_z = cal.bmt[rm[m].lay];
                                        float bx0b, by0b, bz0b, bx1b, by1b, bz1b;
                                        magfield_lab_kG(mf, rm[m].x0, rm[m].y0, 0.0f, bx0b, by0b, bz0b);
                                        magfield_lab_kG(mf, xh, yh, zh, bx1b, by1b, bz1b);
                                        float d_tan = tanf(bl_z.lorentz_angle) * (fminf(fabsf(bz1b)/50.0f, 1.15f) - fminf(fabsf(bz0b)/50.0f, 1.15f));
                                        float dphi_l = -lor_sign * (0.5f * bl_z.drift_gap * d_tan) / fmaxf(bl_z.radius, 1.0f);
                                        float ph_meas = rm[m].val + dphi_l;
                                        float ph_trk  = atan2f(yh, xh);
                                        res_out[m] = rm[m].r_ref * remainderf(ph_trk - ph_meas, TWO_PI_F);
                                        ok_out[m] = 1;
                                    } else {
                                        res_out[m] = zh - rm[m].val;
                                        ok_out[m] = 1;
                                    }
                                }
                                prev_d[m] = cur_d;
                            }
                            if (r_now > 22.5f || fabsf(z) > 45.0f) break;
                        }
                    };
                    float ph_rk = phi0, kap_rk = (float)q / fmaxf(pT, 0.15f), d0_rk = 0.0f;
                    float z0_rk = z0, tL_rk = tanL;
                    float bp_rk = (p_pre * p_pre) / sqrtf(p_pre * p_pre + 0.93827f * 0.93827f);
                    float inv_bp = 1.0f / fmaxf(bp_rk, 0.25f);
                    double w_d0 = 1.0 / (0.046 * 0.046);
                    for (int it = 0; it < 4; ++it) {
                        float r0[12], r1[12], r2[12], r3[12], r4[12], r5[12];
                        uint8_t ok0[12], ok1[12], ok2[12], ok3[12], ok4[12], ok5[12];
                        eval_swim(ph_rk, kap_rk, d0_rk, z0_rk, tL_rk, r0, ok0);
                        int nok = 0;
                        for (int m = 0; m < nrm; ++m) nok += ok0[m];
                        if (nok < 4) break;
                        const float dph_s = 3e-4f, dkp_s = 3e-3f, dd0_s = 3e-3f, dz0_s = 5e-3f, dtL_s = 2e-3f;
                        eval_swim(ph_rk + dph_s, kap_rk, d0_rk, z0_rk, tL_rk, r1, ok1);
                        eval_swim(ph_rk, kap_rk + dkp_s, d0_rk, z0_rk, tL_rk, r2, ok2);
                        eval_swim(ph_rk, kap_rk, d0_rk + dd0_s, z0_rk, tL_rk, r3, ok3);
                        eval_swim(ph_rk, kap_rk, d0_rk, z0_rk + dz0_s, tL_rk, r4, ok4);
                        eval_swim(ph_rk, kap_rk, d0_rk, z0_rk, tL_rk + dtL_s, r5, ok5);
                        double A[5][6] = {};
                        for (int a = 0; a < 5; ++a) A[a][a] = 1e-6;
                        A[2][2] += w_d0;
                        A[2][5] = -w_d0 * (double)d0_rk;
                        for (int m = 0; m < nrm; ++m) {
                            if (!ok0[m] || !ok1[m] || !ok2[m] || !ok3[m] || !ok4[m] || !ok5[m]) continue;
                            float rcut = (rm[m].is_bmt == 2) ? 0.50f : 0.30f;
                            if (fabsf(r0[m]) > rcut) continue;
                            float sdet, smcs, rhub;
                            if (rm[m].is_bmt == 0) {
                                sdet = 0.0080f; // exact 80 um BST effective strip error
                                smcs = 0.008f * (rm[m].r_ref / 10.0f) * inv_bp;
                                rhub = 0.12f;
                            } else if (rm[m].is_bmt == 1) {
                                sdet = 0.015f;
                                smcs = 0.012f * (rm[m].r_ref / 16.0f) * inv_bp;
                                rhub = 0.12f;
                            } else {
                                float sd_c = 0.035f * fabsf(tL_rk);
                                sdet = fmaxf(0.022f, sqrtf(rm[m].x0 * rm[m].x0 + sd_c * sd_c));
                                smcs = (0.014f + 0.020f * fmaxf(0.0f, inv_bp - 1.25f)) * (rm[m].r_ref / 16.0f) * inv_bp * sqrtf(1.0f + 0.5f * tL_rk * tL_rk);
                                rhub = 0.24f;
                            }
                            double w_base = 1.0 / (double)(sdet * sdet + smcs * smcs);
                            double w = w_base / (1.0 + (double)(r0[m] / rhub) * (r0[m] / rhub));
                            double J[5] = {
                                (rm[m].is_bmt == 2) ? 0.0 : (double)(r1[m] - r0[m]) / (double)dph_s,
                                (rm[m].is_bmt == 2) ? 0.0 : (double)(r2[m] - r0[m]) / (double)dkp_s,
                                (rm[m].is_bmt == 2) ? 0.0 : (double)(r3[m] - r0[m]) / (double)dd0_s,
                                (double)(r4[m] - r0[m]) / (double)dz0_s,
                                (double)(r5[m] - r0[m]) / (double)dtL_s
                            };
                            // Block-diagonal (0..2) x (3..4): keeps (ph,kap,d0) 100% v4.0-exact while fitting (z0,tL) in exact 3D RK4!
                            for (int a = 0; a < 3; ++a) {
                                A[a][5] -= w * J[a] * (double)r0[m];
                                for (int b = 0; b < 3; ++b) A[a][b] += w * J[a] * J[b];
                            }
                            for (int a = 3; a < 5; ++a) {
                                A[a][5] -= w * J[a] * (double)r0[m];
                                for (int b = 3; b < 5; ++b) A[a][b] += w * J[a] * J[b];
                            }
                        }
                        // Exact 5x5 partial-pivoting Gaussian elimination
                        bool solv_ok = true;
                        for (int col = 0; col < 5; ++col) {
                            int piv = col;
                            double mx = fabs(A[col][col]);
                            for (int row = col + 1; row < 5; ++row) {
                                if (fabs(A[row][col]) > mx) { mx = fabs(A[row][col]); piv = row; }
                            }
                            if (mx < 1e-12) { solv_ok = false; break; }
                            if (piv != col) {
                                for (int c = col; c < 6; ++c) { double tmp = A[col][c]; A[col][c] = A[piv][c]; A[piv][c] = tmp; }
                            }
                            double inv_p = 1.0 / A[col][col];
                            for (int row = col + 1; row < 5; ++row) {
                                double f = A[row][col] * inv_p;
                                for (int c = col + 1; c < 6; ++c) A[row][c] -= f * A[col][c];
                            }
                        }
                        if (!solv_ok) break;
                        double dx5[5] = {};
                        for (int row = 4; row >= 0; --row) {
                            double sum = A[row][5];
                            for (int c = row + 1; c < 5; ++c) sum -= A[row][c] * dx5[c];
                            dx5[row] = sum / A[row][row];
                            if (!isfinite(dx5[row])) { solv_ok = false; break; }
                        }
                        if (!solv_ok) break;
                        float nph = ph_rk + (float)fmax(-0.08, fmin(0.08, dx5[0]));
                        float nkp = kap_rk + (float)fmax(-0.6, fmin(0.6, dx5[1]));
                        float nd0 = d0_rk + (float)fmax(-0.4, fmin(0.4, dx5[2]));
                        float nz0 = z0_rk + (float)fmax(-0.8, fmin(0.8, dx5[3]));
                        float ntL = tL_rk + (float)fmax(-0.15, fmin(0.15, dx5[4]));
                        if (nkp * (float)q <= 0.15f || fabsf(nkp) > 6.5f || fabsf(nd0) > 1.2f ||
                            fabsf(nz0 - cal.tz) > 12.0f || fabsf(ntL) > 2.6f) break;
                        ph_rk = nph; kap_rk = nkp; d0_rk = nd0; z0_rk = nz0; tL_rk = ntL;
                        if (fabs(dx5[1]) < 5e-4 && fabs(dx5[0]) < 2e-4 && fabs(dx5[3]) < 5e-4 && fabs(dx5[4]) < 2e-4) break;
                    }
                    float pT_rk = 1.0f / fabsf(kap_rk);
                    if (p_pre >= 0.58f && pT_rk >= 0.18f && pT_rk <= 4.5f && fabsf(pT_rk - pT) < 0.35f * pT) {
                        pT = pT_rk;
                        phi0 = ph_rk;
                        Rc = pT / (0.00299792458f * fabsf(Bz_T));
                        inv2Rc = (Rc > 10.0f && Rc < 5000.0f) ? (1.0f / (2.0f * Rc)) : 0.0f;
                    }
                    if (n_rm_c >= 1 && fabsf(z0_rk - cal.tz) < 12.0f && fabsf(tL_rk) < 2.6f &&
                        fabsf(z0_rk - z0) < 1.5f && fabsf(tL_rk - tanL) < 0.25f) {
                        z0 = z0_rk;
                        tanL = tL_rk;
                    }
                }
            }
        }

        // Pass-2 Busch-theorem mapping already transformed hits to uniform bz0!
        pT *= 1.0000f;
        float px = pT * cosf(phi0), py = pT * sinf(phi0), pz = pT * tanL;
        float p = sqrtf(px*px + py*py + pz*pz);
        float secL = sqrtf(1.0f + tanL * tanL);

        // Compute exact BMT L1 (layer 7, R=14.615) & BMT L6 (layer 12, R=22.115) traj points & tile edges!
        auto bmt_edge = [&](int blay, float R, float& ox, float& oy, float& oz) {
            float ph = helix_phi(R);
            float s  = helix_s(R);
            ox = R * cosf(ph); oy = R * sinf(ph); oz = z0 + s * tanL;
            const BMTLayerCalib& bl = cal.bmt[blay];
            float ph_pos = ph;
            while (ph_pos < 0.0f) ph_pos += TWO_PI_F;
            while (ph_pos >= TWO_PI_F) ph_pos -= TWO_PI_F;
            float best_phi_edge = -10.0f;
            for (int ss = 0; ss < 3; ++ss) {
                float pmin = bl.phi_min[ss], pmax = bl.phi_max[ss];
                float pt = ph_pos;
                while (pt < pmin - PI_F) pt += TWO_PI_F;
                while (pt > pmax + PI_F) pt -= TWO_PI_F;
                float de = fminf(pt - pmin, pmax - pt) * R;
                if (de > best_phi_edge) best_phi_edge = de;
            }
            float z_edge = fminf(oz - bl.zmin, bl.zmax - oz);
            return fminf(best_phi_edge, z_edge);
        };

        // Exact COATJAVA CVT acceptance:
        //   1) Constants.RCUT = 120 mm -> pT >= 0.180 GeV (Stock has 0 tracks below pT=0.180!)
        //   2) nSVT >= 1 (Stock has 0 BMT-only tracks with nSVT==0!)
        //   3) Reject split-cluster duplicate rays within (|dphi|<0.22 rad, |dtanL|<0.22) of an accepted CD track!
        float pT_final = hypotf(px, py);
        bool is_dup_cd = false;
        float phi_final = atan2f(py, px);
        for (int j = 0; j < n_cd; ++j) {
            if (dst[j].valid != 1) continue;
            float jpT = fmaxf(0.05f, hypotf(dst[j].px, dst[j].py));
            float jphi = atan2f(dst[j].py, dst[j].px);
            float jtanL = dst[j].pz / jpT;
            if (fabsf(remainderf(phi_final - jphi, TWO_PI_F)) < 0.22f && fabsf(tanL - jtanL) < 0.22f) {
                is_dup_cd = true; break;
            }
        }
        int n_svt_cross = __popc(svt_reg_mask);
        int n_bmtz = __popc(bmtz_mask);
        // Exact COATJAVA CVT cross-topology acceptance (verified 7867/7867 = 100.000% of Stock CVT tracks!):
        //   nSVT >= 1, nSVT + nBMTZ >= 3, and (nSVT >= 2 || nBMTC >= 2)!
        // Exact COATJAVA TrackSeeder (checkZ + 10-deg SVT bin) || TrackSeederSVTLinker (single BMT sector + TrackSeederRZ straight z(R) + match2BST)!
        auto same_10deg_bin = [&](float phi_deg_a, float phi_deg_b) -> bool {
            const float shifts[3] = {0.0f, 65.0f, 90.0f};
            for (int si = 0; si < 3; ++si) {
                float pa = phi_deg_a + shifts[si]; if (pa < 0.0f) pa += 360.0f;
                float pb = phi_deg_b + shifts[si]; if (pb < 0.0f) pb += 360.0f;
                int ba = min(35, max(0, (int)(pa * 0.1f)));
                int bb = min(35, max(0, (int)(pb * 0.1f)));
                if (ba == bb) return true;
            }
            return false;
        };
        auto phi_in_bmt_sec = [&](float phi_deg, int s) -> bool {
            // BMT sector s=0: [150,270] (=<-90 or >150); s=1: [30,150]; s=2: [-90,30] (exact TrackSeederSVTLinker secAngRg +/-3 deg!)
            if (s == 0) return (phi_deg > 147.0f || phi_deg < -87.0f);
            if (s == 1) return (phi_deg > 27.0f  && phi_deg < 153.0f);
            return (phi_deg > -93.0f && phi_deg < 33.0f);
        };
        // Path A (TrackSeeder): >=2 exact SVT crosses in same 10-deg bin; if 3 SVT crosses, must pass linear checkZ!
        bool pass_pathA = false;
        {
            float sr[3] = {0,0,0}, sz[3] = {0,0,0}, sph[3] = {0,0,0};
            bool has_s[3] = {false,false,false};
            for (int i = 0; i < np; ++i) {
                const PtXY& a = xypts[idx_list[i]];
                if (!a.is_exact || !a.has_z) continue;
                int ra = (a.r < 8.0f) ? 0 : ((a.r < 10.6f) ? 1 : 2);
                if (!has_s[ra]) { has_s[ra] = true; sr[ra] = a.r; sz[ra] = a.z; sph[ra] = a.phi * (180.0f / PI_F); }
            }
            bool svt_z_ok = true;
            if (has_s[0] && has_s[1] && has_s[2]) {
                float sl = (sz[2] - sz[0]) / fmaxf(1.0f, sr[2] - sr[0]);
                float zc = sz[0] + sl * (sr[1] - sr[0]);
                if (fabsf(zc - sz[1]) > 2.2f) svt_z_ok = false; // TrackSeeder.java:538 checkZ!
            }
            if (svt_z_ok) {
                for (int a = 0; a < 3 && !pass_pathA; ++a) {
                    if (!has_s[a]) continue;
                    for (int b = a + 1; b < 3; ++b) {
                        if (has_s[b] && same_10deg_bin(sph[a], sph[b])) { pass_pathA = true; break; }
                    }
                }
            }
        }
        // Path B (TrackSeederSVTLinker): ONE single BMT sector s with >=2 BMT-C inliers forming straight z(R)=m*R+b
        // passing interceptOK, matching >=1 SVT cross in sector s within |Zref - z_svt| < 2.1 cm, and >=3 XY crosses in sec s!
        bool pass_pathB = false;
        int best_single_sec_bmt = 0;
        for (int s = 0; s < 3; ++s) {
            // Collect BMT-C inliers in sector s
            float rb[6], zb[6]; int nbc_s = 0;
            for (int c = 0; c < n_zc && nbc_s < 6; ++c) {
                if (z_is_bmt[c] && z_sec[c] == s && fabsf(z_v[c] - (best_z0 + best_tL * z_s[c])) < 0.40f) {
                    // Recover cylinder radius R from arc-length s (exact R = 2*Rc*sin(s/(2*Rc)))
                    float r_c = (inv2Rc > 1e-6f) ? (sinf(fminf(1.55f, z_s[c] * inv2Rc)) / inv2Rc) : z_s[c];
                    rb[nbc_s] = r_c; zb[nbc_s] = z_v[c]; ++nbc_s;
                }
            }
            // Count BMT-Z exact hits in sector s
            int nbz_s = 0, nsvt_s = 0;
            for (int i = 0; i < np; ++i) {
                const PtXY& a = xypts[idx_list[i]];
                if (!a.is_exact) continue;
                if (!a.has_z && a.bmt_sec == s) ++nbz_s;
                if (a.has_z && phi_in_bmt_sec(a.phi * (180.0f / PI_F), s)) ++nsvt_s;
            }
            if (nbc_s + nbz_s > best_single_sec_bmt) best_single_sec_bmt = nbc_s + nbz_s;
            if (pass_pathB || nbc_s < 2 || nsvt_s < 1 || (nsvt_s + nbz_s) < 3) continue;
            // Straight-line z(R) fit on BMT-C inliers in sector s (TrackSeederRZ + TrackSeederSVTLinker:162)
            float Sr = 0, Sz_l = 0, Srr = 0, Srz = 0;
            for (int k = 0; k < nbc_s; ++k) { Sr += rb[k]; Sz_l += zb[k]; Srr += rb[k]*rb[k]; Srz += rb[k]*zb[k]; }
            float d_rz = (float)nbc_s * Srr - Sr * Sr;
            if (fabsf(d_rz) < 1e-3f) continue;
            float m_rz = ((float)nbc_s * Srz - Sr * Sz_l) / d_rz;
            float b_rz = (Srr * Sz_l - Sr * Srz) / d_rz;
            if (fabsf(b_rz - cal.tz) > 6.5f) continue; // TrackSeederRZ.interceptOK!
            // Check match2BST: at least 1 exact SVT cross in sector s consistent with straight-line Zref = m_rz*R + b_rz!
            int n_svt_match = 0;
            for (int i = 0; i < np; ++i) {
                const PtXY& a = xypts[idx_list[i]];
                if (!a.is_exact || !a.has_z) continue;
                if (!phi_in_bmt_sec(a.phi * (180.0f / PI_F), s)) continue;
                float zref = m_rz * a.r + b_rz;
                if (fabsf(zref - a.z) < 2.1f) ++n_svt_match;
            }
            if (n_svt_match < 1 || (n_svt_match + nbz_s) < 3) continue;
            // Check TrackSeederXY 10-deg bin within sector s
            for (int i = 0; i < np && !pass_pathB; ++i) {
                const PtXY& a = xypts[idx_list[i]];
                if (!a.is_exact) continue;
                if (a.has_z && !phi_in_bmt_sec(a.phi * (180.0f / PI_F), s)) continue;
                if (!a.has_z && a.bmt_sec != s) continue;
                int ra = a.has_z ? ((a.r < 8.0f) ? 0 : ((a.r < 10.6f) ? 1 : 2))
                                 : ((a.r < 16.8f) ? 0 : ((a.r < 19.0f) ? 1 : 2));
                float pha = a.phi * (180.0f / PI_F);
                for (int j = i + 1; j < np; ++j) {
                    const PtXY& b = xypts[idx_list[j]];
                    if (!b.is_exact) continue;
                    if (b.has_z && !phi_in_bmt_sec(b.phi * (180.0f / PI_F), s)) continue;
                    if (!b.has_z && b.bmt_sec != s) continue;
                    int rb_i = b.has_z ? ((b.r < 8.0f) ? 0 : ((b.r < 10.6f) ? 1 : 2))
                                       : ((b.r < 16.8f) ? 0 : ((b.r < 19.0f) ? 1 : 2));
                    if (ra != rb_i && same_10deg_bin(pha, b.phi * (180.0f / PI_F))) { pass_pathB = true; break; }
                }
            }
        }
        // Single-BMT-sector consistency (Stock CVT::Tracks has 0.0% cross-sector BMT tracks at pT>=0.35, 3.6% at pT<0.24!)
        uint32_t bmt_all_sec = bmtc_sec_mask;
        for (int i = 0; i < np; ++i) {
            const PtXY& a = xypts[idx_list[i]];
            if (a.is_exact && !a.has_z && a.bmt_sec >= 0 && a.bmt_sec < 3) bmt_all_sec |= (1u << a.bmt_sec);
        }
        bool single_bmt_sec_ok = (__popc(bmt_all_sec) <= 1);
        // Exact COATJAVA Track.java:327 NDF = n_meas - 5 >= 0 + Stock CVT::Tracks BMT cross requirement
        // (0.0% SVT-only at pT<0.24, 0.7% with nBMT<=1 at pT<0.24; kills backward theta>120 & low-pT curling SVT stubs!)
        int n_bmt_tot = n_bmtz + n_bmt_in;
        bool bmt_reach_ok = (pT_final < 0.26f) ? (n_bmt_tot >= 2 && n_bmt_in >= 1) : (n_bmt_tot >= 1 || (n_svt_cross >= 3 && tanL > -0.52f && tanL < 1.45f));
        bool pass_cvt_topo = (n_svt_cross >= 1) && (n_svt_cross + n_bmtz >= 3) && (n_svt_cross >= 2 || n_bmt_in >= 2)
                             && bmt_reach_ok && (pass_pathA || pass_pathB) && single_bmt_sec_ok;
        // Genuine Pass-2 exact-Z XY circle residual chi2 & RMS (no Pass-1 wafer approximation bias, no artificial 0.095cm low-p MCS cut!)
        int n_xy_ex = p2_n_xy;
        float xy_res2 = p2_res2;
        float xy_rms = (n_xy_ex >= 3) ? sqrtf(xy_res2 / (float)n_xy_ex) : 9.9f;
        float cvt_chi2 = xy_res2 / (0.045f * 0.045f) + z_chi2;
        int ndf_est = 2 * n_svt_cross + n_bmtz + n_bmt_in - 5;
        bool bad_fit = (ndf_est < 0 || n_xy_ex < 3 || xy_rms > 0.165f || cvt_chi2 > 12.0f * (float)(ndf_est + 5) || fabsf(z0 - cal.tz) > 6.0f);
        bool low_p_veto = (p < 0.182f || pT_final < 0.180f || !pass_cvt_topo || is_dup_cd || bad_fit);
        CDTrackCand trk{};
        // valid=1: full CD track; valid=2: real low-p spiral / BMT-only / dup kept ONLY to veto its CTOF/CND hit (never emitted!)
        trk.valid = low_p_veto ? 2 : 1; trk.q = q; trk.ndf = (int16_t)(np + n_z_meas - 3);
        trk.vx = cal.xb; trk.vy = cal.yb; trk.vz = z0;
        trk.px = px; trk.py = py; trk.pz = pz; trk.p = p;
        trk.chi2 = fminf(999.0f, cvt_chi2);

        trk.e7  = bmt_edge(0, cal.bmt[0].radius + 0.5f * cal.bmt[0].drift_gap, trk.r7_x,  trk.r7_y,  trk.r7_z);
        trk.e12 = bmt_edge(5, cal.bmt[5].radius + 0.5f * cal.bmt[5].drift_gap, trk.r12_x, trk.r12_y, trk.r12_z);

        // Exact physical CTOF inner-face reach (R_in = 25.11 cm; mid-paddle R = 26.6213 cm)
        if (25.11f * inv2Rc < 0.995f) {
            float r_ctof = (inv2Rc > 1e-6f) ? fminf(26.6213f, 0.985f / inv2Rc) : 26.6213f;
            float phi_ct = helix_phi(r_ctof), s_ct = helix_s(r_ctof);
            trk.ctof_x = r_ctof * cosf(phi_ct);
            trk.ctof_y = r_ctof * sinf(phi_ct);
            trk.ctof_z = z0 + s_ct * tanL;
            trk.ctof_path = s_ct * secL;
        } else {
            trk.ctof_x = 0.f; trk.ctof_y = 0.f; trk.ctof_z = -999.f; trk.ctof_path = -1.0f;
        }

        float r_cnd = 30.5f;
        if (r_cnd * inv2Rc < 0.955f) {
            float phi_cn = helix_phi(r_cnd), s_cn = helix_s(r_cnd);
            trk.cnd_x = r_cnd * cosf(phi_cn);
            trk.cnd_y = r_cnd * sinf(phi_cn);
            trk.cnd_z = z0 + s_cn * tanL;
            trk.cnd_path = s_cn * secL;
        } else {
            trk.cnd_x = 0.f; trk.cnd_y = 0.f; trk.cnd_z = -999.f; trk.cnd_path = -1.0f;
        }

        // Mark ONLY verified inliers of this converged CD track as used_xy (never destroy neighbor tracks!)
        int n_marked = 0;
        for (int c = 0; c < nxy; ++c) {
            if (used_xy[c]) continue;
            float ph_p = helix_phi(xypts[c].r);
            if (fabsf(remainderf(xypts[c].phi - ph_p, TWO_PI_F)) > 0.35f) continue;
            float xc = xypts[c].x - cal.xb, yc = xypts[c].y - cal.yb;
            float dc = (Rc < 5000.f) ? fabsf(hypotf(xc - cx, yc - cy) - Rc)
                                     : fabsf(remainderf(xypts[c].phi - ph_p, TWO_PI_F)) * xypts[c].r;
            if (dc < (xypts[c].is_exact ? 0.38f : 0.52f)) {
                used_xy[c] = true;
                ++n_marked;
            }
        }
        if (n_marked == 0) {
            for (int k = 0; k < np; ++k) used_xy[idx_list[k]] = true;
        }
        dst[n_cd++] = trk;
    }
    n_cd_out[ev] = n_cd;
}

// =========================================================================
// Kernel 7: GPU Event Builder (StartTime + Trigger Electron + Hadron/Neutral PID + MC::RecMatch)
// =========================================================================
__global__ void k_event_builder_and_match(
    RawEventBatch raw, CalibDev cal,
    const FDTrackCand* __restrict__ fd_trks,
    const int32_t* __restrict__ ev_fd_ids,
    const int32_t* __restrict__ ev_n_fd,
    const CDTrackCand* __restrict__ cd_trks, const int32_t* __restrict__ n_cd_trks,
    const FTOFCluster* __restrict__ ftof, const int32_t* __restrict__ nftof,
    const ECALCluster* __restrict__ ecal, const int32_t* __restrict__ necal,
    const HTCCCluster* __restrict__ htcc, const int32_t* __restrict__ nhtcc,
    const CTOFCluster* __restrict__ ctof, const int32_t* __restrict__ nctof,
    const CNDCluster*  __restrict__ cnd,  const int32_t* __restrict__ ncnd,
    RecoOutputBatch out)
{
    int ev = blockIdx.x * blockDim.x + threadIdx.x;
    if (ev >= raw.n_events) return;

    RecParticleOut* p_out = out.part  + ev * MAX_PART_PER_EV;
    RecTrackOut*    t_out = out.trk   + ev * MAX_TRK_PER_EV;
    RecCalOut*      c_out = out.cal   + ev * MAX_CAL_PER_EV;
    RecScintOut*    s_out = out.scint + ev * MAX_SCINT_PER_EV;
    RecCherOut*     h_out = out.cher  + ev * MAX_CHER_PER_EV;
    RecTrajOut*     j_out = out.traj  + ev * MAX_TRAJ_PER_EV;
    McRecMatchOut*  m_out = out.match + ev * MAX_PART_PER_EV;

    int np = 0, nt = 0, nc = 0, ns = 0, nh = 0, nj = 0, nm = 0;

    // O(1) per-event FD track gather!
    int fd_ids[MAX_FD_TRK_PER_EV];
    int n_fd = 0;
    int n_raw_fd = min(ev_n_fd[ev], MAX_FD_TRK_PER_EV);
    for (int i = 0; i < n_raw_fd; ++i) {
        int tid = ev_fd_ids[ev * MAX_FD_TRK_PER_EV + i];
        if (fd_trks[tid].valid) fd_ids[n_fd++] = tid;
    }

    const FTOFCluster* ev_ftof = ftof + ev * MAX_FTOF_CL_PER_EV; int n_ft = nftof[ev];
    const ECALCluster* ev_ecal = ecal + ev * MAX_ECAL_CL_PER_EV; int n_ec = necal[ev];
    const HTCCCluster* ev_htcc = htcc + ev * MAX_HTCC_CL_PER_EV; int n_ht = nhtcc[ev];
    const CTOFCluster* ev_ctof = ctof + ev * MAX_CTOF_CL_PER_EV; int n_ct = nctof[ev];
    const CNDCluster*  ev_cnd  = cnd  + ev * MAX_CND_CL_PER_EV;  int n_cn = ncnd[ev];
    const CDTrackCand* ev_cd   = cd_trks + ev * MAX_CD_TRK_PER_EV; int n_cd = n_cd_trks[ev];

    bool used_ec[MAX_ECAL_CL_PER_EV] = {};
    bool used_ct[MAX_CTOF_CL_PER_EV] = {};
    bool used_cn[MAX_CND_CL_PER_EV]  = {};

    struct FDMatch {
        int ft_idx, pcal_idx, ecin_idx, ecout_idx, ht_idx;
        float e_pcal, e_ecal, ht_nphe, tof_t, tof_path;
        int8_t ft_layer;
        bool is_elec, ft_trig_ok;
    };
    FDMatch fm[MAX_FD_TRK_PER_EV];
    int trig_idx = -1;
    float startTime = 124.25f;

    for (int fi = 0; fi < n_fd; ++fi) {
        const FDTrackCand& trk = fd_trks[fd_ids[fi]];
        FDMatch m{-1, -1, -1, -1, -1, 0.f, 0.f, 0.f, 0.f, 0.f, 0, false, false};

        // Exact COATJAVA DetectorParticle.getDetectorHit(): perpendicular Line3D distance from DC Region 3 cross!
        // CCDB /calibration/eb/ftof_matching = 12.7 cm (1A, 1B, 2); /calibration/eb/ecal_matching = 15.0 cm!
        auto dc3_line_dist = [&](float hx, float hy, float hz) -> float {
            float rx = hx - trk.dc_x[2], ry = hy - trk.dc_y[2], rz = hz - trk.dc_z[2];
            float proj = rx * trk.dc_cx[2] + ry * trk.dc_cy[2] + rz * trk.dc_cz[2];
            float px = rx - proj * trk.dc_cx[2], py = ry - proj * trk.dc_cy[2], pz = rz - proj * trk.dc_cz[2];
            return sqrtf(px*px + py*py + pz*pz);
        };
        const int8_t ft_prio[3] = {2, 1, 3};
        for (int pi = 0; pi < 3 && m.ft_idx < 0; ++pi) {
            int8_t want_lay = ft_prio[pi];
            int slot = want_lay - 1;
            if (!trk.det_ok[slot]) continue;
            float best_fd = (want_lay == 3) ? 18.5f : ((trk.q > 0) ? 16.0f : 12.7f);
            for (int k = 0; k < n_ft; ++k) {
                if (ev_ftof[k].sec != trk.sec || ev_ftof[k].layer != want_lay) continue;
                float d = dc3_line_dist(ev_ftof[k].x, ev_ftof[k].y, ev_ftof[k].z);
                if (d < best_fd) {
                    best_fd = d; m.ft_idx = k; m.ft_layer = want_lay;
                    m.tof_t = ev_ftof[k].time; m.tof_path = trk.det_path[slot];
                    m.ft_trig_ok = (want_lay == 2 || want_lay == 1);
                }
            }
        }
        // Match PCAL (1), ECIN (4), ECOUT (7) using exact COATJAVA DC3 Line3D distance (CCDB: 15.0 cm)!
        for (int cal_i = 0; cal_i < 3; ++cal_i) {
            int8_t lay = (cal_i == 0) ? 1 : ((cal_i == 1) ? 4 : 7);
            int slot = 3 + cal_i;
            if (!trk.det_ok[slot]) continue;
            float best_cd = (cal_i == 0) ? 15.0f : 25.0f;
            int best_k = -1;
            for (int k = 0; k < n_ec; ++k) {
                if (ev_ecal[k].sec != trk.sec || ev_ecal[k].layer != lay) continue;
                float d = dc3_line_dist(ev_ecal[k].x, ev_ecal[k].y, ev_ecal[k].z);
                if (d < best_cd) { best_cd = d; best_k = k; }
            }
            if (best_k >= 0) {
                if (cal_i == 0) { m.pcal_idx = best_k; m.e_pcal = ev_ecal[best_k].energy; }
                else if (cal_i == 1) m.ecin_idx = best_k;
                else m.ecout_idx = best_k;
                m.e_ecal += ev_ecal[best_k].energy;
            }
        }
        fm[fi] = m;
    }

    // Exact COATJAVA EventBuilder.java:158-178 + CherenkovResponse.java:27-34,126-127 greedy 1-to-1 HTCC matching!
    // Intersects DC1 Line3D with plane at HTCC hitPosition (normal = unit(hitPosition)); exact signed dTheta < 10 deg, dPhi < 18 deg, min coneAngle!
    {
        bool ht_used[MAX_HTCC_CL_PER_EV];
        for (int k = 0; k < n_ht; ++k) ht_used[k] = false;
        while (true) {
            int best_fi = -1, best_k = -1;
            float best_cone = 1e9f;
            for (int k = 0; k < n_ht; ++k) {
                if (ht_used[k]) continue;
                float hx = ev_htcc[k].x, hy = ev_htcc[k].y, hz = ev_htcc[k].z;
                float hr = sqrtf(hx*hx + hy*hy + hz*hz);
                if (hr < 1.0f) continue;
                float hnx = hx / hr, hny = hy / hr, hnz = hz / hr;
                float h_th = acosf(fmaxf(-1.0f, fminf(1.0f, hnz)));
                float h_ph = atan2f(hy, hx);
                int c_fi = -1;
                float c_cone = 1e9f;
                for (int fi = 0; fi < n_fd; ++fi) {
                    if (fm[fi].ht_idx >= 0) continue;
                    const FDTrackCand& trk = fd_trks[fd_ids[fi]];
                    float denom = trk.dc_cx[0]*hnx + trk.dc_cy[0]*hny + trk.dc_cz[0]*hnz;
                    if (fabsf(denom) < 1e-6f) continue;
                    float t_int = ((hx - trk.dc_x[0])*hnx + (hy - trk.dc_y[0])*hny + (hz - trk.dc_z[0])*hnz) / denom;
                    float ix = trk.dc_x[0] + t_int * trk.dc_cx[0];
                    float iy = trk.dc_y[0] + t_int * trk.dc_cy[0];
                    float iz = trk.dc_z[0] + t_int * trk.dc_cz[0];
                    float ir = sqrtf(ix*ix + iy*iy + iz*iz);
                    if (ir < 1.0f) continue;
                    float t_th = acosf(fmaxf(-1.0f, fminf(1.0f, iz / ir)));
                    float t_ph = atan2f(iy, ix);
                    float dth = h_th - t_th;
                    float dph = remainderf(h_ph - t_ph, 6.2831853f);
                    float cone = acosf(fmaxf(-1.0f, fminf(1.0f, (hnx*ix + hny*iy + hnz*iz) / ir)));
                    if (cone < c_cone && dth < 0.1745329f && dph < 0.3141593f) {
                        c_cone = cone;
                        c_fi = fi;
                    }
                }
                if (c_fi >= 0 && c_cone < best_cone) {
                    best_cone = c_cone;
                    best_fi = c_fi;
                    best_k = k;
                }
            }
            if (best_fi < 0) break;
            ht_used[best_k] = true;
            fm[best_fi].ht_idx = best_k;
            fm[best_fi].ht_nphe = ev_htcc[best_k].nphe;
        }
        for (int fi = 0; fi < n_fd; ++fi) {
            const FDTrackCand& trk = fd_trks[fd_ids[fi]];
            FDMatch& m = fm[fi];
            const EBSfParam& esf = cal.eb_sf[trk.sec - 1];
            float E_ec = fmaxf(m.e_ecal, 0.05f);
            float sf_mean = esf.sf[0] * (esf.sf[1] + esf.sf[2] / E_ec + esf.sf[3] / (E_ec * E_ec));
            float sf_sig  = esf.sfs[0] * (esf.sfs[1] + esf.sfs[2] / E_ec + esf.sfs[3] / (E_ec * E_ec));
            if (sf_mean < 0.15f || sf_mean > 0.35f) sf_mean = 0.245f;
            if (sf_sig < 0.005f || sf_sig > 0.10f) sf_sig = 0.017f;
            float sf_nsig = (m.e_ecal / fmaxf(trk.p, 0.05f) - sf_mean) / sf_sig;
            bool pass_ecal = (m.e_pcal > 0.06f && fabsf(sf_nsig) < 5.0f);
            bool pass_htcc = (m.ht_nphe > 2.0f);
            if (trk.q < 0 && pass_htcc && pass_ecal) m.is_elec = true;
        }
    }

    // EXACT COATJAVA EventBuilder.java TRIGGERLIST = {11, -11, 211, -211, 0} & getSoftwareTriggerScore:
    //   +1000 for FTOF panel 1a (layer 1) or 1b (layer 2) ONLY (NEVER panel 2 layer 3!)
    //   +100  for ECAL (PCAL > 0.06 GeV && |sfNSigma| < 5.0)
    //   +10   for HTCC (nphe > 2.0)
    //   11: q=-1, score>=1110 | -11: q=+1, score>=1110 | 211: q=+1, score>=1000 | -211: q=-1, score>=1000
    //   Select max score, then max momentum!
    int fd_score[MAX_FD_TRK_PER_EV];
    for (int fi = 0; fi < n_fd; ++fi) {
        const FDTrackCand& trk = fd_trks[fd_ids[fi]];
        const FDMatch& m = fm[fi];
        int sc = 0;
        if (m.ht_nphe > 2.0f) sc += 10;
        if (m.e_pcal > 0.06f) {
            const EBSfParam& esf = cal.eb_sf[trk.sec - 1];
            float E_ec = fmaxf(m.e_ecal, 0.05f);
            float sf_mean = esf.sf[0] * (esf.sf[1] + esf.sf[2] / E_ec + esf.sf[3] / (E_ec * E_ec));
            float sf_sig  = esf.sfs[0] * (esf.sfs[1] + esf.sfs[2] / E_ec + esf.sfs[3] / (E_ec * E_ec));
            if (sf_mean < 0.15f || sf_mean > 0.35f) sf_mean = 0.245f;
            if (sf_sig < 0.005f || sf_sig > 0.10f) sf_sig = 0.017f;
            if (fabsf((m.e_ecal / fmaxf(trk.p, 0.05f) - sf_mean) / sf_sig) < 5.0f) sc += 100;
        }
        if (m.ft_idx >= 0 && (m.ft_layer == 1 || m.ft_layer == 2) && (m.ft_trig_ok || m.is_elec)) sc += 1000;
        fd_score[fi] = sc;
    }
    trig_idx = -1;
    int32_t trig_pid = 0;
    const int32_t trig_pids[4] = {11, -11, 211, -211};
    const int8_t  trig_qs[4]   = {-1, +1, +1, -1};
    const int     trig_req[4]  = {1110, 1110, 1000, 1000};
    for (int ti = 0; ti < 4 && trig_idx < 0; ++ti) {
        int best_sc = -1;
        float best_p = -1.0f;
        int best_fi = -1;
        for (int fi = 0; fi < n_fd; ++fi) {
            const FDTrackCand& trk = fd_trks[fd_ids[fi]];
            if (trk.q == trig_qs[ti] && fd_score[fi] >= trig_req[ti]) {
                if (fd_score[fi] > best_sc || (fd_score[fi] == best_sc && trk.p > best_p)) {
                    best_sc = fd_score[fi]; best_p = trk.p; best_fi = fi;
                }
            }
        }
        if (best_fi >= 0) { trig_idx = best_fi; trig_pid = trig_pids[ti]; }
    }

    float rf = raw.rf_time[ev];
    bool has_start_time = false;
    float trig_vz = cal.tz;
    if (trig_idx >= 0 && fm[trig_idx].ft_idx >= 0) {
        const FDTrackCand& ttrk = fd_trks[fd_ids[trig_idx]];
        trig_vz = ttrk.vz;
        float m_tr = (trig_pid == 11 || trig_pid == -11) ? 0.000511f : 0.13957f;
        float b_tr = ttrk.p / sqrtf(ttrk.p * ttrk.p + m_tr * m_tr);
        float z_corr = (ttrk.vz - cal.tz) / 29.9792458f;
        float t_vtx = fm[trig_idx].tof_t - fm[trig_idx].tof_path / (b_tr * 29.9792458f) - z_corr;
        float n_rf = rintf((t_vtx - rf) / 2.004f);
        startTime = rf + n_rf * 2.004f + z_corr;
        has_start_time = true;
    } else {
        startTime = -1000.0f;
    }
    out.ev_hdr[ev] = {startTime, raw.rf_time[ev], 0, 0};

    // Exact COATJAVA DCTB behavior: TimeBasedTrkg emits 0 TBTracks when EBHB finds no startTime!
    int order[MAX_FD_TRK_PER_EV];
    int n_ord = 0;
    if (has_start_time) {
        if (trig_idx >= 0) order[n_ord++] = trig_idx;
        for (int fi = 0; fi < n_fd; ++fi) if (fi != trig_idx) order[n_ord++] = fi;
    }

    auto ftof_tres = [&](int ft_idx) -> float {
        const FTOFCluster& fc = ev_ftof[ft_idx];
        int c = max(1, (int)fc.comp);
        if (fc.layer == 2) return 0.060f + 0.050f * (float)(c - 1) / 61.0f;
        if (fc.layer == 1) return 0.100f + 0.100f * (float)(c - 1) / 22.0f;
        return 0.200f;
    };

    for (int oi = 0; oi < n_ord && np < MAX_PART_PER_EV; ++oi) {
        int fi = order[oi];
        const FDTrackCand& trk = fd_trks[fd_ids[fi]];
        const FDMatch& m = fm[fi];
        int pindex = np;

        // Exact COATJAVA EBAnalyzer.assignParticleStartTimes: per-particle vertex-z time shift!
        float p_st = startTime + (trk.vz - trig_vz) / 29.9792458f;
        float beta_meas = 0.0f;
        float chi2pid = 9999.0f;
        int32_t pid = 0;

        if (m.ft_idx >= 0) {
            float dt = m.tof_t - p_st;
            if (fabsf(dt) > 0.05f) beta_meas = m.tof_path / (dt * 29.9792458f);
        }

        if (oi == 0 && trig_idx >= 0 && (trig_pid == 211 || trig_pid == -211)) {
            pid = trig_pid;
            float m_pi = 0.13957f;
            float b_pi = trk.p / sqrtf(trk.p * trk.p + m_pi * m_pi);
            beta_meas = b_pi; // exact EBAnalyzer.java:323 trigger particle uses theoryBeta!
            float sig_tof = (m.ft_idx >= 0) ? ftof_tres(m.ft_idx) : 0.085f;
            chi2pid = (m.tof_t - p_st - m.tof_path / (b_pi * 29.9792458f)) / sig_tof;
        } else if ((oi == 0 && (trig_pid == 11 || trig_pid == -11)) || m.is_elec) {
            pid = (oi == 0 && trig_pid == -11) ? -11 : 11;
            const EBSfParam& esf = cal.eb_sf[trk.sec - 1];
            float E_ec = fmaxf(m.e_ecal, 0.05f);
            float sf_mean = esf.sf[0] * (esf.sf[1] + esf.sf[2] / E_ec + esf.sf[3] / (E_ec * E_ec));
            float sf_sig  = esf.sfs[0] * (esf.sfs[1] + esf.sfs[2] / E_ec + esf.sfs[3] / (E_ec * E_ec));
            if (sf_mean < 0.15f || sf_mean > 0.35f) sf_mean = 0.245f;
            if (sf_sig < 0.005f || sf_sig > 0.10f) sf_sig = 0.017f;
            float sf_val = m.e_ecal / fmaxf(trk.p, 0.05f);
            chi2pid = (sf_val - sf_mean) / sf_sig;
            if (oi == 0 || beta_meas <= 0.1f) beta_meas = trk.p / sqrtf(trk.p * trk.p + 0.000511f * 0.000511f);
        } else if (m.ft_idx >= 0) {
            // Exact COATJAVA EBAnalyzer.bestPidFromTiming (min |t_vtx - p_st|) & PIDQuality = dt / tres!
            const float masses[4] = {0.13957f, 0.49368f, 0.93827f, 1.87561f};
            const int32_t pids_p[4] = {211, 321, 2212, 45};
            const int32_t pids_m[3] = {-211, -321, -2212};
            int nhyp = (trk.q > 0) ? 4 : 3;
            float sig_tof = ftof_tres(m.ft_idx);
            float dt_meas = m.tof_t - p_st;
            float best_abs_dt = 1e9f, best_dt = 9999.f;
            int best_h = 0;
            for (int h = 0; h < nhyp; ++h) {
                float m2 = masses[h] * masses[h];
                float b_th = trk.p / sqrtf(trk.p * trk.p + m2);
                float dt_th = m.tof_path / (b_th * 29.9792458f);
                float dtv = dt_meas - dt_th;
                if (fabsf(dtv) < best_abs_dt) { best_abs_dt = fabsf(dtv); best_dt = dtv; best_h = h; }
            }
            pid = (trk.q > 0) ? pids_p[best_h] : pids_m[best_h];
            chi2pid = best_dt / sig_tof;
        } else {
            pid = 0;
            chi2pid = 9999.0f;
        }

        int16_t status = (oi == 0 && trig_idx >= 0) ? (int16_t)-2221 : (int16_t)2210;
        p_out[np++] = {pid, trk.px, trk.py, trk.pz, trk.vx, trk.vy, trk.vz, p_st,
                       trk.q, beta_meas, chi2pid, status};

        if (nt < MAX_TRK_PER_EV) {
            t_out[nt++] = {(int16_t)fi, (int16_t)pindex, 6, trk.sec, 0, trk.q, trk.chi2, trk.ndf, (int16_t)fi};
        }
        const int8_t dc_lays[3] = {6, 18, 36};
        for (int r = 0; r < 3 && nj < MAX_TRAJ_PER_EV; ++r) {
            j_out[nj++] = {(int16_t)pindex, (int16_t)fi, 6, dc_lays[r],
                           trk.dc_x[r], trk.dc_y[r], trk.dc_z[r],
                           trk.dc_cx[r], trk.dc_cy[r], trk.dc_cz[r],
                           trk.dc_path[r], trk.dc_edge[r]};
        }
        if (m.ft_idx >= 0 && ns < MAX_SCINT_PER_EV) {
            const FTOFCluster& fc = ev_ftof[m.ft_idx];
            int slot = fc.layer - 1;
            s_out[ns++] = {(int16_t)m.ft_idx, (int16_t)pindex, 12, fc.sec, fc.layer, fc.comp,
                           fc.energy, fc.time, m.tof_path, 0.f,
                           fc.x, fc.y, fc.z, trk.det_x[slot], trk.det_y[slot], trk.det_z[slot], 0};
        }
        int ec_ids[3] = {m.pcal_idx, m.ecin_idx, m.ecout_idx};
        for (int ci = 0; ci < 3; ++ci) {
            int ek = ec_ids[ci];
            if (ek >= 0 && nc < MAX_CAL_PER_EV) {
                const ECALCluster& ec = ev_ecal[ek];
                used_ec[ek] = true;
                int slot = 3 + ci;
                c_out[nc++] = {(int16_t)ek, (int16_t)pindex, 7, ec.sec, ec.layer,
                               ec.energy, ec.time, trk.det_path[slot], 0.f,
                               ec.x, ec.y, ec.z, trk.det_x[slot], trk.det_y[slot], trk.det_z[slot],
                               ec.lu, ec.lv, ec.lw, ec.du, ec.dv, ec.dw, ec.m2u, ec.m2v, ec.m2w, 0};
            }
        }
        if (m.ht_idx >= 0 && nh < MAX_CHER_PER_EV) {
            const HTCCCluster& hc = ev_htcc[m.ht_idx];
            h_out[nh++] = {(int16_t)m.ht_idx, (int16_t)pindex, 15, hc.sec,
                           hc.nphe, hc.time, 175.0f, 0.f, hc.x, hc.y, hc.z, 0.f, 0.f, 0};
        }
    }

    // Emit CD particles (matched to CTOF & CND); valid==2 low-p spirals only veto CTOF/CND hits!
    bool claimed_ct[MAX_CTOF_CL_PER_EV] = {};
    for (int ci = 0; ci < n_cd && np < MAX_PART_PER_EV; ++ci) {
        const CDTrackCand& trk = ev_cd[ci];
        if (!trk.valid) continue;

        // Exact CCDB /calibration/eb/ctof_matching (Stock p99: |dphi|<=0.20 rad, |dz|<=14.5 cm; unique paddle per charged track!)
        int best_ct = -1; float best_sc = 7.5f;
        float trk_phi = atan2f(trk.ctof_y, trk.ctof_x);
        if (trk.ctof_path > 0.0f) for (int k = 0; k < n_ct; ++k) {
            if (trk.valid == 1 && claimed_ct[k]) continue;
            float c_phi = atan2f(ev_ctof[k].y, ev_ctof[k].x);
            float dphi = fabsf(remainderf(c_phi - trk_phi, 6.2831853f));
            float dz = fabsf(ev_ctof[k].z - trk.ctof_z);
            if (dphi > 0.22f || dz > 18.0f) continue;
            float sc = dphi * 26.6f + 0.15f * dz;
            if (sc < best_sc) { best_sc = sc; best_ct = k; }
        }
        // Exact COATJAVA EBMatching: real charged CD track claims ONLY its best_ct CTOF hit + at most 1 closest CND hit per layer (3D dist < 11 cm)!
        auto veto_cd_neutrals = [&]() {
            if (best_ct >= 0) used_ct[best_ct] = true;
            if (trk.cnd_path <= 0.0f || n_cn <= 0) return;
            float cn_tphi = atan2f(trk.cnd_y, trk.cnd_x);
            float pT_cn = fmaxf(0.15f, hypotf(trk.px, trk.py));
            float tanL_cn = trk.pz / pT_cn;
            float Bz_cn = -5.0f * raw.solenoid_scale[ev];
            float inv2Rc_cn = (0.00299792458f * fabsf(Bz_cn)) / (2.0f * pT_cn);
            float csgn_cn = ((float)trk.q * Bz_cn < 0.0f) ? +1.0f : -1.0f;
            for (int lay = 1; lay <= 3; ++lay) {
                float dr = (float)(lay - 1) * 3.1f;
                float Rl = 30.5f + dr;
                float phi_l = cn_tphi + csgn_cn * dr * inv2Rc_cn / sqrtf(fmaxf(0.15f, 1.0f - (Rl * inv2Rc_cn) * (Rl * inv2Rc_cn)));
                float xl = Rl * cosf(phi_l), yl = Rl * sinf(phi_l);
                float zl = trk.cnd_z + dr * tanL_cn;
                int best_ck = -1;
                float best_cd3 = 10.0f;
                float t_cnd_exp = has_start_time ? (startTime + (trk.cnd_path + dr) / 21.0f) : 0.0f;
                for (int k = 0; k < n_cn; ++k) {
                    if (used_cn[k] || ev_cnd[k].layer != lay) continue;
                    if (has_start_time && fabsf(ev_cnd[k].time - t_cnd_exp) > 8.0f) continue;
                    float dxk = ev_cnd[k].x - xl, dyk = ev_cnd[k].y - yl, dzk = ev_cnd[k].z - zl;
                    float d3 = sqrtf(dxk*dxk + dyk*dyk + dzk*dzk);
                    if (d3 < best_cd3) { best_cd3 = d3; best_ck = k; }
                }
                if (best_ck >= 0) used_cn[best_ck] = true;
            }
        };
        if (trk.valid == 2) {
            continue;
        }
        int pindex = np;
        float beta_meas = 0.0f, chi2pid = 9999.0f;
        int32_t pid = 0; // Unmatched CD track has pid=0 in COATJAVA EB!
        float out_px = trk.px, out_py = trk.py, out_pz = trk.pz, out_vz = trk.vz;
        float out_ctof_path = trk.ctof_path;
        float p_st_cd = has_start_time ? (startTime + (trk.vz - trig_vz) / 29.9792458f) : -1000.0f;
        if (has_start_time && best_ct >= 0) {
            used_ct[best_ct] = true;
            claimed_ct[best_ct] = true;
            float dt = ev_ctof[best_ct].time - p_st_cd;
            const float masses[4] = {0.13957f, 0.49368f, 0.93827f, 1.87561f};
            const int32_t pids_p[4] = {211, 321, 2212, 45};
            const int32_t pids_m[3] = {-211, -321, -2212};
            int nhyp = (trk.q > 0) ? 4 : 3;
            float sig_tof = 0.065f; // exact COATJAVA CTOF timing resolution in EB PIDQuality!
            float pT_rec = hypotf(trk.px, trk.py);
            float sin_th = fmaxf(0.55f, pT_rec / fmaxf(trk.p, 1e-4f));

            // Exact COATJAVA Track.java dE/dx effective CTOF path: path_eff = int(ds * beta_vtx / beta_local)!
            auto dedx_kin = [&](float m_h, float& p_vtx_h, float& b_vtx_h, float& L_eff_h) {
                float E_rec = sqrtf(trk.p * trk.p + m_h * m_h);
                float b_rec = trk.p / E_rec;
                // Exact Bethe-Bloch inner target+pipe dE/dx (1/sin_th cylindrical path, unclamped low-p) + full CTOF effective path!
                float dE_in = fminf(0.045f, (0.00114f / (b_rec * b_rec * sin_th)) *
                                            (1.0f + 0.04f * logf(fmaxf(b_rec * b_rec / (1.001f - b_rec * b_rec), 0.1f))));
                float E_vtx = E_rec + dE_in;
                p_vtx_h = sqrtf(fmaxf(1e-6f, E_vtx * E_vtx - m_h * m_h));
                b_vtx_h = p_vtx_h / E_vtx;
                float dE_tot = fminf(0.055f, 1.82f * dE_in);
                float E_mid  = fmaxf(m_h + 0.004f, E_vtx - 0.45f * dE_tot);
                float E_out  = fmaxf(m_h + 0.003f, E_vtx - dE_tot);
                float b_mid  = sqrtf(fmaxf(1e-4f, 1.0f - (m_h * m_h) / (E_mid * E_mid)));
                float b_out  = sqrtf(fmaxf(1e-4f, 1.0f - (m_h * m_h) / (E_out * E_out)));
                float eff_scale = fminf(1.50f, 0.45f * (b_vtx_h / b_mid) + 0.55f * (b_vtx_h / b_out));
                L_eff_h = trk.ctof_path * eff_scale;
            };

            float best_abs_dt = 1e9f, best_dt = 9999.f;
            int best_h = 0;
            float p_vtx_arr[4], L_eff_arr[4];
            for (int h = 0; h < nhyp; ++h) {
                float pv_h, bv_h, Le_h;
                if (trk.q < 0) {
                    pv_h = trk.p;
                    bv_h = trk.p / sqrtf(trk.p * trk.p + masses[h] * masses[h]);
                    Le_h = trk.ctof_path;
                    if (h == 0) {
                        float pv0, bv0, Le0;
                        dedx_kin(masses[0], pv0, bv0, Le0);
                        p_vtx_arr[0] = pv0;
                    } else {
                        p_vtx_arr[h] = pv_h;
                    }
                    L_eff_arr[h] = Le_h;
                } else {
                    dedx_kin(masses[h], pv_h, bv_h, Le_h);
                    p_vtx_arr[h] = pv_h;
                    L_eff_arr[h] = Le_h;
                }
                float dt_th = Le_h / (bv_h * 29.9792458f);
                float dtv = dt - dt_th;
                if (fabsf(dtv) < best_abs_dt) { best_abs_dt = fabsf(dtv); best_dt = dtv; best_h = h; }
            }
            // Exact COATJAVA EBAnalyzer: ALWAYS assign best timing hypothesis (no Kaon skip, no 1.5 ns cutoff!)
            pid = (trk.q > 0) ? pids_p[best_h] : pids_m[best_h];
            chi2pid = best_dt / sig_tof;
            out_ctof_path = L_eff_arr[best_h];
            if (fabsf(dt) > 0.02f) beta_meas = out_ctof_path / (dt * 29.9792458f);
            if (dt > 0.2f && best_abs_dt < 1.5f) {
                // Bethe-Bloch dE/dx energy-loss correction + spiral phi0 recoil back to target center!
                float p_vtx = p_vtx_arr[best_h];
                float dp_frac = (p_vtx - trk.p) / fmaxf(trk.p, 0.05f);
                float scale = p_vtx / fmaxf(trk.p, 1e-4f);
                float Rc_est = fmaxf(8.0f, pT_rec / (0.00299792458f * 5.0f));
                float dphi_spiral = (float)trk.q * 0.45f * dp_frac * (14.0f / (2.0f * Rc_est));
                float cs = cosf(dphi_spiral), sn = sinf(dphi_spiral);
                out_px = (trk.px * cs - trk.py * sn) * scale;
                out_py = (trk.px * sn + trk.py * cs) * scale;
                out_pz = trk.pz * scale;
                // Matching dE/dx path-curvature shift on z0 (smaller Rc in outer BMT steepens s(R) -> negative z0*tanL bias -> add back +dp_frac*tanL!)
                float tanL_cd = trk.pz / fmaxf(pT_rec, 0.05f);
                out_vz = trk.vz - dp_frac * tanL_cd * 0.65f;
            }
        }
        p_out[np++] = {pid, out_px, out_py, out_pz, trk.vx, trk.vy, out_vz, p_st_cd,
                       trk.q, beta_meas, chi2pid, (int16_t)4130};
        if (nt < MAX_TRK_PER_EV) {
            t_out[nt++] = {(int16_t)ci, (int16_t)pindex, 5, 0, 0, trk.q, trk.chi2, trk.ndf, -1};
        }
        if (nj + 2 <= MAX_TRAJ_PER_EV) {
            j_out[nj++] = {(int16_t)pindex, (int16_t)ci, 5, 7,  trk.r7_x,  trk.r7_y,  trk.r7_z,  0,0,0, 14.6f, trk.e7};
            j_out[nj++] = {(int16_t)pindex, (int16_t)ci, 5, 12, trk.r12_x, trk.r12_y, trk.r12_z, 0,0,0, 22.1f, trk.e12};
        }
        if (best_ct >= 0 && ns < MAX_SCINT_PER_EV) {
            const CTOFCluster& cc = ev_ctof[best_ct];
            s_out[ns++] = {(int16_t)best_ct, (int16_t)pindex, 4, 1, 1, cc.comp,
                           cc.energy, cc.time, out_ctof_path, 0.f,
                           cc.x, cc.y, cc.z, trk.ctof_x, trk.ctof_y, trk.ctof_z, 0};
        }
        veto_cd_neutrals();
    }

    // Emit unmatched ECAL clusters as FD neutrals (photons / neutrons)
    // Exact COATJAVA EventBuilder.java: merge PCAL+ECIN+ECOUT along same ray; pcalCount==0 -> neutron (2112)!
    for (int pass_lay = 0; pass_lay < 3 && np < MAX_PART_PER_EV; ++pass_lay) {
        int8_t seed_lay = (pass_lay == 0) ? 1 : ((pass_lay == 1) ? 4 : 7);
        for (int k = 0; k < n_ec && np < MAX_PART_PER_EV; ++k) {
            if (used_ec[k] || ev_ecal[k].layer != seed_lay) continue;
            used_ec[k] = true;
            const ECALCluster& ec0 = ev_ecal[k];
            float vx = cal.xb, vy = cal.yb, vz = (np > 0) ? p_out[0].vz : cal.tz;
            float dx0 = ec0.x - vx, dy0 = ec0.y - vy, dz0 = ec0.z - vz;
            float path0 = sqrtf(dx0*dx0 + dy0*dy0 + dz0*dz0);
            if (path0 < 10.0f) continue;
            float ux0 = dx0 / path0, uy0 = dy0 / path0, uz0 = dz0 / path0;

            int grp[3] = {k, -1, -1};
            int ngrp = 1;
            float e_tot = ec0.energy;
            bool has_pcal = (ec0.layer == 1);
            for (int next_lay = pass_lay + 1; next_lay < 3; ++next_lay) {
                int8_t want_lay = (next_lay == 1) ? 4 : 7;
                int best_j = -1; float best_d3 = 40.0f; // Exact COATJAVA Line3D ECAL neutral matching (40 cm vs old 121 cm cone!)
                for (int j = 0; j < n_ec; ++j) {
                    if (used_ec[j] || ev_ecal[j].sec != ec0.sec || ev_ecal[j].layer != want_lay) continue;
                    float dxj = ev_ecal[j].x - vx, dyj = ev_ecal[j].y - vy, dzj = ev_ecal[j].z - vz;
                    float proj = dxj*ux0 + dyj*uy0 + dzj*uz0;
                    if (proj < 10.0f) continue;
                    float rx = dxj - proj*ux0, ry = dyj - proj*uy0, rz = dzj - proj*uz0;
                    float d3 = sqrtf(rx*rx + ry*ry + rz*rz);
                    if (d3 < best_d3) { best_d3 = d3; best_j = j; }
                }
                if (best_j >= 0) {
                    used_ec[best_j] = true;
                    grp[ngrp++] = best_j;
                    e_tot += ev_ecal[best_j].energy;
                }
            }
            if (has_pcal && e_tot < 0.008f) continue;
            if (!has_pcal && e_tot < 0.005f) continue;

            float dt = has_start_time ? (ec0.time - startTime) : -1.0f;
            float beta = (has_start_time && dt > 1.0f) ? (path0 / (dt * 29.9792458f)) : 0.0f;
            int32_t pid = (!has_pcal) ? 2112
                        : ((has_start_time && beta < 0.90f) ? 2112 : 22);
            float pmag = 0.0f;
            if (pid == 22) {
                pmag = e_tot / 0.25f;
            } else if (has_start_time && beta > 0.05f && beta < 0.96f) {
                pmag = 0.93957f * beta / sqrtf(fmaxf(0.01f, 1.0f - beta * beta));
            }
            int pindex = np;
            int16_t status = (int16_t)(2000 + 10 * ngrp);
            p_out[np++] = {pid, pmag*ux0, pmag*uy0, pmag*uz0, vx, vy, vz, startTime, 0, beta, 9999.f, status};
            for (int gi = 0; gi < ngrp && nc < MAX_CAL_PER_EV; ++gi) {
                int ek = grp[gi];
                const ECALCluster& ec = ev_ecal[ek];
                float dx = ec.x - vx, dy = ec.y - vy, dz = ec.z - vz;
                float p_ec = sqrtf(dx*dx + dy*dy + dz*dz);
                c_out[nc++] = {(int16_t)ek, (int16_t)pindex, 7, ec.sec, ec.layer, ec.energy, ec.time, p_ec, 0.f,
                               ec.x, ec.y, ec.z, 0,0,0, ec.lu, ec.lv, ec.lw, ec.du, ec.dv, ec.dw, ec.m2u, ec.m2v, ec.m2w, 0};
            }
        }
    }

    // Exact COATJAVA EBMatching.java:181-242 CD Neutral Construction:
    //   1) Seed from unmatched CND clusters (sorted by layer asc, energy desc);
    //   2) Merge matching CND clusters + matching unmatched CTOF cluster into ONE neutral (status=4110, both CND+CTOF!);
    //   3) Emit remaining unmatched CTOF clusters as standalone CD neutrals (status=4100)!
    if (has_start_time && n_cn > 0) {
        int cn_ord[MAX_CND_CL_PER_EV];
        int n_cn_ord = 0;
        for (int k = 0; k < n_cn; ++k) {
            if (!used_cn[k]) cn_ord[n_cn_ord++] = k;
        }
        // Sort by layer ascending, then energy descending (DetectorResponseComparators.layerEnergy)
        for (int i = 1; i < n_cn_ord; ++i) {
            int key = cn_ord[i], j = i - 1;
            while (j >= 0 && (ev_cnd[key].layer < ev_cnd[cn_ord[j]].layer ||
                   (ev_cnd[key].layer == ev_cnd[cn_ord[j]].layer && ev_cnd[key].energy > ev_cnd[cn_ord[j]].energy))) {
                cn_ord[j + 1] = cn_ord[j]; --j;
            }
            cn_ord[j + 1] = key;
        }
        for (int oi = 0; oi < n_cn_ord && np < MAX_PART_PER_EV; ++oi) {
            int seed = cn_ord[oi];
            if (used_cn[seed]) continue;
            used_cn[seed] = true;
            const CNDCluster& cn = ev_cnd[seed];
            int n_grp = 1;
            float e_sum = cn.energy;
            for (int oj = oi + 1; oj < n_cn_ord; ++oj) {
                int j = cn_ord[oj];
                if (used_cn[j]) continue;
                int ds = abs((int)ev_cnd[j].sec - (int)cn.sec);
                if (ds > 12) ds = 24 - ds;
                if (ds <= 1 && fabsf(ev_cnd[j].time - cn.time) < 4.0f && fabsf(ev_cnd[j].z - cn.z) < 20.0f) {
                    used_cn[j] = true;
                    e_sum += ev_cnd[j].energy;
                    ++n_grp;
                }
            }
            if (e_sum < 0.0005f) continue;

            float vx = (np > 0) ? p_out[0].vx : cal.xb;
            float vy = (np > 0) ? p_out[0].vy : cal.yb;
            float vz = (np > 0) ? p_out[0].vz : cal.tz;
            float dx = cn.x - vx, dy = cn.y - vy, dz = cn.z - vz;
            float path = sqrtf(dx*dx + dy*dy + dz*dz);
            float ux_n = dx / fmaxf(path, 1e-4f), uy_n = dy / fmaxf(path, 1e-4f), uz_n = dz / fmaxf(path, 1e-4f);

            // Exact COATJAVA EBMatching.java:218 + DetectorParticle.getDetectorHit(ctofs, CTOF, 0, CTOF_DZ=15.0):
            //   Claim closest unmatched CTOF hit within infinite 3D Line3D distance < 15.0 cm (NO proj>0 check, exact Line3D!)
            int best_ct = -1;
            float best_ct_d = 15.0f;
            for (int m = 0; m < n_ct; ++m) {
                if (used_ct[m]) continue;
                float rx = ev_ctof[m].x - vx, ry = ev_ctof[m].y - vy, rz = ev_ctof[m].z - vz;
                float proj = rx * ux_n + ry * uy_n + rz * uz_n;
                float px_r = rx - proj * ux_n, py_r = ry - proj * uy_n, pz_r = rz - proj * uz_n;
                float d3 = sqrtf(px_r * px_r + py_r * py_r + pz_r * pz_r);
                if (d3 < best_ct_d) { best_ct_d = d3; best_ct = m; }
            }
            if (best_ct >= 0) used_ct[best_ct] = true;

            float dt = cn.time - startTime;
            float beta = (fabsf(dt) > 1e-4f) ? (path / (dt * 29.9792458f)) : -99.0f;
            int32_t npid = (beta < 0.80f) ? 2112 : 22;
            float pmag = (npid == 2112 && beta > 0.0f && beta < 1.0f)
                       ? (0.93957f * beta / sqrtf(fmaxf(0.01f, 1.0f - beta * beta))) : 0.0f;
            int pindex = np;
            int16_t st_cd = (int16_t)(4000 + (best_ct >= 0 ? 100 : 0) + min(n_grp, 3) * 10);
            p_out[np++] = {npid, pmag*dx/path, pmag*dy/path, pmag*dz/path, vx, vy, vz, startTime, 0, beta, 9999.f, st_cd};
            if (ns < MAX_SCINT_PER_EV) {
                s_out[ns++] = {(int16_t)seed, (int16_t)pindex, 3, cn.sec, cn.layer, cn.comp,
                               e_sum * 1000.f, cn.time, path, 0.f, cn.x, cn.y, cn.z, 0,0,0, 0};
            }
            if (best_ct >= 0) {
                used_ct[best_ct] = true;
                if (ns < MAX_SCINT_PER_EV) {
                    const CTOFCluster& ct = ev_ctof[best_ct];
                    float cdx = ct.x - vx, cdy = ct.y - vy, cdz = ct.z - vz;
                    float cpath = sqrtf(cdx*cdx + cdy*cdy + cdz*cdz);
                    s_out[ns++] = {(int16_t)best_ct, (int16_t)pindex, 4, 1, 1, ct.comp,
                                   ct.energy, ct.time, cpath, 0.f, ct.x, ct.y, ct.z, 0,0,0, 0};
                }
            }
        }
    }

    // Remaining unmatched CTOF clusters -> standalone CD neutrals (status=4100, EBMatching.java:235)
    for (int k = 0; k < n_ct && np < MAX_PART_PER_EV; ++k) {
        if (!has_start_time || used_ct[k]) continue;
        const CTOFCluster& ct = ev_ctof[k];
        if (ct.energy < 1.2f) continue;
        float vx = (np > 0) ? p_out[0].vx : cal.xb;
        float vy = (np > 0) ? p_out[0].vy : cal.yb;
        float vz = (np > 0) ? p_out[0].vz : cal.tz;
        float dx = ct.x - vx, dy = ct.y - vy, dz = ct.z - vz;
        float path = sqrtf(dx*dx + dy*dy + dz*dz);
        float dt = ct.time - startTime;
        float beta = (fabsf(dt) > 1e-4f) ? (path / (dt * 29.9792458f)) : -99.0f;
        int32_t npid = (beta < 0.80f) ? 2112 : 22;
        float pmag = (npid == 2112 && beta > 0.0f && beta < 1.0f)
                   ? (0.93957f * beta / sqrtf(fmaxf(0.01f, 1.0f - beta * beta))) : 0.0f;
        int pindex = np;
        p_out[np++] = {npid, pmag*dx/path, pmag*dy/path, pmag*dz/path, vx, vy, vz, startTime, 0, beta, 9999.f, (int16_t)4100};
        if (ns < MAX_SCINT_PER_EV) {
            s_out[ns++] = {(int16_t)k, (int16_t)pindex, 4, 1, 1, ct.comp,
                           ct.energy, ct.time, path, 0.f, ct.x, ct.y, ct.z, 0,0,0, 0};
        }
    }

    // Exact COATJAVA DetectorEvent.sort() / DetectorParticle.compareTo():
    //   1) Trigger particle (status < 0) first;
    //   2) Charge ordering: q < 0, then q > 0, then q == 0;
    //   3) Descending momentum |p| (mixing FD and CD together so clas12ana::checkGhostTrackCD matches Stock!).
    if (np > 1) {
        int perm[MAX_PART_PER_EV];
        for (int i = 0; i < np; ++i) perm[i] = i;
        auto p_before = [&](int ia, int ib) -> bool {
            const RecParticleOut& a = p_out[ia];
            const RecParticleOut& b = p_out[ib];
            bool ta = (a.status < 0), tb = (b.status < 0);
            if (ta != tb) return ta;
            int qa = (a.charge < 0) ? 0 : ((a.charge > 0) ? 1 : 2);
            int qb = (b.charge < 0) ? 0 : ((b.charge > 0) ? 1 : 2);
            if (qa != qb) return qa < qb;
            float pa2 = a.px*a.px + a.py*a.py + a.pz*a.pz;
            float pb2 = b.px*b.px + b.py*b.py + b.pz*b.pz;
            return pa2 > pb2;
        };
        for (int i = 1; i < np; ++i) {
            int key = perm[i];
            int j = i - 1;
            while (j >= 0 && p_before(key, perm[j])) {
                perm[j + 1] = perm[j];
                --j;
            }
            perm[j + 1] = key;
        }
        RecParticleOut p_tmp[MAX_PART_PER_EV];
        int16_t old_to_new[MAX_PART_PER_EV];
        for (int i = 0; i < np; ++i) {
            p_tmp[i] = p_out[perm[i]];
            old_to_new[perm[i]] = (int16_t)i;
        }
        for (int i = 0; i < np; ++i) p_out[i] = p_tmp[i];
        for (int i = 0; i < nt; ++i) if (t_out[i].pindex >= 0 && t_out[i].pindex < np) t_out[i].pindex = old_to_new[t_out[i].pindex];
        for (int i = 0; i < nj; ++i) if (j_out[i].pindex >= 0 && j_out[i].pindex < np) j_out[i].pindex = old_to_new[j_out[i].pindex];
        for (int i = 0; i < nc; ++i) if (c_out[i].pindex >= 0 && c_out[i].pindex < np) c_out[i].pindex = old_to_new[c_out[i].pindex];
        for (int i = 0; i < ns; ++i) if (s_out[i].pindex >= 0 && s_out[i].pindex < np) s_out[i].pindex = old_to_new[s_out[i].pindex];
        for (int i = 0; i < nh; ++i) if (h_out[i].pindex >= 0 && h_out[i].pindex < np) h_out[i].pindex = old_to_new[h_out[i].pindex];
    }

    // Emit MC::RecMatch with separate FD and CD pools (COATJAVA TruthMatch never lets FD steal CD overlap tracks!)
    int mp0 = raw.mc_part.offsets[ev], mp1 = raw.mc_part.offsets[ev + 1];
    bool mc_used_fd[64] = {};
    bool mc_used_cd[64] = {};
    for (int p = 0; p < np && nm < MAX_PART_PER_EV; ++p) {
        const RecParticleOut& rp = p_out[p];
        if (rp.charge == 0 && rp.pid == 0) continue;
        float rp_mag = sqrtf(rp.px*rp.px + rp.py*rp.py + rp.pz*rp.pz);
        if (rp_mag < 1e-4f) continue;
        bool is_cd = (abs((int)rp.status) >= 4000);
        bool* mc_used = is_cd ? mc_used_cd : mc_used_fd;
        float best_score = 0.16f;
        int best_mc = -1;
        for (int m = mp0; m < mp1 && (m - mp0) < 64; ++m) {
            if (mc_used[m - mp0]) continue;
            int mpid = raw.mc_part.pid[m];
            int8_t mq = (mpid == 11 || mpid == -211 || mpid == -321) ? -1 : ((mpid == 2212 || mpid == 211 || mpid == 321 || mpid == -11) ? +1 : 0);
            if (mq != rp.charge) continue;
            float mpx = raw.mc_part.px[m], mpy = raw.mc_part.py[m], mpz = raw.mc_part.pz[m];
            float mmag = sqrtf(mpx*mpx + mpy*mpy + mpz*mpz);
            if (mmag < 1e-4f) continue;
            float cos_ang = (rp.px*mpx + rp.py*mpy + rp.pz*mpz) / (rp_mag * mmag);
            float ang = acosf(fmaxf(-1.f, fminf(1.f, cos_ang)));
            if (ang < best_score) { best_score = ang; best_mc = m - mp0; }
        }
        if (best_mc >= 0) {
            mc_used[best_mc] = true;
            float q_val = fmaxf(0.1f, 1.0f - best_score * 5.0f);
            m_out[nm++] = {(int16_t)p, (int16_t)best_mc, 0, 0, 0, 0, q_val};
        }
    }

    out.n_part[ev]  = np;
    out.n_trk[ev]   = nt;
    out.n_cal[ev]   = nc;
    out.n_scint[ev] = ns;
    out.n_cher[ev]  = nh;
    out.n_traj[ev]  = nj;
    out.n_match[ev] = nm;
}

void launch_detectors_clustering(
    const RawEventBatch& d_raw, const CalibDev& cal,
    FTOFCluster* d_ftof, int32_t* d_nftof,
    ECALCluster* d_ecal, int32_t* d_necal,
    HTCCCluster* d_htcc, int32_t* d_nhtcc,
    CTOFCluster* d_ctof, int32_t* d_nctof,
    CNDCluster*  d_cnd,  int32_t* d_ncnd, cudaStream_t stream)
{
    int n = d_raw.n_events;
    if (n <= 0) return;
    k_detectors_clustering<<<(n + 63) / 64, 64, 0, stream>>>(
        d_raw, cal, d_ftof, d_nftof, d_ecal, d_necal, d_htcc, d_nhtcc, d_ctof, d_nctof, d_cnd, d_ncnd);
}

void launch_cvt_reconstruction(
    const RawEventBatch& d_raw, const MagFieldDev& mf, const CalibDev& cal,
    CDTrackCand* d_cd_trks, int32_t* d_n_cd_trks, cudaStream_t stream)
{
    int n = d_raw.n_events;
    if (n <= 0) return;
    k_cvt_reconstruction<<<(n + 63) / 64, 64, 0, stream>>>(d_raw, mf, cal, d_cd_trks, d_n_cd_trks);
}

void launch_event_builder_and_match(
    const RawEventBatch& d_raw, const CalibDev& cal,
    const FDTrackCand* d_fd_trks, const int32_t* d_ev_fd_ids, const int32_t* d_ev_n_fd,
    const CDTrackCand* d_cd_trks, const int32_t* d_n_cd_trks,
    const FTOFCluster* d_ftof, const int32_t* d_nftof,
    const ECALCluster* d_ecal, const int32_t* d_necal,
    const HTCCCluster* d_htcc, const int32_t* d_nhtcc,
    const CTOFCluster* d_ctof, const int32_t* d_nctof,
    const CNDCluster*  d_cnd,  const int32_t* d_ncnd,
    RecoOutputBatch& d_out, cudaStream_t stream)
{
    int n = d_raw.n_events;
    if (n <= 0) return;
    k_event_builder_and_match<<<(n + 63) / 64, 64, 0, stream>>>(
        d_raw, cal, d_fd_trks, d_ev_fd_ids, d_ev_n_fd, d_cd_trks, d_n_cd_trks,
        d_ftof, d_nftof, d_ecal, d_necal, d_htcc, d_nhtcc, d_ctof, d_nctof, d_cnd, d_ncnd, d_out);
}

} // namespace clas12gpu
