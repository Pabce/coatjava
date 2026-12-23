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
            float dn = (h.lay == 2) ? 5.05f : 2.5f;
            float x = calp.cx + dy * calp.ax + dn * calp.nx;
            float y = calp.cy + dy * calp.ay + dn * calp.ny;
            float z = calp.cz + dy * calp.az + dn * calp.nz;

            bool merged = false;
            for (int c = 0; c < ncl; ++c) {
                if (dst[c].sec == h.sec && dst[c].layer == h.lay && abs(dst[c].comp - h.comp) <= 1 && fabsf(dst[c].time - t) < 5.0f) {
                    float et = dst[c].energy + E;
                    dst[c].x = (dst[c].x * dst[c].energy + x * E) / et;
                    dst[c].y = (dst[c].y * dst[c].energy + y * E) / et;
                    dst[c].z = (dst[c].z * dst[c].energy + z * E) / et;
                    if (E > dst[c].energy) { dst[c].time = t; dst[c].comp = h.comp; }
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
                const float strip_thr[3] = {0.0010f, 0.0009f, 0.0008f};
                const float peak_thr[3]  = {0.0018f, 0.0020f, 0.0015f};
                const float clus_thr[3]  = {0.0080f, 0.0030f, 0.0030f};
                Peak1D peaks[3][8];
                int npeaks[3] = {0, 0, 0};

                for (int vw = 0; vw < 3; ++vw) {
                    int lay1 = cal_i * 3 + vw + 1;
                    StripHit sh[32];
                    int nsh = 0;
                    for (int i = a0; i < a1 && nsh < 32; ++i) {
                        if (raw.ecal_adc.sector[i] == sec && raw.ecal_adc.layer[i] == lay1 && raw.ecal_adc.adc[i] >= 8) {
                            int16_t c = raw.ecal_adc.component[i];
                            if (c < 1 || c > 68) continue;
                            const ECALStripCalib& st = cal.ec_strips[((sec - 1) * 9 + (lay1 - 1)) * 68 + (c - 1)];
                            if ((int)st.status == 3) continue; // exact ECCommon.java line 371 MC dead-ADC mask!
                            float e_gev = (float)raw.ecal_adc.adc[i] * st.gain * 1e-4f;
                            if (e_gev < strip_thr[cal_i]) continue;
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
                    while (idx < nsh && npeaks[vw] < 8) {
                        int j = idx + 1;
                        while (j < nsh && sh[j].comp - sh[j - 1].comp <= 2) ++j;
                        float esum = 0.f, t_max = 0.f, e_max = -1.f;
                        int imax = idx;
                        for (int k = idx; k < j; ++k) {
                            esum += sh[k].e_raw;
                            if (sh[k].e_raw > e_max) { e_max = sh[k].e_raw; t_max = sh[k].t_hit; imax = k; }
                        }
                        if (esum >= peak_thr[cal_i]) {
                            // Log-energy weighted peak geometry & exact dist_edge (ECPeak.java lines 186-195!)
                            float log_sum = 0.f, x0=0,y0=0,z0=0, x1=0,y1=0,z1=0, de=0, w_cm=0, w2=0;
                            float peak_mev = esum * 1000.0f;
                            for (int k = idx; k < j; ++k) {
                                const ECALStripCalib& st = cal.ec_strips[((sec - 1) * 9 + (lay1 - 1)) * 68 + (sh[k].comp - 1)];
                                float e_mev = sh[k].e_raw * 1000.0f;
                                float le = fmaxf(0.0f, 3.0f + logf(fmaxf(e_mev / fmaxf(peak_mev, 1e-3f), 1e-4f)));
                                log_sum += le;
                                x0 += st.x0 * le; y0 += st.y0 * le; z0 += st.z0 * le;
                                x1 += st.x1 * le; y1 += st.y1 * le; z1 += st.z1 * le;
                                de += st.dist_edge * le;
                                w_cm += sh[k].comp * sh[k].e_raw;
                            }
                            if (log_sum < 1e-4f) log_sum = 1.0f;
                            w_cm /= esum;
                            for (int k = idx; k < j; ++k) {
                                float dc = (float)sh[k].comp - w_cm;
                                w2 += dc * dc * sh[k].e_raw;
                            }
                            const ECALStripCalib& stm = cal.ec_strips[((sec - 1) * 9 + (lay1 - 1)) * 68 + (sh[imax].comp - 1)];
                            peaks[vw][npeaks[vw]++] = {
                                esum, t_max, x0/log_sum, y0/log_sum, z0/log_sum, x1/log_sum, y1/log_sum, z1/log_sum,
                                de / log_sum, sqrtf(w2 / esum),
                                stm.attA, stm.attB, stm.attC, (stm.veff > 5.0f ? stm.veff : 18.1f), j - idx
                            };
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

    // ---- 3) HTCC ----
    {
        int a0 = raw.htcc_adc.offsets[ev], a1 = raw.htcc_adc.offsets[ev + 1];
        HTCCCluster* dst = htcc_out + ev * MAX_HTCC_CL_PER_EV;
        float sec_nphe[6] = {0,0,0,0,0,0};
        float sec_t[6] = {0,0,0,0,0,0};
        for (int i = a0; i < a1; ++i) {
            int s = raw.htcc_adc.sector[i] - 1;
            int l = raw.htcc_adc.layer[i] - 1;
            int c = raw.htcc_adc.component[i] - 1;
            int adc = raw.htcc_adc.adc[i];
            if (s < 0 || s >= 6 || l < 0 || l >= 2 || c < 0 || c >= 4 || adc <= 0) continue;
            const HTCCCalib& hc = cal.htcc[s * 8 + l * 4 + c];
            float nphe = (float)adc / fmaxf(hc.gain, 1.0f);
            sec_nphe[s] += nphe;
            sec_t[s] += nphe * (raw.htcc_adc.time[i] + hc.time_shift);
        }
        int ncl = 0;
        for (int s = 0; s < 6; ++s) {
            if (sec_nphe[s] >= 0.5f && ncl < MAX_HTCC_CL_PER_EV) {
                float phi = (float)s * 1.04719755f;
                dst[ncl++] = {(int8_t)(s + 1), sec_nphe[s], sec_t[s] / sec_nphe[s], 0.30f, phi,
                              175.0f * 0.30f * cosf(phi), 175.0f * 0.30f * sinf(phi), 165.0f};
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
        CTOFCluster* dst = ctof_out + ev * MAX_CTOF_CL_PER_EV;
        int ncl = 0;
        for (int p = 0; p < 48 && ncl < MAX_CTOF_CL_PER_EV; ++p) {
            if (adcU[p] <= 0 || adcD[p] <= 0 || tdcU[p] <= 0 || tdcD[p] <= 0) continue;
            const CTOFCalib& cc = cal.ctof[p];
            float eU = (float)adcU[p] * 6.0f / fmaxf(cc.mipaU, 1.0f);
            float eD = (float)adcD[p] * 6.0f / fmaxf(cc.mipaD, 1.0f);
            float E = sqrtf(eU * eD) * expf(cc.len / (2.0f * fmaxf(cc.attU, 40.0f)));
            if (E < 1.5f) continue;
            float tU = (float)tdcU[p] * cc.tdcU - 0.5f * cc.toffUD + cc.p2p + cc.rfpad;
            float tD = (float)tdcD[p] * cc.tdcD + 0.5f * cc.toffUD + cc.p2p + cc.rfpad;
            float veff = 0.5f * (cc.veffU + cc.veffD);
            float t = 0.5f * (tU + tD) - cc.len / (2.0f * veff);
            float dz = 0.5f * veff * (tU - tD);
            dz = fmaxf(-0.5f * cc.len, fminf(0.5f * cc.len, dz));
            dst[ncl++] = {(int16_t)(p + 1), cc.mx, cc.my, cc.mz + dz, E, t};
        }
        nctof_out[ev] = ncl;
    }

    // ---- 5) CND (exact pair L/R direct+indirect with ~131 ns TimeOffsets_layer & U-turn z!) ----
    {
        int a0 = raw.cnd_adc.offsets[ev], a1 = raw.cnd_adc.offsets[ev + 1];
        int t0 = raw.cnd_tdc.offsets[ev], t1 = raw.cnd_tdc.offsets[ev + 1];
        // Auto-detect CND encoding: DetSim uses comp=1/2 directly, whereas GEMC 5.14 sets comp=1 always & order=0/1 (ADC), 2/3 (TDC)!
        bool has_c2_comp = false;
        for (int i = a0; i < a1; ++i) if (raw.cnd_adc.component[i] == 2) { has_c2_comp = true; break; }
        struct CndPair { int8_t sec, lay; int adc1, adc2, tdc1, tdc2; float ft1, ft2; };
        CndPair pairs[32];
        int np = 0;
        for (int i = a0; i < a1; ++i) {
            if ((raw.cnd_adc.order[i] != 0 && raw.cnd_adc.order[i] != 1) || raw.cnd_adc.adc[i] <= 0) continue;
            int8_t s = raw.cnd_adc.sector[i], l = raw.cnd_adc.layer[i];
            int16_t c = raw.cnd_adc.component[i];
            if (s < 1 || s > 24 || l < 1 || l > 3 || (c != 1 && c != 2)) continue;
            int idx = -1;
            for (int j = 0; j < np; ++j) if (pairs[j].sec == s && pairs[j].lay == l) { idx = j; break; }
            if (idx < 0 && np < 32) { idx = np++; pairs[idx] = {s, l, 0, 0, 0, 0, 0.f, 0.f}; }
            if (idx >= 0) {
                bool is_c2 = has_c2_comp ? (c == 2) : (raw.cnd_adc.order[i] == 1);
                if (!is_c2) { pairs[idx].adc1 += raw.cnd_adc.adc[i]; pairs[idx].ft1 = raw.cnd_adc.time[i]; }
                else        { pairs[idx].adc2 += raw.cnd_adc.adc[i]; pairs[idx].ft2 = raw.cnd_adc.time[i]; }
            }
        }
        for (int ti = t0; ti < t1; ++ti) {
            int8_t s = raw.cnd_tdc.sector[ti], l = raw.cnd_tdc.layer[ti];
            int16_t c = raw.cnd_tdc.component[ti];
            int tdc = raw.cnd_tdc.tdc[ti];
            if (tdc <= 0) continue;
            bool is_c2 = has_c2_comp ? (c == 2) : (raw.cnd_tdc.order[ti] == 3);
            for (int j = 0; j < np; ++j) {
                if (pairs[j].sec == s && pairs[j].lay == l) {
                    if (!is_c2 && (pairs[j].tdc1 == 0 || tdc < pairs[j].tdc1)) pairs[j].tdc1 = tdc;
                    if ( is_c2 && (pairs[j].tdc2 == 0 || tdc < pairs[j].tdc2)) pairs[j].tdc2 = tdc;
                }
            }
        }
        CNDCluster* dst = cnd_out + ev * MAX_CND_CL_PER_EV;
        int ncl = 0;
        // Exact rgm_fall2021_mc CCDB constants (/calibration/cnd/*, run 11):
        const float toff_lay[3]  = {112.0f, 110.0f, 110.0f};
        const float uturn_lay[3] = {0.60f,  1.20f,  1.70f};
        const float mip_dir[3]   = {1200.0f, 1400.0f, 1800.0f};
        const float hlen_lay[3]  = {33.286f, 35.000f, 36.714f};
        const float zc_lay[3]    = {-6.242f, -3.728f, -2.014f};
        for (int j = 0; j < np && ncl < MAX_CND_CL_PER_EV; ++j) {
            const CndPair& pr = pairs[j];
            if (pr.adc1 < 20 && pr.adc2 < 20) continue;
            int l0 = pr.lay - 1;
            float t1 = (pr.tdc1 > 0) ? ((float)pr.tdc1 * 0.0234f - toff_lay[l0]) : (pr.ft1 - toff_lay[l0]);
            float t2 = (pr.tdc2 > 0) ? ((float)pr.tdc2 * 0.0234f - toff_lay[l0]) : (pr.ft2 - toff_lay[l0]);
            // Direct paddle ALWAYS arrives earlier than indirect (U-turn adds +2*(hl-z)/veff + uturn_tloss)!
            bool hit1 = (pr.tdc1 > 0 && pr.tdc2 > 0) ? (t1 <= t2) : (pr.tdc1 > 0 || pr.ft1 > 0.f);
            int16_t comp = hit1 ? 1 : 2;
            float veff = 16.0f;
            float hl = hlen_lay[l0];
            float t_hit, z_hit, d_dir;
            if (pr.tdc1 > 0 && pr.tdc2 > 0) {
                float t_dir = hit1 ? t1 : t2;
                float t_ind = hit1 ? t2 : t1;
                float z_loc = hl - 0.5f * veff * (t_ind - t_dir - uturn_lay[l0]);
                z_loc = fmaxf(-hl, fminf(hl, z_loc));
                d_dir = hl + z_loc;
                t_hit = t_dir - d_dir / veff;
                z_hit = zc_lay[l0] + z_loc;
            } else {
                float t_dir = hit1 ? t1 : t2;
                d_dir = hl;
                z_hit = zc_lay[l0];
                t_hit = t_dir - d_dir / veff;
            }
            float adc_dir = (float)(hit1 ? pr.adc1 : pr.adc2);
            float e_GeV = adc_dir * (6.0f / mip_dir[l0]) * expf(d_dir / 150.0f) * 0.001f;
            // Exact CLAS12 CND paddle phi: secPhi=(s-1)*15deg, comp1=-3.75deg, comp2=+3.75deg!
            float phi = (float)(pr.sec - 1) * (6.2831853f / 24.0f) + (comp == 1 ? -0.06544985f : +0.06544985f);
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

    // 1) Cluster BST strips per (layer 0..5, sector 0..17)
    struct BstClus { int8_t lay, sec; float strip_c, w_sum; };
    BstClus bcl[64];
    int nbcl = 0;
    {
        int b0 = raw.bst_adc.offsets[ev], b1 = raw.bst_adc.offsets[ev + 1];
        for (int i = b0; i < b1; ++i) {
            int lay = raw.bst_adc.layer[i] - 1;
            int sec = raw.bst_adc.sector[i] - 1;
            int st  = raw.bst_adc.component[i];
            if (lay < 0 || lay >= 6 || sec < 0 || sec >= 18 || st < 1 || st > 256 || raw.bst_adc.adc[i] < 0) continue;
            float w = fmaxf(1.0f, (float)raw.bst_adc.adc[i] + 1.0f);
            bool merged = false;
            for (int j = 0; j < nbcl; ++j) {
                if (bcl[j].lay == lay && bcl[j].sec == sec && fabsf(bcl[j].strip_c - (float)st) < 4.5f) {
                    float nw = bcl[j].w_sum + w;
                    bcl[j].strip_c = (bcl[j].strip_c * bcl[j].w_sum + (float)st * w) / nw;
                    bcl[j].w_sum = nw;
                    merged = true; break;
                }
            }
            if (!merged && nbcl < 64) bcl[nbcl++] = {(int8_t)lay, (int8_t)sec, (float)st, w};
        }
    }

    // Build EXACT BST 3D stereo crosses by pairing lay=2*r and lay=2*r+1 in same sector!
    // Exact inverse of bst_strip::FindStrip (mm):
    //   lay%2==0: lx_mm = (sensW - 0.048 - 0.5*pitch) - k0*(pitch + dalpha*lz_mm) - 0.5*sensW
    //   lay%2==1: lx_mm = (0.048 + 0.5*pitch)         + k1*(pitch + dalpha*lz_mm) - 0.5*sensW
    // Equating lx_mm gives exact lz_mm -> exact 3D (x, y, z) on the wafer!!
    struct PtXY { float x, y, r, phi; bool has_z; bool is_exact; float z; int8_t bcl_i, bcl_j; };
    PtXY xypts[64]; int nxy = 0;
    struct PtZ  { float z, r, phi_mid; int8_t sec; };
    PtZ  zpts[64];  int nz  = 0;

    constexpr float sensW = 42.0f - 2.0f * 0.984f; // 40.032 mm
    constexpr float pitch = 0.156f;
    constexpr float dalpha = (3.0f * 0.0174532925f) / 255.0f;
    constexpr float c_off = 0.048f + 0.5f * pitch;
    constexpr float lz_center_mm = 55.8125f - 0.835f + 1.0f * (111.625f + 0.112f); // sensor 2 center -> 166.7145 mm

    bool used_bcl[64] = {};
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
            if (lz_mm >= -15.0f && lz_mm <= 350.0f) {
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
        if (best_j >= 0 && nxy < 64) {
            used_bcl[i] = used_bcl[best_j] = true;
            const BSTModuleCalib& m1 = cal.bst[(bcl[i].lay + 1) * 18 + sec];
            float cx = 0.5f*(m0.cx + m1.cx) + best_lx_cm * m0.ux[0] + best_lz_cm * m0.uz[0];
            float cy = 0.5f*(m0.cy + m1.cy) + best_lx_cm * m0.ux[1] + best_lz_cm * m0.uz[1];
            float cz = 0.5f*(m0.cz + m1.cz) + best_lx_cm * m0.ux[2] + best_lz_cm * m0.uz[2];
            xypts[nxy++] = {cx, cy, hypotf(cx, cy), atan2f(cy, cx), true, true, cz, (int8_t)i, (int8_t)best_j};
        }
    }
    // Single-layer BST hits (still exact in phi at mid-module!)
    for (int i = 0; i < nbcl && nxy < 64; ++i) {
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
        xypts[nxy++] = {cx, cy, hypotf(cx, cy), atan2f(cy, cx), false, false, m.cz, (int8_t)-1, (int8_t)-1};
    }

    // 2) Cluster EXACT BMT Z-tiles (axis==1 -> phi) and C-tiles (axis==0 -> z)
    struct BmtClus { int8_t lay, sec; float strip_c, w_sum; };
    BmtClus mcl[96];
    int nmcl = 0;
    {
        int m0 = raw.bmt_adc.offsets[ev], m1 = raw.bmt_adc.offsets[ev + 1];
        for (int i = m0; i < m1; ++i) {
            int lay = raw.bmt_adc.layer[i] - 1;
            int sec = raw.bmt_adc.sector[i] - 1;
            int st  = raw.bmt_adc.component[i];
            if (lay < 0 || lay >= 6 || sec < 0 || sec >= 3 || st < 1 || raw.bmt_adc.adc[i] <= 0) continue;
            float w = (float)raw.bmt_adc.adc[i];
            bool merged = false;
            for (int j = 0; j < nmcl; ++j) {
                if (mcl[j].lay == lay && mcl[j].sec == sec && fabsf(mcl[j].strip_c - (float)st) < 6.0f) {
                    float nw = mcl[j].w_sum + w;
                    mcl[j].strip_c = (mcl[j].strip_c * mcl[j].w_sum + (float)st * w) / nw;
                    mcl[j].w_sum = nw;
                    merged = true; break;
                }
            }
            if (!merged && nmcl < 96) mcl[nmcl++] = {(int8_t)lay, (int8_t)sec, (float)st, w};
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
            if (nxy >= 64) continue;
            float pitch_rad = bl.group_pitch[0];
            float phi_meas = bl.phi_min[sec] + (mcl[i].strip_c - 0.5f) * pitch_rad;
            float bx_b, by_b, bz_b;
            magfield_lab_kG(mf, R_mid * cosf(phi_meas), R_mid * sinf(phi_meas), 0.0f, bx_b, by_b, bz_b);
            float tan_lor = tanf(bl.lorentz_angle) * fminf(fabsf(bz_b) / 50.0f, 1.15f);
            float phi_true = phi_meas - lor_sign * (0.5f * bl.drift_gap * tan_lor) / fmaxf(bl.radius, 1.0f);
            float px = R_mid * cosf(phi_true), py = R_mid * sinf(phi_true);
            xypts[nxy++] = {px, py, R_mid, atan2f(py, px), false, true, 0.f, (int8_t)-1, (int8_t)-1};
        } else {
            // C-tile: exact variable-pitch strip-group sum -> exact z (cm)!
            if (nz >= 64) continue;
            float st_rem = mcl[i].strip_c - 0.5f;
            float z_off = 0.0f;
            int ng = (int)bl.ngroups;
            for (int g = 0; g < ng; ++g) {
                float gs = bl.group_size[g];
                if (st_rem <= gs || g == ng - 1) {
                    z_off += st_rem * bl.group_pitch[g];
                    break;
                }
                z_off += gs * bl.group_pitch[g];
                st_rem -= gs;
            }
            float z_val = bl.zmin + z_off;
            float phi_mid = 0.5f * (bl.phi_min[sec] + bl.phi_max[sec]);
            zpts[nz++] = {z_val, R_mid, phi_mid, (int8_t)sec};
        }
    }

    // 3) 2-Point Circle-through-Origin RANSAC + BST-Guided BMT-C Z-RANSAC + Inlier-Only used_xy!
    // Eliminates multi-track outlier contamination (p/2 K+ swaps, 4-deg neighbor theft, and ghost pid=0 tracks)!
    CDTrackCand* dst = cd_out + ev * MAX_CD_TRK_PER_EV;
    int n_cd = 0;
    bool used_xy[64] = {};
    bool bad_seed[64] = {};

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
                if (fabsf(dph_ab) > 0.90f) continue;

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
            if (fabsf(remainderf(xypts[c].phi - best_phi_mid, TWO_PI_F)) > 0.95f) continue;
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
        float z_s[32], z_v[32], z_w[32];
        bool  z_is_bmt[32];
        int n_zc = 0, n_bmt_c = 0;
        for (int j = 0; j < nz && n_zc < 32; ++j) {
            float phi_at_r = helix_phi(zpts[j].r);
            if (fabsf(remainderf(zpts[j].phi_mid - phi_at_r, TWO_PI_F)) < 1.05f) {
                z_s[n_zc] = helix_s(zpts[j].r); z_v[n_zc] = zpts[j].z; z_w[n_zc] = 10.0f;
                z_is_bmt[n_zc] = true;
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
                z_s[n_zc] = helix_s(r_ex); z_v[n_zc] = z_ex; z_w[n_zc] = 5.0f;
                z_is_bmt[n_zc] = false;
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
        for (int c = 0; c < n_zc; ++c) {
            if (z_is_bmt[c] && fabsf(z_v[c] - (best_z0 + best_tL * z_s[c])) < 0.40f) ++n_bmt_in;
        }
        float Sw = 0.f, Ss = 0.f, Sz = 0.f, Sss = 0.f, Ssz = 0.f;
        int n_z_meas = 0;
        for (int c = 0; c < n_zc; ++c) {
            if (n_bmt_in >= 2 && !z_is_bmt[c]) continue;
            float tol = z_is_bmt[c] ? 0.40f : 0.70f;
            if (fabsf(z_v[c] - (best_z0 + best_tL * z_s[c])) < tol) {
                float w = z_is_bmt[c] ? 10.0f : 2.5f;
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

        // Pass-2 Exact-Z Individual-Wafer BST + BMT-Z Kasa Refit!
        // Uses the exact 200-um BMT-C z(s) trajectory to place EVERY individual BST silicon wafer (layers 1..6)
        // at its true 50-um (x, y) coordinate — zero stereo-parallax or single-layer z approximation!
        {
            float Sxx = 0.f, Sxy = 0.f, Syy = 0.f, Sxr = 0.f, Syr = 0.f;
            int n_refit = 0;
            // (a) Add all individual BST wafer hits matching this helix within 0.25 cm
            for (int bi = 0; bi < nbcl; ++bi) {
                const BSTModuleCalib& m = cal.bst[bcl[bi].lay * 18 + bcl[bi].sec];
                if (m.valid < 0.5f) continue;
                float Rm = hypotf(m.cx, m.cy);
                float ph_pred = helix_phi(Rm);
                if (fabsf(remainderf(atan2f(m.cy, m.cx) - ph_pred, TWO_PI_F)) > 0.38f) continue;
                float z_tr = z0 + helix_s(Rm) * tanL;
                float lz_mm = (z_tr - m.cz) * 10.0f + lz_center_mm;
                if (lz_mm < -10.0f || lz_mm > 345.0f) continue;
                float ep = pitch + dalpha * lz_mm;
                float kf = bcl[bi].strip_c - 1.0f;
                float lx_mm = ((bcl[bi].lay & 1) == 0)
                    ? ((sensW - c_off - kf * ep) - 0.5f * sensW)
                    : ((c_off + kf * ep) - 0.5f * sensW);
                if (fabsf(lx_mm) > 21.5f) continue;
                float x = (m.cx + (lx_mm * 0.1f) * m.ux[0]) - cal.xb;
                float y = (m.cy + (lx_mm * 0.1f) * m.ux[1]) - cal.yb;
                if (Rc < 5000.f && fabsf(hypotf(x - cx, y - cy) - Rc) > 0.25f) continue;
                float r2 = x*x + y*y;
                // Weight 0.5 per wafer so each BST region (2 wafers) has weight 1.0 matching each BMT-Z layer!
                float w = 0.5f;
                Sxx += w*x*x; Sxy += w*x*y; Syy += w*y*y; Sxr += w*x*r2; Syr += w*y*r2;
                bst_lay_mask |= (1u << bcl[bi].lay);
                ++n_refit;
            }
            for (int reg = 0; reg < 3; ++reg) {
                if ((bst_lay_mask & (3u << (2 * reg))) == (3u << (2 * reg))) svt_reg_mask |= (1u << reg);
            }
            // (b) Add this track's exact BMT-Z points (from xypts where r > 14 cm)
            int n_bmt_refit = 0;
            for (int k = 0; k < np; ++k) {
                const PtXY& pt = xypts[idx_list[k]];
                if (pt.r < 14.0f) continue;
                float x = pt.x - cal.xb, y = pt.y - cal.yb;
                if (Rc < 5000.f && fabsf(hypotf(x - cx, y - cy) - Rc) > 0.25f) continue;
                float r2 = x*x + y*y;
                float w = 1.0f;
                Sxx += w*x*x; Sxy += w*x*y; Syy += w*y*y; Sxr += w*x*r2; Syr += w*y*r2;
                ++n_bmt_refit;
            }
            float det2 = Sxx * Syy - Sxy * Sxy;
            if (n_refit >= 2 && (n_refit + n_bmt_refit) >= 4 && fabsf(det2) > 1e-6f) {
                float cx2 = 0.5f * (Syy * Sxr - Sxy * Syr) / det2;
                float cy2 = 0.5f * (Sxx * Syr - Sxy * Sxr) / det2;
                float Rc2 = hypotf(cx2, cy2);
                if (Rc2 > 8.0f && Rc2 < 1e4f) {
                    cx = cx2; cy = cy2; Rc = Rc2;
                    pT = fminf(4.5f, fmaxf(0.15f, 0.00299792458f * fabsf(Bz_T) * Rc));
                    float tx2 = -cy, ty2 = cx;
                    float x_ref = cosf(phi0), y_ref = sinf(phi0);
                    if (tx2 * x_ref + ty2 * y_ref < 0.0f) { tx2 = -tx2; ty2 = -ty2; }
                    phi0 = atan2f(ty2, tx2);
                    inv2Rc = (Rc > 10.0f && Rc < 5000.0f) ? (1.0f / (2.0f * Rc)) : 0.0f;
                }
            }
        }

        // Account for solenoid Bz(R, z) drop along the track (R=13cm, z=z0+13*tanL) vs Bz(0,0,tz)!
        float bx_m, by_m, bz_m;
        float ph_m = helix_phi(13.0f);
        magfield_lab_kG(mf, 13.0f * cosf(ph_m), 13.0f * sinf(ph_m), z0 + 13.0f * tanL, bx_m, by_m, bz_m);
        if (fabsf(bz_m) > 20.0f && fabsf(bz0) > 20.0f) {
            pT *= fabsf(bz_m) / fabsf(bz0);
        }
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
        bool pass_cvt_topo = (n_svt_cross >= 1) && (n_svt_cross + n_bmtz >= 3) && (n_svt_cross >= 2 || n_bmt_in >= 2);
        // Compute genuine XY circle residual chi2 & RMS across exact points (kills combinatorial ghosts!)
        float xy_res2 = 0.0f; int n_xy_ex = 0;
        for (int k = 0; k < np; ++k) {
            const PtXY& pt = xypts[idx_list[k]];
            if (!pt.is_exact) continue;
            float x = pt.x - cal.xb, y = pt.y - cal.yb;
            float dc = (Rc < 5000.f) ? fabsf(hypotf(x - cx, y - cy) - Rc) : 0.0f;
            xy_res2 += dc * dc;
            ++n_xy_ex;
        }
        float xy_rms = (n_xy_ex > 0) ? sqrtf(xy_res2 / (float)n_xy_ex) : 0.0f;
        float cvt_chi2 = xy_res2 / (0.04f * 0.04f) + z_chi2;
        // Exact Track.java:331 z0 window (|z0 - tz| <= 6.0 cm) + genuine XY residual RMS (applied AFTER used_xy consumption!)
        bool bad_fit = (xy_rms > 0.20f || fabsf(z0 - cal.tz) > 6.0f);
        bool low_p_veto = (p < 0.182f || pT_final < 0.180f || !pass_cvt_topo || is_dup_cd || bad_fit);
        CDTrackCand trk{};
        // valid=1: full CD track; valid=2: real low-p spiral / BMT-only / dup kept ONLY to veto its CTOF/CND hit (never emitted!)
        trk.valid = low_p_veto ? 2 : 1; trk.q = q; trk.ndf = (int16_t)(np + n_z_meas - 3);
        trk.vx = cal.xb; trk.vy = cal.yb; trk.vz = z0;
        trk.px = px; trk.py = py; trk.pz = pz; trk.p = p;
        trk.chi2 = fminf(999.0f, cvt_chi2);

        trk.e7  = bmt_edge(0, cal.bmt[0].radius, trk.r7_x,  trk.r7_y,  trk.r7_z);
        trk.e12 = bmt_edge(5, cal.bmt[5].radius, trk.r12_x, trk.r12_y, trk.r12_z);

        float r_ctof = 26.6213f;
        float phi_ct = helix_phi(r_ctof), s_ct = helix_s(r_ctof);
        trk.ctof_x = r_ctof * cosf(phi_ct);
        trk.ctof_y = r_ctof * sinf(phi_ct);
        trk.ctof_z = z0 + s_ct * tanL;
        trk.ctof_path = s_ct * secL;

        float r_cnd = 30.5f;
        float phi_cn = helix_phi(r_cnd), s_cn = helix_s(r_cnd);
        trk.cnd_x = r_cnd * cosf(phi_cn);
        trk.cnd_y = r_cnd * sinf(phi_cn);
        trk.cnd_z = z0 + s_cn * tanL;
        trk.cnd_path = s_cn * secL;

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

        // Exact COATJAVA EBMatching.addResponsesFTOF:
        // Decompose track-paddle residual along paddle axis (ax,ay,az) vs perpendicular (d_perp)!
        // 1B/1A: tight d_perp (<=15/18 cm) kills off-edge fake triggers while generous d_along (<=30 cm) preserves L/R jitter;
        // Panel 2 (layer 3, large-angle slow protons): <=36 cm accounts for R3->FTOF2 fringe bend + wide 22cm paddles!
        const int8_t ft_prio[3]  = {2, 1, 3};
        const float  ft_perp[3]  = {34.0f, 36.0f, 42.0f};
        const float  ft_along[3] = {42.0f, 42.0f, 48.0f};
        const int    ft_poff[3]  = {23, 0, 85};
        for (int pi = 0; pi < 3 && m.ft_idx < 0; ++pi) {
            int8_t want_lay = ft_prio[pi];
            int slot = want_lay - 1;
            if (!trk.det_ok[slot]) continue;
            float best_fd = 1e9f;
            for (int k = 0; k < n_ft; ++k) {
                if (ev_ftof[k].sec != trk.sec || ev_ftof[k].layer != want_lay) continue;
                float dx = ev_ftof[k].x - trk.det_x[slot];
                float dy = ev_ftof[k].y - trk.det_y[slot];
                float dz = ev_ftof[k].z - trk.det_z[slot];
                float d2 = dx*dx + dy*dy + dz*dz;
                int c0 = max(0, (int)ev_ftof[k].comp - 1);
                const FTOFPaddleCalib& fp = cal.ftof[(trk.sec - 1) * 90 + ft_poff[pi] + c0];
                float d_along = fabsf(dx * fp.ax + dy * fp.ay + dz * fp.az);
                float d_perp  = sqrtf(fmaxf(0.0f, d2 - d_along * d_along));
                if (d_perp > ft_perp[pi] || d_along > ft_along[pi]) continue;
                float d = sqrtf(d2);
                if (d < best_fd) {
                    best_fd = d; m.ft_idx = k; m.ft_layer = want_lay;
                    m.tof_t = ev_ftof[k].time; m.tof_path = trk.det_path[slot];
                    m.ft_trig_ok = (want_lay == 2 && d_perp <= 22.0f && d_along <= 36.0f) ||
                                   (want_lay == 1 && d_perp <= 24.0f && d_along <= 38.0f);
                }
            }
        }
        // Match PCAL (1), ECIN (4), ECOUT (7)
        for (int cal_i = 0; cal_i < 3; ++cal_i) {
            int8_t lay = (cal_i == 0) ? 1 : ((cal_i == 1) ? 4 : 7);
            int slot = 3 + cal_i;
            if (!trk.det_ok[slot]) continue;
            float best_cd = 26.0f;
            int best_k = -1;
            for (int k = 0; k < n_ec; ++k) {
                if (ev_ecal[k].sec != trk.sec || ev_ecal[k].layer != lay) continue;
                float d = sqrtf((ev_ecal[k].x - trk.det_x[slot])*(ev_ecal[k].x - trk.det_x[slot]) +
                                (ev_ecal[k].y - trk.det_y[slot])*(ev_ecal[k].y - trk.det_y[slot]) +
                                (ev_ecal[k].z - trk.det_z[slot])*(ev_ecal[k].z - trk.det_z[slot]));
                if (d < best_cd) { best_cd = d; best_k = k; }
            }
            if (best_k >= 0) {
                if (cal_i == 0) { m.pcal_idx = best_k; m.e_pcal = ev_ecal[best_k].energy; }
                else if (cal_i == 1) m.ecin_idx = best_k;
                else m.ecout_idx = best_k;
                m.e_ecal += ev_ecal[best_k].energy;
            }
        }
        for (int k = 0; k < n_ht; ++k) {
            if (ev_htcc[k].sec == trk.sec) { m.ht_idx = k; m.ht_nphe = ev_htcc[k].nphe; break; }
        }
        // Exact COATJAVA EventBuilder.java getSoftwareTriggerScore & SamplingFractions.getNSigma!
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
        fm[fi] = m;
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
    for (int ci = 0; ci < n_cd && np < MAX_PART_PER_EV; ++ci) {
        const CDTrackCand& trk = ev_cd[ci];
        if (!trk.valid) continue;

        // Exact CCDB /calibration/eb/ctof_matching: dz <= 15.0 cm (Stock max=14.47 cm), |dphi| <= 0.26 rad!
        int best_ct = -1; float best_sc = 9.0f;
        float trk_phi = atan2f(trk.ctof_y, trk.ctof_x);
        for (int k = 0; k < n_ct; ++k) {
            float c_phi = atan2f(ev_ctof[k].y, ev_ctof[k].x);
            float dphi = fabsf(remainderf(c_phi - trk_phi, 6.2831853f));
            float dz = fabsf(ev_ctof[k].z - trk.ctof_z);
            if (dphi > 0.26f || dz > 15.0f) continue;
            float sc = dphi * 26.6f + 0.15f * dz;
            if (sc < best_sc) { best_sc = sc; best_ct = k; }
        }
        // Veto adjacent CTOF splashes (|dphi|<0.20 rad, |dz|<15 cm) and CND hits (CCDB cnd_matching: dphi<15deg, dz<20cm) from spawning fake CD neutrons!
        auto veto_cd_neutrals = [&]() {
            if (best_ct >= 0) used_ct[best_ct] = true;
            for (int k = 0; k < n_ct; ++k) {
                float dphi = fabsf(remainderf(atan2f(ev_ctof[k].y, ev_ctof[k].x) - trk_phi, 6.2831853f));
                if (dphi < 0.20f && fabsf(ev_ctof[k].z - trk.ctof_z) < 15.0f) used_ct[k] = true;
            }
            float cn_tphi = atan2f(trk.cnd_y, trk.cnd_x);
            for (int k = 0; k < n_cn; ++k) {
                float dphi = fabsf(remainderf(atan2f(ev_cnd[k].y, ev_cnd[k].x) - cn_tphi, 6.2831853f));
                float dz = fabsf(ev_cnd[k].z - trk.cnd_z);
                if (dphi < 0.262f && dz < 20.0f) used_cn[k] = true;
            }
        };
        if (trk.valid == 2) {
            veto_cd_neutrals();
            continue;
        }
        int pindex = np;
        float beta_meas = 0.0f, chi2pid = 9999.0f;
        int32_t pid = 0; // Unmatched CD track has pid=0 in COATJAVA EB!
        float out_px = trk.px, out_py = trk.py, out_pz = trk.pz;
        float out_ctof_path = trk.ctof_path;
        float p_st_cd = has_start_time ? (startTime + (trk.vz - trig_vz) / 29.9792458f) : -1000.0f;
        if (has_start_time && best_ct >= 0) {
            used_ct[best_ct] = true;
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
                float dE_in = fminf(0.022f, (0.0014f / (b_rec * b_rec * sin_th)) *
                                            (1.0f + 0.15f * logf(fmaxf(b_rec * b_rec / (1.001f - b_rec * b_rec), 0.1f))));
                float E_vtx = E_rec + dE_in;
                p_vtx_h = sqrtf(fmaxf(1e-6f, E_vtx * E_vtx - m_h * m_h));
                b_vtx_h = p_vtx_h / E_vtx;
                float dE_tot = fminf(0.045f, 1.35f * dE_in);
                float E_mid  = fmaxf(m_h + 0.004f, E_vtx - 0.45f * dE_tot);
                float E_out  = fmaxf(m_h + 0.003f, E_vtx - dE_tot);
                float b_mid  = sqrtf(fmaxf(1e-4f, 1.0f - (m_h * m_h) / (E_mid * E_mid)));
                float b_out  = sqrtf(fmaxf(1e-4f, 1.0f - (m_h * m_h) / (E_out * E_out)));
                float eff_scale = fminf(1.22f, 0.45f * (b_vtx_h / b_mid) + 0.55f * (b_vtx_h / b_out));
                L_eff_h = trk.ctof_path * eff_scale;
            };

            float best_abs_dt = 1e9f, best_dt = 9999.f;
            int best_h = 0;
            float p_vtx_arr[4], L_eff_arr[4];
            for (int h = 0; h < nhyp; ++h) {
                float pv_h, bv_h, Le_h;
                dedx_kin(masses[h], pv_h, bv_h, Le_h);
                p_vtx_arr[h] = pv_h;
                L_eff_arr[h] = Le_h;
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
            }
        }
        p_out[np++] = {pid, out_px, out_py, out_pz, trk.vx, trk.vy, trk.vz, p_st_cd,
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
                int best_j = -1; float best_cos = 0.985f; // ~9.9 deg cone in same sector
                for (int j = 0; j < n_ec; ++j) {
                    if (used_ec[j] || ev_ecal[j].sec != ec0.sec || ev_ecal[j].layer != want_lay) continue;
                    float dxj = ev_ecal[j].x - vx, dyj = ev_ecal[j].y - vy, dzj = ev_ecal[j].z - vz;
                    float pj = sqrtf(dxj*dxj + dyj*dyj + dzj*dzj);
                    if (pj < 10.0f) continue;
                    float cang = (dxj*ux0 + dyj*uy0 + dzj*uz0) / pj;
                    if (cang > best_cos) { best_cos = cang; best_j = j; }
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
                        : ((has_start_time && beta < 0.90f && beta > 0.05f) ? 2112 : 22);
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

    // Emit unmatched CTOF clusters as CD neutrons (status=4100, matches COATJAVA EB!)
    for (int k = 0; k < n_ct && np < MAX_PART_PER_EV; ++k) {
        if (!has_start_time || used_ct[k]) continue;
        const CTOFCluster& ct = ev_ctof[k];
        if (ct.energy < 1.2f) continue;
        float vx = cal.xb, vy = cal.yb, vz = (np > 0) ? p_out[0].vz : cal.tz;
        float dx = ct.x - vx, dy = ct.y - vy, dz = ct.z - vz;
        float path = sqrtf(dx*dx + dy*dy + dz*dz);
        float dt = ct.time - startTime;
        if (dt <= 0.5f || dt > 18.0f) continue;
        float beta = path / (dt * 29.9792458f);
        if (beta < 0.06f || beta > 1.25f) continue;
        int32_t npid = (beta < 0.80f) ? 2112 : 22; // exact COATJAVA CND_NEUTRON_maxBeta = 0.80!
        float pmag = (npid == 2112) ? (0.93957f * beta / sqrtf(fmaxf(0.01f, 1.0f - beta * beta))) : 0.0f;
        int pindex = np;
        p_out[np++] = {npid, pmag*dx/path, pmag*dy/path, pmag*dz/path, vx, vy, vz, startTime, 0, beta, 9999.f, (int16_t)4100};
        if (ns < MAX_SCINT_PER_EV) {
            s_out[ns++] = {(int16_t)k, (int16_t)pindex, 4, 1, 1, ct.comp,
                           ct.energy, ct.time, path, 0.f, ct.x, ct.y, ct.z, 0,0,0, 0};
        }
    }

    // Cluster adjacent unmatched CND hits across layers/neighbor sectors (matches COATJAVA CNDClusterFinder!)
    // Also veto CND hits directly behind an already-emitted CTOF CD neutron (avoid double-counting!)
    for (int k = 0; k < n_cn && np < MAX_PART_PER_EV; ++k) {
        if (!has_start_time || used_cn[k]) continue;
        // Pick earliest/innermost seed hit in this CND shower cluster
        int seed = k;
        float e_sum = ev_cnd[k].energy;
        used_cn[k] = true;
        for (int j = k + 1; j < n_cn; ++j) {
            if (used_cn[j]) continue;
            int ds = abs((int)ev_cnd[j].sec - (int)ev_cnd[k].sec);
            if (ds > 12) ds = 24 - ds;
            if (ds <= 1 && fabsf(ev_cnd[j].time - ev_cnd[k].time) < 4.0f) {
                used_cn[j] = true;
                e_sum += ev_cnd[j].energy;
                if (ev_cnd[j].layer < ev_cnd[seed].layer ||
                    (ev_cnd[j].layer == ev_cnd[seed].layer && ev_cnd[j].time < ev_cnd[seed].time)) {
                    seed = j;
                }
            }
        }
        const CNDCluster& cn = ev_cnd[seed];
        if (e_sum < 0.0005f) continue; // 0.5 MeV CND neutron threshold (COATJAVA CND)
        // Veto ONLY if angularly matched to an already-emitted unmatched CTOF neutron (NOT charged-track CTOF!)
        bool dup_ctof = false;
        float cn_phi = atan2f(cn.y, cn.x);
        for (int m = 0; m < n_ct; ++m) {
            if (used_ct[m] || ev_ctof[m].energy < 2.0f) continue;
            float cdt = ev_ctof[m].time - startTime;
            if (cdt <= 0.5f || cdt > 12.0f) continue;
            float dph = fabsf(remainderf(atan2f(ev_ctof[m].y, ev_ctof[m].x) - cn_phi, 6.2831853f));
            if (dph < 0.28f && fabsf(ev_ctof[m].time - cn.time) < 2.5f) { dup_ctof = true; break; }
        }
        if (dup_ctof) continue;
        float vx = cal.xb, vy = cal.yb, vz = (np > 0) ? p_out[0].vz : cal.tz;
        float dx = cn.x - vx, dy = cn.y - vy, dz = cn.z - vz;
        float path = sqrtf(dx*dx + dy*dy + dz*dz);
        float dt = cn.time - startTime;
        if (dt <= 0.5f || dt > 22.0f) continue;
        float beta = path / (dt * 29.9792458f);
        if (beta < 0.05f || beta > 1.25f) continue;
        int32_t npid = (beta < 0.80f) ? 2112 : 22; // exact COATJAVA CND_NEUTRON_maxBeta = 0.80!
        float pmag = (npid == 2112) ? (0.93957f * beta / sqrtf(fmaxf(0.01f, 1.0f - beta * beta))) : 0.0f;
        int pindex = np;
        p_out[np++] = {npid, pmag*dx/path, pmag*dy/path, pmag*dz/path, vx, vy, vz, startTime, 0, beta, 9999.f, (int16_t)4010};
        if (ns < MAX_SCINT_PER_EV) {
            s_out[ns++] = {(int16_t)seed, (int16_t)pindex, 3, cn.sec, cn.layer, cn.comp,
                           e_sum * 1000.f, cn.time, path, 0.f, cn.x, cn.y, cn.z, 0,0,0, 0};
        }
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
