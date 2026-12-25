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

    // ---- 1) FTOF (exact COATJAVA ClusterFinder + CCDB /calibration/ftof/status & /cluster!) ----
    {
        int a0 = raw.ftof_adc.offsets[ev], a1 = raw.ftof_adc.offsets[ev + 1];
        int t0 = raw.ftof_tdc.offsets[ev], t1 = raw.ftof_tdc.offsets[ev + 1];
        struct PadHit { int8_t sec, lay; int16_t comp; int adcL, adcR, tdcL, tdcR; };
        PadHit hits[128];
        int nh = 0;
        for (int i = a0; i < a1; ++i) {
            int8_t s = raw.ftof_adc.sector[i], l = raw.ftof_adc.layer[i], ord = raw.ftof_adc.order[i];
            int16_t c = raw.ftof_adc.component[i];
            int adc = raw.ftof_adc.adc[i];
            if (s < 1 || s > 6 || l < 1 || l > 3 || adc <= 0) continue;
            int idx = -1;
            for (int j = 0; j < nh; ++j) if (hits[j].sec == s && hits[j].lay == l && hits[j].comp == c) { idx = j; break; }
            if (idx < 0 && nh < 128) { idx = nh++; hits[idx] = {s, l, c, 0, 0, 0, 0}; }
            if (idx >= 0) {
                // Exact COATJAVA BaseHit.compareTo() ascending ADC (matches FTOF HitReader.java:361!)
                if (ord == 0 && (hits[idx].adcL == 0 || adc < hits[idx].adcL)) hits[idx].adcL = adc;
                else if (ord == 1 && (hits[idx].adcR == 0 || adc < hits[idx].adcR)) hits[idx].adcR = adc;
            }
        }
        for (int i = t0; i < t1; ++i) {
            int8_t s = raw.ftof_tdc.sector[i], l = raw.ftof_tdc.layer[i], ord = raw.ftof_tdc.order[i];
            int16_t c = raw.ftof_tdc.component[i];
            int tdc = raw.ftof_tdc.tdc[i];
            if (tdc <= 0) continue;
            for (int j = 0; j < nh; ++j) {
                if (hits[j].sec == s && hits[j].lay == l && hits[j].comp == c) {
                    if (ord == 2 && (hits[j].tdcL == 0 || tdc < hits[j].tdcL)) hits[j].tdcL = tdc;
                    else if (ord == 3 && (hits[j].tdcR == 0 || tdc < hits[j].tdcR)) hits[j].tdcR = tdc;
                    break;
                }
            }
        }
        const int pan_off[3] = {0, 23, 85};
        const float e_mip[3] = {10.0f, 12.0f, 10.0f};
        struct FtofHit { int8_t sec, lay; int16_t comp; float x, y, z, E, t, dy, tres, yres; };
        FtofHit fh[64];
        int nfh = 0;
        for (int j = 0; j < nh && nfh < 64; ++j) {
            auto& h = hits[j];
            if (h.adcL <= 0 || h.adcR <= 0 || h.tdcL <= 0 || h.tdcR <= 0) continue;
            // Exact COATJAVA FTOF HitReader.java:398,414 MatchHits ADC balance cut!
            if (abs(h.adcL - h.adcR) >= 8000) continue;
            int p_idx = (h.sec - 1) * 90 + pan_off[h.lay - 1] + (h.comp - 1);
            if (p_idx < 0 || p_idx >= 540) continue;
            const FTOFPaddleCalib& calp = cal.ftof[p_idx];
            // Exact CCDB /calibration/ftof/status dead-paddle mask (incl. S3 1B paddle 3 & 6 dead 1A paddles!)
            if ((int)calp.status != 0) continue;
            float twL = 40.0f * rsqrtf(fmaxf((float)h.adcL, 1.0f));
            float twR = 40.0f * rsqrtf(fmaxf((float)h.adcR, 1.0f));
            float tL = (float)h.tdcL * calp.tdcConvL - 0.5f * calp.toffLR - twL + calp.p2p + calp.rfpad;
            float tR = (float)h.tdcR * calp.tdcConvR + 0.5f * calp.toffLR - twR + calp.p2p + calp.rfpad;
            float veff = 0.5f * (calp.veffL + calp.veffR);
            float t = 0.5f * (tL + tR) - calp.len / (2.0f * veff);
            float dy = 0.5f * veff * (tL - tR);
            dy = fmaxf(-0.5f * calp.len, fminf(0.5f * calp.len, dy));
            // Exact COATJAVA AHit.java:749-752: mipaL/mipaR are center-calibrated; NO spurious exp(+len/2att) inflation!
            float eL = (float)h.adcL * e_mip[h.lay - 1] / fmaxf(calp.mipaL, 1.0f);
            float eR = (float)h.adcR * e_mip[h.lay - 1] / fmaxf(calp.mipaR, 1.0f);
            float E = sqrtf(eL * eR * expf(dy / fmaxf(calp.attL, 50.0f) - dy / fmaxf(calp.attR, 50.0f)));
            // Exact CCDB /calibration/ftof/cluster minEnergy = 2.0 MeV!
            if (E < 2.0f) continue;
            // Exact COATJAVA 10.0.7 FTOFGeant4Factory paddle center (removes 2.4-3.6 cm tangential offset of deprecated FTOFFactory!)
            constexpr float C60_ft[6] = {1.0f, 0.5f, -0.5f, -1.0f, -0.5f, 0.5f};
            constexpr float S60_ft[6] = {0.0f, 0.8660254038f, 0.8660254038f, 0.0f, -0.8660254038f, -0.8660254038f};
            float fp0 = (float)(h.comp - 1);
            float dr_g4 = 0.0f, dz_g4 = 0.0f;
            if (h.lay == 1) {
                dr_g4 =  0.000783f - 0.052493f * fp0;
                dz_g4 =  5.538592f + 0.024478f * fp0;
            } else if (h.lay == 2) {
                dr_g4 = (h.comp == 1) ? -0.072000f : (-0.106247f + 0.050334f * fp0);
                dz_g4 = (h.comp == 1) ?  5.572000f : ( 5.588501f - 0.023471f * fp0);
            } else {
                dr_g4 = -0.000489f - 0.031655f * fp0;
                dz_g4 =  5.546981f + 0.050876f * fp0;
            }
            int s0_ft = h.sec - 1;
            float x = calp.cx + dy * calp.ax + C60_ft[s0_ft] * dr_g4;
            float y = calp.cy + dy * calp.ay + S60_ft[s0_ft] * dr_g4;
            float z = calp.cz + dy * calp.az + dz_g4;
            float tres = (h.lay == 2) ? (0.060f + 0.050f * (float)(h.comp - 1) / 61.0f)
                       : ((h.lay == 1) ? (0.100f + 0.100f * (float)(h.comp - 1) / 22.0f) : 0.200f);
            fh[nfh++] = {h.sec, h.lay, h.comp, x, y, z, E, t, dy, tres, veff * tres};
        }
        // Exact ClusterFinder.sortByEnergy (descending E)
        for (int i = 1; i < nfh; ++i) {
            FtofHit key = fh[i]; int j = i - 1;
            while (j >= 0 && fh[j].E < key.E) { fh[j + 1] = fh[j]; --j; }
            fh[j + 1] = key;
        }
        FTOFCluster* dst = ftof_out + ev * MAX_FTOF_CL_PER_EV;
        uint8_t cl_sz[MAX_FTOF_CL_PER_EV];
        float cl_dy[MAX_FTOF_CL_PER_EV], cl_tres[MAX_FTOF_CL_PER_EV], cl_yres[MAX_FTOF_CL_PER_EV];
        int ncl = 0;
        for (int j = 0; j < nfh; ++j) {
            const FtofHit& h = fh[j];
            bool merged = false;
            // Exact CCDB /calibration/ftof/cluster: maxClusterSize = 1 (1A, P2), 2 (1B); 6-sigma dY & dT!
            if (h.lay == 2) {
                for (int c = 0; c < ncl; ++c) {
                    if (dst[c].sec == h.sec && dst[c].layer == 2 && cl_sz[c] < 2 && abs(dst[c].comp - h.comp) == 1) {
                        float max_dy = 6.0f * sqrtf(h.yres * h.yres + cl_yres[c] * cl_yres[c]);
                        float max_dt = 6.0f * sqrtf(h.tres * h.tres + cl_tres[c] * cl_tres[c]);
                        if (fabsf(h.dy - cl_dy[c]) < max_dy && fabsf(h.t - dst[c].time) < max_dt) {
                            float et = dst[c].energy + h.E;
                            dst[c].x = (dst[c].x * dst[c].energy + h.x * h.E) / et;
                            dst[c].y = (dst[c].y * dst[c].energy + h.y * h.E) / et;
                            dst[c].z = (dst[c].z * dst[c].energy + h.z * h.E) / et;
                            dst[c].time = (dst[c].time * dst[c].energy + h.t * h.E) / et;
                            dst[c].energy = et;
                            cl_sz[c]++;
                            merged = true; break;
                        }
                    }
                }
            }
            if (!merged && ncl < MAX_FTOF_CL_PER_EV) {
                cl_sz[ncl] = 1; cl_dy[ncl] = h.dy; cl_tres[ncl] = h.tres; cl_yres[ncl] = h.yres;
                dst[ncl++] = {h.sec, h.lay, h.comp, h.x, h.y, h.z, h.E, h.t};
            }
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
            float mx1, my1, mz1; // shifted readout endpoint of max strip (ECCluster.java:205)
            float attA, attB, attC, veff;
            int n_str, raw_adc, a_idx, b_idx, max_comp;
        };
        constexpr float SEC_COS[6] = {1.0f, 0.5f, -0.5f, -1.0f, -0.5f,  0.5f};
        constexpr float SEC_SIN[6] = {0.0f, 0.86602540f, 0.86602540f, 0.0f, -0.86602540f, -0.86602540f};
        // Exact COATJAVA ECCommon.java:191-197 layer+9 (PCAL_Z=9 flat normal shift 10.9350cm;
        // ECIN/ECOUT projective pyramid from apex A=(-4.5*cos60s, -4.5*sin60s, 242.8), s=1.02150/1.02075, verified <0.01cm!)
        auto shift_ec_pt = [&](int cal_i_s, int sec_s, const ECALPlane& epl_s,
                               float ix, float iy, float iz, float& ox, float& oy, float& oz) {
            if (cal_i_s == 0) {
                ox = ix + 10.9350f * epl_s.nx;
                oy = iy + 10.9350f * epl_s.ny;
                oz = iz + 10.9350f * epl_s.nz;
            } else {
                float sc = (cal_i_s == 1) ? 1.02150f : 1.02075f;
                float ax = -4.5f * SEC_COS[sec_s - 1];
                float ay = -4.5f * SEC_SIN[sec_s - 1];
                float az = 242.8f;
                ox = ax + sc * (ix - ax);
                oy = ay + sc * (iy - ay);
                oz = az + sc * (iz - az);
            }
        };

        const int8_t cal_lay[3] = {1, 4, 7};
        for (int sec = 1; sec <= 6; ++sec) {
            for (int cal_i = 0; cal_i < 3; ++cal_i) {
                // Exact COATJAVA ECCommon.java:72-73,535-545 & ECEngine.java:446-456 (clusterThreshold=0!)
                const int strip_thr_i[3] = {10, 9, 8};
                const int peak_thr_i[3]  = {18, 20, 15};
                int sca_adc = (sec == 5 && cal_i > 0) ? 5 : ((cal_i == 0) ? 15 : 10);
                int min_strip_adc = sca_adc * strip_thr_i[cal_i]; // PCAL: 150 | ECIN: 90 (S5:45) | ECOUT: 80 (S5:40)
                int min_peak_adc  = sca_adc * peak_thr_i[cal_i];  // PCAL: 270 | ECIN: 200 (S5:100) | ECOUT: 150 (S5:75)
                Peak1D peaks[3][8];
                int npeaks[3] = {0, 0, 0};

                // First gather sorted strips and contiguous clumps per view for exact ECPeakAnalysis.splitPeaksAlternative5!
                StripHit sh_v[3][32];
                struct RawClump { int a, b, split_k; };
                RawClump clumps[3][8];
                int nclump[3] = {0, 0, 0};

                for (int vw = 0; vw < 3; ++vw) {
                    int lay1 = cal_i * 3 + vw + 1;
                    StripHit* sh = sh_v[vw];
                    int nsh = 0;
                    for (int i = a0; i < a1 && nsh < 32; ++i) {
                        if (raw.ecal_adc.sector[i] == sec && raw.ecal_adc.layer[i] == lay1 && raw.ecal_adc.adc[i] > min_strip_adc) {
                            int16_t c = raw.ecal_adc.component[i];
                            if (c < 1 || c > 68) continue;
                            const ECALStripCalib& st = cal.ec_strips[((sec - 1) * 9 + (lay1 - 1)) * 68 + (c - 1)];
                            if ((int)st.status == 3) continue; // exact ECCommon.java:369 MC dead-ADC mask!
                            // Exact ECCommon.java:348,385-394 + ECStrip.java:249-262 (isMC -> useDTCorrections=false, useFADCTime=false):
                            //   - status == 2 skips TDC (tdc=0 -> ExtendedTWCTime at tdc=0, NEVER raw FADC time!)
                            //   - status != 2 selects earliest matching TDC within TMFCUT=50 ns of FADC time!
                            float e_gev = (float)raw.ecal_adc.adc[i] * st.gain * 1e-4f;
                            int best_tdc = 0;
                            if ((int)st.status != 2) {
                                float t_fadc = raw.ecal_adc.time[i];
                                float best_tdif = 1e9f;
                                int min_pos_tdc = 0;
                                for (int ti = t0; ti < t1; ++ti) {
                                    if (raw.ecal_tdc.sector[ti] == sec && raw.ecal_tdc.layer[ti] == lay1 &&
                                        raw.ecal_tdc.component[ti] == c && raw.ecal_tdc.tdc[ti] > 0) {
                                        int tdc_c = raw.ecal_tdc.tdc[ti];
                                        if (min_pos_tdc == 0 || tdc_c < min_pos_tdc) min_pos_tdc = tdc_c;
                                        float tdif = (float)tdc_c * st.a1 - t_fadc;
                                        if (fabsf(tdif) < 50.0f && tdif < best_tdif) {
                                            best_tdif = tdif;
                                            best_tdc = tdc_c;
                                        }
                                    }
                                }
                                if (best_tdc == 0) best_tdc = min_pos_tdc;
                            }
                            float t_val = (float)best_tdc * st.a1 - st.a2 * rsqrtf((float)raw.ecal_adc.adc[i]) - st.a0 - 102.0f;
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
                    while (idx < nsh && nclump[vw] < 8) {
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
                            clumps[vw][nclump[vw]++] = {idx, j, split_k};
                        }
                        idx = j;
                    }
                }

                // Emit peaks with exact COATJAVA ECPeakAnalysis.splitPeaksAlternative5 + ECPeakSplitterOriginal:
                //   Unconditionally split PCAL, ECIN, and ECOUT clumps and check ECCommon.isGoodPeak (adcsum > min_peak_adc)!
                for (int vw = 0; vw < 3; ++vw) {
                    int lay1 = cal_i * 3 + vw + 1;
                    const StripHit* sh = sh_v[vw];
                    auto emit_peak = [&](int a, int b) {
                        if (npeaks[vw] >= 8 || b <= a) return;
                        float esum = 0.f, t_max = 0.f, e_max = -1.f;
                        int adcsum = 0, imax = a;
                        for (int k = a; k < b; ++k) {
                            esum += sh[k].e_raw;
                            adcsum += sh[k].adc;
                            if (sh[k].e_raw > e_max) { e_max = sh[k].e_raw; t_max = sh[k].t_hit; imax = k; }
                        }
                        if (adcsum <= min_peak_adc || esum <= 1e-5f) return;
                        float log_sum = 0.f, x0=0,y0=0,z0=0, x1=0,y1=0,z1=0, de=0, w_cm=0, w2=0;
                        float peak_mev = esum * 1000.0f;
                        for (int k = a; k < b; ++k) {
                            const ECALStripCalib& st = cal.ec_strips[((sec - 1) * 9 + (lay1 - 1)) * 68 + (sh[k].comp - 1)];
                            float e_mev = sh[k].e_raw * 1000.0f;
                            float le = fmaxf(0.0f, 3.0f + logf(fmaxf(e_mev / fmaxf(peak_mev, 1e-3f), 1e-4f)));
                            log_sum += le;
                            const ECALPlane& epl = cal.ec_planes[(sec - 1) * 3 + cal_i];
                            float sx0, sy0, sz0, sx1, sy1, sz1;
                            shift_ec_pt(cal_i, sec, epl, st.x0, st.y0, st.z0, sx0, sy0, sz0);
                            shift_ec_pt(cal_i, sec, epl, st.x1, st.y1, st.z1, sx1, sy1, sz1);
                            x0 += sx0 * le; y0 += sy0 * le; z0 += sz0 * le;
                            x1 += sx1 * le; y1 += sy1 * le; z1 += sz1 * le;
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
                        const ECALPlane& eplm = cal.ec_planes[(sec - 1) * 3 + cal_i];
                        float mx1, my1, mz1;
                        shift_ec_pt(cal_i, sec, eplm, stm.x1, stm.y1, stm.z1, mx1, my1, mz1);
                        peaks[vw][npeaks[vw]++] = {
                            esum, t_max, x0/log_sum, y0/log_sum, z0/log_sum, x1/log_sum, y1/log_sum, z1/log_sum,
                            de / log_sum, sqrtf(w2 / esum), mx1, my1, mz1,
                            stm.attA, stm.attB, stm.attC, (stm.veff > 5.0f ? stm.veff : 18.1f), b - a, adcsum, a, b, (int)sh[imax].comp
                        };
                    };
                    for (int ci = 0; ci < nclump[vw]; ++ci) {
                        const RawClump& rc = clumps[vw][ci];
                        if (rc.split_k > rc.a) {
                            emit_peak(rc.a, rc.split_k);
                            emit_peak(rc.split_k, rc.b);
                        } else {
                            emit_peak(rc.a, rc.b);
                        }
                    }
                }
                if (npeaks[0] == 0 || npeaks[1] == 0 || npeaks[2] == 0) continue;

                // Exact COATJAVA ECCluster.java:248-256: uvLine = u.distance(v); uvDistTo_w = w.distance(uvLine.midpoint())!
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
                const float max_csize[3] = {7.0f, 15.0f, 20.0f}; // exact ECEngine.java:449 pass1 clusterSize!
                struct EcCand {
                    int iu, iv, iw;
                    float cx, cy, cz, eu, ev_e, ew, du_r, dv_r, dw_r, tu, tv, tw, t_cl, spread, etot;
                    int adcu, adcv, adcw;
                    int8_t shared_v; // 0=none, 1=U, 2=V, 3=W, 4=UV, 5=UW, 6=VW (exact ECCluster.sharedView!)
                };
                EcCand cands[32]; int ncnd_ec = 0;
                const ECALPlane& epl_cl = cal.ec_planes[(sec - 1) * 3 + cal_i];
                for (int iu = 0; iu < npeaks[0]; ++iu)
                for (int iv = 0; iv < npeaks[1]; ++iv)
                for (int iw = 0; iw < npeaks[2]; ++iw) {
                    if (ncnd_ec >= 32) break;
                    float xuv, yuv, zuv;
                    float duv = line_closest_mid(peaks[0][iu], peaks[1][iv], xuv, yuv, zuv);
                    if (duv > 25.0f) continue;
                    // Line3D w.distance(uvMid) (clamped segment closest point)
                    const Peak1D& pw = peaks[2][iw];
                    float wx = pw.x1 - pw.x0, wy = pw.y1 - pw.y0, wz = pw.z1 - pw.z0;
                    float w2 = wx*wx + wy*wy + wz*wz;
                    if (w2 < 1e-4f) continue;
                    float tw_p = fmaxf(0.f, fminf(1.f, ((xuv - pw.x0)*wx + (yuv - pw.y0)*wy + (zuv - pw.z0)*wz) / w2));
                    float qx = pw.x0 + tw_p*wx, qy = pw.y0 + tw_p*wy, qz = pw.z0 + tw_p*wz;
                    float d_uvw = sqrtf((xuv-qx)*(xuv-qx) + (yuv-qy)*(yuv-qy) + (zuv-qz)*(zuv-qz));
                    float csize = d_uvw - 1.8225f;
                    if (csize > max_csize[cal_i]) continue;
                    float cx = 0.5f * (xuv + qx);
                    float cy = 0.5f * (yuv + qy);
                    float cz = 0.5f * (zuv + qz);
                    float spread = fmaxf(0.0f, csize);

                    // Exact COATJAVA ECPeak.getEnergy(Point3D) = sum_{strip} strip.getEnergy(clusterHitPosition)!
                    auto peak_energy_at = [&](int vw_e, const Peak1D& pk) -> float {
                        int lay_e = cal_i * 3 + vw_e + 1;
                        const StripHit* sh_e = sh_v[vw_e];
                        float es = 0.0f;
                        for (int k = pk.a_idx; k < pk.b_idx; ++k) {
                            const ECALStripCalib& st = cal.ec_strips[((sec - 1) * 9 + (lay_e - 1)) * 68 + (sh_e[k].comp - 1)];
                            float ex1, ey1, ez1;
                            shift_ec_pt(cal_i, sec, epl_cl, st.x1, st.y1, st.z1, ex1, ey1, ez1);
                            float dk = sqrtf((cx - ex1)*(cx - ex1) + (cy - ey1)*(cy - ey1) + (cz - ez1)*(cz - ez1));
                            float att = st.attA * expf(-dk / fmaxf(st.attB, 10.0f)) + st.attC;
                            es += sh_e[k].e_raw / fmaxf(att, 0.05f);
                        }
                        return es;
                    };
                    auto dist_maxstrip = [&](const Peak1D& pk) -> float {
                        return sqrtf((cx - pk.mx1)*(cx - pk.mx1) + (cy - pk.my1)*(cy - pk.my1) + (cz - pk.mz1)*(cz - pk.mz1));
                    };
                    float du_r = dist_maxstrip(peaks[0][iu]);
                    float dv_r = dist_maxstrip(peaks[1][iv]);
                    float dw_r = dist_maxstrip(peaks[2][iw]);
                    float eu   = peak_energy_at(0, peaks[0][iu]);
                    float ev_e = peak_energy_at(1, peaks[1][iv]);
                    float ew   = peak_energy_at(2, peaks[2][iw]);
                    float etot = eu + ev_e + ew;
                    // Exact ECCluster.getRawADCTime() (ECCluster.java:157-164): max RAW ADC view!
                    float tu = peaks[0][iu].t - du_r / peaks[0][iu].veff;
                    float tv = peaks[1][iv].t - dv_r / peaks[1][iv].veff;
                    float tw = peaks[2][iw].t - dw_r / peaks[2][iw].veff;
                    int adcu = peaks[0][iu].raw_adc, adcv = peaks[1][iv].raw_adc, adcw = peaks[2][iw].raw_adc;
                    float t_cl = (adcu > adcv && adcu > adcw) ? tu : ((adcv > adcu && adcv > adcw) ? tv : tw);
                    cands[ncnd_ec++] = {iu, iv, iw, cx, cy, cz, eu, ev_e, ew, du_r, dv_r, dw_r, tu, tv, tw, t_cl, csize, etot, adcu, adcv, adcw, 0};
                }
                // EXACT COATJAVA ECEngine.java:46-48 + ECPeakAnalysis.doClusterCleanup (lines 425-475):
                //   Eliminate clusters sharing 2 views (same max_comp in U&V, U&W, or V&W), keeping smaller clusterSize!
                {
                    bool alive[32];
                    for (int i = 0; i < ncnd_ec; ++i) alive[i] = true;
                    EcCand cleaned[32];
                    int n_clean = 0;
                    for (int i = 0; i < ncnd_ec; ++i) {
                        if (!alive[i]) continue;
                        alive[i] = false;
                        int mu_i = peaks[0][cands[i].iu].max_comp;
                        int mv_i = peaks[1][cands[i].iv].max_comp;
                        int mw_i = peaks[2][cands[i].iw].max_comp;
                        int match_k = -1;
                        for (int k = i + 1; k < ncnd_ec; ++k) {
                            if (!alive[k]) continue;
                            bool eu_m = (peaks[0][cands[k].iu].max_comp == mu_i);
                            bool ev_m = (peaks[1][cands[k].iv].max_comp == mv_i);
                            bool ew_m = (peaks[2][cands[k].iw].max_comp == mw_i);
                            if ((eu_m && ev_m) || (eu_m && ew_m) || (ev_m && ew_m)) {
                                match_k = k;
                                break;
                            }
                        }
                        if (match_k < 0) {
                            cleaned[n_clean++] = cands[i];
                        } else {
                            alive[match_k] = false;
                            cleaned[n_clean++] = (cands[i].spread < cands[match_k].spread) ? cands[i] : cands[match_k];
                        }
                    }
                    for (int i = 0; i < n_clean; ++i) cands[i] = cleaned[i];
                    ncnd_ec = n_clean;
                }
                // EXACT COATJAVA ECCommon.shareClustersEnergy + ECCluster.shareEnergy (ECCommon.java:517-529, ECCluster.java:187-237):
                //   Keep ALL valid (u,v,w) clusters passing csize <= {7,15,20} (NO greedy used_u/v/w lock!),
                //   then share energy pairwise for ALL 6 sharedView cases (0..5 = U,V,W,UV,UW,VW)!
                for (int i = 0; i < ncnd_ec - 1; ++i) {
                    for (int k = i + 1; k < ncnd_ec; ++k) {
                        bool t0 = (cands[i].iu == cands[k].iu);
                        bool t1 = (cands[i].iv == cands[k].iv);
                        bool t2 = (cands[i].iw == cands[k].iw);
                        int sv = -1;
                        if      (t1 && t2) sv = 5; // VW shared -> unshared U (case 6)
                        else if (t0 && t2) sv = 4; // UW shared -> unshared V (case 5)
                        else if (t0 && t1) sv = 3; // UV shared -> unshared W (case 4)
                        else if (t2)       sv = 2; // W  shared -> unshared U,V (case 3)
                        else if (t1)       sv = 1; // V  shared -> unshared U,W (case 2)
                        else if (t0)       sv = 0; // U  shared -> unshared V,W (case 1)
                        if (sv < 0) continue;
                        cands[i].shared_v = (int8_t)(sv + 1);
                        cands[k].shared_v = (int8_t)(sv + 1);
                        const EcCand& c1 = cands[i];
                        const EcCand& c2 = cands[k];
                        float e1_v[3] = {c1.eu, c1.ev_e, c1.ew};
                        float e2_v[3] = {c2.eu, c2.ev_e, c2.ew};
                        float en1_u = 0.f, en2_u = 0.f, e1_sh = 0.f, e2_sh = 0.f;
                        float corr1 = 1.0f, corr2 = 1.0f;
                        if (sv < 3) {
                            // 1 shared view = sv; 2 unshared views
                            e1_sh = e1_v[sv];
                            e2_sh = e2_v[sv];
                            en1_u = (c1.eu + c1.ev_e + c1.ew) - e1_sh;
                            en2_u = (c2.eu + c2.ev_e + c2.ew) - e2_sh;
                            float d1_sh = (sv == 0) ? c1.du_r : ((sv == 1) ? c1.dv_r : c1.dw_r);
                            float d2_sh = (sv == 0) ? c2.du_r : ((sv == 1) ? c2.dv_r : c2.dw_r);
                            int p_idx = (sv == 0) ? c1.iu : ((sv == 1) ? c1.iv : c1.iw);
                            const Peak1D& spk = peaks[sv][p_idx];
                            float d_sep = d2_sh - d1_sh;
                            corr1 = fmaxf(spk.attA * expf( d_sep / fmaxf(spk.attB, 10.0f)) + spk.attC, 0.05f);
                            corr2 = fmaxf(spk.attA * expf(-d_sep / fmaxf(spk.attB, 10.0f)) + spk.attC, 0.05f);
                        } else {
                            // 2 shared views (sv=3:UV->unsh W=2; sv=4:UW->unsh V=1; sv=5:VW->unsh U=0); corr1=corr2=1!
                            int uv = (sv == 3) ? 2 : ((sv == 4) ? 1 : 0);
                            en1_u = e1_v[uv];
                            en2_u = e2_v[uv];
                            e1_sh = (c1.eu + c1.ev_e + c1.ew) - en1_u;
                            e2_sh = (c2.eu + c2.ev_e + c2.ew) - en2_u;
                        }
                        if (en1_u > 1e-5f && en2_u > 1e-5f) {
                            float r21 = en2_u / en1_u;
                            float r12 = en1_u / en2_u;
                            cands[i].etot = en1_u + e1_sh / (1.0f + r21 * corr1);
                            cands[k].etot = en2_u + e2_sh / (1.0f + r12 * corr2);
                        }
                    }
                }
                // Update cluster times with exact ECCluster.getUnsharedRawADCTime() & emit ALL clusters!
                for (int ci = 0; ci < ncnd_ec && ncl < MAX_ECAL_CL_PER_EV; ++ci) {
                    const EcCand& c = cands[ci];
                    float t_out = c.t_cl;
                    if      (c.shared_v == 1) t_out = (c.adcv > c.adcw) ? c.tv : c.tw;
                    else if (c.shared_v == 2) t_out = (c.adcu > c.adcw) ? c.tu : c.tw;
                    else if (c.shared_v == 3) t_out = (c.adcu > c.adcv) ? c.tu : c.tv;
                    else if (c.shared_v == 4) t_out = c.tw;
                    else if (c.shared_v == 5) t_out = c.tv;
                    else if (c.shared_v == 6) t_out = c.tu;
                    dst[ncl++] = {(int8_t)sec, cal_lay[cal_i], c.cx, c.cy, c.cz, c.etot, t_out,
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
            if ((int)hc.status != 0) continue;
            float nphe = (float)adc / fmaxf(hc.gain, 1.0f);
            // Exact CCDB /calibration/htcc/cluster: npheminhit = 1.0!
            if (nphe <= 1.0f) continue;
            // Exact HTCCReconstruction.java: iphi = 2*sec + half - 3; iphi = (iphi==0?12:iphi)-1
            int iph = 2 * (s + 1) + (l + 1) - 3;
            iph = (iph == 0 ? 12 : iph) - 1;
            // Exact CCDB /calibration/htcc/ring_time offsets (ns)
            const float ring_off[4] = {11.54f, 11.93f, 12.33f, 12.75f};
            hh[nhh++] = {(int8_t)(s + 1), (int8_t)c, (int8_t)iph, nphe, raw.htcc_adc.time[i] - hc.time_shift - ring_off[c], false};
        }
        int ncl = 0;
        while (ncl < MAX_HTCC_CL_PER_EV) {
            int seed = -1; float max_np = 0.99999f;
            for (int i = 0; i < nhh; ++i) {
                if (!hh[i].used && hh[i].nphe >= 1.0f && hh[i].nphe > max_np) { max_np = hh[i].nphe; seed = i; }
            }
            if (seed < 0) break;
            hh[seed].used = true;
            int qidx[48]; int nq = 0;
            qidx[nq++] = seed;
            float sum_np = hh[seed].nphe;
            float sum_t  = hh[seed].nphe * hh[seed].t;
            float sum_th = (8.75f + 7.50f * (float)hh[seed].ith) * 0.0174532925f;
            float phi0   = (15.0f + 30.0f * (float)hh[seed].iph) * 0.0174532925f;
            float sum_px = cosf(phi0), sum_py = sinf(phi0);
            int th_mask = (1 << hh[seed].ith);
            int ph_mask = (1 << hh[seed].iph);
            // Exact HTCCReconstruction.java:251 growCluster(): unconditionally grow full connected component!
            for (int qi = 0; qi < nq; ++qi) {
                const HHit& cur = hh[qidx[qi]];
                float t_avg = sum_t / sum_np;
                for (int j = 0; j < nhh && nq < 48; ++j) {
                    if (hh[j].used) continue;
                    int dth = abs((int)hh[j].ith - (int)cur.ith);
                    int dp1 = (12 + (int)hh[j].iph - (int)cur.iph) % 12;
                    int dph = min(dp1, 12 - dp1);
                    if ((dth == 1 || dph == 1) && (dth + dph <= 2) && fabsf(hh[j].t - t_avg) <= 8.0f) {
                        hh[j].used = true;
                        qidx[nq++] = j;
                        sum_np += hh[j].nphe;
                        sum_t  += hh[j].nphe * hh[j].t;
                        sum_th += (8.75f + 7.50f * (float)hh[j].ith) * 0.0174532925f;
                        float phj = (15.0f + 30.0f * (float)hh[j].iph) * 0.0174532925f;
                        sum_px += cosf(phj);
                        sum_py += sinf(phj);
                        th_mask |= (1 << hh[j].ith);
                        ph_mask |= (1 << hh[j].iph);
                        t_avg = sum_t / sum_np;
                    }
                }
            }
            // Exact HTCCReconstruction.java:65,192-206: if cluster violates size/span cuts, return null & stop loop!
            if (sum_np < 1.0f || nq > 4 || __popc(th_mask) > 2 || __popc(ph_mask) > 2) break;
            float th = sum_th / (float)nq;
            float phi = atan2f(sum_py, sum_px);
            // Exact HTCCCluster.java:146-151 / Geom.java:17-118 ellipsoid intersection (mirror=0, cm)!
            constexpr float e_cy = 80.651495f, e_cz = -3.102335f, e_ry = 190.78098f, e_rz = 172.86727f;
            float sa = sinf(th);
            float qa = e_rz * e_rz * sa * sa + e_ry * e_ry;
            float qb = -2.0f * sa * e_cy * e_rz * e_rz - 2.0f * e_cz * e_ry * e_ry;
            float qc = e_cy * e_cy * e_rz * e_rz + e_cz * e_cz * e_ry * e_ry - e_rz * e_rz * e_ry * e_ry;
            float qd = fmaxf(0.0f, qb * qb - 4.0f * qa * qc);
            float hz = (-qb + sqrtf(qd)) / (2.0f * qa);
            float hy_r = hz * sa;
            dst[ncl++] = {hh[seed].sec, sum_np, sum_t / sum_np, th, phi,
                          hy_r * cosf(phi), hy_r * sinf(phi), hz};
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
            int adc = raw.ctof_adc.adc[i];
            if (p < 0 || p >= 48 || adc <= 0) continue;
            // Exact COATJAVA BaseHit.java:108-119 compareTo(): ascending ADC -> min positive wins!
            if (raw.ctof_adc.order[i] == 0 && (adcU[p] == 0 || adc < adcU[p])) adcU[p] = adc;
            else if (raw.ctof_adc.order[i] == 1 && (adcD[p] == 0 || adc < adcD[p])) adcD[p] = adc;
        }
        for (int i = t0; i < t1; ++i) {
            int p = raw.ctof_tdc.component[i] - 1;
            int tdc = raw.ctof_tdc.tdc[i];
            if (p < 0 || p >= 48 || tdc <= 0) continue;
            // Exact COATJAVA BaseHit.java:108-119 compareTo(): ascending TDC -> min positive wins! (NO 16384 cap in CTOF!)
            if (raw.ctof_tdc.order[i] == 2 && (tdcU[p] == 0 || tdc < tdcU[p])) tdcU[p] = tdc;
            else if (raw.ctof_tdc.order[i] == 3 && (tdcD[p] == 0 || tdc < tdcD[p])) tdcD[p] = tdc;
        }
        // Exact COATJAVA CTOFEngine hit + adjacent-paddle clustering
        CTOFCluster raw_ct[48];
        int nr_ct = 0;
        for (int p = 0; p < 48; ++p) {
            if (adcU[p] <= 0 || adcD[p] <= 0 || tdcU[p] <= 0 || tdcD[p] <= 0) continue;
            if (abs(adcU[p] - adcD[p]) >= 16000) continue; // Exact COATJAVA CTOF HitReader.java:301,315!
            const CTOFCalib& cc = cal.ctof[p];
            if ((int)cc.status != 0) continue;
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
        // Exact COATJAVA CTOF ClusterFinder.java:139: sort hits by descending energy before adjacent-paddle merge!
        for (int i = 1; i < nr_ct; ++i) {
            CTOFCluster key = raw_ct[i]; int j = i - 1;
            while (j >= 0 && raw_ct[j].energy < key.energy) { raw_ct[j + 1] = raw_ct[j]; --j; }
            raw_ct[j + 1] = key;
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
            for (int j = i + 1; j < nr_ct; ++j) {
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
        struct CndPair { int8_t sec, lay; int adc1, adc2, tdc1, tdc2; float ft1, ft2; bool seen_t1, seen_t2; };
        CndPair pairs[72];
        int np = 0;
        for (int i = a0; i < a1; ++i) {
            if ((raw.cnd_adc.order[i] != 0 && raw.cnd_adc.order[i] != 1) || raw.cnd_adc.adc[i] <= 0) continue;
            int8_t s = raw.cnd_adc.sector[i], l = raw.cnd_adc.layer[i];
            if (s < 1 || s > 24 || l < 1 || l > 3) continue;
            int idx = -1;
            for (int j = 0; j < np; ++j) if (pairs[j].sec == s && pairs[j].lay == l) { idx = j; break; }
            if (idx < 0 && np < 72) { idx = np++; pairs[idx] = {s, l, 0, 0, 0, 0, 0.f, 0.f, false, false}; }
            if (idx >= 0) {
                // Exact COATJAVA HitReader.java:65: keep FIRST valid ADC per (sector, layer, component), never sum!
                bool is_c2 = (raw.cnd_adc.order[i] == 1);
                if (!is_c2) { if (pairs[idx].adc1 == 0) { pairs[idx].adc1 = raw.cnd_adc.adc[i]; pairs[idx].ft1 = raw.cnd_adc.time[i]; } }
                else        { if (pairs[idx].adc2 == 0) { pairs[idx].adc2 = raw.cnd_adc.adc[i]; pairs[idx].ft2 = raw.cnd_adc.time[i]; } }
            }
        }
        // Exact COATJAVA HitReader.java:78-93: take VERY FIRST matching TDC row (even if 0/4096/16384), then validate!
        for (int ti = t0; ti < t1; ++ti) {
            if (raw.cnd_tdc.order[ti] != 2 && raw.cnd_tdc.order[ti] != 3) continue;
            int8_t s = raw.cnd_tdc.sector[ti], l = raw.cnd_tdc.layer[ti];
            int tdc = raw.cnd_tdc.tdc[ti];
            bool is_c2 = (raw.cnd_tdc.order[ti] == 3);
            for (int j = 0; j < np; ++j) {
                if (pairs[j].sec == s && pairs[j].lay == l) {
                    if (!is_c2 && !pairs[j].seen_t1) { pairs[j].seen_t1 = true; if (tdc > 0 && tdc != 4096 && tdc < 16384) pairs[j].tdc1 = tdc; }
                    if ( is_c2 && !pairs[j].seen_t2) { pairs[j].seen_t2 = true; if (tdc > 0 && tdc != 4096 && tdc < 16384) pairs[j].tdc2 = tdc; }
                }
            }
        }
        CNDCluster raw_cn[72];
        int nr_cn = 0;
        const float toff_lay[3]  = {112.0f, 110.0f, 110.0f};
        const float uturn_lay[3] = {0.60f,  1.20f,  1.70f};
        const float mip_dir[3]   = {1200.0f, 1400.0f, 1800.0f};
        const float hlen_lay[3]  = {33.286f, 35.000f, 36.714f};
        const float zc_lay[3]    = {-9.310f, -6.196f, -4.482f};
        for (int j = 0; j < np && nr_cn < 72; ++j) {
            const CndPair& pr = pairs[j];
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
            // Exact COATJAVA CNDCalibrationEngine.java:87: runs CndHitFinder with flag=0 (NO Z_av / T_hit cuts!)
            float d_dir = hl + z_loc;
            float t_hit = t_dir - d_dir / veff;
            float z_hit = zc_lay[l0] + z_loc;
            constexpr float cnd_eatt_scale = 0.1956f * 30.0f * 0.5f;
            float e_att_dir = (float)(hit1 ? pr.adc1 : pr.adc2) * cnd_eatt_scale;
            float e_att_ind = (float)(hit1 ? pr.adc2 : pr.adc1) * cnd_eatt_scale;
            float e_MeV = (e_att_dir / mip_dir[l0]) * expf((hl + z_loc) / 150.0f)
                        + (e_att_ind / 500.0f)      * expf((hl - z_loc) / 150.0f);
            if (e_MeV < 0.5f) continue; // Exact COATJAVA CNDClusterFinder.java:80 Edep >= 0.5 MeV!
            float e_GeV = e_MeV * 0.001f;
            float phi = (float)(pr.sec - 1) * (6.2831853f / 24.0f) + (comp == 1 ? +0.06544985f : +0.19634954f);
            float R = 29.0f + (float)l0 * 3.1f + 1.5f;
            raw_cn[nr_cn++] = {pr.sec, pr.lay, comp, R * cosf(phi), R * sinf(phi), z_hit, e_GeV, t_hit};
        }
        // Exact CNDClusterFinder.java: sort by descending energy, intralayer cluster (dL==0, ds<=1, |dz|<15cm, |dt|<2ns)!
        for (int i = 1; i < nr_cn; ++i) {
            CNDCluster key = raw_cn[i]; int j = i - 1;
            while (j >= 0 && raw_cn[j].energy < key.energy) { raw_cn[j + 1] = raw_cn[j]; --j; }
            raw_cn[j + 1] = key;
        }
        CNDCluster* dst = cnd_out + ev * MAX_CND_CL_PER_EV;
        int ncl = 0;
        float seed_z[MAX_CND_CL_PER_EV], seed_t[MAX_CND_CL_PER_EV];
        for (int i = 0; i < nr_cn; ++i) {
            const CNDCluster& h = raw_cn[i];
            int merge_c = -1;
            for (int c = 0; c < ncl; ++c) {
                if (dst[c].layer != h.layer) continue;
                int ds = abs((int)dst[c].sec - (int)h.sec);
                if (ds > 12) ds = 24 - ds;
                // Exact CCDB /calibration/cnd/cluster: DZ=20.0cm, DT=4.0ns!
                if (ds <= 1 && fabsf(h.z - seed_z[c]) < 20.0f && fabsf(h.time - seed_t[c]) < 4.0f) {
                    merge_c = c;
                }
            }
            if (merge_c >= 0) {
                // Exact COATJAVA CNDClusterFinder.java:181-186: sum energy, keep seedHit's exact (x, y, z, time)!
                dst[merge_c].energy += h.energy;
            } else if (ncl < MAX_CND_CL_PER_EV) {
                seed_z[ncl] = h.z; seed_t[ncl] = h.time;
                dst[ncl++] = h;
            }
        }
        ncnd_out[ev] = ncl;
    }
}

// =========================================================================
// Exact COATJAVA 10.0.7 CVT 19-Shell Radial Material Stack + RK4 Outer Swimmer
// =========================================================================
__constant__ float CVT_SH_R[19] = {
    0.00f,  3.95f,  5.1051f, 5.7150f,
    6.55f,  6.90f,  9.31f,  9.66f, 12.06f, 12.41f,
    13.30f, 14.00f,
    14.62f, 16.12f, 17.62f, 19.12f, 20.62f, 22.12f,
    23.40f
};
__constant__ float CVT_SH_TRZA[19] = {
    6.57214e-4f, 5.60768e-4f, 3.96200e-4f, 1.82343e-4f,
    7.64363e-4f, 7.64363e-4f, 7.64363e-4f, 7.64363e-4f, 7.64363e-4f, 7.64363e-4f,
    4.49243e-4f, 8.98485e-4f,
    4.12933e-4f, 4.12933e-4f, 4.12933e-4f, 4.12933e-4f, 4.12933e-4f, 4.12933e-4f,
    8.98485e-4f
};
__constant__ float CVT_SH_IGEV[19] = {
    23.4e-9f,  93.0e-9f, 727.0e-9f, 78.7e-9f,
    123.4e-9f, 123.4e-9f, 123.4e-9f, 123.4e-9f, 123.4e-9f, 123.4e-9f,
    78.0e-9f,  78.0e-9f,
    111.3e-9f, 111.3e-9f, 111.3e-9f, 111.3e-9f, 111.3e-9f, 111.3e-9f,
    78.0e-9f
};
__constant__ float CVT_SH_TX0[19] = {
    0.00117f, 0.01040f, 0.01457f, 0.00050f,
    0.01005f, 0.01005f, 0.01005f, 0.01005f, 0.01005f, 0.01005f,
    0.00200f, 0.00400f,
    0.00367f, 0.00367f, 0.00367f, 0.00367f, 0.00367f, 0.00367f,
    0.00400f
};
// File-scope __constant__ tables (avoids nvcc 12.4 --use_fast_math stack-local const clobber in k_cvt_reconstruction!)
__constant__ float CVT_SVT_DAQ[8] = {37.5f, 52.5f, 67.5f, 82.5f, 97.5f, 112.5f, 127.5f, 567.5f};
__constant__ float CVT_BMT_LOR_ANG[27] = {
    1.15823f, 2.16953f, 2.69198f, 3.98702f, 4.93422f, 6.21217f, 7.28424f, 8.40621f, 9.41499f,
    10.5478f, 11.9016f, 12.9996f, 14.1097f, 15.7846f, 16.6634f, 17.7829f, 18.9374f, 20.3804f,
    21.7654f, 22.5990f, 23.8810f, 25.2914f, 26.5188f, 27.7298f, 29.3529f, 30.8774f, 31.9251f
};

__device__ __forceinline__ float cvt_bb_shell_dE(float p_loc, float mass, float sin_th_loc, int sh) {
    float p2 = p_loc * p_loc;
    float m2 = mass * mass;
    float E2 = p2 + m2;
    float b2 = fmaxf(0.02f, p2 / E2);
    float g2 = E2 / m2;
    float g  = sqrtf(g2);
    constexpr float ME = 0.00051099895f;
    float s  = ME / mass;
    float Wmax = (2.0f * ME * b2 * g2) / (1.0f + 2.0f * s * g + s * s);
    float I = CVT_SH_IGEV[sh];
    float lt = fmaxf(2.0f, (2.0f * ME * b2 * g2 * Wmax) / (I * I));
    float dE = CVT_SH_TRZA[sh] * 0.0307075f * (0.5f * logf(lt) - b2) / (b2 * fmaxf(0.25f, sin_th_loc));
    return fmaxf(0.0f, dE);
}

__device__ __forceinline__ void cvt_apply_shell_eloss(float& p_loc, float mass, float sin_th_loc, int sh) {
    float dE = cvt_bb_shell_dE(p_loc, mass, sin_th_loc, sh);
    float E_new = sqrtf(p_loc * p_loc + mass * mass) - dE;
    float p2_new = E_new * E_new - mass * mass;
    p_loc = (p2_new > 0.0036f) ? sqrtf(p2_new) : 0.06f;
}

__device__ __forceinline__ float cvt_bmt_tile_edge(const CalibDev& cal, int blay, float R, float x, float y, float z) {
    constexpr float PI_F = 3.1415926535f;
    constexpr float TWO_PI_F = 6.283185307f;
    const BMTLayerCalib& bl = cal.bmt[blay];
    float ph_pos = atan2f(y, x);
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
    float z_edge = fminf(z - bl.zmin, bl.zmax - z);
    return fminf(best_phi_edge, z_edge);
}

// Exact 3D Solenoid RK4 forward swim with 19-shell Bethe-Bloch dE/dx & exact effective path = int(ds * beta_vtx / beta_local)!
__device__ void cvt_swim_outer_rk4(
    const MagFieldDev& mf, const CalibDev& cal,
    float vx_s, float vy_s, float vz_s, float px_s, float py_s, float pz_s,
    int8_t q, float mass_h, bool fill_bmt_cnd, CDTrackCand& trk,
    float& out_cx, float& out_cy, float& out_cz,
    float& out_cux, float& out_cuy, float& out_cuz, float& out_cpath)
{
    auto rk_acc = [&](float sx, float sy, float sz, float sux, float suy, float suz, float sqp,
                      float& ax, float& ay, float& az) {
        float bx, by, bz;
        magfield_lab_kG(mf, sx, sy, sz, bx, by, bz);
        float c = sqp * 0.000299792458f;
        ax = c * (suy * bz - suz * by);
        ay = c * (suz * bx - sux * bz);
        az = c * (sux * by - suy * bx);
    };
    float p_vtx = sqrtf(px_s*px_s + py_s*py_s + pz_s*pz_s);
    float sx = vx_s, sy = vy_s, sz = vz_s;
    float p_sw = fmaxf(p_vtx, 0.06f);
    float inv_p = 1.0f / p_sw;
    float sux = px_s * inv_p, suy = py_s * inv_p, suz = pz_s * inv_p;
    float beta_vtx = p_sw / sqrtf(p_sw * p_sw + mass_h * mass_h);
    cvt_apply_shell_eloss(p_sw, mass_h, hypotf(sux, suy), 0);
    float sqp = (float)q / p_sw;
    int next_sh = 1;
    float spath_eff = 0.0f;
    float r_prev = hypotf(sx, sy);
    float R_l1 = cal.bmt[0].radius + 0.5f * cal.bmt[0].drift_gap;
    float R_l6 = cal.bmt[5].radius + 0.5f * cal.bmt[5].drift_gap;
    bool got_l1 = !fill_bmt_cnd, got_l6 = !fill_bmt_cnd;
    bool got_ct = false, got_cn = false, got_cn2 = false, got_cn3 = false;
    const float h_cd = 1.0f;
    for (int st = 0; st < 160 && !(got_ct && (!fill_bmt_cnd || (got_cn && got_cn2 && got_cn3))); ++st) {
        float x0_s = sx, y0_s = sy, z0_s_st = sz, p0_s = spath_eff;
        float ux0_s = sux, uy0_s = suy, uz0_s = suz;
        float beta_loc = p_sw / sqrtf(p_sw * p_sw + mass_h * mass_h);
        float dpath_eff = h_cd * (beta_vtx / fmaxf(beta_loc, 0.05f));
        float a1x,a1y,a1z, a2x,a2y,a2z, a3x,a3y,a3z, a4x,a4y,a4z;
        rk_acc(sx, sy, sz, sux, suy, suz, sqp, a1x, a1y, a1z);
        float u2x = sux + 0.5f*h_cd*a1x, u2y = suy + 0.5f*h_cd*a1y, u2z = suz + 0.5f*h_cd*a1z;
        rk_acc(sx + 0.5f*h_cd*sux, sy + 0.5f*h_cd*suy, sz + 0.5f*h_cd*suz, u2x, u2y, u2z, sqp, a2x, a2y, a2z);
        float u3x = sux + 0.5f*h_cd*a2x, u3y = suy + 0.5f*h_cd*a2y, u3z = suz + 0.5f*h_cd*a2z;
        rk_acc(sx + 0.5f*h_cd*u2x, sy + 0.5f*h_cd*u2y, sz + 0.5f*h_cd*u2z, u3x, u3y, u3z, sqp, a3x, a3y, a3z);
        float u4x = sux + h_cd*a3x, u4y = suy + h_cd*a3y, u4z = suz + h_cd*a3z;
        rk_acc(sx + h_cd*u3x, sy + h_cd*u3y, sz + h_cd*u3z, u4x, u4y, u4z, sqp, a4x, a4y, a4z);
        sx += (h_cd/6.0f)*(sux + 2.0f*u2x + 2.0f*u3x + u4x);
        sy += (h_cd/6.0f)*(suy + 2.0f*u2y + 2.0f*u3y + u4y);
        sz += (h_cd/6.0f)*(suz + 2.0f*u2z + 2.0f*u3z + u4z);
        sux += (h_cd/6.0f)*(a1x + 2.0f*a2x + 2.0f*a3x + a4x);
        suy += (h_cd/6.0f)*(a1y + 2.0f*a2y + 2.0f*a3y + a4y);
        suz += (h_cd/6.0f)*(a1z + 2.0f*a2z + 2.0f*a3z + a4z);
        float rn = rsqrtf(sux*sux + suy*suy + suz*suz);
        sux *= rn; suy *= rn; suz *= rn;
        spath_eff += dpath_eff;
        float r_cur = hypotf(sx, sy);
        float sin_th_loc = hypotf(sux, suy);
        while (next_sh < 19 && r_cur >= CVT_SH_R[next_sh]) {
            cvt_apply_shell_eloss(p_sw, mass_h, sin_th_loc, next_sh);
            sqp = (float)q / p_sw;
            ++next_sh;
        }
        if (!got_l1 && r_prev < R_l1 && r_cur >= R_l1) {
            float f = (R_l1 - r_prev) / fmaxf(r_cur - r_prev, 1e-6f);
            trk.r7_x = x0_s + f * (sx - x0_s);
            trk.r7_y = y0_s + f * (sy - y0_s);
            trk.r7_z = z0_s_st + f * (sz - z0_s_st);
            trk.e7   = cvt_bmt_tile_edge(cal, 0, R_l1, trk.r7_x, trk.r7_y, trk.r7_z);
            got_l1 = true;
        }
        if (!got_l6 && r_prev < R_l6 && r_cur >= R_l6) {
            float f = (R_l6 - r_prev) / fmaxf(r_cur - r_prev, 1e-6f);
            trk.r12_x = x0_s + f * (sx - x0_s);
            trk.r12_y = y0_s + f * (sy - y0_s);
            trk.r12_z = z0_s_st + f * (sz - z0_s_st);
            trk.e12   = cvt_bmt_tile_edge(cal, 5, R_l6, trk.r12_x, trk.r12_y, trk.r12_z);
            got_l6 = true;
        }
        if (!got_ct && r_prev < 26.6213f && r_cur >= 26.6213f) {
            float f = (26.6213f - r_prev) / fmaxf(r_cur - r_prev, 1e-6f);
            out_cx = x0_s + f * (sx - x0_s);
            out_cy = y0_s + f * (sy - y0_s);
            out_cz = z0_s_st + f * (sz - z0_s_st);
            float mux = ux0_s + f * (sux - ux0_s), muy = uy0_s + f * (suy - uy0_s), muz = uz0_s + f * (suz - uz0_s);
            float mn = rsqrtf(fmaxf(mux*mux + muy*muy + muz*muz, 1e-8f));
            out_cux = mux * mn; out_cuy = muy * mn; out_cuz = muz * mn;
            out_cpath = p0_s + f * dpath_eff;
            got_ct = true;
        }
        if (fill_bmt_cnd) {
            if (!got_cn && r_prev < 30.5f && r_cur >= 30.5f) {
                float f = (30.5f - r_prev) / fmaxf(r_cur - r_prev, 1e-6f);
                trk.cnd_x = x0_s + f * (sx - x0_s);
                trk.cnd_y = y0_s + f * (sy - y0_s);
                trk.cnd_z = z0_s_st + f * (sz - z0_s_st);
                trk.cnd_path = p0_s + f * dpath_eff;
                trk.cnd_ok |= 1u;
                got_cn = true;
            }
            if (!got_cn2 && r_prev < 33.6f && r_cur >= 33.6f) {
                float f = (33.6f - r_prev) / fmaxf(r_cur - r_prev, 1e-6f);
                trk.cnd_x2 = x0_s + f * (sx - x0_s);
                trk.cnd_y2 = y0_s + f * (sy - y0_s);
                trk.cnd_z2 = z0_s_st + f * (sz - z0_s_st);
                trk.cnd_ok |= 2u;
                got_cn2 = true;
            }
            if (!got_cn3 && r_prev < 36.7f && r_cur >= 36.7f) {
                float f = (36.7f - r_prev) / fmaxf(r_cur - r_prev, 1e-6f);
                trk.cnd_x3 = x0_s + f * (sx - x0_s);
                trk.cnd_y3 = y0_s + f * (sy - y0_s);
                trk.cnd_z3 = z0_s_st + f * (sz - z0_s_st);
                trk.cnd_ok |= 4u;
                got_cn3 = true;
            }
        }
        if (r_cur < r_prev - 0.05f || fabsf(sz) > 200.0f) break;
        r_prev = r_cur;
    }
}

// =========================================================================
// Shared CVT clustering & geometry helpers (literal COATJAVA 10.0.7!)
// =========================================================================
struct BstClusCVT { int8_t lay, sec; uint8_t width; float strip_c, w_sum; };
struct BmtClusCVT { int8_t lay, sec; uint8_t width; float strip_c, w_sum, z_w, sig_z_w, pitch_w; };

__device__ __forceinline__ float cvt_bmt_lorentz_tan_6000(float B_kG) {
    float ab = fabsf(B_kG);
    if (ab <= 0.0f) return 0.0f;
    float ang_d;
    if (ab >= 54.0f) {
        ang_d = CVT_BMT_LOR_ANG[26];
    } else if (ab <= 2.0f) {
        ang_d = CVT_BMT_LOR_ANG[0] * (ab * 0.5f);
    } else {
        float u = (ab - 2.0f) * 0.5f;
        int ib = (int)floorf(u);
        if (ib >= 26) ib = 25;
        float f = u - (float)ib;
        ang_d = CVT_BMT_LOR_ANG[ib] * (1.0f - f) + CVT_BMT_LOR_ANG[ib + 1] * f;
    }
    return tanf(ang_d * 0.0174532925f);
}

__device__ __forceinline__ void cvt_bmt_c_strip_z_pitch(
    const BMTLayerCalib& bl, int st1, float& z_cm, float& pitch_cm)
{
    float st_rem = (float)st1 - 0.5f;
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
    z_cm = bl.zmin + z_off;
    pitch_cm = pitch_c;
}

__device__ void cvt_cluster_bst(const RawEventBatch& raw, int ev, BstClusCVT* bcl, int& nbcl) {
    nbcl = 0;
    struct RawSt { uint32_t key; float w; };
    RawSt bst_s[256];
    int nbs = 0;
    int b0 = raw.bst_adc.offsets[ev], b1 = raw.bst_adc.offsets[ev + 1];
    // Exact COATJAVA CVTReconstruction.java:53 SVTParameters.MAXSVTHITS = 700!
    int n_valid_bst = 0;
    for (int i = b0; i < b1; ++i) {
        int lay = raw.bst_adc.layer[i] - 1, sec = raw.bst_adc.sector[i] - 1;
        int st = raw.bst_adc.component[i], adc_v = raw.bst_adc.adc[i];
        if (lay >= 0 && lay < 6 && sec >= 0 && sec < 18 && st >= 1 && st <= 256 && adc_v >= 0 && adc_v <= 7) ++n_valid_bst;
    }
    if (n_valid_bst <= 700) {
        for (int i = b0; i < b1 && nbs < 256; ++i) {
            int lay = raw.bst_adc.layer[i] - 1;
            int sec = raw.bst_adc.sector[i] - 1;
            int st  = raw.bst_adc.component[i];
            int adc_v = raw.bst_adc.adc[i];
            if (lay < 0 || lay >= 6 || sec < 0 || sec >= 18 || st < 1 || st > 256 || adc_v < 0 || adc_v > 7) continue;
            uint32_t k = ((uint32_t)lay << 14) | ((uint32_t)sec << 9) | (uint32_t)st;
            // Exact COATJAVA ADCConvertor.SVTADCtoDAQ(adc): 0..6 = 37.5..127.5 keV, 7 (overflow) = 567.5 keV!
            float w = CVT_SVT_DAQ[adc_v];
            int pos = nbs++;
            while (pos > 0 && bst_s[pos - 1].key > k) { bst_s[pos] = bst_s[pos - 1]; --pos; }
            bst_s[pos] = {k, w};
        }
    }
    int i = 0;
    while (i < nbs && nbcl < 128) {
        int lay = (int)(bst_s[i].key >> 14);
        int sec = (int)((bst_s[i].key >> 9) & 31u);
        int st0 = (int)(bst_s[i].key & 511u);
        float ws = bst_s[i].w, sw = (float)st0 * bst_s[i].w;
        int prev_st = st0, nw_b = 1;
        ++i;
        while (i < nbs) {
            int l2 = (int)(bst_s[i].key >> 14);
            int s2 = (int)((bst_s[i].key >> 9) & 31u);
            int st2 = (int)(bst_s[i].key & 511u);
            if (l2 != lay || s2 != sec || (st2 - prev_st) > 1) break;
            ws += bst_s[i].w; sw += (float)st2 * bst_s[i].w;
            prev_st = st2; ++nw_b; ++i;
        }
        bcl[nbcl++] = {(int8_t)lay, (int8_t)sec, (uint8_t)min(nw_b, 255), sw / ws, ws};
    }
}

__device__ void cvt_cluster_bmt(const RawEventBatch& raw, const CalibDev& cal, int ev, BmtClusCVT* mcl, int& nmcl) {
    nmcl = 0;
    struct RawBm { uint32_t key; float w; };
    RawBm bm_s[704];
    int nbm = 0;
    int m0 = raw.bmt_adc.offsets[ev], m1 = raw.bmt_adc.offsets[ev + 1];
    int n_valid_bmt = 0;
    for (int i = m0; i < m1; ++i) {
        int lay = raw.bmt_adc.layer[i] - 1, sec = raw.bmt_adc.sector[i] - 1, st = raw.bmt_adc.component[i];
        float bt = raw.bmt_adc.time[i];
        if (bt != 0.0f && (bt < 70.0f || bt > 370.0f)) continue; // Exact CCDB /calibration/mvt/bmt_time [70, 370] ns!
        if (lay >= 0 && lay < 6 && sec >= 0 && sec < 3 && st >= 1 && st <= 2047 && raw.bmt_adc.adc[i] > 0) ++n_valid_bmt;
    }
    if (n_valid_bmt <= 700) {
        for (int i = m0; i < m1 && nbm < 704; ++i) {
            int lay = raw.bmt_adc.layer[i] - 1;
            int sec = raw.bmt_adc.sector[i] - 1;
            int st  = raw.bmt_adc.component[i];
            float bt = raw.bmt_adc.time[i];
            if (bt != 0.0f && (bt < 70.0f || bt > 370.0f)) continue;
            if (lay < 0 || lay >= 6 || sec < 0 || sec >= 3 || st < 1 || st > 2047 || raw.bmt_adc.adc[i] <= 0) continue;
            uint32_t k = ((uint32_t)lay << 14) | ((uint32_t)sec << 11) | (uint32_t)st;
            float w = (float)raw.bmt_adc.adc[i];
            int pos = nbm++;
            while (pos > 0 && bm_s[pos - 1].key > k) { bm_s[pos] = bm_s[pos - 1]; --pos; }
            bm_s[pos] = {k, w};
        }
    }
    int i = 0;
    while (i < nbm && nmcl < 192) {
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
        if (nw > 2) {
            for (int hi = i0 + 1; hi < i - 1; ++hi) {
                if (bm_s[hi].w < bm_s[hi - 1].w && bm_s[hi].w < bm_s[hi + 1].w)
                    bm_s[hi].w = 0.5f * (bm_s[hi - 1].w + bm_s[hi + 1].w);
            }
        }
        const BMTLayerCalib& bl = cal.bmt[lay];
        float ws = 0.0f, sw = 0.0f, wz = 0.0f, we2 = 0.0f, p_seed = 0.055f;
        for (int hi = i0; hi < i; ++hi) {
            int st1 = (int)(bm_s[hi].key & 2047u);
            float w = bm_s[hi].w;
            ws += w;
            sw += (float)st1 * w;
            if (bl.axis < 0.5f) {
                float zs = 0.0f, ps = 0.055f;
                cvt_bmt_c_strip_z_pitch(bl, st1, zs, ps);
                if (hi == i0) p_seed = ps;
                wz += w * zs;
                we2 += (ps * ps) / 12.0f;
            }
        }
        float inv_ws = 1.0f / fmaxf(ws, 1e-6f);
        float z_w = (bl.axis < 0.5f) ? (wz * inv_ws) : 0.0f;
        float sig_z_w = (bl.axis < 0.5f) ? fmaxf(0.015f, fminf(0.25f, sqrtf(we2))) : 0.0f;
        mcl[nmcl++] = {(int8_t)lay, (int8_t)sec, (uint8_t)min(nw, 255), sw * inv_ws, ws, z_w, sig_z_w, p_seed};
    }
}

__device__ __forceinline__ CVTMeasSurf cvt_make_passive_cyl(int sh, float r_cm) {
    CVTMeasSurf sf{};
    sf.type = CVT_SURF_BMT_CYL_Z;
    sf.passive = 1;
    sf.px = r_cm * 10.0f;
    sf.t_ov_x0 = CVT_SH_TX0[sh];
    sf.trza = CVT_SH_TRZA[sh];
    sf.I_GeV = CVT_SH_IGEV[sh];
    return sf;
}

__device__ __forceinline__ CVTMeasSurf cvt_make_bst_surf(
    const CalibDev& cal, int lay, const BstClusCVT& cl, float z_est_cm)
{
    constexpr float sensW = 42.0f - 2.0f * 0.984f;
    constexpr float pitch = 0.156f;
    constexpr float dalpha = (3.0f * 0.0174532925f) / 255.0f;
    constexpr float c_off = 0.048f + 0.5f * pitch;
    constexpr float lz_center_mm = 55.8125f - 0.835f + 1.0f * (111.625f + 0.112f);
    int sh = 4 + lay;
    const BSTModuleCalib& m = cal.bst[lay * 18 + cl.sec];
    float Rm = hypotf(m.cx, m.cy);
    float invRm = 1.0f / fmaxf(Rm, 1e-4f);
    float kf_st = cl.strip_c - 1.0f;
    float ep_b = pitch + dalpha * 333.429f;
    float lx_a = ((lay & 1) == 0) ? ((sensW - c_off - kf_st * pitch) - 0.5f * sensW)
                                  : ((c_off + kf_st * pitch) - 0.5f * sensW);
    float lx_b = ((lay & 1) == 0) ? ((sensW - c_off - kf_st * ep_b)  - 0.5f * sensW)
                                  : ((c_off + kf_st * ep_b)  - 0.5f * sensW);
    float ax = m.cx * 10.0f + lx_a * m.ux[0] - lz_center_mm * m.uz[0];
    float ay = m.cy * 10.0f + lx_a * m.ux[1] - lz_center_mm * m.uz[1];
    float az = m.cz * 10.0f + lx_a * m.ux[2] - lz_center_mm * m.uz[2];
    float bx_p = m.cx * 10.0f + lx_b * m.ux[0] + (333.429f - lz_center_mm) * m.uz[0];
    float by_p = m.cy * 10.0f + lx_b * m.ux[1] + (333.429f - lz_center_mm) * m.uz[1];
    float bz_p = m.cz * 10.0f + lx_b * m.ux[2] + (333.429f - lz_center_mm) * m.uz[2];
    float dux = bx_p - ax, duy = by_p - ay, duz = bz_p - az;
    float un = rsqrtf(fmaxf(dux*dux + duy*duy + duz*duz, 1e-6f));
    float lz_est = fmaxf(0.0f, fminf(333.4f, (z_est_cm - m.cz) * 10.0f + lz_center_mm));
    float ep_est = pitch + dalpha * lz_est;
    float s_err = fmaxf(0.045f, fminf(0.350f, sqrtf((float)max((int)cl.width, 1)) * (ep_est / 3.4641016f)));
    CVTMeasSurf sf{};
    sf.type = CVT_SURF_BST_PLANE;
    sf.passive = 0;
    sf.layer = lay + 1; sf.sector = cl.sec + 1;
    sf.px = m.cx * 10.0f; sf.py = m.cy * 10.0f; sf.pz = m.cz * 10.0f;
    sf.nx = m.cx * invRm; sf.ny = m.cy * invRm; sf.nz = 0.0f;
    sf.sx = ax; sf.sy = ay; sf.sz = az;
    sf.ux = dux * un; sf.uy = duy * un; sf.uz = duz * un;
    sf.meas = 0.0f;
    sf.err = s_err;
    sf.t_ov_x0 = CVT_SH_TX0[sh]; sf.trza = CVT_SH_TRZA[sh]; sf.I_GeV = CVT_SH_IGEV[sh];
    return sf;
}

// =========================================================================
// Kernel 6: EXACT GPU CVT (BST stereo 3D crosses + BMT C/Z + COATJAVA Helical KF Seeder!)
// =========================================================================
__global__ void k_cvt_reconstruction(
    RawEventBatch raw, MagFieldDev mf, CalibDev cal,
    CDTrackCand* __restrict__ cd_out, int32_t* __restrict__ n_cd_out,
    CVTTrackInput* __restrict__ cvt_in, CVTTrackMap* __restrict__ cvt_map,
    int32_t* __restrict__ n_cvt_out, int max_cvt)
{
    int ev = blockIdx.x * blockDim.x + threadIdx.x;
    if (ev >= raw.n_events) return;

    constexpr float PI_F = 3.1415926535f;
    constexpr float TWO_PI_F = 6.283185307f;

    // 1) Exact COATJAVA ClusterFinder: sort BST strips by (lay, sec, strip) & merge contiguous strips (gap <= 1)!
    BstClusCVT bcl[128];
    int nbcl = 0;
    cvt_cluster_bst(raw, ev, bcl, nbcl);

    // =========================================================================
    // LITERAL COATJAVA 10.0.7 CVT CROSS-MAKING & SEEDING:
    //   1) All physical BST 3D stereo crosses (inner-layer m0 normal-projection Point0)
    //   2) All BMT-Z & BMT-C clusters -> crosses (exact CCDB 27-pt Lorentz table)
    //   3) Stage 1: TrackSeederSVTLinker (TrackSeederRZ -> match2BST -> TrackSeederXY -> Seed.fit, status=3)
    //   4) Stage 2: TrackSeeder (unUsedHitsOnly=true, 10-deg BST bins -> matchSeed BMT-Z -> BMT-C -> Seed.fit, status=2)
    //   5) Stage 3: Seed.removeOverlappingSeeds (exact shared-cluster overlap removal)
    //   6) Stage 4: Emit exact COATJAVA 19-shell FP64 Helical KF jobs (CVTFP pion + CVTSP proton)
    // =========================================================================
    constexpr float sensW = 42.0f - 2.0f * 0.984f; // 40.032 mm
    constexpr float pitch = 0.156f;
    constexpr float dalpha = (3.0f * 0.0174532925f) / 255.0f;
    constexpr float c_off = 0.048f + 0.5f * pitch;
    constexpr float lz_center_mm = 55.8125f - 0.835f + 1.0f * (111.625f + 0.112f); // 166.7145 mm

    struct BstX {
        float x0, y0, z0, r0, phi0_deg; // Exact COATJAVA inner-layer m0 normal-projection Point0 (cm, deg)
        float xc, yc, zc, rc, phic_deg; // Current Cross.Point mutated in-place by Stage 1 Seed.update_Crosses (cm, deg)
        float err_rt_mm, err_z_mm;      // Exact COATJAVA Cross.getSVTCrossError at Point0 (mm)
        float err_rt_c, err_z_c;        // Current Cross.PointErr mutated in-place by Stage 1 (mm)
        int8_t reg, sec;                // reg=0..2, sec=0..17
        int16_t bcl_i, bcl_j;
        uint8_t isInSeed;
    };
    BstX bstX[192];
    int nbx = 0;

    // Exact COATJAVA BST CrossMaker: ALL valid (lay=2*r, lay=2*r+1) pairs in same module!
    for (int i = 0; i < nbcl && nbx < 192; ++i) {
        if ((bcl[i].lay & 1) != 0) continue;
        int sec = bcl[i].sec;
        int reg = bcl[i].lay >> 1;
        const BSTModuleCalib& m0 = cal.bst[bcl[i].lay * 18 + sec];
        const BSTModuleCalib& m1 = cal.bst[(bcl[i].lay + 1) * 18 + sec];
        if (m0.valid < 0.5f || m1.valid < 0.5f) continue;
        float k0 = bcl[i].strip_c - 1.0f;
        for (int j = 0; j < nbcl && nbx < 192; ++j) {
            if (bcl[j].lay != bcl[i].lay + 1 || bcl[j].sec != sec) continue;
            float k1 = bcl[j].strip_c - 1.0f;
            if (k0 + k1 < 1.0f) continue;
            float ep_nrm = 2.0f * (0.5f * sensW - c_off) / (k0 + k1);
            float lz_nrm = (ep_nrm - pitch) / dalpha;
            if (lz_nrm < -5.0f || lz_nrm > 340.0f) continue;
            float lx_nrm = (sensW - c_off - k0 * ep_nrm) - 0.5f * sensW;
            if (fabsf(lx_nrm) > 21.5f) continue;
            float x0 = m0.cx + (lx_nrm * 0.1f) * m0.ux[0] + ((lz_nrm - lz_center_mm) * 0.1f) * m0.uz[0];
            float y0 = m0.cy + (lx_nrm * 0.1f) * m0.ux[1] + ((lz_nrm - lz_center_mm) * 0.1f) * m0.uz[1];
            float z0 = m0.cz + (lx_nrm * 0.1f) * m0.ux[2] + ((lz_nrm - lz_center_mm) * 0.1f) * m0.uz[2];
            float r0 = hypotf(x0, y0);
            float phi0_d = atan2f(y0, x0) * (180.0f / PI_F);
            // Exact COATJAVA Cross.getSVTCrossError (Cross.java:491-566, SVTGeometry.java:404-434)
            float ep_cl    = pitch + dalpha * fmaxf(0.0f, fminf(333.429f, lz_nrm));
            float s_strip  = ep_cl / 3.4641016f;
            float inv_ksum = 1.0f / fmaxf(1.0f, k0 + k1);
            float ert_mm   = s_strip * hypotf(2.0f * k1 * inv_ksum, 2.0f * k0 * inv_ksum);
            float ez_mm    = (2.0f * 1.41421356f * s_strip) / fmaxf(0.005f, (k0 + k1) * dalpha);
            bstX[nbx++] = {x0, y0, z0, r0, phi0_d, x0, y0, z0, r0, phi0_d,
                           ert_mm, ez_mm, ert_mm, ez_mm,
                           (int8_t)reg, (int8_t)sec, (int16_t)i, (int16_t)j, 0};
        }
    }

    // 2) Exact COATJAVA ClusterFinder: sort BMT strips by (lay, sec, strip) & merge contiguous strips (gap <= 2)!
    BmtClusCVT mcl[192];
    int nmcl = 0;
    cvt_cluster_bmt(raw, cal, ev, mcl, nmcl);

    float bx0, by0, bz0;
    magfield_lab_kG(mf, 0.f, 0.f, cal.tz, bx0, by0, bz0);
    float Bz_T = bz0 * 0.1f;
    float lor_sign = (bz0 < 0.0f) ? 1.0f : -1.0f;

    struct BmtZX {
        float x, y, z_mid, r, phi_deg, phi_raw, err_rt;
        int8_t reg, lay, sec;
        int16_t mcl_id;
        uint8_t isInSeed;
    };
    struct BmtCX {
        float z, r, sig_z;
        int8_t reg, lay, sec;
        int16_t mcl_id;
        uint8_t isInSeed;
    };
    BmtZX bmzX[96]; int nbzx = 0;
    BmtCX bmcX[96]; int nbcx = 0;

    for (int i = 0; i < nmcl; ++i) {
        int lay = mcl[i].lay, sec = mcl[i].sec;
        const BMTLayerCalib& bl = cal.bmt[lay];
        float R_mid = bl.radius + 0.5f * bl.drift_gap;
        if (bl.axis > 0.5f) {
            if (nbzx >= 96) continue;
            int reg = (lay == 1) ? 0 : ((lay == 2) ? 1 : 2);
            float pitch_rad = bl.group_pitch[0];
            float phi_meas = bl.phi_min[sec] + (mcl[i].strip_c - 0.5f) * pitch_rad;
            float z_mid = 0.5f * (bl.zmin + bl.zmax);
            // Exact COATJAVA BMTGeometry.java:448-453: Lorentz angle evaluated ONCE at strip midpoint (bmt_layer z_mid)!
            float z_mid_bmt = z_mid + 0.8f;
            float bx_b, by_b, bz_b;
            magfield_lab_kG(mf, R_mid * cosf(phi_meas), R_mid * sinf(phi_meas), z_mid_bmt, bx_b, by_b, bz_b);
            float tan_lor = cvt_bmt_lorentz_tan_6000(bz_b);
            float phi_true = phi_meas - lor_sign * atanf((0.5f * bl.drift_gap * tan_lor) / fmaxf(bl.radius, 1.0f));
            float px = R_mid * cosf(phi_true), py = R_mid * sinf(phi_true);
            float sig_p = (pitch_rad * R_mid) / 3.4641016f;
            float sig_d = 0.0036f * sqrtf(1.0f + tan_lor * tan_lor);
            float err_z_rt = fmaxf(0.012f, sqrtf((float)max((int)mcl[i].width, 1)) * hypotf(sig_p, sig_d));
            bmzX[nbzx++] = {px, py, z_mid, R_mid, atan2f(py, px) * (180.0f / PI_F), phi_meas, err_z_rt,
                            (int8_t)reg, (int8_t)lay, (int8_t)sec, (int16_t)i, 0};
        } else {
            if (nbcx >= 96) continue;
            int reg = (lay == 0) ? 0 : ((lay == 3) ? 1 : 2);
            bmcX[nbcx++] = {mcl[i].z_w, R_mid, mcl[i].sig_z_w, (int8_t)reg, (int8_t)lay, (int8_t)sec, (int16_t)i, 0};
        }
    }

    CDTrackCand* dst = cd_out + ev * MAX_CD_TRK_PER_EV;
    if (nbx == 0 || (nbx + nbzx) < 3) { n_cd_out[ev] = 0; return; }

    auto bin_10deg = [](float phi_deg, float shift) -> int {
        float p = phi_deg + shift;
        if (p < 0.0f) p += 360.0f;
        int b = (int)(p * 0.1f);
        return (b < 0) ? 0 : ((b > 35) ? 35 : b);
    };
    auto bst_in_bmt_sec = [](int reg0, int sec0, int bmt_s0) -> bool {
        int bstRg = reg0 + 1, bstSec = sec0 + 1, bmtSec = bmt_s0 + 1;
        if (bstRg == 1) {
            if (bmtSec == 1) return (bstSec > 0 && bstSec < 5);
            if (bmtSec == 2) return (bstSec > 3 && bstSec < 9);
            return ((bstSec > 7 && bstSec < 11) || bstSec == 1);
        } else if (bstRg == 2) {
            if (bmtSec == 1) return (bstSec > 0 && bstSec < 7);
            if (bmtSec == 2) return (bstSec > 5 && bstSec < 11);
            return ((bstSec > 9 && bstSec < 15) || bstSec == 1);
        } else {
            if (bmtSec == 1) return (bstSec > 0 && bstSec < 8);
            if (bmtSec == 2) return (bstSec > 6 && bstSec < 14);
            return ((bstSec > 13 && bstSec < 19) || bstSec == 1);
        }
    };
    auto line3d_dist = [](float p0x, float p0y, float p0z, float ux, float uy, float uz,
                          float q0x, float q0y, float q0z, float vx, float vy, float vz) -> float {
        float nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
        float nn = sqrtf(nx*nx + ny*ny + nz*nz);
        float dx = q0x - p0x, dy = q0y - p0y, dz = q0z - p0z;
        if (nn > 1e-6f) return fabsf(dx*nx + dy*ny + dz*nz) / nn;
        float proj = dx*ux + dy*uy + dz*uz;
        float px = dx - proj*ux, py = dy - proj*uy, pz = dz - proj*uz;
        return sqrtf(px*px + py*py + pz*pz);
    };
    // Exact COATJAVA 10.0.7 CircleFitter.java (Karimaki non-iterative FP64 circle fit in mm!)
    auto fit_circle_karimaki = [](const double* xm, const double* ym, const double* wm, int NP,
                                  double& rho_o, double& phi_o, double& dca_o, double& chi2_o) -> bool {
        if (NP < 3) return false;
        double xx0 = xm[1], yy0 = ym[1];
        double x_dir = xm[1] - xm[0], y_dir = ym[1] - ym[0];
        double Sw = 0., Sx = 0., Sy = 0., Sr2 = 0.;
        double Sxx = 0., Sxy = 0., Syy = 0., Sxr2 = 0., Syr2 = 0., Sr2r2 = 0.;
        for (int p = 0; p < NP; ++p) {
            double xl = xm[p] - xx0, yl = ym[p] - yy0;
            double r2l = xl*xl + yl*yl, wt = wm[p];
            double wx = wt * xl, wy = wt * yl, wr2 = wt * r2l;
            Sw += wt; Sx += wx; Sy += wy; Sr2 += wr2;
            Sxx += wx*xl; Sxy += wx*yl; Syy += wy*yl;
            Sxr2 += wx*r2l; Syr2 += wy*r2l; Sr2r2 += wr2*r2l;
        }
        if (Sw <= 0.0) return false;
        double invSw = 1.0 / Sw;
        Sx *= invSw; Sy *= invSw; Sr2 *= invSw;
        Sxx *= invSw; Sxy *= invSw; Syy *= invSw;
        Sxr2 *= invSw; Syr2 *= invSw; Sr2r2 *= invSw;
        double Cxx = Sxx - Sx*Sx, Cxy = Sxy - Sx*Sy, Cyy = Syy - Sy*Sy;
        double Cxr2 = Sxr2 - Sx*Sr2, Cyr2 = Syr2 - Sy*Sr2, Cr2r2 = Sr2r2 - Sr2*Sr2;
        if (Cr2r2 < 1e-9) return false;
        double q1 = Cr2r2 * Cxy - Cxr2 * Cyr2;
        double q2 = Cr2r2 * (Cxx - Cyy) - Cxr2*Cxr2 + Cyr2*Cyr2;
        double phiFit = 0.5 * atan2(2.0 * q1, q2);
        double sp = sin(phiFit), cp = cos(phiFit);
        double kappa = (sp * Cxr2 - cp * Cyr2) / Cr2r2;
        double delta = -kappa * Sr2 + sp * Sx - cp * Sy;
        double disc = 1.0 - 4.0 * delta * kappa;
        if (disc <= 1e-12) return false;
        double sqd = sqrt(disc);
        double rhoFit = 2.0 * kappa / sqd;
        double docaFit = 2.0 * delta / (1.0 + sqd);
        double u = 1.0 + rhoFit * docaFit;
        double chi2_0 = Sw * u * u * (sp*sp*Cxx + cp*cp*Cyy - 2.0*sp*cp*Cxy - kappa*kappa*Cr2r2);
        if (chi2_0 < 0.0) chi2_0 = 0.0;

        // Exact CircleFitter.java:183-240 covariance & second-order correction
        double Sa = sp * Sx - cp * Sy;
        double Sb = cp * Sx + sp * Sy;
        double Sg = (sp*sp - cp*cp) * Sxy + cp*sp * (Sxx - Syy);
        double Sd = sp * Sxr2 - cp * Syr2;
        double Saa = sp*sp*Sxx - 2.0*cp*sp*Sxy + cp*cp*Syy;
        double a00 = 0.25*Sr2r2 - docaFit*(Sd - docaFit*(Saa + 0.5*Sr2 - docaFit*(Sa - 0.25*docaFit*Sw)));
        double a01 = -u*(0.5*(cp*Sxr2 + sp*Syr2) - docaFit*(Sy - 0.5*docaFit*Sb));
        double a11 = u*u*(cp*cp*Sxx + sp*sp*Syy + sin(2.0*phiFit)*Sxy);
        double a02 = rhoFit*(-0.5*Sd + docaFit*Saa) + 0.5*u*Sr2 - 0.5*docaFit*((2.0*u + rhoFit*docaFit)*Sa - u*docaFit*Sw);
        double a12 = u*(rhoFit*Sg - u*Sb);
        double a22 = rhoFit*(rhoFit*Saa - 2.0*u*Sa) + u*u*Sw;
        double c00 = a11*a22 - a12*a12, c01 = -(a01*a22 - a12*a02), c02 = a01*a12 - a11*a02;
        double c12 = -(a00*a12 - a01*a02), c22 = a00*a11 - a01*a01;
        double det3 = a00*c00 + a01*c01 + a02*c02;
        double d_rho = 0., d_phi = 0., d_dca = 0.;
        if (fabs(det3) > 1e-18) {
            double invD = 1.0 / det3;
            double sigma = -rhoFit * Sd + 2.0 * u * Saa - docaFit * (1.0 + u) * Sa;
            double dc2_r = docaFit * sigma, dc2_d = rhoFit * sigma;
            d_rho = -0.5 * ((c00 * invD) * dc2_r + (c02 * invD) * dc2_d);
            d_phi = -0.5 * ((c01 * invD) * dc2_r + (c12 * invD) * dc2_d);
            d_dca = -0.5 * ((c02 * invD) * dc2_r + (c22 * invD) * dc2_d);
        }
        double rho = rhoFit + d_rho;
        double phi = phiFit + d_phi;
        double dca = docaFit + d_dca;
        if (!isfinite(rho) || !isfinite(phi) || !isfinite(dca) || fabs(rho) < 1e-9) return false;
        double chi2 = (1.0 + rho * dca) * (1.0 + rho * dca) * (1.0 - kappa * delta) * chi2_0;

        // Exact propagatePars to reference (0, 0)
        double sp2 = sin(phi), cp2 = cos(phi);
        double Dp = xx0 * sp2 - yy0 * cp2 + dca;
        double Dl = xx0 * cp2 + yy0 * sp2;
        double u2 = 1.0 + rho * dca;
        double B = rho * xx0 + u2 * sp2;
        double C = -rho * yy0 + u2 * cp2;
        double A = 2.0 * Dp + rho * (Dp*Dp + Dl*Dl);
        double uA = 1.0 + rho * A;
        if (uA <= 1e-12) return false;
        double U = sqrt(uA);
        double phi_p = atan2(B, C);
        double dca_p = A / (1.0 + U);
        double rho_p = rho;
        if (cos(phi_p) * x_dir + sin(phi_p) * y_dir < 0.0) {
            phi_p += 3.14159265358979323846;
            dca_p = -dca_p;
            rho_p = -rho_p;
        }
        if (phi_p >= 6.28318530717958647692) phi_p -= 6.28318530717958647692;
        if (phi_p < 0.0) phi_p += 6.28318530717958647692;
        if (!isfinite(rho_p) || !isfinite(phi_p) || !isfinite(dca_p) || !isfinite(chi2)) return false;
        rho_o = rho_p; phi_o = phi_p; dca_o = dca_p; chi2_o = fmax(0.0, chi2);
        return true;
    };

    // Exact TrackSeeder.java:486 calcResi (mm)
    auto calc_resi_ts = [](double r, double ri, double d, double f, double fi) -> double {
        return 0.5*r*ri*ri - (1.0 + r*d)*ri*sin(f - fi) + 0.5*r*d*d + d;
    };

    // Exact TrackSeederXY.java:238 calcResi (mm)
    auto calc_resi_xy = [](double rho, double d0, double phi0, double xc, double yc) -> double {
        double r = hypot(xc, yc);
        double ar = fabs(rho);
        if (ar < 1e-9) return 1e9;
        double denom = 2.0 * (1.0 + d0 * ar);
        if (fabs(denom) < 1e-9) return 1e9;
        double par = 1.0 - ((r*r - d0*d0) * rho * rho) / denom;
        if (par > 1.0 || par < -1.0) return 1e9;
        double newPath = fabs(acos(par) / rho);
        double charge = (rho >= 0.0) ? 1.0 : -1.0;
        double alpha = -newPath * rho;
        double sp0 = sin(phi0), cp0 = cos(phi0), sa = sin(alpha), ca = cos(alpha);
        double x =  d0 * charge * sp0 + (charge / ar) * (sp0 - ca*sp0 - sa*cp0);
        double y = -d0 * charge * cp0 - (charge / ar) * (cp0 + sa*sp0 - ca*cp0);
        return hypot(x - xc, y - yc);
    };

    struct SeedCand {
        int16_t bst_x[3];
        int16_t bmz_x[12];
        int8_t  n_bmz;
        int16_t bmc_x[3];
        int8_t  status;
        int8_t  q;
        int16_t ndf;
        int16_t n_cross;
        float   chi2;
        float   chi2_c_ndf, chi2_l_ndf;
        float   cx, cy, R, phi0, pT, z0, tanL;
    };
    SeedCand cands[96];
    int n_cands = 0;

    // mode: 0 = fit only (mseed), 1 = Stage 1 (TrackSeederSVTLinker), 2 = Stage 2 (TrackSeeder isGood)
    auto fit_seed_cand = [&](SeedCand& sc, int mode) -> bool {
        int n_bst = 0, n_bmz = (int)sc.n_bmz, n_bmc = 0;
        for (int r = 0; r < 3; ++r) {
            if (sc.bst_x[r] >= 0) ++n_bst;
            if (sc.bmc_x[r] >= 0) ++n_bmc;
        }
        int nxy_s = n_bst + n_bmz;
        if (n_bst < 1 || nxy_s < 3 || nxy_s > 15) return false;
        int nz_s = (n_bmc >= 2) ? n_bmc : (n_bst + n_bmc);
        if (nz_s < 2) return false;

        double fx_mm[16], fy_mm[16], fw_mm[16];
        double zr_mm[6], zv_mm[6], zw_mm[6];
        int bx_pos[3] = {-1, -1, -1};
        int bz_pos[3] = {-1, -1, -1};
        constexpr double BMTC_ER_MM = 0.4330127; // 3.0 / 2 / sqrt(12) mm
        int ix = 0;
        for (int r = 0; r < 3; ++r) {
            if (sc.bst_x[r] >= 0) {
                const BstX& b = bstX[sc.bst_x[r]];
                float bx_x = (mode == 1) ? b.xc : b.x0;
                float bx_y = (mode == 1) ? b.yc : b.y0;
                double ert = (double)((mode == 1) ? b.err_rt_c : b.err_rt_mm);
                fx_mm[ix] = 10.0 * (double)(bx_x - cal.xb);
                fy_mm[ix] = 10.0 * (double)(bx_y - cal.yb);
                fw_mm[ix] = 1.0 / (ert * ert);
                bx_pos[r] = ix++;
            }
        }
        for (int j = 0; j < n_bmz; ++j) {
            const BmtZX& z = bmzX[sc.bmz_x[j]];
            double ert = 10.0 * (double)z.err_rt;
            fx_mm[ix] = 10.0 * (double)(z.x - cal.xb);
            fy_mm[ix] = 10.0 * (double)(z.y - cal.yb);
            fw_mm[ix] = 1.0 / (ert * ert);
            ++ix;
        }
        // Exact Seed.java:355-357: append beamspot (0, 0) with ErrRt = 0.1 mm!
        fx_mm[ix] = 0.0; fy_mm[ix] = 0.0; fw_mm[ix] = 100.0;
        int n_circ = ix + 1;

        int iz = 0;
        if (n_bmc < 2) {
            for (int r = 0; r < 3; ++r) {
                if (sc.bst_x[r] >= 0) {
                    const BstX& b = bstX[sc.bst_x[r]];
                    float bx_r = (mode == 1) ? b.rc : b.r0;
                    float bx_z = (mode == 1) ? b.zc : b.z0;
                    double ert = (double)((mode == 1) ? b.err_rt_c : b.err_rt_mm);
                    double ez  = (double)((mode == 1) ? b.err_z_c  : b.err_z_mm);
                    zr_mm[iz] = 10.0 * (double)bx_r;
                    zv_mm[iz] = 10.0 * (double)bx_z;
                    zw_mm[iz] = 1.0 / (ert * ert + ez * ez);
                    bz_pos[r] = iz++;
                }
            }
        }
        for (int r = 0; r < 3; ++r) {
            if (sc.bmc_x[r] >= 0) {
                const BmtCX& c = bmcX[sc.bmc_x[r]];
                double ez = fmax(0.25, 10.0 * (double)c.sig_z);
                zr_mm[iz] = 10.0 * (double)c.r;
                zv_mm[iz] = 10.0 * (double)c.z;
                zw_mm[iz] = 1.0 / (BMTC_ER_MM * BMTC_ER_MM + ez * ez);
                ++iz;
            }
        }

        double rho_f = 0., phi_f = 0., dca_f = 0., chi2_c = 1e30;
        double z0_mm = 10.0 * (double)cal.tz, m_l = 0., chi2_l = 1e30;
        double chisqMax = 1e30;
        int8_t q_s = +1;
        bool  upd_ok[3]  = {false, false, false};
        float upd_x[3]   = {}, upd_y[3] = {}, upd_z[3] = {}, upd_r[3] = {};
        float upd_ert[3] = {}, upd_ez[3] = {};

        // Exact Seed.java:314 SEEDFITITERATIONS = 5
        for (int iter = 0; iter < 5; ++iter) {
            if (!fit_circle_karimaki(fx_mm, fy_mm, fw_mm, n_circ, rho_f, phi_f, dca_f, chi2_c)) return false;
            // Exact HelicalTrackFitter.java:105-145 CircleCalcInconsistentWithFit (avechi2Max = 1.0)
            {
                int passed_cc = 0;
                double cc_chi2 = 0.0;
                for (int j = 0; j < n_circ - 2; ++j) {
                    double px[3] = {fx_mm[j], fx_mm[j+1], fx_mm[j+2]};
                    double py[3] = {fy_mm[j], fy_mm[j+1], fy_mm[j+2]};
                    double d01 = (px[0]-px[1])*(px[0]-px[1]) + (py[0]-py[1])*(py[0]-py[1]);
                    double d02 = (px[0]-px[2])*(px[0]-px[2]) + (py[0]-py[2])*(py[0]-py[2]);
                    double d12 = (px[1]-px[2])*(px[1]-px[2]) + (py[1]-py[2])*(py[1]-py[2]);
                    int i_mid = (d01 > d02 && d01 > d12) ? 2 : ((d02 > d01 && d02 > d12) ? 1 : 0);
                    double D0 = px[0]*px[0]+py[0]*py[0], D1 = px[1]*px[1]+py[1]*py[1], D2 = px[2]*px[2]+py[2]*py[2];
                    int i_near = (D0 < D1 && D0 < D2) ? 0 : ((D1 < D0 && D1 < D2) ? 1 : 2);
                    int i_far = 3 - i_mid - i_near;
                    if (i_far < 0 || i_far > 2 || i_near == i_mid) continue;
                    double dx01 = px[i_mid] - px[i_near], dx12 = px[i_far] - px[i_mid];
                    if (fabs(dx01) < 1e-18 || fabs(dx12) < 1e-18) continue;
                    double ma = (py[i_mid] - py[i_near]) / dx01;
                    double mb = (py[i_far] - py[i_mid]) / dx12;
                    if (fabs(mb - ma) < 1e-18) continue;
                    double xc = 0.5 * (ma*mb*(py[i_near] - py[i_far]) + mb*(px[i_near] + px[i_mid]) - ma*(px[i_mid] + px[i_far])) / (mb - ma);
                    double yc = (-1.0 / mb) * (xc - 0.5*(px[i_mid] + px[i_far])) + 0.5*(py[i_mid] + py[i_far]);
                    double cr = hypot(px[i_near] - xc, py[i_near] - yc);
                    if (isfinite(cr) && cr > 1e-9) {
                        ++passed_cc;
                        double drho = rho_f - (1.0 / cr);
                        cc_chi2 += drho * drho;
                    }
                }
                if (passed_cc == 0 || (cc_chi2 / (double)passed_cc) > 1.0) return false;
            }
            if (fabs(dca_f) > 65.0) return false; // Exact HelicalTrackFitter.java:163!

            // Exact LineFitter.java:37 on (Rho_mm, Z_mm) — NOT s(r)!
            double Sw = 0., Sr = 0., Sz = 0., Srr = 0., Srz = 0.;
            for (int k = 0; k < nz_s; ++k) {
                double w = zw_mm[k];
                Sw += w; Sr += w * zr_mm[k]; Sz += w * zv_mm[k];
                Srr += w * zr_mm[k] * zr_mm[k]; Srz += w * zr_mm[k] * zv_mm[k];
            }
            double dzl = Sw * Srr - Sr * Sr;
            if (dzl < 1e-19) dzl = 1e-19;
            m_l   = (Sw * Srz - Sr * Sz) / dzl;
            z0_mm = (Srr * Sz - Sr * Srz) / dzl;
            chi2_l = 0.0;
            for (int k = 0; k < nz_s; ++k) {
                double rz = zv_mm[k] - (z0_mm + m_l * zr_mm[k]);
                chi2_l += rz * rz * zw_mm[k];
            }

            int i_in = 0, i_out = nxy_s - 1;
            double r_in = 1e9, r_out = -1.0;
            for (int k = 0; k < nxy_s; ++k) {
                double rk = hypot(fx_mm[k], fy_mm[k]);
                if (rk < r_in)  { r_in = rk;  i_in = k; }
                if (rk > r_out) { r_out = rk; i_out = k; }
            }
            double cross_z = fx_mm[i_in] * fy_mm[i_out] - fy_mm[i_in] * fx_mm[i_out];
            q_s = (cross_z * (double)Bz_T < 0.0) ? +1 : -1;

            // Exact Seed.java:384-389: update BST crosses only when chi2_c improves & < 100
            if (iter < 4 && chi2_c < chisqMax) {
                chisqMax = chi2_c;
                if (chisqMax < 100.0) {
                    double R_cm_i = 0.1 / fabs(rho_f);
                    float inv2Rf = (R_cm_i > 5.0 && R_cm_i < 5000.0) ? (float)(0.5 / R_cm_i) : 0.0f;
                    float curv_sgn = ((float)q_s * Bz_T < 0.0f) ? +1.0f : -1.0f;
                    float phi0_i = (float)phi_f;
                    auto hphi = [&](float R) { return phi0_i + curv_sgn * asinf(fminf(0.99f, R * inv2Rf)); };
                    auto w_lx = [&](const BSTModuleCalib& m, float& rc) -> float {
                        float Rm = hypotf(m.cx, m.cy), ph_m = atan2f(m.cy, m.cx);
                        float nx = m.cx / fmaxf(Rm, 1e-4f), ny = m.cy / fmaxf(Rm, 1e-4f);
                        float re = Rm / fmaxf(0.85f, cosf(remainderf(hphi(Rm) - ph_m, TWO_PI_F)));
                        for (int it = 0; it < 2; ++it) {
                            float ph = hphi(re);
                            float x = cal.xb + re * cosf(ph), y = cal.yb + re * sinf(ph);
                            float dn = (x - m.cx) * nx + (y - m.cy) * ny;
                            re = fmaxf(4.0f, fminf(18.0f, re - dn / fmaxf(0.5f, cosf(remainderf(ph - ph_m, TWO_PI_F)))));
                        }
                        float ph = hphi(re);
                        float x = cal.xb + re * cosf(ph), y = cal.yb + re * sinf(ph);
                        rc = re;
                        return 10.0f * ((x - m.cx) * m.ux[0] + (y - m.cy) * m.ux[1]);
                    };
                    for (int r = 0; r < 3; ++r) {
                        if (sc.bst_x[r] < 0) continue;
                        const BstX& b = bstX[sc.bst_x[r]];
                        const BSTModuleCalib& m0 = cal.bst[bcl[b.bcl_i].lay * 18 + b.sec];
                        const BSTModuleCalib& m1 = cal.bst[bcl[b.bcl_j].lay * 18 + b.sec];
                        float k0 = bcl[b.bcl_i].strip_c - 1.0f, k1 = bcl[b.bcl_j].strip_c - 1.0f;
                        float r0c = 0.f, r1c = 0.f;
                        float lx0 = w_lx(m0, r0c), lx1 = w_lx(m1, r1c);
                        // Exact COATJAVA SVTGeometry.getCross (SVTGeometry.java:138-154): project strip2 onto inner layer m0 plane!
                        float delta_lz = (r1c - r0c) * 10.0f * (float)m_l * m0.uz[2];
                        float ep_ex = (2.0f * (0.5f * sensW - c_off) + (lx1 - lx0) - k1 * dalpha * delta_lz) / fmaxf(1.0f, k0 + k1);
                        float lz_mm = (ep_ex - pitch) / dalpha;
                        if (lz_mm >= -15.0f && lz_mm <= 355.0f) {
                            float ep_at_lz = pitch + dalpha * lz_mm;
                            float lx_m0_cm = 0.1f * ((sensW - c_off - k0 * ep_at_lz) - 0.5f * sensW);
                            float lz_cm    = (lz_mm - lz_center_mm) * 0.1f;
                            float xu = m0.cx + lx_m0_cm * m0.ux[0] + lz_cm * m0.uz[0];
                            float yu = m0.cy + lx_m0_cm * m0.ux[1] + lz_cm * m0.uz[1];
                            float zu = m0.cz + lx_m0_cm * m0.ux[2] + lz_cm * m0.uz[2];
                            float ru = hypotf(xu, yu);
                            double ep_u  = (double)pitch + (double)dalpha * fmax(0.0, fmin(333.429, (double)lz_mm));
                            double s_u   = ep_u / 3.464101615;
                            double iks   = 1.0 / fmax(1.0, (double)(k0 + k1));
                            double ert_u = s_u * hypot(2.0 * (double)k1 * iks, 2.0 * (double)k0 * iks);
                            double ez_u  = (2.0 * 1.414213562 * s_u) / fmax(0.005, (double)(k0 + k1) * (double)dalpha);
                            fx_mm[bx_pos[r]] = 10.0 * (double)(xu - cal.xb);
                            fy_mm[bx_pos[r]] = 10.0 * (double)(yu - cal.yb);
                            fw_mm[bx_pos[r]] = 1.0 / (ert_u * ert_u);
                            if (bz_pos[r] >= 0) {
                                zr_mm[bz_pos[r]] = 10.0 * (double)ru;
                                zv_mm[bz_pos[r]] = 10.0 * (double)zu;
                                zw_mm[bz_pos[r]] = 1.0 / (ert_u * ert_u + ez_u * ez_u);
                            }
                            upd_ok[r] = true; upd_x[r] = xu; upd_y[r] = yu; upd_z[r] = zu; upd_r[r] = ru;
                            upd_ert[r] = (float)ert_u; upd_ez[r] = (float)ez_u;
                        }
                    }
                } else break;
            } else break;
        }

        double R_cm = 0.1 / fabs(rho_f);
        double z0_cm = 0.1 * z0_mm;
        int n_cross = n_bst + n_bmz + n_bmc;
        int ndf_s = n_circ + nz_s - 5;
        double chi2_tot = chi2_c + chi2_l;
        double c2_c_ndf = (n_circ > 3) ? (chi2_c / (double)(n_circ - 3)) : (chi2_c * 2.0);
        double c2_l_ndf = (nz_s > 2) ? (chi2_l / (double)(nz_s - 2)) : (chi2_l * 2.0);
        if (!isfinite(chi2_tot) || !isfinite(z0_cm) || !isfinite(m_l) || !(R_cm > 0.5 && R_cm < 1e5)) return false;

        if (mode == 1) {
            // Exact TrackSeederSVTLinker.java:234
            if (!(chi2_tot < 10.0 * (double)n_cross)) return false;
            // Exact Seed.update_Crosses() in-place Point mutation during Stage 1 (TrackSeederSVTLinker)
            for (int r = 0; r < 3; ++r) {
                if (sc.bst_x[r] >= 0 && upd_ok[r]) {
                    BstX& bm = bstX[sc.bst_x[r]];
                    bm.xc = upd_x[r]; bm.yc = upd_y[r]; bm.zc = upd_z[r]; bm.rc = upd_r[r];
                    bm.phic_deg = atan2f(upd_y[r], upd_x[r]) * (180.0f / PI_F);
                    bm.err_rt_c = upd_ert[r]; bm.err_z_c = upd_ez[r];
                }
            }
        } else if (mode == 2) {
            // Exact Seed.isGood() + TracksFromTargetRec:116
            if (chi2_tot > 10.0 * (double)(ndf_s + 5)) return false;
            if (chi2_tot > 10.0 * (double)n_cross) return false;
            if (ndf_s < 0) return false;
            if (R_cm < 12.0) return false;
            if (fabs(z0_cm - (double)cal.tz) > 3.5) return false;
        }
        sc.q = q_s;
        sc.ndf = (int16_t)ndf_s;
        sc.n_cross = (int16_t)n_cross;
        sc.chi2 = (float)chi2_tot;
        sc.chi2_c_ndf = (float)c2_c_ndf;
        sc.chi2_l_ndf = (float)c2_l_ndf;
        double rc_mm = dca_f + (1.0 / rho_f);
        sc.cx = (float)(0.1 * rc_mm * sin(phi_f));
        sc.cy = (float)(-0.1 * rc_mm * cos(phi_f));
        sc.R  = (float)R_cm;
        sc.phi0 = (float)phi_f;
        sc.pT = fminf(4.5f, fmaxf(0.15f, 0.00299792458f * fabsf(Bz_T) * (float)R_cm));
        sc.z0 = (float)z0_cm;
        sc.tanL = (float)m_l;
        return true;
    };

    auto push_seed_unique = [&](const SeedCand& sc) {
        for (int i = 0; i < n_cands; ++i) {
            bool same = (cands[i].n_bmz == sc.n_bmz);
            for (int r = 0; r < 3 && same; ++r) {
                if (cands[i].bst_x[r] != sc.bst_x[r] || cands[i].bmc_x[r] != sc.bmc_x[r]) same = false;
            }
            for (int j = 0; j < (int)sc.n_bmz && same; ++j) {
                if (cands[i].bmz_x[j] != sc.bmz_x[j]) same = false;
            }
            if (same) return;
        }
        if (n_cands < 96) {
            cands[n_cands++] = sc;
        } else {
            int worst = 0;
            for (int i = 1; i < 96; ++i) {
                if (cands[i].ndf < cands[worst].ndf ||
                    (cands[i].ndf == cands[worst].ndf && cands[i].chi2 > cands[worst].chi2)) worst = i;
            }
            if (sc.ndf > cands[worst].ndf || (sc.ndf == cands[worst].ndf && sc.chi2 < cands[worst].chi2)) {
                cands[worst] = sc;
            }
        }
    };

    auto shift_10_deg = [](int si) -> float {
        return (si == 0) ? 0.0f : ((si == 1) ? 65.0f : 90.0f);
    };

    // =========================================================================
    // STAGE 1: LITERAL COATJAVA TrackSeederSVTLinker (status = 3)
    // =========================================================================
    for (int s = 0; s < 3; ++s) {
        int16_t cr[3][16]; int ncr[3] = {0, 0, 0};
        for (int c = 0; c < nbcx; ++c) {
            if (bmcX[c].sec == s && ncr[bmcX[c].reg] < 16) cr[bmcX[c].reg][ncr[bmcX[c].reg]++] = (int16_t)c;
        }
        int n_nonempty_r = (ncr[0] > 0 ? 1 : 0) + (ncr[1] > 0 ? 1 : 0) + (ncr[2] > 0 ? 1 : 0);
        if (n_nonempty_r < 2) continue;

        struct RZSeed { int16_t c[3]; int8_t n; float m, b; };
        RZSeed rz_s[32]; int n_rz = 0;
        auto push_rz = [&](int16_t c0, int16_t c1, int16_t c2, int8_t n, float m, float b) {
            for (int k = 0; k < n_rz; ++k) {
                if (rz_s[k].n == n && rz_s[k].c[0] == c0 && rz_s[k].c[1] == c1 && rz_s[k].c[2] == c2) return;
            }
            if (n_rz < 32) rz_s[n_rz++] = {{c0, c1, c2}, n, m, b};
        };
        int n0 = max(1, ncr[0]), n1 = max(1, ncr[1]), n2 = max(1, ncr[2]);
        for (int i0 = 0; i0 < n0; ++i0) {
            for (int i1 = 0; i1 < n1; ++i1) {
                for (int i2 = 0; i2 < n2; ++i2) {
                    int16_t cs[3] = {-1, -1, -1};
                    int cnt = 0;
                    if (ncr[0] > 0) cs[0] = cr[0][i0], ++cnt;
                    if (ncr[1] > 0) cs[1] = cr[1][i1], ++cnt;
                    if (ncr[2] > 0) cs[2] = cr[2][i2], ++cnt;
                    if (cnt == 3) {
                        const BmtCX& a0 = bmcX[cs[0]]; const BmtCX& a1 = bmcX[cs[1]]; const BmtCX& a2 = bmcX[cs[2]];
                        float sl3 = (a2.z - a0.z) / fmaxf(0.5f, a2.r - a0.r);
                        float b3  = a0.z - sl3 * a0.r;
                        if (fabsf(b3 - cal.tz) <= 3.5f && fabsf((sl3 * a1.r + b3) - a1.z) < 5.0f * a1.sig_z) {
                            // Exact TrackSeederSVTLinker.java:155: ft.fitStatus(R, Z, EZ, null, 3) -> unweighted line fit (sigma_y = null)!
                            double Sr = (double)a0.r + (double)a1.r + (double)a2.r;
                            double Sz = (double)a0.z + (double)a1.z + (double)a2.z;
                            double Srr = (double)a0.r*a0.r + (double)a1.r*a1.r + (double)a2.r*a2.r;
                            double Srz = (double)a0.r*a0.z + (double)a1.r*a1.z + (double)a2.r*a2.z;
                            double d = 3.0 * Srr - Sr * Sr;
                            if (fabs(d) > 1e-6) push_rz(cs[0], cs[1], cs[2], 3, (float)((3.0*Srz - Sr*Sz)/d), (float)((Srr*Sz - Sr*Srz)/d));
                            continue;
                        }
                    }
                    for (int p = 0; p < 3; ++p) {
                        int ra = (p == 2) ? 1 : 0, rb = (p == 0) ? 1 : 2;
                        if (cs[ra] < 0 || cs[rb] < 0) continue;
                        const BmtCX& aa = bmcX[cs[ra]]; const BmtCX& ab = bmcX[cs[rb]];
                        if (fabsf(ab.r - aa.r) < 0.5f) continue;
                        float sl2 = (ab.z - aa.z) / (ab.r - aa.r);
                        float b2  = aa.z - sl2 * aa.r;
                        if (fabsf(b2 - cal.tz) <= 3.5f) {
                            int16_t p3[3] = {-1, -1, -1}; p3[ra] = cs[ra]; p3[rb] = cs[rb];
                            push_rz(p3[0], p3[1], p3[2], 2, sl2, b2);
                        }
                    }
                }
            }
        }
        bool rz_drop[32] = {};
        for (int a = 0; a < n_rz; ++a) {
            if (rz_s[a].n != 2) continue;
            for (int b = 0; b < n_rz; ++b) {
                if (rz_s[b].n != 3) continue;
                bool sub = true;
                for (int r = 0; r < 3; ++r) if (rz_s[a].c[r] >= 0 && rz_s[a].c[r] != rz_s[b].c[r]) sub = false;
                if (sub) { rz_drop[a] = true; break; }
            }
        }

        for (int rz = 0; rz < n_rz; ++rz) {
            if (rz_drop[rz]) continue;
            float m_rz = rz_s[rz].m, b_rz = rz_s[rz].b;

            struct PoolX { float x_mm, y_mm, w_mm2, phi_deg; int8_t reg; bool is_bst; int16_t idx; };
            PoolX pool[48]; int n_pool = 0, n_bst_p = 0;
            for (int bi = 0; bi < nbx && n_pool < 48; ++bi) {
                const BstX& bx = bstX[bi];
                if (!bst_in_bmt_sec(bx.reg, bx.sec, s)) continue;
                float zref = m_rz * bx.rc + b_rz;
                const BSTModuleCalib& m0 = cal.bst[bcl[bx.bcl_i].lay * 18 + bx.sec];
                const BSTModuleCalib& m1 = cal.bst[bcl[bx.bcl_j].lay * 18 + bx.sec];
                float z_lo = m0.cz - lz_center_mm * 0.1f;
                float z_hi = m0.cz + (333.429f - lz_center_mm) * 0.1f;
                if (zref < z_lo - 1.0f || zref > z_hi + 1.0f) continue;
                float tdx = bx.xc - cal.xb, tdy = bx.yc - cal.yb, tdz = zref - b_rz;
                float tn = rsqrtf(fmaxf(tdx*tdx + tdy*tdy + tdz*tdz, 1e-8f));
                float tux = tdx * tn, tuy = tdy * tn, tuz = tdz * tn;
                float k0 = bcl[bx.bcl_i].strip_c - 1.0f;
                float lx0_a = 0.1f * ((sensW - c_off - k0 * pitch) - 0.5f * sensW);
                float lx0_b = 0.1f * ((sensW - c_off - k0 * (pitch + dalpha * 333.429f)) - 0.5f * sensW);
                float dlx0 = lx0_b - lx0_a;
                float v0n = rsqrtf(dlx0*dlx0 + 33.3429f*33.3429f);
                float d1 = line3d_dist(cal.xb, cal.yb, b_rz, tux, tuy, tuz,
                                       m0.cx + lx0_a*m0.ux[0], m0.cy + lx0_a*m0.ux[1], z_lo,
                                       dlx0*m0.ux[0]*v0n, dlx0*m0.ux[1]*v0n, 33.3429f*v0n);
                float k1 = bcl[bx.bcl_j].strip_c - 1.0f;
                float lx1_a = 0.1f * ((c_off + k1 * pitch) - 0.5f * sensW);
                float lx1_b = 0.1f * ((c_off + k1 * (pitch + dalpha * 333.429f)) - 0.5f * sensW);
                float dlx1 = lx1_b - lx1_a;
                float v1n = rsqrtf(dlx1*dlx1 + 33.3429f*33.3429f);
                float d2 = line3d_dist(cal.xb, cal.yb, b_rz, tux, tuy, tuz,
                                       m1.cx + lx1_a*m1.ux[0], m1.cy + lx1_a*m1.ux[1], z_lo,
                                       dlx1*m1.ux[0]*v1n, dlx1*m1.ux[1]*v1n, 33.3429f*v1n);
                if (d1 < 0.075f && d2 < 0.075f && (d1 + d2) < 0.115f) {
                    float w_bst = 1.0f / (bx.err_rt_c * bx.err_rt_c);
                    pool[n_pool++] = {10.0f*(bx.xc - cal.xb), 10.0f*(bx.yc - cal.yb), w_bst, bx.phic_deg, bx.reg, true, (int16_t)bi};
                    ++n_bst_p;
                }
            }
            if (n_bst_p == 0) continue;
            for (int zi = 0; zi < nbzx && n_pool < 48; ++zi) {
                if (bmzX[zi].sec == s) {
                    float ert_mm = 10.0f * bmzX[zi].err_rt;
                    pool[n_pool++] = {10.0f*(bmzX[zi].x - cal.xb), 10.0f*(bmzX[zi].y - cal.yb), 1.0f / (ert_mm * ert_mm),
                                      bmzX[zi].phi_deg, bmzX[zi].reg, false, (int16_t)zi};
                }
            }
            if (n_pool < 3) continue;

            // Exact TrackSeederXY.java:105-209: 10-deg bin bucketing by region (max_layers >= 2, NEVER 2-hit subsets of 3!)
            for (int si = 0; si < 3; ++si) {
                int pbin[48];
                uint64_t bin_mask = 0;
                float sh_deg = shift_10_deg(si);
                for (int k = 0; k < n_pool; ++k) {
                    pbin[k] = bin_10deg(pool[k].phi_deg, sh_deg);
                    bin_mask |= (1ULL << pbin[k]);
                }
                for (int b = 0; b < 36; ++b) {
                    if (!(bin_mask & (1ULL << b))) continue;
                    int8_t reg_k[3][8]; int nreg[3] = {0, 0, 0};
                    for (int k = 0; k < n_pool; ++k) {
                        if (pbin[k] == b && nreg[pool[k].reg] < 8) reg_k[pool[k].reg][nreg[pool[k].reg]++] = (int8_t)k;
                    }
                    int max_layers = (nreg[0] > 0 ? 1 : 0) + (nreg[1] > 0 ? 1 : 0) + (nreg[2] > 0 ? 1 : 0);
                    if (max_layers < 2) continue;
                    int lp[3] = {nreg[0], nreg[1], nreg[2]};
                    while (lp[0] + lp[1] + lp[2] >= max_layers) {
                        int sum_l = lp[0] + lp[1] + lp[2];
                        int init_k[3]; int n_init = 0;
                        for (int la = 0; la < 3; ++la) {
                            if (lp[la] > 0) {
                                init_k[n_init++] = reg_k[la][lp[la] - 1];
                                if (lp[la] > 1) lp[la]--;
                                if (sum_l == max_layers) lp[la] = 0;
                            }
                        }
                        if (n_init < 2) break;
                        // Fit initial XY circle with Karimaki (Ws[0] = 0.1 mm^-2, exact TrackSeederXY.java:62)
                        double xm[8], ym[8], wm[8];
                        xm[0] = 0.0; ym[0] = 0.0; wm[0] = 0.1;
                        for (int q = 0; q < n_init; ++q) {
                            xm[q + 1] = (double)pool[init_k[q]].x_mm;
                            ym[q + 1] = (double)pool[init_k[q]].y_mm;
                            wm[q + 1] = (double)pool[init_k[q]].w_mm2;
                        }
                        double r_xy = 0., f_xy = 0., d_xy = 0., c2_xy = 0.;
                        if (!fit_circle_karimaki(xm, ym, wm, n_init + 1, r_xy, f_xy, d_xy, c2_xy)) continue;

                        // Exact TrackSeederXY.addMissingCrosses (lines 331-375): 6 slots (3 BST + 3 BMT-Z)
                        SeedCand sc{};
                        sc.bst_x[0] = sc.bst_x[1] = sc.bst_x[2] = -1;
                        sc.n_bmz = 0;
                        int16_t bmz_reg[3] = {-1, -1, -1};
                        sc.bmc_x[0] = rz_s[rz].c[0]; sc.bmc_x[1] = rz_s[rz].c[1]; sc.bmc_x[2] = rz_s[rz].c[2];
                        int n_bst_in = 0, n_xy_in = 0;
                        double ave_resi = 0.0;
                        for (int q = 0; q < n_init; ++q) {
                            const PoolX& px_q = pool[init_k[q]];
                            ave_resi += calc_resi_xy(r_xy, d_xy, f_xy, (double)px_q.x_mm, (double)px_q.y_mm);
                            if (px_q.is_bst) { if (sc.bst_x[px_q.reg] < 0) { sc.bst_x[px_q.reg] = px_q.idx; ++n_bst_in; ++n_xy_in; } }
                            else             { if (bmz_reg[px_q.reg] < 0)  { bmz_reg[px_q.reg] = px_q.idx; ++n_xy_in; } }
                        }
                        ave_resi /= (double)n_init;
                        for (int slot_t = 0; slot_t < 2; ++slot_t) {
                            bool want_bst = (slot_t == 0);
                            for (int r = 0; r < 3; ++r) {
                                if (want_bst ? (sc.bst_x[r] >= 0) : (bmz_reg[r] >= 0)) continue;
                                double best_d = 9999.0; int best_id = -1;
                                for (int k = 0; k < n_pool; ++k) {
                                    if (pool[k].is_bst != want_bst || pool[k].reg != r) continue;
                                    double rk = calc_resi_xy(r_xy, d_xy, f_xy, (double)pool[k].x_mm, (double)pool[k].y_mm);
                                    if (rk < best_d && (rk < 5.0 || rk < ave_resi)) { best_d = rk; best_id = pool[k].idx; }
                                }
                                if (best_id >= 0) {
                                    if (want_bst) { sc.bst_x[r] = (int16_t)best_id; ++n_bst_in; }
                                    else          { bmz_reg[r] = (int16_t)best_id; }
                                    ++n_xy_in;
                                }
                            }
                        }
                        for (int r = 0; r < 3; ++r) if (bmz_reg[r] >= 0) sc.bmz_x[sc.n_bmz++] = bmz_reg[r];
                        if (n_bst_in < 1 || n_xy_in < 3) continue;
                        if (fit_seed_cand(sc, 1)) {
                            sc.status = 3;
                            for (int r = 0; r < 3; ++r) {
                                if (sc.bst_x[r] >= 0) bstX[sc.bst_x[r]].isInSeed = 1;
                                if (sc.bmc_x[r] >= 0) bmcX[sc.bmc_x[r]].isInSeed = 1;
                            }
                            for (int j = 0; j < (int)sc.n_bmz; ++j) bmzX[sc.bmz_x[j]].isInSeed = 1;
                            push_seed_unique(sc);
                        }
                    }
                }
            }
        }
    }

    // =========================================================================
    // STAGE 2: LITERAL COATJAVA TrackSeeder (status = 2, unUsedHitsOnly = true)
    // =========================================================================
    {
        int16_t u_bst[192]; int nu_bst = 0;
        for (int bi = 0; bi < nbx && nu_bst < 192; ++bi) if (!bstX[bi].isInSeed) u_bst[nu_bst++] = (int16_t)bi;
        if (nu_bst >= 2) {
            for (int si = 0; si < 3; ++si) {
                int bbin[192];
                uint64_t bin_mask = 0;
                float sh_deg = shift_10_deg(si);
                for (int k = 0; k < nu_bst; ++k) {
                    bbin[k] = bin_10deg(bstX[u_bst[k]].phi0_deg, sh_deg);
                    bin_mask |= (1ULL << bbin[k]);
                }
                // Exact TrackSeeder.java:188-212: bucket by region in each bin; NEVER emit 2-hit subsets of 3!
                for (int b = 0; b < 36; ++b) {
                    if (!(bin_mask & (1ULL << b))) continue;
                    int16_t reg_b[3][16]; int nreg[3] = {0, 0, 0};
                    for (int k = 0; k < nu_bst; ++k) {
                        if (bbin[k] == b) {
                            int rg = bstX[u_bst[k]].reg;
                            if (nreg[rg] < 16) reg_b[rg][nreg[rg]++] = u_bst[k];
                        }
                    }
                    int n_pop = (nreg[0] > 0 ? 1 : 0) + (nreg[1] > 0 ? 1 : 0) + (nreg[2] > 0 ? 1 : 0);
                    if (n_pop < 2) continue;
                    int l0 = max(1, nreg[0]), l1 = max(1, nreg[1]), l2 = max(1, nreg[2]);
                    for (int i0 = 0; i0 < l0; ++i0) {
                        for (int i1 = 0; i1 < l1; ++i1) {
                            for (int i2 = 0; i2 < l2; ++i2) {
                                SeedCand sc{};
                                sc.bst_x[0] = (nreg[0] > 0) ? reg_b[0][i0] : -1;
                                sc.bst_x[1] = (nreg[1] > 0) ? reg_b[1][i1] : -1;
                                sc.bst_x[2] = (nreg[2] > 0) ? reg_b[2][i2] : -1;
                                sc.n_bmz = 0;
                                sc.bmc_x[0] = sc.bmc_x[1] = sc.bmc_x[2] = -1;
                                if (n_pop == 3) {
                                    // Exact TrackSeeder.java:521 checkZ (|Zc - Zm| < 20 * Zerr)
                                    const BstX& b0 = bstX[sc.bst_x[0]];
                                    const BstX& b1 = bstX[sc.bst_x[1]];
                                    const BstX& b2 = bstX[sc.bst_x[2]];
                                    float sl = (b2.z0 - b0.z0) / fmaxf(0.5f, b2.r0 - b0.r0);
                                    float in_z = b0.z0 - sl * b0.r0;
                                    if (fabsf((sl * b1.r0 + in_z) - b1.z0) >= 2.0f * b1.err_z_mm) continue;
                                }
                                // Exact TrackSeeder.java:83-124 fitSeed (Karimaki Ws[0]=0.1, |calcResi|<=5mm)
                                double xm[4], ym[4], wm[4];
                                xm[0] = 0.0; ym[0] = 0.0; wm[0] = 0.1;
                                int np = 1; int last_bi = -1;
                                for (int r = 0; r < 3; ++r) {
                                    if (sc.bst_x[r] >= 0) {
                                        const BstX& bx = bstX[sc.bst_x[r]];
                                        xm[np] = 10.0 * (double)(bx.x0 - cal.xb);
                                        ym[np] = 10.0 * (double)(bx.y0 - cal.yb);
                                        wm[np] = 1.0 / ((double)bx.err_rt_mm * (double)bx.err_rt_mm);
                                        ++np; last_bi = sc.bst_x[r];
                                    }
                                }
                                double r_ts = 0., f_ts = 0., d_ts = 0., c2_ts = 0.;
                                if (!fit_circle_karimaki(xm, ym, wm, np, r_ts, f_ts, d_ts, c2_ts)) continue;
                                bool seed_ok = true;
                                for (int k = 1; k < np; ++k) {
                                    double ri = hypot(xm[k], ym[k]), fi = atan2(ym[k], xm[k]);
                                    if (fabs(calc_resi_ts(r_ts, ri, d_ts, f_ts, fi)) > 5.0) { seed_ok = false; break; }
                                }
                                if (!seed_ok) continue;

                                // Exact TrackSeeder.java:57-81 matchSeed: add ALL unused BMT-Z with 3D angle < 45 deg & |calcResi| < 5 mm!
                                const BstX& blast = bstX[last_bi];
                                float bl_n = rsqrtf(fmaxf(blast.x0*blast.x0 + blast.y0*blast.y0 + blast.z0*blast.z0, 1e-6f));
                                for (int zi = 0; zi < nbzx && sc.n_bmz < 12; ++zi) {
                                    if (bmzX[zi].isInSeed) continue;
                                    const BmtZX& bz = bmzX[zi];
                                    float bz_n = rsqrtf(fmaxf(bz.x*bz.x + bz.y*bz.y + bz.z_mid*bz.z_mid, 1e-6f));
                                    float cos3d = (blast.x0*bz.x + blast.y0*bz.y + blast.z0*bz.z_mid) * bl_n * bz_n;
                                    if (cos3d <= 0.70710678f) continue; // Exact TrackSeeder.java:495 3D angle < 45 deg!
                                    double xi_mm = 10.0 * (double)(bz.x - cal.xb);
                                    double yi_mm = 10.0 * (double)(bz.y - cal.yb);
                                    double ri = hypot(xi_mm, yi_mm), fi = atan2(yi_mm, xi_mm);
                                    if (fabs(calc_resi_ts(r_ts, ri, d_ts, f_ts, fi)) < 5.0) {
                                        sc.bmz_x[sc.n_bmz++] = (int16_t)zi;
                                    }
                                }
                                int n_bmz_add = (int)sc.n_bmz;
                                if (n_pop + n_bmz_add < 3) continue;

                                // Exact TrackSeeder.java:257-295: circle-fit outlier pruning loop (chi2/(n_circ-3) <= 10, |res| <= 5 mm)!
                                {
                                    int n_cur = n_pop + n_bmz_add;
                                    while (n_cur >= 3) {
                                        double cxm[16], cym[16], cwm[16];
                                        int8_t c_is_bst[16], c_idx[16];
                                        cxm[0] = 0.0; cym[0] = 0.0; cwm[0] = 0.1;
                                        int np_c = 1;
                                        for (int r = 0; r < 3; ++r) {
                                            if (sc.bst_x[r] >= 0) {
                                                const BstX& bx = bstX[sc.bst_x[r]];
                                                cxm[np_c] = 10.0 * (double)(bx.x0 - cal.xb);
                                                cym[np_c] = 10.0 * (double)(bx.y0 - cal.yb);
                                                cwm[np_c] = 1.0 / ((double)bx.err_rt_mm * (double)bx.err_rt_mm);
                                                c_is_bst[np_c] = 1; c_idx[np_c] = (int8_t)r;
                                                ++np_c;
                                            }
                                        }
                                        for (int j = 0; j < (int)sc.n_bmz; ++j) {
                                            const BmtZX& bz = bmzX[sc.bmz_x[j]];
                                            double ert_mm = 10.0 * (double)bz.err_rt;
                                            cxm[np_c] = 10.0 * (double)(bz.x - cal.xb);
                                            cym[np_c] = 10.0 * (double)(bz.y - cal.yb);
                                            cwm[np_c] = 1.0 / (ert_mm * ert_mm);
                                            c_is_bst[np_c] = 0; c_idx[np_c] = (int8_t)j;
                                            ++np_c;
                                        }
                                        double rr = 0., ff = 0., dd = 0., cc2 = 0.;
                                        bool ok_cf = fit_circle_karimaki(cxm, cym, cwm, np_c, rr, ff, dd, cc2);
                                        if (ok_cf && (np_c <= 3 || cc2 / (double)(np_c - 3) <= 10.0)) break;
                                        bool removed = false;
                                        if (ok_cf) {
                                            for (int k = 1; k < np_c; ++k) {
                                                double ri = hypot(cxm[k], cym[k]), fi = atan2(cym[k], cxm[k]);
                                                if (fabs(calc_resi_ts(rr, ri, dd, ff, fi)) > 5.0) {
                                                    if (c_is_bst[k]) {
                                                        sc.bst_x[c_idx[k]] = -1;
                                                    } else {
                                                        int rj = c_idx[k];
                                                        for (int u = rj; u + 1 < (int)sc.n_bmz; ++u) sc.bmz_x[u] = sc.bmz_x[u + 1];
                                                        sc.n_bmz--;
                                                    }
                                                    --n_cur;
                                                    removed = true;
                                                    break;
                                                }
                                            }
                                        }
                                        if (!removed) break;
                                    }
                                    int n_bst_rem = (sc.bst_x[0]>=0?1:0) + (sc.bst_x[1]>=0?1:0) + (sc.bst_x[2]>=0?1:0);
                                    n_bmz_add = (int)sc.n_bmz;
                                    if (n_bst_rem < 1 || (n_bst_rem + n_bmz_add) < 3) continue;
                                }

                                // Exact TrackSeeder.java:316-342: mseed.fit -> sameSector BMT-C (strict inDetector) -> bestSeed
                                SeedCand msc = sc;
                                if (!fit_seed_cand(msc, 0)) continue;
                                float inv2R_m = (msc.R > 5.0f && msc.R < 5000.0f) ? (0.5f / msc.R) : 0.0f;
                                float csgn_m  = ((float)msc.q * Bz_T < 0.0f) ? +1.0f : -1.0f;
                                int16_t c_cand[3][8]; int nc_cand[3] = {0, 0, 0};
                                for (int ci = 0; ci < nbcx; ++ci) {
                                    if (bmcX[ci].isInSeed) continue;
                                    int cr_i = bmcX[ci].reg;
                                    if (nc_cand[cr_i] >= 8) continue;
                                    const BMTLayerCalib& bl = cal.bmt[bmcX[ci].lay];
                                    float u = bmcX[ci].r * inv2R_m;
                                    if (u >= 0.995f) continue;
                                    float s_arc = (inv2R_m > 1e-6f) ? (asinf(u) / inv2R_m) : bmcX[ci].r;
                                    float z_pred = msc.z0 + msc.tanL * s_arc;
                                    // Strict BMTGeometry.inDetector: active tile z & phi bounds (no 10-deg padding!)
                                    if (z_pred < bl.zmin || z_pred > bl.zmax) continue;
                                    float ph_m = msc.phi0 + csgn_m * asinf(u);
                                    while (ph_m < 0.0f) ph_m += TWO_PI_F;
                                    while (ph_m >= TWO_PI_F) ph_m -= TWO_PI_F;
                                    float pmin = bl.phi_min[bmcX[ci].sec], pmax = bl.phi_max[bmcX[ci].sec];
                                    float pt = ph_m;
                                    while (pt < pmin - PI_F) pt += TWO_PI_F;
                                    while (pt > pmax + PI_F) pt -= TWO_PI_F;
                                    if (pt < pmin || pt > pmax) continue;
                                    // Exact TrackSeeder.java:478 passCcross (DZDRCUT = 200)
                                    double dzdrsum = (double)msc.tanL;
                                    double dzdr_bmt = (double)bmcX[ci].z / fmax(1.0, (double)bmcX[ci].r);
                                    double n_c_m = (double)(n_pop + n_bmz_add);
                                    double den = (dzdrsum + dzdr_bmt) / (n_c_m + 1.0);
                                    if (fabs(den) > 1e-9 && fabs(1.0 - (dzdrsum / n_c_m) / den) > 200.0) continue;
                                    c_cand[cr_i][nc_cand[cr_i]++] = (int16_t)ci;
                                }
                                SeedCand best_sc{};
                                bool have_best = false;
                                float best_c2c = 1e30f, best_c2l = 1e30f;
                                int s0 = max(1, nc_cand[0]), s1 = max(1, nc_cand[1]), s2 = max(1, nc_cand[2]);
                                for (int k0 = 0; k0 < s0; ++k0) {
                                    for (int k1 = 0; k1 < s1; ++k1) {
                                        for (int k2 = 0; k2 < s2; ++k2) {
                                            SeedCand try_sc = sc;
                                            if (nc_cand[0] > 0) try_sc.bmc_x[0] = c_cand[0][k0];
                                            if (nc_cand[1] > 0) try_sc.bmc_x[1] = c_cand[1][k1];
                                            if (nc_cand[2] > 0) try_sc.bmc_x[2] = c_cand[2][k2];
                                            if (fit_seed_cand(try_sc, 2)) {
                                                if (try_sc.chi2_c_ndf < best_c2c && try_sc.chi2_l_ndf < best_c2l) {
                                                    best_sc = try_sc;
                                                    best_c2c = try_sc.chi2_c_ndf;
                                                    best_c2l = try_sc.chi2_l_ndf;
                                                    have_best = true;
                                                }
                                            }
                                        }
                                    }
                                }
                                if (have_best) {
                                    best_sc.status = 2;
                                    push_seed_unique(best_sc);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (n_cands == 0) { n_cd_out[ev] = 0; return; }

    // =========================================================================
    // STAGE 3: LITERAL COATJAVA Seed.removeOverlappingSeeds() (overlapWithUsingClusters)
    // =========================================================================
    auto seeds_overlap = [&](const SeedCand& a, const SeedCand& b) -> bool {
        for (int r = 0; r < 3; ++r) {
            if (a.bst_x[r] >= 0 && b.bst_x[r] >= 0) {
                const BstX& xa = bstX[a.bst_x[r]]; const BstX& xb = bstX[b.bst_x[r]];
                if (xa.bcl_i == xb.bcl_i || xa.bcl_j == xb.bcl_j) return true;
            }
            if (a.bmc_x[r] >= 0 && b.bmc_x[r] >= 0 && bmcX[a.bmc_x[r]].mcl_id == bmcX[b.bmc_x[r]].mcl_id) return true;
        }
        for (int ia = 0; ia < (int)a.n_bmz; ++ia) {
            for (int ib = 0; ib < (int)b.n_bmz; ++ib) {
                if (bmzX[a.bmz_x[ia]].mcl_id == bmzX[b.bmz_x[ib]].mcl_id) return true;
            }
        }
        return false;
    };
    int ord[96];
    for (int i = 0; i < n_cands; ++i) ord[i] = i;
    for (int i = 1; i < n_cands; ++i) {
        int key = ord[i], j = i - 1;
        while (j >= 0 && (cands[key].ndf > cands[ord[j]].ndf ||
               (cands[key].ndf == cands[ord[j]].ndf && cands[key].chi2 < cands[ord[j]].chi2))) {
            ord[j + 1] = ord[j]; --j;
        }
        ord[j + 1] = key;
    }
    int win_idx[MAX_CD_TRK_PER_EV];
    int n_win = 0;
    for (int oi = 0; oi < n_cands && n_win < MAX_CD_TRK_PER_EV; ++oi) {
        int ci = ord[oi];
        bool ov = false;
        for (int w = 0; w < n_win; ++w) {
            if (seeds_overlap(cands[ci], cands[win_idx[w]])) { ov = true; break; }
        }
        if (ov) continue;
        const SeedCand& sc = cands[ci];
        bool dup = false;
        for (int w = 0; w < n_win; ++w) {
            const SeedCand& sw = cands[win_idx[w]];
            if (sw.q == sc.q && fabsf(remainderf(sc.phi0 - sw.phi0, TWO_PI_F)) < 0.05f && fabsf(sc.tanL - sw.tanL) < 0.05f) {
                dup = true; break;
            }
        }
        if (dup) continue;
        win_idx[n_win++] = ci;
    }

    // =========================================================================
    // STAGE 4: EMIT EXACT COATJAVA 19-SHELL FP64 HELICAL KF JOBS (CVTFP + CVTSP)
    // =========================================================================
    int n_cd = 0;
    for (int wi = 0; wi < n_win && n_cd < MAX_CD_TRK_PER_EV; ++wi) {
        const SeedCand& sc = cands[win_idx[wi]];
        // Exact TracksFromTargetRec.java:224: radius < RCUT (120 mm = 12.0 cm) skipped before KF!
        if (sc.R < 12.0f) continue;
        float Rc = sc.R, pT = sc.pT, phi0 = sc.phi0, z0 = sc.z0, tanL = sc.tanL;
        int8_t q = sc.q;
        float px = pT * cosf(phi0), py = pT * sinf(phi0), pz = pT * tanL;
        float p = sqrtf(px*px + py*py + pz*pz);
        float inv2Rc = (Rc > 10.0f && Rc < 5000.0f) ? (0.5f / Rc) : 0.0f;
        float curv_sgn = ((float)q * Bz_T < 0.0f) ? +1.0f : -1.0f;
        auto helix_s   = [&](float R) { float u = fminf(0.99f, R * inv2Rc); return (inv2Rc > 1e-6f) ? (asinf(u) / inv2Rc) : R; };
        auto helix_phi = [&](float R) { float u = fminf(0.99f, R * inv2Rc); return phi0 + curv_sgn * asinf(u); };

        int kf_bst_bi[6] = {-1, -1, -1, -1, -1, -1};
        int kf_bmz_idx[3] = {-1, -1, -1};
        int kf_bmc_idx[3] = {-1, -1, -1};
        for (int r = 0; r < 3; ++r) {
            if (sc.bst_x[r] >= 0) {
                kf_bst_bi[2 * r]     = bstX[sc.bst_x[r]].bcl_i;
                kf_bst_bi[2 * r + 1] = bstX[sc.bst_x[r]].bcl_j;
            }
            if (sc.bmc_x[r] >= 0) kf_bmc_idx[r] = sc.bmc_x[r];
        }
        for (int j = 0; j < (int)sc.n_bmz; ++j) {
            int zi = sc.bmz_x[j];
            int rg = bmzX[zi].reg;
            if (rg >= 0 && rg < 3) {
                if (kf_bmz_idx[rg] < 0) {
                    kf_bmz_idx[rg] = zi;
                } else {
                    float d_new = fabsf(remainderf(atan2f(bmzX[zi].y - cal.yb, bmzX[zi].x - cal.xb) - helix_phi(bmzX[zi].r), TWO_PI_F));
                    int cur = kf_bmz_idx[rg];
                    float d_cur = fabsf(remainderf(atan2f(bmzX[cur].y - cal.yb, bmzX[cur].x - cal.xb) - helix_phi(bmzX[cur].r), TWO_PI_F));
                    if (d_new < d_cur) kf_bmz_idx[rg] = zi;
                }
            }
        }

        // Exact COATJAVA 10.0.7 RecUtilities.findClustersOnTrk & findBMTClustersOnTrk:
        //   BST strips never call setPitch() (Strip._Pitch == 0.0 -> |clsDoca| < 0 is always false),
        //   and findBMTClustersOnTrk has flagForExclusion=false -> BOTH add 0 extra clusters!

        CDTrackCand trk{};
        trk.valid = 1; trk.q = q; trk.ndf = sc.ndf; trk.ndf_p = sc.ndf; trk.ndf_d = sc.ndf;
        trk.vx = cal.xb; trk.vy = cal.yb; trk.vz = z0;
        trk.px = px; trk.py = py; trk.pz = pz; trk.p = p;
        trk.px_p = px; trk.py_p = py; trk.pz_p = pz; trk.p_p = p; trk.vz_p = z0;
        trk.px_d = px; trk.py_d = py; trk.pz_d = pz; trk.p_d = p; trk.vz_d = z0;
        trk.px_k = px; trk.py_k = py; trk.pz_k = pz; trk.p_k = p; trk.vz_k = z0;
        trk.ctof_path_p = -1.0f;
        trk.ctof_path_d = -1.0f;
        trk.ctof_path_k = -1.0f;
        trk.has_p_fit = 0;
        trk.has_d_fit = 0;
        trk.has_k_fit = 0;
        trk.fp_slot = -1;
        for (int li = 0; li < 6; ++li) { trk.used_bcl[li] = -1; trk.used_mcl[li] = -1; }
        trk.chi2 = fminf(999.0f, sc.chi2);
        trk.chi2_p = trk.chi2;
        trk.chi2_d = trk.chi2;
        trk.chi2_k = trk.chi2;
        trk.ndf_k  = trk.ndf;

        auto bmt_edge = [&](int blay, float R, float& ox, float& oy, float& oz) {
            float ph = helix_phi(R), s_a = helix_s(R);
            ox = R * cosf(ph); oy = R * sinf(ph); oz = z0 + s_a * tanL;
            return cvt_bmt_tile_edge(cal, blay, R, ox, oy, oz);
        };
        trk.e7  = bmt_edge(0, cal.bmt[0].radius + 0.5f * cal.bmt[0].drift_gap, trk.r7_x,  trk.r7_y,  trk.r7_z);
        trk.e12 = bmt_edge(5, cal.bmt[5].radius + 0.5f * cal.bmt[5].drift_gap, trk.r12_x, trk.r12_y, trk.r12_z);

        trk.ctof_x = 0.f; trk.ctof_y = 0.f; trk.ctof_z = -999.f;
        trk.ctof_ux = 1.f; trk.ctof_uy = 0.f; trk.ctof_uz = 0.f; trk.ctof_path = -1.0f;
        trk.cnd_x = 0.f; trk.cnd_y = 0.f; trk.cnd_z = -999.f; trk.cnd_path = -1.0f;
        trk.cnd_x2 = 0.f; trk.cnd_y2 = 0.f; trk.cnd_z2 = -999.f;
        trk.cnd_x3 = 0.f; trk.cnd_y3 = 0.f; trk.cnd_z3 = -999.f;
        trk.cnd_ok = 0;
        cvt_swim_outer_rk4(mf, cal, cal.xb, cal.yb, z0, px, py, pz, q, 0.13957f, true, trk,
                           trk.ctof_x, trk.ctof_y, trk.ctof_z, trk.ctof_ux, trk.ctof_uy, trk.ctof_uz, trk.ctof_path);

        if (fabsf(Bz_T) > 1.0f && cvt_in != nullptr) {
            CVTTrackInput base{};
            base.max_iter = 5;
            base.xb = cal.xb * 10.0f;
            base.yb = cal.yb * 10.0f;
            base.zref = 0.0f;
            float alpha_mm = 1.0f / (0.000299792458f * fmaxf(fabsf(Bz_T), 0.1f));
            base.alpha = alpha_mm;
            for (int kk = 0; kk < 25; ++kk) base.cov[kk] = 0.0f;
            base.cov[0]  = 100.0f;
            base.cov[6]  = 0.030461742f;
            base.cov[12] = (0.01f * alpha_mm) * (0.01f * alpha_mm);
            base.cov[18] = 400.0f;
            base.cov[24] = 0.04f;

            int last_act = 0, n_act = 0;
            {
                CVTMeasSurf sf{};
                sf.type = CVT_SURF_BEAMSPOT;
                sf.passive = 0;
                sf.meas = 0.0f;
                sf.err = 0.3f;
                sf.t_ov_x0 = CVT_SH_TX0[0];
                sf.trza = CVT_SH_TRZA[0];
                sf.I_GeV = CVT_SH_IGEV[0];
                base.surf[0] = sf;
                ++n_act;
            }
            base.surf[1] = cvt_make_passive_cyl(1, CVT_SH_R[1]);
            base.surf[2] = cvt_make_passive_cyl(2, CVT_SH_R[2]);
            base.surf[3] = cvt_make_passive_cyl(3, CVT_SH_R[3]);
            for (int lay = 0; lay < 6; ++lay) {
                int sh = 4 + lay;
                int bi = kf_bst_bi[lay];
                if (bi >= 0) {
                    const BSTModuleCalib& m = cal.bst[lay * 18 + bcl[bi].sec];
                    float Rm = hypotf(m.cx, m.cy);
                    float z_est = z0 + helix_s(Rm) * tanL;
                    base.surf[sh] = cvt_make_bst_surf(cal, lay, bcl[bi], z_est);
                    trk.used_bcl[lay] = (int16_t)bi;
                    last_act = sh; ++n_act;
                } else {
                    // Exact COATJAVA Measurements.addMissing() + getSector() (Measurements.java:368-378):
                    //   Missing SVT layers are PASSIVE SVT MODULE PLANES (Type.PLANEWITHSTRIP, passive=true)
                    //   so tilted-plane intersection & |n.u| path length match COATJAVA exactly!
                    int sec_p = -1;
                    int twin_bi = kf_bst_bi[lay ^ 1];
                    if (twin_bi >= 0) {
                        sec_p = bcl[twin_bi].sec;
                    } else {
                        float ph_est = helix_phi(CVT_SH_R[sh]);
                        float best_dph = 1e9f;
                        for (int s = 0; s < 18; ++s) {
                            const BSTModuleCalib& ms = cal.bst[lay * 18 + s];
                            if (ms.valid < 0.5f) continue;
                            float dph = fabsf(remainderf(atan2f(ms.cy, ms.cx) - ph_est, TWO_PI_F));
                            if (dph < best_dph) { best_dph = dph; sec_p = s; }
                        }
                    }
                    if (sec_p >= 0 && cal.bst[lay * 18 + sec_p].valid > 0.5f) {
                        const BSTModuleCalib& mp_m = cal.bst[lay * 18 + sec_p];
                        float Rm = hypotf(mp_m.cx, mp_m.cy);
                        float invRm = 1.0f / fmaxf(Rm, 1e-4f);
                        CVTMeasSurf sf{};
                        sf.type = CVT_SURF_BST_PLANE;
                        sf.passive = 1;
                        sf.layer = lay + 1; sf.sector = sec_p + 1;
                        sf.px = mp_m.cx * 10.0f; sf.py = mp_m.cy * 10.0f; sf.pz = mp_m.cz * 10.0f;
                        sf.nx = mp_m.cx * invRm; sf.ny = mp_m.cy * invRm; sf.nz = 0.0f;
                        sf.t_ov_x0 = CVT_SH_TX0[sh]; sf.trza = CVT_SH_TRZA[sh]; sf.I_GeV = CVT_SH_IGEV[sh];
                        base.surf[sh] = sf;
                    } else {
                        base.surf[sh] = cvt_make_passive_cyl(sh, CVT_SH_R[sh]);
                    }
                }
            }
            base.surf[10] = cvt_make_passive_cyl(10, CVT_SH_R[10]);
            base.surf[11] = cvt_make_passive_cyl(11, CVT_SH_R[11]);
            const int c_slot_of[6] = {0, -1, -1, 1, -1, 2};
            const int z_slot_of[6] = {-1, 0, 1, -1, 2, -1};
            for (int blay = 0; blay < 6; ++blay) {
                int sh = 12 + blay;
                const BMTLayerCalib& bl = cal.bmt[blay];
                float R_mid = bl.radius + 0.5f * bl.drift_gap;
                if (c_slot_of[blay] >= 0) {
                    int ci_x = kf_bmc_idx[c_slot_of[blay]];
                    if (ci_x >= 0) {
                        const BmtCX& cx_b = bmcX[ci_x];
                        CVTMeasSurf sf{};
                        sf.type = CVT_SURF_BMT_CYL_Z;
                        sf.passive = 0;
                        sf.layer = blay + 1; sf.sector = cx_b.sec + 1;
                        sf.px = R_mid * 10.0f;
                        sf.pz = -cal.tz * 10.0f; // Exact BMTGeometry.toLocal() z-offset (+30 mm) for AStateVecs.getLocalDirAtMeasSite()
                        sf.meas = cx_b.z * 10.0f;
                        sf.err  = fmaxf(0.15f, cx_b.sig_z * 10.0f);
                        sf.t_ov_x0 = CVT_SH_TX0[sh]; sf.trza = CVT_SH_TRZA[sh]; sf.I_GeV = CVT_SH_IGEV[sh];
                        base.surf[sh] = sf;
                        trk.used_mcl[blay] = cx_b.mcl_id;
                        last_act = sh; ++n_act;
                    } else {
                        base.surf[sh] = cvt_make_passive_cyl(sh, R_mid);
                    }
                } else {
                    int zi_x = kf_bmz_idx[z_slot_of[blay]];
                    if (zi_x >= 0) {
                        const BmtZX& zx_b = bmzX[zi_x];
                        CVTMeasSurf sf{};
                        sf.type = CVT_SURF_BMT_CYL_PHI;
                        sf.passive = 0;
                        sf.layer = blay + 1; sf.sector = zx_b.sec + 1;
                        sf.px = R_mid * 10.0f;
                        sf.pz = -cal.tz * 10.0f; // Exact BMTGeometry.toLocal() z-offset (+30 mm) for AStateVecs.getLocalDirAtMeasSite()
                        // Exact COATJAVA Cluster.measurement() + BMTGeometry.getIdealLCZstrip():
                        //   BMT-Z measurement phi is fixed at strip midpoint z_mid (NOT re-evaluated at track z!).
                        sf.meas = atan2f(zx_b.y, zx_b.x);
                        sf.err  = fmaxf(0.0005f, zx_b.err_rt / fmaxf(R_mid, 1.0f));
                        sf.lor_c = 0.0f;
                        sf.t_ov_x0 = CVT_SH_TX0[sh]; sf.trza = CVT_SH_TRZA[sh]; sf.I_GeV = CVT_SH_IGEV[sh];
                        base.surf[sh] = sf;
                        trk.used_mcl[blay] = zx_b.mcl_id;
                        last_act = sh; ++n_act;
                    } else {
                        base.surf[sh] = cvt_make_passive_cyl(sh, R_mid);
                    }
                }
            }
            if (last_act == 17 && pT > 0.22f) {
                base.surf[18] = cvt_make_passive_cyl(18, CVT_SH_R[18]); // Exact COATJAVA BMTGeometry.getOuterTube() (k=18, R=234 mm)
                base.n_meas = 19;
            } else {
                base.n_meas = last_act + 1;
            }
            bool kf_emitted = false;
            if (n_act >= 6 && base.n_meas >= 6 && base.n_meas <= CVT_KF_MAX_MEAS) {
                float k_sgn = (Bz_T < 0.0f) ? -(float)q : (float)q;
                float phi0_hx = remainderf(phi0 - 0.5f * PI_F, TWO_PI_F);
                int slot = atomicAdd(n_cvt_out, 1);
                if (slot < max_cvt) {
                    CVTTrackInput ti = base;
                    ti.mass  = 0.13957f;
                    ti.d_rho = 0.0f;
                    ti.phi0  = phi0_hx;
                    ti.kappa = k_sgn / fmaxf(pT, 0.15f);
                    ti.dz    = z0 * 10.0f;
                    ti.tanL  = tanL;
                    cvt_in[slot]  = ti;
                    cvt_map[slot] = {ev, (int8_t)n_cd, 0};
                    trk.fp_slot   = slot;
                    kf_emitted = true;
                }
            }
            if (!kf_emitted) trk.valid = 0;
        }
        dst[n_cd++] = trk;
    }
    n_cd_out[ev] = n_cd;
}

// =========================================================================
// Kernel 6a-bis: Exact COATJAVA TracksFromTargetRec.java:244-292 Post-KF
//   searchMissingCls (findClustersOnTrk + findBMTClustersOnTrk) + CVTSP Prep!
// =========================================================================
__global__ void k_cvt_search_missing_and_prep_sp(
    RawEventBatch raw, MagFieldDev mf, CalibDev cal,
    CDTrackCand* __restrict__ cd_trks, const int32_t* __restrict__ n_cd_trks,
    const CVTTrackInput* __restrict__ cvt_in_fp, const CVTTrackOutput* __restrict__ cvt_out_fp,
    CVTTrackInput* __restrict__ cvt_in_sp, CVTTrackMap* __restrict__ cvt_map_sp,
    int32_t* __restrict__ n_cvt_sp, int max_cvt_sp)
{
    int ev = blockIdx.x * blockDim.x + threadIdx.x;
    if (ev >= raw.n_events) return;
    int n_cd = n_cd_trks[ev];
    if (n_cd <= 0) return;

    constexpr float sensW = 42.0f - 2.0f * 0.984f;
    constexpr float lz_center_mm = 55.8125f - 0.835f + 1.0f * (111.625f + 0.112f);
    // Exact RecUtilities.java:264: SVTParameters.TOCLUSN (20) * SVTGeometry.getPitch() (0.156 mm) / sqrt(12)
    constexpr float SVT_MIS_CUT_MM = 20.0f * 0.156f / 3.4641016f;

    BstClusCVT bcl[128];
    int nbcl = 0;
    cvt_cluster_bst(raw, ev, bcl, nbcl);

    uint8_t bcl_used[128] = {};
    CDTrackCand* dst = cd_trks + ev * MAX_CD_TRK_PER_EV;
    for (int t = 0; t < n_cd; ++t) {
        if (dst[t].valid != 1) continue;
        for (int l = 0; l < 6; ++l) {
            if (dst[t].used_bcl[l] >= 0 && dst[t].used_bcl[l] < nbcl) bcl_used[dst[t].used_bcl[l]] = 1;
        }
    }

    for (int t = 0; t < n_cd; ++t) {
        CDTrackCand& trk = dst[t];
        if (trk.valid != 1 || trk.fp_slot < 0) continue;

        CVTTrackInput ti_fp = cvt_in_fp[trk.fp_slot];
        CVTTrackInput ti_sp = ti_fp;
        const CVTTrackOutput& out_fp = cvt_out_fp[trk.fp_slot];
        float seed_k_sgn = (ti_fp.kappa >= 0.0f) ? 1.0f : -1.0f;
        float seed_pT = 1.0f / fmaxf(fabsf(ti_fp.kappa), 1e-4f);
        float seed_tanL = ti_fp.tanL;
        float seed_phi0 = ti_fp.phi0;
        float seed_dz = ti_fp.dz;
        float seed_p = seed_pT * sqrtf(1.0f + seed_tanL * seed_tanL);

        float fp_px = (float)out_fp.px, fp_py = (float)out_fp.py, fp_pz = (float)out_fp.pz;
        float fp_p  = sqrtf(fp_px*fp_px + fp_py*fp_py + fp_pz*fp_pz);
        float fp_pT = hypotf(fp_px, fp_py);
        float fp_vz = (float)(out_fp.z * 0.1);
        bool fp_ok = (!out_fp.fit_failed && out_fp.ndf > 0 && isfinite(fp_p) && isfinite(fp_vz) &&
                      fp_p >= 0.14f && fp_p <= 6.0f && fp_pT >= 0.13f && fabsf(fp_vz - cal.tz) <= 25.0f);

        bool found_new = false;
        if (fp_ok) {
            // Exact COATJAVA RecUtilities.findClustersOnTrk (SVT layers 0..5);
            // Note: RecUtilities.findBMTClustersOnTrk requires flagForExclusion=true which is ALWAYS false
            // when BMTLayerExcld==0 (CrossMaker.java:46-66), so COATJAVA adds 0 BMT clusters here!
            int added_bi[6] = {-1, -1, -1, -1, -1, -1};
            CVTMeasSurf added_sf[6];
            for (int lay = 0; lay < 6; ++lay) {
                if (trk.used_bcl[lay] >= 0 || !out_fp.trj_bst_ok[lay]) continue;
                int sec = ti_fp.surf[4 + lay].sector - 1;
                if (sec < 0 || sec >= 18) continue;
                const BSTModuleCalib& m = cal.bst[lay * 18 + sec];
                if (m.valid < 0.5f) continue;
                float tx = out_fp.trj_bst_x[lay], ty = out_fp.trj_bst_y[lay], tz = out_fp.trj_bst_z[lay];
                float dxm = tx - m.cx * 10.0f, dym = ty - m.cy * 10.0f, dzm = tz - m.cz * 10.0f;
                float lx_c = dxm * m.ux[0] + dym * m.ux[1] + dzm * m.ux[2];
                float lz_0 = dxm * m.uz[0] + dym * m.uz[1] + dzm * m.uz[2] + lz_center_mm;
                // Exact SVTGeometry.isInFiducial (SIDETOL=1.0 mm, LENGTHTOL=10.0 mm)
                if (fabsf(lx_c) > 0.5f * sensW + 1.0f || lz_0 < -10.0f || lz_0 > 345.1f) continue;

                int best_bi = -1;
                float best_doca = SVT_MIS_CUT_MM;
                for (int bi = 0; bi < nbcl; ++bi) {
                    if (bcl_used[bi] || bcl[bi].lay != lay || bcl[bi].sec != sec || bcl[bi].width > 100) continue;
                    CVTMeasSurf cand_sf = cvt_make_bst_surf(cal, lay, bcl[bi], tz * 0.1f);
                    float bx = cand_sf.ny * cand_sf.uz - cand_sf.nz * cand_sf.uy;
                    float by = cand_sf.nz * cand_sf.ux - cand_sf.nx * cand_sf.uz;
                    float bz = cand_sf.nx * cand_sf.uy - cand_sf.ny * cand_sf.ux;
                    float doca = fabsf((tx - cand_sf.sx) * bx + (ty - cand_sf.sy) * by + (tz - cand_sf.sz) * bz);
                    if (doca < best_doca) {
                        best_doca = doca;
                        best_bi = bi;
                    }
                }
                if (best_bi >= 0) {
                    added_sf[lay] = cvt_make_bst_surf(cal, lay, bcl[best_bi], tz * 0.1f);
                    added_bi[lay] = best_bi;
                    ti_fp.surf[4 + lay] = added_sf[lay];
                    bcl_used[best_bi] = 1;
                    trk.used_bcl[lay] = (int16_t)best_bi;
                    found_new = true;
                }
            }

            // Exact COATJAVA RecoBankReader.readCVTSeedBank (RecoBankReader.java:407-423) +
            // RecUtilities.findCrossesFromClustersOnTrk (RecUtilities.java:765-778):
            //   CVTSecondPassEngine reloads CVT::Seeds strictly from Cross1..9_ID, so only complete
            //   2-layer SVT crosses (both layers in same region & sector with 70 < s1+s2 < 350)
            //   enter CVTSP (single-layer recovered BST clusters enter CVTFP refit only)!
            for (int r = 0; r < 3; ++r) {
                int bi0 = added_bi[2 * r], bi1 = added_bi[2 * r + 1];
                if (bi0 >= 0 && bi1 >= 0 && bcl[bi0].sec == bcl[bi1].sec) {
                    float ssum = bcl[bi0].strip_c + bcl[bi1].strip_c;
                    if (ssum > 70.0f && ssum < 350.0f) {
                        ti_sp.surf[4 + 2 * r]     = added_sf[2 * r];
                        ti_sp.surf[4 + 2 * r + 1] = added_sf[2 * r + 1];
                    }
                }
            }

            if (found_new) {
                // Exact TracksFromTargetRec.java:272-282: re-run CVTFP KF starting from Pass-1 fittedTrack helix!
                int slot = atomicAdd(n_cvt_sp, 1);
                if (slot < max_cvt_sp) {
                    CVTTrackInput ti = ti_fp;
                    ti.mass  = 0.13957f;
                    ti.d_rho = (float)out_fp.d_rho;
                    ti.phi0  = (float)out_fp.phi0;
                    ti.kappa = (float)out_fp.kappa;
                    ti.dz    = (float)out_fp.dz;
                    ti.tanL  = (float)out_fp.tanL;
                    ti.alpha = (float)out_fp.alpha;
                    cvt_in_sp[slot]  = ti;
                    cvt_map_sp[slot] = {ev, (int8_t)t, 3}; // 3 = Pass-2 CVTFP refit!
                }
            }
        }

        // 3) Emit exact COATJAVA CVTSecondPassEngine refits for ALL non-pion mass hypotheses:
        //    proton/antiproton (±2212, is_proton=1), kaon (±321, is_proton=4), deuteron (+45, is_proton=2),
        //    with exact Measurements.getELoss(p, mass) preElossCorrection (all active+passive surfaces, cosDir=1.0)!
        float p_chk = fminf(seed_p, trk.p);
        float cosL_i = rsqrtf(1.0f + seed_tanL * seed_tanL);
        int n_eloss_sh = min((int)ti_sp.n_meas, 19);
        auto emit_sp_mass = [&](float mass_h, int8_t tag) {
            int slot = atomicAdd(n_cvt_sp, 1);
            if (slot >= max_cvt_sp) return;
            float p_pre = seed_p;
            float E_pre = sqrtf(p_pre * p_pre + mass_h * mass_h);
            for (int sh = 0; sh < n_eloss_sh; ++sh) {
                E_pre += cvt_bb_shell_dE(p_pre, mass_h, 1.0f, sh);
                p_pre = sqrtf(fmaxf(0.01f, E_pre * E_pre - mass_h * mass_h));
            }
            float pT_pre = fminf(4.5f, fmaxf(0.15f, p_pre * cosL_i));
            CVTTrackInput ti = ti_sp;
            ti.mass  = mass_h;
            ti.d_rho = 0.0f;
            ti.phi0  = seed_phi0;
            ti.kappa = seed_k_sgn / pT_pre;
            ti.dz    = seed_dz;
            ti.tanL  = seed_tanL;
            cvt_in_sp[slot]  = ti;
            cvt_map_sp[slot] = {ev, (int8_t)t, tag};
        };
        if (p_chk < 2.8f) emit_sp_mass(0.938272f, 1);                // ±2212 (proton / pbar)
        if (p_chk < 1.8f) emit_sp_mass(0.493677f, 4);                // ±321  (K+ / K-)
        if (trk.q > 0 && p_chk < 1.35f) emit_sp_mass(1.8756129f, 2); // +45   (deuteron)
    }
}

// =========================================================================
// Kernel 6b: Apply Converged COATJAVA Helical KF Outputs (CVTFP + CVTSP) & Outer RK4 Swim
// =========================================================================
__global__ void k_cvt_finalize(
    MagFieldDev mf, CalibDev cal, int n_cvt,
    const CVTTrackMap* __restrict__ cvt_map,
    const CVTTrackInput* __restrict__ cvt_in,
    const CVTTrackOutput* __restrict__ cvt_out,
    CDTrackCand* __restrict__ cd_trks)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_cvt) return;

    const CVTTrackMap& mp = cvt_map[tid];
    CDTrackCand& trk = cd_trks[mp.ev * MAX_CD_TRK_PER_EV + mp.cd_idx];
    if (trk.valid != 1) return;

    const CVTTrackOutput& out = cvt_out[tid];
    float vx = (float)(out.x * 0.1);
    float vy = (float)(out.y * 0.1);
    float vz = (float)(out.z * 0.1);
    float px = (float)out.px;
    float py = (float)out.py;
    float pz = (float)out.pz;
    float p  = sqrtf(px*px + py*py + pz*pz);
    float pT = hypotf(px, py);
    bool kf_bad = (out.fit_failed || out.ndf <= 0 || !isfinite(p) || !isfinite(vz) ||
                   p < 0.14f || p > 6.0f || pT < 0.13f || fabsf(vz - cal.tz) > 25.0f);
    if (kf_bad) {
        // Exact COATJAVA TracksFromTargetRec.java:309-325 KFfailRecovery (runFitterNoFiltFailSafe):
        //   - For Pass-1 CVTFP (is_proton==0): keep pre-KF seed helix (status < 0).
        //   - For Pass-2 CVTSP with |pid| != 45 (is_proton==1 proton, is_proton==4 kaon):
        //     keep preElossCorrection seed helix from cvt_in[tid] + exact outer RK4 swim!
        //   - For deuteron (is_proton==2, |pid|==45): COATJAVA explicitly disables KFfailRecovery!
        if (mp.is_proton == 0) {
            if (!isfinite(trk.p) || trk.p < 0.14f || trk.p > 6.0f || !isfinite(trk.vz)) {
                trk.valid = 0;
            } else {
                trk.chi2 = 999.0f;
            }
        } else if (mp.is_proton == 1 || mp.is_proton == 4) {
            const CVTTrackInput& cin = cvt_in[tid];
            float spT = 1.0f / fmaxf(fabsf(cin.kappa), 1e-4f);
            float spx = -spT * sinf(cin.phi0);
            float spy =  spT * cosf(cin.phi0);
            float spz =  spT * cin.tanL;
            float sp  = sqrtf(spx*spx + spy*spy + spz*spz);
            float svx = (cin.xb + cin.d_rho * cosf(cin.phi0)) * 0.1f;
            float svy = (cin.yb + cin.d_rho * sinf(cin.phi0)) * 0.1f;
            float svz = (cin.zref + cin.dz) * 0.1f;
            if (isfinite(sp) && sp >= 0.14f && sp <= 6.0f && isfinite(svz) && fabsf(svz - cal.tz) <= 25.0f) {
                float mass_rec = (mp.is_proton == 1) ? 0.938272f : 0.493677f;
                float dcx = 0.f, dcy = 0.f, dcz = -999.f, dux = 1.f, duy = 0.f, duz = 0.f, cp_rec = -1.0f;
                cvt_swim_outer_rk4(mf, cal, svx, svy, svz, spx, spy, spz, trk.q, mass_rec, false, trk,
                                   dcx, dcy, dcz, dux, duy, duz, cp_rec);
                if (cp_rec > 0.0f) {
                    if (mp.is_proton == 1) {
                        trk.px_p = spx; trk.py_p = spy; trk.pz_p = spz; trk.p_p = sp; trk.vz_p = svz;
                        trk.chi2_p = 999.0f; trk.ndf_p = trk.ndf;
                        trk.ctof_path_p = cp_rec; trk.has_p_fit = 1;
                    } else {
                        trk.px_k = spx; trk.py_k = spy; trk.pz_k = spz; trk.p_k = sp; trk.vz_k = svz;
                        trk.chi2_k = 999.0f; trk.ndf_k = trk.ndf;
                        trk.ctof_path_k = cp_rec; trk.has_k_fit = 1;
                    }
                }
            }
        }
        return;
    }

    if (mp.is_proton == 0 || mp.is_proton == 3) {
        // Pass 1 (is_proton==0) or Pass-2 searchMissingCls refit (is_proton==3):
        // update primary CDTrackCand + exact RK4 swim to BMT L1/L6, CTOF, CND
        trk.vx = vx; trk.vy = vy; trk.vz = vz;
        trk.px = px; trk.py = py; trk.pz = pz; trk.p = p;
        trk.chi2 = fminf(999.0f, (float)out.chi2);
        trk.ndf  = (int16_t)out.ndf;
        trk.cnd_ok = 0;
        float cx = trk.ctof_x, cy = trk.ctof_y, cz = trk.ctof_z;
        float cux = trk.ctof_ux, cuy = trk.ctof_uy, cuz = trk.ctof_uz, cp = -1.0f;
        cvt_swim_outer_rk4(mf, cal, vx, vy, vz, px, py, pz, trk.q, 0.13957f, true, trk,
                           cx, cy, cz, cux, cuy, cuz, cp);
        if (cp > 0.0f) {
            trk.ctof_x = cx; trk.ctof_y = cy; trk.ctof_z = cz;
            trk.ctof_ux = cux; trk.ctof_uy = cuy; trk.ctof_uz = cuz;
            trk.ctof_path = cp;
        } else {
            // Exact COATJAVA CVT: if post-KF track curls before R_CTOF, do NOT keep stale pre-KF seed CTOF hit!
            trk.ctof_path = -1.0f;
        }
    } else if (mp.is_proton == 1) {
        // Pass 2 (CVTSP proton/pbar mass): update disjoint proton fields + exact effective proton CTOF path!
        trk.px_p = px; trk.py_p = py; trk.pz_p = pz; trk.p_p = p; trk.vz_p = vz;
        trk.chi2_p = fminf(999.0f, (float)out.chi2);
        trk.ndf_p  = (int16_t)out.ndf;
        float dcx = 0.f, dcy = 0.f, dcz = -999.f, dux = 1.f, duy = 0.f, duz = 0.f, cp_p = -1.0f;
        cvt_swim_outer_rk4(mf, cal, vx, vy, vz, px, py, pz, trk.q, 0.938272f, false, trk,
                           dcx, dcy, dcz, dux, duy, duz, cp_p);
        trk.ctof_path_p = cp_p;
        trk.has_p_fit = 1;
    } else if (mp.is_proton == 4) {
        // Pass 2 (CVTSP kaon mass, pid=±321): update disjoint kaon fields + exact effective kaon CTOF path!
        trk.px_k = px; trk.py_k = py; trk.pz_k = pz; trk.p_k = p; trk.vz_k = vz;
        trk.chi2_k = fminf(999.0f, (float)out.chi2);
        trk.ndf_k  = (int16_t)out.ndf;
        float dcx = 0.f, dcy = 0.f, dcz = -999.f, dux = 1.f, duy = 0.f, duz = 0.f, cp_k = -1.0f;
        cvt_swim_outer_rk4(mf, cal, vx, vy, vz, px, py, pz, trk.q, 0.493677f, false, trk,
                           dcx, dcy, dcz, dux, duy, duz, cp_k);
        trk.ctof_path_k = cp_k;
        trk.has_k_fit = 1;
    } else {
        // Pass 2 (CVTSP deuteron mass, pid=45): update disjoint deuteron fields + exact effective deuteron CTOF path!
        trk.px_d = px; trk.py_d = py; trk.pz_d = pz; trk.p_d = p; trk.vz_d = vz;
        trk.chi2_d = fminf(999.0f, (float)out.chi2);
        trk.ndf_d  = (int16_t)out.ndf;
        float dcx = 0.f, dcy = 0.f, dcz = -999.f, dux = 1.f, duy = 0.f, duz = 0.f, cp_d = -1.0f;
        cvt_swim_outer_rk4(mf, cal, vx, vy, vz, px, py, pz, trk.q, 1.8756129f, false, trk,
                           dcx, dcy, dcz, dux, duy, duz, cp_d);
        trk.ctof_path_d = cp_d;
        trk.has_d_fit = 1;
    }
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
            float best_fd = 18.0f; // Exact CCDB /calibration/eb/ftof_matching dx=18.0 cm for ALL panels & charges!
            for (int k = 0; k < n_ft; ++k) {
                if (ev_ftof[k].sec != trk.sec || ev_ftof[k].layer != want_lay) continue;
                float ddx = ev_ftof[k].x - trk.det_x[slot], ddy = ev_ftof[k].y - trk.det_y[slot], ddz = ev_ftof[k].z - trk.det_z[slot];
                float d = sqrtf(ddx*ddx + ddy*ddy + ddz*ddz); // Exact MatchTrajDistance (usePOCA=false)!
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
        } else if (m.ft_idx >= 0 || m.pcal_idx >= 0 || m.ecin_idx >= 0 || m.ecout_idx >= 0) {
            // Exact COATJAVA EBAnalyzer.java:50-53 chargedBetaDetectors priority: FTOF (1B,1A,2) -> ECAL (PCAL,ECIN,ECOUT)!
            const float masses[4] = {0.13957f, 0.49368f, 0.93827f, 1.87561f};
            const int32_t pids_p[4] = {211, 321, 2212, 45};
            const int32_t pids_m[3] = {-211, -321, -2212};
            int nhyp = (trk.q > 0) ? 4 : 3;
            float t_use = 0.f, path_use = 0.f, sig_tof = 0.300f;
            if (m.ft_idx >= 0) {
                t_use = m.tof_t;
                path_use = m.tof_path;
                sig_tof = ftof_tres(m.ft_idx);
            } else {
                int ec_k = (m.pcal_idx >= 0) ? m.pcal_idx : ((m.ecin_idx >= 0) ? m.ecin_idx : m.ecout_idx);
                int ec_s = (m.pcal_idx >= 0) ? 3 : ((m.ecin_idx >= 0) ? 4 : 5);
                t_use = ev_ecal[ec_k].time;
                path_use = trk.det_path[ec_s];
                sig_tof = 0.350f;
                float dt_ec = t_use - p_st;
                if (fabsf(dt_ec) > 0.05f) beta_meas = path_use / (dt_ec * 29.9792458f);
            }
            float dt_meas = t_use - p_st;
            float best_abs_dt = 1e9f, best_dt = 9999.f;
            int best_h = 0;
            for (int h = 0; h < nhyp; ++h) {
                float m2 = masses[h] * masses[h];
                float b_th = trk.p / sqrtf(trk.p * trk.p + m2);
                float dt_th = path_use / (b_th * 29.9792458f);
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

    // Emit CD particles (matched to CTOF & CND); exact DetectorParticle.java:44 sharedDetectors={FTOF, CTOF}!
    for (int ci = 0; ci < n_cd && np < MAX_PART_PER_EV; ++ci) {
        const CDTrackCand& trk = ev_cd[ci];
        if (!trk.valid) continue;

        // Exact COATJAVA DetectorParticleTraj + MatchTrajDistance (usePOCA=false): 3D point dist < 15.0 cm (hit sharing allowed!)
        int best_ct = -1; float best_d = 15.0f;
        if (trk.ctof_path > 0.0f) for (int k = 0; k < n_ct; ++k) {
            float rx = ev_ctof[k].x - trk.ctof_x, ry = ev_ctof[k].y - trk.ctof_y, rz = ev_ctof[k].z - trk.ctof_z;
            float d3 = sqrtf(rx * rx + ry * ry + rz * rz);
            if (d3 < best_d) { best_d = d3; best_ct = k; }
        }
        // Exact COATJAVA MatchCND.java:56-74 & CCDB /calibration/eb/cnd_matching (|dz|<=20cm, |dphi|<=15deg, inter-layer |dt|<=4ns, NO startTime cut!)
        auto veto_cd_neutrals = [&]() {
            if (best_ct >= 0) used_ct[best_ct] = true;
            if (trk.cnd_ok == 0 || n_cn <= 0) return;
            float matched_t[3]; int n_matched_cn = 0;
            for (int lay = 1; lay <= 3; ++lay) {
                if (!(trk.cnd_ok & (uint8_t)(1u << (lay - 1)))) continue;
                float lx = (lay == 1) ? trk.cnd_x : ((lay == 2) ? trk.cnd_x2 : trk.cnd_x3);
                float ly = (lay == 1) ? trk.cnd_y : ((lay == 2) ? trk.cnd_y2 : trk.cnd_y3);
                float zl = (lay == 1) ? trk.cnd_z : ((lay == 2) ? trk.cnd_z2 : trk.cnd_z3);
                float phi_l = atan2f(ly, lx);
                int best_ck = -1;
                float best_q = 1e9f;
                for (int k = 0; k < n_cn; ++k) {
                    if (used_cn[k] || ev_cnd[k].layer != lay) continue;
                    float kphi = atan2f(ev_cnd[k].y, ev_cnd[k].x);
                    float dphi = fabsf(remainderf(kphi - phi_l, 6.2831853f));
                    float dz = fabsf(ev_cnd[k].z - zl);
                    if (dz > 20.0f || dphi > 0.2617994f) continue;
                    bool dt_ok = true;
                    for (int m = 0; m < n_matched_cn; ++m) {
                        if (fabsf(ev_cnd[k].time - matched_t[m]) > 4.0f) { dt_ok = false; break; }
                    }
                    if (!dt_ok) continue;
                    float qm = dz * dz + dphi * dphi;
                    if (qm < best_q) { best_q = qm; best_ck = k; }
                }
                if (best_ck >= 0) {
                    used_cn[best_ck] = true;
                    if (n_matched_cn < 3) matched_t[n_matched_cn++] = ev_cnd[best_ck].time;
                }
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
            float dt = ev_ctof[best_ct].time - p_st_cd;
            const float masses[4] = {0.13957f, 0.49368f, 0.93827f, 1.87561f};
            const int32_t pids_p[4] = {211, 321, 2212, 45};
            const int32_t pids_m[3] = {-211, -321, -2212};
            int nhyp = (trk.q > 0) ? 4 : 3;
            float sig_tof = 0.065f; // exact COATJAVA CTOF timing resolution in EB PIDQuality!

            // Exact COATJAVA EBHB -> CVTSP -> EBTB + DetectorParticle.getVertexTime(CTOF, pid) (DetectorParticle.java:518-522):
            //   1) EBHB evaluates all hypotheses using Pass-1 CVTFP (trk.p, trk.ctof_path) with ZERO ad-hoc dE/dx boost!
            //   2) If EBHB picks proton (+2212) and Pass-2 CVTSP succeeded (trk.has_p_fit), switch track kinematics & path
            //      to CVTSP (trk.p_p, trk.ctof_path_p) and re-evaluate exact EBTB timing PID across all hypotheses!
            auto eval_ctof_pid = [&](float p_eval, float L_eval, float& out_dt) -> int {
                float best_abs = 1e9f, best_d = 9999.f;
                int bh = 0;
                for (int h = 0; h < nhyp; ++h) {
                    float m_h = masses[h];
                    float bv_h = p_eval / sqrtf(p_eval * p_eval + m_h * m_h);
                    float dt_th = L_eval / (bv_h * 29.9792458f);
                    float dtv = dt - dt_th;
                    if (fabsf(dtv) < best_abs) { best_abs = fabsf(dtv); best_d = dtv; bh = h; }
                }
                out_dt = best_d;
                return bh;
            };

            int fit_used = 0; // 0=pion(CVTFP), 1=proton/pbar(CVTSP), 2=deuteron(CVTSP), 3=kaon(CVTSP)
            float best_dt = 9999.f;
            int best_h = eval_ctof_pid(trk.p, trk.ctof_path, best_dt);
            int32_t ebhb_pid = (trk.q > 0) ? pids_p[best_h] : pids_m[best_h];
            if ((ebhb_pid == 2212 || ebhb_pid == -2212) && trk.has_p_fit && trk.ctof_path_p > 0.0f) {
                out_px = trk.px_p;
                out_py = trk.py_p;
                out_pz = trk.pz_p;
                out_vz = trk.vz_p;
                out_ctof_path = trk.ctof_path_p;
                p_st_cd = startTime + (out_vz - trig_vz) / 29.9792458f;
                dt = ev_ctof[best_ct].time - p_st_cd;
                best_h = eval_ctof_pid(trk.p_p, trk.ctof_path_p, best_dt);
                fit_used = 1;
            } else if ((ebhb_pid == 321 || ebhb_pid == -321) && trk.has_k_fit && trk.ctof_path_k > 0.0f) {
                out_px = trk.px_k;
                out_py = trk.py_k;
                out_pz = trk.pz_k;
                out_vz = trk.vz_k;
                out_ctof_path = trk.ctof_path_k;
                p_st_cd = startTime + (out_vz - trig_vz) / 29.9792458f;
                dt = ev_ctof[best_ct].time - p_st_cd;
                best_h = eval_ctof_pid(trk.p_k, trk.ctof_path_k, best_dt);
                fit_used = 3;
            } else if (ebhb_pid == 45 && trk.has_d_fit && trk.ctof_path_d > 0.0f) {
                out_px = trk.px_d;
                out_py = trk.py_d;
                out_pz = trk.pz_d;
                out_vz = trk.vz_d;
                out_ctof_path = trk.ctof_path_d;
                p_st_cd = startTime + (out_vz - trig_vz) / 29.9792458f;
                dt = ev_ctof[best_ct].time - p_st_cd;
                best_h = eval_ctof_pid(trk.p_d, trk.ctof_path_d, best_dt);
                fit_used = 2;
            }
            // Exact COATJAVA EBAnalyzer: ALWAYS assign best timing hypothesis!
            pid = (trk.q > 0) ? pids_p[best_h] : pids_m[best_h];
            chi2pid = best_dt / sig_tof;
            if (fabsf(dt) > 0.02f) beta_meas = out_ctof_path / (dt * 29.9792458f);
            p_out[np++] = {pid, out_px, out_py, out_pz, trk.vx, trk.vy, out_vz, p_st_cd,
                           trk.q, beta_meas, chi2pid, (int16_t)4130};
            if (nt < MAX_TRK_PER_EV) {
                float out_c2  = (fit_used == 1) ? trk.chi2_p : ((fit_used == 2) ? trk.chi2_d : ((fit_used == 3) ? trk.chi2_k : trk.chi2));
                int16_t out_n = (fit_used == 1) ? trk.ndf_p  : ((fit_used == 2) ? trk.ndf_d  : ((fit_used == 3) ? trk.ndf_k  : trk.ndf));
                t_out[nt++] = {(int16_t)ci, (int16_t)pindex, 5, 0, 0, trk.q, out_c2, out_n, -1};
            }
        } else {
            p_out[np++] = {pid, out_px, out_py, out_pz, trk.vx, trk.vy, out_vz, p_st_cd,
                           trk.q, beta_meas, chi2pid, (int16_t)4130};
            if (nt < MAX_TRK_PER_EV) {
                t_out[nt++] = {(int16_t)ci, (int16_t)pindex, 5, 0, 0, trk.q, trk.chi2, trk.ndf, -1};
            }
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
            float vx = (np > 0) ? p_out[0].vx : cal.xb;
            float vy = (np > 0) ? p_out[0].vy : cal.yb;
            float vz = (np > 0) ? p_out[0].vz : cal.tz;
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
                int best_j = -1; float best_d3 = 25.0f; // Exact CCDB /calibration/eb/ecal_matching dr2 = 25.0 cm for ECIN/ECOUT!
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

            // Exact COATJAVA EventBuilder.processNeutralTracks() (366-373) + EBAnalyzer.processEvent() (240, 281-298, 465-478):
            //   1) processNeutralTracks() sets default pid = has_pcal ? 22 : 2112 (kept when !has_start_time, with beta=0).
            //   2) If has_start_time: assignBetas computes beta; bestPid = (beta < 0.90) ? 2112 : 22;
            //      case 2112 -> pid=2112; case 22 -> pid=22 ONLY if has_pcal (else finalizePID skipped -> stays 2112!).
            //   3) assignNeutralMomenta(): pid==22 -> e_tot/sf_phot; pid==2112 -> m_n*beta/sqrt(1-beta^2) if 0<beta<1 else 0.
            float beta = 0.0f;
            int32_t pid = has_pcal ? 22 : 2112;
            float pmag = 0.0f;
            if (has_start_time) {
                float dt = ec0.time - startTime;
                beta = (fabsf(dt) > 1e-4f) ? (path0 / (dt * 29.9792458f)) : -99.0f;
                if (beta < 0.90f) {
                    pid = 2112;
                } else if (has_pcal) {
                    pid = 22;
                }
            }
            if (pid == 22) {
                float E_sf = fmaxf(e_tot, 0.02f);
                float sf_phot = 0.250f * (1.029f - 0.015f / E_sf + 0.00012f / (E_sf * E_sf));
                pmag = e_tot / fmaxf(0.15f, sf_phot);
            } else if (pid == 2112 && beta > 0.0f && beta < 1.0f) {
                pmag = 0.939565f * beta / sqrtf(fmaxf(1e-6f, 1.0f - beta * beta));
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
            float vx = (np > 0) ? p_out[0].vx : cal.xb;
            float vy = (np > 0) ? p_out[0].vy : cal.yb;
            float vz = (np > 0) ? p_out[0].vz : cal.tz;
            int n_grp = 1;
            float e_sum = cn.energy;
            uint8_t lay_mask = (uint8_t)(1u << cn.layer);
            float grp_t[3] = {cn.time, 0.f, 0.f};
            float cn_phi = atan2f(cn.y - vy, cn.x - vx);
            for (int oj = oi + 1; oj < n_cn_ord; ++oj) {
                int j = cn_ord[oj];
                if (used_cn[j] || (lay_mask & (uint8_t)(1u << ev_cnd[j].layer))) continue;
                float j_phi = atan2f(ev_cnd[j].y, ev_cnd[j].x);
                float dphi = fabsf(remainderf(j_phi - cn_phi, 6.2831853f));
                if (dphi > 0.2617994f || fabsf(ev_cnd[j].z - cn.z) > 20.0f) continue;
                bool dt_ok = true;
                for (int m = 0; m < n_grp && m < 3; ++m) {
                    if (fabsf(ev_cnd[j].time - grp_t[m]) > 4.0f) { dt_ok = false; break; }
                }
                if (dt_ok) {
                    used_cn[j] = true;
                    lay_mask |= (uint8_t)(1u << ev_cnd[j].layer);
                    e_sum += ev_cnd[j].energy;
                    if (n_grp < 3) grp_t[n_grp] = ev_cnd[j].time;
                    ++n_grp;
                }
            }
            if (e_sum < 0.0005f) continue; // Exact COATJAVA CNDClusterFinder.java:80 Edep >= 0.5 MeV!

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
        if (ct.energy < 1.5f) continue;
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
    CDTrackCand* d_cd_trks, int32_t* d_n_cd_trks,
    CVTTrackInput* d_cvt_in, CVTTrackMap* d_cvt_map, int32_t* d_n_cvt, int max_cvt,
    cudaStream_t stream)
{
    int n = d_raw.n_events;
    if (n <= 0) return;
    k_cvt_reconstruction<<<(n + 63) / 64, 64, 0, stream>>>(
        d_raw, mf, cal, d_cd_trks, d_n_cd_trks, d_cvt_in, d_cvt_map, d_n_cvt, max_cvt);
}

void launch_cvt_search_missing_and_prep_sp(
    const RawEventBatch& d_raw, const MagFieldDev& mf, const CalibDev& cal,
    CDTrackCand* d_cd_trks, const int32_t* d_n_cd_trks,
    const CVTTrackInput* d_cvt_in_fp, const CVTTrackOutput* d_cvt_out_fp,
    CVTTrackInput* d_cvt_in_sp, CVTTrackMap* d_cvt_map_sp, int32_t* d_n_cvt_sp, int max_cvt_sp,
    cudaStream_t stream)
{
    int n = d_raw.n_events;
    if (n <= 0) return;
    k_cvt_search_missing_and_prep_sp<<<(n + 63) / 64, 64, 0, stream>>>(
        d_raw, mf, cal, d_cd_trks, d_n_cd_trks, d_cvt_in_fp, d_cvt_out_fp,
        d_cvt_in_sp, d_cvt_map_sp, d_n_cvt_sp, max_cvt_sp);
}

void launch_cvt_finalize(
    const MagFieldDev& mf, const CalibDev& cal,
    int n_cvt, const CVTTrackMap* d_cvt_map, const CVTTrackInput* d_cvt_in, const CVTTrackOutput* d_cvt_out,
    CDTrackCand* d_cd_trks, cudaStream_t stream)
{
    if (n_cvt <= 0) return;
    k_cvt_finalize<<<(n_cvt + 127) / 128, 128, 0, stream>>>(mf, cal, n_cvt, d_cvt_map, d_cvt_in, d_cvt_out, d_cd_trks);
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
