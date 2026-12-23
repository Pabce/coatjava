#include <string>
#include <cstring>
#include "clas12_gpu_magfield.cuh"
#include "clas12_gpu_mltd.cuh"
#include "clas12_gpu_dc_kf.cuh"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <chrono>
#include <algorithm>

using namespace clas12gpu;

__global__ void k_eval_lab(MagFieldDev mf, int N, const float* pts, float* out_T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float bx, by, bz;
    magfield_lab_kG(mf, pts[i*3+0], pts[i*3+1], pts[i*3+2], bx, by, bz);
    out_T[i*3+0] = bx * 0.1f;
    out_T[i*3+1] = by * 0.1f;
    out_T[i*3+2] = bz * 0.1f;
}

__global__ void k_eval_tilt(MagFieldDev mf, int N, const int* sec, const float* pts, float* out_T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float bx, by, bz;
    magfield_tilted_T(mf, sec[i], pts[i*3+0], pts[i*3+1], pts[i*3+2], bx, by, bz);
    out_T[i*3+0] = bx;
    out_T[i*3+1] = by;
    out_T[i*3+2] = bz;
}

// Synthetic realistic DC track generator on GPU using exact RK4 forward swimming through real Torus field!
__global__ void k_synth_dc_tracks(MagFieldDev mf, int n_tracks, DCTrackInput* tracks) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_tracks) return;

    // Deterministic pseudo-random per track
    uint32_t s = (uint32_t)(tid * 1664525u + 1013904223u);
    auto randf = [&]() -> float {
        s = s * 1664525u + 1013904223u;
        return (float)(s >> 8) * (1.0f / 16777216.0f);
    };

    DCTrackInput trk{};
    trk.sector = 1 + (tid % 6);
    trk.n_meas = 36;
    trk.is_tbt = 1;
    trk.max_iter = 30;
    trk.beta = 1.0f;

    // Realistic CLAS12 FD electron/proton in tilted sector frame at R1 (z=228 cm)
    float p_true = 0.8f + 3.0f * randf();
    float q_sign = (tid % 2 == 0) ? -1.0f : 1.0f;
    double x = -25.0 + 50.0 * randf();
    double y = -30.0 + 60.0 * randf();
    double tx = -0.25 + 0.50 * randf();
    double ty = -0.20 + 0.40 * randf();
    double Q  = q_sign / (double)p_true;

    // 6 superlayers x 6 layers realistic tilted-frame Z planes (cm)
    const double sl_z0[6] = {228.0, 240.0, 348.0, 366.0, 466.0, 488.0};
    const double sl_dz[6] = {1.15, 1.15, 1.80, 1.80, 2.50, 2.50};
    const double stereo[6] = {-6.0, 6.0, -6.0, 6.0, -6.0, 6.0};
    constexpr double V_CONST = 0.0029979245;

    double z_cur = sl_z0[0];
    for (int sl = 0; sl < 6; ++sl) {
        double ang = stereo[sl] * 3.141592653589793 / 180.0;
        double ux = sin(ang), uy = cos(ang);
        for (int ly = 0; ly < 6; ++ly) {
            int k = sl * 6 + ly;
            double z_next = sl_z0[sl] + ly * sl_dz[sl];
            // Swim true track from z_cur to z_next (1 cm RK4 steps)
            while (z_cur < z_next - 1e-9) {
                double h = fmin(1.0, z_next - z_cur);
                auto deriv = [&](double xx, double yy, double zz, double ttx, double tty,
                                 double& dx, double& dy, double& dtx, double& dty) {
                    float bx, by, bz;
                    magfield_tilted_T(mf, trk.sector, (float)xx, (float)yy, (float)zz, bx, by, bz);
                    double C = sqrt(1.0 + ttx*ttx + tty*tty);
                    double qv = Q * V_CONST;
                    dx = ttx; dy = tty;
                    dtx = qv * C * (tty * (ttx * bx + bz) - (1.0 + ttx * ttx) * by);
                    dty = qv * C * (-ttx * (tty * by + bz) + (1.0 + tty * tty) * bx);
                };
                double k1x,k1y,k1tx,k1ty, k2x,k2y,k2tx,k2ty, k3x,k3y,k3tx,k3ty, k4x,k4y,k4tx,k4ty;
                deriv(x, y, z_cur, tx, ty, k1x,k1y,k1tx,k1ty);
                deriv(x+0.5*h*k1x, y+0.5*h*k1y, z_cur+0.5*h, tx+0.5*h*k1tx, ty+0.5*h*k1ty, k2x,k2y,k2tx,k2ty);
                deriv(x+0.5*h*k2x, y+0.5*h*k2y, z_cur+0.5*h, tx+0.5*h*k2tx, ty+0.5*h*k2ty, k3x,k3y,k3tx,k3ty);
                deriv(x+h*k3x, y+h*k3y, z_cur+h, tx+h*k3tx, ty+h*k3ty, k4x,k4y,k4tx,k4ty);
                x  += (k1x  + 2*k2x  + 2*k3x  + k4x)  * h / 6.0;
                y  += (k1y  + 2*k2y  + 2*k3y  + k4y)  * h / 6.0;
                tx += (k1tx + 2*k2tx + 2*k3tx + k4tx) * h / 6.0;
                ty += (k1ty + 2*k2ty + 2*k3ty + k4ty) * h / 6.0;
                z_cur += h;
            }
            // Place nearest wire ~0.3 cm away in x with 300 um Gaussian-like jitter
            double offset = -0.35 + 0.70 * randf();
            double wx0 = x + offset;
            double wy0 = y;
            double h_true = -fabs(uy) * (x - wx0) + ux * (y - wy0);
            double jitter = (randf() - 0.5) * 0.04; // ~120 um RMS
            DCMeasLayer& m = trk.meas[k];
            m.z = (float)z_next;
            m.doca0 = (float)(h_true + jitter);
            m.unc0  = 0.03f * 0.03f; // 300 um sigma
            m.x0_0  = (float)wx0;
            m.y0_0  = (float)wy0;
            m.ux0   = (float)ux;
            m.uy0   = (float)uy;
            m.doca1 = -99.0f;
            m.unc1  = 1.0f;

            if (k == 0) {
                // Perturbed HB seed (like real HBT -> TBT input: 2% p error, 0.2 cm pos, 5 mrad slope)
                trk.x  = (float)(x + (randf() - 0.5) * 0.4);
                trk.y  = (float)(y + (randf() - 0.5) * 0.8);
                trk.z  = (float)z_next;
                trk.tx = (float)(tx + (randf() - 0.5) * 0.01);
                trk.ty = (float)(ty + (randf() - 0.5) * 0.02);
                trk.Q  = (float)(Q * (1.0 + (randf() - 0.5) * 0.06));
            }
        }
    }
    // Initial diagonal covariance (typical HB seed cov)
    for (int i = 0; i < 25; ++i) trk.cov[i] = 0.0f;
    trk.cov[0]  = 1.0f;
    trk.cov[6]  = 4.0f;
    trk.cov[12] = 0.01f;
    trk.cov[18] = 0.04f;
    trk.cov[24] = 0.05f;
    tracks[tid] = trk;
}

int main(int argc, char** argv) {
    const char* cjDir = argv[1];
    const char* dataDir = argv[2];
    const char* refDir = argv[3];

    std::string torusPath = std::string(cjDir) + "/etc/data/magfield/Symm_torus_r2501_phi16_z251_24Apr2018.dat";
    std::string solPath   = std::string(cjDir) + "/etc/data/magfield/Symm_solenoid_r601_phi1_z1201_13June2018.dat";

    auto t0 = std::chrono::steady_clock::now();
    MagFieldHost mf;
    if (!mf.load_and_upload(torusPath.c_str(), solPath.c_str(), -1.0f, -1.0f, -3.0f)) {
        std::fprintf(stderr, "MagField load failed!\n");
        return 1;
    }
    auto t1 = std::chrono::steady_clock::now();
    std::printf("[MagField] Loaded + uploaded to GPU in %.1f ms (VRAM = %.2f MB)\n",
                std::chrono::duration<double, std::milli>(t1 - t0).count(),
                mf.vram_bytes / (1024.0 * 1024.0));

    // ---- 1. Verify MagField vs Java exact reference ----
    {
        std::string p = std::string(refDir) + "/magfield_ref.bin";
        FILE* f = std::fopen(p.c_str(), "rb");
        int N = 0;
        std::fread(&N, 4, 1, f);
        std::vector<float> labPts(N*3), labRef(N*3), tiltPts(N*3), tiltRef(N*3);
        std::vector<int>   tiltSec(N);
        std::fread(labPts.data(), 4, N*3, f);
        std::fread(labRef.data(), 4, N*3, f);
        std::fread(tiltSec.data(), 4, N, f);
        std::fread(tiltPts.data(), 4, N*3, f);
        std::fread(tiltRef.data(), 4, N*3, f);
        std::fclose(f);

        float *d_lp, *d_lo, *d_tp, *d_to; int *d_ts;
        cudaMalloc(&d_lp, N*3*sizeof(float)); cudaMalloc(&d_lo, N*3*sizeof(float));
        cudaMalloc(&d_tp, N*3*sizeof(float)); cudaMalloc(&d_to, N*3*sizeof(float));
        cudaMalloc(&d_ts, N*sizeof(int));
        cudaMemcpy(d_lp, labPts.data(), N*3*sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_tp, tiltPts.data(), N*3*sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_ts, tiltSec.data(), N*sizeof(int), cudaMemcpyHostToDevice);

        int blk = 256, grd = (N + blk - 1) / blk;
        k_eval_lab<<<grd, blk>>>(mf.dev, N, d_lp, d_lo);
        k_eval_tilt<<<grd, blk>>>(mf.dev, N, d_ts, d_tp, d_to);
        cudaDeviceSynchronize();

        std::vector<float> labGpu(N*3), tiltGpu(N*3);
        cudaMemcpy(labGpu.data(), d_lo, N*3*sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(tiltGpu.data(), d_to, N*3*sizeof(float), cudaMemcpyDeviceToHost);

        double maxLab = 0, rmsLab = 0, maxTilt = 0, rmsTilt = 0;
        int badLab = 0, badTilt = 0;
        for (int i = 0; i < N*3; ++i) {
            double dl = std::fabs((double)labGpu[i] - (double)labRef[i]);
            double dt = std::fabs((double)tiltGpu[i] - (double)tiltRef[i]);
            maxLab = std::max(maxLab, dl); rmsLab += dl*dl;
            maxTilt = std::max(maxTilt, dt); rmsTilt += dt*dt;
            if (dl > 1e-4) badLab++;
            if (dt > 1e-4) badTilt++;
        }
        rmsLab = std::sqrt(rmsLab / (N*3));
        rmsTilt = std::sqrt(rmsTilt / (N*3));
        std::printf("[VERIFY MagFieldLab ] N=%d pts: max_err=%.3e T, rms=%.3e T, >1e-4T=%d\n", N, maxLab, rmsLab, badLab);
        std::printf("[VERIFY MagFieldTilt] N=%d pts: max_err=%.3e T, rms=%.3e T, >1e-4T=%d\n", N, maxTilt, rmsTilt, badTilt);

        // Benchmark 10M lookups (1000 reps of 10k or 10M array)
        int NB = 10000000;
        float *d_bpts, *d_bout; int *d_bsec;
        cudaMalloc(&d_bpts, NB*3*sizeof(float)); cudaMalloc(&d_bout, NB*3*sizeof(float)); cudaMalloc(&d_bsec, NB*sizeof(int));
        for (int c = 0; c < NB/N; ++c) {
            cudaMemcpy(d_bpts + c*N*3, d_tp, N*3*sizeof(float), cudaMemcpyDeviceToDevice);
            cudaMemcpy(d_bsec + c*N, d_ts, N*sizeof(int), cudaMemcpyDeviceToDevice);
        }
        cudaDeviceSynchronize();
        cudaEvent_t e0, e1, e2;
        cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
        int grdB = (NB + 255) / 256;
        k_eval_lab<<<grdB, 256>>>(mf.dev, NB, d_bpts, d_bout); // warmup
        cudaDeviceSynchronize();
        cudaEventRecord(e0);
        k_eval_lab<<<grdB, 256>>>(mf.dev, NB, d_bpts, d_bout);
        cudaEventRecord(e1);
        k_eval_tilt<<<grdB, 256>>>(mf.dev, NB, d_bsec, d_bpts, d_bout);
        cudaEventRecord(e2);
        cudaEventSynchronize(e2);
        float msLab = 0, msTilt = 0;
        cudaEventElapsedTime(&msLab, e0, e1);
        cudaEventElapsedTime(&msTilt, e1, e2);
        std::printf("[BENCH L40S MagFieldLab ] 10M calls in %.3f ms = %.2f B calls/s\n", msLab, (NB/1e9)/(msLab/1e3));
        std::printf("[BENCH L40S MagFieldTilt] 10M calls in %.3f ms = %.2f B calls/s\n", msTilt, (NB/1e9)/(msTilt/1e3));

        cudaFree(d_lp); cudaFree(d_lo); cudaFree(d_tp); cudaFree(d_to); cudaFree(d_ts);
        cudaFree(d_bpts); cudaFree(d_bout); cudaFree(d_bsec);
    }

    // ---- 2. Verify & Benchmark MLTD on L40S ----
    {
        MLTDGpuEngine mltd;
        std::string cpath = std::string(dataDir) + "/trackClassifier.network";
        std::string fpath = std::string(dataDir) + "/trackFixer.network";
        if (!mltd.load_networks(cpath.c_str(), fpath.c_str())) return 1;

        std::string p = std::string(refDir) + "/mltd_ref.bin";
        FILE* f = std::fopen(p.c_str(), "rb");
        int N = 0; std::fread(&N, 4, 1, f);
        std::vector<float> feats(N*6), clsRef(N*3), fixRef(N*6);
        std::fread(feats.data(), 4, N*6, f);
        std::fread(clsRef.data(), 4, N*3, f);
        std::fread(fixRef.data(), 4, N*6, f);
        std::fclose(f);

        float *d_f, *d_p, *d_fx; int8_t *d_c;
        cudaMalloc(&d_f, N*6*sizeof(float)); cudaMalloc(&d_p, N*3*sizeof(float));
        cudaMalloc(&d_fx, N*6*sizeof(float)); cudaMalloc(&d_c, N*sizeof(int8_t));
        cudaMemcpy(d_f, feats.data(), N*6*sizeof(float), cudaMemcpyHostToDevice);
        mltd.classify_device(N, d_f, d_p, d_c);
        mltd.fix_device(N, d_f, d_fx);
        cudaDeviceSynchronize();

        std::vector<float> clsGpu(N*3), fixGpu(N*6);
        std::vector<int8_t> clsIdx(N);
        cudaMemcpy(clsGpu.data(), d_p, N*3*sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(fixGpu.data(), d_fx, N*6*sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(clsIdx.data(), d_c, N*sizeof(int8_t), cudaMemcpyDeviceToHost);

        double maxCls = 0, maxFix = 0;
        int matchCls = 0;
        for (int i = 0; i < N; ++i) {
            int jbest = 0;
            if (clsRef[i*3+1] > clsRef[i*3+jbest]) jbest = 1;
            if (clsRef[i*3+2] > clsRef[i*3+jbest]) jbest = 2;
            if (jbest == clsIdx[i]) matchCls++;
            for (int j = 0; j < 3; ++j) maxCls = std::max(maxCls, (double)std::fabs(clsGpu[i*3+j] - clsRef[i*3+j]));
            for (int j = 0; j < 6; ++j) maxFix = std::max(maxFix, (double)std::fabs(fixGpu[i*6+j] - fixRef[i*6+j]));
        }
        std::printf("[VERIFY MLTD Classifier] N=%d: max_err=%.3e, class_match=%d/%d (%.3f%%)\n",
                    N, maxCls, matchCls, N, 100.0*matchCls/N);
        std::printf("[VERIFY MLTD Fixer     ] N=%d: max_err=%.3e\n", N, maxFix);

        // Benchmark 1,000,000 combinations (including H2D + kernel + D2H!)
        int NB = 1000000;
        float *h_f, *h_p, *h_fx; int8_t *h_c;
        cudaMallocHost(&h_f, NB*6*sizeof(float)); cudaMallocHost(&h_p, NB*3*sizeof(float));
        cudaMallocHost(&h_fx, NB*6*sizeof(float)); cudaMallocHost(&h_c, NB*sizeof(int8_t));
        for (int c = 0; c < NB/N; ++c) std::memcpy(h_f + c*N*6, feats.data(), N*6*sizeof(float));
        float *d_bf, *d_bp, *d_bfx; int8_t *d_bc;
        cudaMalloc(&d_bf, NB*6*sizeof(float)); cudaMalloc(&d_bp, NB*3*sizeof(float));
        cudaMalloc(&d_bfx, NB*6*sizeof(float)); cudaMalloc(&d_bc, NB*sizeof(int8_t));

        mltd.classify_device(NB, d_bf, d_bp, d_bc); cudaDeviceSynchronize(); // warmup
        cudaEvent_t e0, e1, e2, e3;
        cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2); cudaEventCreate(&e3);
        cudaEventRecord(e0);
        cudaMemcpy(d_bf, h_f, NB*6*sizeof(float), cudaMemcpyHostToDevice);
        cudaEventRecord(e1);
        mltd.classify_device(NB, d_bf, d_bp, d_bc);
        mltd.fix_device(NB, d_bf, d_bfx);
        cudaEventRecord(e2);
        cudaMemcpy(h_p, d_bp, NB*3*sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_c, d_bc, NB*sizeof(int8_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_fx, d_bfx, NB*6*sizeof(float), cudaMemcpyDeviceToHost);
        cudaEventRecord(e3);
        cudaEventSynchronize(e3);
        float msH2D=0, msK=0, msD2H=0;
        cudaEventElapsedTime(&msH2D, e0, e1);
        cudaEventElapsedTime(&msK,   e1, e2);
        cudaEventElapsedTime(&msD2H, e2, e3);
        std::printf("[BENCH L40S MLTD 1M comb (cls+fix)] H2D=%.3f ms, Kernel=%.3f ms, D2H=%.3f ms, Total=%.3f ms (%.2f M comb/s kernel, %.2f M/s E2E)\n",
                    msH2D, msK, msD2H, msH2D+msK+msD2H, 1.0/(msK/1e3), 1.0/((msH2D+msK+msD2H)/1e3));

        cudaFree(d_f); cudaFree(d_p); cudaFree(d_fx); cudaFree(d_c);
        cudaFree(d_bf); cudaFree(d_bp); cudaFree(d_bfx); cudaFree(d_bc);
        cudaFreeHost(h_f); cudaFreeHost(h_p); cudaFreeHost(h_fx); cudaFreeHost(h_c);
    }

    // ---- 3. Benchmark & FP32-vs-FP64 Verify DC Kalman Filter on 20,000 tracks ----
    {
        int NT = 20000;
        DCZBounds zb{{0.0f, 228.0f, 234.0f, 240.0f, 246.0f, 348.0f, 357.0f, 366.0f, 375.0f, 466.0f, 479.0f, 488.0f, 501.0f}};
        DCTrackInput* d_in = nullptr;
        DCTrackOutput *d_out64 = nullptr, *d_out32 = nullptr;
        cudaMalloc(&d_in, NT * sizeof(DCTrackInput));
        cudaMalloc(&d_out64, NT * sizeof(DCTrackOutput));
        cudaMalloc(&d_out32, NT * sizeof(DCTrackOutput));

        k_synth_dc_tracks<<<(NT+127)/128, 128>>>(mf.dev, NT, d_in);
        cudaDeviceSynchronize();

        // Warmup
        launch_dc_kf_fp64(mf.dev, zb, 512, d_in, d_out64);
        launch_dc_kf_fp32(mf.dev, zb, 512, d_in, d_out32);
        cudaDeviceSynchronize();

        cudaEvent_t e0, e1, e2;
        cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
        cudaEventRecord(e0);
        launch_dc_kf_fp64(mf.dev, zb, NT, d_in, d_out64);
        cudaEventRecord(e1);
        launch_dc_kf_fp32(mf.dev, zb, NT, d_in, d_out32);
        cudaEventRecord(e2);
        cudaEventSynchronize(e2);

        float ms64 = 0, ms32 = 0;
        cudaEventElapsedTime(&ms64, e0, e1);
        cudaEventElapsedTime(&ms32, e1, e2);

        std::vector<DCTrackOutput> h64(NT), h32(NT);
        cudaMemcpy(h64.data(), d_out64, NT * sizeof(DCTrackOutput), cudaMemcpyDeviceToHost);
        cudaMemcpy(h32.data(), d_out32, NT * sizeof(DCTrackOutput), cudaMemcpyDeviceToHost);

        int ok64 = 0, ok32 = 0, both = 0;
        double sumIt64 = 0, sumIt32 = 0, sumChi2_64 = 0, sumChi2_32 = 0;
        std::vector<double> relDp, absDx, absDtx;
        for (int i = 0; i < NT; ++i) {
            if (!h64[i].fit_failed && std::isfinite(h64[i].chi2)) { ok64++; sumIt64 += h64[i].iters; sumChi2_64 += h64[i].chi2 / h64[i].ndf; }
            if (!h32[i].fit_failed && std::isfinite(h32[i].chi2)) { ok32++; sumIt32 += h32[i].iters; sumChi2_32 += h32[i].chi2 / h32[i].ndf; }
            if (!h64[i].fit_failed && !h32[i].fit_failed && std::isfinite(h64[i].Q0) && std::isfinite(h32[i].Q0)) {
                both++;
                double p64 = 1.0 / std::fabs(h64[i].Q0);
                double p32 = 1.0 / std::fabs(h32[i].Q0);
                relDp.push_back(std::fabs(p32 - p64) / p64);
                absDx.push_back(std::fabs(h32[i].x0 - h64[i].x0));
                absDtx.push_back(std::fabs(h32[i].tx0 - h64[i].tx0));
            }
        }
        std::sort(relDp.begin(), relDp.end());
        std::sort(absDx.begin(), absDx.end());
        std::sort(absDtx.begin(), absDtx.end());
        auto pct = [](const std::vector<double>& v, double q) {
            return v.empty() ? 0.0 : v[(size_t)(q * (v.size() - 1))];
        };
        std::printf("[BENCH L40S DC_KF FP64] %d tracks in %.2f ms = %.0f tracks/s (ok=%d, avg_iter=%.2f, avg_chi2/ndf=%.3f)\n",
                    NT, ms64, NT / (ms64 / 1e3), ok64, sumIt64 / std::max(1, ok64), sumChi2_64 / std::max(1, ok64));
        std::printf("[BENCH L40S DC_KF FP32] %d tracks in %.2f ms = %.0f tracks/s (ok=%d, avg_iter=%.2f, avg_chi2/ndf=%.3f) [%.1fx faster than FP64!]\n",
                    NT, ms32, NT / (ms32 / 1e3), ok32, sumIt32 / std::max(1, ok32), sumChi2_32 / std::max(1, ok32), ms64 / ms32);
        std::printf("[FP32 vs FP64 DC_KF] median |dp/p|=%.3e (p99=%.3e), median |dx|=%.3e cm (p99=%.3e), median |dtx|=%.3e (p99=%.3e)\n",
                    pct(relDp, 0.5), pct(relDp, 0.99), pct(absDx, 0.5), pct(absDx, 0.99), pct(absDtx, 0.5), pct(absDtx, 0.99));

        cudaFree(d_in); cudaFree(d_out64); cudaFree(d_out32);
    }

    mf.free_gpu();
    return 0;
}
