#include "clas12_gpu_magfield.cuh"
#include "clas12_gpu_dc_kf.cuh"
#include "clas12_gpu_swim.cuh"
#include <cstdio>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>

using namespace clas12gpu;

// Reuse synthetic DC track generator
__global__ void k_synth_dc_tracks(MagFieldDev mf, int n_tracks, DCTrackInput* tracks) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_tracks) return;
    uint32_t s = (uint32_t)(tid * 1664525u + 1013904223u);
    auto randf = [&]() -> float { s = s * 1664525u + 1013904223u; return (float)(s >> 8) * (1.0f / 16777216.0f); };
    DCTrackInput trk{};
    trk.sector = 1 + (tid % 6);
    trk.n_meas = 36; trk.is_tbt = 1; trk.max_iter = 30; trk.beta = 1.0f;
    float p_true = 0.8f + 3.0f * randf();
    float q_sign = (tid % 2 == 0) ? -1.0f : 1.0f;
    double x = -25.0 + 50.0 * randf(), y = -30.0 + 60.0 * randf();
    double tx = -0.25 + 0.50 * randf(), ty = -0.20 + 0.40 * randf();
    double Q = q_sign / (double)p_true;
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
            double wx0 = x + (-0.35 + 0.70 * randf()), wy0 = y;
            double h_true = -fabs(uy) * (x - wx0) + ux * (y - wy0);
            DCMeasLayer& m = trk.meas[k];
            m.z = (float)z_next; m.doca0 = (float)(h_true + (randf() - 0.5) * 0.04);
            m.unc0 = 0.03f * 0.03f; m.x0_0 = (float)wx0; m.y0_0 = (float)wy0;
            m.ux0 = (float)ux; m.uy0 = (float)uy; m.doca1 = -99.0f; m.unc1 = 1.0f;
            if (k == 0) {
                trk.x = (float)(x + (randf()-0.5)*0.4); trk.y = (float)(y + (randf()-0.5)*0.8);
                trk.z = (float)z_next; trk.tx = (float)(tx + (randf()-0.5)*0.01);
                trk.ty = (float)(ty + (randf()-0.5)*0.02); trk.Q = (float)(Q * (1.0 + (randf()-0.5)*0.06));
            }
        }
    }
    for (int i = 0; i < 25; ++i) trk.cov[i] = 0.0f;
    trk.cov[0] = 1.0f; trk.cov[6] = 4.0f; trk.cov[12] = 0.01f; trk.cov[18] = 0.04f; trk.cov[24] = 0.05f;
    tracks[tid] = trk;
}

int main(int argc, char** argv) {
    std::string cjDir = argv[1];
    MagFieldHost mf;
    mf.load_and_upload((cjDir + "/etc/data/magfield/Symm_torus_r2501_phi16_z251_24Apr2018.dat").c_str(),
                       (cjDir + "/etc/data/magfield/Symm_solenoid_r601_phi1_z1201_13June2018.dat").c_str(),
                       -1.0f, -1.0f, -3.0f);

    int NT = 20000;
    DCZBounds zb{{0.0f, 228.0f, 234.0f, 240.0f, 246.0f, 348.0f, 357.0f, 366.0f, 375.0f, 466.0f, 479.0f, 488.0f, 501.0f}};
    DCTrackInput* d_in; DCTrackOutput *d_o64, *d_o32, *d_ot;
    cudaMalloc(&d_in, NT*sizeof(DCTrackInput));
    cudaMalloc(&d_o64, NT*sizeof(DCTrackOutput));
    cudaMalloc(&d_o32, NT*sizeof(DCTrackOutput));
    cudaMalloc(&d_ot, NT*sizeof(DCTrackOutput));
    k_synth_dc_tracks<<<(NT+127)/128, 128>>>(mf.dev, NT, d_in);
    cudaDeviceSynchronize();

    // Warmup
    launch_dc_kf_fp32(mf.dev, zb, 512, d_in, d_ot, true);
    cudaDeviceSynchronize();

    cudaEvent_t e0, e1, e2, e3;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2); cudaEventCreate(&e3);
    cudaEventRecord(e0);
    launch_dc_kf_fp64(mf.dev, zb, NT, d_in, d_o64);
    cudaEventRecord(e1);
    launch_dc_kf_fp32(mf.dev, zb, NT, d_in, d_o32, false);
    cudaEventRecord(e2);
    launch_dc_kf_fp32(mf.dev, zb, NT, d_in, d_ot, true);
    cudaEventRecord(e3);
    cudaEventSynchronize(e3);

    float ms64, ms32, mst;
    cudaEventElapsedTime(&ms64, e0, e1);
    cudaEventElapsedTime(&ms32, e1, e2);
    cudaEventElapsedTime(&mst,  e2, e3);

    std::vector<DCTrackOutput> h64(NT), ht(NT);
    cudaMemcpy(h64.data(), d_o64, NT*sizeof(DCTrackOutput), cudaMemcpyDeviceToHost);
    cudaMemcpy(ht.data(),  d_ot,  NT*sizeof(DCTrackOutput), cudaMemcpyDeviceToHost);
    std::vector<double> relDp, absDx, absDtx;
    double avgItT = 0; int okT = 0;
    for (int i = 0; i < NT; ++i) {
        if (!ht[i].fit_failed && std::isfinite(ht[i].chi2)) { okT++; avgItT += ht[i].iters; }
        if (!h64[i].fit_failed && !ht[i].fit_failed) {
            double p64 = 1.0/std::fabs(h64[i].Q0), pt = 1.0/std::fabs(ht[i].Q0);
            relDp.push_back(std::fabs(pt - p64) / p64);
            absDx.push_back(std::fabs(ht[i].x0 - h64[i].x0));
            absDtx.push_back(std::fabs(ht[i].tx0 - h64[i].tx0));
        }
    }
    std::sort(relDp.begin(), relDp.end()); std::sort(absDx.begin(), absDx.end()); std::sort(absDtx.begin(), absDtx.end());
    auto pct = [](const std::vector<double>& v, double q){ return v[(size_t)(q*(v.size()-1))]; };
    std::printf("[L40S UNCONTENDED DC_KF FP64 Exact ] %.2f ms / %d trk = %.0f tracks/s\n", ms64, NT, NT/(ms64/1e3));
    std::printf("[L40S UNCONTENDED DC_KF FP32 Exact ] %.2f ms / %d trk = %.0f tracks/s (%.1fx vs FP64)\n", ms32, NT, NT/(ms32/1e3), ms64/ms32);
    std::printf("[L40S UNCONTENDED DC_KF FP32 TURBO ] %.2f ms / %d trk = %.0f tracks/s (%.1fx vs FP64, ok=%d, avg_iter=%.2f)\n",
                mst, NT, NT/(mst/1e3), ms64/mst, okT, avgItT/okT);
    std::printf("[TURBO FP32 vs EXACT FP64] median |dp/p|=%.3e (p99=%.3e), median |dx|=%.3e cm (p99=%.3e), median |dtx|=%.3e (p99=%.3e)\n",
                pct(relDp,0.5), pct(relDp,0.99), pct(absDx,0.5), pct(absDx,0.99), pct(absDtx,0.5), pct(absDtx,0.99));

    // Benchmark Swim: 100,000 tracks swum backwards from DC R1 (~200 cm) to target beamline (0, 0) + forward to PCAL (~700 cm)
    int NS = 100000;
    std::vector<SwimState> h_st(NS);
    std::vector<PlaneSurf> h_pl(NS);
    for (int i = 0; i < NS; ++i) {
        float th = 0.2f + 0.35f * ((i % 1000) / 1000.0f);
        float ph = (i % 360) * 3.14159265f / 180.0f;
        h_st[i] = {200.0f*sinf(th)*cosf(ph), 200.0f*sinf(th)*sinf(ph), 200.0f*cosf(th),
                   sinf(th)*cosf(ph), sinf(th)*sinf(ph), cosf(th), 1.0f + (i%30)*0.1f, (i%2==0)?-1.f:1.f, 0.f};
        h_pl[i] = {0.f, 0.f, 650.f, 0.f, 0.f, 1.f};
    }
    SwimState* d_st; PlaneSurf* d_pl; int8_t* d_ok;
    cudaMalloc(&d_st, NS*sizeof(SwimState)); cudaMalloc(&d_pl, NS*sizeof(PlaneSurf)); cudaMalloc(&d_ok, NS);
    cudaMemcpy(d_st, h_st.data(), NS*sizeof(SwimState), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pl, h_pl.data(), NS*sizeof(PlaneSurf), cudaMemcpyHostToDevice);
    launch_swim_to_beamline(mf.dev, 1024, d_st, 0.f, 0.f); cudaDeviceSynchronize();
    cudaMemcpy(d_st, h_st.data(), NS*sizeof(SwimState), cudaMemcpyHostToDevice);

    cudaEventRecord(e0);
    launch_swim_to_beamline(mf.dev, NS, d_st, 0.f, 0.f);
    cudaEventRecord(e1);
    launch_swim_to_planes(mf.dev, NS, d_st, d_pl, d_ok);
    cudaEventRecord(e2);
    cudaEventSynchronize(e2);
    float msBl, msPl;
    cudaEventElapsedTime(&msBl, e0, e1);
    cudaEventElapsedTime(&msPl, e1, e2);
    std::printf("[L40S SWIM 100k tracks -> Beamline] %.2f ms = %.2f M swims/s\n", msBl, (NS/1e6)/(msBl/1e3));
    std::printf("[L40S SWIM 100k tracks -> Plane650] %.2f ms = %.2f M swims/s\n", msPl, (NS/1e6)/(msPl/1e3));

    cudaFree(d_in); cudaFree(d_o64); cudaFree(d_o32); cudaFree(d_ot);
    cudaFree(d_st); cudaFree(d_pl); cudaFree(d_ok);
    mf.free_gpu();
    return 0;
}
