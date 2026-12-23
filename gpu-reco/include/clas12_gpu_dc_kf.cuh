#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include "clas12_gpu_magfield.cuh"

namespace clas12gpu {

static constexpr int DC_KF_MAX_MEAS = 36;

struct DCMeasLayer {
    float z;
    float doca0, unc0, x0_0, y0_0, ux0, uy0;
    float doca1, unc1, x0_1, y0_1, ux1, uy1;
};

struct DCTrackInput {
    int32_t sector;
    int32_t n_meas;
    int32_t is_tbt;
    int32_t max_iter;
    double  beta;
    double  x, y, z, tx, ty, Q;
    double  cov[25];
    DCMeasLayer meas[DC_KF_MAX_MEAS];
};

struct DCTrackOutput {
    double x0, y0, z0, tx0, ty0, Q0, B0, dpath0;
    double xf, yf, zf, txf, tyf, Qf, Bf, dpathf;
    double cov0[25];
    double covf[25];
    double chi2;
    double path_dc;
    int32_t ndf;
    int32_t iters;
    int32_t fit_failed;
    float traj_x[DC_KF_MAX_MEAS];
    float traj_y[DC_KF_MAX_MEAS];
    float traj_tx[DC_KF_MAX_MEAS];
    float traj_ty[DC_KF_MAX_MEAS];
    float traj_B[DC_KF_MAX_MEAS];
    float traj_path[DC_KF_MAX_MEAS];
    float traj_h0[DC_KF_MAX_MEAS];
    float traj_h1[DC_KF_MAX_MEAS];
};

struct DCZBounds {
    float z[13];
};

// mode_flags: 0=exact, 1=turbo (straight bwd + air adaptive), 2=airfast (EXACT k->k-2->k-1 bwd + air-gap adaptive only!)
void launch_dc_kf_fp64(const MagFieldDev& mf, const DCZBounds& zb,
                       int n_tracks, const DCTrackInput* d_in, DCTrackOutput* d_out,
                       int mode_flag = 0, cudaStream_t stream = 0);

void launch_dc_kf_fp32(const MagFieldDev& mf, const DCZBounds& zb,
                       int n_tracks, const DCTrackInput* d_in, DCTrackOutput* d_out,
                       int mode_flag = 0, cudaStream_t stream = 0);

} // namespace clas12gpu
