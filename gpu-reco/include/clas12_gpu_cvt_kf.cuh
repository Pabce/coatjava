#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include "clas12_gpu_magfield.cuh"
#include "clas12_gpu_swim.cuh"

namespace clas12gpu {

static constexpr int CVT_KF_MAX_MEAS = 24;

enum CVTSurfType : int32_t {
    CVT_SURF_BEAMSPOT   = 0,
    CVT_SURF_BST_PLANE  = 1, // plane + 3D strip line -> signed perp dist residual (mm)
    CVT_SURF_BMT_CYL_Z  = 2, // cylinder R (mm) -> local z residual (mm)
    CVT_SURF_BMT_CYL_PHI= 3  // cylinder R (mm) -> local phi residual (rad)
};

struct CVTMeasSurf {
    int32_t type;
    int32_t passive;
    int32_t layer;
    int32_t sector;
    // Plane (mm) or Cylinder (R in px)
    float px, py, pz;
    float nx, ny, nz;
    // Strip origin & unit dir (mm) for BST, or measured z/phi in sx for BMT
    float sx, sy, sz;
    float ux, uy, uz;
    float meas;   // target measurement (0 for BST strip line, z_meas for BMT-C, phi_meas for BMT-Z)
    float err;    // sigma (mm or rad)
    float t_ov_x0;// radiation length thickness for MCS process noise
};

struct CVTTrackInput {
    int32_t n_meas;
    int32_t max_iter;
    float   xb, yb, zref; // mm
    float   mass;         // GeV/c^2
    float   d_rho, phi0, kappa, dz, tanL, alpha; // mm, rad, 1/(GeV/c), mm, -, mm*GeV/c
    float   cov[25];
    CVTMeasSurf surf[CVT_KF_MAX_MEAS];
};

struct CVTTrackOutput {
    double d_rho, phi0, kappa, dz, tanL, alpha;
    double x, y, z, px, py, pz; // mm, GeV/c at beamline DOCA
    double cov[25];
    double chi2;
    int32_t ndf;
    int32_t fit_failed;
};

void launch_cvt_kf_fp32(const MagFieldDev& mf, int n_tracks,
                        const CVTTrackInput* d_in, CVTTrackOutput* d_out,
                        cudaStream_t stream = 0);

} // namespace clas12gpu
