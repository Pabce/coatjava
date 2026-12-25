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
    // Plane point (mm) or Cylinder radius R (mm) in px
    float px, py, pz;
    float nx, ny, nz;
    // Strip origin & unit dir (mm) for BST
    float sx, sy, sz;
    float ux, uy, uz;
    float meas;    // target measurement (0 for BST/beamspot, z_mm for BMT-C, raw phi_rad for BMT-Z)
    float err;     // sigma (mm or rad)
    float t_ov_x0; // radiation length thickness for Highland MCS process noise Q
    float trza;    // t * rho * (Z/A) [g/mm^2] for exact COATJAVA Bethe-Bloch dE/dx
    float I_GeV;   // mean excitation energy I [GeV]
    float lor_c;   // BMT-Z Lorentz shift coefficient [rad] at |Bz|=50 kG (0 for non-BMT-Z)
};

struct CVTTrackInput {
    int32_t n_meas;
    int32_t max_iter;
    float   xb, yb, zref; // mm
    float   mass;         // GeV/c^2 (0.13957 for CVTFP pion, 0.938272 for CVTSP proton)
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
    // Exact smoothed KF trajectory at BST layers 1..6 (k=4..9) and BMT layers 1..6 (k=12..17) [mm]
    float   trj_bst_x[6], trj_bst_y[6], trj_bst_z[6];
    float   trj_bmt_x[6], trj_bmt_y[6], trj_bmt_z[6];
    uint8_t trj_bst_ok[6];
    uint8_t trj_bmt_ok[6];
};

void launch_cvt_kf_fp32(const MagFieldDev& mf, int n_tracks,
                        const CVTTrackInput* d_in, CVTTrackOutput* d_out,
                        cudaStream_t stream = 0);

} // namespace clas12gpu
