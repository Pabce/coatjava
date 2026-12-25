#pragma once
#include "clas12_gpu_batch.h"
#include "clas12_gpu_magfield.cuh"
#include "clas12_gpu_dc_kf.cuh"
#include "clas12_gpu_cvt_kf.cuh"
#include "clas12_gpu_mltd.cuh"
#include "clas12_calib.cuh"
#include "clas12_reco_batch.cuh"

namespace clas12gpu {

static constexpr int MAX_SEG_PER_SL    = 12;
static constexpr int MAX_COMBO_PER_SEC = 384;
static constexpr int MAX_FD_TRK_PER_EV = 12;
static constexpr int MAX_CD_TRK_PER_EV = 12;
static constexpr int MAX_FTOF_CL_PER_EV = 32;
static constexpr int MAX_ECAL_CL_PER_EV = 48;
static constexpr int MAX_HTCC_CL_PER_EV = 12;
static constexpr int MAX_CTOF_CL_PER_EV = 16;
static constexpr int MAX_CND_CL_PER_EV  = 16;

struct DCSegment {
    float avg_wire_norm; // [0..1] = avgWire / 112.0
    float slope, intercept;
    float x_mid, y_mid, z_mid;
    int16_t wires[6];    // 1-based wire per layer 0..5 (0 = missing)
    int16_t tdcs[6];     // raw TDC per layer 0..5
    int16_t wires2[6];   // optional adjacent double-hit wire (0 = none)
    int16_t tdcs2[6];    // optional adjacent double-hit TDC
    uint8_t n_hits;
};

struct DCComboMeta {
    int32_t ev;
    int8_t  sec;
    int8_t  seg_idx[6];  // 0..MAX_SEG_PER_SL-1, or -1 if missing SL
    int8_t  missing_sl;  // -1 if 6-SL, else 0..5
};

struct FDTrackCand {
    int32_t ev;
    int8_t  sec;
    int8_t  q;
    int8_t  valid;
    int8_t  n_meas;
    float vx, vy, vz;
    float px, py, pz, p;
    float chi2;
    int16_t ndf;
    float path_vtx_dc1;
    float hb_beta;
    float dc_x[3], dc_y[3], dc_z[3], dc_cx[3], dc_cy[3], dc_cz[3], dc_path[3], dc_edge[3];
    float det_x[7], det_y[7], det_z[7], det_path[7];
    uint8_t det_ok[7];
    int16_t hit_tdc[36];
    int8_t  hit_sl[36];
    int8_t  hit_lay[36];
    int16_t hit_wire[36];
    int16_t hit_wire2[36];
    int16_t hit_tdc2[36];
};

struct CDTrackCand {
    int8_t  valid;
    int8_t  q;
    int16_t ndf;
    int16_t ndf_p;
    int16_t ndf_d;
    int16_t ndf_k;
    float vx, vy, vz;
    float px, py, pz, p;
    float px_p, py_p, pz_p, p_p, vz_p, ctof_path_p;
    float px_d, py_d, pz_d, p_d, vz_d, ctof_path_d;
    float px_k, py_k, pz_k, p_k, vz_k, ctof_path_k;
    float chi2;
    float chi2_p;
    float chi2_d;
    float chi2_k;
    float r7_x, r7_y, r7_z, e7;
    float r12_x, r12_y, r12_z, e12;
    float ctof_x, ctof_y, ctof_z, ctof_ux, ctof_uy, ctof_uz, ctof_path;
    float cnd_x, cnd_y, cnd_z, cnd_path;
    float cnd_x2, cnd_y2, cnd_z2, cnd_x3, cnd_y3, cnd_z3;
    uint8_t cnd_ok;
    uint8_t has_p_fit;
    uint8_t has_d_fit;
    uint8_t has_k_fit;
    int32_t fp_slot;
    int16_t used_bcl[6];
    int16_t used_mcl[6];
};

struct FTOFCluster {
    int8_t sec, layer;
    int16_t comp;
    float x, y, z, energy, time;
};

struct ECALCluster {
    int8_t sec, layer;
    float x, y, z, energy, time;
    float lu, lv, lw, du, dv, dw, m2u, m2v, m2w;
};

struct HTCCCluster {
    int8_t sec;
    float nphe, time, theta, phi;
    float x, y, z;
};

struct CTOFCluster {
    int16_t comp;
    float x, y, z, energy, time;
};

struct CNDCluster {
    int8_t sec, layer;
    int16_t comp;
    float x, y, z, energy, time;
};

void launch_dc_segments_and_combos(
    const RawEventBatch& d_raw, const CalibDev& cal,
    DCSegment* d_segs, int32_t* d_nseg,
    float* d_combo_feats, DCComboMeta* d_combo_meta,
    int32_t* d_sec_combos, int32_t* d_sec_ncombos,
    int32_t* d_ncombos, int max_combos, cudaStream_t stream = 0);

void launch_dc_apply_fixer(
    int n_combos, const DCComboMeta* d_combo_meta,
    const float* d_fixed_feats, float* d_combo_feats, cudaStream_t stream = 0);

void launch_dc_select_and_seed_hb(
    const RawEventBatch& d_raw, const MagFieldDev& mf, const CalibDev& cal,
    const DCSegment* d_segs, const int32_t* d_nseg,
    const DCComboMeta* d_combo_meta, const int32_t* d_sec_combos, const int32_t* d_sec_ncombos,
    const float* d_cls_probs, const int8_t* d_cls_out, int n_combos,
    DCTrackInput* d_hb_in, FDTrackCand* d_fd_trks, int32_t* d_n_fd_trks,
    int32_t* d_ev_fd_ids, int32_t* d_ev_n_fd,
    int max_fd_trks, cudaStream_t stream = 0);

void launch_dc_hb_beta(
    const RawEventBatch& d_raw, const MagFieldDev& mf, const CalibDev& cal, int n_events,
    const DCTrackOutput* d_hb_out, FDTrackCand* d_fd_trks,
    const int32_t* d_ev_fd_ids, const int32_t* d_ev_n_fd,
    const FTOFCluster* d_ftof, const int32_t* d_nftof,
    const ECALCluster* d_ecal, const int32_t* d_necal,
    const HTCCCluster* d_htcc, const int32_t* d_nhtcc,
    cudaStream_t stream = 0);

void launch_dc_prep_tbt(
    const RawEventBatch& d_raw, const MagFieldDev& mf, const CalibDev& cal,
    int n_hb, const DCTrackInput* d_hb_in, const DCTrackOutput* d_hb_out,
    FDTrackCand* d_fd_trks, DCTrackInput* d_tb_in, int32_t* d_tb_map, int32_t* d_n_tb,
    cudaStream_t stream = 0);

void launch_dc_swim_surfaces(
    const MagFieldDev& mf, const CalibDev& cal,
    int n_tb, const int32_t* d_tb_map, const DCTrackOutput* d_tb_out,
    FDTrackCand* d_fd_trks, cudaStream_t stream = 0);

void launch_detectors_clustering(
    const RawEventBatch& d_raw, const CalibDev& cal,
    FTOFCluster* d_ftof, int32_t* d_nftof,
    ECALCluster* d_ecal, int32_t* d_necal,
    HTCCCluster* d_htcc, int32_t* d_nhtcc,
    CTOFCluster* d_ctof, int32_t* d_nctof,
    CNDCluster*  d_cnd,  int32_t* d_ncnd,
    cudaStream_t stream = 0);

struct CVTTrackMap {
    int32_t ev;
    int8_t  cd_idx;
    int8_t  is_proton;
};

void launch_cvt_reconstruction(
    const RawEventBatch& d_raw, const MagFieldDev& mf, const CalibDev& cal,
    CDTrackCand* d_cd_trks, int32_t* d_n_cd_trks,
    CVTTrackInput* d_cvt_in, CVTTrackMap* d_cvt_map, int32_t* d_n_cvt, int max_cvt,
    cudaStream_t stream = 0);

void launch_cvt_search_missing_and_prep_sp(
    const RawEventBatch& d_raw, const MagFieldDev& mf, const CalibDev& cal,
    CDTrackCand* d_cd_trks, const int32_t* d_n_cd_trks,
    const CVTTrackInput* d_cvt_in_fp, const CVTTrackOutput* d_cvt_out_fp,
    CVTTrackInput* d_cvt_in_sp, CVTTrackMap* d_cvt_map_sp, int32_t* d_n_cvt_sp, int max_cvt_sp,
    cudaStream_t stream = 0);

void launch_cvt_finalize(
    const MagFieldDev& mf, const CalibDev& cal,
    int n_cvt, const CVTTrackMap* d_cvt_map, const CVTTrackInput* d_cvt_in, const CVTTrackOutput* d_cvt_out,
    CDTrackCand* d_cd_trks, cudaStream_t stream = 0);

void launch_event_builder_and_match(
    const RawEventBatch& d_raw, const CalibDev& cal,
    const FDTrackCand* d_fd_trks, const int32_t* d_ev_fd_ids, const int32_t* d_ev_n_fd,
    const CDTrackCand* d_cd_trks, const int32_t* d_n_cd_trks,
    const FTOFCluster* d_ftof, const int32_t* d_nftof,
    const ECALCluster* d_ecal, const int32_t* d_necal,
    const HTCCCluster* d_htcc, const int32_t* d_nhtcc,
    const CTOFCluster* d_ctof, const int32_t* d_nctof,
    const CNDCluster*  d_cnd,  const int32_t* d_ncnd,
    RecoOutputBatch& d_out, cudaStream_t stream = 0);

} // namespace clas12gpu
