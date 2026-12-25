#include "clas12_reco_gpu_api.hpp"
#include "cuda_clas12_reco.cuh"
#include <chrono>
#include <cstdio>

namespace clas12gpu {

struct Clas12GpuRecoEngine::Impl {
    int device_id = 0;
    int kf_mode = 2;
    int cap_ev = 0;
    MagFieldHost mf;
    MLTDGpuEngine mltd;
    CalibHost calib;
    DCZBounds zb{};
    cudaEvent_t ev_t[9]{};

    // Persistent GPU workspace arena
    DCSegment*     d_segs = nullptr;
    int32_t*       d_nseg = nullptr;
    float*         d_cfeats = nullptr;
    float*         d_cfixed = nullptr;
    DCComboMeta*   d_cmeta = nullptr;
    int32_t*       d_sec_combos = nullptr;
    int32_t*       d_sec_ncombos = nullptr;
    int32_t*       d_ncombos = nullptr;
    float*         d_cprobs = nullptr;
    int8_t*        d_ccls = nullptr;
    DCTrackInput*  d_hb_in = nullptr;
    DCTrackOutput* d_hb_out = nullptr;
    DCTrackInput*  d_tb_in = nullptr;
    DCTrackOutput* d_tb_out = nullptr;
    FDTrackCand*   d_fd_trks = nullptr;
    int32_t*       d_ev_fd = nullptr;
    int32_t*       d_ev_nfd = nullptr;
    int32_t*       d_tb_map = nullptr;
    int32_t*       d_n_fd = nullptr;
    int32_t*       d_n_tb = nullptr;
    FTOFCluster*   d_ftof = nullptr;
    int32_t*       d_nftof = nullptr;
    ECALCluster*   d_ecal = nullptr;
    int32_t*       d_necal = nullptr;
    HTCCCluster*   d_htcc = nullptr;
    int32_t*       d_nhtcc = nullptr;
    CTOFCluster*   d_ctof = nullptr;
    int32_t*       d_nctof = nullptr;
    CNDCluster*    d_cnd = nullptr;
    int32_t*       d_ncnd = nullptr;
    CDTrackCand*   d_cd_trks = nullptr;
    int32_t*       d_n_cd = nullptr;
    CVTTrackInput* d_cvt_in = nullptr;
    CVTTrackOutput* d_cvt_out = nullptr;
    CVTTrackMap*   d_cvt_map = nullptr;
    int32_t*       d_n_cvt = nullptr;
    RecoOutputBatch d_out{};

    void free_arena() {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_segs); cf(d_nseg); cf(d_cfeats); cf(d_cfixed); cf(d_cmeta);
        cf(d_sec_combos); cf(d_sec_ncombos); cf(d_ncombos); cf(d_cprobs); cf(d_ccls);
        cf(d_hb_in); cf(d_hb_out); cf(d_tb_in); cf(d_tb_out); cf(d_fd_trks);
        cf(d_ev_fd); cf(d_ev_nfd); cf(d_tb_map); cf(d_n_fd); cf(d_n_tb);
        cf(d_ftof); cf(d_nftof); cf(d_ecal); cf(d_necal); cf(d_htcc); cf(d_nhtcc);
        cf(d_ctof); cf(d_nctof); cf(d_cnd); cf(d_ncnd); cf(d_cd_trks); cf(d_n_cd);
        cf(d_cvt_in); cf(d_cvt_out); cf(d_cvt_map); cf(d_n_cvt);
        cf(d_out.ev_hdr); cf(d_out.n_part); cf(d_out.n_trk); cf(d_out.n_cal);
        cf(d_out.n_scint); cf(d_out.n_cher); cf(d_out.n_traj); cf(d_out.n_match);
        cf(d_out.part); cf(d_out.trk); cf(d_out.cal); cf(d_out.scint);
        cf(d_out.cher); cf(d_out.traj); cf(d_out.match);
        cap_ev = 0;
    }

    void alloc_arena(int nEv) {
        if (nEv <= cap_ev) return;
        free_arena();
        cap_ev = nEv;
        int max_combos = nEv * 6 * MAX_COMBO_PER_SEC;
        int max_fd = nEv * MAX_FD_TRK_PER_EV;
        cudaMalloc(&d_segs,        (size_t)nEv * 6 * 6 * MAX_SEG_PER_SL * sizeof(DCSegment));
        cudaMalloc(&d_nseg,        (size_t)nEv * 6 * 6 * sizeof(int32_t));
        cudaMalloc(&d_cfeats,      (size_t)max_combos * 6 * sizeof(float));
        cudaMalloc(&d_cfixed,      (size_t)max_combos * 6 * sizeof(float));
        cudaMalloc(&d_cmeta,       (size_t)max_combos * sizeof(DCComboMeta));
        cudaMalloc(&d_sec_combos,  (size_t)nEv * 6 * MAX_COMBO_PER_SEC * sizeof(int32_t));
        cudaMalloc(&d_sec_ncombos, (size_t)nEv * 6 * sizeof(int32_t));
        cudaMalloc(&d_ncombos,     sizeof(int32_t));
        cudaMalloc(&d_cprobs,      (size_t)max_combos * 3 * sizeof(float));
        cudaMalloc(&d_ccls,        (size_t)max_combos * sizeof(int8_t));
        cudaMalloc(&d_hb_in,       (size_t)max_fd * sizeof(DCTrackInput));
        cudaMalloc(&d_hb_out,      (size_t)max_fd * sizeof(DCTrackOutput));
        cudaMalloc(&d_tb_in,       (size_t)max_fd * sizeof(DCTrackInput));
        cudaMalloc(&d_tb_out,      (size_t)max_fd * sizeof(DCTrackOutput));
        cudaMalloc(&d_fd_trks,     (size_t)max_fd * sizeof(FDTrackCand));
        cudaMalloc(&d_ev_fd,       (size_t)nEv * MAX_FD_TRK_PER_EV * sizeof(int32_t));
        cudaMalloc(&d_ev_nfd,      (size_t)nEv * sizeof(int32_t));
        cudaMalloc(&d_tb_map,      (size_t)max_fd * sizeof(int32_t));
        cudaMalloc(&d_n_fd,        sizeof(int32_t));
        cudaMalloc(&d_n_tb,        sizeof(int32_t));
        cudaMalloc(&d_ftof,        (size_t)nEv * MAX_FTOF_CL_PER_EV * sizeof(FTOFCluster));
        cudaMalloc(&d_nftof,       nEv * sizeof(int32_t));
        cudaMalloc(&d_ecal,        (size_t)nEv * MAX_ECAL_CL_PER_EV * sizeof(ECALCluster));
        cudaMalloc(&d_necal,       nEv * sizeof(int32_t));
        cudaMalloc(&d_htcc,        (size_t)nEv * MAX_HTCC_CL_PER_EV * sizeof(HTCCCluster));
        cudaMalloc(&d_nhtcc,       nEv * sizeof(int32_t));
        cudaMalloc(&d_ctof,        (size_t)nEv * MAX_CTOF_CL_PER_EV * sizeof(CTOFCluster));
        cudaMalloc(&d_nctof,       nEv * sizeof(int32_t));
        cudaMalloc(&d_cnd,         (size_t)nEv * MAX_CND_CL_PER_EV * sizeof(CNDCluster));
        cudaMalloc(&d_ncnd,        nEv * sizeof(int32_t));
        cudaMalloc(&d_cd_trks,     (size_t)nEv * MAX_CD_TRK_PER_EV * sizeof(CDTrackCand));
        cudaMalloc(&d_n_cd,        nEv * sizeof(int32_t));
        int max_cvt = nEv * 5 * MAX_CD_TRK_PER_EV;
        cudaMalloc(&d_cvt_in,      (size_t)max_cvt * sizeof(CVTTrackInput));
        cudaMalloc(&d_cvt_out,     (size_t)max_cvt * sizeof(CVTTrackOutput));
        cudaMalloc(&d_cvt_map,     (size_t)max_cvt * sizeof(CVTTrackMap));
        cudaMalloc(&d_n_cvt,       sizeof(int32_t));
        cudaMalloc(&d_out.ev_hdr,  nEv * sizeof(RecEventOut));
        cudaMalloc(&d_out.n_part,  nEv * sizeof(int32_t));
        cudaMalloc(&d_out.n_trk,   nEv * sizeof(int32_t));
        cudaMalloc(&d_out.n_cal,   nEv * sizeof(int32_t));
        cudaMalloc(&d_out.n_scint, nEv * sizeof(int32_t));
        cudaMalloc(&d_out.n_cher,  nEv * sizeof(int32_t));
        cudaMalloc(&d_out.n_traj,  nEv * sizeof(int32_t));
        cudaMalloc(&d_out.n_match, nEv * sizeof(int32_t));
        cudaMalloc(&d_out.part,    (size_t)nEv * MAX_PART_PER_EV * sizeof(RecParticleOut));
        cudaMalloc(&d_out.trk,     (size_t)nEv * MAX_TRK_PER_EV * sizeof(RecTrackOut));
        cudaMalloc(&d_out.cal,     (size_t)nEv * MAX_CAL_PER_EV * sizeof(RecCalOut));
        cudaMalloc(&d_out.scint,   (size_t)nEv * MAX_SCINT_PER_EV * sizeof(RecScintOut));
        cudaMalloc(&d_out.cher,    (size_t)nEv * MAX_CHER_PER_EV * sizeof(RecCherOut));
        cudaMalloc(&d_out.traj,    (size_t)nEv * MAX_TRAJ_PER_EV * sizeof(RecTrajOut));
        cudaMalloc(&d_out.match,   (size_t)nEv * MAX_PART_PER_EV * sizeof(McRecMatchOut));
    }

    ~Impl() {
        free_arena();
        for (int i = 0; i < 9; ++i) if (ev_t[i]) cudaEventDestroy(ev_t[i]);
    }
};

Clas12GpuRecoEngine::Clas12GpuRecoEngine() : impl_(std::make_unique<Impl>()) {}
Clas12GpuRecoEngine::~Clas12GpuRecoEngine() = default;

bool Clas12GpuRecoEngine::init(
    const std::string& data_dir, const std::string& magfield_dir,
    int device_id, int reserve_events, int kf_mode)
{
    auto& d = *impl_;
    d.device_id = device_id;
    d.kf_mode = kf_mode;
    cudaSetDevice(device_id);
    for (int i = 0; i < 9; ++i) cudaEventCreate(&d.ev_t[i]);

    std::string t_path = magfield_dir + "/Symm_torus_r2501_phi16_z251_24Apr2018.dat";
    std::string s_path = magfield_dir + "/Symm_solenoid_r601_phi1_z1201_13June2018.dat";
    if (!d.mf.load_and_upload(t_path.c_str(), s_path.c_str(), -1.0f, -1.0f, -3.0f)) return false;
    if (!d.mltd.load_networks((data_dir + "/trackClassifier.network").c_str(),
                              (data_dir + "/trackFixer.network").c_str())) return false;
    if (!d.calib.load_and_upload((data_dir + "/clas12_rgm_calib.bin").c_str(), true)) return false;
    for (int i = 0; i < 13; ++i) d.zb.z[i] = d.calib.host.dc_zbounds[i];
    if (reserve_events > 0) d.alloc_arena(reserve_events);
    return true;
}

void Clas12GpuRecoEngine::reserve(int max_events) {
    cudaSetDevice(impl_->device_id);
    impl_->alloc_arena(max_events);
}

bool Clas12GpuRecoEngine::reconstructDeviceBatch(
    const RawEventBatch& d_raw, HostRecoStorage& h_out, RecoBatchTimings* tm)
{
    auto& d = *impl_;
    if (!d_raw.on_device || d_raw.n_events <= 0) return false;
    cudaSetDevice(d.device_id);
    int nEv = d_raw.n_events;
    if (nEv > d.cap_ev) d.alloc_arena(nEv);
    d.d_out.n_events = nEv;

    int max_combos = nEv * 6 * MAX_COMBO_PER_SEC;
    int max_fd = nEv * MAX_FD_TRK_PER_EV;

    cudaEventRecord(d.ev_t[0]);
    launch_dc_segments_and_combos(d_raw, d.calib.dev, d.d_segs, d.d_nseg, d.d_cfeats, d.d_cmeta,
                                  d.d_sec_combos, d.d_sec_ncombos, d.d_ncombos, max_combos);
    int32_t n_combos = 0;
    cudaMemcpy(&n_combos, d.d_ncombos, sizeof(int32_t), cudaMemcpyDeviceToHost);
    if (n_combos > max_combos) n_combos = max_combos;
    if (n_combos > 0) {
        d.mltd.fix_device(n_combos, d.d_cfeats, d.d_cfixed);
        launch_dc_apply_fixer(n_combos, d.d_cmeta, d.d_cfixed, d.d_cfeats);
        d.mltd.classify_device(n_combos, d.d_cfeats, d.d_cprobs, d.d_ccls);
    }
    launch_dc_select_and_seed_hb(d_raw, d.mf.dev, d.calib.dev, d.d_segs, d.d_nseg, d.d_cmeta,
                                 d.d_sec_combos, d.d_sec_ncombos, d.d_cprobs, d.d_ccls, n_combos,
                                 d.d_hb_in, d.d_fd_trks, d.d_n_fd, d.d_ev_fd, d.d_ev_nfd, max_fd);
    int32_t n_hb = 0;
    cudaMemcpy(&n_hb, d.d_n_fd, sizeof(int32_t), cudaMemcpyDeviceToHost);
    if (n_hb > max_fd) n_hb = max_fd;
    cudaEventRecord(d.ev_t[1]);

    if (n_hb > 0) launch_dc_kf_fp64(d.mf.dev, d.zb, n_hb, d.d_hb_in, d.d_hb_out, d.kf_mode);
    cudaEventRecord(d.ev_t[2]);

    launch_detectors_clustering(d_raw, d.calib.dev, d.d_ftof, d.d_nftof, d.d_ecal, d.d_necal,
                                d.d_htcc, d.d_nhtcc, d.d_ctof, d.d_nctof, d.d_cnd, d.d_ncnd);
    if (n_hb > 0) {
        launch_dc_hb_beta(d_raw, d.mf.dev, d.calib.dev, nEv, d.d_hb_out, d.d_fd_trks, d.d_ev_fd, d.d_ev_nfd,
                          d.d_ftof, d.d_nftof, d.d_ecal, d.d_necal, d.d_htcc, d.d_nhtcc);
    }
    launch_dc_prep_tbt(d_raw, d.mf.dev, d.calib.dev, n_hb, d.d_hb_in, d.d_hb_out, d.d_fd_trks,
                       d.d_tb_in, d.d_tb_map, d.d_n_tb);
    int32_t n_tb = 0;
    cudaMemcpy(&n_tb, d.d_n_tb, sizeof(int32_t), cudaMemcpyDeviceToHost);
    if (n_tb > 0) launch_dc_kf_fp64(d.mf.dev, d.zb, n_tb, d.d_tb_in, d.d_tb_out, d.kf_mode);
    cudaEventRecord(d.ev_t[3]);

    if (n_tb > 0) launch_dc_swim_surfaces(d.mf.dev, d.calib.dev, n_tb, d.d_tb_map, d.d_tb_out, d.d_fd_trks);
    cudaEventRecord(d.ev_t[4]);

    int max_cvt = nEv * 5 * MAX_CD_TRK_PER_EV;
    int max_cvt_fp = nEv * MAX_CD_TRK_PER_EV;
    cudaMemset(d.d_n_cvt, 0, sizeof(int32_t));
    launch_cvt_reconstruction(d_raw, d.mf.dev, d.calib.dev, d.d_cd_trks, d.d_n_cd,
                              d.d_cvt_in, d.d_cvt_map, d.d_n_cvt, max_cvt_fp);
    int32_t n_cvt_fp = 0;
    cudaMemcpy(&n_cvt_fp, d.d_n_cvt, sizeof(int32_t), cudaMemcpyDeviceToHost);
    if (n_cvt_fp > max_cvt_fp) n_cvt_fp = max_cvt_fp;
    if (n_cvt_fp > 0) {
        launch_cvt_kf_fp32(d.mf.dev, n_cvt_fp, d.d_cvt_in, d.d_cvt_out);
        launch_cvt_finalize(d.mf.dev, d.calib.dev, n_cvt_fp, d.d_cvt_map, d.d_cvt_in, d.d_cvt_out, d.d_cd_trks);
        int max_cvt_sp = max_cvt - n_cvt_fp;
        cudaMemset(d.d_n_cvt, 0, sizeof(int32_t));
        launch_cvt_search_missing_and_prep_sp(
            d_raw, d.mf.dev, d.calib.dev, d.d_cd_trks, d.d_n_cd,
            d.d_cvt_in, d.d_cvt_out,
            d.d_cvt_in + n_cvt_fp, d.d_cvt_map + n_cvt_fp, d.d_n_cvt, max_cvt_sp);
        int32_t n_cvt_sp = 0;
        cudaMemcpy(&n_cvt_sp, d.d_n_cvt, sizeof(int32_t), cudaMemcpyDeviceToHost);
        if (n_cvt_sp > max_cvt_sp) n_cvt_sp = max_cvt_sp;
        if (n_cvt_sp > 0) {
            launch_cvt_kf_fp32(d.mf.dev, n_cvt_sp, d.d_cvt_in + n_cvt_fp, d.d_cvt_out + n_cvt_fp);
            launch_cvt_finalize(d.mf.dev, d.calib.dev, n_cvt_sp, d.d_cvt_map + n_cvt_fp, d.d_cvt_in + n_cvt_fp, d.d_cvt_out + n_cvt_fp, d.d_cd_trks);
        }
    }
    cudaEventRecord(d.ev_t[5]);

    launch_event_builder_and_match(d_raw, d.calib.dev, d.d_fd_trks, d.d_ev_fd, d.d_ev_nfd,
                                   d.d_cd_trks, d.d_n_cd, d.d_ftof, d.d_nftof, d.d_ecal, d.d_necal,
                                   d.d_htcc, d.d_nhtcc, d.d_ctof, d.d_nctof, d.d_cnd, d.d_ncnd, d.d_out);
    cudaEventRecord(d.ev_t[6]);

    h_out.resize(nEv);
    cudaMemcpy(h_out.ev_hdr.data(),  d.d_out.ev_hdr,  nEv * sizeof(RecEventOut), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out.n_part.data(),  d.d_out.n_part,  nEv * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out.n_trk.data(),   d.d_out.n_trk,   nEv * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out.n_cal.data(),   d.d_out.n_cal,   nEv * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out.n_scint.data(), d.d_out.n_scint, nEv * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out.n_cher.data(),  d.d_out.n_cher,  nEv * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out.n_traj.data(),  d.d_out.n_traj,  nEv * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out.n_match.data(), d.d_out.n_match, nEv * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out.part.data(),    d.d_out.part,    h_out.part.size()  * sizeof(RecParticleOut), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out.trk.data(),     d.d_out.trk,     h_out.trk.size()   * sizeof(RecTrackOut), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out.cal.data(),     d.d_out.cal,     h_out.cal.size()   * sizeof(RecCalOut), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out.scint.data(),   d.d_out.scint,   h_out.scint.size() * sizeof(RecScintOut), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out.cher.data(),    d.d_out.cher,    h_out.cher.size()  * sizeof(RecCherOut), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out.traj.data(),    d.d_out.traj,    h_out.traj.size()  * sizeof(RecTrajOut), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out.match.data(),   d.d_out.match,   h_out.match.size() * sizeof(McRecMatchOut), cudaMemcpyDeviceToHost);
    cudaEventRecord(d.ev_t[7]);
    cudaEventSynchronize(d.ev_t[7]);

    if (tm) {
        float a=0,b=0,c=0,sw=0,dt=0,eb=0,gt=0,dh=0;
        cudaEventElapsedTime(&a,  d.ev_t[0], d.ev_t[1]);
        cudaEventElapsedTime(&b,  d.ev_t[1], d.ev_t[2]);
        cudaEventElapsedTime(&c,  d.ev_t[2], d.ev_t[3]);
        cudaEventElapsedTime(&sw, d.ev_t[3], d.ev_t[4]);
        cudaEventElapsedTime(&dt, d.ev_t[4], d.ev_t[5]);
        cudaEventElapsedTime(&eb, d.ev_t[5], d.ev_t[6]);
        cudaEventElapsedTime(&gt, d.ev_t[0], d.ev_t[6]);
        cudaEventElapsedTime(&dh, d.ev_t[6], d.ev_t[7]);
        tm->n_events = nEv; tm->n_combos = n_combos; tm->n_hb_tracks = n_hb; tm->n_tb_tracks = n_tb;
        tm->seg_mltd_ms = a; tm->hb_kf_ms = b; tm->t2d_tb_kf_ms = c;
        tm->swim_ms = sw; tm->det_cvt_ms = dt; tm->eb_match_ms = eb;
        tm->gpu_only_ms = gt; tm->d2h_ms = dh;
        size_t fr=0, tot=0; cudaMemGetInfo(&fr, &tot);
        tm->vram_used_bytes = tot - fr;
        int np=0, ne=0, npf=0, npc=0;
        for (int e = 0; e < nEv; ++e) {
            np += h_out.n_part[e];
            for (int r = 0; r < h_out.n_part[e]; ++r) {
                auto& p = h_out.part[(size_t)e * MAX_PART_PER_EV + r];
                if (p.pid == 11) ne++;
                else if (p.pid == 2212 && abs(p.status) < 4000) npf++;
                else if (p.pid == 2212 && abs(p.status) >= 4000) npc++;
            }
        }
        tm->n_rec_part = np; tm->n_e = ne; tm->n_pfd = npf; tm->n_pcd = npc;
    }
    return true;
}

} // namespace clas12gpu
