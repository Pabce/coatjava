#include "cuda_clas12_reco.cuh"
#include "hipo_batch_io.hpp"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>

using namespace clas12gpu;

template<typename T>
static T* upload_vec(const std::vector<T>& v) {
    if (v.empty()) return nullptr;
    T* d = nullptr;
    cudaMalloc(&d, v.size() * sizeof(T));
    cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}

static void upload_raw_batch(const HostRawBatch& h, RawEventBatch& d, std::vector<void*>& allocs) {
    auto up = [&](const auto& v) {
        auto* p = upload_vec(v);
        if (p) allocs.push_back(p);
        return p;
    };
    d = {};
    d.n_events = h.view.n_events;
    d.on_device = true;
    d.run = up(h.run); d.event_num = up(h.evnum);
    d.torus_scale = up(h.torus); d.solenoid_scale = up(h.solenoid); d.rf_time = up(h.rf_time);

    d.mc_part.offsets = up(h.mc_p_off); d.mc_part.pid = up(h.mc_p_pid);
    d.mc_part.px = up(h.mc_p_px); d.mc_part.py = up(h.mc_p_py); d.mc_part.pz = up(h.mc_p_pz);
    d.mc_part.vx = up(h.mc_p_vx); d.mc_part.vy = up(h.mc_p_vy); d.mc_part.vz = up(h.mc_p_vz);
    d.mc_part.vt = up(h.mc_p_vt);

    d.dc_tdc.offsets = up(h.dc_off); d.dc_tdc.sector = up(h.dc_sec); d.dc_tdc.layer = up(h.dc_lay);
    d.dc_tdc.component = up(h.dc_comp); d.dc_tdc.order = up(h.dc_ord); d.dc_tdc.tdc = up(h.dc_tdc);

    auto up_adc = [&](const auto& v, BankADC& b) {
        b.offsets = up(v.off); b.sector = up(v.sec); b.layer = up(v.lay);
        b.component = up(v.comp); b.order = up(v.ord); b.adc = up(v.adc);
        b.time = up(v.time); b.ped = up(v.ped);
    };
    auto up_tdc = [&](const auto& v, BankTDC& b) {
        b.offsets = up(v.off); b.sector = up(v.sec); b.layer = up(v.lay);
        b.component = up(v.comp); b.order = up(v.ord); b.tdc = up(v.tdc);
    };
    up_adc(h.ftof_adc, d.ftof_adc); up_tdc(h.ftof_tdc, d.ftof_tdc);
    up_adc(h.ecal_adc, d.ecal_adc); up_tdc(h.ecal_tdc, d.ecal_tdc);
    up_adc(h.htcc_adc, d.htcc_adc); up_tdc(h.htcc_tdc, d.htcc_tdc);
    up_adc(h.ctof_adc, d.ctof_adc); up_tdc(h.ctof_tdc, d.ctof_tdc);
    up_adc(h.cnd_adc,  d.cnd_adc);  up_tdc(h.cnd_tdc,  d.cnd_tdc);

    d.bst_adc.offsets = up(h.bst_adc.off); d.bst_adc.sector = up(h.bst_adc.sec);
    d.bst_adc.layer = up(h.bst_adc.lay); d.bst_adc.component = up(h.bst_adc.comp);
    d.bst_adc.order = up(h.bst_adc.ord); d.bst_adc.adc = up(h.bst_adc.adc);
    d.bst_adc.time = up(h.bst_adc.time); d.bst_adc.ped = up(h.bst_adc.ped);

    d.bmt_adc.offsets = up(h.bmt_adc.off); d.bmt_adc.sector = up(h.bmt_adc.sec);
    d.bmt_adc.layer = up(h.bmt_adc.lay); d.bmt_adc.component = up(h.bmt_adc.comp);
    d.bmt_adc.order = up(h.bmt_adc.ord); d.bmt_adc.adc = up(h.bmt_adc.adc);
    d.bmt_adc.time = up(h.bmt_adc.time); d.bmt_adc.ped = up(h.bmt_adc.ped);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: cuda-clas12-reco <in.mc.hipo> <out.recon.hipo> [max_events=-1] [kf_mode=0]\n");
        return 2;
    }
    std::string in_path  = argv[1];
    std::string out_path = argv[2];
    int max_ev  = (argc >= 4) ? std::atoi(argv[3]) : -1;
    int kf_mode = (argc >= 5) ? std::atoi(argv[4]) : 0; // 0=exact COATJAVA, 1=turbo, 2=airfast

    const char* cj_dir = "/sps/lbno/pbarham/acceptance_map_regeneration_20260814/software/coatjava-10.0.7-opt-0e55e44";
    const char* data_dir = "/sps/lbno/pbarham/warp_speed_20261222/gpu-reco/data";

    auto t_init0 = std::chrono::steady_clock::now();
    MagFieldHost mf;
    std::string t_path = std::string(cj_dir) + "/etc/data/magfield/Symm_torus_r2501_phi16_z251_24Apr2018.dat";
    std::string s_path = std::string(cj_dir) + "/etc/data/magfield/Symm_solenoid_r601_phi1_z1201_13June2018.dat";
    if (!mf.load_and_upload(t_path.c_str(), s_path.c_str(), -1.0f, -1.0f, -3.0f)) return 1;

    MLTDGpuEngine mltd;
    if (!mltd.load_networks((std::string(data_dir) + "/trackClassifier.network").c_str(),
                            (std::string(data_dir) + "/trackFixer.network").c_str())) return 1;

    CalibHost calib;
    if (!calib.load_and_upload((std::string(data_dir) + "/clas12_rgm_calib.bin").c_str(), true)) return 1;

    DCZBounds zb{};
    for (int i = 0; i < 13; ++i) zb.z[i] = calib.host.dc_zbounds[i];
    auto t_init1 = std::chrono::steady_clock::now();
    double init_ms = std::chrono::duration<double, std::milli>(t_init1 - t_init0).count();

    auto t_r0 = std::chrono::steady_clock::now();
    HostRawBatch h_raw;
    if (!read_mchipo_to_batch(in_path, h_raw, max_ev)) return 1;
    int nEv = h_raw.view.n_events;
    auto t_r1 = std::chrono::steady_clock::now();
    double read_ms = std::chrono::duration<double, std::milli>(t_r1 - t_r0).count();

    cudaEvent_t ev_t[10];
    for (int i = 0; i < 10; ++i) cudaEventCreate(&ev_t[i]);

    cudaEventRecord(ev_t[0]);
    RawEventBatch d_raw{};
    std::vector<void*> raw_allocs;
    upload_raw_batch(h_raw, d_raw, raw_allocs);
    cudaEventRecord(ev_t[1]);

    int max_combos = nEv * 6 * MAX_COMBO_PER_SEC;
    int max_fd = nEv * MAX_FD_TRK_PER_EV;

    DCSegment*   d_segs;        cudaMalloc(&d_segs, (size_t)nEv * 6 * 6 * MAX_SEG_PER_SL * sizeof(DCSegment));
    int32_t*     d_nseg;        cudaMalloc(&d_nseg, (size_t)nEv * 6 * 6 * sizeof(int32_t));
    float*       d_cfeats;      cudaMalloc(&d_cfeats, (size_t)max_combos * 6 * sizeof(float));
    float*       d_cfixed;      cudaMalloc(&d_cfixed, (size_t)max_combos * 6 * sizeof(float));
    DCComboMeta* d_cmeta;       cudaMalloc(&d_cmeta, (size_t)max_combos * sizeof(DCComboMeta));
    int32_t*     d_sec_combos;  cudaMalloc(&d_sec_combos, (size_t)nEv * 6 * MAX_COMBO_PER_SEC * sizeof(int32_t));
    int32_t*     d_sec_ncombos; cudaMalloc(&d_sec_ncombos, (size_t)nEv * 6 * sizeof(int32_t));
    int32_t*     d_ncombos;     cudaMalloc(&d_ncombos, sizeof(int32_t));
    float*       d_cprobs;      cudaMalloc(&d_cprobs, (size_t)max_combos * 3 * sizeof(float));
    int8_t*      d_ccls;        cudaMalloc(&d_ccls, (size_t)max_combos * sizeof(int8_t));

    DCTrackInput*  d_hb_in;   cudaMalloc(&d_hb_in, (size_t)max_fd * sizeof(DCTrackInput));
    DCTrackOutput* d_hb_out;  cudaMalloc(&d_hb_out, (size_t)max_fd * sizeof(DCTrackOutput));
    DCTrackInput*  d_tb_in;   cudaMalloc(&d_tb_in, (size_t)max_fd * sizeof(DCTrackInput));
    DCTrackOutput* d_tb_out;  cudaMalloc(&d_tb_out, (size_t)max_fd * sizeof(DCTrackOutput));
    FDTrackCand*   d_fd_trks; cudaMalloc(&d_fd_trks, (size_t)max_fd * sizeof(FDTrackCand));
    int32_t*       d_ev_fd;   cudaMalloc(&d_ev_fd, (size_t)nEv * MAX_FD_TRK_PER_EV * sizeof(int32_t));
    int32_t*       d_ev_nfd;  cudaMalloc(&d_ev_nfd, (size_t)nEv * sizeof(int32_t));
    int32_t*       d_tb_map;  cudaMalloc(&d_tb_map, (size_t)max_fd * sizeof(int32_t));
    int32_t*       d_n_fd;    cudaMalloc(&d_n_fd, sizeof(int32_t));
    int32_t*       d_n_tb;    cudaMalloc(&d_n_tb, sizeof(int32_t));

    FTOFCluster* d_ftof; cudaMalloc(&d_ftof, (size_t)nEv * MAX_FTOF_CL_PER_EV * sizeof(FTOFCluster));
    int32_t*     d_nftof; cudaMalloc(&d_nftof, nEv * sizeof(int32_t));
    ECALCluster* d_ecal; cudaMalloc(&d_ecal, (size_t)nEv * MAX_ECAL_CL_PER_EV * sizeof(ECALCluster));
    int32_t*     d_necal; cudaMalloc(&d_necal, nEv * sizeof(int32_t));
    HTCCCluster* d_htcc; cudaMalloc(&d_htcc, (size_t)nEv * MAX_HTCC_CL_PER_EV * sizeof(HTCCCluster));
    int32_t*     d_nhtcc; cudaMalloc(&d_nhtcc, nEv * sizeof(int32_t));
    CTOFCluster* d_ctof; cudaMalloc(&d_ctof, (size_t)nEv * MAX_CTOF_CL_PER_EV * sizeof(CTOFCluster));
    int32_t*     d_nctof; cudaMalloc(&d_nctof, nEv * sizeof(int32_t));
    CNDCluster*  d_cnd;  cudaMalloc(&d_cnd,  (size_t)nEv * MAX_CND_CL_PER_EV  * sizeof(CNDCluster));
    int32_t*     d_ncnd; cudaMalloc(&d_ncnd, nEv * sizeof(int32_t));
    CDTrackCand* d_cd_trks; cudaMalloc(&d_cd_trks, (size_t)nEv * MAX_CD_TRK_PER_EV * sizeof(CDTrackCand));
    int32_t*     d_n_cd;    cudaMalloc(&d_n_cd, nEv * sizeof(int32_t));
    int max_cvt = nEv * 5 * MAX_CD_TRK_PER_EV;
    CVTTrackInput*  d_cvt_in;  cudaMalloc(&d_cvt_in,  (size_t)max_cvt * sizeof(CVTTrackInput));
    CVTTrackOutput* d_cvt_out; cudaMalloc(&d_cvt_out, (size_t)max_cvt * sizeof(CVTTrackOutput));
    CVTTrackMap*    d_cvt_map; cudaMalloc(&d_cvt_map, (size_t)max_cvt * sizeof(CVTTrackMap));
    int32_t*        d_n_cvt;   cudaMalloc(&d_n_cvt,   sizeof(int32_t));

    RecoOutputBatch d_out{};
    d_out.n_events = nEv;
    cudaMalloc(&d_out.ev_hdr,  nEv * sizeof(RecEventOut));
    cudaMalloc(&d_out.n_part,  nEv * sizeof(int32_t));
    cudaMalloc(&d_out.n_trk,   nEv * sizeof(int32_t));
    cudaMalloc(&d_out.n_cal,   nEv * sizeof(int32_t));
    cudaMalloc(&d_out.n_scint, nEv * sizeof(int32_t));
    cudaMalloc(&d_out.n_cher,  nEv * sizeof(int32_t));
    cudaMalloc(&d_out.n_traj,  nEv * sizeof(int32_t));
    cudaMalloc(&d_out.n_match, nEv * sizeof(int32_t));
    cudaMalloc(&d_out.part,    (size_t)nEv * MAX_PART_PER_EV  * sizeof(RecParticleOut));
    cudaMalloc(&d_out.trk,     (size_t)nEv * MAX_TRK_PER_EV   * sizeof(RecTrackOut));
    cudaMalloc(&d_out.cal,     (size_t)nEv * MAX_CAL_PER_EV   * sizeof(RecCalOut));
    cudaMalloc(&d_out.scint,   (size_t)nEv * MAX_SCINT_PER_EV * sizeof(RecScintOut));
    cudaMalloc(&d_out.cher,    (size_t)nEv * MAX_CHER_PER_EV  * sizeof(RecCherOut));
    cudaMalloc(&d_out.traj,    (size_t)nEv * MAX_TRAJ_PER_EV  * sizeof(RecTrajOut));
    cudaMalloc(&d_out.match,   (size_t)nEv * MAX_PART_PER_EV  * sizeof(McRecMatchOut));

    size_t vram_free = 0, vram_tot = 0;
    cudaMemGetInfo(&vram_free, &vram_tot);
    double vram_used_mb = (double)(vram_tot - vram_free) / (1024.0 * 1024.0);

    // === RUN FULL ALL-GPU RECONSTRUCTION PIPELINE v2.0! ===
    cudaEventRecord(ev_t[2]);
    launch_dc_segments_and_combos(d_raw, calib.dev, d_segs, d_nseg, d_cfeats, d_cmeta,
                                  d_sec_combos, d_sec_ncombos, d_ncombos, max_combos);
    int32_t n_combos = 0;
    cudaMemcpy(&n_combos, d_ncombos, sizeof(int32_t), cudaMemcpyDeviceToHost);
    if (n_combos > max_combos) n_combos = max_combos;
    if (n_combos > 0) {
        mltd.fix_device(n_combos, d_cfeats, d_cfixed);
        launch_dc_apply_fixer(n_combos, d_cmeta, d_cfixed, d_cfeats);
        mltd.classify_device(n_combos, d_cfeats, d_cprobs, d_ccls);
    }
    launch_dc_select_and_seed_hb(d_raw, mf.dev, calib.dev, d_segs, d_nseg, d_cmeta,
                                 d_sec_combos, d_sec_ncombos, d_cprobs, d_ccls, n_combos,
                                 d_hb_in, d_fd_trks, d_n_fd, d_ev_fd, d_ev_nfd, max_fd);
    int32_t n_hb = 0;
    cudaMemcpy(&n_hb, d_n_fd, sizeof(int32_t), cudaMemcpyDeviceToHost);
    if (n_hb > max_fd) n_hb = max_fd;
    cudaEventRecord(ev_t[3]);

    if (n_hb > 0) launch_dc_kf_fp64(mf.dev, zb, n_hb, d_hb_in, d_hb_out, kf_mode);
    cudaEventRecord(ev_t[4]);

    launch_detectors_clustering(d_raw, calib.dev, d_ftof, d_nftof, d_ecal, d_necal, d_htcc, d_nhtcc, d_ctof, d_nctof, d_cnd, d_ncnd);
    if (n_hb > 0) {
        launch_dc_hb_beta(d_raw, mf.dev, calib.dev, d_raw.n_events, d_hb_out, d_fd_trks, d_ev_fd, d_ev_nfd,
                          d_ftof, d_nftof, d_ecal, d_necal, d_htcc, d_nhtcc);
    }
    launch_dc_prep_tbt(d_raw, mf.dev, calib.dev, n_hb, d_hb_in, d_hb_out, d_fd_trks, d_tb_in, d_tb_map, d_n_tb);
    int32_t n_tb = 0;
    cudaMemcpy(&n_tb, d_n_tb, sizeof(int32_t), cudaMemcpyDeviceToHost);
    if (n_tb > 0) launch_dc_kf_fp64(mf.dev, zb, n_tb, d_tb_in, d_tb_out, kf_mode);
    cudaEventRecord(ev_t[5]);

    if (n_tb > 0) launch_dc_swim_surfaces(mf.dev, calib.dev, n_tb, d_tb_map, d_tb_out, d_fd_trks);
    cudaEventRecord(ev_t[6]);

    int max_cvt_fp = nEv * MAX_CD_TRK_PER_EV;
    cudaMemset(d_n_cvt, 0, sizeof(int32_t));
    launch_cvt_reconstruction(d_raw, mf.dev, calib.dev, d_cd_trks, d_n_cd,
                              d_cvt_in, d_cvt_map, d_n_cvt, max_cvt_fp);
    int32_t n_cvt_fp = 0;
    cudaMemcpy(&n_cvt_fp, d_n_cvt, sizeof(int32_t), cudaMemcpyDeviceToHost);
    if (n_cvt_fp > max_cvt_fp) n_cvt_fp = max_cvt_fp;
    int32_t n_cvt = n_cvt_fp;
    if (n_cvt_fp > 0) {
        launch_cvt_kf_fp32(mf.dev, n_cvt_fp, d_cvt_in, d_cvt_out);
        launch_cvt_finalize(mf.dev, calib.dev, n_cvt_fp, d_cvt_map, d_cvt_in, d_cvt_out, d_cd_trks);
        int max_cvt_sp = max_cvt - n_cvt_fp;
        cudaMemset(d_n_cvt, 0, sizeof(int32_t));
        launch_cvt_search_missing_and_prep_sp(
            d_raw, mf.dev, calib.dev, d_cd_trks, d_n_cd,
            d_cvt_in, d_cvt_out,
            d_cvt_in + n_cvt_fp, d_cvt_map + n_cvt_fp, d_n_cvt, max_cvt_sp);
        int32_t n_cvt_sp = 0;
        cudaMemcpy(&n_cvt_sp, d_n_cvt, sizeof(int32_t), cudaMemcpyDeviceToHost);
        if (n_cvt_sp > max_cvt_sp) n_cvt_sp = max_cvt_sp;
        n_cvt += n_cvt_sp;
        if (n_cvt_sp > 0) {
            launch_cvt_kf_fp32(mf.dev, n_cvt_sp, d_cvt_in + n_cvt_fp, d_cvt_out + n_cvt_fp);
            launch_cvt_finalize(mf.dev, calib.dev, n_cvt_sp, d_cvt_map + n_cvt_fp, d_cvt_in + n_cvt_fp, d_cvt_out + n_cvt_fp, d_cd_trks);
        }
    }
    cudaEventRecord(ev_t[7]);

    launch_event_builder_and_match(d_raw, calib.dev, d_fd_trks, d_ev_fd, d_ev_nfd, d_cd_trks, d_n_cd,
                                   d_ftof, d_nftof, d_ecal, d_necal, d_htcc, d_nhtcc, d_ctof, d_nctof, d_cnd, d_ncnd, d_out);
    cudaEventRecord(ev_t[8]);

    RecoOutputBatch h_out{};
    h_out.n_events = nEv;
    std::vector<RecEventOut>    v_ev(nEv);
    std::vector<int32_t>        v_np(nEv), v_nt(nEv), v_nc(nEv), v_ns(nEv), v_nh(nEv), v_nj(nEv), v_nm(nEv);
    std::vector<RecParticleOut> v_part((size_t)nEv * MAX_PART_PER_EV);
    std::vector<RecTrackOut>    v_trk((size_t)nEv * MAX_TRK_PER_EV);
    std::vector<RecCalOut>      v_cal((size_t)nEv * MAX_CAL_PER_EV);
    std::vector<RecScintOut>    v_sci((size_t)nEv * MAX_SCINT_PER_EV);
    std::vector<RecCherOut>     v_chr((size_t)nEv * MAX_CHER_PER_EV);
    std::vector<RecTrajOut>     v_trj((size_t)nEv * MAX_TRAJ_PER_EV);
    std::vector<McRecMatchOut>  v_mat((size_t)nEv * MAX_PART_PER_EV);

    cudaMemcpy(v_ev.data(),   d_out.ev_hdr,  v_ev.size()*sizeof(RecEventOut), cudaMemcpyDeviceToHost);
    cudaMemcpy(v_np.data(),   d_out.n_part,  nEv*sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(v_nt.data(),   d_out.n_trk,   nEv*sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(v_nc.data(),   d_out.n_cal,   nEv*sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(v_ns.data(),   d_out.n_scint, nEv*sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(v_nh.data(),   d_out.n_cher,  nEv*sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(v_nj.data(),   d_out.n_traj,  nEv*sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(v_nm.data(),   d_out.n_match, nEv*sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(v_part.data(), d_out.part,    v_part.size()*sizeof(RecParticleOut), cudaMemcpyDeviceToHost);
    cudaMemcpy(v_trk.data(),  d_out.trk,     v_trk.size()*sizeof(RecTrackOut), cudaMemcpyDeviceToHost);
    cudaMemcpy(v_cal.data(),  d_out.cal,     v_cal.size()*sizeof(RecCalOut), cudaMemcpyDeviceToHost);
    cudaMemcpy(v_sci.data(),  d_out.scint,   v_sci.size()*sizeof(RecScintOut), cudaMemcpyDeviceToHost);
    cudaMemcpy(v_chr.data(),  d_out.cher,    v_chr.size()*sizeof(RecCherOut), cudaMemcpyDeviceToHost);
    cudaMemcpy(v_trj.data(),  d_out.traj,    v_trj.size()*sizeof(RecTrajOut), cudaMemcpyDeviceToHost);
    cudaMemcpy(v_mat.data(),  d_out.match,   v_mat.size()*sizeof(McRecMatchOut), cudaMemcpyDeviceToHost);
    cudaEventRecord(ev_t[9]);
    cudaEventSynchronize(ev_t[9]);

    h_out.ev_hdr = v_ev.data(); h_out.n_part = v_np.data(); h_out.n_trk = v_nt.data();
    h_out.n_cal = v_nc.data(); h_out.n_scint = v_ns.data(); h_out.n_cher = v_nh.data();
    h_out.n_traj = v_nj.data(); h_out.n_match = v_nm.data();
    h_out.part = v_part.data(); h_out.trk = v_trk.data(); h_out.cal = v_cal.data();
    h_out.scint = v_sci.data(); h_out.cher = v_chr.data(); h_out.traj = v_trj.data(); h_out.match = v_mat.data();

    auto t_w0 = std::chrono::steady_clock::now();
    write_reconhipo_from_batch(out_path, h_raw, h_out);
    auto t_w1 = std::chrono::steady_clock::now();
    double write_ms = std::chrono::duration<double, std::milli>(t_w1 - t_w0).count();

    float ms_h2d=0, ms_seg=0, ms_hb=0, ms_tb=0, ms_sw=0, ms_det=0, ms_eb=0, ms_d2h=0, ms_gpu_tot=0;
    cudaEventElapsedTime(&ms_h2d, ev_t[0], ev_t[1]);
    cudaEventElapsedTime(&ms_seg, ev_t[2], ev_t[3]);
    cudaEventElapsedTime(&ms_hb,  ev_t[3], ev_t[4]);
    cudaEventElapsedTime(&ms_tb,  ev_t[4], ev_t[5]);
    cudaEventElapsedTime(&ms_sw,  ev_t[5], ev_t[6]);
    cudaEventElapsedTime(&ms_det, ev_t[6], ev_t[7]);
    cudaEventElapsedTime(&ms_eb,  ev_t[7], ev_t[8]);
    cudaEventElapsedTime(&ms_d2h, ev_t[8], ev_t[9]);
    cudaEventElapsedTime(&ms_gpu_tot, ev_t[2], ev_t[8]);

    int tot_p=0, tot_e=0, tot_pfd=0, tot_pcd=0, tot_pipfd=0, tot_pimfd=0;
    for (int e = 0; e < nEv; ++e) {
        tot_p += v_np[e];
        for (int r = 0; r < v_np[e]; ++r) {
            auto& p = v_part[e * MAX_PART_PER_EV + r];
            if (p.pid == 11) tot_e++;
            else if (p.pid == 2212 && abs(p.status) < 4000) tot_pfd++;
            else if (p.pid == 2212 && abs(p.status) >= 4000) tot_pcd++;
            else if (p.pid == 211  && abs(p.status) < 4000) tot_pipfd++;
            else if (p.pid == -211 && abs(p.status) < 4000) tot_pimfd++;
        }
    }

    double e2e_ms = read_ms + ms_h2d + ms_gpu_tot + ms_d2h + write_ms;
    double gpu_ms_ev = ms_gpu_tot / nEv;
    double e2e_ms_ev = e2e_ms / nEv;
    std::printf("\n==========================================================================\n");
    std::printf("[cuda-clas12-reco v6.0] events=%d kf_mode=%d | init=%.1fms | VRAM=%.0fMB | CVT_KF=%d\n",
        nEv, kf_mode, init_ms, vram_used_mb, n_cvt);
    std::printf("  Counts: combos=%d HB_trks=%d TB_trks=%d | REC::Particle=%d (e-=%d, p_FD=%d, p_CD=%d, pi+FD=%d, pi-FD=%d)\n",
        n_combos, n_hb, n_tb, tot_p, tot_e, tot_pfd, tot_pcd, tot_pipfd, tot_pimfd);
    std::printf("  GPU Kernels: seg+MLTD=%.2fms | HB_KF=%.2fms | T2D+TB_KF=%.2fms | Swim=%.2fms | Det+CVT=%.2fms | EB+Match=%.2fms\n",
        ms_seg, ms_hb, ms_tb, ms_sw, ms_det, ms_eb);
    std::printf("  GPU-ONLY (zero-copy VRAM): %.2f ms (%.4f ms/ev | %.0f ev/s | %.0fx vs 66.14ms 1-core!)\n",
        ms_gpu_tot, gpu_ms_ev, 1000.0 / gpu_ms_ev, 66.14 / gpu_ms_ev);
    std::printf("  E2E (HIPO read=%.1fms + H2D=%.1fms + GPU=%.1fms + D2H=%.1fms + HIPO write=%.1fms):\n",
        read_ms, ms_h2d, ms_gpu_tot, ms_d2h, write_ms);
    std::printf("    %.2f ms total (%.4f ms/ev | %.0f ev/s | %.1fx vs 66.14ms 4G | %.1fx vs 105.19ms anchor | %.0fx vs 1024ms prod!)\n",
        e2e_ms, e2e_ms_ev, 1000.0 / e2e_ms_ev, 66.14 / e2e_ms_ev, 105.19 / e2e_ms_ev, 1023.8 / e2e_ms_ev);
    std::printf("==========================================================================\n");

    for (void* p : raw_allocs) cudaFree(p);
    return 0;
}
