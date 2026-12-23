#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "clas12_gpu_batch.h"
#include "clas12_reco_batch.cuh"

namespace clas12gpu {

struct RecoBatchTimings {
    double init_ms        = 0.0;
    double seg_mltd_ms    = 0.0;
    double hb_kf_ms       = 0.0;
    double t2d_tb_kf_ms   = 0.0;
    double swim_ms        = 0.0;
    double det_cvt_ms     = 0.0;
    double eb_match_ms    = 0.0;
    double gpu_only_ms    = 0.0;
    double d2h_ms         = 0.0;
    int    n_events       = 0;
    int    n_combos       = 0;
    int    n_hb_tracks    = 0;
    int    n_tb_tracks    = 0;
    int    n_rec_part     = 0;
    int    n_e = 0, n_pfd = 0, n_pcd = 0;
    size_t vram_used_bytes = 0;
};

struct HostRecoStorage {
    RecoOutputBatch view{};
    std::vector<RecEventOut>    ev_hdr;
    std::vector<int32_t>        n_part, n_trk, n_cal, n_scint, n_cher, n_traj, n_match;
    std::vector<RecParticleOut> part;
    std::vector<RecTrackOut>    trk;
    std::vector<RecCalOut>      cal;
    std::vector<RecScintOut>    scint;
    std::vector<RecCherOut>     cher;
    std::vector<RecTrajOut>     traj;
    std::vector<McRecMatchOut>  match;

    void resize(int nEv) {
        view.n_events = nEv;
        ev_hdr.resize(nEv);
        n_part.resize(nEv); n_trk.resize(nEv); n_cal.resize(nEv);
        n_scint.resize(nEv); n_cher.resize(nEv); n_traj.resize(nEv); n_match.resize(nEv);
        part.resize((size_t)nEv * MAX_PART_PER_EV);
        trk.resize((size_t)nEv * MAX_TRK_PER_EV);
        cal.resize((size_t)nEv * MAX_CAL_PER_EV);
        scint.resize((size_t)nEv * MAX_SCINT_PER_EV);
        cher.resize((size_t)nEv * MAX_CHER_PER_EV);
        traj.resize((size_t)nEv * MAX_TRAJ_PER_EV);
        match.resize((size_t)nEv * MAX_PART_PER_EV);
        view.ev_hdr  = ev_hdr.data();
        view.n_part  = n_part.data();  view.n_trk   = n_trk.data();
        view.n_cal   = n_cal.data();   view.n_scint = n_scint.data();
        view.n_cher  = n_cher.data();  view.n_traj  = n_traj.data();
        view.n_match = n_match.data();
        view.part    = part.data();    view.trk     = trk.data();
        view.cal     = cal.data();     view.scint   = scint.data();
        view.cher    = cher.data();    view.traj    = traj.data();
        view.match   = match.data();
    }
};

// Persistent GPU-resident CLAS12 Reconstruction Engine (ZERO JVM!).
// Accepts GPU-resident clas12gpu::RawEventBatch (on_device=true) directly from
// Clas12GpuSimulator::simulateBatchToDevice() with ZERO intermediate HIPO or CPU copies!
class Clas12GpuRecoEngine {
public:
    Clas12GpuRecoEngine();
    ~Clas12GpuRecoEngine();
    Clas12GpuRecoEngine(const Clas12GpuRecoEngine&) = delete;
    Clas12GpuRecoEngine& operator=(const Clas12GpuRecoEngine&) = delete;

    bool init(const std::string& data_dir,
              const std::string& magfield_dir,
              int device_id = 0,
              int reserve_events = 2500,
              int kf_mode = 2);

    void reserve(int max_events);

    // Zero-copy VRAM reconstruction: d_raw.on_device MUST be true!
    // Runs all GPU reco stages in persistent VRAM arena and copies only compact REC::* outputs to h_out.
    bool reconstructDeviceBatch(const RawEventBatch& d_raw,
                                HostRecoStorage& h_out,
                                RecoBatchTimings* tm = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace clas12gpu
