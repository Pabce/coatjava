#pragma once
#include <string>
#include <vector>
#include <cstdint>
#include "clas12_gpu_batch.h"
#include "clas12_reco_batch.cuh"

namespace clas12gpu {

// Owning host-side storage backing RawEventBatch (pinned or standard vectors) + passthrough MC banks
struct HostRawBatch {
    RawEventBatch view{};
    // Raw event passthrough metadata for RUN::config, MC::Event, MC::Lund, MC::True
    std::vector<int32_t> run, evnum, unixtime;
    std::vector<int64_t> trigger, timestamp;
    std::vector<int8_t>  cfg_type, cfg_mode;
    std::vector<float>   torus, solenoid, rf_time;

    // Passthrough MC::Event
    struct McEventRow { int16_t npart, atarget, ztarget, btype, targetid, processid; float ptarget, pbeam, ebeam, weight; };
    std::vector<McEventRow> mc_ev;
    std::vector<uint8_t>    has_mc_ev;

    // Passthrough MC::Lund (40,3) for downstream onep-analysis truth evaluation
    struct McLundRow {
        int8_t index, type, parent, daughter;
        int32_t pid;
        float lifetime, px, py, pz, energy, mass, vx, vy, vz;
    };
    std::vector<int32_t>   mc_l_off;
    std::vector<McLundRow> mc_l_rows;

    // Backing vectors for RawEventBatch CSR banks
    std::vector<int32_t> mc_p_off, mc_p_pid;
    std::vector<float>   mc_p_px, mc_p_py, mc_p_pz, mc_p_vx, mc_p_vy, mc_p_vz, mc_p_vt;

    std::vector<int32_t> mc_t_off, mc_t_pid, mc_t_tid, mc_t_otid;
    std::vector<int8_t>  mc_t_det;
    std::vector<float>   mc_t_edep, mc_t_x, mc_t_y, mc_t_z, mc_t_t;

    std::vector<int32_t> dc_off, dc_tdc;
    std::vector<int8_t>  dc_sec, dc_lay, dc_ord;
    std::vector<int16_t> dc_comp;

    struct VecADC {
        std::vector<int32_t> off, adc;
        std::vector<int8_t>  sec, lay, ord;
        std::vector<int16_t> comp, ped;
        std::vector<float>   time;
        void bind(BankADC& b) {
            b.offsets = off.data(); b.sector = sec.data(); b.layer = lay.data();
            b.component = comp.data(); b.order = ord.data();
            b.adc = adc.data(); b.time = time.data(); b.ped = ped.data();
            b.capacity = (int32_t)adc.size();
        }
    };
    struct VecTDC {
        std::vector<int32_t> off, tdc;
        std::vector<int8_t>  sec, lay, ord;
        std::vector<int16_t> comp;
        void bind(BankTDC& b) {
            b.offsets = off.data(); b.sector = sec.data(); b.layer = lay.data();
            b.component = comp.data(); b.order = ord.data(); b.tdc = tdc.data();
            b.capacity = (int32_t)tdc.size();
        }
    };
    VecADC ftof_adc, ecal_adc, htcc_adc, ctof_adc, cnd_adc, bst_adc, bmt_adc;
    VecTDC ftof_tdc, ecal_tdc, htcc_tdc, ctof_tdc, cnd_tdc;

    void bind_view();
};

bool read_mchipo_to_batch(const std::string& path, HostRawBatch& out, int max_events = -1);
bool write_reconhipo_from_batch(const std::string& out_path, const HostRawBatch& raw, const RecoOutputBatch& rec);

} // namespace clas12gpu
