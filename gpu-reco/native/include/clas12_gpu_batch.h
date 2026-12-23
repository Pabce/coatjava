#ifndef CLAS12_GPU_BATCH_H
#define CLAS12_GPU_BATCH_H

#include <cstdint>

namespace clas12gpu {

// Shared flat CSR Structure-of-Arrays (SoA) event-batch contract between
// cuda-clas12-sim (@gpu-detsim) and cuda-clas12-reco (@gpu-reco).
// All arrays live either on pinned host memory or device VRAM (see `on_device`).
// For every CSR bank, event `e` owns slice [offsets[e], offsets[e + 1]).
// Total rows = offsets[n_events]. All fields match HIPO4 CLAS12 raw bank schemas.

struct BankDC_TDC {
    int32_t* offsets = nullptr;    // [n_events + 1]
    int8_t*  sector = nullptr;     // 1..6
    int8_t*  layer = nullptr;      // 1..36
    int16_t* component = nullptr;  // 1..112
    int8_t*  order = nullptr;      // 2 (normal), 40/50 (noise)
    int32_t* tdc = nullptr;
    int32_t  capacity = 0;
};

struct BankADC {
    int32_t* offsets = nullptr;    // [n_events + 1]
    int8_t*  sector = nullptr;
    int8_t*  layer = nullptr;
    int16_t* component = nullptr;
    int8_t*  order = nullptr;
    int32_t* adc = nullptr;
    float*   time = nullptr;
    int16_t* ped = nullptr;
    int32_t  capacity = 0;
};

struct BankTDC {
    int32_t* offsets = nullptr;    // [n_events + 1]
    int8_t*  sector = nullptr;
    int8_t*  layer = nullptr;
    int16_t* component = nullptr;
    int8_t*  order = nullptr;
    int32_t* tdc = nullptr;
    int32_t  capacity = 0;
};

struct BankBST_ADC {
    int32_t* offsets = nullptr;    // [n_events + 1]
    int8_t*  sector = nullptr;
    int8_t*  layer = nullptr;
    int16_t* component = nullptr;
    int8_t*  order = nullptr;
    int32_t* adc = nullptr;
    float*   time = nullptr;
    int16_t* ped = nullptr;
    int64_t* timestamp = nullptr;
    int32_t  capacity = 0;
};

struct BankBMT_ADC {
    int32_t* offsets = nullptr;    // [n_events + 1]
    int8_t*  sector = nullptr;
    int8_t*  layer = nullptr;
    int16_t* component = nullptr;
    int8_t*  order = nullptr;
    int32_t* adc = nullptr;
    float*   time = nullptr;
    int16_t* ped = nullptr;
    int32_t* integral = nullptr;
    int64_t* timestamp = nullptr;
    int32_t  capacity = 0;
};

struct BankMC_Particle {
    int32_t* offsets = nullptr;    // [n_events + 1]
    int32_t* pid = nullptr;
    float*   px = nullptr;
    float*   py = nullptr;
    float*   pz = nullptr;
    float*   vx = nullptr;
    float*   vy = nullptr;
    float*   vz = nullptr;
    float*   vt = nullptr;
    int32_t  capacity = 0;
};

struct BankMC_True {
    int32_t* offsets = nullptr;    // [n_events + 1]
    int8_t*  detector = nullptr;
    int32_t* pid = nullptr;
    int32_t* tid = nullptr;
    int32_t* otid = nullptr;
    float*   totEdep = nullptr;
    float*   avgX = nullptr;
    float*   avgY = nullptr;
    float*   avgZ = nullptr;
    float*   avgT = nullptr;
    int32_t  capacity = 0;
};

struct RawEventBatch {
    int32_t n_events = 0;
    bool    on_device = false;

    // RUN::config & RUN::rf (flat per-event arrays of length n_events)
    int32_t* run = nullptr;
    int32_t* event_num = nullptr;
    float*   torus_scale = nullptr;
    float*   solenoid_scale = nullptr;
    float*   rf_time = nullptr;      // RUN::rf id=1 time (ns)

    // MC truth banks
    BankMC_Particle mc_part;
    BankMC_True     mc_true;         // optional (offsets == nullptr if omitted)

    // Detector raw banks
    BankDC_TDC  dc_tdc;
    BankADC     ftof_adc;
    BankTDC     ftof_tdc;
    BankADC     ecal_adc;
    BankTDC     ecal_tdc;
    BankADC     htcc_adc;
    BankTDC     htcc_tdc;
    BankBST_ADC bst_adc;
    BankBMT_ADC bmt_adc;
    BankADC     ctof_adc;
    BankTDC     ctof_tdc;
    BankADC     cnd_adc;
    BankTDC     cnd_tdc;
};

} // namespace clas12gpu
#endif // CLAS12_GPU_BATCH_H
