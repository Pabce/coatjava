#pragma once
#include <cstdint>

namespace clas12gpu {

static constexpr int MAX_PART_PER_EV  = 32;
static constexpr int MAX_CAL_PER_EV   = 48;
static constexpr int MAX_SCINT_PER_EV = 48;
static constexpr int MAX_CHER_PER_EV  = 16;
static constexpr int MAX_TRK_PER_EV   = 24;
static constexpr int MAX_TRAJ_PER_EV  = 192; // up to 8 traj planes per track

struct RecEventOut {
    float startTime;
    float rfTime;
    int64_t category;
    int64_t topology;
};

struct RecParticleOut {
    int32_t pid;
    float px, py, pz;
    float vx, vy, vz, vt;
    int8_t charge;
    float beta;
    float chi2pid;
    int16_t status;
};

struct RecTrackOut {
    int16_t index, pindex;
    int8_t detector, sector;
    int16_t status;
    int8_t q;
    float chi2;
    int16_t ndf, hbindex;
};

struct RecCalOut {
    int16_t index, pindex;
    int8_t detector, sector, layer;
    float energy, time, path, chi2;
    float x, y, z, hx, hy, hz;
    float lu, lv, lw, du, dv, dw;
    float m2u, m2v, m2w;
    int16_t status;
};

struct RecScintOut {
    int16_t index, pindex;
    int8_t detector, sector, layer;
    int16_t component;
    float energy, time, path, chi2;
    float x, y, z, hx, hy, hz;
    int16_t status;
};

struct RecCherOut {
    int16_t index, pindex;
    int8_t detector, sector;
    float nphe, time, path, chi2;
    float x, y, z, dtheta, dphi;
    int16_t status;
};

struct RecTrajOut {
    int16_t pindex, index;
    int8_t detector, layer;
    float x, y, z, cx, cy, cz, path, edge;
};

struct McRecMatchOut {
    int16_t pindex, mcindex;
    int64_t player1, player2, mclayer1, mclayer2;
    float quality;
};

// Fixed-stride-per-event output buffer (zero atomic global allocation, 100% deterministic event ordering!)
struct RecoOutputBatch {
    int32_t n_events = 0;
    RecEventOut*    ev_hdr   = nullptr; // [n_events]
    int32_t*        n_part   = nullptr; // [n_events]
    int32_t*        n_trk    = nullptr;
    int32_t*        n_cal    = nullptr;
    int32_t*        n_scint  = nullptr;
    int32_t*        n_cher   = nullptr;
    int32_t*        n_traj   = nullptr;
    int32_t*        n_match  = nullptr;

    RecParticleOut* part     = nullptr; // [n_events * MAX_PART_PER_EV]
    RecTrackOut*    trk      = nullptr; // [n_events * MAX_TRK_PER_EV]
    RecCalOut*      cal      = nullptr; // [n_events * MAX_CAL_PER_EV]
    RecScintOut*    scint    = nullptr; // [n_events * MAX_SCINT_PER_EV]
    RecCherOut*     cher     = nullptr; // [n_events * MAX_CHER_PER_EV]
    RecTrajOut*     traj     = nullptr; // [n_events * MAX_TRAJ_PER_EV]
    McRecMatchOut*  match    = nullptr; // [n_events * MAX_PART_PER_EV]
};

} // namespace clas12gpu
