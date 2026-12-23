#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>

namespace clas12gpu {

struct DCWireGeom {
    float x0, y0, z0;
    float ux, uy;
    float xm, ym;
    float status;
};

struct DCT2DParam {
    float v0, vmid, R, tmax, distbeta, deltanm, delBf, b1, b2, b3, b4;
};

struct FTOFPaddleCalib {
    float cx, cy, cz;
    float nx, ny, nz;
    float ax, ay, az;
    float len, wid;
    float mipaL, mipaR;
    float veffL, veffR;
    float attL, attR;
    float tdcConvL, tdcConvR;
    float toffLR, p2p, rfpad, status;
};

struct ECALPlane {
    float px, py, pz, nx, ny, nz;
};

struct ECALStripCalib {
    float x0, y0, z0, x1, y1, z1;
    float gain, attA, attB, attC, veff, a0, a1, a2, dist_edge, status;
};

struct HTCCCalib {
    float gain, time_shift, status;
};

struct CTOFCalib {
    float mx, my, mz, len, phi;
    float mipaU, mipaD, veffU, veffD, attU, attD, tdcU, tdcD, toffUD, p2p, rfpad, status;
};

struct EBSfParam {
    float sf[4];
    float sfs[4];
};

struct BSTModuleCalib {
    float cx, cy, cz;
    float ux[3], uy[3], uz[3];
    float valid;
};

struct BMTLayerCalib {
    float axis;           // 0 = C-tile (z), 1 = Z-tile (phi)
    float radius, zmin, zmax;
    float phi_min[3], phi_max[3];
    float drift_gap, lorentz_angle;
    float nstrips, ngroups;
    float group_size[16];
    float group_pitch[16];
};

// Complete GPU-resident RG-M calibration & geometry v2 (~1.02 MB -> fits in L2 cache!)
struct CalibDev {
    float xb, yb, tz;
    float dc_zbounds[13];
    DCWireGeom*      dc_wires;    // [6 * 36 * 112]
    DCT2DParam*      dc_t2d;      // [6 * 6]
    FTOFPaddleCalib* ftof;        // [6 * 90]
    ECALPlane*       ec_planes;   // [6 * 3]
    ECALStripCalib*  ec_strips;   // [6 * 9 * 68]
    HTCCCalib*       htcc;        // [6 * 2 * 4]
    CTOFCalib*       ctof;        // [48]
    EBSfParam*       eb_sf;       // [6]
    BSTModuleCalib*  bst;         // [6 * 18]
    BMTLayerCalib*   bmt;         // [6]
};

static inline uint32_t bswap32(uint32_t v) {
    return ((v & 0x000000FFu) << 24) | ((v & 0x0000FF00u) << 8) |
           ((v & 0x00FF0000u) >> 8)  | ((v & 0xFF000000u) >> 24);
}

struct CalibHost {
    CalibDev host{};
    CalibDev dev{};
    std::vector<float> flat_buf;
    float* d_flat = nullptr;

    bool load_and_upload(const char* path, bool upload_gpu = true) {
        FILE* f = std::fopen(path, "rb");
        if (!f) { std::fprintf(stderr, "[Calib] Cannot open %s\n", path); return false; }
        std::fseek(f, 0, SEEK_END);
        size_t sz = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        std::vector<uint8_t> raw(sz);
        if (std::fread(raw.data(), 1, sz, f) != sz) { std::fclose(f); return false; }
        std::fclose(f);

        uint32_t magic_be = 0, ver_be = 0;
        std::memcpy(&magic_be, raw.data(), 4);
        std::memcpy(&ver_be, raw.data() + 4, 4);
        uint32_t magic = bswap32(magic_be);
        uint32_t ver   = bswap32(ver_be);
        if (magic != 0x43313243u || ver != 2u) {
            std::fprintf(stderr, "[Calib] Bad magic/ver 0x%08x v%u\n", magic, ver);
            return false;
        }
        size_t nfloats = (sz - 8) / 4;
        flat_buf.resize(nfloats);
        for (size_t i = 0; i < nfloats; ++i) {
            uint32_t u;
            std::memcpy(&u, raw.data() + 8 + i * 4, 4);
            u = bswap32(u);
            std::memcpy(&flat_buf[i], &u, 4);
        }

        auto bind_ptrs = [&](CalibDev& c, float* base) {
            size_t off = 0;
            c.xb = flat_buf[0]; c.yb = flat_buf[1]; c.tz = flat_buf[2]; off = 3;
            for (int i = 0; i < 13; ++i) c.dc_zbounds[i] = flat_buf[off + i]; off += 13;
            c.dc_wires  = reinterpret_cast<DCWireGeom*>(base + off);      off += 6 * 36 * 112 * 8;
            c.dc_t2d    = reinterpret_cast<DCT2DParam*>(base + off);      off += 6 * 6 * 11;
            c.ftof      = reinterpret_cast<FTOFPaddleCalib*>(base + off); off += 6 * 90 * 23;
            c.ec_planes = reinterpret_cast<ECALPlane*>(base + off);       off += 6 * 3 * 6;
            c.ec_strips = reinterpret_cast<ECALStripCalib*>(base + off);  off += 6 * 9 * 68 * 16;
            c.htcc      = reinterpret_cast<HTCCCalib*>(base + off);       off += 6 * 2 * 4 * 3;
            c.ctof      = reinterpret_cast<CTOFCalib*>(base + off);       off += 48 * 17;
            c.eb_sf     = reinterpret_cast<EBSfParam*>(base + off);       off += 6 * 8;
            c.bst       = reinterpret_cast<BSTModuleCalib*>(base + off);  off += 6 * 18 * 13;
            c.bmt       = reinterpret_cast<BMTLayerCalib*>(base + off);   off += 6 * 46;
            return off;
        };

        size_t consumed = bind_ptrs(host, flat_buf.data());
        if (consumed != nfloats) {
            std::fprintf(stderr, "[Calib] Size mismatch: consumed %zu floats vs file %zu floats!\n", consumed, nfloats);
            return false;
        }
        if (upload_gpu) {
            cudaError_t err = cudaMalloc(&d_flat, nfloats * sizeof(float));
            if (err != cudaSuccess) return false;
            cudaMemcpy(d_flat, flat_buf.data(), nfloats * sizeof(float), cudaMemcpyHostToDevice);
            bind_ptrs(dev, d_flat);
        }
        return true;
    }

    ~CalibHost() {
        if (d_flat) cudaFree(d_flat);
    }
};

} // namespace clas12gpu
