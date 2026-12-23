#include "clas12_gpu_magfield.cuh"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstring>

namespace clas12gpu {

static inline uint32_t bswap32(uint32_t v) {
    return ((v & 0x000000FFu) << 24) |
           ((v & 0x0000FF00u) << 8)  |
           ((v & 0x00FF0000u) >> 8)  |
           ((v & 0xFF000000u) >> 24);
}
static inline int32_t read_be_i32(const uint8_t* p) {
    uint32_t v; std::memcpy(&v, p, 4); return (int32_t)bswap32(v);
}
static inline float read_be_f32(const uint8_t* p) {
    uint32_t v; std::memcpy(&v, p, 4); v = bswap32(v);
    float f; std::memcpy(&f, &v, 4); return f;
}

struct RawMagMap {
    int n1, n2, n3;
    float q1min, q1max, q2min, q2max, q3min, q3max;
    std::vector<float> b1, b2, b3;
};

static bool read_binary_map(const char* path, RawMagMap& out) {
    FILE* f = std::fopen(path, "rb");
    if (!f) { std::fprintf(stderr, "Failed to open magfield: %s\n", path); return false; }
    uint8_t hdr[80];
    if (std::fread(hdr, 1, 80, f) != 80) { std::fclose(f); return false; }
    int32_t magic = read_be_i32(hdr + 0);
    if (magic != 0xced) {
        std::fprintf(stderr, "Bad magfield magic 0x%x in %s\n", magic, path);
        std::fclose(f);
        return false;
    }
    out.q1min = read_be_f32(hdr + 24); out.q1max = read_be_f32(hdr + 28); out.n1 = read_be_i32(hdr + 32);
    out.q2min = read_be_f32(hdr + 36); out.q2max = read_be_f32(hdr + 40); out.n2 = read_be_i32(hdr + 44);
    out.q3min = read_be_f32(hdr + 48); out.q3max = read_be_f32(hdr + 52); out.n3 = read_be_i32(hdr + 56);
    size_t npts = (size_t)out.n1 * out.n2 * out.n3;
    std::vector<uint8_t> raw(npts * 12);
    if (std::fread(raw.data(), 1, raw.size(), f) != raw.size()) {
        std::fprintf(stderr, "Short read in %s\n", path);
        std::fclose(f);
        return false;
    }
    std::fclose(f);
    out.b1.resize(npts); out.b2.resize(npts); out.b3.resize(npts);
    for (size_t i = 0; i < npts; ++i) {
        const uint8_t* p = raw.data() + i * 12;
        out.b1[i] = read_be_f32(p + 0);
        out.b2[i] = read_be_f32(p + 4);
        out.b3[i] = read_be_f32(p + 8);
    }
    return true;
}

bool MagFieldHost::load_and_upload(
    const char* torus_path, const char* sol_path,
    float torus_scale, float sol_scale, float sol_shift_z,
    float tor_shift_x, float tor_shift_y, float tor_shift_z)
{
    free_gpu();
    vram_bytes = 0;

    if (torus_path && torus_path[0]) {
        RawMagMap tm;
        if (!read_binary_map(torus_path, tm)) return false;
        size_t npts = (size_t)tm.n1 * tm.n2 * tm.n3;
        std::vector<float4> h_t(npts);
        for (size_t i = 0; i < npts; ++i) h_t[i] = make_float4(tm.b1[i], tm.b2[i], tm.b3[i], 0.0f);
        cudaError_t err = cudaMalloc(&d_torus, npts * sizeof(float4));
        if (err != cudaSuccess) return false;
        cudaMemcpy(d_torus, h_t.data(), npts * sizeof(float4), cudaMemcpyHostToDevice);
        dev.torus_data = d_torus;
        dev.t_n1 = tm.n1; dev.t_n2 = tm.n2; dev.t_n3 = tm.n3;
        dev.t_q1_min = tm.q1min; dev.t_q1_max = tm.q1max;
        dev.t_q2_min = tm.q2min; dev.t_q2_max = tm.q2max;
        dev.t_q3_min = tm.q3min; dev.t_q3_max = tm.q3max;
        dev.t_dq1_inv = (tm.n1 > 1) ? ((float)(tm.n1 - 1) / (tm.q1max - tm.q1min)) : 0.f;
        dev.t_dq2_inv = (tm.n2 > 1) ? ((float)(tm.n2 - 1) / (tm.q2max - tm.q2min)) : 0.f;
        dev.t_dq3_inv = (tm.n3 > 1) ? ((float)(tm.n3 - 1) / (tm.q3max - tm.q3min)) : 0.f;
        dev.t_scale = torus_scale;
        dev.t_shift_x = tor_shift_x; dev.t_shift_y = tor_shift_y; dev.t_shift_z = tor_shift_z;
        vram_bytes += npts * sizeof(float4);
    }

    if (sol_path && sol_path[0]) {
        RawMagMap sm;
        if (!read_binary_map(sol_path, sm)) return false;
        size_t npts = (size_t)sm.n2 * sm.n3;
        std::vector<float2> h_s(npts);
        for (size_t i = 0; i < npts; ++i) h_s[i] = make_float2(sm.b2[i], sm.b3[i]);
        cudaError_t err = cudaMalloc(&d_sol, npts * sizeof(float2));
        if (err != cudaSuccess) return false;
        cudaMemcpy(d_sol, h_s.data(), npts * sizeof(float2), cudaMemcpyHostToDevice);
        dev.sol_data = d_sol;
        dev.s_n2 = sm.n2; dev.s_n3 = sm.n3;
        dev.s_q2_min = sm.q2min; dev.s_q2_max = sm.q2max;
        dev.s_q3_min = sm.q3min; dev.s_q3_max = sm.q3max;
        dev.s_dq2_inv = (sm.n2 > 1) ? ((float)(sm.n2 - 1) / (sm.q2max - sm.q2min)) : 0.f;
        dev.s_dq3_inv = (sm.n3 > 1) ? ((float)(sm.n3 - 1) / (sm.q3max - sm.q3min)) : 0.f;
        dev.s_scale = sol_scale;
        dev.s_shift_x = 0.0f; dev.s_shift_y = 0.0f; dev.s_shift_z = sol_shift_z;
        vram_bytes += npts * sizeof(float2);
    }

    return true;
}

void MagFieldHost::free_gpu() {
    if (d_torus) { cudaFree(d_torus); d_torus = nullptr; dev.torus_data = nullptr; }
    if (d_sol)   { cudaFree(d_sol);   d_sol   = nullptr; dev.sol_data   = nullptr; }
    vram_bytes = 0;
}

} // namespace clas12gpu
