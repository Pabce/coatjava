#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include <cmath>

namespace clas12gpu {

struct MagFieldDev {
    // Symmetric Torus: 12-fold symmetric [0..30 deg], float4 = {Bx, By, Bz, 0} in kG (sector-1 half wedge)
    const float4* torus_data = nullptr;
    float t_q1_min = 0.f, t_q1_max = 30.f, t_dq1_inv = 0.f;  // phi [deg]
    float t_q2_min = 0.f, t_q2_max = 500.f, t_dq2_inv = 0.f; // rho [cm]
    float t_q3_min = 100.f, t_q3_max = 600.f, t_dq3_inv = 0.f; // z [cm]
    int   t_n1 = 0, t_n2 = 0, t_n3 = 0;
    float t_scale = -1.f;
    float t_shift_x = 0.f, t_shift_y = 0.f, t_shift_z = 0.f;

    // Symmetric Solenoid: azimuthally symmetric, float2 = {Brho, Bz} in kG
    const float2* sol_data = nullptr;
    float s_q2_min = 0.f, s_q2_max = 300.f, s_dq2_inv = 0.f; // rho [cm]
    float s_q3_min = -300.f, s_q3_max = 300.f, s_dq3_inv = 0.f; // z [cm]
    int   s_n2 = 0, s_n3 = 0;
    float s_scale = -1.f;
    float s_shift_x = 0.f, s_shift_y = 0.f, s_shift_z = -3.f;
};

struct MagFieldHost {
    MagFieldDev dev;
    float4* d_torus = nullptr;
    float2* d_sol   = nullptr;
    size_t  vram_bytes = 0;

    bool load_and_upload(const char* torus_path, const char* sol_path,
                         float torus_scale = -1.0f, float sol_scale = -1.0f,
                         float sol_shift_z = -3.0f,
                         float tor_shift_x = 0.0f, float tor_shift_y = 0.0f, float tor_shift_z = 0.0f);
    void free_gpu();
};

// Exact device evaluation matching cnuphys.magfield.CompositeProbe (returns kG in lab frame)
__device__ __forceinline__ void magfield_lab_kG(
    const MagFieldDev& mf, float x, float y, float z,
    float& bx_out, float& by_out, float& bz_out)
{
    float bx = 0.0f, by = 0.0f, bz = 0.0f;

    // --- 1. Symmetric Solenoid (2D bilinear in rho, z) ---
    if (mf.sol_data != nullptr && mf.s_scale != 0.0f) {
        float sx = x - mf.s_shift_x;
        float sy = y - mf.s_shift_y;
        float sz = z - mf.s_shift_z;
        float rho = sqrtf(sx * sx + sy * sy);
        if (rho >= mf.s_q2_min && rho < mf.s_q2_max && sz >= mf.s_q3_min && sz < mf.s_q3_max) {
            float u2 = (rho - mf.s_q2_min) * mf.s_dq2_inv;
            float u3 = (sz  - mf.s_q3_min) * mf.s_dq3_inv;
            int n2 = (int)floorf(u2);
            int n3 = (int)floorf(u3);
            if (n2 >= 0 && n2 < mf.s_n2 - 1 && n3 >= 0 && n3 < mf.s_n3 - 1) {
                float f1 = u2 - (float)n2;
                float f2 = u3 - (float)n3;
                float g1 = 1.0f - f1;
                float g2 = 1.0f - f2;
                int i00 = n2 * mf.s_n3 + n3;
                int i10 = i00 + mf.s_n3;
                float2 b00 = __ldg(&mf.sol_data[i00]);
                float2 b01 = __ldg(&mf.sol_data[i00 + 1]);
                float2 b10 = __ldg(&mf.sol_data[i10]);
                float2 b11 = __ldg(&mf.sol_data[i10 + 1]);
                float brho = (b00.x * g2 + b01.x * f2) * g1 + (b10.x * g2 + b11.x * f2) * f1;
                float sbz  = (b00.y * g2 + b01.y * f2) * g1 + (b10.y * g2 + b11.y * f2) * f1;
                float cphi = (rho > 1e-12f) ? (sx / rho) : 1.0f;
                float sphi = (rho > 1e-12f) ? (sy / rho) : 0.0f;
                bx += (brho * cphi) * mf.s_scale;
                by += (brho * sphi) * mf.s_scale;
                bz += sbz * mf.s_scale;
            }
        }
    }

    // --- 2. Symmetric Torus (12-fold symmetric 3D trilinear in phi, rho, z) ---
    if (mf.torus_data != nullptr && mf.t_scale != 0.0f) {
        float tx = x - mf.t_shift_x;
        float ty = y - mf.t_shift_y;
        float tz = z - mf.t_shift_z;
        float rho = sqrtf(tx * tx + ty * ty);
        if (rho >= mf.t_q2_min && rho < mf.t_q2_max && tz >= mf.t_q3_min && tz < mf.t_q3_max) {
            float phi = atan2f(ty, tx) * 57.29577951308232f; // rad -> deg
            if (phi < 0.0f) phi += 360.0f;
            // Sector [1..6]: (-30..30]=1, (30..90]=2, ...
            int sector;
            float rel_phi;
            if (phi > 330.0f || phi <= 30.0f) {
                sector = 1;
                rel_phi = (phi > 330.0f) ? (phi - 360.0f) : phi;
            } else if (phi <= 90.0f) {
                sector = 2; rel_phi = phi - 60.0f;
            } else if (phi <= 150.0f) {
                sector = 3; rel_phi = phi - 120.0f;
            } else if (phi <= 210.0f) {
                sector = 4; rel_phi = phi - 180.0f;
            } else if (phi <= 270.0f) {
                sector = 5; rel_phi = phi - 240.0f;
            } else {
                sector = 6; rel_phi = phi - 300.0f;
            }
            bool flip = (rel_phi < 0.0f);
            float aphi = fabsf(rel_phi);
            float u1 = (aphi - mf.t_q1_min) * mf.t_dq1_inv;
            float u2 = (rho  - mf.t_q2_min) * mf.t_dq2_inv;
            float u3 = (tz   - mf.t_q3_min) * mf.t_dq3_inv;
            int n1 = (int)floorf(u1);
            int n2 = (int)floorf(u2);
            int n3 = (int)floorf(u3);
            if (n1 == mf.t_n1 - 1) n1 = mf.t_n1 - 2; // exact boundary phi == 30.0
            if (n1 >= 0 && n1 < mf.t_n1 - 1 && n2 >= 0 && n2 < mf.t_n2 - 1 && n3 >= 0 && n3 < mf.t_n3 - 1) {
                float xd = u1 - (float)n1;
                float yd = u2 - (float)n2;
                float zd = u3 - (float)n3;
                float omxd = 1.0f - xd;
                float omyd = 1.0f - yd;
                float omzd = 1.0f - zd;

                int n23 = mf.t_n2 * mf.t_n3;
                int i000 = n1 * n23 + n2 * mf.t_n3 + n3;
                int i010 = i000 + mf.t_n3;
                int i100 = i000 + n23;
                int i110 = i100 + mf.t_n3;

                float4 b000 = __ldg(&mf.torus_data[i000]);
                float4 b001 = __ldg(&mf.torus_data[i000 + 1]);
                float4 b010 = __ldg(&mf.torus_data[i010]);
                float4 b011 = __ldg(&mf.torus_data[i010 + 1]);
                float4 b100 = __ldg(&mf.torus_data[i100]);
                float4 b101 = __ldg(&mf.torus_data[i100 + 1]);
                float4 b110 = __ldg(&mf.torus_data[i110]);
                float4 b111 = __ldg(&mf.torus_data[i110 + 1]);

                float w000 = omxd * omyd * omzd;
                float w001 = omxd * omyd * zd;
                float w010 = omxd * yd   * omzd;
                float w011 = omxd * yd   * zd;
                float w100 = xd   * omyd * omzd;
                float w101 = xd   * omyd * zd;
                float w110 = xd   * yd   * omzd;
                float w111 = xd   * yd   * zd;

                float tbx = w000*b000.x + w001*b001.x + w010*b010.x + w011*b011.x
                          + w100*b100.x + w101*b101.x + w110*b110.x + w111*b111.x;
                float tby = w000*b000.y + w001*b001.y + w010*b010.y + w011*b011.y
                          + w100*b100.y + w101*b101.y + w110*b110.y + w111*b111.y;
                float tbz = w000*b000.z + w001*b001.z + w010*b010.z + w011*b011.z
                          + w100*b100.z + w101*b101.z + w110*b110.z + w111*b111.z;

                if (flip) {
                    tbx = -tbx;
                    tbz = -tbz;
                }
                // Rotate to sector [1..6]
                constexpr float R3_2 = 0.8660254037844386f;
                float rbx = tbx, rby = tby;
                if (sector == 2) {
                    rbx =  0.5f * tbx - R3_2 * tby;
                    rby =  R3_2 * tbx + 0.5f * tby;
                } else if (sector == 3) {
                    rbx = -0.5f * tbx - R3_2 * tby;
                    rby =  R3_2 * tbx - 0.5f * tby;
                } else if (sector == 4) {
                    rbx = -tbx;
                    rby = -tby;
                } else if (sector == 5) {
                    rbx = -0.5f * tbx + R3_2 * tby;
                    rby = -R3_2 * tbx - 0.5f * tby;
                } else if (sector == 6) {
                    rbx =  0.5f * tbx + R3_2 * tby;
                    rby = -R3_2 * tbx + 0.5f * tby;
                }
                bx += rbx * mf.t_scale;
                by += rby * mf.t_scale;
                bz += tbz * mf.t_scale;
            }
        }
    }

    bx_out = bx;
    by_out = by;
    bz_out = bz;
}

// Exact device evaluation matching Swim.Bfield(sector, xt, yt, zt) -> Tesla in tilted sector frame!
__device__ __forceinline__ void magfield_tilted_T(
    const MagFieldDev& mf, int sector, float xt, float yt, float zt,
    float& bxt, float& byt, float& bzt)
{
    constexpr float m11 = 0.906307787f;
    constexpr float m12 = 0.422618262f;
    constexpr float m21 = 0.453153894f;
    constexpr float m22 = 0.866025404f;
    constexpr float m23 = 0.211309131f;
    constexpr float m31 = 0.784885567f;
    constexpr float m32 = 0.5f;
    constexpr float m33 = 0.365998151f;

    float z = -m12 * xt + m11 * zt;
    float x = 0.f, y = 0.f;
    switch (sector) {
        case 1: x =  m11*xt + m12*zt;           y =  yt; break;
        case 2: x =  m21*xt - m22*yt + m23*zt;  y =  m31*xt + m32*yt + m33*zt; break;
        case 3: x = -m21*xt - m22*yt - m23*zt;  y =  m31*xt - m32*yt + m33*zt; break;
        case 4: x = -m11*xt - m12*zt;           y = -yt; break;
        case 5: x = -m21*xt + m22*yt - m23*zt;  y = -m31*xt - m32*yt - m33*zt; break;
        case 6: x =  m21*xt + m22*yt + m23*zt;  y = -m31*xt + m32*yt - m33*zt; break;
        default: break;
    }

    float bxl, byl, bzl;
    magfield_lab_kG(mf, x, y, z, bxl, byl, bzl);

    float rx = 0.f, ry = 0.f, rz = 0.f;
    switch (sector) {
        case 1:
            rx =  m11*bxl - m12*bzl;
            ry =  byl;
            rz =  m12*bxl + m11*bzl;
            break;
        case 2:
            rx =  m21*bxl + m31*byl - m12*bzl;
            ry = -m22*bxl + m32*byl;
            rz =  m23*bxl + m33*byl + m11*bzl;
            break;
        case 3:
            rx = -m21*bxl + m31*byl - m12*bzl;
            ry = -m22*bxl - m32*byl;
            rz = -m23*bxl + m33*byl + m11*bzl;
            break;
        case 4:
            rx = -m11*bxl - m12*bzl;
            ry = -byl;
            rz = -m12*bxl + m11*bzl;
            break;
        case 5:
            rx = -m21*bxl - m31*byl - m12*bzl;
            ry =  m22*bxl - m32*byl;
            rz = -m23*bxl - m33*byl + m11*bzl;
            break;
        case 6:
            rx =  m21*bxl - m31*byl - m12*bzl;
            ry =  m22*bxl + m32*byl;
            rz =  m23*bxl - m33*byl + m11*bzl;
            break;
        default: break;
    }
    // kG -> Tesla (/ 10)
    bxt = rx * 0.1f;
    byt = ry * 0.1f;
    bzt = rz * 0.1f;
}

} // namespace clas12gpu
