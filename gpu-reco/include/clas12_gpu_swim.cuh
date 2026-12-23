#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include "clas12_gpu_magfield.cuh"

namespace clas12gpu {

struct SwimState {
    float x, y, z;
    float ux, uy, uz; // unit direction
    float p;          // momentum magnitude [GeV/c]
    float q;          // charge (+1, -1, 0)
    float path;       // accumulated path length [cm]
};

struct PlaneSurf {
    float px, py, pz; // point on plane [cm]
    float nx, ny, nz; // unit normal
};

__device__ __forceinline__ void swim_rk4_step_lab(
    const MagFieldDev& mf, float h, SwimState& st)
{
    constexpr float K_KG = 2.99792458e-4f;
    float alpha = (st.p > 1e-6f) ? (st.q * K_KG / st.p) : 0.0f;

    auto deriv = [&](float x, float y, float z, float ux, float uy, float uz,
                     float& dux, float& duy, float& duz) {
        if (alpha == 0.0f) { dux = duy = duz = 0.0f; return; }
        float bx, by, bz;
        magfield_lab_kG(mf, x, y, z, bx, by, bz);
        dux = alpha * (uy * bz - uz * by);
        duy = alpha * (uz * bx - ux * bz);
        duz = alpha * (ux * by - uy * bx);
    };

    float x0 = st.x, y0 = st.y, z0 = st.z;
    float u0x = st.ux, u0y = st.uy, u0z = st.uz;

    float k1ux, k1uy, k1uz;
    deriv(x0, y0, z0, u0x, u0y, u0z, k1ux, k1uy, k1uz);

    float hh = 0.5f * h;
    float u1x = u0x + hh * k1ux, u1y = u0y + hh * k1uy, u1z = u0z + hh * k1uz;
    float k2ux, k2uy, k2uz;
    deriv(x0 + hh*u0x, y0 + hh*u0y, z0 + hh*u0z, u1x, u1y, u1z, k2ux, k2uy, k2uz);

    float u2x = u0x + hh * k2ux, u2y = u0y + hh * k2uy, u2z = u0z + hh * k2uz;
    float k3ux, k3uy, k3uz;
    deriv(x0 + hh*u1x, y0 + hh*u1y, z0 + hh*u1z, u2x, u2y, u2z, k3ux, k3uy, k3uz);

    float u3x = u0x + h * k3ux, u3y = u0y + h * k3uy, u3z = u0z + h * k3uz;
    float k4ux, k4uy, k4uz;
    deriv(x0 + h*u2x, y0 + h*u2y, z0 + h*u2z, u3x, u3y, u3z, k4ux, k4uy, k4uz);

    float h6 = h * (1.0f / 6.0f);
    st.x += h6 * (u0x + 2.0f*u1x + 2.0f*u2x + u3x);
    st.y += h6 * (u0y + 2.0f*u1y + 2.0f*u2y + u3y);
    st.z += h6 * (u0z + 2.0f*u1z + 2.0f*u2z + u3z);

    float nx = u0x + h6 * (k1ux + 2.0f*k2ux + 2.0f*k3ux + k4ux);
    float ny = u0y + h6 * (k1uy + 2.0f*k2uy + 2.0f*k3uy + k4uy);
    float nz = u0z + h6 * (k1uz + 2.0f*k2uz + 2.0f*k3uz + k4uz);
    float invn = rsqrtf(nx*nx + ny*ny + nz*nz);
    st.ux = nx * invn;
    st.uy = ny * invn;
    st.uz = nz * invn;
    st.path += fabsf(h);
}

__device__ __forceinline__ bool swim_to_plane_lab(
    const MagFieldDev& mf, SwimState& st, const PlaneSurf& pl,
    float max_path = 800.0f, float step_max = 4.0f, float acc = 5e-4f)
{
    auto signed_dist = [&](const SwimState& s) -> float {
        return (s.x - pl.px)*pl.nx + (s.y - pl.py)*pl.ny + (s.z - pl.pz)*pl.nz;
    };
    float d0 = signed_dist(st);
    if (fabsf(d0) <= acc) return true;
    float un = st.ux*pl.nx + st.uy*pl.ny + st.uz*pl.nz;
    float sgn = (d0 * un < 0.0f) ? 1.0f : -1.0f;
    float traveled = 0.0f;

    for (int it = 0; it < 400 && traveled < max_path; ++it) {
        un = st.ux*pl.nx + st.uy*pl.ny + st.uz*pl.nz;
        float dist_est = fabsf(d0) / fmaxf(fabsf(un), 0.1f);
        float step = fminf(step_max, fmaxf(dist_est, 0.25f));
        SwimState prev = st;
        swim_rk4_step_lab(mf, sgn * step, st);
        traveled += step;
        float d1 = signed_dist(st);
        if (fabsf(d1) <= acc) return true;
        if ((d0 > 0.0f) != (d1 > 0.0f)) {
            float lo = 0.0f, hi = step, dlo = d0, dhi = d1;
            for (int r = 0; r < 8; ++r) {
                float frac = fminf(fmaxf(fabsf(dlo) / fmaxf(fabsf(dlo) + fabsf(dhi), 1e-12f), 0.1f), 0.9f);
                float mid = lo + frac * (hi - lo);
                SwimState sm = prev;
                swim_rk4_step_lab(mf, sgn * mid, sm);
                float dm = signed_dist(sm);
                if (fabsf(dm) <= acc) { st = sm; return true; }
                if ((dlo > 0.0f) != (dm > 0.0f)) { hi = mid; dhi = dm; }
                else                             { lo = mid; dlo = dm; }
                st = sm;
            }
            return true;
        }
        d0 = d1;
    }
    return false;
}

__device__ __forceinline__ bool swim_to_rho_lab(
    const MagFieldDev& mf, SwimState& st, float R_target,
    float max_path = 250.0f, float step_max = 1.5f, float acc = 5e-4f)
{
    auto drho = [&](const SwimState& s) -> float {
        return sqrtf(s.x*s.x + s.y*s.y) - R_target;
    };
    float d0 = drho(st);
    if (fabsf(d0) <= acc) return true;
    float sgn = (d0 < 0.0f) ? 1.0f : -1.0f;
    float traveled = 0.0f;

    for (int it = 0; it < 300 && traveled < max_path; ++it) {
        float step = fminf(step_max, fmaxf(fabsf(d0), 0.1f));
        SwimState prev = st;
        swim_rk4_step_lab(mf, sgn * step, st);
        traveled += step;
        float d1 = drho(st);
        if (fabsf(d1) <= acc) return true;
        if ((d0 > 0.0f) != (d1 > 0.0f)) {
            float lo = 0.0f, hi = step, dlo = d0, dhi = d1;
            for (int r = 0; r < 8; ++r) {
                float frac = fminf(fmaxf(fabsf(dlo) / fmaxf(fabsf(dlo) + fabsf(dhi), 1e-12f), 0.1f), 0.9f);
                float mid = lo + frac * (hi - lo);
                SwimState sm = prev;
                swim_rk4_step_lab(mf, sgn * mid, sm);
                float dm = drho(sm);
                if (fabsf(dm) <= acc) { st = sm; return true; }
                if ((dlo > 0.0f) != (dm > 0.0f)) { hi = mid; dhi = dm; }
                else                             { lo = mid; dlo = dm; }
                st = sm;
            }
            return true;
        }
        d0 = d1;
    }
    return false;
}

__device__ __forceinline__ bool swim_to_beamline_lab(
    const MagFieldDev& mf, SwimState& st, float xB, float yB,
    float max_path = 600.0f, float step_max = 3.0f, float acc = 5e-4f)
{
    auto fdot = [&](const SwimState& s) -> float {
        return (s.x - xB)*s.ux + (s.y - yB)*s.uy;
    };
    float f0 = fdot(st);
    if (fabsf(f0) <= acc) return true;
    float sgn = (f0 > 0.0f) ? -1.0f : 1.0f;
    float traveled = 0.0f;

    for (int it = 0; it < 400 && traveled < max_path; ++it) {
        float ut2 = st.ux*st.ux + st.uy*st.uy;
        float dist_est = fabsf(f0) / fmaxf(ut2, 0.02f);
        float step = fminf(step_max, fmaxf(dist_est * 0.8f, 0.25f));
        SwimState prev = st;
        swim_rk4_step_lab(mf, sgn * step, st);
        traveled += step;
        float f1 = fdot(st);
        if (fabsf(f1) <= acc) return true;
        if ((f0 > 0.0f) != (f1 > 0.0f)) {
            float lo = 0.0f, hi = step, flo = f0, fhi = f1;
            for (int r = 0; r < 8; ++r) {
                float frac = fminf(fmaxf(fabsf(flo) / fmaxf(fabsf(flo) + fabsf(fhi), 1e-12f), 0.1f), 0.9f);
                float mid = lo + frac * (hi - lo);
                SwimState sm = prev;
                swim_rk4_step_lab(mf, sgn * mid, sm);
                float fm = fdot(sm);
                if (fabsf(fm) <= acc) { st = sm; return true; }
                if ((flo > 0.0f) != (fm > 0.0f)) { hi = mid; fhi = fm; }
                else                             { lo = mid; flo = fm; }
                st = sm;
            }
            return true;
        }
        f0 = f1;
    }
    return false;
}

void launch_swim_to_beamline(const MagFieldDev& mf, int N, SwimState* d_states, float xB, float yB, cudaStream_t stream = 0);
void launch_swim_to_planes(const MagFieldDev& mf, int N, SwimState* d_states, const PlaneSurf* d_planes, int8_t* d_ok, cudaStream_t stream = 0);
void launch_swim_to_rho(const MagFieldDev& mf, int N, SwimState* d_states, const float* d_radii, int8_t* d_ok, cudaStream_t stream = 0);

} // namespace clas12gpu
