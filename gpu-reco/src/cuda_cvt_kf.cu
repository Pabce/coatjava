#include "clas12_gpu_cvt_kf.cuh"
#include <cmath>

namespace clas12gpu {

struct CVTHelixState {
    float x0, y0, z0; // pivot (mm)
    float d_rho, phi0, kappa, dz, tanL, phi, alpha;
    float x, y, z, px, py, pz, path;
};

struct SymCov5F {
    float c[15];
    __device__ __forceinline__ void load_25(const float* m) {
        c[0]=m[0]; c[1]=m[1]; c[2]=m[2]; c[3]=m[3]; c[4]=m[4];
        c[5]=m[6]; c[6]=m[7]; c[7]=m[8]; c[8]=m[9];
        c[9]=m[12]; c[10]=m[13]; c[11]=m[14];
        c[12]=m[18]; c[13]=m[19]; c[14]=m[24];
    }
    __device__ __forceinline__ void store_25(double* m) const {
        m[0]=c[0]; m[1]=c[1]; m[2]=c[2]; m[3]=c[3]; m[4]=c[4];
        m[5]=c[1]; m[6]=c[5]; m[7]=c[6]; m[8]=c[7]; m[9]=c[8];
        m[10]=c[2]; m[11]=c[6]; m[12]=c[9]; m[13]=c[10]; m[14]=c[11];
        m[15]=c[3]; m[16]=c[7]; m[17]=c[10]; m[18]=c[12]; m[19]=c[13];
        m[20]=c[4]; m[21]=c[8]; m[22]=c[11]; m[23]=c[13]; m[24]=c[14];
    }
    __device__ __forceinline__ float get(int r, int col) const {
        if (r > col) { int t = r; r = col; col = t; }
        constexpr int off[5] = {0, 4, 7, 9, 10};
        return c[off[r] + col];
    }
};

__device__ __forceinline__ void update_from_helix(CVTHelixState& s) {
    float c0 = cosf(s.phi0), s0 = sinf(s.phi0);
    float cp = cosf(s.phi0 + s.phi), sp = sinf(s.phi0 + s.phi);
    float ak = s.alpha / s.kappa;
    s.x = s.x0 + s.d_rho * c0 + ak * (c0 - cp);
    s.y = s.y0 + s.d_rho * s0 + ak * (s0 - sp);
    s.z = s.z0 + s.dz - ak * s.tanL * s.phi;
    float invK = 1.0f / fabsf(s.kappa);
    s.px = -sp * invK;
    s.py =  cp * invK;
    s.pz =  s.tanL * invK;
}

__device__ __forceinline__ void update_helix_from_xp(CVTHelixState& s) {
    float pt = sqrtf(s.px * s.px + s.py * s.py);
    float sgnK = (s.kappa >= 0.0f) ? 1.0f : -1.0f;
    float kappa = sgnK / fmaxf(pt, 1e-6f);
    float tanL = fabsf(kappa) * s.pz;
    float phit = atan2f(-s.px, s.py);
    float xcen = s.x + sgnK * s.alpha * s.py;
    float ycen = s.y - sgnK * s.alpha * s.px;
    float phi0 = (sgnK >= 0.0f) ? atan2f(ycen - s.y0, xcen - s.x0)
                                : atan2f(-(ycen - s.y0), -(xcen - s.x0));
    float phi = phit - phi0;
    if (phi >  3.14159265f) phi -= 6.28318530f;
    if (phi < -3.14159265f) phi += 6.28318530f;
    float drho = (xcen - s.x0) * cosf(phi0) + (ycen - s.y0) * sinf(phi0) - s.alpha / kappa;
    float dz = s.z - s.z0 + (s.alpha / kappa) * tanL * phi;
    s.d_rho = drho; s.phi0 = phi0; s.kappa = kappa; s.dz = dz; s.tanL = tanL; s.phi = phi;
}

// Evaluate residual h(state, surf)
__device__ __forceinline__ float eval_cvt_h(const CVTHelixState& s, const CVTMeasSurf& sf) {
    if (sf.type == CVT_SURF_BEAMSPOT) {
        return s.d_rho;
    } else if (sf.type == CVT_SURF_BST_PLANE) {
        // Signed perp distance from (x,y,z) to 3D strip line (sx,sy,sz) + t*(ux,uy,uz) in plane with normal (nx,ny,nz)
        float dx = s.x - sf.sx, dy = s.y - sf.sy, dz = s.z - sf.sz;
        // Binormal in module plane = n x u
        float bx = sf.ny * sf.uz - sf.nz * sf.uy;
        float by = sf.nz * sf.ux - sf.nx * sf.uz;
        float bz = sf.nx * sf.uy - sf.ny * sf.ux;
        return dx * bx + dy * by + dz * bz;
    } else if (sf.type == CVT_SURF_BMT_CYL_Z) {
        return s.z;
    } else {
        // CVT_SURF_BMT_CYL_PHI
        float phi = atan2f(s.y, s.x);
        float dphi = phi - sf.meas;
        if (dphi >  3.14159265f) dphi -= 6.28318530f;
        if (dphi < -3.14159265f) dphi += 6.28318530f;
        return sf.meas + dphi;
    }
}

// Transport state to surface k via exact Solenoid RK4 swimmer (cm <-> mm = 0.1) + analytical Jacobian F!
__device__ bool transport_cvt_surface(
    const MagFieldDev& mf, CVTHelixState& st, SymCov5F& cov,
    const CVTMeasSurf& sf, float xb, float yb, float zref, float mass)
{
    CVTHelixState ist = st;
    if (sf.type == CVT_SURF_BEAMSPOT) {
        st.x0 = xb; st.y0 = yb; st.z0 = zref;
        update_helix_from_xp(st);
        st.phi = 0.0f;
        update_from_helix(st);
    } else {
        float pmag = sqrtf(st.px*st.px + st.py*st.py + st.pz*st.pz);
        if (pmag < 1e-4f) return false;
        // Charge in Solenoid: turning sign * polarity (-1)
        float q = (st.kappa >= 0.0f) ? -1.0f : 1.0f;
        SwimState sw;
        sw.x = st.x * 0.1f; sw.y = st.y * 0.1f; sw.z = st.z * 0.1f;
        sw.ux = st.px / pmag; sw.uy = st.py / pmag; sw.uz = st.pz / pmag;
        sw.p = pmag; sw.q = q; sw.path = 0.0f;

        bool ok = false;
        if (sf.type == CVT_SURF_BST_PLANE) {
            PlaneSurf pl{sf.px * 0.1f, sf.py * 0.1f, sf.pz * 0.1f, sf.nx, sf.ny, sf.nz};
            ok = swim_to_plane_lab(mf, sw, pl, 150.0f, 1.0f, 1e-3f);
        } else {
            ok = swim_to_rho_lab(mf, sw, sf.px * 0.1f, 150.0f, 1.0f, 1e-3f);
        }
        if (!ok) return false;
        st.x = sw.x * 10.0f; st.y = sw.y * 10.0f; st.z = sw.z * 10.0f;
        st.px = sw.ux * pmag; st.py = sw.uy * pmag; st.pz = sw.uz * pmag;
        st.path = sw.path * 10.0f;
        float bx, by, bz;
        magfield_lab_kG(mf, sw.x, sw.y, sw.z, bx, by, bz);
        float B_T = fmaxf(fabsf(bz * 0.1f), 0.1f);
        st.alpha = 1.0f / (0.000299792458f * B_T);
        st.x0 = st.x; st.y0 = st.y; st.z0 = st.z;
        update_helix_from_xp(st);
    }

    // Analytical 5x5 Jacobian F (exact helical/StateVecs.java lines 162-196!)
    float dphi = st.phi0 - ist.phi0;
    if (dphi >  3.14159265f) dphi -= 6.28318530f;
    if (dphi < -3.14159265f) dphi += 6.28318530f;
    float sdp = sinf(dphi), cdp = cosf(dphi);
    float ak = ist.alpha / ist.kappa;
    float denom = st.d_rho + ak;
    if (fabsf(denom) < 1e-6f) return false;
    float invD = 1.0f / denom;
    float num0 = ist.d_rho + ak;
    float kRat = st.kappa / ist.kappa;
    float ak2  = ist.alpha / (ist.kappa * ist.kappa);

    float F[5][5] = {};
    F[0][0] = cdp;
    F[0][1] = num0 * sdp;
    F[0][2] = kRat * ak2 * (1.0f - cdp);
    F[1][0] = -invD * sdp;
    F[1][1] = (num0 * invD) * cdp;
    F[1][2] = kRat * ak2 * invD * sdp;
    F[2][2] = kRat;
    F[3][0] = (ak * invD) * ist.tanL * sdp;
    F[3][1] = ak * ist.tanL * (1.0f - cdp * num0 * invD);
    F[3][2] = kRat * ak2 * ist.tanL * (dphi - sdp * ak * invD);
    F[3][3] = 1.0f;
    F[3][4] = -ak * dphi;
    F[4][4] = 1.0f;

    // C_new = F * C * F^T
    float T[5][5];
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        #pragma unroll
        for (int j = 0; j < 5; ++j) {
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < 5; ++k) sum += F[i][k] * cov.get(k, j);
            T[i][j] = sum;
        }
    }
    int idx = 0;
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        #pragma unroll
        for (int j = i; j < 5; ++j) {
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < 5; ++k) sum += T[i][k] * F[j][k];
            cov.c[idx++] = sum;
        }
    }

    // Multiple Coulomb scattering process noise Q
    if (sf.t_ov_x0 > 0.0f && mass >= 0.0f) {
        float p2 = st.px*st.px + st.py*st.py + st.pz*st.pz;
        float p = sqrtf(fmaxf(p2, 1e-6f));
        float beta = p / sqrtf(p2 + mass * mass);
        float th0 = (0.0136f / (beta * p)) * sqrtf(sf.t_ov_x0) * (1.0f + 0.038f * logf(sf.t_ov_x0));
        float q2 = th0 * th0;
        float c2l = 1.0f + st.tanL * st.tanL;
        cov.c[5]  += q2 * c2l;                    // phi0, phi0
        cov.c[9]  += q2 * st.kappa * st.kappa * st.tanL * st.tanL; // kappa, kappa
        cov.c[14] += q2 * c2l * c2l;              // tanL, tanL
    }
    return true;
}

// Sherman-Morrison rank-1 Kalman update for CVT 5-state!
__device__ bool filter_cvt_surface(
    CVTHelixState& st, SymCov5F& cov, const CVTMeasSurf& sf, float& chi2_acc)
{
    if (sf.passive) return true;
    float V = sf.err * sf.err;
    if (V <= 1e-12f) return true;

    // Central finite difference H = dh/da (5 components)
    float H[5];
    const float eps[5] = {1e-2f, 1e-4f, 1e-4f, 1e-2f, 1e-4f};
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        CVTHelixState sp = st, sm = st;
        float d = eps[i];
        if (i == 0) { sp.d_rho += d; sm.d_rho -= d; }
        else if (i == 1) { sp.phi0 += d; sm.phi0 -= d; }
        else if (i == 2) { sp.kappa += d; sm.kappa -= d; }
        else if (i == 3) { sp.dz += d; sm.dz -= d; }
        else             { sp.tanL += d; sm.tanL -= d; }
        update_from_helix(sp); update_from_helix(sm);
        H[i] = (eval_cvt_h(sp, sf) - eval_cvt_h(sm, sf)) / (2.0f * d);
    }

    // v = C * H^T
    float v[5];
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        v[i] = cov.get(i,0)*H[0] + cov.get(i,1)*H[1] + cov.get(i,2)*H[2] + cov.get(i,3)*H[3] + cov.get(i,4)*H[4];
    }
    float S = V + H[0]*v[0] + H[1]*v[1] + H[2]*v[2] + H[3]*v[3] + H[4]*v[4];
    if (S <= 1e-30f || isnan(S)) return false;
    float invS = 1.0f / S;

    int idx = 0;
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        #pragma unroll
        for (int j = i; j < 5; ++j) {
            cov.c[idx++] -= invS * v[i] * v[j];
        }
    }

    float h = eval_cvt_h(st, sf);
    float resid = sf.meas - h;
    float gain = resid * invS;
    st.d_rho += v[0] * gain;
    st.phi0  += v[1] * gain;
    st.kappa += v[2] * gain;
    st.dz    += v[3] * gain;
    st.tanL  += v[4] * gain;
    update_from_helix(st);
    chi2_acc += (resid * resid) / V;
    return true;
}

__global__ void k_cvt_kf(MagFieldDev mf, int n_tracks,
                         const CVTTrackInput* __restrict__ inputs,
                         CVTTrackOutput* __restrict__ outputs)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_tracks) return;

    const CVTTrackInput& in = inputs[tid];
    int nM = in.n_meas;
    if (nM < 3 || nM > CVT_KF_MAX_MEAS) { outputs[tid].fit_failed = 1; return; }

    CVTHelixState st{};
    st.x0 = in.xb; st.y0 = in.yb; st.z0 = in.zref;
    st.d_rho = in.d_rho; st.phi0 = in.phi0; st.kappa = in.kappa;
    st.dz = in.dz; st.tanL = in.tanL; st.phi = 0.0f; st.alpha = in.alpha;
    update_from_helix(st);

    SymCov5F cov{};
    cov.load_25(in.cov);

    int max_iter = in.max_iter > 0 ? in.max_iter : 5;
    bool ok = true;
    float chi2 = 0.0f;

    for (int iter = 0; iter < max_iter && ok; ++iter) {
        chi2 = 0.0f;
        // Forward sweep 0 -> nM-1
        for (int k = 0; k < nM; ++k) {
            if (k > 0) {
                ok = transport_cvt_surface(mf, st, cov, in.surf[k], in.xb, in.yb, in.zref, in.mass);
                if (!ok) break;
            }
            ok = filter_cvt_surface(st, cov, in.surf[k], chi2);
            if (!ok) break;
        }
        if (!ok) break;
        // Backward sweep nM-1 -> 0
        chi2 = 0.0f;
        for (int k = nM - 2; k >= 0; --k) {
            ok = transport_cvt_surface(mf, st, cov, in.surf[k], in.xb, in.yb, in.zref, in.mass);
            if (!ok) break;
            ok = filter_cvt_surface(st, cov, in.surf[k], chi2);
            if (!ok) break;
        }
    }

    CVTTrackOutput out{};
    out.d_rho = st.d_rho; out.phi0 = st.phi0; out.kappa = st.kappa;
    out.dz = st.dz; out.tanL = st.tanL; out.alpha = st.alpha;
    out.x = st.x; out.y = st.y; out.z = st.z;
    out.px = st.px; out.py = st.py; out.pz = st.pz;
    cov.store_25(out.cov);
    out.chi2 = chi2;
    int active = 0;
    for (int k = 0; k < nM; ++k) if (!in.surf[k].passive) active++;
    out.ndf = active - 5;
    out.fit_failed = (!ok || isnan(chi2)) ? 1 : 0;
    outputs[tid] = out;
}

void launch_cvt_kf_fp32(const MagFieldDev& mf, int n_tracks,
                        const CVTTrackInput* d_in, CVTTrackOutput* d_out, cudaStream_t stream)
{
    if (n_tracks <= 0) return;
    k_cvt_kf<<<(n_tracks + 127) / 128, 128, 0, stream>>>(mf, n_tracks, d_in, d_out);
}

} // namespace clas12gpu
