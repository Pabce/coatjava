#include "clas12_gpu_dc_kf.cuh"
#include <cmath>

namespace clas12gpu {

template<typename Real>
__device__ __forceinline__ void wire_h_H(
    Real x, Real y, Real x0, Real y0, Real ux, Real uy,
    Real& h_out, Real& H0, Real& H1)
{
    Real su = (uy >= (Real)0) ? (Real)1 : (Real)-1;
    H0 = -su * uy;
    H1 =  su * ux;
    h_out = H0 * (x - x0) + H1 * (y - y0);
}

template<typename Real>
__device__ __forceinline__ Real get_X0(const DCZBounds& zb, Real z) {
    constexpr Real tol = (Real)0.01;
    #pragma unroll
    for (int i = 1; i < 12; i += 2) {
        if (z >= (Real)zb.z[i] - tol && z <= (Real)zb.z[i + 1] + tol) {
            return (Real)14.0;
        }
    }
    return (Real)30400.0;
}

template<typename Real>
struct KFState { Real x, y, z, tx, ty, Q, B, dpath; };

template<typename Real>
struct SymCov5 {
    Real c[15];
    __device__ __forceinline__ void load_25(const double* m) {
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
};

template<typename Real>
struct RK4Deriv {
    Real x, dxdtx, dxdty, dxdq;
    Real y, dydtx, dydty, dydq;
    Real tx, dtxdtx, dtxdty, dtxdq;
    Real ty, dtydtx, dtydty, dtydq;
};

template<typename Real>
__device__ __forceinline__ void rk4_accum(RK4Deriv<Real>& acc, const RK4Deriv<Real>& k, Real w) {
    acc.x      += w * k.x;      acc.y      += w * k.y;
    acc.tx     += w * k.tx;     acc.ty     += w * k.ty;
    acc.dxdtx  += w * k.dxdtx;  acc.dxdty  += w * k.dxdty;  acc.dxdq  += w * k.dxdq;
    acc.dydtx  += w * k.dydtx;  acc.dydty  += w * k.dydty;  acc.dydq  += w * k.dydq;
    acc.dtxdtx += w * k.dtxdtx; acc.dtxdty += w * k.dtxdty; acc.dtxdq += w * k.dtxdq;
    acc.dtydtx += w * k.dtydtx; acc.dtydty += w * k.dtydty; acc.dtydq += w * k.dtydq;
}

template<typename Real>
__device__ __forceinline__ RK4Deriv<Real> rk4_eval(
    const MagFieldDev& mf, int sector, Real z0, Real h,
    Real sx0, Real sy0, Real stx0, Real sty0,
    const RK4Deriv<Real>& sp, Real qv,
    float& bx_last, float& by_last, float& bz_last)
{
    constexpr Real V_CONST = (Real)0.0029979245;
    float bx, by, bz;
    magfield_tilted_T(mf, sector,
                      (float)(sx0 + h * sp.x),
                      (float)(sy0 + h * sp.y),
                      (float)(z0 + h), bx, by, bz);
    bx_last = bx; by_last = by; bz_last = bz;
    Real Bx = (Real)bx, By = (Real)by, Bz = (Real)bz;

    RK4Deriv<Real> k;
    Real tx = stx0 + h * sp.tx;
    Real ty = sty0 + h * sp.ty;
    k.x = tx; k.y = ty;

    Real C2 = (Real)1 + tx * tx + ty * ty;
    Real C  = sqrt(C2);
    Real invC2 = (Real)1 / C2;
    Real Ax = C * (ty * (tx * Bx + Bz) - ((Real)1 + tx * tx) * By);
    Real Ay = C * (-tx * (ty * By + Bz) + ((Real)1 + ty * ty) * Bx);

    k.tx = qv * Ax;
    k.ty = qv * Ay;

    k.dxdtx = (Real)1 + h * sp.dtxdtx;
    k.dxdty =           h * sp.dtxdty;
    k.dxdq  =           h * sp.dtxdq;
    k.dydtx =           h * sp.dtydtx;
    k.dydty = (Real)1 + h * sp.dtydty;
    k.dydq  =           h * sp.dtydq;

    Real dAx_dtx = tx * Ax * invC2 + C * (ty * Bx - (Real)2 * tx * By);
    Real dAx_dty = ty * Ax * invC2 + C * (tx * Bx + Bz);
    Real dAy_dtx = tx * Ay * invC2 + C * (-ty * By - Bz);
    Real dAy_dty = ty * Ay * invC2 + C * (-tx * By + (Real)2 * ty * Bx);

    k.dtxdtx = qv * (dAx_dtx * k.dxdtx + dAx_dty * k.dydtx);
    k.dtxdty = qv * (dAx_dtx * k.dxdty + dAx_dty * k.dydty);
    k.dtxdq  = V_CONST * Ax + qv * (dAx_dtx * k.dxdq + dAx_dty * k.dydq);
    k.dtydtx = qv * (dAy_dtx * k.dxdtx + dAy_dty * k.dydtx);
    k.dtydty = qv * (dAy_dtx * k.dxdty + dAy_dty * k.dydty);
    k.dtydq  = V_CONST * Ay + qv * (dAy_dtx * k.dxdq + dAy_dty * k.dydq);
    return k;
}

template<typename Real>
__device__ __noinline__ void rk4_transport_step(
    const MagFieldDev& mf, int sector, Real h,
    KFState<Real>& st, SymCov5<Real>& cov)
{
    constexpr Real V_CONST = (Real)0.0029979245;
    Real qv = st.Q * V_CONST;
    Real sx0 = st.x, sy0 = st.y, stx0 = st.tx, sty0 = st.ty;
    RK4Deriv<Real> cur{};
    RK4Deriv<Real> acc{};

    float bx = 0.f, by = 0.f, bz = 0.f;
    cur = rk4_eval(mf, sector, st.z, (Real)0,       sx0, sy0, stx0, sty0, cur, qv, bx, by, bz);
    acc = cur;
    cur = rk4_eval(mf, sector, st.z, (Real)0.5 * h, sx0, sy0, stx0, sty0, cur, qv, bx, by, bz);
    rk4_accum(acc, cur, (Real)2);
    cur = rk4_eval(mf, sector, st.z, (Real)0.5 * h, sx0, sy0, stx0, sty0, cur, qv, bx, by, bz);
    rk4_accum(acc, cur, (Real)2);
    cur = rk4_eval(mf, sector, st.z, h,             sx0, sy0, stx0, sty0, cur, qv, bx, by, bz);
    rk4_accum(acc, cur, (Real)1);

    Real h6 = h * (Real)(1.0 / 6.0);
    Real nx  = sx0  + h6 * acc.x;
    Real ny  = sy0  + h6 * acc.y;
    Real ntx = stx0 + h6 * acc.tx;
    Real nty = sty0 + h6 * acc.ty;

    Real J02 = h6 * acc.dxdtx, J03 = h6 * acc.dxdty, J04 = h6 * acc.dxdq;
    Real J12 = h6 * acc.dydtx, J13 = h6 * acc.dydty, J14 = h6 * acc.dydq;
    Real J22 = (Real)1 + h6 * acc.dtxdtx, J23 = h6 * acc.dtxdty, J24 = h6 * acc.dtxdq;
    Real J32 = h6 * acc.dtydtx, J33 = (Real)1 + h6 * acc.dtydty, J34 = h6 * acc.dtydq;

    Real dx = sx0 - nx, dy = sy0 - ny;
    st.x = nx; st.y = ny; st.tx = ntx; st.ty = nty;
    st.z += h;
    st.B = sqrt((Real)bx * bx + (Real)by * by + (Real)bz * bz);
    st.dpath += sqrt(dx * dx + dy * dy + h * h);

    Real C00=cov.c[0], C01=cov.c[1], C02=cov.c[2], C03=cov.c[3], C04=cov.c[4];
    Real               C11=cov.c[5], C12=cov.c[6], C13=cov.c[7], C14=cov.c[8];
    Real                             C22=cov.c[9], C23=cov.c[10],C24=cov.c[11];
    Real                                           C33=cov.c[12],C34=cov.c[13];
    Real                                                         C44=cov.c[14];

    Real T00 = C00 + J02*C02 + J03*C03 + J04*C04;
    Real T01 = C01 + J02*C12 + J03*C13 + J04*C14;
    Real T02 = C02 + J02*C22 + J03*C23 + J04*C24;
    Real T03 = C03 + J02*C23 + J03*C33 + J04*C34;
    Real T04 = C04 + J02*C24 + J03*C34 + J04*C44;

    Real T11 = C11 + J12*C12 + J13*C13 + J14*C14;
    Real T12 = C12 + J12*C22 + J13*C23 + J14*C24;
    Real T13 = C13 + J12*C23 + J13*C33 + J14*C34;
    Real T14 = C14 + J12*C24 + J13*C34 + J14*C44;

    Real T22 = J22*C22 + J23*C23 + J24*C24;
    Real T23 = J22*C23 + J23*C33 + J24*C34;
    Real T24 = J22*C24 + J23*C34 + J24*C44;

    Real T32 = J32*C22 + J33*C23 + J34*C24;
    Real T33 = J32*C23 + J33*C33 + J34*C34;
    Real T34 = J32*C24 + J33*C34 + J34*C44;

    cov.c[0]  = T00 + T02*J02 + T03*J03 + T04*J04;
    cov.c[1]  = T01 + T02*J12 + T03*J13 + T04*J14;
    cov.c[2]  =       T02*J22 + T03*J23 + T04*J24;
    cov.c[3]  =       T02*J32 + T03*J33 + T04*J34;
    cov.c[4]  = T04;
    cov.c[5]  = T11 + T12*J12 + T13*J13 + T14*J14;
    cov.c[6]  =       T12*J22 + T13*J23 + T14*J24;
    cov.c[7]  =       T12*J32 + T13*J33 + T14*J34;
    cov.c[8]  = T14;
    cov.c[9]  =       T22*J22 + T23*J23 + T24*J24;
    cov.c[10] =       T22*J32 + T23*J33 + T24*J34;
    cov.c[11] = T24;
    cov.c[12] =       T32*J32 + T33*J33 + T34*J34;
    cov.c[13] = T34;
}

template<typename Real, int Mode>
__device__ __noinline__ void transport_z(
    const MagFieldDev& mf, const DCZBounds& zb, int sector,
    Real z_target, Real beta, KFState<Real>& st, SymCov5<Real>& cov)
{
    Real dz_tot = z_target - st.z;
    Real dir = (dz_tot > (Real)0) ? (Real)1 : ((dz_tot < (Real)0) ? (Real)-1 : (Real)0);
    if (dir == (Real)0) { st.dpath = (Real)0; return; }

    Real stepSize = (Real)1.0;
    if (Mode != 0 && fabs(dz_tot) <= (Real)2.5) stepSize = fabs(dz_tot);

    Real p = (Real)1 / fabs(st.Q);
    Real b_eff = (beta > (Real)1.0 || beta <= (Real)0.0) ? (Real)1.0 : beta;
    Real BatMeas = st.B;
    st.dpath = (Real)0;

    int guard = 0;
    while (dir * st.z < dir * z_target && guard++ < 512) {
        Real z_cur = st.z;
        Real X0_cur = get_X0(zb, z_cur);
        Real eff_step = stepSize;
        if (Mode != 0) {
            // CRITICAL: when z_cur is inside Argon (X0=14cm) and jumping into air gap (|dz|>2.5cm),
            // take exact 1.0 cm step so Argon MCS is NOT multiplied 10x across the air gap!
            // Once in Air (X0=30400cm), jump smoothly at 2.5..10 cm guided by |B|!
            if (X0_cur < (Real)100.0) {
                eff_step = (fabs(dz_tot) <= (Real)2.5) ? fabs(dz_tot) : (Real)1.0;
            } else {
                Real max_air = (Mode == 2) ? (Real)3.0 : (Real)10.0;
                Real min_air = (Mode == 2) ? (Real)1.5 : (Real)2.5;
                eff_step = fmin(max_air, fmax(min_air, (Real)1.5 / (st.B + (Real)0.15)));
            }
        }
        Real s = dir * eff_step;
        if (dir * (z_cur + s) > dir * z_target) {
            s = dir * fabs(z_target - z_cur);
        }
        Real pre_tx = st.tx, pre_ty = st.ty;
        rk4_transport_step(mf, sector, s, st, cov);

        Real abs_s = fabs(s);
        if (abs_s > (Real)0) {
            Real X0 = X0_cur;
            Real t_ov_X0 = abs_s / X0;
            Real sctRMS = ((Real)0.0136 / (b_eff * (Real)29.9792458 * p)) *
                          sqrt(t_ov_X0) * ((Real)1 + (Real)0.038 * log(t_ov_X0));
            Real sct2 = sctRMS * sctRMS;
            Real tx = pre_tx, ty = pre_ty;
            Real f1 = (Real)1 + tx * tx + ty * ty;
            cov.c[9]  += ((Real)1 + tx * tx) * f1 * sct2;
            cov.c[12] += ((Real)1 + ty * ty) * f1 * sct2;
            cov.c[10] += (tx * ty) * f1 * sct2;
        }
        if (Mode != 0) {
            Real max_air = (Mode == 2) ? (Real)3.0 : (Real)10.0;
            Real min_air = (Mode == 2) ? (Real)1.5 : (Real)2.5;
            stepSize = fmin(max_air, fmax(min_air, (Real)1.6 / (st.B + (Real)0.15)));
        } else {
            // Exact COATJAVA StateVecsDoca.java:227 adaptive step rule!
            if (fabs(st.B - BatMeas) < (Real)0.0001) stepSize *= (Real)2;
        }
        BatMeas = st.B;
    }
}

template<typename Real>
__device__ __forceinline__ Real det4x4_kf(
    Real a00, Real a01, Real a02, Real a03,
    Real a10, Real a11, Real a12, Real a13,
    Real a20, Real a21, Real a22, Real a23,
    Real a30, Real a31, Real a32, Real a33)
{
    Real s0 = a00 * a11 - a10 * a01;
    Real s1 = a00 * a12 - a10 * a02;
    Real s2 = a00 * a13 - a10 * a03;
    Real s3 = a01 * a12 - a11 * a02;
    Real s4 = a01 * a13 - a11 * a03;
    Real s5 = a02 * a13 - a12 * a03;
    Real c5 = a22 * a33 - a32 * a23;
    Real c4 = a21 * a33 - a31 * a23;
    Real c3 = a21 * a32 - a31 * a22;
    Real c2 = a20 * a33 - a30 * a23;
    Real c1 = a20 * a32 - a30 * a22;
    Real c0 = a20 * a31 - a30 * a21;
    return s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0;
}

// Exact COATJAVA Matrix5x5.inverse() for symmetric 5x5 covariance (returns false if |det| < 1e-30 or non-finite!)
template<typename Real>
__device__ __noinline__ bool inv_sym5x5_cofactor(const SymCov5<Real>& in, SymCov5<Real>& out)
{
    Real a[5][5];
    a[0][0]=in.c[0]; a[0][1]=in.c[1]; a[0][2]=in.c[2]; a[0][3]=in.c[3]; a[0][4]=in.c[4];
    a[1][0]=in.c[1]; a[1][1]=in.c[5]; a[1][2]=in.c[6]; a[1][3]=in.c[7]; a[1][4]=in.c[8];
    a[2][0]=in.c[2]; a[2][1]=in.c[6]; a[2][2]=in.c[9]; a[2][3]=in.c[10];a[2][4]=in.c[11];
    a[3][0]=in.c[3]; a[3][1]=in.c[7]; a[3][2]=in.c[10];a[3][3]=in.c[12];a[3][4]=in.c[13];
    a[4][0]=in.c[4]; a[4][1]=in.c[8]; a[4][2]=in.c[11];a[4][3]=in.c[13];a[4][4]=in.c[14];

    Real cof[15];
    int idx = 0;
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        int r0 = (i == 0) ? 1 : 0;
        int r1 = (i <= 1) ? 2 : 1;
        int r2 = (i <= 2) ? 3 : 2;
        int r3 = (i <= 3) ? 4 : 3;
        #pragma unroll
        for (int j = i; j < 5; ++j) {
            int c0 = (j == 0) ? 1 : 0;
            int c1 = (j <= 1) ? 2 : 1;
            int c2 = (j <= 2) ? 3 : 2;
            int c3 = (j <= 3) ? 4 : 3;
            Real d4 = det4x4_kf(
                a[r0][c0], a[r0][c1], a[r0][c2], a[r0][c3],
                a[r1][c0], a[r1][c1], a[r1][c2], a[r1][c3],
                a[r2][c0], a[r2][c1], a[r2][c2], a[r2][c3],
                a[r3][c0], a[r3][c1], a[r3][c2], a[r3][c3]);
            cof[idx++] = (((i + j) & 1) ? -d4 : d4);
        }
    }
    Real det = a[0][0]*cof[0] + a[0][1]*cof[1] + a[0][2]*cof[2] + a[0][3]*cof[3] + a[0][4]*cof[4];
    if (fabs(det) < (Real)1e-30) return false;
    Real inv_det = (Real)1 / det;
    #pragma unroll
    for (int k = 0; k < 15; ++k) out.c[k] = cof[k] * inv_det;
    return true;
}

template<typename Real, int Mode>
__device__ __noinline__ bool filter_single_hit(
    Real doca_meas, Real unc, Real x0, Real y0, Real ux, Real uy,
    bool has_double_hit, KFState<Real>& st, SymCov5<Real>& cov)
{
    constexpr Real KFScale = (Real)4.0;
    Real V = unc * KFScale;
    Real h, H0, H1;
    wire_h_H(st.x, st.y, x0, y0, ux, uy, h, H0, H1);

    Real K0, K1, K2, K3, K4;
    if constexpr (Mode == 0) {
        // Exact COATJAVA KFitterDoca.java:199-259 filterCovMat (Matrix5x5.inverse with |det|<1e-30 guard!)
        SymCov5<Real> cinv, cfilt;
        if (!inv_sym5x5_cofactor(cov, cinv)) return false;
        Real invV = (Real)1 / V;
        cinv.c[0] += H0 * H0 * invV;
        cinv.c[1] += H0 * H1 * invV;
        cinv.c[5] += H1 * H1 * invV;
        if (!inv_sym5x5_cofactor(cinv, cfilt)) return false;
        cov = cfilt;
        K0 = (H0 * cov.c[0] + H1 * cov.c[1]) * invV;
        K1 = (H0 * cov.c[1] + H1 * cov.c[5]) * invV;
        K2 = (H0 * cov.c[2] + H1 * cov.c[6]) * invV;
        K3 = (H0 * cov.c[3] + H1 * cov.c[7]) * invV;
        K4 = (H0 * cov.c[4] + H1 * cov.c[8]) * invV;
    } else {
        Real v0 = cov.c[0] * H0 + cov.c[1] * H1;
        Real v1 = cov.c[1] * H0 + cov.c[5] * H1;
        Real v2 = cov.c[2] * H0 + cov.c[6] * H1;
        Real v3 = cov.c[3] * H0 + cov.c[7] * H1;
        Real v4 = cov.c[4] * H0 + cov.c[8] * H1;

        Real S = V + H0 * v0 + H1 * v1;
        if (S <= (Real)1e-30 || isnan(S)) return false;
        Real invS = (Real)1 / S;

        cov.c[0]  -= invS * v0 * v0;
        cov.c[1]  -= invS * v0 * v1;
        cov.c[2]  -= invS * v0 * v2;
        cov.c[3]  -= invS * v0 * v3;
        cov.c[4]  -= invS * v0 * v4;
        cov.c[5]  -= invS * v1 * v1;
        cov.c[6]  -= invS * v1 * v2;
        cov.c[7]  -= invS * v1 * v3;
        cov.c[8]  -= invS * v1 * v4;
        cov.c[9]  -= invS * v2 * v2;
        cov.c[10] -= invS * v2 * v3;
        cov.c[11] -= invS * v2 * v4;
        cov.c[12] -= invS * v3 * v3;
        cov.c[13] -= invS * v3 * v4;
        cov.c[14] -= invS * v4 * v4;

        K0 = v0 * invS; K1 = v1 * invS; K2 = v2 * invS; K3 = v3 * invS; K4 = v4 * invS;
    }

    // Exact COATJAVA KFitterDoca.java:267-274 sign resolution for ALL modes (Mode 0, 1, 2):
    // Double hits & |doca|>=0.5 keep pre-solved L/R sign; single hits with |doca|<0.5 dynamically follow sign(h)!
    Real signMeas, signH;
    if (has_double_hit || fabs(doca_meas) >= (Real)0.5) {
        signMeas = (doca_meas > (Real)0) ? (Real)1 : ((doca_meas < (Real)0) ? (Real)-1 : (Real)0);
        signH    = (h > (Real)0) ? (Real)1 : ((h < (Real)0) ? (Real)-1 : (Real)0);
    } else {
        signH    = (h > (Real)0) ? (Real)1 : ((h < (Real)0) ? (Real)-1 : (Real)0);
        signMeas = signH;
    }
    Real innov = signMeas * fabs(doca_meas) - signH * fabs(h);

    st.x  += K0 * innov;
    st.y  += K1 * innov;
    st.tx += K2 * innov;
    st.ty += K3 * innov;
    st.Q  += K4 * innov;
    return true;
}

template<typename Real, int Mode>
__device__ __forceinline__ void filter_layer(const DCMeasLayer& m, KFState<Real>& st, SymCov5<Real>& cov, bool& failed) {
    if (isnan(st.x) || isnan(st.y) || isnan(st.tx) || isnan(st.ty) || isnan(st.Q) ||
        !isfinite(st.x) || !isfinite(st.y) || !isfinite(st.tx) || !isfinite(st.ty) ||
        fabs(st.tx) > (Real)1e4 || fabs(st.ty) > (Real)1e4) {
        failed = true; return;
    }
    bool has2 = (m.doca1 > -98.0f);
    KFState<Real> st_orig = st;
    if (!filter_single_hit<Real, Mode>((Real)m.doca0, (Real)m.unc0, (Real)m.x0_0, (Real)m.y0_0,
                           (Real)m.ux0, (Real)m.uy0, has2, st, cov)) return;
    if (has2) {
        if (!filter_single_hit<Real, Mode>((Real)m.doca1, (Real)m.unc1, (Real)m.x0_1, (Real)m.y0_1,
                          (Real)m.ux1, (Real)m.uy1, true, st, cov)) {
            st = st_orig; // Exact KFitterDoca.java:297: return before committing x_filt if hit-2 filterCovMat is null!
        }
    }
    if (isnan(st.x) || isnan(st.y) || isnan(st.tx) || isnan(st.ty) || isnan(st.Q) ||
        !isfinite(st.x) || !isfinite(st.y) || !isfinite(st.tx) || !isfinite(st.ty) ||
        fabs(st.tx) > (Real)1e4 || fabs(st.ty) > (Real)1e4) {
        failed = true;
    }
}

template<typename Real, int Mode>
__device__ __noinline__ Real calc_final_chisq(
    const MagFieldDev& mf, const DCZBounds& zb, const DCTrackInput& trk,
    KFState<Real>& st, SymCov5<Real>& cov,
    KFState<Real>& st_first_out, SymCov5<Real>& cov_first_out,
    Real& path_out, DCTrackOutput* out_traj)
{
    int nM = trk.n_meas;
    transport_z<Real, Mode>(mf, zb, trk.sector, (Real)trk.meas[0].z, (Real)trk.beta, st, cov);
    st_first_out = st;
    cov_first_out = cov;

    Real chi2 = (Real)0;
    Real path = st.dpath;
    for (int k = 0; k < nM; ++k) {
        if (k > 0) {
            transport_z<Real, Mode>(mf, zb, trk.sector, (Real)trk.meas[k].z, (Real)trk.beta, st, cov);
            path += st.dpath;
            // Exact stock StateVecsDoca.transport(0->1) side-effect: extra s=0 loop copies cov[1] back into cov[0]!
            if (k == 1) cov_first_out = cov;
        }
        const DCMeasLayer& m = trk.meas[k];
        Real h0, H0, H1;
        wire_h_H(st.x, st.y, (Real)m.x0_0, (Real)m.y0_0, (Real)m.ux0, (Real)m.uy0, h0, H0, H1);
        Real r0 = (Real)m.doca0 - h0;
        chi2 += (r0 * r0) / (Real)m.unc0;
        Real h1 = (Real)-99.0;
        if (m.doca1 > -98.0f) {
            wire_h_H(st.x, st.y, (Real)m.x0_1, (Real)m.y0_1, (Real)m.ux1, (Real)m.uy1, h1, H0, H1);
            Real r1 = (Real)m.doca1 - h1;
            chi2 += (r1 * r1) / (Real)m.unc1;
        }
        if (out_traj != nullptr) {
            out_traj->traj_x[k]    = (float)st.x;
            out_traj->traj_y[k]    = (float)st.y;
            out_traj->traj_tx[k]   = (float)st.tx;
            out_traj->traj_ty[k]   = (float)st.ty;
            out_traj->traj_B[k]    = (float)st.B;
            out_traj->traj_path[k] = (float)path;
            out_traj->traj_h0[k]   = (float)h0;
            out_traj->traj_h1[k]   = (float)h1;
        }
    }
    path_out = path;
    return chi2;
}

template<typename Real, int Mode>
__global__ void k_dc_kf(MagFieldDev mf, DCZBounds zb, int n_tracks,
                        const DCTrackInput* __restrict__ inputs,
                        DCTrackOutput* __restrict__ outputs)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_tracks) return;

    const DCTrackInput& trk = inputs[tid];
    int nM = trk.n_meas;
    if (nM < 2 || nM > DC_KF_MAX_MEAS) { outputs[tid].fit_failed = 1; return; }

    KFState<Real> st;
    st.x = trk.x; st.y = trk.y; st.z = trk.z;
    st.tx = trk.tx; st.ty = trk.ty; st.Q = trk.Q;
    st.dpath = (Real)0;
    float bx, by, bz;
    magfield_tilted_T(mf, trk.sector, (float)st.x, (float)st.y, (float)st.z, bx, by, bz);
    st.B = sqrt((Real)bx * bx + (Real)by * by + (Real)bz * bz);

    SymCov5<Real> cov;
    cov.load_25(trk.cov);

    Real beta = (Real)trk.beta;
    bool is_tbt = (trk.is_tbt != 0);
    int max_iter = trk.max_iter > 0 ? trk.max_iter : 30;
    if (Mode == 1) {
        int cap = is_tbt ? 16 : 8;
        if (max_iter > cap) max_iter = cap;
    } else if (Mode == 2) {
        int cap = is_tbt ? 30 : 20;
        if (max_iter > cap) max_iter = cap;
    }
    bool failed = false;

    KFState<Real> init_last_st{}, final_st{};
    SymCov5<Real> init_last_cov{}, final_cov{};
    bool has_final = false;
    Real init_chi2 = (Real)1e30;

    SymCov5<Real> init_prior_cov = cov;
    if (is_tbt) {
        for (int k = 0; k < nM - 1; ++k) {
            transport_z<Real, Mode>(mf, zb, trk.sector, (Real)trk.meas[k + 1].z, beta, st, cov);
        }
        KFState<Real> st0_init{};
        SymCov5<Real> cov0_init{};
        Real dummy_p = (Real)0;
        init_chi2 = calc_final_chisq<Real, Mode>(mf, zb, trk, st, cov,
                                                  st0_init, cov0_init, dummy_p, nullptr);
        init_last_st = st; init_last_cov = cov;
        final_st = st; final_cov = cov;
        st = st0_init;
        cov = cov0_init;
        has_final = true;
        if (isnan(init_chi2)) { outputs[tid].fit_failed = 1; return; }
    }

    int iters_done = 0;
    for (int iter = 1; iter <= max_iter; ++iter) {
        iters_done = iter;
        if (iter > 1) {
            if (Mode == 1) {
                for (int k = nM - 1; k > 0; --k) {
                    transport_z<Real, Mode>(mf, zb, trk.sector, (Real)trk.meas[k - 1].z, beta, st, cov);
                    filter_layer<Real, Mode>(trk.meas[k - 1], st, cov, failed);
                }
            } else {
                for (int k = nM - 1; k > 0; --k) {
                    if (k >= 2) {
                        transport_z<Real, Mode>(mf, zb, trk.sector, (Real)trk.meas[k - 2].z, beta, st, cov);
                        filter_layer<Real, Mode>(trk.meas[k - 2], st, cov, failed);
                        transport_z<Real, Mode>(mf, zb, trk.sector, (Real)trk.meas[k - 1].z, beta, st, cov);
                        filter_layer<Real, Mode>(trk.meas[k - 1], st, cov, failed);
                    } else {
                        transport_z<Real, Mode>(mf, zb, trk.sector, (Real)trk.meas[0].z, beta, st, cov);
                        filter_layer<Real, Mode>(trk.meas[0], st, cov, failed);
                    }
                }
            }
        }
        // Exact COATJAVA KFitterDoca: iter==1 filters k=1..nM-1 starting from transported cov0_init!
        for (int k = 0; k < nM - 1; ++k) {
            transport_z<Real, Mode>(mf, zb, trk.sector, (Real)trk.meas[k + 1].z, beta, st, cov);
            filter_layer<Real, Mode>(trk.meas[k + 1], st, cov, failed);
        }

        if (iter > 1) {
            if (failed) break;
            bool converged = false;
            if (has_final) {
                if (!is_tbt) {
                    converged = (fabs(st.Q  - final_st.Q)  < (Real)3.3e-3 &&
                                 fabs(st.x  - final_st.x)  < (Real)7.3e-2 &&
                                 fabs(st.y  - final_st.y)  < (Real)4.3e-1 &&
                                 fabs(st.tx - final_st.tx) < (Real)9.2e-4 &&
                                 fabs(st.ty - final_st.ty) < (Real)2.1e-3);
                } else {
                    converged = (fabs(st.Q  - final_st.Q)  < (Real)5.5e-5 &&
                                 fabs(st.x  - final_st.x)  < (Real)5.0e-4 &&
                                 fabs(st.y  - final_st.y)  < (Real)2.1e-3 &&
                                 fabs(st.tx - final_st.tx) < (Real)8.8e-6 &&
                                 fabs(st.ty - final_st.ty) < (Real)1.4e-5);
                }
            }
            final_st = st; final_cov = cov; has_final = true;
            if (converged) break;
        }
    }
    if (!has_final || max_iter == 1) { final_st = st; final_cov = cov; }

    DCTrackOutput& out = outputs[tid];
    KFState<Real> st0{}; SymCov5<Real> cov0{}; Real path = (Real)0;
    st = final_st; cov = final_cov;
    Real chi2 = calc_final_chisq<Real, Mode>(mf, zb, trk, st, cov, st0, cov0, path, &out);
    if (isnan(chi2) || !isfinite(chi2)) failed = true;
    if (is_tbt && !failed && chi2 > init_chi2) {
        final_st = init_last_st; final_cov = init_last_cov;
        st = final_st; cov = final_cov;
        chi2 = calc_final_chisq<Real, Mode>(mf, zb, trk, st, cov, st0, cov0, path, &out);
        if (isnan(chi2) || !isfinite(chi2)) failed = true;
    }

    out.x0 = (double)st0.x; out.y0 = (double)st0.y; out.z0 = (double)st0.z;
    out.tx0 = (double)st0.tx; out.ty0 = (double)st0.ty; out.Q0 = (double)st0.Q;
    out.B0 = (double)st0.B; out.dpath0 = (double)st0.dpath;
    out.xf = (double)final_st.x; out.yf = (double)final_st.y; out.zf = (double)final_st.z;
    out.txf = (double)final_st.tx; out.tyf = (double)final_st.ty; out.Qf = (double)final_st.Q;
    out.Bf = (double)final_st.B; out.dpathf = (double)final_st.dpath;
    cov0.store_25(out.cov0);
    final_cov.store_25(out.covf);
    out.chi2 = (double)chi2;
    out.path_dc = (double)path;
    int total_hits = 0;
    for (int k = 0; k < nM; ++k) total_hits += (trk.meas[k].doca1 > -98.0f ? 2 : 1);
    out.ndf = total_hits - 5;
    out.iters = iters_done;
    out.fit_failed = failed ? 1 : 0;
}

void launch_dc_kf_fp64(const MagFieldDev& mf, const DCZBounds& zb,
                       int n_tracks, const DCTrackInput* d_in, DCTrackOutput* d_out,
                       int mode_flag, cudaStream_t stream)
{
    if (n_tracks <= 0) return;
    if (mode_flag == 2)
        k_dc_kf<double, 2><<<(n_tracks + 63) / 64, 64, 0, stream>>>(mf, zb, n_tracks, d_in, d_out);
    else if (mode_flag == 1)
        k_dc_kf<double, 1><<<(n_tracks + 63) / 64, 64, 0, stream>>>(mf, zb, n_tracks, d_in, d_out);
    else
        k_dc_kf<double, 0><<<(n_tracks + 63) / 64, 64, 0, stream>>>(mf, zb, n_tracks, d_in, d_out);
}

void launch_dc_kf_fp32(const MagFieldDev& mf, const DCZBounds& zb,
                       int n_tracks, const DCTrackInput* d_in, DCTrackOutput* d_out,
                       int mode_flag, cudaStream_t stream)
{
    if (n_tracks <= 0) return;
    if (mode_flag == 2)
        k_dc_kf<float, 2><<<(n_tracks + 63) / 64, 64, 0, stream>>>(mf, zb, n_tracks, d_in, d_out);
    else if (mode_flag == 1)
        k_dc_kf<float, 1><<<(n_tracks + 63) / 64, 64, 0, stream>>>(mf, zb, n_tracks, d_in, d_out);
    else
        k_dc_kf<float, 0><<<(n_tracks + 63) / 64, 64, 0, stream>>>(mf, zb, n_tracks, d_in, d_out);
}

} // namespace clas12gpu
