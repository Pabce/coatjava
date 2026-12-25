#include "clas12_gpu_cvt_kf.cuh"
#include <cmath>

namespace clas12gpu {

// Exact COATJAVA 10.0.7 helical/KFitter + AKFitter in FP64 (zero FP32 large-R cancellation!)
struct CVTHelixStateD {
    double x0, y0, z0; // pivot (mm)
    double d_rho, phi0, kappa, dz, tanL, phi, alpha;
    double x, y, z, px, py, pz, path;
};

struct SymCov5D {
    double c[15];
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
    __device__ __forceinline__ double get(int r, int col) const {
        if (r > col) { int t = r; r = col; col = t; }
        constexpr int off[5] = {0, 4, 7, 9, 10};
        return c[off[r] + col];
    }
};

__device__ __forceinline__ double wrap_pi_d(double a) {
    constexpr double PI = 3.14159265358979323846;
    constexpr double TWO_PI = 6.28318530717958647692;
    while (a >  PI) a -= TWO_PI;
    while (a < -PI) a += TWO_PI;
    return a;
}

__device__ __forceinline__ void update_from_helix(CVTHelixStateD& s) {
    double c0 = cos(s.phi0), s0 = sin(s.phi0);
    double cp = cos(s.phi0 + s.phi), sp = sin(s.phi0 + s.phi);
    double ak = s.alpha / s.kappa;
    s.x = s.x0 + s.d_rho * c0 + ak * (c0 - cp);
    s.y = s.y0 + s.d_rho * s0 + ak * (s0 - sp);
    s.z = s.z0 + s.dz - ak * s.tanL * s.phi;
    double invK = 1.0 / fabs(s.kappa);
    s.px = -sp * invK;
    s.py =  cp * invK;
    s.pz =  s.tanL * invK;
}

__device__ __forceinline__ void update_helix_from_xp(CVTHelixStateD& s) {
    double pt = sqrt(s.px * s.px + s.py * s.py);
    double sgnK = (s.kappa >= 0.0) ? 1.0 : -1.0;
    double kappa = sgnK / fmax(pt, 1e-9);
    double tanL = fabs(kappa) * s.pz;
    double phit = atan2(-s.px, s.py);
    double xcen = s.x + sgnK * s.alpha * s.py;
    double ycen = s.y - sgnK * s.alpha * s.px;
    double phi0 = (sgnK >= 0.0) ? atan2(ycen - s.y0, xcen - s.x0)
                                : atan2(-(ycen - s.y0), -(xcen - s.x0));
    double phi = wrap_pi_d(phit - phi0);
    double drho = (xcen - s.x0) * cos(phi0) + (ycen - s.y0) * sin(phi0) - s.alpha / kappa;
    double dz = s.z - s.z0 + (s.alpha / kappa) * tanL * phi;
    s.d_rho = drho; s.phi0 = phi0; s.kappa = kappa; s.dz = dz; s.tanL = tanL; s.phi = phi;
}

// Exact COATJAVA Surface.getLocalDir(mom.asUnit()) used by Surface.getEloss():
//   |n . u| for BST planes (both active & passive missing-layer modules), sin(theta) for cylinders & LINE beamspot
__device__ __forceinline__ double surface_cos_dir(const CVTHelixStateD& s, const CVTMeasSurf& sf) {
    double p = sqrt(fmax(s.px*s.px + s.py*s.py + s.pz*s.pz, 1e-10));
    double ux = s.px / p, uy = s.py / p, uz = s.pz / p;
    if (sf.type == CVT_SURF_BST_PLANE) {
        return fmax(0.20, fabs(ux * (double)sf.nx + uy * (double)sf.ny + uz * (double)sf.nz));
    }
    return fmax(0.20, hypot(ux, uy));
}

// Exact COATJAVA AStateVecs.getLocalDirAtMeasSite() (lines 175-202) used by helical/StateVecs.Q() MCS:
//   |n . u| for BST planes (both active & passive); for Type.CYLINDERWITHSTRIP, COATJAVA computes
//   |pos_local.toVector3D().asUnit().dot(dir)| (3D radial dot product with local z-shift sf.pz for active BMT tiles).
__device__ __forceinline__ double surface_cos_dir_mcs(const CVTHelixStateD& s, const CVTMeasSurf& sf) {
    double p = sqrt(fmax(s.px*s.px + s.py*s.py + s.pz*s.pz, 1e-10));
    double ux = s.px / p, uy = s.py / p, uz = s.pz / p;
    if (sf.type == CVT_SURF_BST_PLANE) {
        return fmax(0.20, fabs(ux * (double)sf.nx + uy * (double)sf.ny + uz * (double)sf.nz));
    }
    if (sf.type == CVT_SURF_BEAMSPOT) {
        return fmax(0.20, hypot(ux, uy));
    }
    double zl = s.z + (double)sf.pz;
    double r3 = sqrt(s.x * s.x + s.y * s.y + zl * zl);
    return fmax(0.20, fabs((s.x * ux + s.y * uy + zl * uz) / fmax(r3, 1e-6)));
}

// Exact COATJAVA Material.getEloss(p, mass) [GeV] + Surface.getEloss(mom, mass, dir)
__device__ __forceinline__ bool corr_for_eloss(CVTHelixStateD& s, const CVTMeasSurf& sf, double mass, int dir) {
    if (mass <= 0.0 || sf.trza <= 0.0f || sf.I_GeV <= 0.0f) return true;
    double p2 = s.px*s.px + s.py*s.py + s.pz*s.pz;
    double p = sqrt(fmax(p2, 1e-8));
    double m2 = mass * mass;
    double E2 = p2 + m2;
    double b2 = fmax(0.02, p2 / E2);
    double g2 = E2 / m2;
    double g  = sqrt(g2);
    constexpr double ME = 0.00051099895;
    double sr = ME / mass;
    double Wmax = (2.0 * ME * b2 * g2) / (1.0 + 2.0 * sr * g + sr * sr);
    double I_g = (double)sf.I_GeV;
    double lt = fmax(2.0, (2.0 * ME * b2 * g2 * Wmax) / (I_g * I_g));
    double dE_norm = (double)sf.trza * 0.0307075 * (0.5 * log(lt) - b2) / b2;
    if (dE_norm <= 0.0) return true;
    double cosDir = surface_cos_dir(s, sf);
    double dE = -(double)dir * dE_norm / cosDir;
    double Ecorr = sqrt(E2) + dE;
    if (Ecorr <= mass + 1e-4) return false;
    double p_new = sqrt(fmax(1e-6, Ecorr * Ecorr - m2));
    double pScale = p_new / p;
    if (pScale <= 0.05 || pScale >= 5.0 || isnan(pScale)) return false;
    s.kappa /= pScale;
    update_from_helix(s);
    return true;
}

// Exact COATJAVA helical/StateVecs.Q(vec, mv) [4 non-zero entries incl. off-diagonal Q[2][4]!]
__device__ __forceinline__ void add_mcs_Q(const CVTHelixStateD& s, SymCov5D& cov, const CVTMeasSurf& sf, double mass) {
    if (sf.t_ov_x0 <= 0.0f || mass < 0.0) return;
    double cosDir = surface_cos_dir_mcs(s, sf);
    double tx0 = (double)sf.t_ov_x0 / cosDir;
    if (tx0 <= 1e-7) return;
    double p2 = s.px*s.px + s.py*s.py + s.pz*s.pz;
    double p = sqrt(fmax(p2, 1e-6));
    double beta = p / sqrt(p2 + mass * mass);
    double th0 = (0.0136 / fmax(beta * p, 1e-3)) * sqrt(tx0) * (1.0 + 0.038 * log(tx0));
    if (th0 <= 0.0 || isnan(th0)) return;
    double q2 = th0 * th0;
    double tL = s.tanL;
    double c2l = 1.0 + tL * tL;
    cov.c[5]  += q2 * c2l;                          // (phi0, phi0)
    cov.c[9]  += q2 * s.kappa * s.kappa * tL * tL;  // (kappa, kappa)
    cov.c[11] += q2 * s.kappa * tL * c2l;           // (kappa, tanL)
    cov.c[14] += q2 * c2l * c2l;                    // (tanL, tanL)
}

// Exact COATJAVA helical/MeasVecs.H analytical helix-to-surface projection (4 Newton steps in phi!)
__device__ __forceinline__ void project_helix_to_surf(CVTHelixStateD& s, const CVTMeasSurf& sf) {
    if (sf.type == CVT_SURF_BEAMSPOT) return;
    double c0 = cos(s.phi0), s0 = sin(s.phi0);
    double ak = s.alpha / s.kappa;
    double bx0 = s.x0 + (s.d_rho + ak) * c0;
    double by0 = s.y0 + (s.d_rho + ak) * s0;
    double bz0 = s.z0 + s.dz;
    double phi = s.phi;
    if (sf.type == CVT_SURF_BST_PLANE) {
        double spx = sf.px, spy = sf.py, spz = sf.pz;
        double snx = sf.nx, sny = sf.ny, snz = sf.nz;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            double cp = cos(s.phi0 + phi), sp = sin(s.phi0 + phi);
            double x = bx0 - ak * cp;
            double y = by0 - ak * sp;
            double z = bz0 - ak * s.tanL * phi;
            double g  = (x - spx) * snx + (y - spy) * sny + (z - spz) * snz;
            double dg = (ak * sp) * snx + (-ak * cp) * sny + (-ak * s.tanL) * snz;
            if (fabs(dg) < 1e-8) break;
            double dp = fmax(-0.25, fmin(0.25, g / dg));
            phi -= dp;
            if (fabs(dp) < 1e-8) break;
        }
    } else {
        double R2 = (double)sf.px * (double)sf.px;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            double cp = cos(s.phi0 + phi), sp = sin(s.phi0 + phi);
            double x = bx0 - ak * cp;
            double y = by0 - ak * sp;
            double g  = x * x + y * y - R2;
            double dg = 2.0 * (x * (ak * sp) + y * (-ak * cp));
            if (fabs(dg) < 1e-6) break;
            double dp = fmax(-0.25, fmin(0.25, g / dg));
            phi -= dp;
            if (fabs(dp) < 1e-8) break;
        }
    }
    s.phi = phi;
    update_from_helix(s);
}

// Evaluate measurement function h(state, surf)
__device__ __forceinline__ double eval_cvt_h(const CVTHelixStateD& s, const CVTMeasSurf& sf, double phi_target) {
    if (sf.type == CVT_SURF_BEAMSPOT) {
        return s.d_rho;
    } else if (sf.type == CVT_SURF_BST_PLANE) {
        double dx = s.x - (double)sf.sx, dy = s.y - (double)sf.sy, dz = s.z - (double)sf.sz;
        double bx = (double)sf.ny * (double)sf.uz - (double)sf.nz * (double)sf.uy;
        double by = (double)sf.nz * (double)sf.ux - (double)sf.nx * (double)sf.uz;
        double bz = (double)sf.nx * (double)sf.uy - (double)sf.ny * (double)sf.ux;
        return dx * bx + dy * by + dz * bz;
    } else if (sf.type == CVT_SURF_BMT_CYL_Z) {
        return s.z;
    } else {
        double phi = atan2(s.y, s.x);
        return phi_target + wrap_pi_d(phi - phi_target);
    }
}

// Exact CCDB /calibration/mvt/lorentz at Edrift = 6000 V/cm (HV=1800V / 3mm), B = 2..54 kG step 2 kG
__device__ __forceinline__ double bmt_lorentz_tan_6000(double B_kG) {
    constexpr double ANG_DEG[27] = {
        1.15823, 2.16953, 2.69198, 3.98702, 4.93422, 6.21217, 7.28424, 8.40621, 9.41499,
        10.5478, 11.9016, 12.9996, 14.1097, 15.7846, 16.6634, 17.7829, 18.9374, 20.3804,
        21.7654, 22.5990, 23.8810, 25.2914, 26.5188, 27.7298, 29.3529, 30.8774, 31.9251
    };
    double ab = fabs(B_kG);
    if (ab <= 0.0) return 0.0;
    double ang_d;
    if (ab >= 54.0) {
        ang_d = ANG_DEG[26];
    } else if (ab <= 2.0) {
        ang_d = ANG_DEG[0] * (ab * 0.5); // Exact Lorentz.java:59-61 (b1=0, Q11=0 below bmin=2 kG)
    } else {
        double u = (ab - 2.0) * 0.5;
        int ib = (int)floor(u);
        if (ib >= 26) ib = 25;
        double f = u - (double)ib;
        ang_d = ANG_DEG[ib] * (1.0 - f) + ANG_DEG[ib + 1] * f;
    }
    return tan(ang_d * 0.017453292519943295);
}

__device__ __forceinline__ double calc_phi_target(const MagFieldDev& mf, const CVTHelixStateD& s, const CVTMeasSurf& sf) {
    double phi_target = (double)sf.meas;
    if (sf.type == CVT_SURF_BMT_CYL_PHI && sf.lor_c != 0.0f) {
        float bx, by, bz;
        magfield_lab_kG(mf, (float)(s.x * 0.1), (float)(s.y * 0.1), (float)(s.z * 0.1), bx, by, bz);
        // Exact BMTGeometry.java:453: atan2(thickness/2 * tan(thetaL(E, |Bz|)), R_layer)
        phi_target = (double)sf.meas + atan((double)sf.lor_c * bmt_lorentz_tan_6000((double)bz));
    }
    return phi_target;
}

// Pure FP64 RK4 swimmer inside CVT solenoid (eliminates FP32 SwimState step/truncation drift!)
struct SwimStateD {
    double x, y, z, ux, uy, uz, p, q, path;
};

__device__ __forceinline__ void swim_rk4_step_cvt_d(const MagFieldDev& mf, double h, SwimStateD& st) {
    double alpha = (st.q / st.p) * 0.000299792458; // kG -> Tesla * c
    auto deriv = [&](double x, double y, double z, double ux, double uy, double uz,
                     double& dux, double& duy, double& duz) {
        float bxf, byf, bzf;
        magfield_lab_kG(mf, (float)x, (float)y, (float)z, bxf, byf, bzf);
        double bx = (double)bxf, by = (double)byf, bz = (double)bzf;
        dux = alpha * (uy * bz - uz * by);
        duy = alpha * (uz * bx - ux * bz);
        duz = alpha * (ux * by - uy * bx);
    };
    double x0 = st.x, y0 = st.y, z0 = st.z;
    double u0x = st.ux, u0y = st.uy, u0z = st.uz;
    double k1x, k1y, k1z, k2x, k2y, k2z, k3x, k3y, k3z, k4x, k4y, k4z;
    deriv(x0, y0, z0, u0x, u0y, u0z, k1x, k1y, k1z);
    double hh = 0.5 * h;
    double u1x = u0x + hh * k1x, u1y = u0y + hh * k1y, u1z = u0z + hh * k1z;
    deriv(x0 + hh * u0x, y0 + hh * u0y, z0 + hh * u0z, u1x, u1y, u1z, k2x, k2y, k2z);
    double u2x = u0x + hh * k2x, u2y = u0y + hh * k2y, u2z = u0z + hh * k2z;
    deriv(x0 + hh * u1x, y0 + hh * u1y, z0 + hh * u1z, u2x, u2y, u2z, k3x, k3y, k3z);
    double u3x = u0x + h * k3x, u3y = u0y + h * k3y, u3z = u0z + h * k3z;
    deriv(x0 + h * u2x, y0 + h * u2y, z0 + h * u2z, u3x, u3y, u3z, k4x, k4y, k4z);
    double h6 = h / 6.0;
    st.x += h6 * (u0x + 2.0*u1x + 2.0*u2x + u3x);
    st.y += h6 * (u0y + 2.0*u1y + 2.0*u2y + u3y);
    st.z += h6 * (u0z + 2.0*u1z + 2.0*u2z + u3z);
    double nx = u0x + h6 * (k1x + 2.0*k2x + 2.0*k3x + k4x);
    double ny = u0y + h6 * (k1y + 2.0*k2y + 2.0*k3y + k4y);
    double nz = u0z + h6 * (k1z + 2.0*k2z + 2.0*k3z + k4z);
    double invn = 1.0 / sqrt(nx*nx + ny*ny + nz*nz);
    st.ux = nx * invn; st.uy = ny * invn; st.uz = nz * invn;
    st.path += fabs(h);
}

__device__ __forceinline__ bool swim_to_plane_cvt_d_dir(
    const MagFieldDev& mf, SwimStateD& st, double px, double py, double pz, double nx, double ny, double nz, double sgn)
{
    constexpr double acc = 1e-4, step_max = 0.50, max_path = 150.0;
    auto sdist = [&](const SwimStateD& s) { return (s.x - px)*nx + (s.y - py)*ny + (s.z - pz)*nz; };
    double d0 = sdist(st);
    if (fabs(d0) <= acc) return true;
    double traveled = 0.0;
    for (int it = 0; it < 400 && traveled < max_path; ++it) {
        double un = st.ux*nx + st.uy*ny + st.uz*nz;
        double dist_est = fabs(d0) / fmax(fabs(un), 0.1);
        double step = fmin(step_max, fmax(dist_est, 0.15));
        SwimStateD prev = st;
        swim_rk4_step_cvt_d(mf, sgn * step, st);
        traveled += step;
        double d1 = sdist(st);
        if (fabs(d1) <= acc) return true;
        if ((d0 > 0.0) != (d1 > 0.0)) {
            double lo = 0.0, hi = step, dlo = d0, dhi = d1;
            for (int r = 0; r < 10; ++r) {
                double frac = fmin(fmax(fabs(dlo) / fmax(fabs(dlo) + fabs(dhi), 1e-15), 0.1), 0.9);
                double mid = lo + frac * (hi - lo);
                SwimStateD sm = prev;
                swim_rk4_step_cvt_d(mf, sgn * mid, sm);
                double dm = sdist(sm);
                if (fabs(dm) <= acc) { st = sm; return true; }
                if ((dlo > 0.0) != (dm > 0.0)) { hi = mid; dhi = dm; }
                else                           { lo = mid; dlo = dm; }
                st = sm;
            }
            return true;
        }
        d0 = d1;
    }
    return false;
}

__device__ __forceinline__ bool swim_to_plane_cvt_d(
    const MagFieldDev& mf, SwimStateD& st, double px, double py, double pz, double nx, double ny, double nz)
{
    double d0 = (st.x - px)*nx + (st.y - py)*ny + (st.z - pz)*nz;
    double un = st.ux*nx + st.uy*ny + st.uz*nz;
    double sgn = (d0 * un < 0.0) ? 1.0 : -1.0;
    return swim_to_plane_cvt_d_dir(mf, st, px, py, pz, nx, ny, nz, sgn);
}

__device__ __forceinline__ bool swim_to_rho_cvt_d_dir(const MagFieldDev& mf, SwimStateD& st, double R_target, double sgn) {
    constexpr double acc = 1e-4, step_max = 0.50, max_path = 150.0;
    auto drho = [&](const SwimStateD& s) { return hypot(s.x, s.y) - R_target; };
    double d0 = drho(st);
    if (fabs(d0) <= acc) return true;
    double traveled = 0.0;
    for (int it = 0; it < 400 && traveled < max_path; ++it) {
        double step = fmin(step_max, fmax(fabs(d0), 0.10));
        SwimStateD prev = st;
        swim_rk4_step_cvt_d(mf, sgn * step, st);
        traveled += step;
        double d1 = drho(st);
        if (fabs(d1) <= acc) return true;
        if ((d0 > 0.0) != (d1 > 0.0)) {
            double lo = 0.0, hi = step, dlo = d0, dhi = d1;
            for (int r = 0; r < 10; ++r) {
                double frac = fmin(fmax(fabs(dlo) / fmax(fabs(dlo) + fabs(dhi), 1e-15), 0.1), 0.9);
                double mid = lo + frac * (hi - lo);
                SwimStateD sm = prev;
                swim_rk4_step_cvt_d(mf, sgn * mid, sm);
                double dm = drho(sm);
                if (fabs(dm) <= acc) { st = sm; return true; }
                if ((dlo > 0.0) != (dm > 0.0)) { hi = mid; dhi = dm; }
                else                           { lo = mid; dlo = dm; }
                st = sm;
            }
            return true;
        }
        d0 = d1;
    }
    return false;
}

__device__ __forceinline__ bool swim_to_rho_cvt_d(const MagFieldDev& mf, SwimStateD& st, double R_target) {
    double d0 = hypot(st.x, st.y) - R_target;
    double r_dot_u = st.x * st.ux + st.y * st.uy;
    double sgn = (d0 * r_dot_u <= 0.0) ? 1.0 : -1.0;
    return swim_to_rho_cvt_d_dir(mf, st, R_target, sgn);
}

__device__ __forceinline__ bool swim_to_beamline_cvt_d(const MagFieldDev& mf, SwimStateD& st, double xB, double yB) {
    constexpr double acc = 1e-4, step_max = 0.50, max_path = 150.0;
    auto fdot = [&](const SwimStateD& s) { return (s.x - xB)*s.ux + (s.y - yB)*s.uy; };
    double f0 = fdot(st);
    if (fabs(f0) <= acc) return true;
    double sgn = (f0 > 0.0) ? -1.0 : 1.0;
    double traveled = 0.0;
    for (int it = 0; it < 400 && traveled < max_path; ++it) {
        double ut2 = st.ux*st.ux + st.uy*st.uy;
        double dist_est = fabs(f0) / fmax(ut2, 0.02);
        double step = fmin(step_max, fmax(dist_est * 0.8, 0.15));
        SwimStateD prev = st;
        swim_rk4_step_cvt_d(mf, sgn * step, st);
        traveled += step;
        double f1 = fdot(st);
        if (fabs(f1) <= acc) return true;
        if ((f0 > 0.0) != (f1 > 0.0)) {
            double lo = 0.0, hi = step, flo = f0, fhi = f1;
            for (int r = 0; r < 10; ++r) {
                double frac = fmin(fmax(fabs(flo) / fmax(fabs(flo) + fabs(fhi), 1e-15), 0.1), 0.9);
                double mid = lo + frac * (hi - lo);
                SwimStateD sm = prev;
                swim_rk4_step_cvt_d(mf, sgn * mid, sm);
                double fm = fdot(sm);
                if (fabs(fm) <= acc) { st = sm; return true; }
                if ((flo > 0.0) != (fm > 0.0)) { hi = mid; fhi = fm; }
                else                           { lo = mid; flo = fm; }
                st = sm;
            }
            return true;
        }
        f0 = f1;
    }
    return false;
}

// Exact COATJAVA AStateVecs.transport(iVec -> f, dir):
//   dir > 0: corrForEloss(+1, i) -> swim(i->f) -> F*(C + Q(i))*F^T
//   dir < 0: swim(i->f) -> corrForEloss(-1, f) -> F*C*F^T + Q(f)
__device__ bool transport_cvt_surface(
    const MagFieldDev& mf, CVTHelixStateD& st, SymCov5D& cov,
    const CVTMeasSurf& sf_i, const CVTMeasSurf& sf_f, int dir,
    double xb, double yb, double zref, double mass)
{
    CVTHelixStateD ist = st; // Pre-eloss state for F & Q(i) (exact AStateVecs.java:74-94!)

    if (dir > 0) {
        if (!corr_for_eloss(st, sf_i, mass, +1)) return false;
    }

    double pmag = sqrt(st.px*st.px + st.py*st.py + st.pz*st.pz);
    if (pmag < 0.03 || isnan(pmag)) return false;
    double q = (st.kappa >= 0.0) ? -1.0 : 1.0;
    SwimStateD sw;
    sw.x = st.x * 0.1; sw.y = st.y * 0.1; sw.z = st.z * 0.1;
    sw.ux = st.px / pmag; sw.uy = st.py / pmag; sw.uz = st.pz / pmag;
    sw.p = pmag; sw.q = q; sw.path = 0.0;

    if (sf_f.type == CVT_SURF_BEAMSPOT) {
        bool ok = swim_to_beamline_cvt_d(mf, sw, xb * 0.1, yb * 0.1);
        if (!ok) return false;
        st.x = sw.x * 10.0; st.y = sw.y * 10.0; st.z = sw.z * 10.0;
        st.px = sw.ux * pmag; st.py = sw.uy * pmag; st.pz = sw.uz * pmag;
        st.path = sw.path * 10.0;
        float bx, by, bz;
        magfield_lab_kG(mf, (float)sw.x, (float)sw.y, (float)sw.z, bx, by, bz);
        double B_T = fmax(fabs((double)bz * 0.1), 0.1);
        st.alpha = 1.0 / (0.000299792458 * B_T);
        st.x0 = xb; st.y0 = yb; st.z0 = zref;
        update_helix_from_xp(st);
        st.phi = 0.0;
        update_from_helix(st);
    } else {
        bool ok = false;
        if (sf_f.type == CVT_SURF_BST_PLANE) {
            SwimStateD sw_try = sw;
            ok = swim_to_plane_cvt_d(mf, sw_try, (double)sf_f.px * 0.1, (double)sf_f.py * 0.1, (double)sf_f.pz * 0.1,
                                     (double)sf_f.nx, (double)sf_f.ny, (double)sf_f.nz);
            if (ok) {
                sw = sw_try;
            } else if (sf_f.passive) {
                ok = swim_to_rho_cvt_d(mf, sw, hypot((double)sf_f.px, (double)sf_f.py) * 0.1);
            }
        } else {
            ok = swim_to_rho_cvt_d(mf, sw, (double)sf_f.px * 0.1);
        }
        if (!ok) return false;
        st.x = sw.x * 10.0; st.y = sw.y * 10.0; st.z = sw.z * 10.0;
        st.px = sw.ux * pmag; st.py = sw.uy * pmag; st.pz = sw.uz * pmag;
        st.path = sw.path * 10.0;
        float bx, by, bz;
        magfield_lab_kG(mf, (float)sw.x, (float)sw.y, (float)sw.z, bx, by, bz);
        double B_T = fmax(fabs((double)bz * 0.1), 0.1);
        st.alpha = 1.0 / (0.000299792458 * B_T);
        st.x0 = st.x; st.y0 = st.y; st.z0 = st.z;
        update_helix_from_xp(st);
    }

    if (dir < 0) {
        if (!corr_for_eloss(st, sf_f, mass, -1)) return false;
    }

    if (dir > 0) {
        add_mcs_Q(ist, cov, sf_i, mass);
    }

    // Analytical 5x5 Jacobian F (exact helical/StateVecs.java:182-232)
    double dphi = wrap_pi_d(st.phi0 - ist.phi0);
    double sdp = sin(dphi), cdp = cos(dphi);
    double ak = ist.alpha / ist.kappa;
    double denom = st.d_rho + ak;
    if (fabs(denom) < 1e-4) return false;
    double invD = 1.0 / denom;
    double num0 = ist.d_rho + ak;
    double kRat = st.kappa / ist.kappa;
    double ak2  = ist.alpha / (ist.kappa * ist.kappa);

    double F[5][5] = {};
    F[0][0] = cdp;
    F[0][1] = num0 * sdp;
    F[0][2] = kRat * ak2 * (1.0 - cdp);
    F[1][0] = -invD * sdp;
    F[1][1] = (num0 * invD) * cdp;
    F[1][2] = kRat * ak2 * invD * sdp;
    F[2][2] = kRat;
    F[3][0] = (ak * invD) * ist.tanL * sdp;
    F[3][1] = ak * ist.tanL * (1.0 - cdp * num0 * invD);
    F[3][2] = kRat * ak2 * ist.tanL * (dphi - sdp * ak * invD);
    F[3][3] = 1.0;
    F[3][4] = -ak * dphi;
    F[4][4] = 1.0;

    double T[5][5];
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        #pragma unroll
        for (int j = 0; j < 5; ++j) {
            double sum = 0.0;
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
            double sum = 0.0;
            #pragma unroll
            for (int k = 0; k < 5; ++k) sum += T[i][k] * F[j][k];
            cov.c[idx++] = sum;
        }
    }

    if (dir < 0) {
        add_mcs_Q(st, cov, sf_f, mass);
    }
    return true;
}

// Exact COATJAVA helical/KFitter.filter() (lines 212-284):
//   Sherman-Morrison rank-1 Kalman update + post-filter re-projection + exact outlier skip & revert!
__device__ bool filter_cvt_surface(
    const MagFieldDev& mf, CVTHelixStateD& st, SymCov5D& cov,
    const CVTMeasSurf& sf, uint8_t& skip_flag)
{
    if (skip_flag) return true;
    double err = (double)sf.err;
    double V = err * err;
    if (V <= 1e-18) return true;

    double phi_target = calc_phi_target(mf, st, sf);
    double meas_val = (sf.type == CVT_SURF_BMT_CYL_PHI) ? phi_target : (double)sf.meas;
    double h0 = eval_cvt_h(st, sf, phi_target);
    double resid = meas_val - h0;
    if (!isfinite(resid)) return false;

    double H[5];
    if (sf.type == CVT_SURF_BEAMSPOT) {
        H[0] = 1.0; H[1] = 0.0; H[2] = 0.0; H[3] = 0.0; H[4] = 0.0;
    } else {
        const double eps[5] = {1e-3, 1e-5, 1e-5, 1e-3, 1e-5};
        #pragma unroll
        for (int i = 0; i < 5; ++i) {
            CVTHelixStateD sp = st, sm = st;
            double d = eps[i];
            if      (i == 0) { sp.d_rho += d; sm.d_rho -= d; }
            else if (i == 1) { sp.phi0  += d; sm.phi0  -= d; }
            else if (i == 2) { sp.kappa += d; sm.kappa -= d; }
            else if (i == 3) { sp.dz    += d; sm.dz    -= d; }
            else             { sp.tanL  += d; sm.tanL  -= d; }
            project_helix_to_surf(sp, sf);
            project_helix_to_surf(sm, sf);
            H[i] = (eval_cvt_h(sp, sf, phi_target) - eval_cvt_h(sm, sf, phi_target)) / (2.0 * d);
        }
    }

    double v[5];
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        v[i] = cov.get(i,0)*H[0] + cov.get(i,1)*H[1] + cov.get(i,2)*H[2] + cov.get(i,3)*H[3] + cov.get(i,4)*H[4];
    }
    double S = V + H[0]*v[0] + H[1]*v[1] + H[2]*v[2] + H[3]*v[3] + H[4]*v[4];
    if (S <= 1e-30 || isnan(S)) return false;
    double invS = 1.0 / S;

    CVTHelixStateD st_prev = st;
    SymCov5D cov_prev = cov;

    int idx = 0;
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        #pragma unroll
        for (int j = i; j < 5; ++j) {
            cov.c[idx++] -= invS * v[i] * v[j];
        }
    }

    double gain = resid * invS;
    st.d_rho += v[0] * gain;
    st.phi0  += v[1] * gain;
    st.kappa += v[2] * gain;
    st.dz    += v[3] * gain;
    st.tanL  += v[4] * gain;

    if (!isfinite(st.kappa) || fabs(st.kappa) < 1e-6) {
        st = st_prev; cov = cov_prev;
        if (sf.type != CVT_SURF_BEAMSPOT) { skip_flag = 1; return true; }
        return false;
    }

    // Exact COATJAVA helical/KFitter.java:247-257:
    //   rollBack(0.5 deg) -> forward-only RK4 swim (dir = +1) to measurement surface -> pivotTransform -> post-residual check!
    st.phi = 0.0;
    CVTHelixStateD st_proj = st;
    bool ok_post = true;
    if (sf.type == CVT_SURF_BEAMSPOT) {
        update_from_helix(st_proj);
    } else {
        st_proj.phi = ((st_proj.kappa >= 0.0) ? 1.0 : -1.0) * 0.008726646259971648; // rollBack(0.5 deg)
        update_from_helix(st_proj);
        double pmag = sqrt(st_proj.px*st_proj.px + st_proj.py*st_proj.py + st_proj.pz*st_proj.pz);
        if (pmag < 0.03 || !isfinite(pmag)) {
            ok_post = false;
        } else {
            SwimStateD sw;
            sw.x = st_proj.x * 0.1; sw.y = st_proj.y * 0.1; sw.z = st_proj.z * 0.1;
            sw.ux = st_proj.px / pmag; sw.uy = st_proj.py / pmag; sw.uz = st_proj.pz / pmag;
            sw.p = pmag;
            sw.q = (st_proj.kappa >= 0.0) ? -1.0 : 1.0;
            sw.path = 0.0;
            if (sf.type == CVT_SURF_BST_PLANE) {
                ok_post = swim_to_plane_cvt_d(mf, sw, (double)sf.px * 0.1, (double)sf.py * 0.1, (double)sf.pz * 0.1,
                                              (double)sf.nx, (double)sf.ny, (double)sf.nz);
            } else {
                ok_post = swim_to_rho_cvt_d(mf, sw, (double)sf.px * 0.1);
            }
            if (ok_post) {
                st_proj.x = sw.x * 10.0; st_proj.y = sw.y * 10.0; st_proj.z = sw.z * 10.0;
                st_proj.px = sw.ux * pmag; st_proj.py = sw.uy * pmag; st_proj.pz = sw.uz * pmag;
                float bx, by, bz;
                magfield_lab_kG(mf, (float)sw.x, (float)sw.y, (float)sw.z, bx, by, bz);
                double B_T = fmax(fabs((double)bz * 0.1), 0.1);
                st_proj.alpha = 1.0 / (0.000299792458 * B_T);
                st_proj.x0 = st_proj.x; st_proj.y0 = st_proj.y; st_proj.z0 = st_proj.z;
                update_helix_from_xp(st_proj);
            }
        }
    }
    double post_resid = 1e30;
    if (ok_post) {
        double phi_t_post = calc_phi_target(mf, st_proj, sf);
        double meas_post  = (sf.type == CVT_SURF_BMT_CYL_PHI) ? phi_t_post : (double)sf.meas;
        post_resid = meas_post - eval_cvt_h(st_proj, sf, phi_t_post);
    }

    // Exact COATJAVA helical/KFitter.java:251-257 post-filter residual check + skip + revert!
    if (!ok_post || !isfinite(post_resid)
        || fabs(post_resid) > fmax(V, 10.0 * fabs(resid))
        || fabs(post_resid) / err > 50.0) {
        st = st_prev;
        cov = cov_prev;
        if (sf.type != CVT_SURF_BEAMSPOT) {
            skip_flag = 1;
            return true;
        }
        return false;
    }
    st = st_proj;
    return true;
}

// Exact COATJAVA helical/KFitter.smooth(v1=fwd_filt, v2=bwd_trans) via Woodbury 5x5 Cholesky:
//   a_sm = a2 + C2 * (C1 + C2)^{-1} * (a1 - a2)   [algebraically identical to (C1^-1+C2^-1)^-1 (C1^-1 a1 + C2^-1 a2)!]
__device__ bool smooth_pair_cvt(
    const CVTHelixStateD& v1, const SymCov5D& c1,
    const CVTHelixStateD& v2, const SymCov5D& c2,
    const CVTMeasSurf& sf, CVTHelixStateD& out_sm)
{
    CVTHelixStateD v1p = v1;
    v1p.x0 = v2.x0; v1p.y0 = v2.y0; v1p.z0 = v2.z0;
    update_helix_from_xp(v1p);

    double da[5] = {
        v1p.d_rho - v2.d_rho,
        wrap_pi_d(v1p.phi0 - v2.phi0),
        v1p.kappa - v2.kappa,
        v1p.dz    - v2.dz,
        v1p.tanL  - v2.tanL
    };

    double L[5][5] = {};
    for (int i = 0; i < 5; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = c1.get(i, j) + c2.get(i, j);
            for (int k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
            if (i == j) {
                if (s <= 1e-24 || !isfinite(s)) return false;
                L[i][j] = sqrt(s);
            } else {
                L[i][j] = s / L[j][j];
            }
        }
    }
    double z[5], y[5];
    for (int i = 0; i < 5; ++i) {
        double s = da[i];
        for (int k = 0; k < i; ++k) s -= L[i][k] * z[k];
        z[i] = s / L[i][i];
    }
    for (int i = 4; i >= 0; --i) {
        double s = z[i];
        for (int k = i + 1; k < 5; ++k) s -= L[k][i] * y[k];
        y[i] = s / L[i][i];
    }
    double corr[5];
    for (int i = 0; i < 5; ++i) {
        corr[i] = c2.get(i,0)*y[0] + c2.get(i,1)*y[1] + c2.get(i,2)*y[2] + c2.get(i,3)*y[3] + c2.get(i,4)*y[4];
        if (!isfinite(corr[i])) return false;
    }

    out_sm = v2;
    out_sm.d_rho += corr[0];
    out_sm.phi0  += corr[1];
    out_sm.kappa += corr[2];
    out_sm.dz    += corr[3];
    out_sm.tanL  += corr[4];
    if (fabs(out_sm.kappa) < 1e-4 || fabs(out_sm.kappa) > 20.0) return false;
    out_sm.phi = 0.0;
    update_from_helix(out_sm);
    project_helix_to_surf(out_sm, sf);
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

    CVTHelixStateD st{};
    st.x0 = (double)in.xb; st.y0 = (double)in.yb; st.z0 = (double)in.zref;
    st.d_rho = (double)in.d_rho; st.phi0 = (double)in.phi0; st.kappa = (double)in.kappa;
    st.dz = (double)in.dz; st.tanL = (double)in.tanL; st.phi = 0.0; st.alpha = (double)in.alpha;
    update_from_helix(st);

    SymCov5D init_cov{}, last_cov{}, cov{};
    init_cov.load_25(in.cov);

    uint8_t skipped[CVT_KF_MAX_MEAS];
    for (int k = 0; k < nM; ++k) skipped[k] = in.surf[k].passive ? 1 : 0;

    // Exact AKFitter.initIter(): initial forward transport 0 -> nM-1 to obtain lastSV.covMat!
    bool ok = true;
    {
        CVTHelixStateD st_init = st;
        cov = init_cov;
        for (int k = 0; k < nM - 1 && ok; ++k) {
            ok = transport_cvt_surface(mf, st_init, cov, in.surf[k], in.surf[k + 1], +1,
                                       (double)in.xb, (double)in.yb, (double)in.zref, (double)in.mass);
        }
        last_cov = cov;
    }

    int max_iter = in.max_iter > 0 ? in.max_iter : 5;
    double best_chi2 = 1e30;
    int best_ndf = -5;
    CVTHelixStateD best_st = st;
    SymCov5D best_cov = init_cov;
    bool has_best = false;
    bool hard_fail = !ok;
    float best_bst_x[6] = {}, best_bst_y[6] = {}, best_bst_z[6] = {};
    float best_bmt_x[6] = {}, best_bmt_y[6] = {}, best_bmt_z[6] = {};
    uint8_t best_bst_ok[6] = {}, best_bmt_ok[6] = {};

    CVTHelixStateD fwd_st[CVT_KF_MAX_MEAS];
    SymCov5D       fwd_cov[CVT_KF_MAX_MEAS];

    for (int iter = 0; iter < max_iter && !hard_fail; ++iter) {
        // 1) Forward sweep 0 -> nM-1 with exact AKFitter.initOneWayIter(k0=0)
        cov = init_cov;
        ok = true;
        for (int k = 0; k < nM; ++k) {
            ok = filter_cvt_surface(mf, st, cov, in.surf[k], skipped[k]);
            if (!ok) break;
            fwd_st[k] = st;
            fwd_cov[k] = cov;
            if (k < nM - 1) {
                ok = transport_cvt_surface(mf, st, cov, in.surf[k], in.surf[k + 1], +1,
                                           (double)in.xb, (double)in.yb, (double)in.zref, (double)in.mass);
                if (!ok) break;
            }
        }
        if (!ok) { hard_fail = true; break; }

        // 2) Backward sweep nM-1 -> 0 + exact AKFitter smoothing & calc_chi2!
        cov = last_cov;
        double chi2_iter = 0.0;
        int n_act_iter = 0;
        float it_bst_x[6] = {}, it_bst_y[6] = {}, it_bst_z[6] = {};
        float it_bmt_x[6] = {}, it_bmt_y[6] = {}, it_bmt_z[6] = {};
        uint8_t it_bst_ok[6] = {}, it_bmt_ok[6] = {};
        for (int k = nM - 1; k >= 0; --k) {
            // Save backward transported state BEFORE filtering k (for smoothing 0 < k < nM-1)
            CVTHelixStateD bwd_tr = st;
            SymCov5D       bwd_tr_cov = cov;

            ok = filter_cvt_surface(mf, st, cov, in.surf[k], skipped[k]);
            if (!ok) break;

            bool need_sm = (!skipped[k] && in.surf[k].err > 1e-6f) || (k >= 4 && k <= 9) || (k >= 12 && k <= 17);
            if (need_sm) {
                CVTHelixStateD sm_st = st;
                if (k == nM - 1) {
                    sm_st = fwd_st[k];
                } else if (k == 0) {
                    sm_st = st; // backward-filtered at k=0 == smoothed[0]!
                } else {
                    CVTHelixStateD sm_try{};
                    if (smooth_pair_cvt(fwd_st[k], fwd_cov[k], bwd_tr, bwd_tr_cov, in.surf[k], sm_try)) {
                        sm_st = sm_try;
                    }
                }
                if (k >= 4 && k <= 9) {
                    int li = k - 4;
                    it_bst_x[li] = (float)sm_st.x;
                    it_bst_y[li] = (float)sm_st.y;
                    it_bst_z[li] = (float)sm_st.z;
                    it_bst_ok[li] = 1;
                } else if (k >= 12 && k <= 17) {
                    int li = k - 12;
                    it_bmt_x[li] = (float)sm_st.x;
                    it_bmt_y[li] = (float)sm_st.y;
                    it_bmt_z[li] = (float)sm_st.z;
                    it_bmt_ok[li] = 1;
                }
                if (!skipped[k] && in.surf[k].err > 1e-6f) {
                    double phi_t = calc_phi_target(mf, sm_st, in.surf[k]);
                    double meas_v = (in.surf[k].type == CVT_SURF_BMT_CYL_PHI) ? phi_t : (double)in.surf[k].meas;
                    double dh = meas_v - eval_cvt_h(sm_st, in.surf[k], phi_t);
                    double err = (double)in.surf[k].err;
                    chi2_iter += (dh * dh) / (err * err);
                    ++n_act_iter;
                }
            }

            if (k > 0) {
                ok = transport_cvt_surface(mf, st, cov, in.surf[k], in.surf[k - 1], -1,
                                           (double)in.xb, (double)in.yb, (double)in.zref, (double)in.mass);
                if (!ok) break;
            }
        }
        int ndf_iter = n_act_iter - 5;
        if (!ok || !isfinite(chi2_iter) || chi2_iter <= 0.0 || fabs(st.kappa) < 1e-6 || isnan(st.kappa)) {
            hard_fail = true;
            break;
        }
        // Exact COATJAVA helical/KFitter.java:194-203: save best chi2, stop if chi2 got worse!
        if (chi2_iter < best_chi2) {
            best_chi2 = chi2_iter;
            best_ndf  = ndf_iter;
            best_st   = st;
            best_cov  = cov;
            has_best  = true;
            for (int li = 0; li < 6; ++li) {
                best_bst_x[li] = it_bst_x[li]; best_bst_y[li] = it_bst_y[li]; best_bst_z[li] = it_bst_z[li]; best_bst_ok[li] = it_bst_ok[li];
                best_bmt_x[li] = it_bmt_x[li]; best_bmt_y[li] = it_bmt_y[li]; best_bmt_z[li] = it_bmt_z[li]; best_bmt_ok[li] = it_bmt_ok[li];
            }
        } else {
            break;
        }
    }

    CVTTrackOutput out{};
    if (hard_fail || !has_best || best_ndf <= 0 || isnan(best_st.px) || isnan(best_st.py) || isnan(best_st.pz)) {
        out.fit_failed = 1;
        out.ndf = best_ndf;
        out.chi2 = best_chi2;
        outputs[tid] = out;
        return;
    }

    out.d_rho = best_st.d_rho; out.phi0 = best_st.phi0; out.kappa = best_st.kappa;
    out.dz = best_st.dz; out.tanL = best_st.tanL; out.alpha = best_st.alpha;
    out.x = best_st.x; out.y = best_st.y; out.z = best_st.z;
    out.px = best_st.px; out.py = best_st.py; out.pz = best_st.pz;
    best_cov.store_25(out.cov);
    out.chi2 = best_chi2;
    out.ndf  = best_ndf;
    out.fit_failed = 0;
    for (int li = 0; li < 6; ++li) {
        out.trj_bst_x[li] = best_bst_x[li]; out.trj_bst_y[li] = best_bst_y[li]; out.trj_bst_z[li] = best_bst_z[li]; out.trj_bst_ok[li] = best_bst_ok[li];
        out.trj_bmt_x[li] = best_bmt_x[li]; out.trj_bmt_y[li] = best_bmt_y[li]; out.trj_bmt_z[li] = best_bmt_z[li]; out.trj_bmt_ok[li] = best_bmt_ok[li];
    }
    outputs[tid] = out;
}

void launch_cvt_kf_fp32(const MagFieldDev& mf, int n_tracks,
                        const CVTTrackInput* d_in, CVTTrackOutput* d_out, cudaStream_t stream)
{
    if (n_tracks <= 0) return;
    k_cvt_kf<<<(n_tracks + 127) / 128, 128, 0, stream>>>(mf, n_tracks, d_in, d_out);
}

} // namespace clas12gpu
