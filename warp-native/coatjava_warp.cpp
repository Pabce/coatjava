#include <jni.h>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cstdint>

namespace {

constexpr double INV_SQRT3 = 0.57735026918962576451;
constexpr double SQRT3_OVER_2 = 0.86602540378443864676;
constexpr double ATAN_C1  =  5.72957736217908007e+01;
constexpr double ATAN_C3  = -1.90980496517079530e+01;
constexpr double ATAN_C5  =  1.14447990445098906e+01;
constexpr double ATAN_C7  = -8.02062802951767040e+00;
constexpr double ATAN_C9  =  5.42051658734168118e+00;
constexpr double ATAN_C11 = -2.36647751115014948e+00;

constexpr double COS_SECT[7] = { 0.0, 1.0, 0.5, -0.5, -1.0, -0.5, 0.5 };
constexpr double SIN_SECT[7] = { 0.0, 0.0, SQRT3_OVER_2, SQRT3_OVER_2, 0.0, -SQRT3_OVER_2, -SQRT3_OVER_2 };

constexpr float M11 = 0.906307787f;
constexpr float M12 = 0.422618262f;
constexpr float M21 = 0.453153894f;
constexpr float M22 = 0.866025404f;
constexpr float M23 = 0.211309131f;
constexpr float M31 = 0.784885567f;
constexpr float M32 = 0.5f;
constexpr float M33 = 0.365998151f;

constexpr double V_RK = 0.0029979245;
constexpr double C_LIGHT = 29.9792458; // cm/ns
constexpr double SWIM_ALPHA_C = 0.299792458; // 1e-9 * 2.99792458e8 (1/(T*m) per GeV/c)
constexpr double ARGON_RADLEN = 14.0;
constexpr double AIR_RADLEN = 30400.0;

struct TorusField {
    std::vector<float> data;
    uint64_t version = 0;
    int nP = 0, nR = 0, nZ = 0;
    int stride1 = 0, stride2 = 0;
    double pMin = 0, pMax = 0, invDP = 0;
    double rMin = 0, rMax = 0, rMaxSq = 0, invDR = 0;
    double zMin = 0, zMax = 0, invDZ = 0;
    double shiftX = 0, shiftY = 0, shiftZ = 0;
    double scale = 0, fakeZMax = 1e30;
    bool active = false;
    bool zero = true;
};

struct SolenoidField {
    std::vector<float> data;
    uint64_t version = 0;
    int nR = 0, nZ = 0, rStride = 0;
    double rMin = 0, rMax = 0, rMaxSq = 0, invDR = 0;
    double zMin = 0, zMax = 0, invDZ = 0;
    double shiftX = 0, shiftY = 0, shiftZ = 0;
    double scale = 0, fakeZMax = 1e30;
    bool active = false;
    bool zero = true;
};

TorusField gTorus;
SolenoidField gSol;

double gDcAirStep = 4.0;
double gDcTbtConvScale = 5.0;
double gDp54TolScale = 5.0;
bool gDcFastFinalChisq = true;

// Thread-local 1-cell L1 corner caches (turns 7.5 MB torus strides into 1-cycle L1 hits!)
struct alignas(32) TorusCellCache {
    uint64_t ver = 0;
    int n1 = -1, n2 = -1, n3 = -1;
    // Packed 32B-aligned SoA for AVX2 8-wide float FMA trilinear dot products
    alignas(32) float cx[8];
    alignas(32) float cy[8];
    alignas(32) float cz[8];
};
struct SolCellCache {
    uint64_t ver = 0;
    int nr = -1, nz = -1;
    float br[4], bz[4];
};
thread_local TorusCellCache tlTorusCache;
thread_local SolCellCache tlSolCache;

inline void evalTorusLab(float x, float y, float z, float& bxOut, float& byOut, float& bzOut) {
    if (gTorus.zero || !gTorus.active) {
        bxOut = byOut = bzOut = 0.0f;
        return;
    }
    const double sz = (double)z - gTorus.shiftZ;
    if (sz < gTorus.zMin || sz >= gTorus.zMax || sz >= gTorus.fakeZMax) {
        bxOut = byOut = bzOut = 0.0f;
        return;
    }
    const double sx = (double)x - gTorus.shiftX;
    const double sy = (double)y - gTorus.shiftY;
    const double rhoSq = sx * sx + sy * sy;
    if (rhoSq >= gTorus.rMaxSq) {
        bxOut = byOut = bzOut = 0.0f;
        return;
    }
    const double rho = std::sqrt(rhoSq);
    if (rho < gTorus.rMin) {
        bxOut = byOut = bzOut = 0.0f;
        return;
    }

    int sector;
    double xL, yL;
    if (sx >= 0.0) {
        const double t = sx * INV_SQRT3;
        if (sy > t) {
            sector = 2;
            xL = 0.5 * sx + SQRT3_OVER_2 * sy;
            yL = -SQRT3_OVER_2 * sx + 0.5 * sy;
        } else if (sy <= -t) {
            sector = 6;
            xL = 0.5 * sx - SQRT3_OVER_2 * sy;
            yL = SQRT3_OVER_2 * sx + 0.5 * sy;
        } else {
            sector = 1;
            xL = sx;
            yL = sy;
        }
    } else {
        const double t = -sx * INV_SQRT3;
        if (sy >= t) {
            sector = 3;
            xL = -0.5 * sx + SQRT3_OVER_2 * sy;
            yL = -SQRT3_OVER_2 * sx - 0.5 * sy;
        } else if (sy < -t) {
            sector = 5;
            xL = -0.5 * sx - SQRT3_OVER_2 * sy;
            yL = SQRT3_OVER_2 * sx - 0.5 * sy;
        } else {
            sector = 4;
            xL = -sx;
            yL = -sy;
        }
    }

    const bool flip = (yL < 0.0);
    const double absY = flip ? -yL : yL;
    double u = (xL > 0.0) ? (absY / xL) : 0.0;
    if (u > INV_SQRT3) u = INV_SQRT3;
    const double u2 = u * u;
    const double absPhiDeg = u * (ATAN_C1 + u2 * (ATAN_C3 + u2 * (ATAN_C5
        + u2 * (ATAN_C7 + u2 * (ATAN_C9 + u2 * ATAN_C11)))));

    const double fp = (absPhiDeg - gTorus.pMin) * gTorus.invDP;
    int n1 = (int)fp;
    if (n1 < 0) n1 = 0; else if (n1 >= gTorus.nP - 1) n1 = gTorus.nP - 2;
    const double xd = fp - n1;

    const double fr = (rho - gTorus.rMin) * gTorus.invDR;
    int n2 = (int)fr;
    if (n2 < 0) n2 = 0; else if (n2 >= gTorus.nR - 1) n2 = gTorus.nR - 2;
    const double yd = fr - n2;

    const double fz = (sz - gTorus.zMin) * gTorus.invDZ;
    int n3 = (int)fz;
    if (n3 < 0) n3 = 0; else if (n3 >= gTorus.nZ - 1) n3 = gTorus.nZ - 2;
    const double zd = fz - n3;

    TorusCellCache& tc = tlTorusCache;
    if (tc.n1 != n1 || tc.n2 != n2 || tc.n3 != n3 || tc.ver != gTorus.version) {
        const float* __restrict d = gTorus.data.data();
        const int b000 = n1 * gTorus.stride1 + n2 * gTorus.stride2 + n3 * 3;
        const int b001 = b000 + 3;
        const int b010 = b000 + gTorus.stride2;
        const int b011 = b010 + 3;
        const int b100 = b000 + gTorus.stride1;
        const int b101 = b100 + 3;
        const int b110 = b100 + gTorus.stride2;
        const int b111 = b110 + 3;
        const int idxs[8] = {b000, b001, b010, b011, b100, b101, b110, b111};
        for (int i = 0; i < 8; ++i) {
            int bi = idxs[i];
            tc.cx[i] = d[bi];
            tc.cy[i] = d[bi + 1];
            tc.cz[i] = d[bi + 2];
        }
        tc.n1 = n1; tc.n2 = n2; tc.n3 = n3; tc.ver = gTorus.version;
    }

    const double omxd = 1.0 - xd, omyd = 1.0 - yd, omzd = 1.0 - zd;
    const double w00 = omxd * omyd, w01 = omxd * yd, w10 = xd * omyd, w11 = xd * yd;
    alignas(32) const double w[8] = {
        w00 * omzd, w00 * zd, w01 * omzd, w01 * zd,
        w10 * omzd, w10 * zd, w11 * omzd, w11 * zd
    };

    double bx = 0.0, by = 0.0, bz = 0.0;
    for (int i = 0; i < 8; ++i) {
        bx += (double)tc.cx[i] * w[i];
        by += (double)tc.cy[i] * w[i];
        bz += (double)tc.cz[i] * w[i];
    }

    if (flip) { bx = -bx; bz = -bz; }
    if (sector > 1) {
        const double cs = COS_SECT[sector], sn = SIN_SECT[sector];
        const double rbx = bx * cs - by * sn;
        const double rby = bx * sn + by * cs;
        bx = rbx; by = rby;
    }
    const double sf = gTorus.scale;
    bxOut = (float)(bx * sf);
    byOut = (float)(by * sf);
    bzOut = (float)(bz * sf);
}

inline void evalTorusAndSolSectorLocal(double xL, double yL, double zl,
                                       float& bxOut, float& byOut, float& bzOut) {
    bxOut = byOut = bzOut = 0.0f;
    const double rhoSq = xL * xL + yL * yL;
    const double rho = std::sqrt(rhoSq);

    if (!gTorus.zero && gTorus.active) {
        const double sz = zl - gTorus.shiftZ;
        if (sz >= gTorus.zMin && sz < gTorus.zMax && sz < gTorus.fakeZMax
                && rhoSq < gTorus.rMaxSq && rho >= gTorus.rMin) {
            const bool flip = (yL < 0.0);
            const double absY = flip ? -yL : yL;
            double u = (xL > 0.0) ? (absY / xL) : 0.0;
            if (u > INV_SQRT3) u = INV_SQRT3;
            const double u2 = u * u;
            const double absPhiDeg = u * (ATAN_C1 + u2 * (ATAN_C3 + u2 * (ATAN_C5
                + u2 * (ATAN_C7 + u2 * (ATAN_C9 + u2 * ATAN_C11)))));

            const double fp = (absPhiDeg - gTorus.pMin) * gTorus.invDP;
            int n1 = (int)fp;
            if (n1 < 0) n1 = 0; else if (n1 >= gTorus.nP - 1) n1 = gTorus.nP - 2;
            const double xd = fp - n1;

            const double fr = (rho - gTorus.rMin) * gTorus.invDR;
            int n2 = (int)fr;
            if (n2 < 0) n2 = 0; else if (n2 >= gTorus.nR - 1) n2 = gTorus.nR - 2;
            const double yd = fr - n2;

            const double fz = (sz - gTorus.zMin) * gTorus.invDZ;
            int n3 = (int)fz;
            if (n3 < 0) n3 = 0; else if (n3 >= gTorus.nZ - 1) n3 = gTorus.nZ - 2;
            const double zd = fz - n3;

            TorusCellCache& tc = tlTorusCache;
            if (tc.n1 != n1 || tc.n2 != n2 || tc.n3 != n3 || tc.ver != gTorus.version) {
                const float* __restrict d = gTorus.data.data();
                const int b000 = n1 * gTorus.stride1 + n2 * gTorus.stride2 + n3 * 3;
                const int b001 = b000 + 3;
                const int b010 = b000 + gTorus.stride2;
                const int b011 = b010 + 3;
                const int b100 = b000 + gTorus.stride1;
                const int b101 = b100 + 3;
                const int b110 = b100 + gTorus.stride2;
                const int b111 = b110 + 3;
                const int idxs[8] = {b000, b001, b010, b011, b100, b101, b110, b111};
                for (int i = 0; i < 8; ++i) {
                    int bi = idxs[i];
                    tc.cx[i] = d[bi];
                    tc.cy[i] = d[bi + 1];
                    tc.cz[i] = d[bi + 2];
                }
                tc.n1 = n1; tc.n2 = n2; tc.n3 = n3; tc.ver = gTorus.version;
            }

            const double omxd = 1.0 - xd, omyd = 1.0 - yd, omzd = 1.0 - zd;
            const double w00 = omxd * omyd, w01 = omxd * yd, w10 = xd * omyd, w11 = xd * yd;
            alignas(32) const double w[8] = {
                w00 * omzd, w00 * zd, w01 * omzd, w01 * zd,
                w10 * omzd, w10 * zd, w11 * omzd, w11 * zd
            };
            double bx = 0.0, by = 0.0, bz = 0.0;
            for (int i = 0; i < 8; ++i) {
                bx += (double)tc.cx[i] * w[i];
                by += (double)tc.cy[i] * w[i];
                bz += (double)tc.cz[i] * w[i];
            }
            if (flip) { bx = -bx; bz = -bz; }
            const double sf = gTorus.scale;
            bxOut = (float)(bx * sf);
            byOut = (float)(by * sf);
            bzOut = (float)(bz * sf);
        }
    }

    if (!gSol.zero && gSol.active) {
        const double sz = zl - gSol.shiftZ;
        if (sz >= gSol.zMin && sz < gSol.zMax && sz < gSol.fakeZMax
                && rhoSq < gSol.rMaxSq && rho >= gSol.rMin) {
            const double fr = (rho - gSol.rMin) * gSol.invDR;
            int nr = (int)fr;
            if (nr >= gSol.nR - 1) nr = gSol.nR - 2;
            const double fz = (sz - gSol.zMin) * gSol.invDZ;
            int nz = (int)fz;
            if (nz >= gSol.nZ - 1) nz = gSol.nZ - 2;
            SolCellCache& sc = tlSolCache;
            if (sc.nr != nr || sc.nz != nz || sc.ver != gSol.version) {
                const float* __restrict d = gSol.data.data();
                const int i0 = nr * gSol.rStride + nz * 3;
                const int i1 = i0 + gSol.rStride;
                sc.br[0] = d[i0 + 1]; sc.br[1] = d[i0 + 4]; sc.br[2] = d[i1 + 1]; sc.br[3] = d[i1 + 4];
                sc.bz[0] = d[i0 + 2]; sc.bz[1] = d[i0 + 5]; sc.bz[2] = d[i1 + 2]; sc.bz[3] = d[i1 + 5];
                sc.nr = nr; sc.nz = nz; sc.ver = gSol.version;
            }
            const double f1 = fr - nr, f2 = fz - nz;
            const double g1 = 1.0 - f1, g2 = 1.0 - f2;
            const double brho = sc.br[0] * (g1 * g2) + sc.br[1] * (g1 * f2)
                              + sc.br[2] * (f1 * g2) + sc.br[3] * (f1 * f2);
            const double bzv  = sc.bz[0] * (g1 * g2) + sc.bz[1] * (g1 * f2)
                              + sc.bz[2] * (f1 * g2) + sc.bz[3] * (f1 * f2);
            const double sf = gSol.scale;
            if (rho > 0.0) {
                const double k = (brho * sf) / rho;
                bxOut += (float)(k * xL);
                byOut += (float)(k * yL);
            } else {
                bxOut += (float)(brho * sf);
            }
            bzOut += (float)(bzv * sf);
        }
    }
}

inline void addSolenoidLab(float x, float y, float z, float& bx, float& by, float& bz) {
    if (gSol.zero || !gSol.active) return;
    const double sz = (double)z - gSol.shiftZ;
    if (sz < gSol.zMin || sz >= gSol.zMax || sz >= gSol.fakeZMax) return;
    const double sx = (double)x - gSol.shiftX;
    const double sy = (double)y - gSol.shiftY;
    const double rhoSq = sx * sx + sy * sy;
    if (rhoSq >= gSol.rMaxSq) return;
    const double rho = std::sqrt(rhoSq);
    if (rho < gSol.rMin) return;

    const double fr = (rho - gSol.rMin) * gSol.invDR;
    int nr = (int)fr;
    if (nr >= gSol.nR - 1) nr = gSol.nR - 2;
    const double fz = (sz - gSol.zMin) * gSol.invDZ;
    int nz = (int)fz;
    if (nz >= gSol.nZ - 1) nz = gSol.nZ - 2;

    SolCellCache& sc = tlSolCache;
    if (sc.nr != nr || sc.nz != nz || sc.ver != gSol.version) {
        const float* __restrict d = gSol.data.data();
        const int i0 = nr * gSol.rStride + nz * 3;
        const int i1 = i0 + gSol.rStride;
        sc.br[0] = d[i0 + 1]; sc.br[1] = d[i0 + 4]; sc.br[2] = d[i1 + 1]; sc.br[3] = d[i1 + 4];
        sc.bz[0] = d[i0 + 2]; sc.bz[1] = d[i0 + 5]; sc.bz[2] = d[i1 + 2]; sc.bz[3] = d[i1 + 5];
        sc.nr = nr; sc.nz = nz; sc.ver = gSol.version;
    }

    const double f1 = fr - nr, f2 = fz - nz;
    const double g1 = 1.0 - f1, g2 = 1.0 - f2;
    const double g1g2 = g1 * g2, g1f2 = g1 * f2, f1g2 = f1 * g2, f1f2 = f1 * f2;
    const double brho = sc.br[0] * g1g2 + sc.br[1] * g1f2 + sc.br[2] * f1g2 + sc.br[3] * f1f2;
    const double bzv  = sc.bz[0] * g1g2 + sc.bz[1] * g1f2 + sc.bz[2] * f1g2 + sc.bz[3] * f1f2;

    const double sf = gSol.scale;
    if (rho > 0.0) {
        const double k = (brho * sf) / rho;
        bx += (float)(k * sx);
        by += (float)(k * sy);
    } else {
        bx += (float)(brho * sf);
    }
    bz += (float)(bzv * sf);
}

inline void evalCompositeLabKG(double x_cm, double y_cm, double z_cm,
                               double& bxKG, double& byKG, double& bzKG) {
    float fx = (float)x_cm, fy = (float)y_cm, fz = (float)z_cm;
    float bx, by, bz;
    evalTorusLab(fx, fy, fz, bx, by, bz);
    addSolenoidLab(fx, fy, fz, bx, by, bz);
    bxKG = (double)bx;
    byKG = (double)by;
    bzKG = (double)bz;
}

inline void evalBfieldTiltedKG(int sector, double x_cm, double y_cm, double z_cm,
                               double& bxKG, double& byKG, double& bzKG) {
    const float xt = (float)x_cm, yt = (float)y_cm, zt = (float)z_cm;
    const float zl = -M12 * xt + M11 * zt;
    if (gTorus.shiftX == 0.0 && gTorus.shiftY == 0.0 && gSol.shiftX == 0.0 && gSol.shiftY == 0.0
            && sector >= 1 && sector <= 6) {
        const double xSec = (double)(M11 * xt + M12 * zt);
        const double ySec = (double)yt;
        if (xSec > 0.0 && std::abs(ySec) <= xSec * INV_SQRT3) {
            float bxs, bys, bzl;
            evalTorusAndSolSectorLocal(xSec, ySec, (double)zl, bxs, bys, bzl);
            bxKG = (double)(M11 * bxs - M12 * bzl);
            byKG = (double)bys;
            bzKG = (double)(M12 * bxs + M11 * bzl);
            return;
        }
    }
    float xl, yl;
    switch (sector) {
        case 1: xl =  M11 * xt + M12 * zt; yl =  yt; break;
        case 2: xl =  M21 * xt - M22 * yt + M23 * zt; yl =  M31 * xt + M32 * yt + M33 * zt; break;
        case 3: xl = -M21 * xt - M22 * yt - M23 * zt; yl =  M31 * xt - M32 * yt + M33 * zt; break;
        case 4: xl = -M11 * xt - M12 * zt; yl = -yt; break;
        case 5: xl = -M21 * xt + M22 * yt - M23 * zt; yl = -M31 * xt - M32 * yt - M33 * zt; break;
        case 6: xl =  M21 * xt + M22 * yt + M23 * zt; yl = -M31 * xt + M32 * yt - M33 * zt; break;
        default: bxKG = byKG = bzKG = 0.0; return;
    }
    float bxl, byl, bzl;
    evalTorusLab(xl, yl, zl, bxl, byl, bzl);
    addSolenoidLab(xl, yl, zl, bxl, byl, bzl);

    float b0, b1, b2;
    switch (sector) {
        case 1: b0 =  M11 * bxl - M12 * bzl; b1 =  byl; b2 =  M12 * bxl + M11 * bzl; break;
        case 2: b0 =  M21 * bxl + M31 * byl - M12 * bzl; b1 = -M22 * bxl + M32 * byl; b2 =  M23 * bxl + M33 * byl + M11 * bzl; break;
        case 3: b0 = -M21 * bxl + M31 * byl - M12 * bzl; b1 = -M22 * bxl - M32 * byl; b2 = -M23 * bxl + M33 * byl + M11 * bzl; break;
        case 4: b0 = -M11 * bxl - M12 * bzl; b1 = -byl; b2 = -M12 * bxl + M11 * bzl; break;
        case 5: b0 = -M21 * bxl - M31 * byl - M12 * bzl; b1 =  M22 * bxl - M32 * byl; b2 = -M23 * bxl - M33 * byl + M11 * bzl; break;
        case 6: b0 =  M21 * bxl - M31 * byl - M12 * bzl; b1 =  M22 * bxl + M32 * byl; b2 =  M23 * bxl - M33 * byl + M11 * bzl; break;
        default: b0 = b1 = b2 = 0.0f; break;
    }
    bxKG = (double)b0;
    byKG = (double)b1;
    bzKG = (double)b2;
}

inline void evalBfieldTiltedTesla(int sector, double x_cm, double y_cm, double z_cm,
                                  double& bxT, double& byT, double& bzT) {
    double bx, by, bz;
    evalBfieldTiltedKG(sector, x_cm, y_cm, z_cm, bx, by, bz);
    bxT = bx * 0.1;
    byT = by * 0.1;
    bzT = bz * 0.1;
}

// ============================================================================
// PART A: DC KALMAN FILTER (KFitterDoca + RungeKuttaDoca + StateVecsDoca)
// ============================================================================

struct RK4State {
    double x, dxdtx0, dxdty0, dxdq0;
    double y, dydtx0, dydty0, dydq0;
    double tx, dtxdtx0, dtxdty0, dtxdq0;
    double ty, dtydtx0, dtydty0, dtydq0;
};

struct DcState {
    double x, y, z, tx, ty, Q, B, deltaPath;
};

inline void rk4StepJacWithB(double h,
                            const RK4State& sInit, const RK4State& sPrev, double qv,
                            double lastBx, double lastBy, double lastBz,
                            RK4State& sNext) {
    const double tx = sInit.tx + h * sPrev.tx;
    const double ty = sInit.ty + h * sPrev.ty;
    sNext.x = tx;
    sNext.y = ty;

    const double Csq = 1.0 + tx * tx + ty * ty;
    const double C = std::sqrt(Csq);
    const double Ax = C * (ty * (tx * lastBx + lastBz) - (1.0 + tx * tx) * lastBy);
    const double Ay = C * (-tx * (ty * lastBy + lastBz) + (1.0 + ty * ty) * lastBx);
    sNext.tx = qv * Ax;
    sNext.ty = qv * Ay;

    const double dxdtx0 = sInit.dtxdtx0 + h * sPrev.dtxdtx0;
    const double dxdty0 = sInit.dtxdty0 + h * sPrev.dtxdty0;
    const double dxdq0  = sInit.dtxdq0  + h * sPrev.dtxdq0;
    const double dydtx0 = sInit.dtydtx0 + h * sPrev.dtydtx0;
    const double dydty0 = sInit.dtydty0 + h * sPrev.dtydty0;
    const double dydq0  = sInit.dtydq0  + h * sPrev.dtydq0;
    sNext.dxdtx0 = dxdtx0; sNext.dxdty0 = dxdty0; sNext.dxdq0 = dxdq0;
    sNext.dydtx0 = dydtx0; sNext.dydty0 = dydty0; sNext.dydq0 = dydq0;

    const double invCsq = 1.0 / Csq;
    const double dAx_dtx = tx * Ax * invCsq + C * (ty * lastBx - 2.0 * tx * lastBy);
    const double dAx_dty = ty * Ax * invCsq + C * (tx * lastBx + lastBz);
    const double dAy_dtx = tx * Ay * invCsq + C * (-ty * lastBy - lastBz);
    const double dAy_dty = ty * Ay * invCsq + C * (-tx * lastBy + 2.0 * ty * lastBx);

    sNext.dtxdtx0 = qv * (dAx_dtx * dxdtx0 + dAx_dty * dydtx0);
    sNext.dtxdty0 = qv * (dAx_dty * dxdty0 + dAx_dty * dydty0);
    sNext.dtxdq0  = V_RK * Ax + qv * (dAx_dtx * dxdq0 + dAx_dty * dydq0);
    sNext.dtydtx0 = qv * (dAy_dtx * dxdtx0 + dAy_dty * dydtx0);
    sNext.dtydty0 = qv * (dAy_dty * dxdty0 + dAy_dty * dydty0);
    sNext.dtydq0  = V_RK * Ay + qv * (dAy_dtx * dxdq0 + dAy_dty * dydq0);
}

inline void rk4TransportJac(int sector, double h, DcState& vec, double C[25],
                            double& bxCur, double& byCur, double& bzCur) {
    const double qv = vec.Q * V_RK;
    RK4State s0{};
    s0.x = vec.x; s0.y = vec.y; s0.tx = vec.tx; s0.ty = vec.ty;
    s0.dtxdtx0 = 1.0; s0.dtydty0 = 1.0;
    RK4State sNull{};
    RK4State s1, s2, s3, s4;

    // Stage 1: reuse endpoint B from previous step (FSAL-B)
    rk4StepJacWithB(0.0, s0, sNull, qv, bxCur, byCur, bzCur, s1);

    // Stages 2 & 3: both at z + 0.5*h (x,y differ by O(h^2) < 20 um in 2 cm grid -> share midpoint B!)
    double bxm, bym, bzm;
    evalBfieldTiltedTesla(sector, s0.x + 0.5 * h * s1.x, s0.y + 0.5 * h * s1.y, vec.z + 0.5 * h, bxm, bym, bzm);
    rk4StepJacWithB(0.5 * h, s0, s1, qv, bxm, bym, bzm, s2);
    rk4StepJacWithB(0.5 * h, s0, s2, qv, bxm, bym, bzm, s3);

    // Stage 4: evaluate endpoint B at z + h and carry forward to next step's Stage 1!
    double bx, by, bz;
    evalBfieldTiltedTesla(sector, s0.x + h * s3.x, s0.y + h * s3.y, vec.z + h, bx, by, bz);
    rk4StepJacWithB(h, s0, s3, qv, bx, by, bz, s4);
    bxCur = bx; byCur = by; bzCur = bz;

    const double h6 = h * (1.0 / 6.0);
    const double fx      = s0.x  + h6 * (s1.x      + 2.0 * (s2.x      + s3.x)      + s4.x);
    const double fdxdtx0 =         h6 * (s1.dxdtx0 + 2.0 * (s2.dxdtx0 + s3.dxdtx0) + s4.dxdtx0);
    const double fdxdty0 =         h6 * (s1.dxdty0 + 2.0 * (s2.dxdty0 + s3.dxdty0) + s4.dxdty0);
    const double fdxdq0  =         h6 * (s1.dxdq0  + 2.0 * (s2.dxdq0  + s3.dxdq0)  + s4.dxdq0);

    const double fy      = s0.y  + h6 * (s1.y      + 2.0 * (s2.y      + s3.y)      + s4.y);
    const double fdydtx0 =         h6 * (s1.dydtx0 + 2.0 * (s2.dydtx0 + s3.dydtx0) + s4.dydtx0);
    const double fdydty0 =         h6 * (s1.dydty0 + 2.0 * (s2.dydty0 + s3.dydty0) + s4.dydty0);
    const double fdydq0  =         h6 * (s1.dydq0  + 2.0 * (s2.dydq0  + s3.dydq0)  + s4.dydq0);

    const double ftx      = s0.tx + h6 * (s1.tx      + 2.0 * (s2.tx      + s3.tx)      + s4.tx);
    const double fdtxdtx0 = 1.0   + h6 * (s1.dtxdtx0 + 2.0 * (s2.dtxdtx0 + s3.dtxdtx0) + s4.dtxdtx0);
    const double fdtxdty0 =         h6 * (s1.dtxdty0 + 2.0 * (s2.dtxdty0 + s3.dtxdty0) + s4.dtxdty0);
    const double fdtxdq0  =         h6 * (s1.dtxdq0  + 2.0 * (s2.dtxdq0  + s3.dtxdq0)  + s4.dtxdq0);

    const double fty      = s0.ty + h6 * (s1.ty      + 2.0 * (s2.ty      + s3.ty)      + s4.ty);
    const double fdtydtx0 =         h6 * (s1.dtydtx0 + 2.0 * (s2.dtydtx0 + s3.dtydtx0) + s4.dtydtx0);
    const double fdtydty0 = 1.0   + h6 * (s1.dtydty0 + 2.0 * (s2.dtydty0 + s3.dtydty0) + s4.dtydty0);
    const double fdtydq0  =         h6 * (s1.dtydq0  + 2.0 * (s2.dtydq0  + s3.dtydq0)  + s4.dtydq0);

    vec.x = fx; vec.y = fy; vec.tx = ftx; vec.ty = fty;
    vec.z += h;
    vec.B = std::sqrt(bx * bx + by * by + bz * bz);
    const double dx = s0.x - fx, dy = s0.y - fy;
    vec.deltaPath += std::sqrt(dx * dx + dy * dy + h * h);

    double T[25];
    for (int j = 0; j < 5; ++j) {
        const double c2 = C[10 + j], c3 = C[15 + j], c4 = C[20 + j];
        T[0  + j] = C[0 + j] + fdxdtx0 * c2 + fdxdty0 * c3 + fdxdq0 * c4;
        T[5  + j] = C[5 + j] + fdydtx0 * c2 + fdydty0 * c3 + fdydq0 * c4;
        T[10 + j] =            fdtxdtx0 * c2 + fdtxdty0 * c3 + fdtxdq0 * c4;
        T[15 + j] =            fdtydtx0 * c2 + fdtydty0 * c3 + fdtydq0 * c4;
        T[20 + j] = c4;
    }
    for (int i = 0; i < 4; ++i) {
        const double t0 = T[5*i + 0], t1 = T[5*i + 1], t2 = T[5*i + 2], t3 = T[5*i + 3], t4 = T[5*i + 4];
        C[5*i + 0] = t0 + t2 * fdxdtx0 + t3 * fdxdty0 + t4 * fdxdq0;
        C[5*i + 1] = t1 + t2 * fdydtx0 + t3 * fdydty0 + t4 * fdydq0;
        C[5*i + 2] =      t2 * fdtxdtx0 + t3 * fdtxdty0 + t4 * fdtxdq0;
        C[5*i + 3] =      t2 * fdtydtx0 + t3 * fdtydty0 + t4 * fdtydq0;
        C[5*i + 4] = t4;
    }
    {
        const double t0 = T[20], t1 = T[21], t2 = T[22], t3 = T[23], t4 = T[24];
        C[20] = t0 + t2 * fdxdtx0 + t3 * fdxdty0 + t4 * fdxdq0;
        C[21] = t1 + t2 * fdydtx0 + t3 * fdydty0 + t4 * fdydq0;
        C[22] =      t2 * fdtxdtx0 + t3 * fdtxdty0 + t4 * fdtxdq0;
        C[23] =      t2 * fdtydtx0 + t3 * fdtydty0 + t4 * fdtydq0;
        C[24] = t4;
    }
}

inline double getX0(double z, const double* dcZ) {
    constexpr double tol = 0.01;
    for (int i = 1; i < 12; i += 2) {
        if (z >= dcZ[i] - tol && z <= dcZ[i + 1] + tol) {
            return ARGON_RADLEN;
        }
    }
    return AIR_RADLEN;
}

inline void transportPlane(int sector, double zStart, double zTarget,
                           const DcState& iVec, const double iCov[25],
                           double beta, double initStepSize, const double* dcZ,
                           DcState& fVec, double fCov[25]) {
    double stepSize = initStepSize;
    fVec = iVec;
    fVec.deltaPath = 0.0;
    std::memcpy(fCov, iCov, 25 * sizeof(double));
    double z = zStart;
    double BatMeas = iVec.B;
    const double dir = (zTarget > zStart) ? 1.0 : ((zTarget < zStart) ? -1.0 : 0.0);
    if (dir == 0.0) return;

    const double p = std::abs(1.0 / iVec.Q);
    const double useBeta = (beta > 1.0 || beta <= 0.0) ? 1.0 : beta;
    const double invBetaCP = 0.0136 / (useBeta * C_LIGHT * p);

    const double airMax = (gDcAirStep > stepSize) ? gDcAirStep : stepSize;
    double bxCur, byCur, bzCur;
    evalBfieldTiltedTesla(sector, fVec.x, fVec.y, fVec.z, bxCur, byCur, bzCur);
    while (dir * z < dir * zTarget) {
        z = fVec.z;
        const double tx = fVec.tx;
        const double ty = fVec.ty;
        const double X0 = getX0(z, dcZ);
        double useStep = stepSize;
        if (X0 == AIR_RADLEN && airMax > stepSize) {
            const double bMag = std::sqrt(bxCur * bxCur + byCur * byCur + bzCur * bzCur);
            const double qB = std::abs(fVec.Q) * bMag;
            double adapt = (qB > 1e-6) ? (1.0 / qB) : airMax;
            if (adapt > airMax) adapt = airMax;
            if (adapt < stepSize) adapt = stepSize;
            useStep = adapt;
        }
        double s = dir * useStep;
        if (X0 == AIR_RADLEN && airMax > stepSize) {
            // Clamp strictly INTO next Argon chamber entry boundary (+1e-4) so next step gets ARGON_RADLEN!
            double lim = zTarget;
            if (dir > 0.0) {
                for (int i = 1; i <= 11; i += 2) {
                    const double b = dcZ[i] - 0.01 + 1e-4;
                    if (b > z + 1e-6 && b < lim) { lim = b; break; }
                }
                if (z + s > lim) s = lim - z;
            } else {
                for (int i = 12; i >= 2; i -= 2) {
                    const double b = dcZ[i] + 0.01 - 1e-4;
                    if (b < z - 1e-6 && b > lim) { lim = b; break; }
                }
                if (z + s < lim) s = lim - z;
            }
        } else if (dir * (z + s) > dir * zTarget) {
            s = dir * std::abs(zTarget - z);
        }
        rk4TransportJac(sector, s, fVec, fCov, bxCur, byCur, bzCur);

        const double absS = std::abs(s);
        if (absS > 0.0) {
            const double t_ov_X0 = absS / X0;
            const double logArg = (X0 == AIR_RADLEN && absS > stepSize) ? (stepSize / X0) : t_ov_X0;
            const double sctRMS = invBetaCP * std::sqrt(t_ov_X0) * (1.0 + 0.038 * std::log(logArg));
            const double sct2 = sctRMS * sctRMS;
            const double onePlusT2 = 1.0 + tx * tx + ty * ty;
            const double fac = onePlusT2 * sct2;
            fCov[12] += (1.0 + tx * tx) * fac;
            fCov[13] += (tx * ty) * fac;
            fCov[17] += (tx * ty) * fac;
            fCov[18] += (1.0 + ty * ty) * fac;
        }
        if (absS >= 0.5 * stepSize && std::abs(fVec.B - BatMeas) < 0.0001) {
            stepSize *= 2.0;
        }
        BatMeas = fVec.B;
        if (dir * fVec.z >= dir * zTarget - 1e-12) break;
    }
}

inline bool shermanMorrisonFilter(double h0, double h1, double V, double C[25], double K[5]) {
    const double u0 = C[0]  * h0 + C[1]  * h1;
    const double u1 = C[5]  * h0 + C[6]  * h1;
    const double u2 = C[10] * h0 + C[11] * h1;
    const double u3 = C[15] * h0 + C[16] * h1;
    const double u4 = C[20] * h0 + C[21] * h1;

    const double v0 = h0 * C[0] + h1 * C[5];
    const double v1 = h0 * C[1] + h1 * C[6];
    const double v2 = h0 * C[2] + h1 * C[7];
    const double v3 = h0 * C[3] + h1 * C[8];
    const double v4 = h0 * C[4] + h1 * C[9];

    const double denom = V + h0 * u0 + h1 * u1;
    if (!std::isfinite(denom) || std::abs(denom) < 1e-30) return false;
    const double invDen = 1.0 / denom;

    K[0] = u0 * invDen; K[1] = u1 * invDen; K[2] = u2 * invDen; K[3] = u3 * invDen; K[4] = u4 * invDen;
    for (int i = 0; i < 5; ++i) {
        const double ki = K[i];
        C[5*i + 0] -= ki * v0;
        C[5*i + 1] -= ki * v1;
        C[5*i + 2] -= ki * v2;
        C[5*i + 3] -= ki * v3;
        C[5*i + 4] -= ki * v4;
    }
    return true;
}

inline void rk4StepNoJacWithB(double h,
                              const double s0[4], const double sp[4], double qv,
                              double bx, double by, double bz, double sn[4]) {
    const double tx = s0[2] + h * sp[2];
    const double ty = s0[3] + h * sp[3];
    sn[0] = tx;
    sn[1] = ty;
    const double C = std::sqrt(1.0 + tx * tx + ty * ty);
    sn[2] = qv * C * (ty * (tx * bx + bz) - (1.0 + tx * tx) * by);
    sn[3] = qv * C * (-tx * (ty * by + bz) + (1.0 + ty * ty) * bx);
}

inline void swimToZNative(int sector, double z0, double initStepSize, DcState& vec) {
    double stepSize = initStepSize;
    double bx, by, bz;
    evalBfieldTiltedTesla(sector, vec.x, vec.y, vec.z, bx, by, bz);
    vec.B = std::sqrt(bx * bx + by * by + bz * bz);
    const double travelSign = (z0 > vec.z) ? 1.0 : ((z0 < vec.z) ? -1.0 : 0.0);
    if (travelSign == 0.0) return;
    double BatMeas = 0.0;
    const double qv = vec.Q * V_RK;
    const double sNull[4] = {0, 0, 0, 0};

    const double airMaxSw = (gDcAirStep > stepSize) ? gDcAirStep : stepSize;
    while (travelSign * vec.z < travelSign * z0) {
        double useSw = stepSize;
        if (airMaxSw > stepSize) {
            const double bMag = std::sqrt(bx * bx + by * by + bz * bz);
            const double qB = std::abs(vec.Q) * bMag;
            double adapt = (qB > 1e-6) ? (1.0 / qB) : airMaxSw;
            if (adapt > airMaxSw) adapt = airMaxSw;
            if (adapt < stepSize) adapt = stepSize;
            useSw = adapt;
        }
        double s = travelSign * useSw;
        if (travelSign * (vec.z + s) > travelSign * z0) s = travelSign * std::abs(z0 - vec.z);
        double s0[4] = {vec.x, vec.y, vec.tx, vec.ty};
        double s1[4], s2[4], s3[4], s4[4];
        rk4StepNoJacWithB(0.0, s0, sNull, qv, bx, by, bz, s1);
        double bxm, bym, bzm;
        evalBfieldTiltedTesla(sector, s0[0] + 0.5 * s * s1[0], s0[1] + 0.5 * s * s1[1], vec.z + 0.5 * s, bxm, bym, bzm);
        rk4StepNoJacWithB(0.5 * s, s0, s1, qv, bxm, bym, bzm, s2);
        rk4StepNoJacWithB(0.5 * s, s0, s2, qv, bxm, bym, bzm, s3);
        evalBfieldTiltedTesla(sector, s0[0] + s * s3[0], s0[1] + s * s3[1], vec.z + s, bx, by, bz);
        rk4StepNoJacWithB(s, s0, s3, qv, bx, by, bz, s4);
        const double h6 = s * (1.0 / 6.0);
        vec.z  += s;
        vec.x  += h6 * (s1[0] + 2.0 * (s2[0] + s3[0]) + s4[0]);
        vec.y  += h6 * (s1[1] + 2.0 * (s2[1] + s3[1]) + s4[1]);
        vec.tx += h6 * (s1[2] + 2.0 * (s2[2] + s3[2]) + s4[2]);
        vec.ty += h6 * (s1[3] + 2.0 * (s2[3] + s3[3]) + s4[3]);
        vec.B = std::sqrt(bx * bx + by * by + bz * bz);
        const double dx = s0[0] - vec.x, dy = s0[1] - vec.y;
        vec.deltaPath += std::sqrt(dx * dx + dy * dy + s * s);
        if (std::abs(vec.B - BatMeas) < 0.0001) stepSize *= 2.0;
        BatMeas = vec.B;
        if (travelSign * vec.z >= travelSign * z0 - 1e-12) break;
    }
}

// ============================================================================
// PART B: DORMAND-PRINCE 5(4) FSAL SWIMMER (CVT + DC + Trajectory + BeamLine)
// ============================================================================
// Modes:
//   1 = PLANE (n·r - d = 0)  [lab if sector==0, tilted sector if sector in 1..6]
//   2 = GENCYL (axis p1->p2, radius R)
//   3 = SPHERE (|r| - R = 0, stops when |r| > R)
//   4 = BEAMLINE (DOCA to vertical line (xB, yB) with z < 2.0 m)

struct SurfSpec {
    int mode;
    int sector; // 0 = lab, 1..6 = tilted sector
    double p0, p1, p2; // plane: nx,ny,nz; cyl: p1x,p1y,p1z; beamline: xB,yB,0
    double p3, p4, p5; // plane: d;        cyl: ax,ay,az (unit axis)
    double p6;         // cyl/sphere: radius
};

inline double evalSurfaceDeriv(const SurfSpec& sp, const double u[6]) {
    if (sp.mode == 1) {
        return sp.p0 * u[3] + sp.p1 * u[4] + sp.p2 * u[5];
    } else if (sp.mode == 2) {
        const double wx = u[0] - sp.p0, wy = u[1] - sp.p1, wz = u[2] - sp.p2;
        const double proj = wx * sp.p3 + wy * sp.p4 + wz * sp.p5;
        const double dx = wx - proj * sp.p3, dy = wy - proj * sp.p4, dz = wz - proj * sp.p5;
        const double rho = std::sqrt(dx * dx + dy * dy + dz * dz);
        return (rho > 1e-12) ? ((dx * u[3] + dy * u[4] + dz * u[5]) / rho) : 0.0;
    }
    return 0.0;
}

inline double evalSurface(const SurfSpec& sp, const double u[6]) {
    switch (sp.mode) {
        case 1: // PLANE: nx*x + ny*y + nz*z - d
            return sp.p0 * u[0] + sp.p1 * u[1] + sp.p2 * u[2] - sp.p3;
        case 2: { // GENCYL: |w - (w·a)a| - R
            const double wx = u[0] - sp.p0;
            const double wy = u[1] - sp.p1;
            const double wz = u[2] - sp.p2;
            const double proj = wx * sp.p3 + wy * sp.p4 + wz * sp.p5;
            const double dx = wx - proj * sp.p3;
            const double dy = wy - proj * sp.p4;
            const double dz = wz - proj * sp.p5;
            return std::sqrt(dx * dx + dy * dy + dz * dz) - sp.p6;
        }
        case 3: // SPHERE: |r| - R
            return std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]) - sp.p6;
        case 4: // BEAMLINE derivative: (x - xB)*tx + (y - yB)*ty (0 at min transverse r)
            return (u[0] - sp.p0) * u[3] + (u[1] - sp.p1) * u[4];
        case 5: // CYL_OUT: rho - R (stops immediately when rho > R)
            return std::sqrt(u[0] * u[0] + u[1] * u[1]) - sp.p6;
        default:
            return 0.0;
    }
}

inline void evalLorentzDeriv(int sector, double alpha, const double u[6], double du[6],
                             double& bxKG, double& byKG, double& bzKG) {
    if (alpha == 0.0) {
        bxKG = byKG = bzKG = 0.0;
        du[0] = u[3]; du[1] = u[4]; du[2] = u[5];
        du[3] = 0.0;  du[4] = 0.0;  du[5] = 0.0;
        return;
    }
    if (sector == 0) {
        evalCompositeLabKG(u[0] * 100.0, u[1] * 100.0, u[2] * 100.0, bxKG, byKG, bzKG);
    } else {
        evalBfieldTiltedKG(sector, u[0] * 100.0, u[1] * 100.0, u[2] * 100.0, bxKG, byKG, bzKG);
    }
    const double aT = alpha * 0.1; // kG -> T
    du[0] = u[3];
    du[1] = u[4];
    du[2] = u[5];
    du[3] = aT * (u[4] * bzKG - u[5] * byKG);
    du[4] = aT * (u[5] * bxKG - u[3] * bzKG);
    du[5] = aT * (u[3] * byKG - u[4] * bxKG);
}

inline double bCrossTNormKG(double bxKG, double byKG, double bzKG, const double u[6]) {
    const double cx = byKG * u[5] - bzKG * u[4];
    const double cy = bzKG * u[3] - bxKG * u[5];
    const double cz = bxKG * u[4] - byKG * u[3];
    return std::sqrt(cx * cx + cy * cy + cz * cz);
}

inline void rk4SingleStep(int sector, double alpha, double h, const double u0[6],
                          double uOut[6], double& bdlAddTcm, bool needBdl) {
    double k1[6], k2[6], k3[6], k4[6], ut[6];
    double bx1, by1, bz1, bx2, by2, bz2, bx3, by3, bz3, bx4, by4, bz4;
    evalLorentzDeriv(sector, alpha, u0, k1, bx1, by1, bz1);
    const double h2 = 0.5 * h;
    for (int i = 0; i < 6; ++i) ut[i] = u0[i] + h2 * k1[i];
    evalLorentzDeriv(sector, alpha, ut, k2, bx2, by2, bz2);
    for (int i = 0; i < 6; ++i) ut[i] = u0[i] + h2 * k2[i];
    evalLorentzDeriv(sector, alpha, ut, k3, bx3, by3, bz3);
    for (int i = 0; i < 6; ++i) ut[i] = u0[i] + h * k3[i];
    evalLorentzDeriv(sector, alpha, ut, k4, bx4, by4, bz4);
    const double h6 = h * (1.0 / 6.0);
    for (int i = 0; i < 6; ++i) uOut[i] = u0[i] + h6 * (k1[i] + 2.0 * (k2[i] + k3[i]) + k4[i]);
    if (needBdl) {
        // Matches Bxdl.accumulate: midpoint B cross (uOut - u0) * 10 (kG*m -> T*cm)
        double bxM, byM, bzM;
        double mx = 50.0 * (u0[0] + uOut[0]), my = 50.0 * (u0[1] + uOut[1]), mz = 50.0 * (u0[2] + uOut[2]);
        if (sector == 0) evalCompositeLabKG(mx, my, mz, bxM, byM, bzM);
        else             evalBfieldTiltedKG(sector, mx, my, mz, bxM, byM, bzM);
        const double drx = uOut[0] - u0[0], dry = uOut[1] - u0[1], drz = uOut[2] - u0[2];
        const double cx = byM * drz - bzM * dry;
        const double cy = bzM * drx - bxM * drz;
        const double cz = bxM * dry - byM * drx;
        bdlAddTcm = 10.0 * std::sqrt(cx * cx + cy * cy + cz * cz);
    } else {
        bdlAddTcm = 0.0;
    }
}

// Evaluate cubic Hermite interpolation at theta in [0, 1]
inline void hermiteEval(const double ua[6], const double fa[6],
                        const double ub[6], const double fb[6],
                        double h, double th, double out[6]) {
    const double th2 = th * th;
    const double th3 = th2 * th;
    const double h00 = 2.0 * th3 - 3.0 * th2 + 1.0;
    const double h10 = (th3 - 2.0 * th2 + th) * h;
    const double h01 = -2.0 * th3 + 3.0 * th2;
    const double h11 = (th3 - th2) * h;
    for (int i = 0; i < 6; ++i) {
        out[i] = h00 * ua[i] + h10 * fa[i] + h01 * ub[i] + h11 * fb[i];
    }
}

// Dormand-Prince 5(4) FSAL adaptive swim to surface
// Returns: 0 = crossed surface accurately, 1 = reached sMax without crossing, -1 = failed/unphysical
int dp54SwimSurface(int charge, double pTot, const double uInit[6],
                    const SurfSpec& sp, double accuracy_m, double sMax_m,
                    double initStep_m, bool needBdl, bool requireCross,
                    double out8[8]) {
    if (pTot < 5e-5) return -1;
    const double alpha = (charge == 0) ? 0.0 : (SWIM_ALPHA_C * (double)charge / pTot);

    double u[6];
    std::memcpy(u, uInit, 6 * sizeof(double));
    double s = 0.0;
    double iBdlTcm = 0.0;

    // Immediate hit check (for mode 1/2 take at least one tiny step if starting on surface, matching stock Swimmer)
    double fCur = evalSurface(sp, u);
    if (sp.mode == 3 || sp.mode == 5) {
        if (fCur > 0.0) {
            out8[0]=u[0]*100.0; out8[1]=u[1]*100.0; out8[2]=u[2]*100.0;
            out8[3]=u[3]*pTot;  out8[4]=u[4]*pTot;  out8[5]=u[5]*pTot;
            out8[6]=0.0; out8[7]=0.0;
            return 0;
        }
    } else if (sp.mode == 4) {
        // Beamline: if already inside z < 2.0 and moving away (fCur >= 0), stop right here
        if (u[2] < 2.0 && fCur >= 0.0) {
            out8[0]=u[0]*100.0; out8[1]=u[1]*100.0; out8[2]=u[2]*100.0;
            out8[3]=u[3]*pTot;  out8[4]=u[4]*pTot;  out8[5]=u[5]*pTot;
            out8[6]=0.0; out8[7]=0.0;
            return 0;
        }
    }

    // Neutral particle analytical fast path (exact straight line!)
    if (charge == 0) {
        double sHit = -1.0;
        if (sp.mode == 1) {
            double denom = sp.p0 * u[3] + sp.p1 * u[4] + sp.p2 * u[5];
            if (std::abs(denom) > 1e-12) {
                double t = -fCur / denom;
                if (t >= 0.0 && t <= sMax_m) sHit = t;
            }
        } else if (sp.mode == 4) {
            double denom = u[3] * u[3] + u[4] * u[4];
            if (denom > 1e-12) {
                double t = -fCur / denom;
                if (t >= 0.0 && t <= sMax_m) sHit = t;
            }
        }
        if (sHit >= 0.0) {
            out8[0]=(u[0]+sHit*u[3])*100.0; out8[1]=(u[1]+sHit*u[4])*100.0; out8[2]=(u[2]+sHit*u[5])*100.0;
            out8[3]=u[3]*pTot; out8[4]=u[4]*pTot; out8[5]=u[5]*pTot;
            out8[6]=sHit*100.0; out8[7]=0.0;
            return 0;
        }
        if (sp.mode == 1 && requireCross) return 1;
    }

    // Dormand-Prince 5(4) Butcher coefficients
    constexpr double a21 = 1.0/5.0;
    constexpr double a31 = 3.0/40.0,       a32 = 9.0/40.0;
    constexpr double a41 = 44.0/45.0,      a42 = -56.0/15.0,      a43 = 32.0/9.0;
    constexpr double a51 = 19372.0/6561.0, a52 = -25360.0/2187.0, a53 = 64448.0/6561.0, a54 = -212.0/729.0;
    constexpr double a61 = 9017.0/3168.0,  a62 = -355.0/33.0,     a63 = 46732.0/5247.0, a64 = 49.0/176.0,    a65 = -5103.0/18656.0;
    constexpr double b1  = 35.0/384.0,     b3  = 500.0/1113.0,    b4  = 125.0/192.0,    b5  = -2187.0/6784.0, b6 = 11.0/84.0;
    // Error coefficients (b_i - b*_i)
    constexpr double e1  = 71.0/57600.0,   e3  = -71.0/16695.0,   e4  = 71.0/1920.0,    e5  = -17253.0/339200.0, e6 = 22.0/525.0, e7 = -1.0/40.0;

    const double tolScale = (gDp54TolScale > 0.1) ? gDp54TolScale : 1.0;
    // Safe mode-aware max step so we NEVER jump across a CVT cylinder or beamline z=2 boundary!
    double hMax = (sp.mode == 1 && !needBdl) ? 0.06 : 0.09;
    if (sp.mode == 2) {
        hMax = std::min(0.06, std::max(0.01, 0.35 * sp.p6));
    } else if (sp.mode == 4) {
        hMax = 0.05;
    } else if (sp.mode == 3 || sp.mode == 5) {
        hMax = std::min(0.08, std::max(0.015, 0.40 * sp.p6));
    }
    double h = std::min(hMax, std::max(initStep_m, 0.01));
    if (sp.mode == 2 || sp.mode == 1) {
        double dEst = std::abs(fCur);
        if (dEst <= accuracy_m) h = std::max(initStep_m, 0.0005);
        else if (dEst < h) h = std::max(0.0005, dEst);
    }
    const double hMin = 1e-6;
    const double tolPos = 2e-6 * tolScale;
    const double tolDir = 5e-6 * tolScale;

    double k1[6], k2[6], k3[6], k4[6], k5[6], k6[6], k7[6];
    double uNext[6], ut[6];
    double bx1, by1, bz1, bxTmp, byTmp, bzTmp, bx7, by7, bz7;
    evalLorentzDeriv(sp.sector, alpha, u, k1, bx1, by1, bz1);

    int nSteps = 0;
    constexpr int MAX_STEPS = 6000;
    bool beamWasBelow2 = (u[2] < 2.0);
    double beamMinR2 = beamWasBelow2
        ? ((u[0] - sp.p0)*(u[0] - sp.p0) + (u[1] - sp.p1)*(u[1] - sp.p1))
        : 1e30;

    while (s < sMax_m && nSteps < MAX_STEPS) {
        if (sp.mode == 4 && !beamWasBelow2 && u[2] >= 2.0 && u[2] < 2.15) {
            if (h > 0.015) h = 0.015;
        }
        if (s + h > sMax_m) h = sMax_m - s;
        if (h <= 0.0) break;

        for (int i = 0; i < 6; ++i) ut[i] = u[i] + h * (a21 * k1[i]);
        evalLorentzDeriv(sp.sector, alpha, ut, k2, bxTmp, byTmp, bzTmp);

        for (int i = 0; i < 6; ++i) ut[i] = u[i] + h * (a31 * k1[i] + a32 * k2[i]);
        evalLorentzDeriv(sp.sector, alpha, ut, k3, bxTmp, byTmp, bzTmp);

        for (int i = 0; i < 6; ++i) ut[i] = u[i] + h * (a41 * k1[i] + a42 * k2[i] + a43 * k3[i]);
        evalLorentzDeriv(sp.sector, alpha, ut, k4, bxTmp, byTmp, bzTmp);

        for (int i = 0; i < 6; ++i) ut[i] = u[i] + h * (a51 * k1[i] + a52 * k2[i] + a53 * k3[i] + a54 * k4[i]);
        evalLorentzDeriv(sp.sector, alpha, ut, k5, bxTmp, byTmp, bzTmp);

        for (int i = 0; i < 6; ++i) ut[i] = u[i] + h * (a61 * k1[i] + a62 * k2[i] + a63 * k3[i] + a64 * k4[i] + a65 * k5[i]);
        evalLorentzDeriv(sp.sector, alpha, ut, k6, bxTmp, byTmp, bzTmp);

        for (int i = 0; i < 6; ++i) uNext[i] = u[i] + h * (b1 * k1[i] + b3 * k3[i] + b4 * k4[i] + b5 * k5[i] + b6 * k6[i]);
        evalLorentzDeriv(sp.sector, alpha, uNext, k7, bx7, by7, bz7);

        // Error norm
        double errMax = 0.0;
        for (int i = 0; i < 3; ++i) {
            double e = std::abs(h * (e1*k1[i] + e3*k3[i] + e4*k4[i] + e5*k5[i] + e6*k6[i] + e7*k7[i])) / tolPos;
            if (e > errMax) errMax = e;
        }
        for (int i = 3; i < 6; ++i) {
            double e = std::abs(h * (e1*k1[i] + e3*k3[i] + e4*k4[i] + e5*k5[i] + e6*k6[i] + e7*k7[i])) / tolDir;
            if (e > errMax) errMax = e;
        }

        if (errMax > 1.0 && h > hMin) {
            double fac = std::max(0.2, 0.9 * std::pow(errMax, -0.2));
            h = std::max(hMin, h * fac);
            continue;
        }

        // Step accepted! Check surface crossing between u and uNext
        nSteps++;
        double fNext = evalSurface(sp, uNext);
        bool crossed = false;
        double bracketHi = 1.0;
        double fBracketHi = fNext;
        if (sp.mode == 1 || sp.mode == 2) {
            if ((fCur * fNext <= 0.0) || (std::abs(fNext) <= accuracy_m)) {
                crossed = true;
            } else {
                // Check for BOTH inward-grazing (perigee, fCur>0, fNext>0) AND outward-grazing (apogee, fCur<0, fNext<0)!
                double df0 = evalSurfaceDeriv(sp, u);
                double df1 = evalSurfaceDeriv(sp, uNext);
                if ((fCur < 0.0 && fNext < 0.0 && df0 > 0.0 && df1 < 0.0) ||
                    (fCur > 0.0 && fNext > 0.0 && df0 < 0.0 && df1 > 0.0)) {
                    // Find extremum theta* in (0, 1) via bisection on df/ds = 0
                    double elo = 0.0, ehi = 1.0, uExt[6];
                    for (int eit = 0; eit < 14; ++eit) {
                        double em = 0.5 * (elo + ehi);
                        hermiteEval(u, k1, uNext, k7, h, em, uExt);
                        double dfm = evalSurfaceDeriv(sp, uExt);
                        if ((df0 > 0.0) ? (dfm > 0.0) : (dfm < 0.0)) elo = em; else ehi = em;
                    }
                    double thExt = 0.5 * (elo + ehi);
                    hermiteEval(u, k1, uNext, k7, h, thExt, uExt);
                    double fExt = evalSurface(sp, uExt);
                    if ((fCur < 0.0 && fExt >= -accuracy_m) || (fCur > 0.0 && fExt <= accuracy_m)) {
                        crossed = true;
                        bracketHi = thExt;
                        fBracketHi = fExt;
                    }
                }
            }
        } else if (sp.mode == 3 || sp.mode == 5) {
            crossed = (fNext >= 0.0);
        } else if (sp.mode == 4) {
            // Beamline DOCA check strictly once z < 2.0 (matches BeamLineSwimStopper exact semantics)
            double r2Next = (uNext[0] - sp.p0)*(uNext[0] - sp.p0) + (uNext[1] - sp.p1)*(uNext[1] - sp.p1);
            if (uNext[2] < 2.0) {
                if (beamWasBelow2) {
                    if ((fCur <= 0.0 && fNext >= 0.0) || (r2Next > beamMinR2)) {
                        crossed = true;
                    } else if (r2Next < beamMinR2) {
                        beamMinR2 = r2Next;
                    }
                } else {
                    beamWasBelow2 = true;
                    beamMinR2 = r2Next;
                }
            }
        }

        if (crossed) {
            // Refine crossing using cubic Hermite on [0, bracketHi] + exact RK4 polish
            double lo = 0.0, hi = bracketHi;
            double flo = fCur, fhi = fBracketHi;
            double uMid[6];
            if (sp.mode == 4 && flo >= 0.0 && fhi >= 0.0) {
                // Already moving away from beamline at start of step
                lo = 0.0; hi = 0.0;
            } else if (sp.mode == 4 && flo * fhi > 0.0) {
                // Min r^2 search on [0, 1] via derivative sign
                for (int it = 0; it < 18; ++it) {
                    double m = 0.5 * (lo + hi);
                    hermiteEval(u, k1, uNext, k7, h, m, uMid);
                    double fm = evalSurface(sp, uMid);
                    if (fm < 0.0) lo = m; else hi = m;
                }
            } else if ((sp.mode == 1 || sp.mode == 2) && flo * fhi > 0.0) {
                // Grazing hit: extremum at bracketHi is within accuracy_m without sign change
                lo = hi = bracketHi;
            } else {
                for (int it = 0; it < 18; ++it) {
                    // Secant/bisection hybrid
                    double m = 0.5 * (lo + hi);
                    if (std::abs(fhi - flo) > 1e-14) {
                        double sec = lo - flo * (hi - lo) / (fhi - flo);
                        if (sec > lo + 0.05*(hi - lo) && sec < hi - 0.05*(hi - lo)) m = sec;
                    }
                    hermiteEval(u, k1, uNext, k7, h, m, uMid);
                    double fm = evalSurface(sp, uMid);
                    if (std::abs(fm) <= 1e-8) { lo = hi = m; break; }
                    if (flo * fm <= 0.0) { hi = m; fhi = fm; }
                    else                 { lo = m; flo = fm; }
                }
            }
            double thStar = 0.5 * (lo + hi);
            double ds = thStar * h;
            double uHit[6];
            double bdlAdd = 0.0;
            if (ds > 1e-12) {
                rk4SingleStep(sp.sector, alpha, ds, u, uHit, bdlAdd, needBdl);
            } else {
                std::memcpy(uHit, u, 6 * sizeof(double));
            }
            s += ds;
            iBdlTcm += bdlAdd;

            // 1-2 Newton-RK4 polish steps for plane/cylinder/sphere to guarantee < accuracy_m
            if (sp.mode == 1 || sp.mode == 2 || sp.mode == 3 || sp.mode == 5) {
                for (int pit = 0; pit < 3; ++pit) {
                    double fh = evalSurface(sp, uHit);
                    if (std::abs(fh) <= accuracy_m) break;
                    double dfds = 0.0;
                    if (sp.mode == 1) {
                        dfds = sp.p0 * uHit[3] + sp.p1 * uHit[4] + sp.p2 * uHit[5];
                    } else if (sp.mode == 2) {
                        double wx = uHit[0]-sp.p0, wy = uHit[1]-sp.p1, wz = uHit[2]-sp.p2;
                        double proj = wx*sp.p3 + wy*sp.p4 + wz*sp.p5;
                        double dx = wx - proj*sp.p3, dy = wy - proj*sp.p4, dz = wz - proj*sp.p5;
                        double rho = std::sqrt(dx*dx + dy*dy + dz*dz);
                        if (rho > 1e-12) dfds = (dx*uHit[3] + dy*uHit[4] + dz*uHit[5]) / rho;
                    } else if (sp.mode == 3) {
                        double r = std::sqrt(uHit[0]*uHit[0] + uHit[1]*uHit[1] + uHit[2]*uHit[2]);
                        if (r > 1e-12) dfds = (uHit[0]*uHit[3] + uHit[1]*uHit[4] + uHit[2]*uHit[5]) / r;
                    } else if (sp.mode == 5) {
                        double rho = std::sqrt(uHit[0]*uHit[0] + uHit[1]*uHit[1]);
                        if (rho > 1e-12) dfds = (uHit[0]*uHit[3] + uHit[1]*uHit[4]) / rho;
                    }
                    if (std::abs(dfds) < 1e-8) break;
                    double corr = -fh / dfds;
                    if (std::abs(corr) > 0.5 * h) break;
                    double uPol[6], bPol = 0.0;
                    rk4SingleStep(sp.sector, alpha, corr, uHit, uPol, bPol, needBdl);
                    std::memcpy(uHit, uPol, 6 * sizeof(double));
                    s += corr;
                    if (corr >= 0.0) iBdlTcm += bPol; else iBdlTcm -= bPol;
                }
            }

            // Stock BeamLineSwimStopper uses stepSize=0.0005m and stops on the first step where r > min (~0.5mm past DOCA)
            if (sp.mode == 4 && initStep_m > 0.0) {
                double uPost[6], bPost = 0.0;
                rk4SingleStep(sp.sector, alpha, initStep_m, uHit, uPost, bPost, needBdl);
                std::memcpy(uHit, uPost, 6 * sizeof(double));
                s += initStep_m;
                iBdlTcm += bPost;
            }
            // Renormalize direction unit vector cleanly
            double tnorm = std::sqrt(uHit[3]*uHit[3] + uHit[4]*uHit[4] + uHit[5]*uHit[5]);
            if (tnorm > 0.0) {
                double invT = 1.0 / tnorm;
                uHit[3] *= invT; uHit[4] *= invT; uHit[5] *= invT;
            }
            out8[0] = uHit[0] * 100.0;
            out8[1] = uHit[1] * 100.0;
            out8[2] = uHit[2] * 100.0;
            out8[3] = uHit[3] * pTot;
            out8[4] = uHit[4] * pTot;
            out8[5] = uHit[5] * pTot;
            out8[6] = s * 100.0;
            out8[7] = iBdlTcm;
            return 0;
        }

        // Accumulate iBdl over full accepted step (trapezoidal/midpoint using already-evaluated endpoints + midpoint!)
        if (needBdl && alpha != 0.0) {
            double bxM, byM, bzM;
            double mx = 50.0 * (u[0] + uNext[0]), my = 50.0 * (u[1] + uNext[1]), mz = 50.0 * (u[2] + uNext[2]);
            if (sp.sector == 0) evalCompositeLabKG(mx, my, mz, bxM, byM, bzM);
            else                evalBfieldTiltedKG(sp.sector, mx, my, mz, bxM, byM, bzM);
            const double drx = uNext[0] - u[0], dry = uNext[1] - u[1], drz = uNext[2] - u[2];
            const double cx = byM * drz - bzM * dry;
            const double cy = bzM * drx - bxM * drz;
            const double cz = bxM * dry - byM * drx;
            iBdlTcm += 10.0 * std::sqrt(cx * cx + cy * cy + cz * cz);
        }

        // Advance state using FSAL (k7 becomes next k1!)
        std::memcpy(u, uNext, 6 * sizeof(double));
        std::memcpy(k1, k7, 6 * sizeof(double));
        bx1 = bx7; by1 = by7; bz1 = bz7;
        s += h;
        fCur = fNext;

        // Grow/shrink next step
        double fac = (errMax > 1e-10) ? std::min(4.0, std::max(0.25, 0.9 * std::pow(errMax, -0.2))) : 4.0;
        h = std::min(hMax, std::max(hMin, h * fac));
        // Don't overshoot small remaining distance to plane/cyl too wildly when close
        if ((sp.mode == 1 || sp.mode == 2) && std::abs(fCur) < h && std::abs(fCur) > 0.005) {
            // Allow modest overshoot so we cross cleanly in 1 step
            h = std::min(h, 1.5 * std::abs(fCur));
        }
    }

    // Reached sMax without crossing
    if (requireCross) return 1;
    double tnorm = std::sqrt(u[3]*u[3] + u[4]*u[4] + u[5]*u[5]);
    if (tnorm > 0.0) { double invT = 1.0 / tnorm; u[3] *= invT; u[4] *= invT; u[5] *= invT; }
    out8[0] = u[0] * 100.0;
    out8[1] = u[1] * 100.0;
    out8[2] = u[2] * 100.0;
    out8[3] = u[3] * pTot;
    out8[4] = u[4] * pTot;
    out8[5] = u[5] * pTot;
    out8[6] = s * 100.0;
    out8[7] = iBdlTcm;
    return 1;
}

} // namespace

extern "C" {

JNIEXPORT void JNICALL Java_org_jlab_clas_reco_WarpNative_nativeConfigure(
    JNIEnv*, jclass, jdouble dcAirStep, jdouble dcTbtConvScale, jdouble dp54TolScale, jint dcFastFinalChisq)
{
    gDcAirStep = (dcAirStep > 0.0) ? dcAirStep : 1.0;
    gDcTbtConvScale = (dcTbtConvScale > 0.0) ? dcTbtConvScale : 1.0;
    gDp54TolScale = (dp54TolScale > 0.0) ? dp54TolScale : 1.0;
    gDcFastFinalChisq = (dcFastFinalChisq != 0);
}

JNIEXPORT void JNICALL Java_org_jlab_clas_reco_WarpNative_nativeInitMagFields(
    JNIEnv* env, jclass,
    jfloatArray torusData, jintArray torusDims, jdoubleArray torusParams,
    jfloatArray solData, jintArray solDims, jdoubleArray solParams)
{
    if (torusData != nullptr) {
        jsize len = env->GetArrayLength(torusData);
        gTorus.data.resize(len);
        env->GetFloatArrayRegion(torusData, 0, len, gTorus.data.data());
        jint td[3]; env->GetIntArrayRegion(torusDims, 0, 3, td);
        jdouble tp[15]; env->GetDoubleArrayRegion(torusParams, 0, 15, tp);
        gTorus.nP = td[0]; gTorus.nR = td[1]; gTorus.nZ = td[2];
        gTorus.stride2 = 3 * gTorus.nZ;
        gTorus.stride1 = gTorus.nR * gTorus.stride2;
        gTorus.pMin = tp[0]; gTorus.pMax = tp[1]; gTorus.invDP = 1.0 / tp[2];
        gTorus.rMin = tp[3]; gTorus.rMax = tp[4]; gTorus.rMaxSq = tp[4] * tp[4]; gTorus.invDR = 1.0 / tp[5];
        gTorus.zMin = tp[6]; gTorus.zMax = tp[7]; gTorus.invDZ = 1.0 / tp[8];
        gTorus.shiftX = tp[9]; gTorus.shiftY = tp[10]; gTorus.shiftZ = tp[11];
        gTorus.scale = tp[12]; gTorus.fakeZMax = tp[13];
        gTorus.active = (tp[14] > 0.5);
        gTorus.zero = (std::abs(gTorus.scale) < 1e-6);
        gTorus.version++;
    }
    if (solData != nullptr) {
        jsize len = env->GetArrayLength(solData);
        gSol.data.resize(len);
        env->GetFloatArrayRegion(solData, 0, len, gSol.data.data());
        jint sd[2]; env->GetIntArrayRegion(solDims, 0, 2, sd);
        jdouble sp[12]; env->GetDoubleArrayRegion(solParams, 0, 12, sp);
        gSol.nR = sd[0]; gSol.nZ = sd[1]; gSol.rStride = 3 * gSol.nZ;
        gSol.rMin = sp[0]; gSol.rMax = sp[1]; gSol.rMaxSq = sp[1] * sp[1]; gSol.invDR = 1.0 / sp[2];
        gSol.zMin = sp[3]; gSol.zMax = sp[4]; gSol.invDZ = 1.0 / sp[5];
        gSol.shiftX = sp[6]; gSol.shiftY = sp[7]; gSol.shiftZ = sp[8];
        gSol.scale = sp[9]; gSol.fakeZMax = sp[10];
        gSol.active = (sp[11] > 0.5);
        gSol.zero = (std::abs(gSol.scale) < 1e-6);
        gSol.version++;
    }
}

JNIEXPORT jint JNICALL Java_org_jlab_clas_reco_WarpNative_nativeSwimSurface(
    JNIEnv* env, jclass,
    jint mode, jint sector, jint charge, jdouble pTot,
    jdouble x0, jdouble y0, jdouble z0,
    jdouble tx0, jdouble ty0, jdouble tz0,
    jdouble p0, jdouble p1, jdouble p2,
    jdouble p3, jdouble p4, jdouble p5, jdouble p6,
    jdouble accuracy_m, jdouble sMax_m, jdouble stepSize_m,
    jint needBdl, jint requireCross,
    jdoubleArray jOut8)
{
    double u0[6] = {x0, y0, z0, tx0, ty0, tz0};
    SurfSpec sp{mode, sector, p0, p1, p2, p3, p4, p5, p6};
    double out8[8] = {0};
    int rc = dp54SwimSurface(charge, pTot, u0, sp, accuracy_m, sMax_m, stepSize_m,
                             needBdl != 0, requireCross != 0, out8);
    if (rc == 0 || (rc == 1 && !requireCross)) {
        env->SetDoubleArrayRegion(jOut8, 0, 8, out8);
    }
    return rc;
}

JNIEXPORT void JNICALL Java_org_jlab_clas_reco_WarpNative_nativeSwimToZ(
    JNIEnv* env, jclass, jint sector, jdouble zTarget, jdouble stepSize, jdoubleArray jState)
{
    double st[8];
    env->GetDoubleArrayRegion(jState, 0, 8, st);
    DcState v{st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7]};
    swimToZNative(sector, zTarget, stepSize, v);
    st[0]=v.x; st[1]=v.y; st[2]=v.z; st[3]=v.tx; st[4]=v.ty; st[5]=v.Q; st[6]=v.B; st[7]=v.deltaPath;
    env->SetDoubleArrayRegion(jState, 0, 8, st);
}

JNIEXPORT void JNICALL Java_org_jlab_clas_reco_WarpNative_nativePropagateToVtx(
    JNIEnv* env, jclass, jint sector, jdouble zTarget, jdouble beta, jdouble stepSize,
    jdoubleArray jDcZ, jdoubleArray jState, jdoubleArray jCov)
{
    double dcZ[13], st[8], cov[25], fCov[25];
    env->GetDoubleArrayRegion(jDcZ, 0, 13, dcZ);
    env->GetDoubleArrayRegion(jState, 0, 8, st);
    env->GetDoubleArrayRegion(jCov, 0, 25, cov);
    DcState iv{st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7]};
    DcState fv{};
    transportPlane(sector, iv.z, zTarget, iv, cov, beta, stepSize, dcZ, fv, fCov);
    st[0]=fv.x; st[1]=fv.y; st[2]=fv.z; st[3]=fv.tx; st[4]=fv.ty; st[5]=fv.Q; st[6]=fv.B; st[7]=fv.deltaPath;
    env->SetDoubleArrayRegion(jState, 0, 8, st);
    env->SetDoubleArrayRegion(jCov, 0, 25, fCov);
}

JNIEXPORT void JNICALL Java_org_jlab_clas_reco_WarpNative_nativeRunDcKalman(
    JNIEnv* env, jclass,
    jint sector, jint nMeas, jint totNumIter, jint tbt, jint filterOn,
    jdouble kfScale, jdouble beta, jdouble stepSize, jint directBwd,
    jdoubleArray jDcZ,
    jdoubleArray jInitState, jdoubleArray jInitCov,
    jdoubleArray jMeasZ, jdoubleArray jMeasData,
    jdoubleArray jOutFinalState, jdoubleArray jOutFinalCov,
    jdoubleArray jOutTraj, jdoubleArray jOutH1,
    jdoubleArray jOutState0, jdoubleArray jOutCov0)
{
    if (nMeas <= 0 || nMeas > 64) return;

    double dcZ[13], initS[8], initC[25];
    double measZ[64], measD[64 * 14];
    env->GetDoubleArrayRegion(jDcZ, 0, 13, dcZ);
    env->GetDoubleArrayRegion(jInitState, 0, 8, initS);
    env->GetDoubleArrayRegion(jInitCov, 0, 25, initC);
    env->GetDoubleArrayRegion(jMeasZ, 0, nMeas, measZ);
    env->GetDoubleArrayRegion(jMeasData, 0, nMeas * 14, measD);

    DcState traj[64];
    double covs[64][25];
    traj[0] = {initS[0], initS[1], initS[2], initS[3], initS[4], initS[5], initS[6], initS[7]};
    std::memcpy(covs[0], initC, 25 * sizeof(double));

    auto evalH0 = [&](int k, double x, double y) -> double {
        const double* m = &measD[k * 14];
        return m[2] * (x - m[4]) + m[3] * (y - m[5]);
    };
    auto evalH1 = [&](int k, double x, double y) -> double {
        const double* m = &measD[k * 14];
        return m[8] * (x - m[10]) + m[9] * (y - m[11]);
    };

    bool setFitFailed = false;
    auto doFilter = [&](int k) {
        DcState& sv = traj[k];
        if (std::isnan(sv.x) || std::isnan(sv.y) || std::isnan(sv.tx) || std::isnan(sv.ty) || std::isnan(sv.Q)) {
            setFitFailed = true;
            return;
        }
        const double* m = &measD[k * 14];
        if (m[12] > 0.5) return;

        double K[5];
        double V = m[1] * kfScale;
        if (!shermanMorrisonFilter(m[2], m[3], V, covs[k], K)) return;

        double h = evalH0(k, sv.x, sv.y);
        double doca0 = m[0];
        bool hasDouble = (m[13] > 0.5);
        double signMeas, signH;
        if (hasDouble || !(std::abs(doca0) < 0.5 && !hasDouble)) {
            signMeas = (doca0 > 0.0) ? 1.0 : ((doca0 < 0.0) ? -1.0 : 0.0);
            signH    = (h > 0.0) ? 1.0 : ((h < 0.0) ? -1.0 : 0.0);
        } else {
            signH    = (h > 0.0) ? 1.0 : ((h < 0.0) ? -1.0 : 0.0);
            signMeas = signH;
        }
        double innov = signMeas * std::abs(doca0) - signH * std::abs(h);
        double xf  = sv.x  + K[0] * innov;
        double yf  = sv.y  + K[1] * innov;
        double txf = sv.tx + K[2] * innov;
        double tyf = sv.ty + K[3] * innov;
        double Qf  = sv.Q  + K[4] * innov;

        if (hasDouble) {
            V = m[7] * kfScale;
            if (!shermanMorrisonFilter(m[8], m[9], V, covs[k], K)) return;
            double h2 = evalH1(k, xf, yf);
            double doca1 = m[6];
            double sm2 = (doca1 > 0.0) ? 1.0 : ((doca1 < 0.0) ? -1.0 : 0.0);
            double sh2 = (h2 > 0.0) ? 1.0 : ((h2 < 0.0) ? -1.0 : 0.0);
            double innov2 = sm2 * std::abs(doca1) - sh2 * std::abs(h2);
            xf  += K[0] * innov2;
            yf  += K[1] * innov2;
            txf += K[2] * innov2;
            tyf += K[3] * innov2;
            Qf  += K[4] * innov2;
        }
        if (filterOn) {
            sv.x = xf; sv.y = yf; sv.tx = txf; sv.ty = tyf; sv.Q = Qf;
        }
    };

    double outTrajBuf[64 * 9];
    double outH1Buf[64];
    auto calcFinalChisq = [&](bool needCov1) -> double {
        int last = nMeas - 1;
        double chi2 = 0.0;
        double path = 0.0;
        transportPlane(sector, measZ[last], measZ[0], traj[last], covs[last], beta, stepSize, dcZ, traj[0], covs[0]);
        for (int k = 0; k < nMeas; ++k) {
            if (k > 0) {
                if (gDcFastFinalChisq && !(needCov1 && k == 1)) {
                    traj[k] = traj[k - 1];
                    traj[k].deltaPath = 0.0;
                    swimToZNative(sector, measZ[k], stepSize, traj[k]);
                } else {
                    transportPlane(sector, measZ[k - 1], measZ[k], traj[k - 1], covs[k - 1], beta, stepSize, dcZ, traj[k], covs[k]);
                }
            }
            const DcState& s = traj[k];
            path += s.deltaPath;
            const double* m = &measD[k * 14];
            double h0val = evalH0(k, s.x, s.y);
            double res0 = m[0] - h0val;
            chi2 += (res0 * res0) / m[1];
            double h1val = 0.0;
            if (m[13] > 0.5) {
                h1val = evalH1(k, s.x, s.y);
                double res1 = m[6] - h1val;
                chi2 += (res1 * res1) / m[7];
            }
            double* ot = &outTrajBuf[k * 9];
            ot[0] = s.x; ot[1] = s.y; ot[2] = s.z; ot[3] = s.tx; ot[4] = s.ty;
            ot[5] = s.Q; ot[6] = s.B; ot[7] = path; ot[8] = h0val;
            outH1Buf[k] = h1val;
        }
        return chi2;
    };

    double chi2 = INFINITY;
    double initChi2 = INFINITY;
    bool hasFinal = false;
    DcState initialState{}, finalState{};
    double initialCov[25], finalCov[25];

    if (tbt) {
        for (int k = 0; k < nMeas - 1; ++k) {
            transportPlane(sector, measZ[k], measZ[k + 1], traj[k], covs[k], beta, stepSize, dcZ, traj[k + 1], covs[k + 1]);
        }
        chi2 = calcFinalChisq(true);
        if (nMeas > 1) std::memcpy(covs[0], covs[1], 25 * sizeof(double));
        initialState = traj[nMeas - 1];
        std::memcpy(initialCov, covs[nMeas - 1], 25 * sizeof(double));
        finalState = initialState;
        std::memcpy(finalCov, initialCov, 25 * sizeof(double));
        hasFinal = true;
        initChi2 = chi2;
        if (std::isnan(chi2)) {
            setFitFailed = true;
            double ofs[10] = {finalState.x, finalState.y, finalState.z, finalState.tx, finalState.ty, finalState.Q, finalState.B, chi2, 1.0, 0.0};
            env->SetDoubleArrayRegion(jOutFinalState, 0, 10, ofs);
            env->SetDoubleArrayRegion(jOutFinalCov, 0, 25, finalCov);
            env->SetDoubleArrayRegion(jOutTraj, 0, nMeas * 9, outTrajBuf);
            env->SetDoubleArrayRegion(jOutH1, 0, nMeas, outH1Buf);
            double os0[8] = {traj[0].x, traj[0].y, traj[0].z, traj[0].tx, traj[0].ty, traj[0].Q, traj[0].B, traj[0].deltaPath};
            env->SetDoubleArrayRegion(jOutState0, 0, 8, os0);
            env->SetDoubleArrayRegion(jOutCov0, 0, 25, covs[0]);
            return;
        }
    }

    int interNum = 0;
    for (int it = 1; it <= totNumIter; ++it) {
        interNum = it;
        if (it > 1) {
            if (directBwd) {
                for (int k = nMeas - 1; k > 0; --k) {
                    transportPlane(sector, measZ[k], measZ[k - 1], traj[k], covs[k], beta, stepSize, dcZ, traj[k - 1], covs[k - 1]);
                    doFilter(k - 1);
                }
            } else {
                for (int k = nMeas - 1; k > 0; --k) {
                    if (k >= 2) {
                        transportPlane(sector, measZ[k], measZ[k - 2], traj[k], covs[k], beta, stepSize, dcZ, traj[k - 2], covs[k - 2]);
                        doFilter(k - 2);
                        transportPlane(sector, measZ[k - 2], measZ[k - 1], traj[k - 2], covs[k - 2], beta, stepSize, dcZ, traj[k - 1], covs[k - 1]);
                        doFilter(k - 1);
                    } else {
                        transportPlane(sector, measZ[1], measZ[0], traj[1], covs[1], beta, stepSize, dcZ, traj[0], covs[0]);
                        doFilter(0);
                    }
                }
            }
        }
        for (int k = 0; k < nMeas - 1; ++k) {
            transportPlane(sector, measZ[k], measZ[k + 1], traj[k], covs[k], beta, stepSize, dcZ, traj[k + 1], covs[k + 1]);
            doFilter(k + 1);
        }
        if (it > 1) {
            if (setFitFailed) {
                it = totNumIter;
            } else {
                const DcState& cur = traj[nMeas - 1];
                if (hasFinal) {
                    if (!tbt) {
                        if (std::abs(cur.Q  - finalState.Q)  < 3.3e-3 &&
                            std::abs(cur.x  - finalState.x)  < 7.3e-2 &&
                            std::abs(cur.y  - finalState.y)  < 4.3e-1 &&
                            std::abs(cur.tx - finalState.tx) < 9.2e-4 &&
                            std::abs(cur.ty - finalState.ty) < 2.1e-3) {
                            it = totNumIter;
                        }
                    } else {
                        const double cs = gDcTbtConvScale;
                        if (std::abs(cur.Q  - finalState.Q)  < 5.5e-5 * cs &&
                            std::abs(cur.x  - finalState.x)  < 5.0e-4 * cs &&
                            std::abs(cur.y  - finalState.y)  < 2.1e-3 * cs &&
                            std::abs(cur.tx - finalState.tx) < 8.8e-6 * cs &&
                            std::abs(cur.ty - finalState.ty) < 1.4e-5 * cs) {
                            it = totNumIter;
                        }
                    }
                }
                finalState = cur;
                std::memcpy(finalCov, covs[nMeas - 1], 25 * sizeof(double));
                hasFinal = true;
            }
        }
    }

    if (totNumIter == 1) {
        finalState = traj[nMeas - 1];
        std::memcpy(finalCov, covs[nMeas - 1], 25 * sizeof(double));
    }
    chi2 = calcFinalChisq(false);
    if (std::isnan(chi2)) setFitFailed = true;
    if (tbt && chi2 > initChi2) {
        finalState = initialState;
        std::memcpy(finalCov, initialCov, 25 * sizeof(double));
        traj[nMeas - 1] = initialState;
        std::memcpy(covs[nMeas - 1], initialCov, 25 * sizeof(double));
        chi2 = calcFinalChisq(false);
    }

    double ofs[10] = {finalState.x, finalState.y, finalState.z, finalState.tx, finalState.ty,
                      finalState.Q, finalState.B, chi2, setFitFailed ? 1.0 : 0.0, (double)interNum};
    env->SetDoubleArrayRegion(jOutFinalState, 0, 10, ofs);
    env->SetDoubleArrayRegion(jOutFinalCov, 0, 25, finalCov);
    env->SetDoubleArrayRegion(jOutTraj, 0, nMeas * 9, outTrajBuf);
    env->SetDoubleArrayRegion(jOutH1, 0, nMeas, outH1Buf);
    double os0[8] = {traj[0].x, traj[0].y, traj[0].z, traj[0].tx, traj[0].ty, traj[0].Q, traj[0].B, traj[0].deltaPath};
    env->SetDoubleArrayRegion(jOutState0, 0, 8, os0);
    env->SetDoubleArrayRegion(jOutCov0, 0, 25, covs[0]);
}

} // extern "C"
