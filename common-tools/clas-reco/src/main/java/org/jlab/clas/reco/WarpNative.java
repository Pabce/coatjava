package org.jlab.clas.reco;

import cnuphys.magfield.MagneticFields;
import cnuphys.magfield.StandardSolenoid;
import cnuphys.magfield.Torus;
import java.io.File;

/**
 * Native C++20 AVX2/AVX-512 JNI bridge for warp-speed CLAS12 reconstruction.
 * Thread-safe: magnetic field maps are immutable once initialized; all per-track
 * state lives on the C++ stack.
 */
public final class WarpNative {
    private static volatile boolean loaded = false;
    private static volatile boolean magInitDone = false;
    private static double lastTorusScale = Double.NaN;
    private static double lastSolScale = Double.NaN;
    private static double lastSolShiftZ = Double.NaN;
    private static double lastTorusShiftX = Double.NaN;
    private static double lastTorusShiftY = Double.NaN;
    private static double lastTorusShiftZ = Double.NaN;

    public static final double DC_STEP_SIZE =
            Double.parseDouble(System.getProperty("warp.dc.step", "1.0"));
    public static final boolean DC_DIRECT_BWD =
            Boolean.parseBoolean(System.getProperty("warp.dc.directBwd", "false"));
    public static final double DC_AIR_STEP =
            Double.parseDouble(System.getProperty("warp.dc.airStep", "5.0"));
    public static final double DC_TBT_CONV_SCALE =
            Double.parseDouble(System.getProperty("warp.dc.tbtConvScale", "1.0"));
    public static final double DP54_TOL_SCALE =
            Double.parseDouble(System.getProperty("warp.cvt.dp54TolScale", "5.0"));
    public static final boolean DC_FAST_FINAL_CHISQ =
            Boolean.parseBoolean(System.getProperty("warp.dc.fastFinalChisq", "true"));
    public static final boolean SWIM_DISABLED =
            Boolean.parseBoolean(System.getProperty("warp.swim.disable", "false"));
    public static final boolean DC_DISABLED = Boolean.getBoolean("warp.dc.disable");
    public static final boolean DISABLED =
            Boolean.parseBoolean(System.getProperty("warp.native.disable", "false"));

    static {
        if (!DISABLED) {
            try {
                String explicit = System.getProperty("warp.native.lib");
                if (explicit != null && new File(explicit).exists()) {
                    System.load(explicit);
                    loaded = true;
                } else {
                    String clas12 = System.getenv("CLAS12DIR");
                    if (clas12 != null) {
                        File f = new File(clas12, "lib/native/libcoatjava_warp.so");
                        if (f.exists()) {
                            System.load(f.getAbsolutePath());
                            loaded = true;
                        }
                    }
                    if (!loaded) {
                        System.loadLibrary("coatjava_warp");
                        loaded = true;
                    }
                }
                if (loaded) {
                    nativeConfigure(DC_AIR_STEP, DC_TBT_CONV_SCALE, DP54_TOL_SCALE, DC_FAST_FINAL_CHISQ ? 1 : 0);
                }
            } catch (Throwable t) {
                loaded = false;
                System.err.println("[WarpNative] Native library not loaded (" + t.getMessage() + "), using Java fallback.");
            }
        }
    }

    public static native void nativeConfigure(
            double dcAirStep, double dcTbtConvScale, double dp54TolScale, int dcFastFinalChisq);

    public static boolean isAvailable() {
        return loaded;
    }

    /**
     * Ensures native C++ magfield maps match current MagneticFields singleton state.
     * Fast path: volatile boolean + double comparison (~2 ns).
     */
    public static boolean ensureMagFieldsSynced() {
        if (!loaded) return false;
        MagneticFields mf = MagneticFields.getInstance();
        Torus t = mf.getTorus();
        if (t == null || t.isFullMap() || t.getFieldArray() == null) return false;
        cnuphys.magfield.Solenoid solBase = mf.getSolenoid();
        StandardSolenoid s = (solBase instanceof StandardSolenoid) ? (StandardSolenoid) solBase : null;
        if (s != null && s.getFieldArray() == null) return false;

        double ts = t.getScaleFactor();
        double ss = (s != null) ? s.getScaleFactor() : 0.0;
        double sz = (s != null) ? s.getShiftZ() : 0.0;
        double tx = t.getShiftX(), ty = t.getShiftY(), tz = t.getShiftZ();

        if (magInitDone && ts == lastTorusScale && ss == lastSolScale && sz == lastSolShiftZ
                && tx == lastTorusShiftX && ty == lastTorusShiftY && tz == lastTorusShiftZ) {
            return true;
        }
        synchronized (WarpNative.class) {
            if (magInitDone && ts == lastTorusScale && ss == lastSolScale && sz == lastSolShiftZ
                    && tx == lastTorusShiftX && ty == lastTorusShiftY && tz == lastTorusShiftZ) {
                return true;
            }
            float[] tArr = t.getFieldArray();
            float[] sArr = (s != null) ? s.getFieldArray() : null;
            double[] tParams = new double[] {
                t.getPhiCoordinate().getMin(), t.getPhiCoordinate().getMax(), t.getPhiCoordinate().getDelta(),
                t.getRCoordinate().getMin(), t.getRCoordinate().getMax(), t.getRCoordinate().getDelta(),
                t.getZCoordinate().getMin(), t.getZCoordinate().getMax(), t.getZCoordinate().getDelta(),
                t.getShiftX(), t.getShiftY(), t.getShiftZ(),
                t.getScaleFactor(), t.getFakeZMax(),
                mf.hasActiveTorus() ? 1.0 : 0.0
            };
            int[] tDims = new int[] {
                t.getPhiCoordinate().getNumPoints(),
                t.getRCoordinate().getNumPoints(),
                t.getZCoordinate().getNumPoints()
            };
            double[] sParams = (s != null) ? new double[] {
                s.getRCoordinate().getMin(), s.getRCoordinate().getMax(), s.getRCoordinate().getDelta(),
                s.getZCoordinate().getMin(), s.getZCoordinate().getMax(), s.getZCoordinate().getDelta(),
                s.getShiftX(), s.getShiftY(), s.getShiftZ(),
                s.getScaleFactor(), s.getFakeZMax(),
                mf.hasActiveSolenoid() ? 1.0 : 0.0
            } : new double[12];
            int[] sDims = (s != null) ? new int[] {
                s.getRCoordinate().getNumPoints(),
                s.getZCoordinate().getNumPoints()
            } : new int[]{0, 0};

            nativeInitMagFields(tArr, tDims, tParams, sArr, sDims, sParams);
            lastTorusScale = ts;
            lastSolScale = ss;
            lastSolShiftZ = sz;
            lastTorusShiftX = tx;
            lastTorusShiftY = ty;
            lastTorusShiftZ = tz;
            magInitDone = true;
            return true;
        }
    }

    public static native void nativeInitMagFields(
            float[] torusData, int[] torusDims, double[] torusParams,
            float[] solData, int[] solDims, double[] solParams);

    /**
     * Full native DC Kalman Filter (KFitterDoca.runFitter + calcFinalChisq).
     *
     * @param sector 1..6
     * @param nMeas number of measurement planes
     * @param totNumIter max iterations (default 30)
     * @param tbt 1 if TimeBasedTracking, 0 if HitBased
     * @param filterOn 1 if filterOn, 0 otherwise
     * @param kfScale KFScale (default 4.0)
     * @param beta particle beta for Highland MCS
     * @param stepSize initial RK4 step size in cm (default 1.0)
     * @param directBwd 1 for direct k->k-1 backward pass, 0 for legacy k->k-2->k-1
     * @param dcZBounds Constants.getInstance().Z (length 13)
     * @param initState [x, y, z, tx, ty, Q, B, deltaPath] at plane 0
     * @param initCov length 25 row-major 5x5 covariance at plane 0
     * @param measZ length nMeas
     * @param measData packed per plane (stride 14):
     *   [doca0, unc0, H0_0, H1_0, x0_0, y0_0,
     *    doca1, unc1, H0_1, H1_1, x0_1, y0_1,
     *    reject (0/1), hasDouble (0/1)]
     * @param outFinalState length 10: [x, y, z, tx, ty, Q, B, chi2, setFitFailed(0/1), interNum]
     * @param outFinalCov length 25: final 5x5 covariance at plane nMeas-1
     * @param outTraj length nMeas * 9: per plane [x, y, z, tx, ty, Q, B, deltaPath, h0, (h1 in outH1)]
     * @param outH1 length nMeas: h1 for double hits
     * @param outState0 length 8: final state at plane 0 (for propagateToVtx)
     * @param outCov0 length 25: final cov at plane 0 (for propagateToVtx)
     */
    public static native void nativeRunDcKalman(
            int sector, int nMeas, int totNumIter, int tbt, int filterOn,
            double kfScale, double beta, double stepSize, int directBwd,
            double[] dcZBounds,
            double[] initState, double[] initCov,
            double[] measZ, double[] measData,
            double[] outFinalState, double[] outFinalCov,
            double[] outTraj, double[] outH1,
            double[] outState0, double[] outCov0);

    /**
     * Native SwimToZ (RungeKuttaDoca.SwimToZ) + optional 8-perturbation Jacobian F for initFromHB.
     */
    public static native void nativeSwimToZ(
            int sector, double zTarget, double stepSize,
            double[] state /* in/out: [x,y,z,tx,ty,Q,B,deltaPath] */);

    /**
     * Native propagateToVtx (StateVecsDoca.transport to arbitrary Zf).
     */
    public static final int SWIM_MODE_PLANE    = 1;
    public static final int SWIM_MODE_GENCYL   = 2;
    public static final int SWIM_MODE_SPHERE   = 3;
    public static final int SWIM_MODE_BEAMLINE = 4;
    public static final int SWIM_MODE_CYL_OUT  = 5;

    public static native int nativeSwimSurface(
            int mode, int sector, int charge, double pTot,
            double x0, double y0, double z0,
            double tx0, double ty0, double tz0,
            double p0, double p1, double p2,
            double p3, double p4, double p5, double p6,
            double accuracy_m, double sMax_m, double stepSize_m,
            int needBdl, int requireCross,
            double[] out8);

    public static native void nativePropagateToVtx(
            int sector, double zTarget, double beta, double stepSize,
            double[] dcZBounds,
            double[] state /* in/out: [x,y,z,tx,ty,Q,B,deltaPath] */,
            double[] cov /* in/out: 25 */);
}
