package cnuphys.magfield;

import java.nio.FloatBuffer;
import java.util.concurrent.ConcurrentHashMap;

public class TorusProbe extends FieldProbe {
    private static final ConcurrentHashMap<Torus, float[]> FLAT_CACHE = new ConcurrentHashMap<>();
    private static final double SQRT3 = 1.7320508075688772;
    private static final double HALF = 0.5;
    private static final double R3_2 = 0.8660254037844386;
    private static final double RAD2DEG = 57.29577951308232;

    private final Torus _torus;
    private final boolean _fullMap;
    private final float[] flatData;
    private final int n1, n2, n3, n23;
    private final double q1Min, q1Max, invDq1;
    private final double q2Min, q2Max, invDq2;
    private final double q3Min, q3Max, invDq3;

    private static float[] getOrBuildFlat(Torus tor) {
        return FLAT_CACHE.computeIfAbsent(tor, t -> {
            int npts = t.q1Coordinate.getNumPoints() * t.q2Coordinate.getNumPoints() * t.q3Coordinate.getNumPoints();
            float[] arr = new float[npts * 3];
            FloatBuffer fb = t.field;
            if (fb != null) {
                FloatBuffer dup = fb.duplicate();
                dup.position(0);
                dup.get(arr, 0, Math.min(arr.length, dup.remaining()));
            }
            return arr;
        });
    }

    public TorusProbe(Torus field) {
        this(field, true);
    }

    public TorusProbe(Torus field, boolean set) {
        super(field);
        if (set && MagneticFields.getInstance().getTorus() != field) {
            MagneticFields.getInstance().setTorus(field);
        }
        _torus = field;
        _fullMap = _torus.isFullMap();
        q1Coordinate = _torus.q1Coordinate.clone();
        q2Coordinate = _torus.q2Coordinate.clone();
        q3Coordinate = _torus.q3Coordinate.clone();
        this.n1 = q1Coordinate.getNumPoints();
        this.n2 = q2Coordinate.getNumPoints();
        this.n3 = q3Coordinate.getNumPoints();
        this.n23 = n2 * n3;
        this.q1Min = q1Coordinate.getMin();
        this.q1Max = q1Coordinate.getMax();
        this.invDq1 = (n1 > 1) ? ((n1 - 1) / (q1Max - q1Min)) : 0.0;
        this.q2Min = q2Coordinate.getMin();
        this.q2Max = q2Coordinate.getMax();
        this.invDq2 = (n2 > 1) ? ((n2 - 1) / (q2Max - q2Min)) : 0.0;
        this.q3Min = q3Coordinate.getMin();
        this.q3Max = q3Coordinate.getMax();
        this.invDq3 = (n3 > 1) ? ((n3 - 1) / (q3Max - q3Min)) : 0.0;
        this.flatData = getOrBuildFlat(_torus);
    }

    // Fast minimax atan(u) in degrees on u in [0, 1/sqrt(3)=0.57735], max error < 2e-6 deg!
    private static double fastAtanDegSmall(double u) {
        double u2 = u * u;
        double rad = u * (0.999999853 + u2 * (-0.33332925 + u2 * (0.1999262 + u2 * (-0.141914 + u2 * (0.10326 - u2 * 0.0560)))));
        return rad * RAD2DEG;
    }

    @Override
    public void field(float x, float y, float z, float[] result) {
        double sf = _torus._scaleFactor;
        if (sf == 0.0 || isZeroField()) {
            result[0] = 0f; result[1] = 0f; result[2] = 0f;
            return;
        }
        double tx = x - _torus.getShiftX();
        double ty = y - _torus.getShiftY();
        double tz = z - _torus.getShiftZ();
        double rho = Math.sqrt(tx * tx + ty * ty);
        if (rho < q2Min || rho >= q2Max || tz < q3Min || tz >= q3Max) {
            result[0] = 0f; result[1] = 0f; result[2] = 0f;
            return;
        }

        double phiLookup;
        boolean flip = false;
        int sector = 1;

        if (_fullMap) {
            double phi = Math.atan2(ty, tx) * RAD2DEG;
            if (phi < 0.0) phi += 360.0;
            phiLookup = phi;
        } else {
            // ZERO-TRIG 6-fold sector determination + folding into (-30, +30] deg!
            double rx, ry;
            double ax = Math.abs(tx), ay = Math.abs(ty);
            if (ay <= ax * 0.5773502691896257) {
                if (tx >= 0.0) { sector = 1; rx = tx; ry = ty; }
                else           { sector = 4; rx = -tx; ry = -ty; }
            } else if (ty > 0.0) {
                if (tx >= 0.0) { sector = 2; rx =  HALF * tx + R3_2 * ty; ry = -R3_2 * tx + HALF * ty; }
                else           { sector = 3; rx = -HALF * tx + R3_2 * ty; ry = -R3_2 * tx - HALF * ty; }
            } else {
                if (tx <= 0.0) { sector = 5; rx = -HALF * tx - R3_2 * ty; ry =  R3_2 * tx - HALF * ty; }
                else           { sector = 6; rx =  HALF * tx - R3_2 * ty; ry =  R3_2 * tx + HALF * ty; }
            }
            flip = (ry < 0.0);
            double u = (rx > 1e-12) ? (Math.abs(ry) / rx) : 0.0;
            phiLookup = (u <= 0.5773502691896257) ? fastAtanDegSmall(u) : 30.0;
        }

        double u1 = (phiLookup - q1Min) * invDq1;
        double u2 = (rho       - q2Min) * invDq2;
        double u3 = (tz        - q3Min) * invDq3;
        int i1 = (int) u1;
        int i2 = (int) u2;
        int i3 = (int) u3;
        if (i1 == n1 - 1) i1 = n1 - 2;
        if (i1 < 0 || i1 >= n1 - 1 || i2 < 0 || i2 >= n2 - 1 || i3 < 0 || i3 >= n3 - 1) {
            result[0] = 0f; result[1] = 0f; result[2] = 0f;
            return;
        }
        double xd = u1 - i1, omxd = 1.0 - xd;
        double yd = u2 - i2, omyd = 1.0 - yd;
        double zd = u3 - i3, omzd = 1.0 - zd;

        int o000 = (i1 * n23 + i2 * n3 + i3) * 3;
        int o010 = o000 + n3 * 3;
        int o100 = o000 + n23 * 3;
        int o110 = o100 + n3 * 3;

        double w000 = omxd * omyd * omzd;
        double w001 = omxd * omyd * zd;
        double w010 = omxd * yd   * omzd;
        double w011 = omxd * yd   * zd;
        double w100 = xd   * omyd * omzd;
        double w101 = xd   * omyd * zd;
        double w110 = xd   * yd   * omzd;
        double w111 = xd   * yd   * zd;

        float[] d = flatData;
        double bx = w000*d[o000]   + w001*d[o000+3] + w010*d[o010]   + w011*d[o010+3]
                  + w100*d[o100]   + w101*d[o100+3] + w110*d[o110]   + w111*d[o110+3];
        double by = w000*d[o000+1] + w001*d[o000+4] + w010*d[o010+1] + w011*d[o010+4]
                  + w100*d[o100+1] + w101*d[o100+4] + w110*d[o110+1] + w111*d[o110+4];
        double bz = w000*d[o000+2] + w001*d[o000+5] + w010*d[o010+2] + w011*d[o010+5]
                  + w100*d[o100+2] + w101*d[o100+5] + w110*d[o110+2] + w111*d[o110+5];

        if (!_fullMap) {
            if (flip) { bx = -bx; bz = -bz; }
            double rbx = bx, rby = by;
            switch (sector) {
                case 2: rbx =  HALF*bx - R3_2*by; rby =  R3_2*bx + HALF*by; break;
                case 3: rbx = -HALF*bx - R3_2*by; rby =  R3_2*bx - HALF*by; break;
                case 4: rbx = -bx;                rby = -by;                break;
                case 5: rbx = -HALF*bx + R3_2*by; rby = -R3_2*bx - HALF*by; break;
                case 6: rbx =  HALF*bx + R3_2*by; rby = -R3_2*bx + HALF*by; break;
                default: break;
            }
            bx = rbx; by = rby;
        }
        result[0] = (float) (bx * sf);
        result[1] = (float) (by * sf);
        result[2] = (float) (bz * sf);
    }
}
