package cnuphys.magfield;

import java.nio.FloatBuffer;
import java.util.concurrent.ConcurrentHashMap;

public class StandardSolenoidProbe extends SolenoidProbe {
    private static final ConcurrentHashMap<StandardSolenoid, float[]> FLAT_CACHE = new ConcurrentHashMap<>();

    private final StandardSolenoid _solenoid;
    private final float[] flatData; // packed [Brho, Bz] per (n2, n3) point
    private final int n2, n3;
    private final double q2Min, q2Max, invDq2;
    private final double q3Min, q3Max, invDq3;

    private static float[] getOrBuildFlat(StandardSolenoid sol) {
        return FLAT_CACHE.computeIfAbsent(sol, s -> {
            int n2 = s.q2Coordinate.getNumPoints();
            int n3 = s.q3Coordinate.getNumPoints();
            int npts = n2 * n3;
            float[] arr = new float[npts * 2];
            FloatBuffer fb = s.field;
            if (fb != null) {
                for (int i = 0; i < npts; i++) {
                    int base = i * 3;
                    arr[i * 2]     = fb.get(base + 1); // Brho
                    arr[i * 2 + 1] = fb.get(base + 2); // Bz
                }
            }
            return arr;
        });
    }

    public StandardSolenoidProbe(StandardSolenoid field) {
        super(field);
        if (MagneticFields.getInstance().getSolenoid() != field) {
            MagneticFields.getInstance().setSolenoid(field);
        }
        _solenoid = (StandardSolenoid) MagneticFields.getInstance().getSolenoid();
        q1Coordinate = _solenoid.q1Coordinate.clone();
        q2Coordinate = _solenoid.q2Coordinate.clone();
        q3Coordinate = _solenoid.q3Coordinate.clone();
        this.n2 = q2Coordinate.getNumPoints();
        this.n3 = q3Coordinate.getNumPoints();
        this.q2Min = q2Coordinate.getMin();
        this.q2Max = q2Coordinate.getMax();
        this.invDq2 = (n2 - 1) / (q2Max - q2Min);
        this.q3Min = q3Coordinate.getMin();
        this.q3Max = q3Coordinate.getMax();
        this.invDq3 = (n3 - 1) / (q3Max - q3Min);
        this.flatData = getOrBuildFlat(_solenoid);
    }

    @Override
    public void field(float x, float y, float z, float[] result) {
        double sf = _solenoid.getScaleFactor();
        if (sf == 0.0 || isZeroField()) {
            result[0] = 0f; result[1] = 0f; result[2] = 0f;
            return;
        }
        double sx = x - _solenoid.getShiftX();
        double sy = y - _solenoid.getShiftY();
        double sz = z - _solenoid.getShiftZ();
        double rho = Math.sqrt(sx * sx + sy * sy);
        if (rho < q2Min || rho >= q2Max || sz < q3Min || sz >= q3Max) {
            result[0] = 0f; result[1] = 0f; result[2] = 0f;
            return;
        }
        double u2 = (rho - q2Min) * invDq2;
        double u3 = (sz  - q3Min) * invDq3;
        int i2 = (int) u2;
        int i3 = (int) u3;
        if (i2 < 0 || i2 >= n2 - 1 || i3 < 0 || i3 >= n3 - 1) {
            result[0] = 0f; result[1] = 0f; result[2] = 0f;
            return;
        }
        double f1 = u2 - i2;
        double f2 = u3 - i3;
        double g1 = 1.0 - f1;
        double g2 = 1.0 - f2;

        int o00 = (i2 * n3 + i3) * 2;
        int o10 = o00 + n3 * 2;
        float[] d = flatData;
        double brho = (d[o00] * g2 + d[o00 + 2] * f2) * g1 + (d[o10] * g2 + d[o10 + 2] * f2) * f1;
        double bz   = (d[o00 + 1] * g2 + d[o00 + 3] * f2) * g1 + (d[o10 + 1] * g2 + d[o10 + 3] * f2) * f1;

        // ZERO TRIG: cos(phi) = sx/rho, sin(phi) = sy/rho!
        if (rho > 1e-12) {
            double k = (brho * sf) / rho;
            result[0] = (float) (sx * k);
            result[1] = (float) (sy * k);
        } else {
            result[0] = (float) (brho * sf);
            result[1] = 0f;
        }
        result[2] = (float) (bz * sf);
    }
}
