package cnuphys.magfield;

public class TorusProbe extends FieldProbe {

	private static final double INV_SQRT3 = 0.57735026918962576451;
	private static final double SQRT3_OVER_2 = 0.86602540378443864676;

	// Degree-11 odd minimax polynomial for (180/pi)*atan(u) on u in [0, 1/sqrt(3)], max err = 1.0e-6 deg
	private static final double ATAN_C1  =  5.72957736217908007e+01;
	private static final double ATAN_C3  = -1.90980496517079530e+01;
	private static final double ATAN_C5  =  1.14447990445098906e+01;
	private static final double ATAN_C7  = -8.02062802951767040e+00;
	private static final double ATAN_C9  =  5.42051658734168118e+00;
	private static final double ATAN_C11 = -2.36647751115014948e+00;

	private final Cell3D _cell;
	private final Torus _torus;
	private final boolean _fullMap;
	private final float[] _data;
	private final double _pMin, _pMax, _invDP;
	private final double _rMin, _rMax, _rMaxSq, _invDR;
	private final double _zMin, _zMax, _invDZ;
	private final int _nP, _nR, _nZ, _stride1, _stride2;

	public TorusProbe(Torus field) {
		super(field);
		if (MagneticFields.getInstance().getTorus() != field) {
			MagneticFields.getInstance().setTorus(field);
		}
		_torus = MagneticFields.getInstance().getTorus();
		_cell = new Cell3D(this);
		_fullMap = _torus.isFullMap();

		q1Coordinate = _torus.q1Coordinate.clone();
		q2Coordinate = _torus.q2Coordinate.clone();
		q3Coordinate = _torus.q3Coordinate.clone();

		_data = _torus.fieldArray;
		_pMin = q1Coordinate.getMin();
		_pMax = q1Coordinate.getMax();
		_invDP = 1.0 / q1Coordinate.getDelta();
		_nP = q1Coordinate.getNumPoints();

		_rMin = q2Coordinate.getMin();
		_rMax = q2Coordinate.getMax();
		_rMaxSq = _rMax * _rMax;
		_invDR = 1.0 / q2Coordinate.getDelta();
		_nR = q2Coordinate.getNumPoints();

		_zMin = q3Coordinate.getMin();
		_zMax = q3Coordinate.getMax();
		_invDZ = 1.0 / q3Coordinate.getDelta();
		_nZ = q3Coordinate.getNumPoints();
		_stride2 = 3 * _nZ;
		_stride1 = _nR * _stride2;
	}

	public TorusProbe(Torus field, boolean set) {
		super(field);
		if (set) {
			if (MagneticFields.getInstance().getTorus() != field) {
				MagneticFields.getInstance().setTorus(field);
			}
		}
		_torus = field;
		_cell = new Cell3D(this);
		_fullMap = _torus.isFullMap();

		q1Coordinate = _torus.q1Coordinate.clone();
		q2Coordinate = _torus.q2Coordinate.clone();
		q3Coordinate = _torus.q3Coordinate.clone();

		_data = _torus.fieldArray;
		_pMin = q1Coordinate.getMin();
		_pMax = q1Coordinate.getMax();
		_invDP = 1.0 / q1Coordinate.getDelta();
		_nP = q1Coordinate.getNumPoints();

		_rMin = q2Coordinate.getMin();
		_rMax = q2Coordinate.getMax();
		_rMaxSq = _rMax * _rMax;
		_invDR = 1.0 / q2Coordinate.getDelta();
		_nR = q2Coordinate.getNumPoints();

		_zMin = q3Coordinate.getMin();
		_zMax = q3Coordinate.getMax();
		_invDZ = 1.0 / q3Coordinate.getDelta();
		_nZ = q3Coordinate.getNumPoints();
		_stride2 = 3 * _nZ;
		_stride1 = _nR * _stride2;
	}

	@Override
	public void field(float x, float y, float z, float result[]) {
		if (_torus.isZeroField() || !_torus.isActive()) {
			result[0] = 0f;
			result[1] = 0f;
			result[2] = 0f;
			return;
		}

		double sz = z - _torus._shiftZ;
		if (sz < _zMin || sz >= _zMax || sz >= _torus.getFakeZMax()) {
			result[0] = 0f;
			result[1] = 0f;
			result[2] = 0f;
			return;
		}

		double sx = x - _torus._shiftX;
		double sy = y - _torus._shiftY;
		double rhoSq = sx * sx + sy * sy;
		if (rhoSq >= _rMaxSq) {
			result[0] = 0f;
			result[1] = 0f;
			result[2] = 0f;
			return;
		}
		double rho = Math.sqrt(rhoSq);
		if (rho < _rMin) {
			result[0] = 0f;
			result[1] = 0f;
			result[2] = 0f;
			return;
		}

		float[] d = _data;
		if (_fullMap || d == null || !MagneticField._interpolate) {
			double phi = FastMath.atan2Deg(sy, sx);
			fieldCylindricalLegacy(_cell, phi, rho, sz, result);
			return;
		}

		int sector;
		double xL, yL;
		if (sx >= 0.0) {
			double t = sx * INV_SQRT3;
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
			double t = -sx * INV_SQRT3;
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

		boolean flip = (yL < 0.0);
		double absY = flip ? -yL : yL;
		double u = (xL > 0.0) ? (absY / xL) : 0.0;
		if (u > INV_SQRT3) u = INV_SQRT3;
		double u2 = u * u;
		double absPhiDeg = u * (ATAN_C1 + u2 * (ATAN_C3 + u2 * (ATAN_C5
				+ u2 * (ATAN_C7 + u2 * (ATAN_C9 + u2 * ATAN_C11)))));

		double fp = (absPhiDeg - _pMin) * _invDP;
		int n1 = (int) fp;
		if (n1 < 0) n1 = 0; else if (n1 >= _nP - 1) n1 = _nP - 2;
		double xd = fp - n1;

		double fr = (rho - _rMin) * _invDR;
		int n2 = (int) fr;
		if (n2 < 0) n2 = 0; else if (n2 >= _nR - 1) n2 = _nR - 2;
		double yd = fr - n2;

		double fz = (sz - _zMin) * _invDZ;
		int n3 = (int) fz;
		if (n3 < 0) n3 = 0; else if (n3 >= _nZ - 1) n3 = _nZ - 2;
		double zd = fz - n3;

		double omxd = 1.0 - xd;
		double omyd = 1.0 - yd;
		double omzd = 1.0 - zd;

		double w00 = omxd * omyd, w01 = omxd * yd, w10 = xd * omyd, w11 = xd * yd;
		double w000 = w00 * omzd, w001 = w00 * zd;
		double w010 = w01 * omzd, w011 = w01 * zd;
		double w100 = w10 * omzd, w101 = w10 * zd;
		double w110 = w11 * omzd, w111 = w11 * zd;

		int b000 = n1 * _stride1 + n2 * _stride2 + n3 * 3;
		int b001 = b000 + 3;
		int b010 = b000 + _stride2;
		int b011 = b010 + 3;
		int b100 = b000 + _stride1;
		int b101 = b100 + 3;
		int b110 = b100 + _stride2;
		int b111 = b110 + 3;

		double bx = d[b000]     * w000 + d[b001]     * w001 + d[b010]     * w010 + d[b011]     * w011
		          + d[b100]     * w100 + d[b101]     * w101 + d[b110]     * w110 + d[b111]     * w111;
		double by = d[b000 + 1] * w000 + d[b001 + 1] * w001 + d[b010 + 1] * w010 + d[b011 + 1] * w011
		          + d[b100 + 1] * w100 + d[b101 + 1] * w101 + d[b110 + 1] * w110 + d[b111 + 1] * w111;
		double bz = d[b000 + 2] * w000 + d[b001 + 2] * w001 + d[b010 + 2] * w010 + d[b011 + 2] * w011
		          + d[b100 + 2] * w100 + d[b101 + 2] * w101 + d[b110 + 2] * w110 + d[b111 + 2] * w111;

		if (flip) {
			bx = -bx;
			bz = -bz;
		}

		if (sector > 1) {
			double cos = cosSect[sector];
			double sin = sinSect[sector];
			double rbx = bx * cos - by * sin;
			double rby = bx * sin + by * cos;
			bx = rbx;
			by = rby;
		}

		double sf = _torus._scaleFactor;
		result[0] = (float) (bx * sf);
		result[1] = (float) (by * sf);
		result[2] = (float) (bz * sf);
	}

	private void fieldCylindricalLegacy(Cell3D cell, double phi, double rho, double z, float result[]) {
		if (_fullMap) {
			if (phi < 0) {
				phi += 360;
			}
			cell.calculate(phi, rho, z, result);
		} else {
			double relativePhi = relativePhi(phi);
			boolean flip = (relativePhi < 0.0);
			cell.calculate(Math.abs(relativePhi), rho, z, result);
			if (flip) {
				result[X] = -result[X];
				result[Z] = -result[Z];
			}
			int sector = getSector(phi);
			if (sector > 1) {
				double cos = cosSect[sector];
				double sin = sinSect[sector];
				double bx = result[X];
				double by = result[Y];
				result[X] = (float) (bx * cos - by * sin);
				result[Y] = (float) (bx * sin + by * cos);
			}
		}
		double sf = _torus._scaleFactor;
		result[X] *= sf;
		result[Y] *= sf;
		result[Z] *= sf;
	}

	private double relativePhi(double absolutePhi) {
		if (absolutePhi < 0.0) {
			absolutePhi += 360.0;
		}
		double relativePhi = absolutePhi;
		while (Math.abs(relativePhi) > 30.0) {
			relativePhi -= 60.0;
		}
		return relativePhi;
	}
}
