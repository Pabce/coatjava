package cnuphys.magfield;

public class StandardSolenoidProbe extends SolenoidProbe {

	private final Cell2D _cell;
	private final StandardSolenoid _solenoid;
	private final float[] _data;
	private final double _rMin, _rMax, _rMaxSq, _invDR;
	private final double _zMin, _zMax, _invDZ;
	private final int _nR, _nZ, _rStride;

	public StandardSolenoidProbe(StandardSolenoid field) {
		super(field);

		if (MagneticFields.getInstance().getSolenoid() != field) {
			MagneticFields.getInstance().setSolenoid(field);
		}

		_solenoid = (StandardSolenoid) MagneticFields.getInstance().getSolenoid();
		_cell = new Cell2D(this);

		q1Coordinate = _solenoid.q1Coordinate.clone();
		q2Coordinate = _solenoid.q2Coordinate.clone();
		q3Coordinate = _solenoid.q3Coordinate.clone();

		_data = _solenoid.fieldArray;
		_rMin = q2Coordinate.getMin();
		_rMax = q2Coordinate.getMax();
		_rMaxSq = _rMax * _rMax;
		_invDR = 1.0 / q2Coordinate.getDelta();
		_nR = q2Coordinate.getNumPoints();

		_zMin = q3Coordinate.getMin();
		_zMax = q3Coordinate.getMax();
		_invDZ = 1.0 / q3Coordinate.getDelta();
		_nZ = q3Coordinate.getNumPoints();
		_rStride = 3 * _nZ;
	}

	@Override
	public void field(float x, float y, float z, float result[]) {
		if (_solenoid.isZeroField() || !_solenoid.isActive()) {
			result[0] = 0f;
			result[1] = 0f;
			result[2] = 0f;
			return;
		}
		double sz = z - _solenoid._shiftZ;
		if (sz < _zMin || sz >= _zMax || sz >= _solenoid.getFakeZMax()) {
			result[0] = 0f;
			result[1] = 0f;
			result[2] = 0f;
			return;
		}
		double sx = x - _solenoid._shiftX;
		double sy = y - _solenoid._shiftY;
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
		if (d == null || !MagneticField._interpolate) {
			_cell.calculate(rho, sz, result);
			double sf = _solenoid._scaleFactor;
			double brho = result[1];
			if (rho > 0.0) {
				double k = (brho * sf) / rho;
				result[0] = (float) (k * sx);
				result[1] = (float) (k * sy);
			} else {
				result[0] = (float) (brho * sf);
				result[1] = 0f;
			}
			result[2] = (float) (result[2] * sf);
			return;
		}

		double fr = (rho - _rMin) * _invDR;
		int nr = (int) fr;
		if (nr >= _nR - 1) nr = _nR - 2;
		double fz = (sz - _zMin) * _invDZ;
		int nz = (int) fz;
		if (nz >= _nZ - 1) nz = _nZ - 2;

		double f1 = fr - nr;
		double f2 = fz - nz;
		double g1 = 1.0 - f1;
		double g2 = 1.0 - f2;
		double g1g2 = g1 * g2;
		double g1f2 = g1 * f2;
		double f1g2 = f1 * g2;
		double f1f2 = f1 * f2;

		int i0 = nr * _rStride + nz * 3;
		int i1 = i0 + _rStride;

		double brho = d[i0 + 1] * g1g2 + d[i0 + 4] * g1f2 + d[i1 + 1] * f1g2 + d[i1 + 4] * f1f2;
		double bz   = d[i0 + 2] * g1g2 + d[i0 + 5] * g1f2 + d[i1 + 2] * f1g2 + d[i1 + 5] * f1f2;

		double sf = _solenoid._scaleFactor;
		if (rho > 0.0) {
			double k = (brho * sf) / rho;
			result[0] = (float) (k * sx);
			result[1] = (float) (k * sy);
		} else {
			result[0] = (float) (brho * sf);
			result[1] = 0f;
		}
		result[2] = (float) (bz * sf);
	}

	final void addField(float x, float y, float z, float[] accum) {
		if (_solenoid.isZeroField() || !_solenoid.isActive()) {
			return;
		}
		double sz = z - _solenoid._shiftZ;
		if (sz < _zMin || sz >= _zMax || sz >= _solenoid.getFakeZMax()) {
			return;
		}
		double sx = x - _solenoid._shiftX;
		double sy = y - _solenoid._shiftY;
		double rhoSq = sx * sx + sy * sy;
		if (rhoSq >= _rMaxSq) {
			return;
		}
		double rho = Math.sqrt(rhoSq);
		if (rho < _rMin) {
			return;
		}

		float[] d = _data;
		if (d == null || !MagneticField._interpolate) {
			float[] tmp = new float[3];
			field(x, y, z, tmp);
			accum[0] += tmp[0];
			accum[1] += tmp[1];
			accum[2] += tmp[2];
			return;
		}

		double fr = (rho - _rMin) * _invDR;
		int nr = (int) fr;
		if (nr >= _nR - 1) nr = _nR - 2;
		double fz = (sz - _zMin) * _invDZ;
		int nz = (int) fz;
		if (nz >= _nZ - 1) nz = _nZ - 2;

		double f1 = fr - nr;
		double f2 = fz - nz;
		double g1 = 1.0 - f1;
		double g2 = 1.0 - f2;
		double g1g2 = g1 * g2;
		double g1f2 = g1 * f2;
		double f1g2 = f1 * g2;
		double f1f2 = f1 * f2;

		int i0 = nr * _rStride + nz * 3;
		int i1 = i0 + _rStride;

		double brho = d[i0 + 1] * g1g2 + d[i0 + 4] * g1f2 + d[i1 + 1] * f1g2 + d[i1 + 4] * f1f2;
		double bz   = d[i0 + 2] * g1g2 + d[i0 + 5] * g1f2 + d[i1 + 2] * f1g2 + d[i1 + 5] * f1f2;

		double sf = _solenoid._scaleFactor;
		if (rho > 0.0) {
			double k = (brho * sf) / rho;
			accum[0] += (float) (k * sx);
			accum[1] += (float) (k * sy);
		} else {
			accum[0] += (float) (brho * sf);
		}
		accum[2] += (float) (bz * sf);
	}
}
