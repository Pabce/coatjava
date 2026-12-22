package cnuphys.magfield;

import java.util.ArrayList;

public class CompositeProbe extends FieldProbe {

	protected ArrayList<FieldProbe> probes = new ArrayList<FieldProbe>();
	protected TorusProbe _fastTorus;
	protected StandardSolenoidProbe _fastSolenoid;
	protected boolean _isStandardPair;

	/**
	 * Create a composite probe from a composite field.
	 * 
	 * @param field the composite field
	 */
	public CompositeProbe(CompositeField field) {
		super(field);
		for (IMagField f : field) {
			probes.add(FieldProbe.factory(f));
		}
		if (probes.size() == 2) {
			FieldProbe p0 = probes.get(0);
			FieldProbe p1 = probes.get(1);
			if (p0 instanceof TorusProbe && p1 instanceof StandardSolenoidProbe) {
				_fastTorus = (TorusProbe) p0;
				_fastSolenoid = (StandardSolenoidProbe) p1;
				_isStandardPair = true;
			} else if (p1 instanceof TorusProbe && p0 instanceof StandardSolenoidProbe) {
				_fastTorus = (TorusProbe) p1;
				_fastSolenoid = (StandardSolenoidProbe) p0;
				_isStandardPair = true;
			}
		}

	}

	/**
	 * Obtain the magnetic field at a given location expressed in Cartesian
	 * coordinates for the sector system. The field is returned as a Cartesian
	 * vector in kiloGauss.
	 * 
	 * @param sector the sector [1..6]
	 * @param x      the x sector coordinate in cm
	 * @param y      the y sector coordinate in cm
	 * @param z      the z sector coordinate in cm
	 * @param result the result is a float array holding the retrieved field in
	 *               kiloGauss. The 0,1 and 2 indices correspond to x, y, and z
	 *               components.
	 */
	@Override
	public void field(int sector, float x, float y, float z, float[] result) {

		// rotate to the correct sector to get the lab coordinates. We can use the
		// result array!
		MagneticFields.sectorToLab(sector, result, x, y, z);
		x = result[0];
		y = result[1];
		z = result[2];

		float bx = 0, by = 0, bz = 0;
		for (IField probe : probes) {
			probe.field(x, y, z, result);
			bx += result[0];
			by += result[1];
			bz += result[2];
		}

		// rotate back
		MagneticFields.labToSector(sector, result, bx, by, bz);
	}

	@Override
	public void field(float x, float y, float z, float result[]) {
		if (_isStandardPair) {
			_fastTorus.field(x, y, z, result);
			_fastSolenoid.addField(x, y, z, result);
			return;
		}
		float bx = 0;
		float by = 0;
		float bz = 0;

		for (int i = 0, n = probes.size(); i < n; i++) {
			probes.get(i).field(x, y, z, result);
			bx += result[0];
			by += result[1];
			bz += result[2];
		}

		result[0] = bx;
		result[1] = by;
		result[2] = bz;
	}

	/**
	 * Checks whether the field has been set to always return zero.
	 * 
	 * @return <code>true</code> if the field is set to return zero.
	 */
	@Override
	public boolean isZeroField() {
		for (IField probe : probes) {
			if (!probe.isZeroField()) {
				return false;
			}
		}

		return true;
	}

	/**
	 * Obtain an approximation for the magnetic field gradient at a given location
	 * expressed in Cartesian coordinates. The field is returned as a Cartesian
	 * vector in kiloGauss/cm.
	 *
	 * @param x      the x coordinate in cm
	 * @param y      the y coordinate in cm
	 * @param z      the z coordinate in cm
	 * @param result a float array holding the retrieved field in kiloGauss. The 0,1
	 *               and 2 indices correspond to x, y, and z components.
	 */
	@Override
	public void gradient(float x, float y, float z, float result[]) {
		float bx = 0, by = 0, bz = 0;
		for (IField probe : probes) {
			probe.gradient(x, y, z, result);
			bx += result[0];
			by += result[1];
			bz += result[2];
		}
		result[0] = bx;
		result[1] = by;
		result[2] = bz;
	}

	/**
	 * Check whether we have a torus field
	 * 
	 * @return <code>true</code> if we have a torus
	 */
	public boolean hasTorus() {
		for (IField probe : probes) {
			if (probe instanceof TorusProbe) {
				return true;
			}
		}

		return false;
	}

	/**
	 * Check whether we have a solenoid field
	 * 
	 * @return <code>true</code> if we have a solenoid
	 */
	public boolean hasSolenoid() {
		for (IField probe : probes) {
			if (probe instanceof SolenoidProbe) {
				return true;
			}
		}

		return false;
	}

}
