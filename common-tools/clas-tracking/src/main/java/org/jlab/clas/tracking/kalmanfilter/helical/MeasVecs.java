package org.jlab.clas.tracking.kalmanfilter.helical;

import org.jlab.clas.swimtools.Swim;
import org.jlab.clas.tracking.kalmanfilter.AMeasVecs;
import org.jlab.clas.tracking.kalmanfilter.AStateVecs;

/**
 *
 * @author ziegler
 */
public class MeasVecs extends AMeasVecs {

    private AStateVecs.StateVec _svPlus = null;
    private AStateVecs.StateVec _svMinus = null;
    private AStateVecs _cachedSvOwner = null;

    @Override
    public double[] H(AStateVecs.StateVec stateVec, AStateVecs sv, MeasVec mv, Swim swimmer) {
        if (_cachedSvOwner != sv) {
            _cachedSvOwner = sv;
            _svPlus = sv.new StateVec(stateVec.k);
            _svMinus = sv.new StateVec(stateVec.k);
        }
        final AStateVecs.StateVec SVplus  = _svPlus;
        final AStateVecs.StateVec SVminus = _svMinus;
        final double[] dda = this.delta_d_a;
        final double twoSqrtEps = 2.0 * sqrt_epsilon;
        dda[0] = twoSqrtEps * (stateVec.d_rho + 1.0);
        dda[1] = twoSqrtEps * (stateVec.phi0 + 1.0);
        dda[2] = twoSqrtEps * (stateVec.kappa + 1.0);
        dda[3] = twoSqrtEps * (stateVec.dz + 1.0);
        dda[4] = twoSqrtEps * (stateVec.tanL + 1.0);

        final boolean doRollBack = (swimmer != null && !sv.straight);
        final int svk = stateVec.k;
        final int mvk = mv.k;

        for (int i = 0; i < 5; i++) {
            SVplus.copyStateOnly(stateVec);
            SVminus.copyStateOnly(stateVec);
            final double halfD = dda[i] * 0.5;
            switch (i) {
                case 0:
                    SVplus.d_rho += halfD;
                    SVminus.d_rho -= halfD;
                    break;
                case 1:
                    SVplus.phi0 += halfD;
                    if (Math.abs(SVplus.phi0) > Math.PI) SVplus.phi0 -= Math.signum(SVplus.phi0) * 2.0 * Math.PI;
                    SVminus.phi0 -= halfD;
                    if (Math.abs(SVminus.phi0) > Math.PI) SVminus.phi0 -= Math.signum(SVminus.phi0) * 2.0 * Math.PI;
                    break;
                case 2:
                    SVplus.kappa += halfD;
                    SVminus.kappa -= halfD;
                    break;
                case 3:
                    SVplus.dz += halfD;
                    SVminus.dz -= halfD;
                    break;
                case 4:
                    SVplus.tanL += halfD;
                    SVminus.tanL -= halfD;
                    break;
            }
            // rollBack/toDoca immediately call updateFromHelix() — skip dead first updateFromHelix()!
            if (doRollBack) {
                SVplus.rollBack(rollBackAngle);
                SVminus.rollBack(rollBackAngle);
            } else {
                SVplus.toDoca();
                SVminus.toDoca();
            }
            // h() only uses (k, x, y, z) — skip unused pivotTransform()!
            if (sv.getStateVecPosAtMeasSite(SVplus, mv, null)) SVplus.k = mvk;
            if (sv.getStateVecPosAtMeasSite(SVminus, mv, null)) SVminus.k = mvk;
            Hval[i] = (this.h(svk, SVplus) - this.h(svk, SVminus)) / dda[i];
        }
        return Hval;
    }

}
