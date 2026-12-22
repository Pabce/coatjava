package org.jlab.clas.tracking.kalmanfilter;

import org.jlab.clas.tracking.utilities.MatrixOps;
import org.jlab.clas.tracking.utilities.MatrixOps.Libr;

/**
 *
 * @author ziegler
 */
public class KFCovMatOps{
    
    public MatrixOps mo;
    public KFCovMatOps(Libr l) {
        mo = new MatrixOps(l);
    }
    
    public Libr getMatrixLibrary(){
        return mo.libr;
    }
    
    public double[][] filterCovMat(double[] H, double[][] Carr, double V) {
        if (Carr == null || H == null || V == 0.0) return null;
        // Exact Sherman-Morrison rank-1 update: (C^-1 + H^T H / V)^-1 = C - (C H^T)(H C) / (V + H C H^T)
        double h0 = H[0], h1 = H[1], h2 = H[2], h3 = H[3], h4 = H[4];
        double[] c0 = Carr[0], c1 = Carr[1], c2 = Carr[2], c3 = Carr[3], c4 = Carr[4];
        double u0 = c0[0]*h0 + c0[1]*h1 + c0[2]*h2 + c0[3]*h3 + c0[4]*h4;
        double u1 = c1[0]*h0 + c1[1]*h1 + c1[2]*h2 + c1[3]*h3 + c1[4]*h4;
        double u2 = c2[0]*h0 + c2[1]*h1 + c2[2]*h2 + c2[3]*h3 + c2[4]*h4;
        double u3 = c3[0]*h0 + c3[1]*h1 + c3[2]*h2 + c3[3]*h3 + c3[4]*h4;
        double u4 = c4[0]*h0 + c4[1]*h1 + c4[2]*h2 + c4[3]*h3 + c4[4]*h4;
        double denom = V + h0*u0 + h1*u1 + h2*u2 + h3*u3 + h4*u4;
        if (!Double.isFinite(denom) || Math.abs(denom) < 1e-30) return null;
        double invD = 1.0 / denom;
        double v0 = h0*c0[0] + h1*c1[0] + h2*c2[0] + h3*c3[0] + h4*c4[0];
        double v1 = h0*c0[1] + h1*c1[1] + h2*c2[1] + h3*c3[1] + h4*c4[1];
        double v2 = h0*c0[2] + h1*c1[2] + h2*c2[2] + h3*c3[2] + h4*c4[2];
        double v3 = h0*c0[3] + h1*c1[3] + h2*c2[3] + h3*c3[3] + h4*c4[3];
        double v4 = h0*c0[4] + h1*c1[4] + h2*c2[4] + h3*c3[4] + h4*c4[4];
        double k0 = u0 * invD, k1 = u1 * invD, k2 = u2 * invD, k3 = u3 * invD, k4 = u4 * invD;
        return new double[][] {
            { c0[0] - k0*v0, c0[1] - k0*v1, c0[2] - k0*v2, c0[3] - k0*v3, c0[4] - k0*v4 },
            { c1[0] - k1*v0, c1[1] - k1*v1, c1[2] - k1*v2, c1[3] - k1*v3, c1[4] - k1*v4 },
            { c2[0] - k2*v0, c2[1] - k2*v1, c2[2] - k2*v2, c2[3] - k2*v3, c2[4] - k2*v4 },
            { c3[0] - k3*v0, c3[1] - k3*v1, c3[2] - k3*v2, c3[3] - k3*v3, c3[4] - k3*v4 },
            { c4[0] - k4*v0, c4[1] - k4*v1, c4[2] - k4*v2, c4[3] - k4*v3, c4[4] - k4*v4 }
        };
    }
        
    public double[][] smoothCovMat(double[][] C_n_kp1, double[][] C_k, double[][] A , double[][] C_k_kp1) {
        double[][] At = null;
        try {
            At = mo.MatrixTranspose(A);
        } catch (Exception e) {
            return null;
        }
        double[][] dC = null;
        try {
            dC = mo.MatrixSubtraction(C_n_kp1, C_k_kp1);
        } catch (Exception e) {
            return null;
        }
        double[][] Ca = null;
        try {
            Ca = mo.MatrixMultiplication(dC, At);
        } catch (Exception e) {
            return null;
        }
        double[][] Caa = null;
        try {
            Caa = mo.MatrixMultiplication(A, Ca);
        } catch (Exception e) {
            return null;
        }
        double[][] Cn = null;
        try {
            Cn = mo.MatrixAddition(C_k, Caa);
        } catch (Exception e) {
            return null;
        }
        
        return Cn;
    }
 
    public double[][] smoothingCorr(double[][] C_k, double[][] FMatT , double[][] C_k_kp1) {
        double[][] Ci = null;
        try {
            Ci = mo.MatrixInversion(C_k_kp1);
        } catch (Exception e) {
            return null;
        }
        double[][] Ca = null;
        try {
            Ca = mo.MatrixMultiplication(C_k, FMatT);
        } catch (Exception e) {
            return null;
        }
        double[][] A = null;
        try {
            A = mo.MatrixMultiplication(Ca, Ci);
        } catch (Exception e) {
            return null;
        }
        return A;
    }
    
    public double[][] inverse(double[][] C) {
        double[][] Ci = null;
        try {
            Ci = mo.MatrixInversion(C);
        } catch (Exception e) {
            return null;
        }
        return Ci;
    }
 
    /**
     * prints the matrix -- used for debugging
     *
     * @param mat matrix
     * @param message
     */
    public void printMatrix(double[][] mat, String message) {
        int nrow = mat.length; 
        int ncol = mat[0].length; 

        System.out.println("\t" + message);
        for (int ir = 0; ir < nrow; ir++) {
            for (int ic = 0; ic < ncol; ic++) {
                System.out.print("\t" + mat[ir][ic]);
            }
            System.out.print("\n");
        }
        System.out.println();
    }
}
