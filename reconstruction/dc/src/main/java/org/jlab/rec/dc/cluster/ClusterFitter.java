package org.jlab.rec.dc.cluster;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import org.jlab.clas.clas.math.FastMath;
import org.jlab.detector.geant4.v2.DCGeant4Factory;

import org.jlab.geom.prim.Line3D;
import org.jlab.geom.prim.Point3D;
import org.jlab.geom.prim.Vector3D;
import org.jlab.rec.dc.hit.FittedHit;
import org.jlab.rec.dc.track.fit.basefit.LineFitPars;
import org.jlab.rec.dc.track.fit.basefit.LineFitter;
import org.jlab.rec.dc.Constants; 

public class ClusterFitter {


    /**
     * Fits a cluster to a line
     *
     */
    private LineFitPars FitPars;
    private double[] px = new double[32];
    private double[] py = new double[32];
    private double[] pw = new double[32];
    private int nPts = 0;
    private boolean hasZeroSigma = false;
    private final double stereo = Constants.COS6;

    private String CoordinateSystem; // LC= local, TSC = tilted Sector
    public ClusterFitter() {
    }
    public void reset() {
        nPts = 0;
        hasZeroSigma = false;
    }
    public void SetFitArray(FittedCluster clus, String system) {
        Collections.sort(clus);
        final int n = clus.size();
        if (n > px.length) {
            int cap = Math.max(n, px.length * 2);
            px = new double[cap];
            py = new double[cap];
            pw = new double[cap];
        }
        nPts = n;
        hasZeroSigma = false;
        if ("LC".equals(system)) {
            CoordinateSystem = "LC";
            for (int i = 0; i < n; i++) {
                final FittedHit h = clus.get(i);
                px[i] = h.get_lX();
                py[i] = h.get_lY();
                pw[i] = 1.0;
            }
        } else if ("TSC".equals(system)) {
            CoordinateSystem = "TSC";
            for (int i = 0; i < n; i++) {
                final FittedHit h = clus.get(i);
                px[i] = h.get_Z();
                py[i] = h.get_X();
                final double sy = h.get_DocaErr() / stereo;
                final double sy2 = sy * sy;
                if (sy2 == 0.0) {
                    hasZeroSigma = true;
                    pw[i] = 0.0;
                } else {
                    pw[i] = 1.0 / sy2;
                }
            }
        } else {
            nPts = 0;
        }
    }
    /**
     *
     * @param clus fitted cluster
     * @param SaveFitPars boolean to save the fit parameters
     */
    public void Fit(FittedCluster clus, boolean SaveFitPars) {
        final int nbpoints = this.nPts;
        if (nbpoints >= 2 && !this.hasZeroSigma) {
            double Sw = 0., Sx = 0., Sy = 0., Sxx = 0., Sxy = 0.;
            final double[] xs = this.px;
            final double[] ys = this.py;
            final double[] ws = this.pw;
            for (int i = 0; i < nbpoints; i++) {
                final double wi = ws[i];
                final double xi = xs[i];
                final double yi = ys[i];
                Sw += wi;
                Sx += xi * wi;
                Sy += yi * wi;
                Sxy += xi * yi * wi;
                Sxx += xi * xi * wi;
            }
            double determ = Sw * Sxx - Sx * Sx;
            if (determ < 1e-19) determ = 1e-19;
            final double slopeSol = (Sw * Sxy - Sx * Sy) / determ;
            final double intercSol = (Sy * Sxx - Sx * Sxy) / determ;
            final double slopeEr = Math.sqrt(Sw / determ);
            final double intercEr = Math.sqrt(Sxx / determ);
            final double SlInCov = -Sx / determ;
            if (Math.abs(slopeSol) >= 0 && Math.abs(intercSol) >= 0) {
                double chi_2 = 0.;
                final double[] pointchi_2 = new double[nbpoints];
                for (int j = 0; j < nbpoints; j++) {
                    final double diff = ys[j] - (slopeSol * xs[j] + intercSol);
                    final double c2 = diff * diff * ws[j];
                    chi_2 += c2;
                    pointchi_2[j] = c2;
                }
                FitPars = new LineFitPars(slopeSol, intercSol, slopeEr, intercEr, SlInCov, chi_2, pointchi_2, nbpoints - 2);
            } else {
                FitPars = null;
            }
        } else {
            FitPars = null;
        }
        if (SaveFitPars) {
            this.SetClusterFitParameters(clus);
        }
    }

    /**
     * 
     * @param clus fitted cluster
     */
    public void SetClusterFitParameters(FittedCluster clus) {
        if (FitPars != null) {
            
            clus.set_clusterLineFitSlope(FitPars.slope());
            clus.set_clusterLineFitSlopeErr(FitPars.slopeErr());
            clus.set_clusterLineFitIntercept(FitPars.intercept());
            clus.set_clusterLineFitInterceptErr(FitPars.interceptErr());
            clus.set_clusterLineFitSlIntCov(FitPars.SlopeIntercCov());
            clus.set_fitProb(FitPars.getProb());
            clus.set_Chisq(FitPars.chisq());

        } else {
            //System.err.println("Cluster Fit Params not set!!!");
        }
    }

    /**
     * 
     * @param x0 local x in the tilted sector coordinate system (in cm)
     * @param clus fitted cluster
     */
    public void SetSegmentLineParameters(double x0, FittedCluster clus) {

        if (FitPars != null) {

            Point3D pointOnLine = get_PointOnLine(x0, FitPars.slope(), FitPars.intercept());
            Point3D dirOfLine = get_DirOnLine(FitPars.slope(), FitPars.intercept());

            Point3D pointOnLineErr = get_PointOnLine(x0, FitPars.slopeErr(), FitPars.interceptErr());
            Point3D dirOfLineErr = get_DirOnLine(FitPars.slopeErr(), FitPars.interceptErr());

            clus.set_clusLine(new Line3D(pointOnLine, dirOfLine));
            clus.set_clusLineErr(new Line3D(pointOnLineErr, dirOfLineErr));

            clus.set_clusterLineFitSlopeMP(FitPars.slope());
            clus.set_clusterLineFitSlopeErrMP(FitPars.slopeErr());
            clus.set_clusterLineFitInterceptMP(FitPars.intercept());
            clus.set_clusterLineFitInterceptErrMP(FitPars.interceptErr());

        } else {
            System.err.println("Cluster Fit Params not set!!!");

        }
    }

    /**
     * 
     * @param clus fitted cluster
     * @param calcTimeResidual boolean to compute the time residuals (in cm) 
     * @param resetLRAmbig boolean to reset the LR ambiguity 
     * @param DcDetector DC detector geometry
     */
    public void SetResidualDerivedParams(FittedCluster clus, boolean calcTimeResidual, boolean resetLRAmbig, DCGeant4Factory DcDetector) {

        if (FitPars == null || nPts == 0) {
            return;
        }

        int[][] statusArray = new int[3][6]; // 6 = nb of layers, 3 number of criteria
        int[] nHitsInLyr = new int[6];
        int[] nLRresolvedInLyr = new int[6];
        int[] nPassingResAccCut = new int[6];
        final double slope = FitPars.slope();
        final double intercept = FitPars.intercept();
        final double invNorm = 1.0 / Math.sqrt(1.0 + slope * slope);

        for (int i = 0; i < clus.size(); i++) {
            final FittedHit hit = clus.get(i);
            nHitsInLyr[hit.get_Layer() - 1]++;

            double residual = (py[i] - slope * px[i] - intercept);
            hit.set_Residual(residual);
            eu.mihosoft.vrl.v3d.Vector3d mid = DcDetector.getWireMidpoint(hit.get_Sector() - 1, hit.get_Superlayer() - 1, hit.get_Layer() - 1, hit.get_Wire() - 1);
            double xWire = mid.x;
            double zWire = mid.z;

            double trkDocaMP = Math.abs(xWire - (slope * zWire + intercept)) * invNorm;
            double trkDoca = trkDocaMP * stereo;

            clus.get(i).set_ClusFitDoca(trkDoca);

            //
            if (Math.abs(residual) < 0.350) // less than the average resolution
            {
                nPassingResAccCut[clus.get(i).get_Layer() - 1]++;
            }

            if (clus.get(i).get_LeftRightAmb() == 0) {
                if (residual < 0) {
                    clus.get(i).set_LeftRightAmb(1);
                }
                if (residual > 0) {
                    clus.get(i).set_LeftRightAmb(-1);
                }
            }
            if (resetLRAmbig) {
                if ((CoordinateSystem.equals("LC") && Math.abs(residual) < 0.01) || (CoordinateSystem.equals("LTS")
                        && clus.get(i).get_Doca() / clus.get(i).get_CellSize() < 0.4)) { //  DOCA require to be larger than 40% of cell size for hit-based tracking LR assignment 
                    clus.get(i).set_LeftRightAmb(0);
                }
            }
            if (clus.get(i).get_LeftRightAmb() != 0) {
                nLRresolvedInLyr[clus.get(i).get_Layer() - 1]++;
            }

            if (calcTimeResidual == true) {
                double timeResidual = trkDoca - clus.get(i).get_Doca();
                //Math.abs(FitPars.slope() * FitArray.get(0).get(i) + FitPars.intercept()-xWire) - Math.abs(FitArray.get(2).get(i)-xWire);
                clus.get(i).set_TimeResidual(timeResidual);
            }
        }
        for (int i = 0; i < 6; i++) {
            statusArray[0][i] = nHitsInLyr[i];
            if (nHitsInLyr[i] > 0) {
                statusArray[1][i] = nLRresolvedInLyr[i] / nHitsInLyr[i];
                statusArray[2][i] = nPassingResAccCut[i] / nHitsInLyr[i];
            }
        }

        clus.set_Status(statusArray);
    }

    /**
     * 
     * @param clusters fitted cluster
     * @param system coordinate system in which the fit is performed
     * @return the fitted cluster with the best fit chi2
     */
    public FittedCluster BestClusterSelector(List<FittedCluster> clusters, String system) {
        //init
        FittedCluster BestCluster = null;
        double bestChisq = 999999999.;
        //	double bestClusx0=0;

        for (FittedCluster clusCand : clusters) {
            if(isBrickWall(clusCand)) {
                int LRSum=0;
                for(FittedHit hit : clusCand) {
                    LRSum+=hit.get_LeftRightAmb();
                }
                if(LRSum!=0)
                    continue;
            }
            SetFitArray(clusCand, system); // set the array of measurements according to the system used in the analysis
            // do the fit and get the chisq
            Fit(clusCand, true);
            if (FitPars == null) {
                continue;
            }
            double chisq = FitPars.chisq();

            if (chisq < bestChisq) {
                bestChisq = chisq;
                BestCluster = clusCand;
                //		bestClusx0 = FitArray[0][0];
            }
        }
        //SetSegmentLineParameters(bestClusx0, BestCluster) ;
        
        return BestCluster;

    }

    /**
     *
     * @param the_slope the cluster fitted-line slope
     * @param the_interc the fitted-line intercept
     * @return the cluster fitted-line unit direction vector
     */
    private Point3D get_DirOnLine(double the_slope, double the_interc) {
        return new Point3D(the_slope / Math.sqrt(1. + the_slope * the_slope), 0, 1. / Math.sqrt(1. + the_slope * the_slope));
    }

    /**
     *
     * @param d the point z coordinate
     * @param the_slope the cluster fitted-line slope
     * @param the_interc the fitted-line intercept
     * @return point (the_slope*d+the_interc,0,d) on the fitted cluster line
     */
    private Point3D get_PointOnLine(double d, double the_slope,
            double the_interc) {

        return new Point3D(the_slope * d + the_interc, 0, d);
    }

    /**
     * 
     * @param clusCand fitted cluster
     * @return wire pattern in the cluster 
     */
    private boolean isBrickWall(FittedCluster clusCand) {
        boolean isBW = true;
        int sumWireNum = 0;
        if(clusCand.size()!=6)
            isBW=false;
        
        for(FittedHit hit : clusCand) {
            sumWireNum+=hit.get_Wire();
        }
        for(FittedHit hit : clusCand) {
            if(hit.get_Wire()*clusCand.size()!=sumWireNum)
                isBW = false;
        }    
        return isBW;
    }

    
}
