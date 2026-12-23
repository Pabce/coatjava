import java.io.*;
import java.nio.file.*;
import java.util.*;
import org.jlab.detector.base.DetectorType;
import org.jlab.detector.base.GeometryFactory;
import org.jlab.detector.calib.utils.ConstantsManager;
import org.jlab.detector.calib.utils.DatabaseConstantProvider;
import org.jlab.detector.geant4.v2.DCGeant4Factory;
import org.jlab.detector.geant4.v2.CTOFGeant4Factory;
import org.jlab.geom.base.Detector;
import org.jlab.geom.base.Layer;
import org.jlab.geom.base.Sector;
import org.jlab.geom.base.Superlayer;
import org.jlab.geom.component.ScintillatorPaddle;
import org.jlab.geom.prim.*;
import org.jlab.utils.groups.IndexedTable;
import eu.mihosoft.vrl.v3d.Vector3d;

public class ExportRgmCalib {
    static void putFloat(DataOutputStream dos, double v) throws IOException {
        dos.writeFloat((float) v);
    }

    public static void main(String[] args) throws Exception {
        String outPath = args[0];
        String bstGeomTxt = args[1];
        String variation = "rgm_fall2021_mc";
        String timestamp = "07/30/2026-12:00:00";
        int run = 11;

        ConstantsManager cm = new ConstantsManager();
        cm.setVariation(variation);
        cm.setTimeStamp(timestamp);
        List<String> tables = Arrays.asList(
            "/geometry/beam/position",
            "/geometry/target",
            "/geometry/dc/superlayer",
            "/calibration/dc/tracking/wire_status",
            "/calibration/dc/time_to_distance/time2dist",
            "/calibration/dc/time_corrections/T0Corrections",
            "/calibration/dc/time_corrections/tdctimingcuts",
            "/calibration/dc/signal_generation/doca_resolution",
            "/daq/tt/dc",
            "/calibration/ftof/status",
            "/calibration/ftof/gain_balance",
            "/calibration/ftof/effective_velocity",
            "/calibration/ftof/attenuation",
            "/calibration/ftof/tdc_conv",
            "/calibration/ftof/time_offsets",
            "/calibration/ftof/time_walk",
            "/calibration/ftof/tres",
            "/calibration/ec/gain",
            "/calibration/ec/global_gain_shift",
            "/calibration/ec/attenuation",
            "/calibration/ec/effective_velocity",
            "/calibration/ec/timing",
            "/calibration/ec/status",
            "/calibration/htcc/gain",
            "/calibration/htcc/time",
            "/calibration/htcc/ring_time",
            "/calibration/htcc/status",
            "/calibration/ctof/status",
            "/calibration/ctof/gain_balance",
            "/calibration/ctof/effective_velocity",
            "/calibration/ctof/attenuation",
            "/calibration/ctof/tdc_conv",
            "/calibration/ctof/time_offsets",
            "/calibration/cnd/Status_LR",
            "/calibration/cnd/Energy",
            "/calibration/cnd/EffV",
            "/calibration/cnd/Attenuation",
            "/calibration/cnd/TDC_conv",
            "/calibration/cnd/TimeOffsets_LR",
            "/calibration/cnd/TimeOffsets_layer",
            "/calibration/eb/rf/config",
            "/calibration/eb/electron_sf",
            "/calibration/eb/photon_sf"
        );
        cm.init(tables);

        // Also DatabaseConstantProvider for raw CCDB geometry tables (BMT, CTOF)
        DatabaseConstantProvider dcpRaw = new DatabaseConstantProvider(run, variation, timestamp);
        String[] rawTables = {
            "/geometry/cvt/mvt/bmt_layer_noshim",
            "/geometry/cvt/mvt/bmt_strip_L1",
            "/geometry/cvt/mvt/bmt_strip_L2",
            "/geometry/cvt/mvt/bmt_strip_L3",
            "/geometry/cvt/mvt/bmt_strip_L4",
            "/geometry/cvt/mvt/bmt_strip_L5",
            "/geometry/cvt/mvt/bmt_strip_L6",
            "/geometry/ctof/ctof"
        };
        for (String t : rawTables) dcpRaw.loadTable(t);

        // 1. DC geometry
        org.jlab.geom.base.ConstantProvider dcp = GeometryFactory.getConstants(DetectorType.DC, run, variation);
        DCGeant4Factory dcFactory = new DCGeant4Factory(dcp, DCGeant4Factory.MINISTAGGERON, false);

        // 2. FTOF, ECAL geometries
        Detector ftofDet = new org.jlab.geom.detector.ftof.FTOFFactory().createDetectorCLAS(GeometryFactory.getConstants(DetectorType.FTOF, run, variation));
        Detector ecDet   = new org.jlab.geom.detector.ec.ECFactory().createDetectorCLAS(GeometryFactory.getConstants(DetectorType.ECAL, run, variation));

        ByteArrayOutputStream baos = new ByteArrayOutputStream(32 * 1024 * 1024);
        DataOutputStream dos = new DataOutputStream(baos);

        // Magic + version 2
        dos.writeInt(0x43313243); // "C12C"
        dos.writeInt(2);

        // Global beam/target
        IndexedTable beamPos = cm.getConstants(run, "/geometry/beam/position");
        IndexedTable targPos = cm.getConstants(run, "/geometry/target");
        double xb = beamPos.getDoubleValue("x_offset", 0, 0, 0);
        double yb = beamPos.getDoubleValue("y_offset", 0, 0, 0);
        double tz = targPos.getDoubleValue("position", 0, 0, 0);
        putFloat(dos, xb); putFloat(dos, yb); putFloat(dos, tz);
        System.out.printf(Locale.US, "[CalibExport v2] beam=(%.4f, %.4f) cm, target_z=%.4f cm%n", xb, yb, tz);

        // ---- DC SECTION ----
        putFloat(dos, tz);
        for (int sl = 0; sl < 6; sl++) {
            putFloat(dos, dcFactory.getWireMidpoint(0, sl, 0, 0).z);
            putFloat(dos, dcFactory.getWireMidpoint(0, sl, 5, 0).z);
        }
        IndexedTable dcStatus = cm.getConstants(run, "/calibration/dc/tracking/wire_status");
        for (int sec = 0; sec < 6; sec++) {
            for (int sl = 0; sl < 6; sl++) {
                for (int ly = 0; ly < 6; ly++) {
                    int layer1 = sl * 6 + ly + 1;
                    for (int w = 0; w < 112; w++) {
                        Vector3d m = dcFactory.getWireMidpoint(sec, sl, ly, w);
                        Vector3d l = dcFactory.getWireLeftend(sec, sl, ly, w);
                        Vector3d r = dcFactory.getWireRightend(sec, sl, ly, w);
                        double dx = r.x - l.x, dy = r.y - l.y;
                        double len = Math.hypot(dx, dy);
                        double ux = len > 0 ? dx / len : 0.0;
                        double uy = len > 0 ? dy / len : 1.0;
                        int st = dcStatus.hasEntry(sec + 1, layer1, w + 1) ? dcStatus.getIntValue("status", sec + 1, layer1, w + 1) : 0;
                        putFloat(dos, l.x); putFloat(dos, l.y); putFloat(dos, m.z);
                        putFloat(dos, ux);  putFloat(dos, uy);
                        putFloat(dos, m.x); putFloat(dos, m.y);
                        putFloat(dos, (double) st);
                    }
                }
            }
        }
        IndexedTable t2d = cm.getConstants(run, "/calibration/dc/time_to_distance/time2dist");
        dcpRaw.loadTable("/calibration/dc/time_corrections/T0Corrections");
        double[][] dcT0 = new double[6][6];
        {
            String tp = "/calibration/dc/time_corrections/T0Corrections";
            for (int r = 0; r < dcpRaw.length(tp + "/Sector"); r++) {
                int sc = dcpRaw.getInteger(tp + "/Sector", r) - 1;
                int sl = dcpRaw.getInteger(tp + "/Superlayer", r) - 1;
                if (sc >= 0 && sc < 6 && sl >= 0 && sl < 6 && dcT0[sc][sl] == 0.0)
                    dcT0[sc][sl] = dcpRaw.getDouble(tp + "/T0Correction", r);
            }
        }
        for (int sec = 1; sec <= 6; sec++) {
            for (int sl = 1; sl <= 6; sl++) {
                double v0   = t2d.getDoubleValue("v0", sec, sl, 0);
                double vmid = t2d.getDoubleValue("c2", sec, sl, 0);
                double R    = t2d.getDoubleValue("c1", sec, sl, 0);
                double tmax = t2d.getDoubleValue("tmax", sec, sl, 0);
                double t0v  = dcT0[sec - 1][sl - 1];
                if (sec == 1) System.out.printf(Locale.US, "[CalibExport v2.1] DC SL%d: v0=%.5f vmid(c2)=%.5f R(c1)=%.4f tmax=%.1f T0=%.1f%n", sl, v0, vmid, R, tmax, t0v);
                putFloat(dos, v0);
                putFloat(dos, vmid);
                putFloat(dos, R);
                putFloat(dos, tmax);
                putFloat(dos, t2d.getDoubleValue("distbeta", sec, sl, 0));
                putFloat(dos, t0v); // store exact T0Correction in deltanm slot!
                putFloat(dos, t2d.getDoubleValue("delta_bfield_coefficient", sec, sl, 0));
                putFloat(dos, t2d.getDoubleValue("b1", sec, sl, 0));
                putFloat(dos, t2d.getDoubleValue("b2", sec, sl, 0));
                putFloat(dos, t2d.getDoubleValue("b3", sec, sl, 0));
                putFloat(dos, t2d.getDoubleValue("b4", sec, sl, 0));
            }
        }

        // ---- FTOF SECTION ---- (6 sectors x 90 paddles x 23 floats)
        IndexedTable fGain = cm.getConstants(run, "/calibration/ftof/gain_balance");
        IndexedTable fVeff = cm.getConstants(run, "/calibration/ftof/effective_velocity");
        IndexedTable fAtt  = cm.getConstants(run, "/calibration/ftof/attenuation");
        IndexedTable fTdc  = cm.getConstants(run, "/calibration/ftof/tdc_conv");
        IndexedTable fToff = cm.getConstants(run, "/calibration/ftof/time_offsets");
        IndexedTable fStat = cm.getConstants(run, "/calibration/ftof/status");
        int[] panelN = {23, 62, 5};
        for (int sec = 0; sec < 6; sec++) {
            Sector sObj = (Sector) ftofDet.getAllSectors().get(sec);
            for (int pan = 0; pan < 3; pan++) {
                Layer lay = sObj.getSuperlayer(pan).getLayer(0);
                Vector3D norm = lay.getPlane().normal();
                for (int p = 0; p < panelN[pan]; p++) {
                    ScintillatorPaddle pad = (ScintillatorPaddle) lay.getAllComponents().get(p);
                    Point3D mid = pad.getMidpoint();
                    Line3D ln = pad.getLine();
                    Vector3D dir = ln.origin().vectorTo(ln.end());
                    double len = dir.mag();
                    if (len > 0) dir.scale(1.0 / len);
                    int s1 = sec + 1, l1 = pan + 1, c1 = p + 1;
                    putFloat(dos, mid.x()); putFloat(dos, mid.y()); putFloat(dos, mid.z());
                    putFloat(dos, norm.x()); putFloat(dos, norm.y()); putFloat(dos, norm.z());
                    putFloat(dos, dir.x()); putFloat(dos, dir.y()); putFloat(dos, dir.z());
                    putFloat(dos, len); putFloat(dos, 6.0);
                    putFloat(dos, fGain.getDoubleValue("mipa_left", s1, l1, c1));
                    putFloat(dos, fGain.getDoubleValue("mipa_right", s1, l1, c1));
                    putFloat(dos, fVeff.getDoubleValue("veff_left", s1, l1, c1));
                    putFloat(dos, fVeff.getDoubleValue("veff_right", s1, l1, c1));
                    putFloat(dos, fAtt.getDoubleValue("attlen_left", s1, l1, c1));
                    putFloat(dos, fAtt.getDoubleValue("attlen_right", s1, l1, c1));
                    putFloat(dos, fTdc.getDoubleValue("left", s1, l1, c1));
                    putFloat(dos, fTdc.getDoubleValue("right", s1, l1, c1));
                    putFloat(dos, fToff.getDoubleValue("left_right", s1, l1, c1));
                    putFloat(dos, fToff.getDoubleValue("paddle2paddle", s1, l1, c1));
                    putFloat(dos, fToff.getDoubleValue("rfpad", s1, l1, c1));
                    putFloat(dos, (double) (fStat.getIntValue("stat_left", s1, l1, c1) | fStat.getIntValue("stat_right", s1, l1, c1)));
                }
            }
        }

        // ---- ECAL SECTION ---- (6 sectors x 3 planes x 6 floats; 6 x 9 x 68 x 16 floats incl. a2 & exact dist_edge!)
        IndexedTable eGain = cm.getConstants(run, "/calibration/ec/gain");
        IndexedTable eGGS  = cm.getConstants(run, "/calibration/ec/global_gain_shift");
        IndexedTable eAtt  = cm.getConstants(run, "/calibration/ec/attenuation");
        IndexedTable eVeff = cm.getConstants(run, "/calibration/ec/effective_velocity");
        IndexedTable eTime = cm.getConstants(run, "/calibration/ec/timing");
        IndexedTable eStat = cm.getConstants(run, "/calibration/ec/status");
        double ggs = eGGS.hasEntry(0, 0, 0) ? eGGS.getDoubleValue("gain_shift", 0, 0, 0) : 1.0;
        for (int sec = 0; sec < 6; sec++) {
            Sector sObj = (Sector) ecDet.getAllSectors().get(sec);
            for (int cal = 0; cal < 3; cal++) {
                Plane3D pl = sObj.getSuperlayer(cal).getLayer(0).getPlane();
                putFloat(dos, pl.point().x()); putFloat(dos, pl.point().y()); putFloat(dos, pl.point().z());
                putFloat(dos, pl.normal().x()); putFloat(dos, pl.normal().y()); putFloat(dos, pl.normal().z());
            }
        }
        double hL_pcal = 394.2 * 0.5;
        double hyp_pcal = Math.sqrt(hL_pcal * hL_pcal + 385.2 * 385.2);
        double proj_pcal = 4.5 * (hL_pcal / hyp_pcal); // exact ECCommon.java line 217!
        for (int sec = 0; sec < 6; sec++) {
            Sector sObj = (Sector) ecDet.getAllSectors().get(sec);
            for (int layIdx = 0; layIdx < 9; layIdx++) {
                int sl = layIdx / 3;
                int vw = layIdx % 3;
                Layer lay = sObj.getSuperlayer(sl).getLayer(vw);
                int nComp = lay.getNumComponents();
                ScintillatorPaddle firstPad = (ScintillatorPaddle) lay.getAllComponents().get(0);
                ScintillatorPaddle lastPad  = (ScintillatorPaddle) lay.getAllComponents().get(nComp - 1);
                for (int comp = 0; comp < 68; comp++) {
                    if (comp < nComp) {
                        ScintillatorPaddle pad = (ScintillatorPaddle) lay.getAllComponents().get(comp);
                        Line3D ln = pad.getLine();
                        int s1 = sec + 1, l1 = layIdx + 1, c1 = comp + 1;
                        double distEdge = ln.origin().distance(firstPad.getLine().origin());
                        if (l1 == 2 || l1 == 3) {
                            distEdge = ln.origin().distance(lastPad.getLine().origin()) + proj_pcal;
                        }
                        putFloat(dos, ln.origin().x()); putFloat(dos, ln.origin().y()); putFloat(dos, ln.origin().z());
                        putFloat(dos, ln.end().x());    putFloat(dos, ln.end().y());    putFloat(dos, ln.end().z());
                        putFloat(dos, eGain.getDoubleValue("gain", s1, l1, c1) * ggs);
                        putFloat(dos, eAtt.getDoubleValue("A", s1, l1, c1));
                        putFloat(dos, eAtt.getDoubleValue("B", s1, l1, c1));
                        putFloat(dos, eAtt.getDoubleValue("C", s1, l1, c1));
                        putFloat(dos, eVeff.getDoubleValue("veff", s1, l1, c1));
                        putFloat(dos, eTime.getDoubleValue("a0", s1, l1, c1));
                        putFloat(dos, eTime.getDoubleValue("a1", s1, l1, c1));
                        putFloat(dos, eTime.getDoubleValue("a2", s1, l1, c1));
                        putFloat(dos, distEdge);
                        putFloat(dos, (double) eStat.getIntValue("status", s1, l1, c1));
                    } else {
                        for (int z = 0; z < 16; z++) putFloat(dos, 0.0);
                    }
                }
            }
        }

        // ---- HTCC SECTION ---- (6 sectors x 2 halves x 4 rings x 3 floats)
        IndexedTable hGain = cm.getConstants(run, "/calibration/htcc/gain");
        IndexedTable hTime = cm.getConstants(run, "/calibration/htcc/time");
        IndexedTable hStat = cm.getConstants(run, "/calibration/htcc/status");
        for (int sec = 1; sec <= 6; sec++) {
            for (int lay = 1; lay <= 2; lay++) {
                for (int comp = 1; comp <= 4; comp++) {
                    putFloat(dos, hGain.getDoubleValue("gain", sec, lay, comp));
                    putFloat(dos, hTime.getDoubleValue("shift", sec, lay, comp));
                    putFloat(dos, (double) hStat.getIntValue("status", sec, lay, comp));
                }
            }
        }

        // ---- CTOF SECTION ---- (48 paddles x 17 floats incl. exact phi & rfpad!)
        IndexedTable ctGain = cm.getConstants(run, "/calibration/ctof/gain_balance");
        IndexedTable ctVeff = cm.getConstants(run, "/calibration/ctof/effective_velocity");
        IndexedTable ctAtt  = cm.getConstants(run, "/calibration/ctof/attenuation");
        IndexedTable ctTdc  = cm.getConstants(run, "/calibration/ctof/tdc_conv");
        IndexedTable ctToff = cm.getConstants(run, "/calibration/ctof/time_offsets");
        IndexedTable ctStat = cm.getConstants(run, "/calibration/ctof/status");
        double[] cgR=new double[48], cgThk=new double[48], cgLen=new double[48], cgOff=new double[48], cgAng=new double[48];
        for (int k=0; k<48; k++) { cgR[k]=25.11; cgThk[k]=3.0226; cgLen[k]=88.9; cgOff[k]=-8.987; cgAng[k]=(k+0.5)*7.5; }
        {
            String t = "/geometry/ctof/ctof";
            for (int r=0; r<dcpRaw.length(t+"/component"); r++) {
                int c = dcpRaw.getInteger(t+"/component", r) - 1;
                if (c >= 0 && c < 48) {
                    cgR[c]   = dcpRaw.getDouble(t+"/radius", r);
                    cgThk[c] = dcpRaw.getDouble(t+"/thickness", r);
                    cgLen[c] = dcpRaw.getDouble(t+"/length", r);
                    cgOff[c] = dcpRaw.getDouble(t+"/offset", r);
                    cgAng[c] = dcpRaw.getDouble(t+"/angle", r);
                }
            }
        }
        for (int p = 0; p < 48; p++) {
            double R = cgR[p] + 0.5 * cgThk[p];
            double phi = Math.toRadians(cgAng[p]);
            int c1 = p + 1;
            putFloat(dos, R * Math.cos(phi)); putFloat(dos, R * Math.sin(phi)); putFloat(dos, cgOff[p]);
            putFloat(dos, cgLen[p]); putFloat(dos, phi);
            putFloat(dos, ctGain.getDoubleValue("mipa_upstream", 1, 1, c1));
            putFloat(dos, ctGain.getDoubleValue("mipa_downstream", 1, 1, c1));
            putFloat(dos, ctVeff.getDoubleValue("veff_upstream", 1, 1, c1));
            putFloat(dos, ctVeff.getDoubleValue("veff_downstream", 1, 1, c1));
            putFloat(dos, ctAtt.getDoubleValue("attlen_upstream", 1, 1, c1));
            putFloat(dos, ctAtt.getDoubleValue("attlen_downstream", 1, 1, c1));
            putFloat(dos, ctTdc.getDoubleValue("upstream", 1, 1, c1));
            putFloat(dos, ctTdc.getDoubleValue("downstream", 1, 1, c1));
            putFloat(dos, ctToff.getDoubleValue("upstream_downstream", 1, 1, c1));
            putFloat(dos, ctToff.getDoubleValue("paddle2paddle", 1, 1, c1));
            putFloat(dos, ctToff.getDoubleValue("rfpad", 1, 1, c1));
            putFloat(dos, (double) (ctStat.getIntValue("stat_upstream", 1, 1, c1) | ctStat.getIntValue("stat_downstream", 1, 1, c1)));
        }

        // ---- EB Electron SF params ---- (6 sectors x 8 floats)
        IndexedTable eSF = cm.getConstants(run, "/calibration/eb/electron_sf");
        for (int sec = 1; sec <= 6; sec++) {
            putFloat(dos, eSF.getDoubleValue("sf1", sec, 0, 0));
            putFloat(dos, eSF.getDoubleValue("sf2", sec, 0, 0));
            putFloat(dos, eSF.getDoubleValue("sf3", sec, 0, 0));
            putFloat(dos, eSF.getDoubleValue("sf4", sec, 0, 0));
            putFloat(dos, eSF.getDoubleValue("sfs1", sec, 0, 0));
            putFloat(dos, eSF.getDoubleValue("sfs2", sec, 0, 0));
            putFloat(dos, eSF.getDoubleValue("sfs3", sec, 0, 0));
            putFloat(dos, eSF.getDoubleValue("sfs4", sec, 0, 0));
        }

        // ---- BST (SVT) EXACT GEOMETRY (6 layers x 18 sectors x 13 floats, shifted tz=-3.0 cm!) ----
        double[][][] bstC = new double[6][18][3], bstUx = new double[6][18][3], bstUy = new double[6][18][3], bstUz = new double[6][18][3];
        double[][] bstValid = new double[6][18];
        {
            Map<String, double[]> posMap = new HashMap<>(), rotMap = new HashMap<>();
            List<String> lines = Files.readAllLines(Paths.get(bstGeomTxt));
            for (String ln : lines) {
                String[] parts = ln.split("\\|");
                if (parts.length < 8) continue;
                String nm = parts[0].trim();
                String[] ps = parts[3].trim().split("\\s+");
                String[] rs = parts[4].trim().split("\\s+");
                double[] pv = new double[3], rv = new double[3];
                for (int i=0; i<3 && i<ps.length; i++) {
                    String tok = ps[i];
                    if (tok.endsWith("*cm")) pv[i] = Double.parseDouble(tok.replace("*cm",""));
                    else if (tok.endsWith("*mm")) pv[i] = 0.1 * Double.parseDouble(tok.replace("*mm",""));
                    else pv[i] = Double.parseDouble(tok);
                }
                int roff = (rs.length >= 4 && rs[0].contains("ordered")) ? 2 : 0;
                for (int i=0; i<3 && i+roff<rs.length; i++) {
                    String tok = rs[i+roff];
                    if (tok.endsWith("*deg")) rv[i] = Math.toRadians(Double.parseDouble(tok.replace("*deg","")));
                    else if (tok.endsWith("*rad")) rv[i] = Double.parseDouble(tok.replace("*rad",""));
                    else rv[i] = Double.parseDouble(tok);
                }
                posMap.put(nm, pv); rotMap.put(nm, rv);
            }
            int[] nsecR = {10, 14, 18};
            for (int reg=1; reg<=3; reg++) {
                for (int mod=1; mod<=2; mod++) {
                    int lay = 2*(reg-1) + (mod-1);
                    for (int sec=1; sec<=nsecR[reg-1]; sec++) {
                        String mname = "module_m" + mod + "_s" + sec + "_r" + reg;
                        String sname = "sector" + sec + "_r" + reg;
                        String rname = "region" + reg;
                        if (!posMap.containsKey(mname) || !posMap.containsKey(sname)) continue;
                        double[] rp = posMap.containsKey(rname) ? posMap.get(rname) : new double[]{0,0,0};
                        double[] mp = posMap.get(mname);
                        double[] sp = posMap.get(sname);
                        double[] sr = rotMap.get(sname);
                        double ang = -sr[0];
                        double ca = Math.cos(ang), sa = Math.sin(ang);
                        bstC[lay][sec-1]  = new double[]{rp[0] + sp[0] + ca*mp[0] - sa*mp[1], rp[1] + sp[1] + sa*mp[0] + ca*mp[1], rp[2] + sp[2] + mp[2] + tz};
                        bstUx[lay][sec-1] = new double[]{ca, sa, 0};
                        bstUy[lay][sec-1] = new double[]{-sa, ca, 0};
                        bstUz[lay][sec-1] = new double[]{0, 0, 1};
                        bstValid[lay][sec-1] = 1.0;
                    }
                }
            }
        }
        for (int lay=0; lay<6; lay++) {
            for (int sec=0; sec<18; sec++) {
                putFloat(dos, bstC[lay][sec][0]);  putFloat(dos, bstC[lay][sec][1]);  putFloat(dos, bstC[lay][sec][2]);
                putFloat(dos, bstUx[lay][sec][0]); putFloat(dos, bstUx[lay][sec][1]); putFloat(dos, bstUx[lay][sec][2]);
                putFloat(dos, bstUy[lay][sec][0]); putFloat(dos, bstUy[lay][sec][1]); putFloat(dos, bstUy[lay][sec][2]);
                putFloat(dos, bstUz[lay][sec][0]); putFloat(dos, bstUz[lay][sec][1]); putFloat(dos, bstUz[lay][sec][2]);
                putFloat(dos, bstValid[lay][sec]);
            }
        }
        System.out.printf(Locale.US, "[CalibExport v2] BST L1 S1=(%.3f, %.3f, %.3f) cm, S2=(%.3f, %.3f, %.3f) cm%n",
            bstC[0][0][0], bstC[0][0][1], bstC[0][0][2], bstC[0][1][0], bstC[0][1][1], bstC[0][1][2]);

        // ---- BMT (MICROMEGAS) EXACT GEOMETRY (6 layers x 46 floats, shifted tz=-3.0 cm!) ----
        {
            String t = "/geometry/cvt/mvt/bmt_layer_noshim";
            int n = dcpRaw.length(t + "/Layer");
            int[] bAxis = new int[6], bNstr = new int[6];
            double[] bRad = new double[6], bZmin = new double[6], bZmax = new double[6], bDrift = new double[6];
            for (int r=0; r<n; r++) {
                int l = dcpRaw.getInteger(t+"/Layer", r) - 1;
                if (l < 0 || l >= 6) continue;
                bAxis[l]  = dcpRaw.getInteger(t+"/Axis", r);
                bRad[l]   = dcpRaw.getDouble(t+"/Radius", r) * 0.1;
                bZmin[l]  = dcpRaw.getDouble(t+"/Zmin", r) * 0.1 + tz;
                bZmax[l]  = dcpRaw.getDouble(t+"/Zmax", r) * 0.1 + tz;
                bNstr[l]  = dcpRaw.getInteger(t+"/Nstrip", r);
                bDrift[l] = dcpRaw.getDouble(t+"/Drift", r) * 0.1;
            }
            for (int l=0; l<6; l++) {
                String stbl = "/geometry/cvt/mvt/bmt_strip_L" + (l + 1);
                int ng = Math.min(16, dcpRaw.length(stbl + "/Group_size"));
                double[] gSize = new double[16], gPitch = new double[16];
                for (int g=0; g<ng; g++) {
                    gSize[g] = dcpRaw.getInteger(stbl + "/Group_size", g);
                    double p_mm = dcpRaw.getDouble(stbl + "/Pitch", g);
                    gPitch[g] = (bAxis[l] == 0) ? (p_mm * 0.1) : (p_mm / (bRad[l] * 10.0));
                }
                double ph0 = Math.toRadians(dcpRaw.getDouble(t+"/Phi_min", l));
                double ph1 = Math.toRadians(dcpRaw.getDouble(t+"/Phi_max", l));
                if (bAxis[l] == 1 && ng > 0) {
                    double mid = 0.5 * (ph0 + ph1);
                    double halfSpan = 0.5 * gSize[0] * gPitch[0];
                    ph0 = mid - halfSpan;
                    ph1 = mid + halfSpan;
                }
                double[] secShift = {Math.toRadians(120.0), 0.0, Math.toRadians(240.0)};
                double lorRad = Math.toRadians((bAxis[l] == 1) ? 29.3529 : 36.3308);
                putFloat(dos, (double) bAxis[l]);
                putFloat(dos, bRad[l]); putFloat(dos, bZmin[l]); putFloat(dos, bZmax[l]);
                for (int s=0; s<3; s++) putFloat(dos, ph0 + secShift[s]);
                for (int s=0; s<3; s++) putFloat(dos, ph1 + secShift[s]);
                putFloat(dos, bDrift[l]); putFloat(dos, lorRad);
                putFloat(dos, (double) bNstr[l]); putFloat(dos, (double) ng);
                for (int g=0; g<16; g++) putFloat(dos, gSize[g]);
                for (int g=0; g<16; g++) putFloat(dos, gPitch[g]);
                System.out.printf(Locale.US, "[CalibExport v2] BMT L%d axis=%d R=%.3f z=[%.2f,%.2f] phi0=[%.1f,%.1f] deg nstr=%d ng=%d%n",
                    l+1, bAxis[l], bRad[l], bZmin[l], bZmax[l], Math.toDegrees(ph0+secShift[0]), Math.toDegrees(ph1+secShift[0]), bNstr[l], ng);
            }
        }

        dos.flush();
        byte[] raw = baos.toByteArray();
        try (FileOutputStream fos = new FileOutputStream(outPath)) {
            fos.write(raw);
        }
        System.out.printf(Locale.US, "[CalibExport v2] Wrote %s (%d bytes, %d floats) cleanly!%n",
            outPath, raw.length, (raw.length - 8) / 4);
    }
}
