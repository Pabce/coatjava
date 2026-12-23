package org.jlab.clas.gpu;

import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.*;

public final class GpuBridge {
    private static volatile boolean enabled = false;
    private static volatile int dcKfMode = 0; // 0=FP32 exact (IEEE), 1=FP32 turbo, 2=FP64 exact
    public static final AtomicLong gpuDcKfCalls = new AtomicLong(0);
    public static final AtomicLong gpuDcKfTracks = new AtomicLong(0);
    public static final AtomicLong gpuDcKfNs = new AtomicLong(0);

    private static volatile Semaphore cpuPermit = null;
    private static volatile int batchTarget = 1;
    private static volatile boolean phaseMode = false;
    private static final Object queueLock = new Object();
    private static int activeWorkers = 0;
    private static int inGpuWait = 0;
    private static List<DcKfReq> pendingReqs = new ArrayList<>(1024);

    private static final Object dispatchLock = new Object();
    private static int flatCap = 0;
    private static double[] flatHdr = null;
    private static float[]  flatMeas = null;
    private static double[] flatOutS = null;
    private static float[]  flatOutT = null;

    public static final class DcKfReq {
        public final double[] hdr = new double[36];
        public final float[]  meas = new float[36 * 13];
        public final double[] outState = new double[71];
        public final float[]  outTraj = new float[36 * 8];
        public final CountDownLatch done = new CountDownLatch(1);
    }

    public static native boolean nativeInit(
        String torusPath, String solPath, String clsPath, String fixPath,
        float torScale, float solScale, float solShiftZ, float[] zBounds);

    public static native void nativeRunDcKfBatch(
        int nTracks, double[] hdr, float[] meas, double[] outState, float[] outTraj, int mode);

    public static native void nativeRunMltdClassify(
        int N, float[] feats, float[] probs, byte[] cls);

    public static native void nativeRunMltdFix(
        int N, float[] feats, float[] fixedOut);

    public static native void nativeRunSwimBatch(
        int mode, int N, float[] states, float[] params, byte[] ok);

    public static synchronized boolean initialize(
        String libPath, String torusPath, String solPath, String clsPath, String fixPath,
        float torScale, float solScale, float solShiftZ, double[] zBoundsD,
        int mode, int targetBatchSize)
    {
        if (enabled) return true;
        System.load(libPath);
        float[] zb = new float[13];
        if (zBoundsD != null) {
            for (int i = 0; i < Math.min(13, zBoundsD.length); i++) zb[i] = (float) zBoundsD[i];
        }
        boolean ok = nativeInit(torusPath, solPath, clsPath, fixPath, torScale, solScale, solShiftZ, zb);
        if (ok) {
            dcKfMode = mode;
            batchTarget = Math.max(1, targetBatchSize);
            enabled = true;
            System.out.printf(Locale.US,
                "[GpuBridge] Initialized L40S CUDA backend (mode=%d, batchTarget=%d, tor=%.2f, sol=%.2f, solZ=%.2f)%n",
                mode, batchTarget, torScale, solScale, solShiftZ);
        }
        return ok;
    }

    public static boolean isEnabled() { return enabled; }
    public static void setCpuSemaphore(Semaphore sem) { cpuPermit = sem; }

    public static void beginPhase(int nPhaseWorkers, int targetBatch) {
        synchronized (queueLock) {
            activeWorkers = nPhaseWorkers;
            inGpuWait = 0;
            batchTarget = Math.max(1, targetBatch);
            pendingReqs.clear();
            phaseMode = true;
        }
    }

    public static void endPhase() {
        List<DcKfReq> rem = null;
        synchronized (queueLock) {
            phaseMode = false;
            if (!pendingReqs.isEmpty()) {
                rem = pendingReqs;
                pendingReqs = new ArrayList<>(1024);
                inGpuWait = 0;
            }
            activeWorkers = 0;
        }
        if (rem != null) executeGpuBatch(rem);
    }

    public static void workerPhaseDone() {
        List<DcKfReq> toRun = null;
        synchronized (queueLock) {
            activeWorkers--;
            if (phaseMode && !pendingReqs.isEmpty() && inGpuWait >= activeWorkers) {
                toRun = pendingReqs;
                pendingReqs = new ArrayList<>(1024);
                inGpuWait -= toRun.size();
            }
        }
        if (toRun != null) executeGpuBatch(toRun);
    }

    public static void submitDcKf(DcKfReq req) {
        if (!phaseMode || batchTarget <= 1) {
            long t0 = System.nanoTime();
            nativeRunDcKfBatch(1, req.hdr, req.meas, req.outState, req.outTraj, dcKfMode);
            gpuDcKfNs.addAndGet(System.nanoTime() - t0);
            gpuDcKfCalls.incrementAndGet();
            gpuDcKfTracks.incrementAndGet();
            return;
        }
        Semaphore sem = cpuPermit;
        if (sem != null) sem.release();
        try {
            List<DcKfReq> toRun = null;
            synchronized (queueLock) {
                pendingReqs.add(req);
                inGpuWait++;
                if (pendingReqs.size() >= batchTarget || inGpuWait >= activeWorkers) {
                    toRun = pendingReqs;
                    pendingReqs = new ArrayList<>(1024);
                    inGpuWait -= toRun.size();
                }
            }
            if (toRun != null) {
                executeGpuBatch(toRun);
            } else {
                try { req.done.await(); } catch (InterruptedException ie) { Thread.currentThread().interrupt(); }
            }
        } finally {
            if (sem != null) sem.acquireUninterruptibly();
        }
    }

    private static void executeGpuBatch(List<DcKfReq> batch) {
        int n = batch.size();
        if (n <= 0) return;
        synchronized (dispatchLock) {
            if (n > flatCap) {
                flatCap = Math.max(n, Math.max(1024, flatCap * 2));
                flatHdr  = new double[flatCap * 36];
                flatMeas = new float[flatCap * 36 * 13];
                flatOutS = new double[flatCap * 71];
                flatOutT = new float[flatCap * 36 * 8];
            }
            for (int i = 0; i < n; i++) {
                DcKfReq r = batch.get(i);
                System.arraycopy(r.hdr, 0, flatHdr, i * 36, 36);
                System.arraycopy(r.meas, 0, flatMeas, i * 468, 468);
            }
            long t0 = System.nanoTime();
            nativeRunDcKfBatch(n, flatHdr, flatMeas, flatOutS, flatOutT, dcKfMode);
            gpuDcKfNs.addAndGet(System.nanoTime() - t0);
            gpuDcKfCalls.incrementAndGet();
            gpuDcKfTracks.addAndGet(n);
            for (int i = 0; i < n; i++) {
                DcKfReq r = batch.get(i);
                System.arraycopy(flatOutS, i * 71, r.outState, 0, 71);
                System.arraycopy(flatOutT, i * 288, r.outTraj, 0, 288);
            }
        }
        for (int i = 0; i < n; i++) batch.get(i).done.countDown();
    }
}
