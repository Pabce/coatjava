package org.jlab.clas.gpu;

import org.jlab.clas.reco.EngineProcessor;
import org.jlab.clas.reco.ReconstructionEngine;
import org.jlab.io.base.DataEvent;
import org.jlab.io.hipo.HipoDataSource;
import org.jlab.io.hipo.HipoDataSync;
import org.jlab.rec.dc.Constants;
import org.jlab.utils.ClaraYaml;
import org.json.JSONObject;

import java.io.FileWriter;
import java.io.PrintWriter;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;

public class GpuBatchEngineProcessor {

    @SuppressWarnings("unchecked")
    private static ReconstructionEngine[] buildChainViaEngineProcessor(
        List<JSONObject> svcDefs, ClaraYaml yaml, EngineProcessor[] outProc) throws Exception
    {
        EngineProcessor proc = new EngineProcessor();
        List<String> names = new ArrayList<>();
        for (JSONObject svc : svcDefs) {
            String name = svc.getString("name");
            String clazz = svc.getString("class");
            JSONObject filter = yaml.filter(name);
            names.add(name);
            if (filter != null && filter.length() > 0) {
                proc.addEngine(name, clazz, filter.toString());
            } else {
                proc.addEngine(name, clazz);
            }
        }
        Field fMap = EngineProcessor.class.getDeclaredField("processorEngines");
        fMap.setAccessible(true);
        Map<String, ReconstructionEngine> engines = (Map<String, ReconstructionEngine>) fMap.get(proc);
        ReconstructionEngine[] arr = new ReconstructionEngine[names.size()];
        for (int i = 0; i < names.size(); i++) arr[i] = engines.get(names.get(i));
        if (outProc != null) outProc[0] = proc;
        return arr;
    }

    private static void runSafe(ReconstructionEngine eng, DataEvent ev) {
        try { eng.processDataEvent(ev); } catch (Exception e) {}
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 4) {
            System.err.println("Usage: GpuBatchEngineProcessor <yaml> <in.hipo> <out.hipo> <report.json> "
                + "[maxEvents] [nCpu] [gpuWorkers] [gpuMode:0=fp32_exact,1=turbo,2=fp64,-1=cpu] [batchTarget] [lz4:1|2] [skipUnused:0|1]");
            System.exit(2);
        }
        String yamlPath   = args[0];
        String inPath     = args[1];
        String outPath    = args[2];
        String reportPath = args[3];
        int maxEvents     = args.length >= 5 ? Integer.parseInt(args[4]) : -1;
        int nCpu          = args.length >= 6 ? Integer.parseInt(args[5]) : 12;
        int gpuWorkers    = args.length >= 7 ? Integer.parseInt(args[6]) : 512;
        int gpuMode       = args.length >= 8 ? Integer.parseInt(args[7]) : 0;
        int batchTarget   = args.length >= 9 ? Integer.parseInt(args[8]) : 512;
        int lz4Type       = args.length >= 10 ? Integer.parseInt(args[9]) : 1;
        boolean skipUnused = args.length >= 11 && Integer.parseInt(args[10]) != 0;

        Set<String> skipSet = skipUnused ? new HashSet<>(Arrays.asList("FMT", "RICH")) : Collections.emptySet();
        Set<String> gpuPhases = new HashSet<>(Arrays.asList("DCHAI", "DCTB"));

        long t0All = System.nanoTime();
        ClaraYaml yaml = new ClaraYaml(yamlPath);
        List<JSONObject> svcDefs = new ArrayList<>();
        List<String> svcNames = new ArrayList<>();
        for (JSONObject svc : yaml.services()) {
            String nm = svc.getString("name");
            if (!skipSet.contains(nm)) {
                svcDefs.add(svc);
                svcNames.add(nm);
            }
        }

        EngineProcessor[] masterProc = new EngineProcessor[1];
        ReconstructionEngine[] masterChain = buildChainViaEngineProcessor(svcDefs, yaml, masterProc);

        if (gpuMode >= 0) {
            String cjDir = System.getenv("CLAS12DIR");
            String libPath = System.getProperty("clas12.gpu.lib");
            String dataDir = System.getProperty("clas12.gpu.data");
            String torusPath = cjDir + "/etc/data/magfield/Symm_torus_r2501_phi16_z251_24Apr2018.dat";
            String solPath   = cjDir + "/etc/data/magfield/Symm_solenoid_r601_phi1_z1201_13June2018.dat";
            String clsPath   = dataDir + "/trackClassifier.network";
            String fixPath   = dataDir + "/trackFixer.network";
            boolean ok = GpuBridge.initialize(
                libPath, torusPath, solPath, clsPath, fixPath,
                -1.0f, -1.0f, -3.0f, Constants.getInstance().Z,
                gpuMode, batchTarget);
            if (!ok) throw new RuntimeException("GpuBridge.initialize failed!");
        }

        HipoDataSource warmR = new HipoDataSource();
        warmR.open(inPath);
        List<DataEvent> warmEvs = new ArrayList<>();
        while (warmR.hasEvent() && warmEvs.size() < Math.max(4, nCpu)) warmEvs.add(warmR.getNextEvent());
        warmR.close();
        if (!warmEvs.isEmpty()) {
            for (ReconstructionEngine e : masterChain) runSafe(e, warmEvs.get(0));
        }

        ReconstructionEngine[][] cpuChains = new ReconstructionEngine[nCpu][];
        cpuChains[0] = masterChain;
        if (nCpu > 1) {
            List<JSONObject> subDefs = new ArrayList<>();
            for (JSONObject s : svcDefs) {
                if (!"MAGFIELDS".equals(s.getString("name"))) subDefs.add(s);
            }
            ExecutorService initPool = Executors.newFixedThreadPool(nCpu - 1);
            List<Future<?>> futs = new ArrayList<>();
            for (int t = 1; t < nCpu; t++) {
                final int tid = t;
                final DataEvent wev = warmEvs.get(tid % warmEvs.size());
                futs.add(initPool.submit(() -> {
                    try {
                        ReconstructionEngine[] sub = buildChainViaEngineProcessor(subDefs, yaml, null);
                        ReconstructionEngine[] aligned = new ReconstructionEngine[svcDefs.size()];
                        int si = 0;
                        for (int k = 0; k < svcDefs.size(); k++) {
                            if ("MAGFIELDS".equals(svcNames.get(k))) aligned[k] = masterChain[k];
                            else aligned[k] = sub[si++];
                        }
                        for (int k = 0; k < aligned.length; k++) {
                            if (!"MAGFIELDS".equals(svcNames.get(k))) runSafe(aligned[k], wev);
                        }
                        cpuChains[tid] = aligned;
                    } catch (Exception e) {
                        throw new RuntimeException(e);
                    }
                }));
            }
            for (Future<?> f : futs) f.get();
            initPool.shutdown();
        }

        GpuBridge.gpuDcKfCalls.set(0);
        GpuBridge.gpuDcKfTracks.set(0);
        GpuBridge.gpuDcKfNs.set(0);

        long tInitEnd = System.nanoTime();
        double initSec = (tInitEnd - t0All) * 1e-9;

        long tRead0 = System.nanoTime();
        HipoDataSource reader = new HipoDataSource();
        reader.open(inPath);
        HipoDataSync writer = new HipoDataSync();
        writer.setCompressionType(lz4Type);
        writer.open(outPath);
        Method mUpd = EngineProcessor.class.getDeclaredMethod("updateDictionary", HipoDataSource.class, HipoDataSync.class);
        mUpd.setAccessible(true);
        mUpd.invoke(masterProc[0], reader, writer);

        List<DataEvent> events = new ArrayList<>(2048);
        while (reader.hasEvent()) {
            if (maxEvents > 0 && events.size() >= maxEvents) break;
            events.add(reader.getNextEvent());
        }
        reader.close();
        long tRead1 = System.nanoTime();
        int nEv = events.size();

        int nSvc = svcDefs.size();
        AtomicLong[] svcCpuNs = new AtomicLong[nSvc];
        for (int s = 0; s < nSvc; s++) svcCpuNs[s] = new AtomicLong(0);
        double[] phaseWallMs = new double[nSvc];

        ExecutorService cpuPool = Executors.newFixedThreadPool(nCpu);
        int actualGpuWorkers = Math.min(nEv, Math.max(nCpu, gpuWorkers));
        ExecutorService gpuPool = (gpuMode >= 0 && actualGpuWorkers > 1)
            ? Executors.newFixedThreadPool(actualGpuWorkers) : null;

        long tProc0 = System.nanoTime();

        int idxSvc = 0;
        while (idxSvc < nSvc) {
            String nm = svcNames.get(idxSvc);
            if (gpuMode >= 0 && gpuPhases.contains(nm) && actualGpuWorkers > 1) {
                final int sIdx = idxSvc;
                final ReconstructionEngine sharedEng = masterChain[sIdx];
                long tp0 = System.nanoTime();
                Semaphore cpuSem = new Semaphore(nCpu);
                GpuBridge.setCpuSemaphore(cpuSem);
                GpuBridge.beginPhase(actualGpuWorkers, batchTarget);
                AtomicInteger nextEv = new AtomicInteger(0);
                CountDownLatch latch = new CountDownLatch(actualGpuWorkers);
                for (int w = 0; w < actualGpuWorkers; w++) {
                    gpuPool.submit(() -> {
                        cpuSem.acquireUninterruptibly();
                        try {
                            while (true) {
                                int e = nextEv.getAndIncrement();
                                if (e >= nEv) break;
                                long ts0 = System.nanoTime();
                                runSafe(sharedEng, events.get(e));
                                svcCpuNs[sIdx].addAndGet(System.nanoTime() - ts0);
                            }
                        } finally {
                            GpuBridge.workerPhaseDone();
                            cpuSem.release();
                            latch.countDown();
                        }
                    });
                }
                latch.await();
                GpuBridge.endPhase();
                GpuBridge.setCpuSemaphore(null);
                phaseWallMs[sIdx] = (System.nanoTime() - tp0) * 1e-6;
                idxSvc++;
            } else {
                int startS = idxSvc;
                int endS = startS + 1;
                while (endS < nSvc && !(gpuMode >= 0 && gpuPhases.contains(svcNames.get(endS)) && actualGpuWorkers > 1)) {
                    endS++;
                }
                final int s0 = startS, s1 = endS;
                long tp0 = System.nanoTime();
                if (nCpu <= 1) {
                    for (int e = 0; e < nEv; e++) {
                        DataEvent ev = events.get(e);
                        for (int s = s0; s < s1; s++) {
                            long ts0 = System.nanoTime();
                            runSafe(cpuChains[0][s], ev);
                            svcCpuNs[s].addAndGet(System.nanoTime() - ts0);
                        }
                    }
                } else {
                    AtomicInteger nextEv = new AtomicInteger(0);
                    CountDownLatch latch = new CountDownLatch(nCpu);
                    for (int t = 0; t < nCpu; t++) {
                        final int tid = t;
                        cpuPool.submit(() -> {
                            try {
                                ReconstructionEngine[] ch = cpuChains[tid];
                                while (true) {
                                    int e = nextEv.getAndIncrement();
                                    if (e >= nEv) break;
                                    DataEvent ev = events.get(e);
                                    for (int s = s0; s < s1; s++) {
                                        long ts0 = System.nanoTime();
                                        runSafe(ch[s], ev);
                                        svcCpuNs[s].addAndGet(System.nanoTime() - ts0);
                                    }
                                }
                            } finally {
                                latch.countDown();
                            }
                        });
                    }
                    latch.await();
                }
                phaseWallMs[s0] = (System.nanoTime() - tp0) * 1e-6;
                idxSvc = endS;
            }
        }

        long tProc1 = System.nanoTime();
        cpuPool.shutdown();
        if (gpuPool != null) gpuPool.shutdown();

        long tWrite0 = System.nanoTime();
        for (int e = 0; e < nEv; e++) writer.writeEvent(events.get(e));
        writer.close();
        long tWrite1 = System.nanoTime();

        double readMs  = (tRead1 - tRead0) * 1e-6;
        double procMs  = (tProc1 - tProc0) * 1e-6;
        double writeMs = (tWrite1 - tWrite0) * 1e-6;
        double e2eMs   = readMs + procMs + writeMs;
        double msPerEv = e2eMs / Math.max(1, nEv);
        double evPerS  = 1000.0 / msPerEv;

        System.out.printf(Locale.US,
            "[GpuBatchReco-Phase] events=%d cpus=%d gpuWorkers=%d gpuMode=%d batchTarget=%d lz4=%d skipUnused=%b%n" +
            "  init=%.2fs | read=%.1fms proc=%.1fms write=%.1fms | E2E=%.1fms (%.3f ms/ev, %.1f ev/s)%n" +
            "  GPU DC_KF: calls=%d tracks=%d total_gpu_ms=%.2f (avg %.3f ms/call, %.1f trk/call)%n" +
            "  Speedup vs 66.14ms(2k full-JIT 4G)=%.2fx | vs 105.19ms(anchor)=%.2fx | vs 1023.8ms(prod)=%.1fx%n",
            nEv, nCpu, actualGpuWorkers, gpuMode, batchTarget, lz4Type, skipUnused,
            initSec, readMs, procMs, writeMs, e2eMs, msPerEv, evPerS,
            GpuBridge.gpuDcKfCalls.get(), GpuBridge.gpuDcKfTracks.get(),
            GpuBridge.gpuDcKfNs.get() * 1e-6,
            GpuBridge.gpuDcKfCalls.get() > 0 ? (GpuBridge.gpuDcKfNs.get() * 1e-6 / GpuBridge.gpuDcKfCalls.get()) : 0.0,
            GpuBridge.gpuDcKfCalls.get() > 0 ? ((double)GpuBridge.gpuDcKfTracks.get() / GpuBridge.gpuDcKfCalls.get()) : 0.0,
            66.14 / msPerEv, 105.19 / msPerEv, 1023.8 / msPerEv);

        System.out.println("  Per-service CPU-ms/ev (sum across threads / nEv) | Phase wall-ms:");
        for (int s = 0; s < nSvc; s++) {
            double cms = svcCpuNs[s].get() * 1e-6 / Math.max(1, nEv);
            if (cms >= 0.05 || phaseWallMs[s] > 0.0) {
                System.out.printf(Locale.US, "    %-10s : %6.3f cpu-ms/ev %s%n",
                    svcNames.get(s), cms,
                    phaseWallMs[s] > 0 ? String.format(Locale.US, "(phase wall %.1f ms = %.3f wall-ms/ev)", phaseWallMs[s], phaseWallMs[s]/nEv) : "");
            }
        }

        try (PrintWriter pw = new PrintWriter(new FileWriter(reportPath))) {
            pw.printf(Locale.US,
                "{\"events\":%d,\"cpus\":%d,\"gpu_workers\":%d,\"gpu_mode\":%d,\"batch_target\":%d,\"lz4\":%d,\"skip_unused\":%b,"
                + "\"init_s\":%.3f,\"read_ms\":%.2f,\"proc_ms\":%.2f,\"write_ms\":%.2f,\"e2e_ms\":%.2f,"
                + "\"ms_per_ev\":%.3f,\"ev_per_s\":%.2f,\"gpu_dckf_calls\":%d,\"gpu_dckf_tracks\":%d,\"gpu_dckf_ms\":%.3f,"
                + "\"speedup_vs_66ms\":%.2f,\"speedup_vs_105ms\":%.2f,\"speedup_vs_1024ms\":%.2f}%n",
                nEv, nCpu, actualGpuWorkers, gpuMode, batchTarget, lz4Type, skipUnused,
                initSec, readMs, procMs, writeMs, e2eMs, msPerEv, evPerS,
                GpuBridge.gpuDcKfCalls.get(), GpuBridge.gpuDcKfTracks.get(), GpuBridge.gpuDcKfNs.get() * 1e-6,
                66.14 / msPerEv, 105.19 / msPerEv, 1023.8 / msPerEv);
        }
    }
}
