package org.jlab.clas.reco;

import java.io.File;
import java.nio.file.Files;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.logging.Level;
import java.util.logging.Logger;
import org.jlab.io.base.DataEvent;
import org.jlab.io.hipo.HipoDataSource;
import org.jlab.io.hipo.HipoDataSync;
import org.jlab.utils.benchmark.ProgressPrintout;
import org.jlab.utils.options.OptionParser;
import org.jlab.clara.engine.EngineData;
import org.jlab.clara.engine.EngineDataType;
import java.util.Arrays;
import org.jlab.jnp.hipo4.data.SchemaFactory;
import org.jlab.utils.JsonUtils;
import org.json.JSONObject;
import org.jlab.logging.DefaultLogger;
import org.jlab.utils.ClaraYaml;

/**
 *
 * @author gavalian, kenjo, baltzell
 */
public class EngineProcessor {

    private final Map<String,ReconstructionEngine>  processorEngines = new LinkedHashMap<>();
    private static final Logger LOGGER = Logger.getLogger(EngineProcessor.class.getPackage().getName());
    private boolean updateDictionary = true;
    private int compressionType = Integer.getInteger("warp.hipo.compression", 1);
    private int numThreads = Math.max(1, Integer.getInteger("warp.threads", 1));

    public void setNumThreads(int threads) {
        this.numThreads = Math.max(1, threads);
    }

    public int getNumThreads() {
        return this.numThreads;
    }

    private static final class SeqEvent {
        final long seq;
        final DataEvent event;
        SeqEvent(long seq, DataEvent event) {
            this.seq = seq;
            this.event = event;
        }
    }
    private SchemaFactory banksToKeep = null;
    private final List<String> schemaExempt = Arrays.asList("RUN::config","DC::tdc");

    public EngineProcessor(){}

    private void updateDictionary(HipoDataSource source, HipoDataSync sync){
        SchemaFactory fsync = sync.getWriter().getSchemaFactory();
        SchemaFactory fsrc  = source.getReader().getSchemaFactory();
        List<String> schemaList = fsync.getSchemaKeys();
        for(int s = 0; s < schemaList.size(); s++){
            if(schemaExempt.contains(schemaList.get(s))==false){
                fsrc.remove(schemaList.get(s));
                fsrc.addSchema(fsync.getSchema(schemaList.get(s)).getCopy());
            } else {
                LOGGER.log(Level.INFO, "[dictrionary-update] schema {0} is not being updated\n", 
                        schemaList.get(s));
            }
        }
    }

    private void setBanksToKeep(String schemaDirectory) {
        if (!Files.isDirectory((new File(schemaDirectory)).toPath())) {
            LOGGER.log(Level.SEVERE, "Invalid schema directory, aborting:  "+schemaDirectory);
            System.exit(1);
        }
        LOGGER.log(Level.INFO, "Using schema directory:  "+schemaDirectory);
        banksToKeep = new SchemaFactory();
        banksToKeep.initFromDirectory(schemaDirectory);
    }

    private void removeBanks(DataEvent event) {
        if (banksToKeep != null) {
            for (String bankName : event.getBankList()) {
                if (!banksToKeep.hasSchema(bankName)) {
                    event.removeBank(bankName);
                }
            }
        }
    }

    public void initDefault(){

        String[] names = new String[]{
            "MAGFIELDS",
            "DCCR","DCHB","FTOFHB","EC","HTCC","EBHB",
            "DCTB","FTOFTB","EBTB"
        };

        String[] services = new String[]{
            "org.jlab.clas.swimtools.MagFieldsEngine",
            "org.jlab.service.dc.DCHBClustering",
            "org.jlab.service.dc.DCHBPostClusterConv",
            "org.jlab.service.ftof.FTOFHBEngine",
            "org.jlab.service.ec.ECEngine",
            "org.jlab.service.htcc.HTCCReconstructionService",
            "org.jlab.service.eb.EBHBEngine",
            "org.jlab.service.dc.DCTBEngine",
            "org.jlab.service.ftof.FTOFTBEngine",
            "org.jlab.service.eb.EBTBEngine"
        };

        for(int i = 0; i < names.length; i++){
            this.addEngine(names[i], services[i]);
        }
    }
    public void initAll(){

        String[] names = new String[]{
            "MAGFIELDS",
            "FTCAL", "FTHODO", "FTTRK", "FTEB",
            "URWELL", "DCCR", "DCHB","FTOFHB","EC","RASTER",
            "CVTFP","CTOF","CND","BAND",
            "HTCC","LTCC","EBHB",
            "DCTB","FMT","FTOFTB","CVT","EBTB",
            "RICHEB","RTPC","MC"
        };

        String[] services = new String[]{
            "org.jlab.clas.swimtools.MagFieldsEngine",
            "org.jlab.rec.ft.cal.FTCALEngine",
            "org.jlab.rec.ft.hodo.FTHODOEngine",
            "org.jlab.rec.ft.trk.FTTRKEngine",
            "org.jlab.rec.ft.FTEBEngine",
            "org.jlab.service.urwell.URWellEngine",
            "org.jlab.service.dc.DCHBClustering",
            "org.jlab.service.dc.DCHBPostClusterConv",
            "org.jlab.service.ftof.FTOFHBEngine",
            "org.jlab.service.ec.ECEngine",
            "org.jlab.service.raster.RasterEngine",
            "org.jlab.rec.cvt.services.CVTEngine",
            "org.jlab.service.ctof.CTOFEngine",
            //"org.jlab.service.cnd.CNDEngine",
            "org.jlab.service.cnd.CNDCalibrationEngine",
            "org.jlab.service.band.BANDEngine",
            "org.jlab.service.htcc.HTCCReconstructionService",
            "org.jlab.service.ltcc.LTCCEngine",
            "org.jlab.service.eb.EBHBEngine",
            "org.jlab.service.dc.DCTBEngine",
            "org.jlab.service.fmt.FMTEngine",
            "org.jlab.service.ftof.FTOFTBEngine",
            "org.jlab.rec.cvt.services.CVTSecondPassEngine",
            "org.jlab.service.eb.EBTBEngine",
            "org.jlab.rec.rich.RICHEBEngine",
            "org.jlab.service.rtpc.RTPCEngine",
            "org.jlab.service.mc.TruthMatch"
        };

        for(int i = 0; i < names.length; i++){
            this.addEngine(names[i], services[i]);
        }
    }

     public void initCaloDebug(){

        String[] names = new String[]{
            "EC","EB"
        };

        String[] services = new String[]{
            "org.jlab.service.ec.ECEngine",
            "org.jlab.service.eb.EBEngine",
        };

        for(int i = 0; i < names.length; i++){
            this.addEngine(names[i], services[i]);
        }
    }

    /**
     * add a reconstruction engine to the chain
     * @param name name of the engine in the chain
     * @param engine engine class
     */
    public void addEngine(String name, ReconstructionEngine engine){
        engine.init();
        this.processorEngines.put(name, engine);
    }

    /**
     * Adding engine to the map the order of the services matters, since they will
     * be executed in order added.
     * @param name name for the service
     * @param clazz class name including the package name
     * @param jsonConf string in json format with engine configuration
     */
    public void addEngine(String name, String clazz, String jsonConf) {
        Class c;
        try {
            c = Class.forName(clazz);
            if( ReconstructionEngine.class.isAssignableFrom(c)==true){
                ReconstructionEngine engine = (ReconstructionEngine) c.newInstance();
                if(jsonConf != null && !jsonConf.equals("null")) {
                    EngineData input = new EngineData();
                    input.setData(EngineDataType.JSON.mimeType(), jsonConf);
                    engine.configure(input);
                }
                else {
                    engine.init();
                }
                this.processorEngines.put(name == null ? engine.getName() : name, engine);
            } else {
                LOGGER.log(Level.SEVERE, ">>>> ERROR: class is not a reconstruction engine : {0}", clazz);
            }

        } catch (ClassNotFoundException | InstantiationException | IllegalAccessException ex) {
            LOGGER.log(Level.SEVERE, null, ex);
        }
    }

    /**
     * Adding engine to the map the order of the services matters, since they will
     * be executed in order added.
     * @param name name for the service
     * @param clazz class name including the package name
     */
    public void addEngine(String name, String clazz) {
        this.addEngine(name, clazz, null);
    }

    /**
     * Add reconstruction engine to the chain
     * @param clazz Engine class.
     */
    public void addEngine(String clazz) {
        this.addEngine(null, clazz, null);
    }

    /**
     * Initialize all the engines in the chain.
     */
    public void init(){
        System.out.println("\n\n\n ");
        for(Map.Entry<String,ReconstructionEngine> entry : this.processorEngines.entrySet()){
            System.out.println(String.format("   >>>>>> (*) initializing : %8s : %s",entry.getKey(),
                    entry.getValue().getClass().getName()));
            entry.getValue().init();
        }
        System.out.println("\n\n");
    }

    /**
     * process a single event through the chain.
     * @param event
     */
    public void processEvent(DataEvent event){
        for(Map.Entry<String,ReconstructionEngine> engine : this.processorEngines.entrySet()){
            try {
                engine.getValue().filterEvent(event);
            } catch (Exception e){
                LOGGER.log(Level.SEVERE, "[Exception] >>>>> engine : {0}\n\n", engine.getKey());
                e.printStackTrace();
            }
        }
    }

    public void processFile(String file, String output){
        this.processFile(file, output, -1, -1);
    }

    /**
     * process entire file through engine chain.
     * @param file input file name to process
     * @param output output filename
     * @param nskip number of events to skip
     * @param nevents number of events to process
     */
    public void processFile(String file, String output, int nskip, int nevents){
        if(file.endsWith(".hipo")==true||file.endsWith(".h5")==true
                ||file.endsWith(".h4")==true){
            // A standalone invocation writes COAT::config into the first event
            // of every output file.  Preserve that file-level contract when an
            // initialized processor is reused for a batch of input files.
            for (ReconstructionEngine engine : this.processorEngines.values()) {
                engine.wroteConfig = false;
            }
            HipoDataSource reader = new HipoDataSource();
            reader.open(file);
            
            int eventCounter = 0;
            HipoDataSync   writer = new HipoDataSync();
            writer.setCompressionType(this.compressionType);

            // this doesn't work (before or after "open"):
            //if (this.banksToKeep != null)
            //    writer.getWriter().getSchemaFactory().reduce(banksToKeep.getSchemaKeys());

            writer.open(output);

            if(updateDictionary==true)
                updateDictionary(reader, writer);
           
            if(nskip>0 && nevents>0) nevents += nskip;
            
            ProgressPrintout  progress = new ProgressPrintout();
            if (this.numThreads <= 1) {
                long t0 = System.nanoTime();
                long tAfterEv0 = t0;
                long processed = 0;
                while(reader.hasEvent()==true){
                    DataEvent event = reader.getNextEvent();
                    if(nskip<=0 || eventCounter>nskip) {
                        processEvent(event);

                        // this works:
                        removeBanks(event);

                        writer.writeEvent(event);
                        processed++;
                        if (processed == 1) tAfterEv0 = System.nanoTime();
                    }
                    eventCounter++;
                    if(nevents>0){
                        if(eventCounter>nevents) break;
                    }
                    progress.updateStatus();
                }
                progress.showStatus();
                writer.close();
                long tEnd = System.nanoTime();
                double ev0Ms = (tAfterEv0 - t0) / 1.0e6;
                double steadyMs = (tEnd - tAfterEv0) / 1.0e6;
                double wallMs = (tEnd - t0) / 1.0e6;
                long steadyN = Math.max(0L, processed - 1L);
                System.out.println(String.format(
                    "[warp-proc] threads=1 events=%d ev0_init_ms=%.2f steady_n=%d steady_wall_ms=%.2f steady_ev_per_s=%.2f steady_ms_per_ev=%.3f proc_wall_ms=%.2f agg_ev_per_s=%.2f ms_per_ev_eff=%.3f",
                    processed, ev0Ms, steadyN, steadyMs,
                    (steadyN > 0 && steadyMs > 0) ? (steadyN * 1000.0 / steadyMs) : 0.0,
                    (steadyN > 0) ? (steadyMs / steadyN) : 0.0,
                    wallMs, (processed > 0 && wallMs > 0) ? (processed * 1000.0 / wallMs) : 0.0,
                    (processed > 0) ? (wallMs / processed) : 0.0));
            } else {
                processFileParallel(reader, writer, nskip, nevents, progress);
            }
        } else {
            LOGGER.info("\n\n>>>> error in file extension (use .hipo,.h4 or .h5)\n>>>> how is this not simple ?\n");
        }
        
    }

    private void processFileParallel(HipoDataSource reader, HipoDataSync writer,
                                     int nskip, int nevents, ProgressPrintout progress) {
        final int nWorkers = this.numThreads;
        // Deep reorder window eliminates head-of-line blocking behind heavy tail events (~40 KB/event -> ~80 MB at 2048)
        final int maxInFlight = Math.max(512, nWorkers * 48);
        final int qCap = Math.max(128, nWorkers * 8);
        final java.util.concurrent.Semaphore inFlight = new java.util.concurrent.Semaphore(maxInFlight);
        final java.util.concurrent.ArrayBlockingQueue<SeqEvent> inQueue =
                new java.util.concurrent.ArrayBlockingQueue<>(qCap);
        final java.util.concurrent.ConcurrentHashMap<Long, DataEvent> completed =
                new java.util.concurrent.ConcurrentHashMap<>(maxInFlight * 2);
        final java.util.concurrent.locks.ReentrantLock writeLock = new java.util.concurrent.locks.ReentrantLock();
        final java.util.concurrent.locks.Condition writeCond = writeLock.newCondition();
        final java.util.concurrent.atomic.AtomicLong nextToWrite = new java.util.concurrent.atomic.AtomicLong(1L);
        final java.util.concurrent.atomic.AtomicBoolean readingDone = new java.util.concurrent.atomic.AtomicBoolean(false);
        final java.util.concurrent.atomic.AtomicLong totalQueued = new java.util.concurrent.atomic.AtomicLong(0L);
        final java.util.concurrent.atomic.AtomicReference<Throwable> fatalErr = new java.util.concurrent.atomic.AtomicReference<>(null);
        final SeqEvent POISON = new SeqEvent(-1L, null);

        long t0 = System.nanoTime();
        int eventCounter = 0;
        long processedCount = 0;

        // 1. Synchronously process the first unskipped event on the main thread so COAT::config,
        //    CCDB run caches, FastTable promotions, and native magnetic-field snapshots initialize cleanly.
        while (reader.hasEvent()) {
            DataEvent event = reader.getNextEvent();
            boolean take = (nskip <= 0 || eventCounter > nskip);
            eventCounter++;
            if (take) {
                processEvent(event);
                removeBanks(event);
                writer.writeEvent(event);
                processedCount = 1;
                progress.updateStatus();
                break;
            }
            if (nevents > 0 && eventCounter > nevents) {
                progress.showStatus();
                writer.close();
                return;
            }
        }
        long tAfterEv0 = System.nanoTime();
        if (processedCount == 0 || (nevents > 0 && eventCounter > nevents)) {
            progress.showStatus();
            writer.close();
            return;
        }

        // 2. Start dedicated in-order writer thread
        Thread writerThread = new Thread(() -> {
            try {
                while (true) {
                    long target = nextToWrite.get();
                    DataEvent ev = completed.remove(target);
                    if (ev != null) {
                        writer.writeEvent(ev);
                        nextToWrite.incrementAndGet();
                        inFlight.release();
                        progress.updateStatus();
                        continue;
                    }
                    if (readingDone.get() && target > totalQueued.get()) {
                        break;
                    }
                    if (fatalErr.get() != null) {
                        break;
                    }
                    writeLock.lock();
                    try {
                        if (!completed.containsKey(nextToWrite.get())
                                && !(readingDone.get() && nextToWrite.get() > totalQueued.get())
                                && fatalErr.get() == null) {
                            writeCond.await(2, java.util.concurrent.TimeUnit.MILLISECONDS);
                        }
                    } finally {
                        writeLock.unlock();
                    }
                }
            } catch (Throwable t) {
                fatalErr.compareAndSet(null, t);
            }
        }, "warp-hipo-writer");
        writerThread.start();

        // 3. Start worker threads
        Thread[] workers = new Thread[nWorkers];
        for (int w = 0; w < nWorkers; w++) {
            final int wid = w;
            workers[w] = new Thread(() -> {
                try {
                    while (true) {
                        SeqEvent item = inQueue.take();
                        if (item == POISON) break;
                        processEvent(item.event);
                        removeBanks(item.event);
                        completed.put(item.seq, item.event);
                        if (item.seq <= nextToWrite.get() + 1L) {
                            writeLock.lock();
                            try {
                                writeCond.signal();
                            } finally {
                                writeLock.unlock();
                            }
                        }
                    }
                } catch (Throwable t) {
                    fatalErr.compareAndSet(null, t);
                    writeLock.lock();
                    try { writeCond.signalAll(); } finally { writeLock.unlock(); }
                }
            }, "warp-reco-worker-" + wid);
            workers[w].start();
        }

        // 4. Main thread reads remaining events and feeds bounded queue
        long seq = 0;
        try {
            while (reader.hasEvent() && fatalErr.get() == null) {
                if (nevents > 0 && eventCounter > nevents) break;
                DataEvent event = reader.getNextEvent();
                boolean take = (nskip <= 0 || eventCounter > nskip);
                eventCounter++;
                if (take) {
                    seq++;
                    inFlight.acquire();
                    inQueue.put(new SeqEvent(seq, event));
                }
                if (nevents > 0 && eventCounter > nevents) break;
            }
            for (int w = 0; w < nWorkers; w++) {
                inQueue.put(POISON);
            }
            for (Thread worker : workers) {
                worker.join();
            }
            totalQueued.set(seq);
            readingDone.set(true);
            writeLock.lock();
            try { writeCond.signalAll(); } finally { writeLock.unlock(); }
            writerThread.join();
        } catch (InterruptedException ie) {
            Thread.currentThread().interrupt();
            fatalErr.compareAndSet(null, ie);
        }

        progress.showStatus();
        writer.close();
        if (fatalErr.get() != null) {
            throw new RuntimeException("Parallel EngineProcessor failed", fatalErr.get());
        }
        long totalEvents = processedCount + seq;
        long tEnd = System.nanoTime();
        double ev0Ms = (tAfterEv0 - t0) / 1.0e6;
        double steadyMs = (tEnd - tAfterEv0) / 1.0e6;
        double wallMs = (tEnd - t0) / 1.0e6;
        System.out.println(String.format(
                "[warp-proc] threads=%d events=%d ev0_init_ms=%.2f steady_n=%d steady_wall_ms=%.2f steady_ev_per_s=%.2f steady_ms_per_ev=%.3f proc_wall_ms=%.2f agg_ev_per_s=%.2f ms_per_ev_eff=%.3f",
                nWorkers, totalEvents, ev0Ms, seq, steadyMs,
                (seq > 0 && steadyMs > 0) ? (seq * 1000.0 / steadyMs) : 0.0,
                (seq > 0) ? (steadyMs / seq) : 0.0,
                wallMs,
                (totalEvents > 0 && wallMs > 0) ? (totalEvents * 1000.0 / wallMs) : 0.0,
                (totalEvents > 0) ? (wallMs / totalEvents) : 0.0));
    }

    /**
     * display services registered with the processor.
     */
    public void show(){
        System.out.println("----->>> EngineProcessor:");
        for(Map.Entry<String,ReconstructionEngine> entry : this.processorEngines.entrySet()){
            System.out.println(String.format("%-24s | %s", entry.getKey(),entry.getValue().getClass().getName()));
        }
    }

    public static void main(String[] args){
        OptionParser parser = new OptionParser("recon-util");
        parser.addRequired("-o","output.hipo[,output2.hipo,...]");
        parser.addRequired("-i","input.hipo[,input2.hipo,...]");
        parser.setRequiresInputList(false);
        parser.addOption("-c","0","use default configuration [0 - no, 1 - yes/default, 2 - all services] ");
        parser.addOption("-s","-1","number of events to skip");
        parser.addOption("-n","-1","number of events to process");
        parser.addOption("-y","0","yaml file");
        parser.addOption("-u","true","update dictionary from writer ? ");
        parser.addOption("-d","1","Debug level [0 - OFF, 1 - ON/default]");
        parser.addOption("-S",null,"schema directory");
        parser.addOption("-z", String.valueOf(Integer.getInteger("warp.hipo.compression", 1)), "HIPO compression type [0=none, 1=LZ4-fast, 2=LZ4-HC]");
        parser.addOption("-t", String.valueOf(Integer.getInteger("warp.threads", 1)), "number of in-process worker threads [1 = sequential]");
        parser.setDescription("previously known as notsouseful-util");

        parser.parse(args);

        if(parser.getOption("-d").intValue() == 0) DefaultLogger.initialize();
        else DefaultLogger.debug();

        List<String> services = parser.getInputList();

        String  inputFile = parser.getOption("-i").stringValue();
        String outputFile = parser.getOption("-o").stringValue();

        EngineProcessor proc = new EngineProcessor();

        int config  = parser.getOption("-c").intValue();
        int nskip   = parser.getOption("-s").intValue();
        int nevents = parser.getOption("-n").intValue();
        String yamlFileName = parser.getOption("-y").stringValue();

        String update = parser.getOption("-u").stringValue();
        if(update.contains("false")==true) proc.updateDictionary = false;
        proc.compressionType = parser.getOption("-z").intValue();
        proc.setNumThreads(parser.getOption("-t").intValue());

        if(!yamlFileName.equals("0")) {
            ClaraYaml yaml = new ClaraYaml(yamlFileName);
            if (yaml.schemaDirectory() != null) {
                proc.setBanksToKeep(yaml.schemaDirectory());
            }
            for (JSONObject service : yaml.services()) {
                JSONObject cfg = yaml.filter(service.getString("name"));
                if (cfg.length() > 0) {
                    proc.addEngine(service.getString("name"),service.getString("class"),cfg.toString());
                } else {
                    proc.addEngine(service.getString("name"),service.getString("class"));
                }
            }
        }
        else if (config>0){
            if(config>2){
                proc.initCaloDebug();
            } else if(config==2){
                proc.initAll();
            } else {
                proc.initDefault();
            }
        }
        else {
            for(String engine : services){
                System.out.println("Adding reconstruction engine " + engine);
                proc.addEngine(engine);
            }
        }

        // command-line schema overrides YAML:
        if (parser.getOption("-S").stringValue() != null)
            proc.setBanksToKeep(parser.getOption("-S").stringValue());

        String[] inputFiles = inputFile.split(",", -1);
        String[] outputFiles = outputFile.split(",", -1);
        if (inputFiles.length != outputFiles.length) {
            LOGGER.log(Level.SEVERE,
                    "Input/output batch lengths differ: {0} inputs, {1} outputs",
                    new Object[]{inputFiles.length, outputFiles.length});
            return;
        }
        for (int index = 0; index < inputFiles.length; index++) {
            if (inputFiles[index].isEmpty() || outputFiles[index].isEmpty()) {
                LOGGER.log(Level.SEVERE,
                        "Empty input/output path at batch index {0}", index);
                return;
            }
            proc.processFile(inputFiles[index], outputFiles[index], nskip, nevents);
        }
    }
}
