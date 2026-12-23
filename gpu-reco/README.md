# CLAS12 GPU-Accelerated Reconstruction (`warp-coatjava-gpu`)

Three-pillar CUDA C++17 / JNI GPU reconstruction architecture for CLAS12 RG-M (`4.029 GeV` C12, `coatjava/10.0.7`), built and benchmarked on CC-IN2P3 **NVIDIA L40S (48 GB, SM 8.9)** and **NVIDIA H100 NVL (95.8 GB, SM 9.0)** GPUs.

## Architecture Overview

1. **Barrel 1 (`coatjava-gpu-jni`) — Drop-in Official 19-Service COATJAVA GPU Backend**
   - `libclas12gpu_jni.so` + `coatjava-gpu-overlay.jar` (`org.jlab.clas.gpu.GpuBatchEngineProcessor`)
   - Offloads `DCHAI` + `DCTB` 5-parameter Kalman Filter + RK4 field swimming (`Symm_torus` 3D trilinear + `Symm_solenoid` 2D bilinear) and `MLTD` neural inference across batches of 256 events (`gpuWorkers=256`) directly onto CUDA while preserving **all 19 official COATJAVA reconstruction services** (`MAGFIELDS`, `DCCR`, `DCHB`, `FTOFHB`, `EC`, `CVTFP`, `CTOF`, `CND`, `BAND`, `HTCC`, `LTCC`, `EBHB`, `DCTB`, `FMT`, `FTOFTB`, `CVT`, `EBTB`, `RICH`, `TruthMatch`).
   - Supports:
     - `mode=2` (**Exact FP64**): Bit-faithful double-precision RK4 + Kalman filter — **double strict `0.000% PASS_TIER1`** on both `genie_c12_4gev_2k` and `anchor_fd_cd_2k`.
     - `mode=4` (**AirFast FP64**): Exact stock `k->k-2->k-1` backward sweep + exact `1.0 cm` Argon MCS stepping + B-adaptive `1.5–3.0 cm` (`3.0–5.0 cm`) stepping in air gaps — **`PASS_TIER1`** (`genie2k` @ 5 cm / `anchor2k` @ 3 cm) and **`PASS_TIER2`** on the complement.
   - Lock-free `ThreadLocal` `TorusProbe` / `StandardSolenoidProbe` + `KFCovMatOps` Java overlays eliminate contention across 12 CPU threads/GPU.

2. **Barrel 2 (`cuda-clas12-reco` / `libclas12_gpu_reco.a`) — 100% Native C++17/CUDA HIPO4 Engine (ZERO JVM)**
   - End-to-end native GPU reconstruction (`mchipo -> reconhipo`) with zero JVM overhead (`~220 ms` cold start vs `~41 s` Java!):
     - Exact DC segment finding (`last_hit_w+1`), GPU `MLTD` TrackFixer + Classifier, `2^nh` per-SL L/R ambiguity + exact `polyFcnMac` T2D (`T0` + `CorrectForB`), GPU HB/TB Kalman Filter, 900-step RK4 beamline & detector swimming.
     - Exact FTOF (`time_walk = 40/sqrt(ADC)` + `rfpad`, `dt = 0.000 ns`), CTOF (`dt = 0.000 ns`), ECAL (`dist_edge` log-energy, `lv/lw = 0.000 cm`), HTCC, CND U-turn `z_hit`, BST/BMT CVT (exact BMT-C 2-point RANSAC `Z(s)`), COATJAVA 4-level trigger Event Builder (`2.004 ns` RG-M RF), and `MC::RecMatch`.
   - Exposes persistent-VRAM library API `Clas12GpuRecoEngine::reconstructDeviceBatch(d_raw, h_out, tm)` consuming `clas12gpu::RawEventBatch` (`on_device=true`) with zero intermediate host copies.

3. **Zero-Copy VRAM End-to-End Pipeline (`cuda-clas12-warp`)**
   - Directly links `libcuda_clas12_sim.a` (`Pabce/clas12Tags`, branch `warp-gemc-gpu`) with `libclas12_gpu_reco.a` via the shared `clas12gpu::RawEventBatch` device contract (`on_device=true`).
   - Runs **`LUND -> GPU Detector Simulation (VRAM) -> GPU Reconstruction (VRAM) -> reconhipo (LZ4)`** with **zero disk I/O and zero HIPO4 serialization** between simulation and reconstruction, scaling across 1x–4x GPUs (`98.8%` 4-GPU scaling efficiency!).

---

## Verified Benchmark & Physics Summary (CC-IN2P3)

*Baselines (1-core CPU)*:
- `coatjava/10.0.7` reco-only: `66.14 ms/ev` (`15.12 ev/s`, GENIE 4G) | `105.19 ms/ev` (`9.51 ev/s`, Anchor) | `1,024 ms/ev` (`0.98 ev/s`, prod).
- `gemc/5.14 + coatjava/10.0.7` combined: `500.0 ms/ev` (`2.00 ev/s`, GENIE 4G) | `375.3 ms/ev` (`2.66 ev/s`, Anchor) | `1,458 ms/ev` (`0.69 ev/s`, prod).

| System & Configuration | Hardware | Workload | GPU-Only (ev/s) | Wall E2E (ev/s) | Speedup vs 1c 4G (E2E / GPU) | Speedup vs Prod (E2E) | Physics Gate (`verify_physics.py`) |
|---|---|---|---|---|---|---|---|
| **Barrel 1E Exact FP64 (`mode=2`)** | 4x L40S + 48c | `genie_2k x4` (8k ev) | — | **403.9** (`412.6` proc) | **26.7x** (`27.3x` proc) | **413x** | **`PASS_TIER1`** (`0/93` fails, `0.000%`!) |
| **Barrel 1E Exact FP64 (`mode=2`)** | 4x L40S + 48c | `anchor_2k x4` (8k ev) | — | **241.3** (`245.2` proc) | **25.4x** (`25.8x` proc) | — | **`PASS_TIER1`** (`0/75` fails, `0.000%`!) |
| **Barrel 1E Exact FP64 (`mode=2`)** | 1x H100 NVL + 12c | `genie_2k` | — | **120.0** (`122.6` proc) | **7.94x** (1 GPU) | **123x** | **`PASS_TIER1`** (`0.000%`!) |
| **Barrel 1E AirFast FP64 (`mode=4`, 5cm)** | 4x L40S + 48c | `genie_2k x4` (8k ev) | — | **515.7** (`533.7` proc) | **34.1x** (`35.3x` proc) | **528x** | **`PASS_TIER1`** (`0` fails!) |
| **Barrel 1E AirFast FP64 (`mode=4`, 5cm)** | 4x L40S + 48c | `anchor_2k x4` (8k ev) | — | **346.6** (`352.6` proc) | **36.5x** (`37.1x` proc) | — | **`PASS_TIER2`** (`1` T1: `dphi_sig[pim_FD]=5.22%`) |
| **Barrel 1E AirFast FP64 (`mode=4`, 3cm)** | 1x H100 NVL + 12c | `genie_2k` | — | **150.9** (`154.8` proc) | **9.98x** (1 GPU) | **154x** | **`PASS_TIER1`** (`anchor2k`), **`PASS_TIER2`** (`genie2k`) |
| **Barrel 2 Native CUDA (`v2.8`)** | 1x L40S | `genie_2k` / `anchor_2k` | **5,615 / 6,327** | **4,724 / 5,252** | **312x–552x** | **4,836x–5,377x** | Hard PASS; prototype native reco (`v2.8`) |
| **Zero-Copy VRAM `cuda-clas12-warp`** | 1x L40S | `genie_50k` (`5k x 10`) | **12,443** | **11,278** (w/ HIPO4) | **5,639x** / **6,222x** | **16,443x** | Hard PASS (`genie2k/anchor2k/genie5k`) |
| **Zero-Copy VRAM `cuda-clas12-warp`** | 1x H100 NVL | `genie_50k` (`5k x 10`) | **7,424** | **7,340** (VRAM+D2H) | **3,670x** / **3,712x** | **10,701x** | Hard PASS; `100%` util, `102 W`, `5.08 GB` |
| **Zero-Copy VRAM `cuda-clas12-warp`** | **4x L40S** | **`genie_100k` (`4x5kx5`)** | **49,183** | **44,584** (w/ HIPO4) | **22,292x** / **24,591x** | **65,003x** | **`98.8%` 4-GPU scaling**, `100%` util, `4.41 GB`/GPU |

*Architectural roofline finding*: **H100 NVL** (`sm_90`, 30 FP64 TFLOPS) outperforms L40S by **+19–22% E2E** on **FP64 Barrel 1E** (`mode=2/4`), whereas **L40S** (`sm_89`, 91.6 FP32 TFLOPS @ `2520 MHz`, 142 SMs) outperforms H100 NVL (`60.3` FP32 TFLOPS @ `1785 MHz`, 132 SMs) by **1.68x** on **FP32 scalar RK4** in Barrel 2 & `cuda-clas12-warp`.

---

## Build & Run

```bash
source /usr/share/Modules/init/bash
module load HPC_GPU/nvhpc/24.5
cd gpu-reco
make all
```

### Run Barrel 1E (Drop-in Official COATJAVA on GPU, Exact FP64 `mode=2`)
```bash
export CLAS12DIR=$COATJAVA_HOME
export CCDB_CONNECTION="sqlite:///$TMPDIR/ccdb.sqlite"
export RCDB_CONNECTION="sqlite:///$TMPDIR/rcdb.sqlite"
export LD_PRELOAD=/usr/lib/jvm/java-17-openjdk/lib/libjsig.so
java -Xmx16g -Xms4g -XX:+ExitOnOutOfMemoryError \
  -DCLAS12DIR="$COATJAVA_HOME" \
  -Dclas12.gpu.lib=$BUILD_DIR/jni/libclas12gpu_jni.so \
  -Dclas12.gpu.data=/sps/lbno/pbarham/warp_speed_20261222/gpu-reco/data \
  -Dclas12.gpu.magfield=$COATJAVA_HOME/etc/data/magfield \
  -cp "$BUILD_DIR/coatjava-gpu-overlay.jar:$COATJAVA_HOME/lib/clas/*:$COATJAVA_HOME/lib/services/*:$COATJAVA_HOME/lib/utils/*" \
  org.jlab.clas.gpu.GpuBatchEngineProcessor \
  rgm_fall2021_C12_4GeV_coatjava10.0.7_ccdb_20260730.yaml \
  in.mc.hipo out.recon.hipo report.json 2000 12 256 2 256 1 0
```

### Run Barrel 2 (`cuda-clas12-reco`, Standalone Native GPU HIPO4)
```bash
$BUILD_DIR/native/cuda-clas12-reco in.mc.hipo out.recon.hipo 2000 2
```

### Run End-to-End Zero-Copy VRAM (`cuda-clas12-warp`, 1x or 4x GPUs)
```bash
# Single GPU (genie_2k, mc_cap=10):
$BUILD_DIR/native/cuda-clas12-warp genie_c12_4gev_2k.lund out.recon.hipo 2000 42 2 1 10 1
# 4x GPU multi-GPU 100k benchmark:
$BUILD_DIR/native/cuda-clas12-warp genie_c12_4gev_5k.lund out_prefix 5000 42 2 5 10 4
```
