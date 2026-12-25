#include "clas12_sim_gpu_api.h"
#define CLAS12_GPU_BATCH_H
#include "clas12_reco_gpu_api.hpp"
#include "hipo_batch_io.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

using namespace clas12gpu;
using namespace clas12sim;

static std::vector<LundEvent> read_lund_inline(const std::string& path, int max_events) {
    std::vector<LundEvent> out;
    FILE* f = std::fopen(path.c_str(), "r");
    if (!f) { std::fprintf(stderr, "Cannot open LUND: %s\n", path.c_str()); return out; }
    char line[512];
    while (std::fgets(line, sizeof(line), f)) {
        if (max_events > 0 && (int)out.size() >= max_events) break;
        LundEvent ev{};
        if (std::sscanf(line, "%d %d %d %f %f %d %f %d %d %f",
                &ev.npart, &ev.atarget, &ev.ztarget, &ev.ptarget, &ev.pbeam,
                &ev.btype, &ev.ebeam, &ev.targetid, &ev.processid, &ev.weight) < 1) continue;
        if (ev.npart <= 0) continue;
        ev.parts.reserve(ev.npart);
        for (int i = 0; i < ev.npart; ++i) {
            if (!std::fgets(line, sizeof(line), f)) break;
            LundParticle pt{};
            std::sscanf(line, "%d %f %d %d %d %d %f %f %f %f %f %f %f %f",
                &pt.index, &pt.lifetime, &pt.type, &pt.pid, &pt.parent, &pt.daughter,
                &pt.px, &pt.py, &pt.pz, &pt.energy, &pt.mass, &pt.vx, &pt.vy, &pt.vz);
            ev.parts.push_back(pt);
        }
        out.push_back(std::move(ev));
    }
    std::fclose(f);
    return out;
}

static void build_host_mc_header(const std::vector<LundEvent>& lunds, int nEv, HostRawBatch& h, int mc_cap = 0) {
    h = {};
    h.view.n_events = nEv;
    h.run.assign(nEv, 11);
    h.evnum.resize(nEv);
    h.unixtime.assign(nEv, 0);
    h.trigger.assign(nEv, 0);
    h.timestamp.assign(nEv, 0);
    h.cfg_type.assign(nEv, 0);
    h.cfg_mode.assign(nEv, 0);
    h.torus.assign(nEv, -1.0f);
    h.solenoid.assign(nEv, -1.0f);
    h.rf_time.assign(nEv, 124.25f);
    h.has_mc_ev.assign(nEv, 1);
    h.mc_ev.resize(nEv);
    h.mc_p_off.resize(nEv + 1, 0);
    h.mc_l_off.resize(nEv + 1, 0);
    for (int e = 0; e < nEv; ++e) {
        h.evnum[e] = e + 1;
        auto& m = h.mc_ev[e];
        m.npart = (int16_t)lunds[e].npart; m.atarget = (int16_t)lunds[e].atarget; m.ztarget = (int16_t)lunds[e].ztarget;
        m.ptarget = lunds[e].ptarget; m.pbeam = lunds[e].pbeam; m.btype = (int16_t)lunds[e].btype; m.ebeam = lunds[e].ebeam;
        m.targetid = (int16_t)lunds[e].targetid; m.processid = (int16_t)lunds[e].processid; m.weight = lunds[e].weight;
        int n_act_e = 0;
        for (const auto& pt : lunds[e].parts) {
            h.mc_l_rows.push_back({
                (int8_t)pt.index, (int8_t)pt.type, (int8_t)pt.parent, (int8_t)pt.daughter,
                pt.pid, pt.lifetime, pt.px, pt.py, pt.pz, pt.energy, pt.mass, pt.vx, pt.vy, pt.vz
            });
            if (pt.type != 1) continue;
            if (mc_cap > 0 && n_act_e >= mc_cap) break;
            ++n_act_e;
            h.mc_p_pid.push_back(pt.pid);
            h.mc_p_px.push_back(pt.px);
            h.mc_p_py.push_back(pt.py);
            h.mc_p_pz.push_back(pt.pz);
            h.mc_p_vx.push_back(pt.vx);
            h.mc_p_vy.push_back(pt.vy);
            h.mc_p_vz.push_back(pt.vz);
            h.mc_p_vt.push_back(0.0f);
        }
        h.mc_p_off[e + 1] = (int32_t)h.mc_p_pid.size();
        h.mc_l_off[e + 1] = (int32_t)h.mc_l_rows.size();
    }
    h.view.run = h.run.data(); h.view.event_num = h.evnum.data();
    h.view.torus_scale = h.torus.data(); h.view.solenoid_scale = h.solenoid.data();
    h.view.rf_time = h.rf_time.data();
    h.view.mc_part.offsets = h.mc_p_off.data(); h.view.mc_part.pid = h.mc_p_pid.data();
    h.view.mc_part.px = h.mc_p_px.data(); h.view.mc_part.py = h.mc_p_py.data(); h.view.mc_part.pz = h.mc_p_pz.data();
    h.view.mc_part.vx = h.mc_p_vx.data(); h.view.mc_part.vy = h.mc_p_vy.data(); h.view.mc_part.vz = h.mc_p_vz.data();
    h.view.mc_part.vt = h.mc_p_vt.data();
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: cuda-clas12-warp <in.lund> <out.recon.hipo|NONE> [max_events=-1] [seed=42] [kf_mode=2] [repeat_batches=1] [mc_cap=10] [n_gpus=1]\n");
        return 2;
    }
    if (std::string(argv[1]) == "--shards") {
        // Persistent-GPU multi-shard production mode: init Sim + Reco ONCE, stream shards lo..hi zero-copy in VRAM!
        // Usage: cuda-clas12-warp --shards <lund_fmt> <out_fmt> <lo> <hi> [seed_base=100000] [kf_mode=2] [mc_cap=0]
        if (argc < 6) {
            std::fprintf(stderr, "Usage: cuda-clas12-warp --shards <lund_fmt> <out_fmt> <lo> <hi> [seed_base=100000] [kf_mode=2] [mc_cap=0]\n");
            return 2;
        }
        std::string lund_fmt = argv[2];
        std::string out_fmt  = argv[3];
        int lo = std::atoi(argv[4]);
        int hi = std::atoi(argv[5]);
        uint64_t seed_base = (argc >= 7) ? std::strtoull(argv[6], nullptr, 10) : 100000ULL;
        int kf_mode        = (argc >= 8) ? std::atoi(argv[7]) : 2;
        int mc_cap         = (argc >= 9) ? std::atoi(argv[8]) : 0;

        const std::string sim_data  = "/sps/lbno/pbarham/warp_speed_20261222/gpu-detsim/data";
        const std::string reco_data = "/sps/lbno/pbarham/warp_speed_20261222/gpu-reco/data";
        const std::string mf_dir    = "/sps/lbno/pbarham/acceptance_map_regeneration_20260814/software/coatjava-10.0.7-opt-0e55e44/etc/data/magfield";

        cudaDeviceProp prop{};
        cudaGetDeviceProperties(&prop, 0);
        auto t_i0 = std::chrono::steady_clock::now();
        Clas12GpuSimulator sim;
        if (!sim.init(sim_data, mf_dir, 0, 10000)) { std::fprintf(stderr, "Sim init failed!\n"); return 1; }
        Clas12GpuRecoEngine reco;
        if (!reco.init(reco_data, mf_dir, 0, 10000, kf_mode)) { std::fprintf(stderr, "Reco init failed!\n"); return 1; }
        auto t_i1 = std::chrono::steady_clock::now();
        double init_ms = std::chrono::duration<double, std::milli>(t_i1 - t_i0).count();

        RawEventBatch d_raw{}; SimTimings sim_t{}; RecoBatchTimings reco_t{}; HostRecoStorage h_out;
        double tot_lund = 0, tot_h2d = 0, tot_sim = 0, tot_reco = 0, tot_d2h = 0, tot_write = 0;
        long tot_ev = 0;
        auto t_wall0 = std::chrono::steady_clock::now();
        for (int sid = lo; sid <= hi; ++sid) {
            char lp[1024], op[1024];
            std::snprintf(lp, sizeof(lp), lund_fmt.c_str(), sid);
            std::snprintf(op, sizeof(op), out_fmt.c_str(), sid);
            auto t0 = std::chrono::steady_clock::now();
            std::vector<LundEvent> lunds = read_lund_inline(lp, -1);
            int nEv = (int)lunds.size();
            HostRawBatch h_mc_hdr;
            build_host_mc_header(lunds, nEv, h_mc_hdr, mc_cap);
            auto t1 = std::chrono::steady_clock::now();
            sim.simulateBatchToDevice(lunds.data(), nEv, seed_base + (uint64_t)sid, d_raw, &sim_t, false);
            if (!reco.reconstructDeviceBatch(d_raw, h_out, &reco_t)) {
                std::fprintf(stderr, "reconstructDeviceBatch failed on shard %d!\n", sid); return 1;
            }
            auto t2 = std::chrono::steady_clock::now();
            if (out_fmt != "NONE") {
                write_reconhipo_from_batch(op, h_mc_hdr, h_out.view);
            }
            auto t3 = std::chrono::steady_clock::now();
            tot_lund  += std::chrono::duration<double, std::milli>(t1 - t0).count();
            tot_h2d   += sim_t.h2d_ms;
            tot_sim   += sim_t.gpu_only_ms;
            tot_reco  += reco_t.gpu_only_ms;
            tot_d2h   += reco_t.d2h_ms;
            tot_write += std::chrono::duration<double, std::milli>(t3 - t2).count();
            tot_ev    += nEv;
            if (sid == lo || sid == hi || ((sid - lo + 1) % 10 == 0)) {
                std::printf("  [shard %d] nEv=%d | Sim=%.1fms (%.0f ev/s) + Reco=%.1fms (%.0f ev/s) = %.1fms (%.0f ev/s GPU-only)\n",
                            sid, nEv, sim_t.gpu_only_ms, nEv/(sim_t.gpu_only_ms*1e-3),
                            reco_t.gpu_only_ms, nEv/(reco_t.gpu_only_ms*1e-3),
                            sim_t.gpu_only_ms + reco_t.gpu_only_ms, nEv/((sim_t.gpu_only_ms + reco_t.gpu_only_ms)*1e-3));
                std::fflush(stdout);
            }
        }
        auto t_wall1 = std::chrono::steady_clock::now();
        double wall_ms = std::chrono::duration<double, std::milli>(t_wall1 - t_wall0).count();
        size_t fb = 0, tb = 0; cudaMemGetInfo(&fb, &tb);
        double vram_mb = (double)(tb - fb) / (1024.0 * 1024.0);
        double tot_gpu = tot_sim + tot_reco;
        std::printf("\n================================================================================\n");
        std::printf("[CUDA-CLAS12-WARP v5.2 (DetSim v2.2 x Reco v5.2) ZERO-COPY VRAM] 1x %s (SM %d.%d)\n", prop.name, prop.major, prop.minor);
        std::printf("  Shards %d..%d: %ld events | Init=%.1fms | Peak VRAM=%.0f MB\n", lo, hi, tot_ev, init_ms, vram_mb);
        std::printf("  Sim=%.1fms (%.0f ev/s) | Reco=%.1fms (%.0f ev/s) | Combined GPU-ONLY=%.1fms (%.0f ev/s, %.4f ms/ev)\n",
                    tot_sim, tot_ev/(tot_sim*1e-3), tot_reco, tot_ev/(tot_reco*1e-3),
                    tot_gpu, tot_ev/(tot_gpu*1e-3), tot_gpu/tot_ev);
        std::printf("  Wall E2E (LUND=%.1fms + H2D=%.1fms + GPU=%.1fms + D2H=%.1fms + HIPO4=%.1fms): %.1fms (%.0f ev/s, %.4f ms/ev)\n",
                    tot_lund, tot_h2d, tot_gpu, tot_d2h, tot_write, wall_ms, tot_ev/(wall_ms*1e-3), wall_ms/tot_ev);
        std::printf("================================================================================\n");
        return 0;
    }

    std::string lund_path = argv[1];
    std::string out_path  = argv[2];
    int max_ev    = (argc >= 4) ? std::atoi(argv[3]) : -1;
    uint64_t seed = (argc >= 5) ? std::strtoull(argv[4], nullptr, 10) : 42ULL;
    int kf_mode   = (argc >= 6) ? std::atoi(argv[5]) : 2;
    int repeats   = (argc >= 7) ? std::atoi(argv[6]) : 1;
    int mc_cap    = (argc >= 8) ? std::atoi(argv[7]) : 0;
    int n_gpus    = (argc >= 9) ? std::atoi(argv[8]) : 1;

    int dev_cnt = 0;
    cudaGetDeviceCount(&dev_cnt);
    if (n_gpus > dev_cnt) n_gpus = dev_cnt;
    if (n_gpus < 1) n_gpus = 1;

    const std::string sim_data  = "/sps/lbno/pbarham/warp_speed_20261222/gpu-detsim/data";
    const std::string reco_data = "/sps/lbno/pbarham/warp_speed_20261222/gpu-reco/data";
    const std::string mf_dir    = "/sps/lbno/pbarham/acceptance_map_regeneration_20260814/software/coatjava-10.0.7-opt-0e55e44/etc/data/magfield";

    auto t_r0 = std::chrono::steady_clock::now();
    std::vector<LundEvent> lunds = read_lund_inline(lund_path, max_ev);
    int nEv = (int)lunds.size();
    HostRawBatch h_mc_hdr;
    build_host_mc_header(lunds, nEv, h_mc_hdr, mc_cap);
    auto t_r1 = std::chrono::steady_clock::now();
    double lund_ms = std::chrono::duration<double, std::milli>(t_r1 - t_r0).count();

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);

    if (n_gpus == 1) {
        auto t_i0 = std::chrono::steady_clock::now();
        Clas12GpuSimulator sim;
        if (!sim.init(sim_data, mf_dir, 0, nEv)) { std::fprintf(stderr, "Sim init failed!\n"); return 1; }
        Clas12GpuRecoEngine reco;
        if (!reco.init(reco_data, mf_dir, 0, nEv, kf_mode)) { std::fprintf(stderr, "Reco init failed!\n"); return 1; }
        auto t_i1 = std::chrono::steady_clock::now();
        double init_ms = std::chrono::duration<double, std::milli>(t_i1 - t_i0).count();

        RawEventBatch d_raw{};
        SimTimings sim_t{};
        RecoBatchTimings reco_t{};
        HostRecoStorage h_out;
        double sum_sim_gpu = 0.0, sum_reco_gpu = 0.0, sum_h2d = 0.0, sum_d2h = 0.0;

        for (int rep = 0; rep < repeats; ++rep) {
            sim.simulateBatchToDevice(lunds.data(), nEv, seed + (uint64_t)rep * 1000003ULL, d_raw, &sim_t, false);
            if (!reco.reconstructDeviceBatch(d_raw, h_out, &reco_t)) {
                std::fprintf(stderr, "reconstructDeviceBatch failed!\n"); return 1;
            }
            sum_sim_gpu  += sim_t.gpu_only_ms;
            sum_reco_gpu += reco_t.gpu_only_ms;
            sum_h2d      += sim_t.h2d_ms;
            sum_d2h      += reco_t.d2h_ms;
        }
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);
        double vram_mb = (double)(tot_b - free_b) / (1024.0 * 1024.0);

        double write_ms = 0.0;
        if (out_path != "NONE") {
            auto t_w0 = std::chrono::steady_clock::now();
            write_reconhipo_from_batch(out_path.c_str(), h_mc_hdr, h_out.view);
            auto t_w1 = std::chrono::steady_clock::now();
            write_ms = std::chrono::duration<double, std::milli>(t_w1 - t_w0).count();
        }

        double avg_sim  = sum_sim_gpu  / repeats;
        double avg_reco = sum_reco_gpu / repeats;
        double avg_gpu  = avg_sim + avg_reco;
        double avg_h2d  = sum_h2d / repeats;
        double avg_d2h  = sum_d2h / repeats;
        double e2e_batch_ms = lund_ms / repeats + avg_h2d + avg_gpu + avg_d2h + write_ms;

        int n_p = 0, n_e = 0, n_pfd = 0, n_pcd = 0;
        for (int e = 0; e < nEv; ++e) {
            int n = h_out.n_part[e]; n_p += n;
            for (int i = 0; i < n; ++i) {
                const auto& p = h_out.part[e * MAX_PART_PER_EV + i];
                if (p.pid == 11) ++n_e;
                else if (p.pid == 2212 && p.status < 4000) ++n_pfd;
                else if (p.pid == 2212 && p.status >= 4000) ++n_pcd;
            }
        }
        double gpu_ev_s = nEv / (avg_gpu * 1e-3);
        double e2e_ev_s = nEv / (e2e_batch_ms * 1e-3);
        std::printf("\n================================================================================\n");
        std::printf("[CUDA-CLAS12-WARP v5.2 (DetSim v2.2 x Reco v5.2) ZERO-COPY VRAM] 1x %s (SM %d.%d, %d SMs, %.1f GB)\n",
                    prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.totalGlobalMem / (1024.0*1024.0*1024.0));
        std::printf("  Batch: %d ev x %d = %d total events | Init=%.1fms | Peak VRAM=%.0f MB\n",
                    nEv, repeats, nEv * repeats, init_ms, vram_mb);
        std::printf("  Sim  (VRAM): %.2f ms (%.0f ev/s) | Reco (VRAM): %.2f ms (%.0f ev/s) | Zero disk/HIPO between Sim & Reco!\n",
                    avg_sim, nEv / (avg_sim * 1e-3), avg_reco, nEv / (avg_reco * 1e-3));
        std::printf("    Sim  breakdown: tr=%.1fms sh=%.1fms digi+cmp=%.1fms\n",
                    sim_t.transport_ms, sim_t.shower_ms, sim_t.digit_compact_ms);
        std::printf("    Reco breakdown: seg+MLTD=%.1fms HB=%.1fms T2D+TB=%.1fms Swim=%.1fms Det+CVT=%.1fms EB=%.2fms\n",
                    reco_t.seg_mltd_ms, reco_t.hb_kf_ms, reco_t.t2d_tb_kf_ms, reco_t.swim_ms, reco_t.det_cvt_ms, reco_t.eb_match_ms);
        std::printf("  Counts (last batch): HB=%d TB=%d | REC::Particle=%d (e-=%d, p_FD=%d, p_CD=%d)\n",
                    reco_t.n_hb_tracks, reco_t.n_tb_tracks, n_p, n_e, n_pfd, n_pcd);
        std::printf("  COMBINED GPU-ONLY (Sim+Reco in VRAM): %.2f ms/batch (%.4f ms/ev | %.0f ev/s)\n",
                    avg_gpu, avg_gpu / nEv, gpu_ev_s);
        std::printf("    Speedup vs 1-core gemc+cj: %.0fx (genie 500.0ms/ev) | %.0fx (anchor 375.3ms/ev) | %.0fx (prod 1458ms/ev)!!\n",
                    500.0 / (avg_gpu / nEv), 375.3 / (avg_gpu / nEv), 1458.0 / (avg_gpu / nEv));
        std::printf("  COMBINED E2E (LUND=%.1fms + H2D=%.1fms + GPU=%.1fms + D2H=%.1fms + HIPO4=%.1fms):\n",
                    lund_ms / repeats, avg_h2d, avg_gpu, avg_d2h, write_ms);
        std::printf("    %.4f ms/ev | %.0f ev/s | %.0fx vs genie 1c | %.0fx vs anchor 1c | %.0fx vs prod 1c!!\n",
                    e2e_batch_ms / nEv, e2e_ev_s, 500.0 / (e2e_batch_ms / nEv), 375.3 / (e2e_batch_ms / nEv), 1458.0 / (e2e_batch_ms / nEv));
        std::printf("================================================================================\n");
        return 0;
    }

    // Multi-GPU zero-copy VRAM scaling: N independent GPU workers running LUND -> Sim (VRAM) -> Reco (VRAM) -> D2H (+ optional HIPO4)!
    std::vector<double> g_init(n_gpus), g_gpu_ms(n_gpus), g_sim_ms(n_gpus), g_reco_ms(n_gpus), g_d2h_ms(n_gpus), g_write_ms(n_gpus), g_vram(n_gpus);
    std::vector<std::unique_ptr<Clas12GpuSimulator>> sims(n_gpus);
    std::vector<std::unique_ptr<Clas12GpuRecoEngine>> recos(n_gpus);

    auto t_mi0 = std::chrono::steady_clock::now();
    {
        std::vector<std::thread> init_th;
        for (int g = 0; g < n_gpus; ++g) {
            init_th.emplace_back([&, g]() {
                cudaSetDevice(g);
                auto ti0 = std::chrono::steady_clock::now();
                sims[g] = std::make_unique<Clas12GpuSimulator>();
                recos[g] = std::make_unique<Clas12GpuRecoEngine>();
                sims[g]->init(sim_data, mf_dir, g, nEv);
                recos[g]->init(reco_data, mf_dir, g, nEv, kf_mode);
                // Warmup 1 pass
                RawEventBatch dr{}; SimTimings st{}; RecoBatchTimings rt{}; HostRecoStorage ho;
                sims[g]->simulateBatchToDevice(lunds.data(), nEv, seed + 9999ULL + g, dr, &st, false);
                recos[g]->reconstructDeviceBatch(dr, ho, &rt);
                cudaDeviceSynchronize();
                auto ti1 = std::chrono::steady_clock::now();
                g_init[g] = std::chrono::duration<double, std::milli>(ti1 - ti0).count();
            });
        }
        for (auto& th : init_th) th.join();
    }
    auto t_mi1 = std::chrono::steady_clock::now();
    double wall_init_ms = std::chrono::duration<double, std::milli>(t_mi1 - t_mi0).count();

    auto t_run0 = std::chrono::steady_clock::now();
    {
        std::vector<std::thread> run_th;
        for (int g = 0; g < n_gpus; ++g) {
            run_th.emplace_back([&, g]() {
                cudaSetDevice(g);
                RawEventBatch dr{}; SimTimings st{}; RecoBatchTimings rt{}; HostRecoStorage ho;
                double sm = 0, rm = 0, dm = 0, wm = 0;
                for (int r = 0; r < repeats; ++r) {
                    sims[g]->simulateBatchToDevice(lunds.data(), nEv, seed + (uint64_t)(g * 1000 + r) * 1000003ULL, dr, &st, false);
                    recos[g]->reconstructDeviceBatch(dr, ho, &rt);
                    sm += st.gpu_only_ms;
                    rm += rt.gpu_only_ms;
                    dm += rt.d2h_ms;
                    if (out_path != "NONE") {
                        auto tw0 = std::chrono::steady_clock::now();
                        std::string fp = out_path + ".g" + std::to_string(g) + ".r" + std::to_string(r) + ".hipo";
                        write_reconhipo_from_batch(fp.c_str(), h_mc_hdr, ho.view);
                        auto tw1 = std::chrono::steady_clock::now();
                        wm += std::chrono::duration<double, std::milli>(tw1 - tw0).count();
                    }
                }
                size_t fb = 0, tb = 0; cudaMemGetInfo(&fb, &tb);
                g_sim_ms[g] = sm; g_reco_ms[g] = rm; g_gpu_ms[g] = sm + rm; g_d2h_ms[g] = dm; g_write_ms[g] = wm;
                g_vram[g] = (double)(tb - fb) / (1024.0 * 1024.0);
            });
        }
        for (auto& th : run_th) th.join();
    }
    auto t_run1 = std::chrono::steady_clock::now();
    double wall_run_ms = std::chrono::duration<double, std::milli>(t_run1 - t_run0).count();

    long total_ev = (long)nEv * repeats * n_gpus;
    double max_gpu_ms = 0, avg_sim = 0, avg_reco = 0, max_vram = 0;
    for (int g = 0; g < n_gpus; ++g) {
        if (g_gpu_ms[g] > max_gpu_ms) max_gpu_ms = g_gpu_ms[g];
        avg_sim += g_sim_ms[g] / n_gpus;
        avg_reco += g_reco_ms[g] / n_gpus;
        if (g_vram[g] > max_vram) max_vram = g_vram[g];
    }
    double gpu_ev_s = total_ev / (max_gpu_ms * 1e-3);
    double wall_e2e_ms = wall_run_ms + lund_ms;
    double wall_ev_s = total_ev / (wall_e2e_ms * 1e-3);
    std::printf("\n================================================================================\n");
    std::printf("[CUDA-CLAS12-WARP v5.2 (DetSim v2.2 x Reco v5.2) MULTI-GPU ZERO-COPY VRAM] %dx %s (SM %d.%d)\n",
                n_gpus, prop.name, prop.major, prop.minor);
    std::printf("  Total: %ld events (%d GPUs x %d ev x %d batches) | Init+Warmup=%.1fms | Peak VRAM/GPU=%.0f MB\n",
                total_ev, n_gpus, nEv, repeats, wall_init_ms, max_vram);
    std::printf("  Avg per-GPU GPU time: Sim=%.1fms + Reco=%.1fms = %.1fms (max GPU=%.1fms)\n",
                avg_sim, avg_reco, avg_sim + avg_reco, max_gpu_ms);
    std::printf("  AGGREGATE GPU-ONLY (Sim+Reco VRAM): %.0f ev/s (%.4f ms/ev) -> %.0fx vs genie 1c | %.0fx vs prod 1c!!\n",
                gpu_ev_s, max_gpu_ms / total_ev, 500.0 / (max_gpu_ms / total_ev), 1458.0 / (max_gpu_ms / total_ev));
    std::printf("  AGGREGATE WALL E2E (%s): %.1f ms -> %.0f ev/s (%.4f ms/ev) -> %.0fx vs genie 1c | %.0fx vs prod 1c!!\n",
                (out_path == "NONE" ? "LUND+H2D+Sim+Reco+D2H" : "LUND+H2D+Sim+Reco+D2H+HIPO4"),
                wall_e2e_ms, wall_ev_s, wall_e2e_ms / total_ev, 500.0 / (wall_e2e_ms / total_ev), 1458.0 / (wall_e2e_ms / total_ev));
    std::printf("================================================================================\n");
    return 0;
}
