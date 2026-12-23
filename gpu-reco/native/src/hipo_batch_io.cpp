#include "hipo_batch_io.hpp"
#include "reader.h"
#include "writer.h"
#include "dictionary.h"
#include "bank.h"
#include "event.h"
#include <cstdio>

namespace clas12gpu {

void HostRawBatch::bind_view() {
    view.n_events = (int32_t)run.size();
    view.on_device = false;
    view.run = run.data(); view.event_num = evnum.data();
    view.torus_scale = torus.data(); view.solenoid_scale = solenoid.data(); view.rf_time = rf_time.data();

    view.mc_part.offsets = mc_p_off.data(); view.mc_part.pid = mc_p_pid.data();
    view.mc_part.px = mc_p_px.data(); view.mc_part.py = mc_p_py.data(); view.mc_part.pz = mc_p_pz.data();
    view.mc_part.vx = mc_p_vx.data(); view.mc_part.vy = mc_p_vy.data(); view.mc_part.vz = mc_p_vz.data();
    view.mc_part.vt = mc_p_vt.data(); view.mc_part.capacity = (int32_t)mc_p_pid.size();

    view.mc_true.offsets = mc_t_off.data(); view.mc_true.detector = mc_t_det.data();
    view.mc_true.pid = mc_t_pid.data(); view.mc_true.tid = mc_t_tid.data(); view.mc_true.otid = mc_t_otid.data();
    view.mc_true.totEdep = mc_t_edep.data(); view.mc_true.avgX = mc_t_x.data(); view.mc_true.avgY = mc_t_y.data();
    view.mc_true.avgZ = mc_t_z.data(); view.mc_true.avgT = mc_t_t.data(); view.mc_true.capacity = (int32_t)mc_t_pid.size();

    view.dc_tdc.offsets = dc_off.data(); view.dc_tdc.sector = dc_sec.data(); view.dc_tdc.layer = dc_lay.data();
    view.dc_tdc.component = dc_comp.data(); view.dc_tdc.order = dc_ord.data(); view.dc_tdc.tdc = dc_tdc.data();
    view.dc_tdc.capacity = (int32_t)dc_tdc.size();

    ftof_adc.bind(view.ftof_adc); ftof_tdc.bind(view.ftof_tdc);
    ecal_adc.bind(view.ecal_adc); ecal_tdc.bind(view.ecal_tdc);
    htcc_adc.bind(view.htcc_adc); htcc_tdc.bind(view.htcc_tdc);
    ctof_adc.bind(view.ctof_adc); ctof_tdc.bind(view.ctof_tdc);
    cnd_adc.bind(view.cnd_adc);   cnd_tdc.bind(view.cnd_tdc);

    view.bst_adc.offsets = bst_adc.off.data(); view.bst_adc.sector = bst_adc.sec.data();
    view.bst_adc.layer = bst_adc.lay.data(); view.bst_adc.component = bst_adc.comp.data();
    view.bst_adc.order = bst_adc.ord.data(); view.bst_adc.adc = bst_adc.adc.data();
    view.bst_adc.time = bst_adc.time.data(); view.bst_adc.ped = bst_adc.ped.data();
    view.bst_adc.capacity = (int32_t)bst_adc.adc.size();

    view.bmt_adc.offsets = bmt_adc.off.data(); view.bmt_adc.sector = bmt_adc.sec.data();
    view.bmt_adc.layer = bmt_adc.lay.data(); view.bmt_adc.component = bmt_adc.comp.data();
    view.bmt_adc.order = bmt_adc.ord.data(); view.bmt_adc.adc = bmt_adc.adc.data();
    view.bmt_adc.time = bmt_adc.time.data(); view.bmt_adc.ped = bmt_adc.ped.data();
    view.bmt_adc.capacity = (int32_t)bmt_adc.adc.size();
}

struct AdcCols { int sec, lay, comp, ord, adc, time, ped; bool ok; hipo::bank b; };
struct TdcCols { int sec, lay, comp, ord, tdc; bool ok; hipo::bank b; };

static AdcCols make_adc(hipo::dictionary& d, const char* nm) {
    AdcCols c{};
    c.ok = d.hasSchema(nm);
    if (c.ok) {
        auto sc = d.getSchema(nm);
        c.b = hipo::bank(sc);
        c.sec = sc.getEntryOrder("sector"); c.lay = sc.getEntryOrder("layer");
        c.comp = sc.getEntryOrder("component"); c.ord = sc.getEntryOrder("order");
        c.adc = sc.getEntryOrder("ADC"); c.time = sc.getEntryOrder("time"); c.ped = sc.getEntryOrder("ped");
    }
    return c;
}
static TdcCols make_tdc(hipo::dictionary& d, const char* nm) {
    TdcCols c{};
    c.ok = d.hasSchema(nm);
    if (c.ok) {
        auto sc = d.getSchema(nm);
        c.b = hipo::bank(sc);
        c.sec = sc.getEntryOrder("sector"); c.lay = sc.getEntryOrder("layer");
        c.comp = sc.getEntryOrder("component"); c.ord = sc.getEntryOrder("order");
        c.tdc = sc.getEntryOrder("TDC");
    }
    return c;
}

static inline void read_adc_fast(hipo::event& ev, AdcCols& c, HostRawBatch::VecADC& dst) {
    if (c.ok) {
        ev.getStructure(c.b);
        int nr = c.b.getRows();
        for (int r = 0; r < nr; ++r) {
            dst.sec.push_back(c.b.getByte(c.sec, r));
            dst.lay.push_back(c.b.getByte(c.lay, r));
            dst.comp.push_back(c.b.getShort(c.comp, r));
            dst.ord.push_back(c.b.getByte(c.ord, r));
            dst.adc.push_back(c.b.getInt(c.adc, r));
            dst.time.push_back(c.b.getFloat(c.time, r));
            dst.ped.push_back(c.b.getShort(c.ped, r));
        }
    }
    dst.off.push_back((int32_t)dst.adc.size());
}

static inline void read_tdc_fast(hipo::event& ev, TdcCols& c, HostRawBatch::VecTDC& dst) {
    if (c.ok) {
        ev.getStructure(c.b);
        int nr = c.b.getRows();
        for (int r = 0; r < nr; ++r) {
            dst.sec.push_back(c.b.getByte(c.sec, r));
            dst.lay.push_back(c.b.getByte(c.lay, r));
            dst.comp.push_back(c.b.getShort(c.comp, r));
            dst.ord.push_back(c.b.getByte(c.ord, r));
            dst.tdc.push_back(c.b.getInt(c.tdc, r));
        }
    }
    dst.off.push_back((int32_t)dst.tdc.size());
}

bool read_mchipo_to_batch(const std::string& path, HostRawBatch& out, int max_events) {
    hipo::reader reader;
    reader.open(path.c_str());
    hipo::dictionary dict;
    reader.readDictionary(dict);

    bool ok_cfg = dict.hasSchema("RUN::config");
    bool ok_rf  = dict.hasSchema("RUN::rf");
    bool ok_mce = dict.hasSchema("MC::Event");
    bool ok_mcp = dict.hasSchema("MC::Particle");
    bool ok_mcl = dict.hasSchema("MC::Lund");
    hipo::bank b_cfg = ok_cfg ? hipo::bank(dict.getSchema("RUN::config")) : hipo::bank();
    hipo::bank b_rf  = ok_rf  ? hipo::bank(dict.getSchema("RUN::rf"))     : hipo::bank();
    hipo::bank b_mce = ok_mce ? hipo::bank(dict.getSchema("MC::Event"))   : hipo::bank();
    hipo::bank b_mcp = ok_mcp ? hipo::bank(dict.getSchema("MC::Particle")): hipo::bank();
    hipo::bank b_mcl = ok_mcl ? hipo::bank(dict.getSchema("MC::Lund"))    : hipo::bank();

    TdcCols c_dc  = make_tdc(dict, "DC::tdc");
    AdcCols c_fa  = make_adc(dict, "FTOF::adc"); TdcCols c_ft  = make_tdc(dict, "FTOF::tdc");
    AdcCols c_ea  = make_adc(dict, "ECAL::adc"); TdcCols c_et  = make_tdc(dict, "ECAL::tdc");
    AdcCols c_ha  = make_adc(dict, "HTCC::adc"); TdcCols c_ht  = make_tdc(dict, "HTCC::tdc");
    AdcCols c_cta = make_adc(dict, "CTOF::adc"); TdcCols c_ctt = make_tdc(dict, "CTOF::tdc");
    AdcCols c_cna = make_adc(dict, "CND::adc");  TdcCols c_cnt = make_tdc(dict, "CND::tdc");
    AdcCols c_bst = make_adc(dict, "BST::adc");
    AdcCols c_bmt = make_adc(dict, "BMT::adc");

    out.mc_p_off.push_back(0); out.mc_l_off.push_back(0); out.mc_t_off.push_back(0); out.dc_off.push_back(0);
    out.ftof_adc.off.push_back(0); out.ftof_tdc.off.push_back(0);
    out.ecal_adc.off.push_back(0); out.ecal_tdc.off.push_back(0);
    out.htcc_adc.off.push_back(0); out.htcc_tdc.off.push_back(0);
    out.ctof_adc.off.push_back(0); out.ctof_tdc.off.push_back(0);
    out.cnd_adc.off.push_back(0);  out.cnd_tdc.off.push_back(0);
    out.bst_adc.off.push_back(0);  out.bmt_adc.off.push_back(0);

    hipo::event ev;
    int nev = 0;
    while (reader.next()) {
        if (max_events > 0 && nev >= max_events) break;
        reader.read(ev);

        int32_t run = 11, evn = nev + 1, ut = 0;
        int64_t trig = 0, ts = 0;
        int8_t tp = 0, md = 0;
        float tor = -1.0f, sol = -1.0f, rf = 0.0f;
        if (ok_cfg) {
            ev.getStructure(b_cfg);
            if (b_cfg.getRows() > 0) {
                run = b_cfg.getInt(0, 0); evn = b_cfg.getInt(1, 0); ut = b_cfg.getInt(2, 0);
                trig = b_cfg.getLong(3, 0); ts = b_cfg.getLong(4, 0); tp = b_cfg.getByte(5, 0);
                md = b_cfg.getByte(6, 0); tor = b_cfg.getFloat(7, 0); sol = b_cfg.getFloat(8, 0);
            }
        }
        if (ok_rf) {
            ev.getStructure(b_rf);
            for (int r = 0; r < b_rf.getRows(); ++r) {
                if (b_rf.getShort(0, r) == 1) { rf = b_rf.getFloat(1, r); break; }
            }
        }
        out.run.push_back(run); out.evnum.push_back(evn); out.unixtime.push_back(ut);
        out.trigger.push_back(trig); out.timestamp.push_back(ts);
        out.cfg_type.push_back(tp); out.cfg_mode.push_back(md);
        out.torus.push_back(tor); out.solenoid.push_back(sol); out.rf_time.push_back(rf);

        HostRawBatch::McEventRow mer{};
        uint8_t hmce = 0;
        if (ok_mce) {
            ev.getStructure(b_mce);
            if (b_mce.getRows() > 0) {
                hmce = 1;
                mer.npart = b_mce.getShort(0, 0); mer.atarget = b_mce.getShort(1, 0);
                mer.ztarget = b_mce.getShort(2, 0); mer.ptarget = b_mce.getFloat(3, 0);
                mer.pbeam = b_mce.getFloat(4, 0);
                mer.btype     = (b_mce.getSchema().getEntryType(5) == 3) ? (int16_t)b_mce.getInt(5, 0) : b_mce.getShort(5, 0);
                mer.ebeam = b_mce.getFloat(6, 0);
                mer.targetid  = (b_mce.getSchema().getEntryType(7) == 3) ? (int16_t)b_mce.getInt(7, 0) : b_mce.getShort(7, 0);
                mer.processid = (b_mce.getSchema().getEntryType(8) == 3) ? (int16_t)b_mce.getInt(8, 0) : b_mce.getShort(8, 0);
                mer.weight = b_mce.getFloat(9, 0);
            }
        }
        out.mc_ev.push_back(mer); out.has_mc_ev.push_back(hmce);

        if (ok_mcp) {
            ev.getStructure(b_mcp);
            int nr = b_mcp.getRows();
            for (int r = 0; r < nr; ++r) {
                out.mc_p_pid.push_back(b_mcp.getInt(0, r));
                out.mc_p_px.push_back(b_mcp.getFloat(1, r)); out.mc_p_py.push_back(b_mcp.getFloat(2, r)); out.mc_p_pz.push_back(b_mcp.getFloat(3, r));
                out.mc_p_vx.push_back(b_mcp.getFloat(4, r)); out.mc_p_vy.push_back(b_mcp.getFloat(5, r)); out.mc_p_vz.push_back(b_mcp.getFloat(6, r));
                out.mc_p_vt.push_back(b_mcp.getFloat(7, r));
            }
        }
        out.mc_p_off.push_back((int32_t)out.mc_p_pid.size());
        if (ok_mcl) {
            ev.getStructure(b_mcl);
            int nr = b_mcl.getRows();
            for (int r = 0; r < nr; ++r) {
                out.mc_l_rows.push_back(HostRawBatch::McLundRow{
                    (int8_t)b_mcl.getByte(0, r), (int8_t)b_mcl.getByte(2, r), (int8_t)b_mcl.getByte(4, r), (int8_t)b_mcl.getByte(5, r),
                    (int32_t)b_mcl.getInt(3, r), b_mcl.getFloat(1, r),
                    b_mcl.getFloat(6, r), b_mcl.getFloat(7, r), b_mcl.getFloat(8, r),
                    b_mcl.getFloat(9, r), b_mcl.getFloat(10, r),
                    b_mcl.getFloat(11, r), b_mcl.getFloat(12, r), b_mcl.getFloat(13, r)
                });
            }
        }
        out.mc_l_off.push_back((int32_t)out.mc_l_rows.size());
        out.mc_t_off.push_back(0); // skip MC::True parsing overhead (geometric+momentum MC::RecMatch!)

        if (c_dc.ok) {
            ev.getStructure(c_dc.b);
            int nr = c_dc.b.getRows();
            for (int r = 0; r < nr; ++r) {
                int8_t ord = c_dc.b.getByte(c_dc.ord, r);
                if (ord != 0 && ord != 2) continue;
                out.dc_sec.push_back(c_dc.b.getByte(c_dc.sec, r));
                out.dc_lay.push_back(c_dc.b.getByte(c_dc.lay, r));
                out.dc_comp.push_back(c_dc.b.getShort(c_dc.comp, r));
                out.dc_ord.push_back(ord);
                out.dc_tdc.push_back(c_dc.b.getInt(c_dc.tdc, r));
            }
        }
        out.dc_off.push_back((int32_t)out.dc_tdc.size());

        read_adc_fast(ev, c_fa, out.ftof_adc);  read_tdc_fast(ev, c_ft, out.ftof_tdc);
        read_adc_fast(ev, c_ea, out.ecal_adc);  read_tdc_fast(ev, c_et, out.ecal_tdc);
        read_adc_fast(ev, c_ha, out.htcc_adc);  read_tdc_fast(ev, c_ht, out.htcc_tdc);
        read_adc_fast(ev, c_cta, out.ctof_adc); read_tdc_fast(ev, c_ctt, out.ctof_tdc);
        read_adc_fast(ev, c_cna, out.cnd_adc);  read_tdc_fast(ev, c_cnt, out.cnd_tdc);
        read_adc_fast(ev, c_bst, out.bst_adc);
        read_adc_fast(ev, c_bmt, out.bmt_adc);
        nev++;
    }
    out.bind_view();
    return true;
}

bool write_reconhipo_from_batch(const std::string& out_path, const HostRawBatch& raw, const RecoOutputBatch& rec) {
    hipo::dictionary dict;
    hipo::schema s_cfg("RUN::config", 10000, 11);
    s_cfg.parse("run/I,event/I,unixtime/I,trigger/L,timestamp/L,type/B,mode/B,torus/F,solenoid/F");
    hipo::schema s_mce("MC::Event", 40, 1);
    s_mce.parse("npart/S,atarget/S,ztarget/S,ptarget/F,pbeam/F,btype/S,ebeam/F,targetid/S,processid/S,weight/F");
    hipo::schema s_mcp("MC::Particle", 40, 2);
    s_mcp.parse("pid/I,px/F,py/F,pz/F,vx/F,vy/F,vz/F,vt/F");
    hipo::schema s_mcl("MC::Lund", 40, 3);
    s_mcl.parse("index/B,lifetime/F,type/B,pid/I,parent/B,daughter/B,px/F,py/F,pz/F,energy/F,mass/F,vx/F,vy/F,vz/F");
    hipo::schema s_mcm("MC::RecMatch", 40, 7);
    s_mcm.parse("pindex/S,mcindex/S,player1/L,player2/L,mclayer1/L,mclayer2/L,quality/F");
    hipo::schema s_ev("REC::Event", 300, 30);
    s_ev.parse("category/L,topology/L,beamCharge/F,liveTime/D,startTime/F,RFTime/F,helicity/B,helicityRaw/B,procTime/F");
    hipo::schema s_part("REC::Particle", 300, 31);
    s_part.parse("pid/I,px/F,py/F,pz/F,vx/F,vy/F,vz/F,vt/F,charge/B,beta/F,chi2pid/F,status/S");
    hipo::schema s_cal("REC::Calorimeter", 300, 32);
    s_cal.parse("index/S,pindex/S,detector/B,sector/B,layer/B,energy/F,time/F,path/F,chi2/F,x/F,y/F,z/F,hx/F,hy/F,hz/F,lu/F,lv/F,lw/F,du/F,dv/F,dw/F,m2u/F,m2v/F,m2w/F,m3u/F,m3v/F,m3w/F,status/S");
    hipo::schema s_cher("REC::Cherenkov", 300, 33);
    s_cher.parse("index/S,pindex/S,detector/B,sector/B,nphe/F,time/F,path/F,chi2/F,x/F,y/F,z/F,dtheta/F,dphi/F,status/S");
    hipo::schema s_sci("REC::Scintillator", 300, 35);
    s_sci.parse("index/S,pindex/S,detector/B,sector/B,layer/B,component/S,energy/F,time/F,path/F,chi2/F,x/F,y/F,z/F,hx/F,hy/F,hz/F,status/S");
    hipo::schema s_trk("REC::Track", 300, 36);
    s_trk.parse("index/S,pindex/S,detector/B,sector/B,status/S,q/B,chi2/F,NDF/S,hbindex/S");
    hipo::schema s_traj("REC::Traj", 300, 40);
    s_traj.parse("pindex/S,index/S,detector/B,layer/B,x/F,y/F,z/F,cx/F,cy/F,cz/F,path/F,edge/F");

    dict.addSchema(s_cfg); dict.addSchema(s_mce); dict.addSchema(s_mcp); dict.addSchema(s_mcl); dict.addSchema(s_mcm);
    dict.addSchema(s_ev);  dict.addSchema(s_part); dict.addSchema(s_cal); dict.addSchema(s_cher);
    dict.addSchema(s_sci); dict.addSchema(s_trk);  dict.addSchema(s_traj);

    hipo::writer writer;
    writer.addDictionary(dict);
    writer.open(out_path.c_str());

    hipo::event ev;
    int nEv = rec.n_events;
    for (int e = 0; e < nEv; ++e) {
        ev.reset();
        hipo::bank b_cfg(s_cfg, 1);
        b_cfg.putInt(0, 0, raw.run[e]); b_cfg.putInt(1, 0, raw.evnum[e]);
        b_cfg.putInt(2, 0, raw.unixtime[e]); b_cfg.putLong(3, 0, raw.trigger[e]);
        b_cfg.putLong(4, 0, raw.timestamp[e]); b_cfg.putByte(5, 0, raw.cfg_type[e]);
        b_cfg.putByte(6, 0, raw.cfg_mode[e]); b_cfg.putFloat(7, 0, raw.torus[e]);
        b_cfg.putFloat(8, 0, raw.solenoid[e]);
        ev.addStructure(b_cfg);

        if (raw.has_mc_ev[e]) {
            hipo::bank b_mce(s_mce, 1);
            const auto& m = raw.mc_ev[e];
            b_mce.putShort(0, 0, m.npart); b_mce.putShort(1, 0, m.atarget);
            b_mce.putShort(2, 0, m.ztarget); b_mce.putFloat(3, 0, m.ptarget);
            b_mce.putFloat(4, 0, m.pbeam); b_mce.putShort(5, 0, m.btype);
            b_mce.putFloat(6, 0, m.ebeam); b_mce.putShort(7, 0, m.targetid);
            b_mce.putShort(8, 0, m.processid); b_mce.putFloat(9, 0, m.weight);
            ev.addStructure(b_mce);
        }
        int mp0 = raw.mc_p_off[e], mp1 = raw.mc_p_off[e + 1];
        if (mp1 > mp0) {
            hipo::bank b_mcp(s_mcp, mp1 - mp0);
            for (int r = 0; r < mp1 - mp0; ++r) {
                int idx = mp0 + r;
                b_mcp.putInt(0, r, raw.mc_p_pid[idx]);
                b_mcp.putFloat(1, r, raw.mc_p_px[idx]); b_mcp.putFloat(2, r, raw.mc_p_py[idx]); b_mcp.putFloat(3, r, raw.mc_p_pz[idx]);
                b_mcp.putFloat(4, r, raw.mc_p_vx[idx]); b_mcp.putFloat(5, r, raw.mc_p_vy[idx]); b_mcp.putFloat(6, r, raw.mc_p_vz[idx]);
                b_mcp.putFloat(7, r, raw.mc_p_vt[idx]);
            }
            ev.addStructure(b_mcp);
        }
        if ((int)raw.mc_l_off.size() > e + 1) {
            int ml0 = raw.mc_l_off[e], ml1 = raw.mc_l_off[e + 1];
            if (ml1 > ml0) {
                hipo::bank b_mcl(s_mcl, ml1 - ml0);
                for (int r = 0; r < ml1 - ml0; ++r) {
                    const auto& lr = raw.mc_l_rows[ml0 + r];
                    b_mcl.putByte(0, r, lr.index);
                    b_mcl.putFloat(1, r, lr.lifetime);
                    b_mcl.putByte(2, r, lr.type);
                    b_mcl.putInt(3, r, lr.pid);
                    b_mcl.putByte(4, r, lr.parent);
                    b_mcl.putByte(5, r, lr.daughter);
                    b_mcl.putFloat(6, r, lr.px);
                    b_mcl.putFloat(7, r, lr.py);
                    b_mcl.putFloat(8, r, lr.pz);
                    b_mcl.putFloat(9, r, lr.energy);
                    b_mcl.putFloat(10, r, lr.mass);
                    b_mcl.putFloat(11, r, lr.vx);
                    b_mcl.putFloat(12, r, lr.vy);
                    b_mcl.putFloat(13, r, lr.vz);
                }
                ev.addStructure(b_mcl);
            }
        }
        {
            hipo::bank b_ev(s_ev, 1);
            b_ev.putLong(0, 0, rec.ev_hdr[e].category); b_ev.putLong(1, 0, rec.ev_hdr[e].topology);
            b_ev.putFloat(4, 0, rec.ev_hdr[e].startTime); b_ev.putFloat(5, 0, rec.ev_hdr[e].rfTime);
            ev.addStructure(b_ev);
        }
        int np = rec.n_part[e];
        if (np > 0) {
            hipo::bank b(s_part, np);
            const RecParticleOut* src = rec.part + e * MAX_PART_PER_EV;
            for (int r = 0; r < np; ++r) {
                b.putInt(0, r, src[r].pid);
                b.putFloat(1, r, src[r].px); b.putFloat(2, r, src[r].py); b.putFloat(3, r, src[r].pz);
                b.putFloat(4, r, src[r].vx); b.putFloat(5, r, src[r].vy); b.putFloat(6, r, src[r].vz);
                b.putFloat(7, r, src[r].vt); b.putByte(8, r, src[r].charge);
                b.putFloat(9, r, src[r].beta); b.putFloat(10, r, src[r].chi2pid); b.putShort(11, r, src[r].status);
            }
            ev.addStructure(b);
        }
        int nt = rec.n_trk[e];
        if (nt > 0) {
            hipo::bank b(s_trk, nt);
            const RecTrackOut* src = rec.trk + e * MAX_TRK_PER_EV;
            for (int r = 0; r < nt; ++r) {
                b.putShort(0, r, src[r].index); b.putShort(1, r, src[r].pindex);
                b.putByte(2, r, src[r].detector); b.putByte(3, r, src[r].sector);
                b.putShort(4, r, src[r].status); b.putByte(5, r, src[r].q);
                b.putFloat(6, r, src[r].chi2); b.putShort(7, r, src[r].ndf); b.putShort(8, r, src[r].hbindex);
            }
            ev.addStructure(b);
        }
        int nc = rec.n_cal[e];
        if (nc > 0) {
            hipo::bank b(s_cal, nc);
            const RecCalOut* src = rec.cal + e * MAX_CAL_PER_EV;
            for (int r = 0; r < nc; ++r) {
                b.putShort(0, r, src[r].index); b.putShort(1, r, src[r].pindex);
                b.putByte(2, r, src[r].detector); b.putByte(3, r, src[r].sector); b.putByte(4, r, src[r].layer);
                b.putFloat(5, r, src[r].energy); b.putFloat(6, r, src[r].time); b.putFloat(7, r, src[r].path); b.putFloat(8, r, src[r].chi2);
                b.putFloat(9, r, src[r].x); b.putFloat(10, r, src[r].y); b.putFloat(11, r, src[r].z);
                b.putFloat(12, r, src[r].hx); b.putFloat(13, r, src[r].hy); b.putFloat(14, r, src[r].hz);
                b.putFloat(15, r, src[r].lu); b.putFloat(16, r, src[r].lv); b.putFloat(17, r, src[r].lw);
                b.putFloat(18, r, src[r].du); b.putFloat(19, r, src[r].dv); b.putFloat(20, r, src[r].dw);
                b.putFloat(21, r, src[r].m2u); b.putFloat(22, r, src[r].m2v); b.putFloat(23, r, src[r].m2w);
                b.putShort(27, r, src[r].status);
            }
            ev.addStructure(b);
        }
        int ns = rec.n_scint[e];
        if (ns > 0) {
            hipo::bank b(s_sci, ns);
            const RecScintOut* src = rec.scint + e * MAX_SCINT_PER_EV;
            for (int r = 0; r < ns; ++r) {
                b.putShort(0, r, src[r].index); b.putShort(1, r, src[r].pindex);
                b.putByte(2, r, src[r].detector); b.putByte(3, r, src[r].sector); b.putByte(4, r, src[r].layer);
                b.putShort(5, r, src[r].component); b.putFloat(6, r, src[r].energy); b.putFloat(7, r, src[r].time);
                b.putFloat(8, r, src[r].path); b.putFloat(9, r, src[r].chi2);
                b.putFloat(10, r, src[r].x); b.putFloat(11, r, src[r].y); b.putFloat(12, r, src[r].z);
                b.putFloat(13, r, src[r].hx); b.putFloat(14, r, src[r].hy); b.putFloat(15, r, src[r].hz);
                b.putShort(16, r, src[r].status);
            }
            ev.addStructure(b);
        }
        int nh = rec.n_cher[e];
        if (nh > 0) {
            hipo::bank b(s_cher, nh);
            const RecCherOut* src = rec.cher + e * MAX_CHER_PER_EV;
            for (int r = 0; r < nh; ++r) {
                b.putShort(0, r, src[r].index); b.putShort(1, r, src[r].pindex);
                b.putByte(2, r, src[r].detector); b.putByte(3, r, src[r].sector);
                b.putFloat(4, r, src[r].nphe); b.putFloat(5, r, src[r].time); b.putFloat(6, r, src[r].path); b.putFloat(7, r, src[r].chi2);
                b.putFloat(8, r, src[r].x); b.putFloat(9, r, src[r].y); b.putFloat(10, r, src[r].z);
                b.putFloat(11, r, src[r].dtheta); b.putFloat(12, r, src[r].dphi); b.putShort(13, r, src[r].status);
            }
            ev.addStructure(b);
        }
        int nj = rec.n_traj[e];
        if (nj > 0) {
            hipo::bank b(s_traj, nj);
            const RecTrajOut* src = rec.traj + e * MAX_TRAJ_PER_EV;
            for (int r = 0; r < nj; ++r) {
                b.putShort(0, r, src[r].pindex); b.putShort(1, r, src[r].index);
                b.putByte(2, r, src[r].detector); b.putByte(3, r, src[r].layer);
                b.putFloat(4, r, src[r].x); b.putFloat(5, r, src[r].y); b.putFloat(6, r, src[r].z);
                b.putFloat(7, r, src[r].cx); b.putFloat(8, r, src[r].cy); b.putFloat(9, r, src[r].cz);
                b.putFloat(10, r, src[r].path); b.putFloat(11, r, src[r].edge);
            }
            ev.addStructure(b);
        }
        int nm = rec.n_match[e];
        if (nm > 0) {
            hipo::bank b(s_mcm, nm);
            const McRecMatchOut* src = rec.match + e * MAX_PART_PER_EV;
            for (int r = 0; r < nm; ++r) {
                b.putShort(0, r, src[r].pindex); b.putShort(1, r, src[r].mcindex);
                b.putLong(2, r, src[r].player1); b.putLong(3, r, src[r].player2);
                b.putLong(4, r, src[r].mclayer1); b.putLong(5, r, src[r].mclayer2);
                b.putFloat(6, r, src[r].quality);
            }
            ev.addStructure(b);
        }
        writer.addEvent(ev);
    }
    writer.close();
    return true;
}

} // namespace clas12gpu
