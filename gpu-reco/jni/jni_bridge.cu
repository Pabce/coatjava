#include <jni.h>
#include <cstdio>
#include <cstring>
#include <vector>
#include <mutex>
#include "clas12_gpu_magfield.cuh"
#include "clas12_gpu_mltd.cuh"
#include "clas12_gpu_dc_kf.cuh"
#include "clas12_gpu_swim.cuh"

using namespace clas12gpu;

namespace {
    std::mutex g_gpu_mtx;
    bool g_initialized = false;
    MagFieldHost g_mf;
    MLTDGpuEngine g_mltd;
    DCZBounds g_zb{};

    // Persistent reusable GPU & pinned-host batch buffers (zero per-batch cudaMalloc!)
    int g_dc_cap = 0;
    DCTrackInput*  h_dc_in  = nullptr;
    DCTrackOutput* h_dc_out = nullptr;
    DCTrackInput*  d_dc_in  = nullptr;
    DCTrackOutput* d_dc_out = nullptr;

    int g_mltd_cap = 0;
    float  *h_mf_in = nullptr, *d_mf_in = nullptr;
    float  *h_mp_out = nullptr, *d_mp_out = nullptr;
    int8_t *h_mc_out = nullptr, *d_mc_out = nullptr;
    float  *h_mx_out = nullptr, *d_mx_out = nullptr;

    int g_swim_cap = 0;
    SwimState* h_sw_st = nullptr; SwimState* d_sw_st = nullptr;
    PlaneSurf* h_sw_pl = nullptr; PlaneSurf* d_sw_pl = nullptr;
    float*     h_sw_r  = nullptr; float*     d_sw_r  = nullptr;
    int8_t*    h_sw_ok = nullptr; int8_t*    d_sw_ok = nullptr;

    void ensure_dc_cap(int n) {
        if (n <= g_dc_cap) return;
        int cap = std::max(n, std::max(2048, g_dc_cap * 2));
        if (h_dc_in)  cudaFreeHost(h_dc_in);
        if (h_dc_out) cudaFreeHost(h_dc_out);
        if (d_dc_in)  cudaFree(d_dc_in);
        if (d_dc_out) cudaFree(d_dc_out);
        cudaMallocHost(&h_dc_in,  cap * sizeof(DCTrackInput));
        cudaMallocHost(&h_dc_out, cap * sizeof(DCTrackOutput));
        cudaMalloc(&d_dc_in,  cap * sizeof(DCTrackInput));
        cudaMalloc(&d_dc_out, cap * sizeof(DCTrackOutput));
        g_dc_cap = cap;
    }

    void ensure_mltd_cap(int n) {
        if (n <= g_mltd_cap) return;
        int cap = std::max(n, std::max(16384, g_mltd_cap * 2));
        if (h_mf_in)  cudaFreeHost(h_mf_in);  if (d_mf_in)  cudaFree(d_mf_in);
        if (h_mp_out) cudaFreeHost(h_mp_out); if (d_mp_out) cudaFree(d_mp_out);
        if (h_mc_out) cudaFreeHost(h_mc_out); if (d_mc_out) cudaFree(d_mc_out);
        if (h_mx_out) cudaFreeHost(h_mx_out); if (d_mx_out) cudaFree(d_mx_out);
        cudaMallocHost(&h_mf_in,  cap * 6 * sizeof(float)); cudaMalloc(&d_mf_in,  cap * 6 * sizeof(float));
        cudaMallocHost(&h_mp_out, cap * 3 * sizeof(float)); cudaMalloc(&d_mp_out, cap * 3 * sizeof(float));
        cudaMallocHost(&h_mc_out, cap * sizeof(int8_t));    cudaMalloc(&d_mc_out, cap * sizeof(int8_t));
        cudaMallocHost(&h_mx_out, cap * 6 * sizeof(float)); cudaMalloc(&d_mx_out, cap * 6 * sizeof(float));
        g_mltd_cap = cap;
    }

    void ensure_swim_cap(int n) {
        if (n <= g_swim_cap) return;
        int cap = std::max(n, std::max(8192, g_swim_cap * 2));
        if (h_sw_st) cudaFreeHost(h_sw_st); if (d_sw_st) cudaFree(d_sw_st);
        if (h_sw_pl) cudaFreeHost(h_sw_pl); if (d_sw_pl) cudaFree(d_sw_pl);
        if (h_sw_r)  cudaFreeHost(h_sw_r);  if (d_sw_r)  cudaFree(d_sw_r);
        if (h_sw_ok) cudaFreeHost(h_sw_ok); if (d_sw_ok) cudaFree(d_sw_ok);
        cudaMallocHost(&h_sw_st, cap * sizeof(SwimState)); cudaMalloc(&d_sw_st, cap * sizeof(SwimState));
        cudaMallocHost(&h_sw_pl, cap * sizeof(PlaneSurf)); cudaMalloc(&d_sw_pl, cap * sizeof(PlaneSurf));
        cudaMallocHost(&h_sw_r,  cap * sizeof(float));     cudaMalloc(&d_sw_r,  cap * sizeof(float));
        cudaMallocHost(&h_sw_ok, cap * sizeof(int8_t));    cudaMalloc(&d_sw_ok, cap * sizeof(int8_t));
        g_swim_cap = cap;
    }
}

extern "C" {

JNIEXPORT jboolean JNICALL Java_org_jlab_clas_gpu_GpuBridge_nativeInit(
    JNIEnv* env, jclass,
    jstring jTorusPath, jstring jSolPath, jstring jClsPath, jstring jFixPath,
    jfloat torScale, jfloat solScale, jfloat solShiftZ,
    jfloatArray jZBounds)
{
    std::lock_guard<std::mutex> lk(g_gpu_mtx);
    const char* tpath = env->GetStringUTFChars(jTorusPath, nullptr);
    const char* spath = env->GetStringUTFChars(jSolPath, nullptr);
    const char* cpath = jClsPath ? env->GetStringUTFChars(jClsPath, nullptr) : nullptr;
    const char* fpath = jFixPath ? env->GetStringUTFChars(jFixPath, nullptr) : nullptr;

    bool ok = g_mf.load_and_upload(tpath, spath, torScale, solScale, solShiftZ);
    if (ok && cpath && fpath && cpath[0] && fpath[0]) {
        ok = g_mltd.load_networks(cpath, fpath);
    }
    if (jZBounds) {
        jfloat* zb = env->GetFloatArrayElements(jZBounds, nullptr);
        for (int i = 0; i < 13; ++i) g_zb.z[i] = zb[i];
        env->ReleaseFloatArrayElements(jZBounds, zb, JNI_ABORT);
    }

    env->ReleaseStringUTFChars(jTorusPath, tpath);
    env->ReleaseStringUTFChars(jSolPath, spath);
    if (cpath) env->ReleaseStringUTFChars(jClsPath, cpath);
    if (fpath) env->ReleaseStringUTFChars(jFixPath, fpath);

    if (ok) {
        ensure_dc_cap(4096);
        ensure_mltd_cap(32768);
        ensure_swim_cap(16384);
        g_initialized = true;
    }
    return ok ? JNI_TRUE : JNI_FALSE;
}

// Track header stride = 36 floats per track:
//   [0]=sector, [1]=n_meas, [2]=is_tbt, [3]=max_iter, [4]=beta,
//   [5..10]=x,y,z,tx,ty,Q, [11..35]=cov[25]
// Meas stride = 36 * 13 = 468 floats per track:
//   per layer k (13 floats): z, doca0, unc0, x0_0, y0_0, ux0, uy0, doca1, unc1, x0_1, y0_1, ux1, uy1
// Out scalar+cov stride = 71 doubles per track:
//   [0..7]=x0,y0,z0,tx0,ty0,Q0,B0,dpath0
//   [8..15]=xf,yf,zf,txf,tyf,Qf,Bf,dpathf
//   [16..20]=chi2,path_dc,ndf,iters,fit_failed
//   [21..45]=cov0[25], [46..70]=covf[25]
// Out traj stride = 36 * 8 = 288 floats per track:
//   per layer k: x, y, tx, ty, B, path, h0, h1
JNIEXPORT void JNICALL Java_org_jlab_clas_gpu_GpuBridge_nativeRunDcKfBatch(
    JNIEnv* env, jclass,
    jint nTracks, jdoubleArray jHdr, jfloatArray jMeas,
    jdoubleArray jOutState, jfloatArray jOutTraj, jint mode)
{
    if (nTracks <= 0 || !g_initialized) return;
    std::lock_guard<std::mutex> lk(g_gpu_mtx);
    ensure_dc_cap(nTracks);

    jdouble* hdr = (jdouble*)env->GetPrimitiveArrayCritical(jHdr, nullptr);
    jfloat* meas = (jfloat*)env->GetPrimitiveArrayCritical(jMeas, nullptr);
    for (int t = 0; t < nTracks; ++t) {
        const double* h = hdr + t * 36;
        DCTrackInput& dst = h_dc_in[t];
        dst.sector   = (int32_t)h[0];
        dst.n_meas   = (int32_t)h[1];
        dst.is_tbt   = (int32_t)h[2];
        dst.max_iter = (int32_t)h[3];
        dst.beta     = h[4];
        dst.x = h[5]; dst.y = h[6]; dst.z = h[7];
        dst.tx = h[8]; dst.ty = h[9]; dst.Q = h[10];
        std::memcpy(dst.cov, h + 11, 25 * sizeof(double));
        const float* m = meas + t * (DC_KF_MAX_MEAS * 13);
        int nM = dst.n_meas;
        if (nM > DC_KF_MAX_MEAS) nM = DC_KF_MAX_MEAS;
        for (int k = 0; k < nM; ++k) {
            const float* mk = m + k * 13;
            DCMeasLayer& ml = dst.meas[k];
            ml.z = mk[0];
            ml.doca0 = mk[1]; ml.unc0 = mk[2]; ml.x0_0 = mk[3]; ml.y0_0 = mk[4]; ml.ux0 = mk[5]; ml.uy0 = mk[6];
            ml.doca1 = mk[7]; ml.unc1 = mk[8]; ml.x0_1 = mk[9]; ml.y0_1 = mk[10]; ml.ux1 = mk[11]; ml.uy1 = mk[12];
        }
    }
    env->ReleasePrimitiveArrayCritical(jMeas, meas, JNI_ABORT);
    env->ReleasePrimitiveArrayCritical(jHdr, hdr, JNI_ABORT);

    cudaEvent_t e0, e1, e2, e3;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2); cudaEventCreate(&e3);
    cudaEventRecord(e0);
    cudaMemcpy(d_dc_in, h_dc_in, nTracks * sizeof(DCTrackInput), cudaMemcpyHostToDevice);
    cudaEventRecord(e1);
    if (mode == 5)      launch_dc_kf_fp32(g_mf.dev, g_zb, nTracks, d_dc_in, d_dc_out, 2);
    else if (mode == 4) launch_dc_kf_fp64(g_mf.dev, g_zb, nTracks, d_dc_in, d_dc_out, 2);
    else if (mode == 3) launch_dc_kf_fp64(g_mf.dev, g_zb, nTracks, d_dc_in, d_dc_out, 1);
    else if (mode == 2) launch_dc_kf_fp64(g_mf.dev, g_zb, nTracks, d_dc_in, d_dc_out, 0);
    else if (mode == 1) launch_dc_kf_fp32(g_mf.dev, g_zb, nTracks, d_dc_in, d_dc_out, 1);
    else                launch_dc_kf_fp32(g_mf.dev, g_zb, nTracks, d_dc_in, d_dc_out, 0);
    cudaEventRecord(e2);
    cudaMemcpy(h_dc_out, d_dc_out, nTracks * sizeof(DCTrackOutput), cudaMemcpyDeviceToHost);
    cudaEventRecord(e3);
    cudaEventSynchronize(e3);
    float ms_h2d=0, ms_k=0, ms_d2h=0;
    cudaEventElapsedTime(&ms_h2d, e0, e1);
    cudaEventElapsedTime(&ms_k,   e1, e2);
    cudaEventElapsedTime(&ms_d2h, e2, e3);
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2); cudaEventDestroy(e3);
    if (nTracks >= 16) {
        int max_it = 0, n_fail = 0, n_tbt = 0;
        for (int t = 0; t < nTracks; ++t) {
            if (h_dc_out[t].iters > max_it) max_it = h_dc_out[t].iters;
            if (h_dc_out[t].fit_failed) n_fail++;
            if (h_dc_in[t].is_tbt) n_tbt++;
        }
        std::printf("[CUDA_DC_KF] n=%d (tbt=%d) mode=%d | h2d=%.2fms kern=%.2fms d2h=%.2fms | max_it=%d fail=%d\n",
            nTracks, n_tbt, mode, ms_h2d, ms_k, ms_d2h, max_it, n_fail);
        std::fflush(stdout);
    }

    jdouble* outS = (jdouble*)env->GetPrimitiveArrayCritical(jOutState, nullptr);
    jfloat*  outT = jOutTraj ? (jfloat*)env->GetPrimitiveArrayCritical(jOutTraj, nullptr) : nullptr;
    for (int t = 0; t < nTracks; ++t) {
        const DCTrackOutput& src = h_dc_out[t];
        double* o = outS + t * 71;
        o[0]=src.x0; o[1]=src.y0; o[2]=src.z0; o[3]=src.tx0; o[4]=src.ty0; o[5]=src.Q0; o[6]=src.B0; o[7]=src.dpath0;
        o[8]=src.xf; o[9]=src.yf; o[10]=src.zf; o[11]=src.txf; o[12]=src.tyf; o[13]=src.Qf; o[14]=src.Bf; o[15]=src.dpathf;
        o[16]=src.chi2; o[17]=src.path_dc; o[18]=src.ndf; o[19]=src.iters; o[20]=src.fit_failed;
        std::memcpy(o + 21, src.cov0, 25 * sizeof(double));
        std::memcpy(o + 46, src.covf, 25 * sizeof(double));
        if (outT) {
            float* ot = outT + t * (DC_KF_MAX_MEAS * 8);
            for (int k = 0; k < DC_KF_MAX_MEAS; ++k) {
                ot[k*8+0] = src.traj_x[k];
                ot[k*8+1] = src.traj_y[k];
                ot[k*8+2] = src.traj_tx[k];
                ot[k*8+3] = src.traj_ty[k];
                ot[k*8+4] = src.traj_B[k];
                ot[k*8+5] = src.traj_path[k];
                ot[k*8+6] = src.traj_h0[k];
                ot[k*8+7] = src.traj_h1[k];
            }
        }
    }
    if (outT) env->ReleasePrimitiveArrayCritical(jOutTraj, outT, 0);
    env->ReleasePrimitiveArrayCritical(jOutState, outS, 0);
}

JNIEXPORT void JNICALL Java_org_jlab_clas_gpu_GpuBridge_nativeRunMltdClassify(
    JNIEnv* env, jclass, jint N, jfloatArray jFeats, jfloatArray jProbs, jbyteArray jCls)
{
    if (N <= 0 || !g_initialized) return;
    std::lock_guard<std::mutex> lk(g_gpu_mtx);
    ensure_mltd_cap(N);
    env->GetFloatArrayRegion(jFeats, 0, N * 6, h_mf_in);
    cudaMemcpy(d_mf_in, h_mf_in, N * 6 * sizeof(float), cudaMemcpyHostToDevice);
    g_mltd.classify_device(N, d_mf_in, d_mp_out, d_mc_out);
    cudaMemcpy(h_mp_out, d_mp_out, N * 3 * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_mc_out, d_mc_out, N * sizeof(int8_t), cudaMemcpyDeviceToHost);
    env->SetFloatArrayRegion(jProbs, 0, N * 3, h_mp_out);
    env->SetByteArrayRegion(jCls, 0, N, (const jbyte*)h_mc_out);
}

JNIEXPORT void JNICALL Java_org_jlab_clas_gpu_GpuBridge_nativeRunMltdFix(
    JNIEnv* env, jclass, jint N, jfloatArray jFeats, jfloatArray jFixed)
{
    if (N <= 0 || !g_initialized) return;
    std::lock_guard<std::mutex> lk(g_gpu_mtx);
    ensure_mltd_cap(N);
    env->GetFloatArrayRegion(jFeats, 0, N * 6, h_mf_in);
    cudaMemcpy(d_mf_in, h_mf_in, N * 6 * sizeof(float), cudaMemcpyHostToDevice);
    g_mltd.fix_device(N, d_mf_in, d_mx_out);
    cudaMemcpy(h_mx_out, d_mx_out, N * 6 * sizeof(float), cudaMemcpyDeviceToHost);
    env->SetFloatArrayRegion(jFixed, 0, N * 6, h_mx_out);
}

// Swim batch: mode 0 = beamline (params[0]=xB, params[1]=yB), mode 1 = planes (6 floats/trk), mode 2 = rho (1 float/trk)
// inOutStates: 9 floats/trk = {x,y,z, ux,uy,uz, p, q, path}
JNIEXPORT void JNICALL Java_org_jlab_clas_gpu_GpuBridge_nativeRunSwimBatch(
    JNIEnv* env, jclass, jint mode, jint N, jfloatArray jStates, jfloatArray jParams, jbyteArray jOk)
{
    if (N <= 0 || !g_initialized) return;
    std::lock_guard<std::mutex> lk(g_gpu_mtx);
    ensure_swim_cap(N);

    env->GetFloatArrayRegion(jStates, 0, N * 9, (jfloat*)h_sw_st);
    cudaMemcpy(d_sw_st, h_sw_st, N * sizeof(SwimState), cudaMemcpyHostToDevice);
    if (mode == 0) {
        float bp[2];
        env->GetFloatArrayRegion(jParams, 0, 2, bp);
        launch_swim_to_beamline(g_mf.dev, N, d_sw_st, bp[0], bp[1]);
    } else if (mode == 1) {
        env->GetFloatArrayRegion(jParams, 0, N * 6, (jfloat*)h_sw_pl);
        cudaMemcpy(d_sw_pl, h_sw_pl, N * sizeof(PlaneSurf), cudaMemcpyHostToDevice);
        launch_swim_to_planes(g_mf.dev, N, d_sw_st, d_sw_pl, d_sw_ok);
    } else if (mode == 2) {
        env->GetFloatArrayRegion(jParams, 0, N, h_sw_r);
        cudaMemcpy(d_sw_r, h_sw_r, N * sizeof(float), cudaMemcpyHostToDevice);
        launch_swim_to_rho(g_mf.dev, N, d_sw_st, d_sw_r, d_sw_ok);
    }
    cudaMemcpy(h_sw_st, d_sw_st, N * sizeof(SwimState), cudaMemcpyDeviceToHost);
    env->SetFloatArrayRegion(jStates, 0, N * 9, (const jfloat*)h_sw_st);
    if (jOk && mode != 0) {
        cudaMemcpy(h_sw_ok, d_sw_ok, N * sizeof(int8_t), cudaMemcpyDeviceToHost);
        env->SetByteArrayRegion(jOk, 0, N, (const jbyte*)h_sw_ok);
    }
}

} // extern "C"
