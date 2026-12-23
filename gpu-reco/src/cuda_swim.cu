#include "clas12_gpu_swim.cuh"

namespace clas12gpu {

__global__ void k_swim_beamline(MagFieldDev mf, int N, SwimState* states, float xB, float yB) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    SwimState st = states[i];
    swim_to_beamline_lab(mf, st, xB, yB);
    states[i] = st;
}

__global__ void k_swim_planes(MagFieldDev mf, int N, SwimState* states, const PlaneSurf* planes, int8_t* ok) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    SwimState st = states[i];
    bool hit = swim_to_plane_lab(mf, st, planes[i]);
    states[i] = st;
    if (ok) ok[i] = hit ? 1 : 0;
}

__global__ void k_swim_rho(MagFieldDev mf, int N, SwimState* states, const float* radii, int8_t* ok) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    SwimState st = states[i];
    bool hit = swim_to_rho_lab(mf, st, radii[i]);
    states[i] = st;
    if (ok) ok[i] = hit ? 1 : 0;
}

void launch_swim_to_beamline(const MagFieldDev& mf, int N, SwimState* d_states, float xB, float yB, cudaStream_t stream) {
    if (N <= 0) return;
    k_swim_beamline<<<(N + 127) / 128, 128, 0, stream>>>(mf, N, d_states, xB, yB);
}
void launch_swim_to_planes(const MagFieldDev& mf, int N, SwimState* d_states, const PlaneSurf* d_planes, int8_t* d_ok, cudaStream_t stream) {
    if (N <= 0) return;
    k_swim_planes<<<(N + 127) / 128, 128, 0, stream>>>(mf, N, d_states, d_planes, d_ok);
}
void launch_swim_to_rho(const MagFieldDev& mf, int N, SwimState* d_states, const float* d_radii, int8_t* d_ok, cudaStream_t stream) {
    if (N <= 0) return;
    k_swim_rho<<<(N + 127) / 128, 128, 0, stream>>>(mf, N, d_states, d_radii, d_ok);
}

} // namespace clas12gpu
