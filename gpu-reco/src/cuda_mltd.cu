#include "clas12_gpu_mltd.cuh"
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <cmath>

namespace clas12gpu {

__constant__ MLTDNetDesc c_classifier;
__constant__ MLTDNetDesc c_fixer;

static bool parse_ejml_network(const char* path, MLTDNetDesc& desc) {
    std::ifstream in(path);
    if (!in) { std::fprintf(stderr, "Failed to open MLTD network: %s\n", path); return false; }
    desc = MLTDNetDesc{};
    std::string line;
    int w_cur = 0, b_cur = 0;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        // Trim CR
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (line.empty()) continue;
        int rows = 0, cols = 0;
        if (std::sscanf(line.c_str(), "%d,%d", &rows, &cols) != 2) continue;
        int L = desc.num_layers++;
        desc.in_dim[L] = rows;
        desc.out_dim[L] = cols;
        desc.w_offset[L] = w_cur;
        desc.b_offset[L] = b_cur;
        // Read `rows` lines of weights, each `cols` floats
        for (int r = 0; r < rows; ++r) {
            if (!std::getline(in, line)) return false;
            std::stringstream ss(line);
            std::string tok;
            for (int c = 0; c < cols; ++c) {
                if (!std::getline(ss, tok, ',')) return false;
                desc.weights[w_cur++] = std::stof(tok);
            }
        }
        // Read 1 line of biases (`cols` floats)
        if (!std::getline(in, line)) return false;
        std::stringstream ss(line);
        std::string tok;
        for (int c = 0; c < cols; ++c) {
            if (!std::getline(ss, tok, ',')) return false;
            desc.biases[b_cur++] = std::stof(tok);
        }
    }
    return desc.num_layers > 0;
}

bool MLTDGpuEngine::load_networks(const char* classifier_path, const char* fixer_path) {
    MLTDNetDesc cls{}, fix{};
    if (!parse_ejml_network(classifier_path, cls)) return false;
    if (!parse_ejml_network(fixer_path, fix)) return false;
    cudaMemcpyToSymbol(c_classifier, &cls, sizeof(MLTDNetDesc));
    cudaMemcpyToSymbol(c_fixer, &fix, sizeof(MLTDNetDesc));
    std::printf("[cuda_mltd] Loaded classifier (%d layers) & fixer (%d layers) into __constant__ memory\n",
                cls.num_layers, fix.num_layers);
    return true;
}

__global__ void k_mltd_classify(int N, const float* __restrict__ features,
                                float* __restrict__ probs, int8_t* __restrict__ out_cls)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float a[MLTD_MAX_DIM];
    float b[MLTD_MAX_DIM];
    #pragma unroll
    for (int i = 0; i < 6; ++i) a[i] = features[idx * 6 + i];

    const int nL = c_classifier.num_layers;
    for (int L = 0; L < nL; ++L) {
        int in_d  = c_classifier.in_dim[L];
        int out_d = c_classifier.out_dim[L];
        int woff  = c_classifier.w_offset[L];
        int boff  = c_classifier.b_offset[L];
        bool last = (L == nL - 1);
        for (int c = 0; c < out_d; ++c) {
            float sum = c_classifier.biases[boff + c];
            for (int r = 0; r < in_d; ++r) {
                sum = fmaf(a[r], c_classifier.weights[woff + r * out_d + c], sum);
            }
            b[c] = last ? sum : (sum > 0.0f ? sum : 0.0f);
        }
        for (int c = 0; c < out_d; ++c) a[c] = b[c];
    }

    // Softmax on 3 outputs
    float mx = fmaxf(a[0], fmaxf(a[1], a[2]));
    float e0 = expf(a[0] - mx);
    float e1 = expf(a[1] - mx);
    float e2 = expf(a[2] - mx);
    float inv = 1.0f / (e0 + e1 + e2);
    float p0 = e0 * inv, p1 = e1 * inv, p2 = e2 * inv;
    probs[idx * 3 + 0] = p0;
    probs[idx * 3 + 1] = p1;
    probs[idx * 3 + 2] = p2;
    int8_t best = 0;
    float bp = p0;
    if (p1 > bp) { bp = p1; best = 1; }
    if (p2 > bp) { bp = p2; best = 2; }
    out_cls[idx] = best;
}

__global__ void k_mltd_fix(int N, const float* __restrict__ features, float* __restrict__ fixed_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float a[MLTD_MAX_DIM];
    float b[MLTD_MAX_DIM];
    #pragma unroll
    for (int i = 0; i < 6; ++i) a[i] = features[idx * 6 + i];

    const int nL = c_fixer.num_layers;
    for (int L = 0; L < nL; ++L) {
        int in_d  = c_fixer.in_dim[L];
        int out_d = c_fixer.out_dim[L];
        int woff  = c_fixer.w_offset[L];
        int boff  = c_fixer.b_offset[L];
        bool last = (L == nL - 1);
        for (int c = 0; c < out_d; ++c) {
            float sum = c_fixer.biases[boff + c];
            for (int r = 0; r < in_d; ++r) {
                sum = fmaf(a[r], c_fixer.weights[woff + r * out_d + c], sum);
            }
            if (last) b[c] = 1.0f / (1.0f + expf(-sum));
            else      b[c] = (sum > 0.0f ? sum : 0.0f);
        }
        for (int c = 0; c < out_d; ++c) a[c] = b[c];
    }

    #pragma unroll
    for (int i = 0; i < 6; ++i) fixed_out[idx * 6 + i] = a[i];
}

void MLTDGpuEngine::classify_device(int N, const float* d_features, float* d_probs, int8_t* d_class, cudaStream_t stream) const {
    if (N <= 0) return;
    int block = 256;
    int grid = (N + block - 1) / block;
    k_mltd_classify<<<grid, block, 0, stream>>>(N, d_features, d_probs, d_class);
}

void MLTDGpuEngine::fix_device(int N, const float* d_features, float* d_fixed, cudaStream_t stream) const {
    if (N <= 0) return;
    int block = 256;
    int grid = (N + block - 1) / block;
    k_mltd_fix<<<grid, block, 0, stream>>>(N, d_features, d_fixed);
}

} // namespace clas12gpu
