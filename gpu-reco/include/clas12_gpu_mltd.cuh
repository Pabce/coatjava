#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace clas12gpu {

static constexpr int MLTD_MAX_LAYERS = 8;
static constexpr int MLTD_MAX_DIM    = 32;
static constexpr int MLTD_MAX_WEIGHTS = 4096;

struct MLTDNetDesc {
    int num_layers = 0;
    int in_dim[MLTD_MAX_LAYERS] = {};
    int out_dim[MLTD_MAX_LAYERS] = {};
    int w_offset[MLTD_MAX_LAYERS] = {};
    int b_offset[MLTD_MAX_LAYERS] = {};
    float weights[MLTD_MAX_WEIGHTS] = {};
    float biases[MLTD_MAX_LAYERS * MLTD_MAX_DIM] = {};
};

class MLTDGpuEngine {
public:
    bool load_networks(const char* classifier_path, const char* fixer_path);
    // Run batched classifier on device arrays: features [N*6] -> out_probs [N*3], out_class [N]
    void classify_device(int N, const float* d_features, float* d_probs, int8_t* d_class, cudaStream_t stream = 0) const;
    // Run batched fixer on device arrays: features [N*6] -> out_fixed [N*6]
    void fix_device(int N, const float* d_features, float* d_fixed, cudaStream_t stream = 0) const;
};

} // namespace clas12gpu
