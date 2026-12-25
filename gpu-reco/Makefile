# CLAS12 GPU Reconstruction Suite (Barrel 1 JNI + Barrel 2 Native CUDA + Zero-Copy VRAM Warp)
# Targets NVIDIA Ada (L40S sm_89) and Hopper (H100 sm_90) by default.

NVCC      ?= nvcc
CXX       ?= g++
JAVAC     ?= javac
JAR       ?= jar
AR        ?= ar

GENCODE   ?= -gencode arch=compute_70,code=sm_70 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90
NVCCFLAGS ?= -O3 -std=c++17 $(GENCODE) --use_fast_math
NVCCFLAGS_NOFM ?= -O3 -std=c++17 $(GENCODE)

COATJAVA_HOME ?= /sps/lbno/pbarham/acceptance_map_regeneration_20260814/software/coatjava-10.0.7-opt-0e55e44
JNI_INC       ?= $(shell dirname $$(find /usr/lib/jvm -name jni.h 2>/dev/null | head -n 1))
HIPO_INC      ?= /sps/lbno/pbarham/warp_speed_20261222/gpu-reco/hipo/hipo4
HIPO_LIB      ?= /sps/lbno/pbarham/warp_speed_20261222/gpu-reco/build/hipo4/libhipo4.a
SIM_DIR       ?= /sps/lbno/pbarham/warp_speed_20261222/gpu-detsim
BUILD_DIR     ?= /sps/lbno/pbarham/warp_speed_20261222/gpu-reco/build

JNI_SO        := $(BUILD_DIR)/jni/libclas12gpu_jni.so
OVERLAY_JAR   := $(BUILD_DIR)/coatjava-gpu-overlay.jar
NATIVE_LIB    := $(BUILD_DIR)/native/libclas12_gpu_reco.a
NATIVE_BIN    := $(BUILD_DIR)/native/cuda-clas12-reco
WARP_BIN      := $(BUILD_DIR)/native/cuda-clas12-warp
OBJ_DIR       := $(BUILD_DIR)/native/obj
JAVA_CLS_DIR  := $(BUILD_DIR)/java_classes

HEADERS       := $(wildcard include/*.cuh native/include/*.cuh native/include/*.h native/include/*.hpp)
COMMON_INC    := -Iinclude -Inative/include -I$(HIPO_INC)

NATIVE_CU_SRCS := \
	src/cuda_magfield.cu \
	src/cuda_dc_kf.cu \
	src/cuda_cvt_kf.cu \
	src/cuda_mltd.cu \
	native/src/cuda_dc_pipeline.cu \
	native/src/cuda_detectors_eb.cu \
	native/src/clas12_reco_gpu_api.cu

NATIVE_OBJS := $(patsubst %.cu,$(OBJ_DIR)/%.o,$(notdir $(NATIVE_CU_SRCS)))

.PHONY: all jni overlay native warp clean

all: jni overlay native warp

$(BUILD_DIR)/jni $(OBJ_DIR) $(JAVA_CLS_DIR):
	mkdir -p $@

# ---- Barrel 1: Drop-in JNI CUDA backend + Java overlay for official 19-service COATJAVA ----
jni: $(JNI_SO)

$(JNI_SO): src/cuda_magfield.cu src/cuda_dc_kf.cu src/cuda_mltd.cu jni/jni_bridge.cu | $(BUILD_DIR)/jni
	$(NVCC) $(NVCCFLAGS) -Xcompiler -fPIC \
		-Iinclude -I$(JNI_INC) -I$(JNI_INC)/linux \
		-shared $^ -o $@

overlay: $(OVERLAY_JAR)

$(OVERLAY_JAR): $(shell find java -name '*.java') | $(JAVA_CLS_DIR)
	$(JAVAC) -cp "$(COATJAVA_HOME)/lib/clas/*:$(COATJAVA_HOME)/lib/services/*:$(COATJAVA_HOME)/lib/utils/*" \
		-d $(JAVA_CLS_DIR) $(shell find java -name '*.java')
	$(JAR) cf $@ -C $(JAVA_CLS_DIR) .

# ---- Barrel 2: 100% Native C++17/CUDA HIPO4 Reconstruction Engine (ZERO JVM!) ----
native: $(NATIVE_LIB) $(NATIVE_BIN)

$(OBJ_DIR)/cuda_magfield.o: src/cuda_magfield.cu $(HEADERS) | $(OBJ_DIR)
	$(NVCC) $(NVCCFLAGS) -dc $(COMMON_INC) -c $< -o $@
$(OBJ_DIR)/cuda_dc_kf.o: src/cuda_dc_kf.cu $(HEADERS) | $(OBJ_DIR)
	$(NVCC) $(NVCCFLAGS_NOFM) -dc $(COMMON_INC) -c $< -o $@
$(OBJ_DIR)/cuda_cvt_kf.o: src/cuda_cvt_kf.cu $(HEADERS) | $(OBJ_DIR)
	$(NVCC) $(NVCCFLAGS_NOFM) -dc $(COMMON_INC) -c $< -o $@
$(OBJ_DIR)/cuda_mltd.o: src/cuda_mltd.cu $(HEADERS) | $(OBJ_DIR)
	$(NVCC) $(NVCCFLAGS) -dc $(COMMON_INC) -c $< -o $@
$(OBJ_DIR)/cuda_dc_pipeline.o: native/src/cuda_dc_pipeline.cu $(HEADERS) | $(OBJ_DIR)
	$(NVCC) $(NVCCFLAGS) -dc $(COMMON_INC) -c $< -o $@
$(OBJ_DIR)/cuda_detectors_eb.o: native/src/cuda_detectors_eb.cu $(HEADERS) | $(OBJ_DIR)
	$(NVCC) $(NVCCFLAGS) -dc $(COMMON_INC) -c $< -o $@
$(OBJ_DIR)/clas12_reco_gpu_api.o: native/src/clas12_reco_gpu_api.cu $(HEADERS) | $(OBJ_DIR)
	$(NVCC) $(NVCCFLAGS) -dc $(COMMON_INC) -c $< -o $@

$(OBJ_DIR)/hipo_batch_io.o: native/src/hipo_batch_io.cpp $(HEADERS) | $(OBJ_DIR)
	$(CXX) -O3 -std=c++17 $(COMMON_INC) -c $< -o $@

$(OBJ_DIR)/reco_dlink.o: $(NATIVE_OBJS)
	$(NVCC) $(NVCCFLAGS) -dlink $^ -o $@

$(NATIVE_LIB): $(NATIVE_OBJS) $(OBJ_DIR)/reco_dlink.o
	$(AR) rcs $@ $^

$(NATIVE_BIN): native/src/cuda_clas12_reco_main.cu $(OBJ_DIR)/hipo_batch_io.o $(NATIVE_LIB)
	$(NVCC) $(NVCCFLAGS) $(COMMON_INC) native/src/cuda_clas12_reco_main.cu \
		$(OBJ_DIR)/hipo_batch_io.o $(NATIVE_LIB) $(HIPO_LIB) -lz -llz4 -o $@

# ---- End-to-End Zero-Copy VRAM Pipeline (LUND -> libcuda_clas12_sim.a -> libclas12_gpu_reco.a -> reconhipo) ----
warp: $(WARP_BIN)

$(WARP_BIN): native/src/cuda_clas12_warp_main.cu $(OBJ_DIR)/hipo_batch_io.o $(NATIVE_LIB) $(SIM_DIR)/build/libcuda_clas12_sim.a
	$(NVCC) $(NVCCFLAGS) $(COMMON_INC) -I$(SIM_DIR)/clas12Tags/cuda_clas12_sim/include \
		native/src/cuda_clas12_warp_main.cu $(OBJ_DIR)/hipo_batch_io.o \
		$(SIM_DIR)/build/libcuda_clas12_sim.a $(NATIVE_LIB) $(HIPO_LIB) -lz -llz4 -lpthread -o $@

clean:
	rm -rf $(OBJ_DIR) $(JAVA_CLS_DIR) $(JNI_SO) $(OVERLAY_JAR) $(NATIVE_LIB) $(NATIVE_BIN) $(WARP_BIN)
