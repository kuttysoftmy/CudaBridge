CXX := clang++
OBJCXX := clang++

ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
BUILD := $(ROOT)/build
INCLUDE := $(ROOT)/include
SRC := $(ROOT)/src

COMMON_FLAGS := -O2 -Wall -Wextra -fPIC -DACCELERATE_NEW_LAPACK -I$(INCLUDE) -I$(SRC)
CXXFLAGS := $(COMMON_FLAGS) -std=c++17
OBJCXXFLAGS := $(COMMON_FLAGS) -std=c++17 -ObjC++ -fobjc-arc
LDFLAGS := -shared -Wl,-install_name,@rpath/libcudametal.dylib \
           -framework Foundation -framework Metal -framework MetalPerformanceShaders -framework Accelerate

OBJS := $(BUILD)/metal_backend.o \
        $(BUILD)/cudart_shim.o \
        $(BUILD)/cuda_driver_shim.o \
        $(BUILD)/cublas_shim.o \
        $(BUILD)/nvml_shim.o

TARGET := $(BUILD)/libcudametal.dylib

ALIASES := libcuda.dylib libcuda.1.dylib \
           libcudart.dylib libcudart.12.dylib \
           libcublas.dylib libcublas.12.dylib \
           libnvidia-ml.dylib libnvidia-ml.1.dylib

.PHONY: all clean

all: $(TARGET) aliases

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/metal_backend.o: $(SRC)/metal_backend.mm $(SRC)/backend.h | $(BUILD)
	$(OBJCXX) $(OBJCXXFLAGS) -c $< -o $@

$(BUILD)/%.o: $(SRC)/%.cpp $(SRC)/backend.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(TARGET): $(OBJS)
	$(CXX) $(LDFLAGS) $(OBJS) -o $@

aliases: $(TARGET)
	@for name in $(ALIASES); do ln -sf libcudametal.dylib "$(BUILD)/$$name"; done

clean:
	rm -rf $(BUILD)/*.o $(BUILD)/*.dylib
