#include "cuda.h"
#include "backend.h"

#include <cstdio>
#include <cstring>

struct CUctx_st {
    CUdevice dev;
};

static CUcontext g_current_ctx = nullptr;

extern "C" {

CUresult cuInit(unsigned int Flags) {
    (void)Flags;
    return cm_init() == 0 ? CUDA_SUCCESS : CUDA_ERROR_NO_DEVICE;
}

CUresult cuDriverGetVersion(int *driverVersion) {
    if (!driverVersion) return CUDA_ERROR_INVALID_VALUE;
    *driverVersion = CUDA_VERSION;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetCount(int *count) {
    if (!count) return CUDA_ERROR_INVALID_VALUE;
    *count = cm_get_device_count();
    return *count > 0 ? CUDA_SUCCESS : CUDA_ERROR_NO_DEVICE;
}

CUresult cuDeviceGet(CUdevice *device, int ordinal) {
    if (!device) return CUDA_ERROR_INVALID_VALUE;
    if (ordinal < 0 || ordinal >= cm_get_device_count()) return CUDA_ERROR_INVALID_DEVICE;
    *device = ordinal;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetName(char *name, int len, CUdevice dev) {
    if (!name || len <= 0) return CUDA_ERROR_INVALID_VALUE;
    if (dev < 0 || dev >= cm_get_device_count()) return CUDA_ERROR_INVALID_DEVICE;
    CudaMetalDeviceInfo info;
    if (cm_get_device_info(&info) != 0) return CUDA_ERROR_NO_DEVICE;
    std::snprintf(name, static_cast<size_t>(len), "%s", info.name);
    return CUDA_SUCCESS;
}

CUresult cuDeviceTotalMem_v2(size_t *bytes, CUdevice dev) {
    if (!bytes) return CUDA_ERROR_INVALID_VALUE;
    if (dev < 0 || dev >= cm_get_device_count()) return CUDA_ERROR_INVALID_DEVICE;
    CudaMetalDeviceInfo info;
    if (cm_get_device_info(&info) != 0) return CUDA_ERROR_NO_DEVICE;
    *bytes = info.total_mem;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetAttribute(int *pi, CUdevice_attribute attrib, CUdevice dev) {
    if (!pi) return CUDA_ERROR_INVALID_VALUE;
    if (dev < 0 || dev >= cm_get_device_count()) return CUDA_ERROR_INVALID_DEVICE;
    CudaMetalDeviceInfo info;
    if (cm_get_device_info(&info) != 0) return CUDA_ERROR_NO_DEVICE;

    switch (attrib) {
        case CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: *pi = info.max_threads_per_block; break;
        case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X: *pi = info.max_threads_per_block; break;
        case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y: *pi = info.max_threads_per_block; break;
        case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z: *pi = 64; break;
        case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X: *pi = 2147483647; break;
        case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y: *pi = 65535; break;
        case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z: *pi = 65535; break;
        case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: *pi = 32768; break;
        case CU_DEVICE_ATTRIBUTE_WARP_SIZE: *pi = info.warp_size; break;
        case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: *pi = info.multiprocessor_count; break;
        case CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING: *pi = 1; break;
        case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: *pi = 8; break;
        case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: *pi = 0; break;
        case CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY: *pi = 1; break;
        default: *pi = 0; break;
    }
    return CUDA_SUCCESS;
}

CUresult cuCtxCreate_v2(CUcontext *pctx, unsigned int flags, CUdevice dev) {
    (void)flags;
    if (!pctx) return CUDA_ERROR_INVALID_VALUE;
    if (dev < 0 || dev >= cm_get_device_count()) return CUDA_ERROR_INVALID_DEVICE;
    auto *ctx = new CUctx_st{dev};
    *pctx = ctx;
    g_current_ctx = ctx;
    return CUDA_SUCCESS;
}

CUresult cuCtxDestroy_v2(CUcontext ctx) {
    if (g_current_ctx == ctx) g_current_ctx = nullptr;
    delete ctx;
    return CUDA_SUCCESS;
}

CUresult cuCtxGetCurrent(CUcontext *pctx) {
    if (!pctx) return CUDA_ERROR_INVALID_VALUE;
    *pctx = g_current_ctx;
    return CUDA_SUCCESS;
}

CUresult cuCtxSetCurrent(CUcontext ctx) {
    g_current_ctx = ctx;
    return CUDA_SUCCESS;
}

CUresult cuCtxSynchronize(void) {
    return cm_device_sync() == 0 ? CUDA_SUCCESS : CUDA_ERROR_UNKNOWN;
}

CUresult cuMemGetInfo_v2(size_t *free, size_t *total) {
    CudaMetalDeviceInfo info;
    if (cm_get_device_info(&info) != 0) return CUDA_ERROR_NO_DEVICE;
    if (free) *free = info.free_mem;
    if (total) *total = info.total_mem;
    return CUDA_SUCCESS;
}

CUresult cuMemAlloc_v2(CUdeviceptr *dptr, size_t bytesize) {
    if (!dptr) return CUDA_ERROR_INVALID_VALUE;
    void *p = cm_alloc(bytesize);
    if (!p) return CUDA_ERROR_OUT_OF_MEMORY;
    *dptr = reinterpret_cast<CUdeviceptr>(p);
    return CUDA_SUCCESS;
}

CUresult cuMemFree_v2(CUdeviceptr dptr) {
    if (!dptr) return CUDA_SUCCESS;
    return cm_free(reinterpret_cast<void *>(dptr)) == 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult cuMemcpyHtoD_v2(CUdeviceptr dstDevice, const void *srcHost, size_t ByteCount) {
    return cm_memcpy(reinterpret_cast<void *>(dstDevice), srcHost, ByteCount) == 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult cuMemcpyDtoH_v2(void *dstHost, CUdeviceptr srcDevice, size_t ByteCount) {
    return cm_memcpy(dstHost, reinterpret_cast<const void *>(srcDevice), ByteCount) == 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult cuMemcpyDtoD_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount) {
    return cm_memcpy(reinterpret_cast<void *>(dstDevice), reinterpret_cast<const void *>(srcDevice), ByteCount) == 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult cuMemsetD8_v2(CUdeviceptr dstDevice, unsigned char uc, size_t N) {
    return cm_memset(reinterpret_cast<void *>(dstDevice), uc, N) == 0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE;
}

CUresult cuModuleLoadData(CUmodule *module, const void *image) {
    if (!module || !image) return CUDA_ERROR_INVALID_VALUE;
    const char *src = reinterpret_cast<const char *>(image);
    char err_buf[512] = {0};
    void *m = cm_module_load_msl(src, err_buf, sizeof(err_buf));
    if (!m) {
        return CUDA_ERROR_INVALID_IMAGE;
    }
    *module = reinterpret_cast<CUmodule>(m);
    return CUDA_SUCCESS;
}

CUresult cuModuleUnload(CUmodule hmod) {
    cm_module_unload(hmod);
    return CUDA_SUCCESS;
}

CUresult cuModuleGetFunction(CUfunction *hfunc, CUmodule hmod, const char *name) {
    if (!hfunc || !hmod || !name) return CUDA_ERROR_INVALID_VALUE;
    void *fn = cm_module_get_function(hmod, name);
    if (!fn) return CUDA_ERROR_NOT_FOUND;
    *hfunc = reinterpret_cast<CUfunction>(fn);
    return CUDA_SUCCESS;
}

CUresult cuLaunchKernel(CUfunction f,
                        unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                        unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                        unsigned int sharedMemBytes, CUstream hStream,
                        void **kernelParams, void **extra) {
    (void)extra;
    if (!f) return CUDA_ERROR_INVALID_VALUE;
    int rc = cm_launch_kernel(f,
                              gridDimX, gridDimY, gridDimZ,
                              blockDimX, blockDimY, blockDimZ,
                              sharedMemBytes, hStream,
                              kernelParams, nullptr, -1);
    return rc == 0 ? CUDA_SUCCESS : CUDA_ERROR_LAUNCH_FAILED;
}

CUresult cuGetErrorString(CUresult error, const char **pStr) {
    if (!pStr) return CUDA_ERROR_INVALID_VALUE;
    switch (error) {
        case CUDA_SUCCESS: *pStr = "no error"; break;
        case CUDA_ERROR_INVALID_VALUE: *pStr = "invalid argument"; break;
        case CUDA_ERROR_OUT_OF_MEMORY: *pStr = "out of memory"; break;
        case CUDA_ERROR_NOT_INITIALIZED: *pStr = "driver not initialized"; break;
        case CUDA_ERROR_NO_DEVICE: *pStr = "no CUDA-capable device is detected"; break;
        case CUDA_ERROR_INVALID_DEVICE: *pStr = "invalid device ordinal"; break;
        case CUDA_ERROR_INVALID_IMAGE: *pStr = "device kernel image is invalid"; break;
        case CUDA_ERROR_NOT_FOUND: *pStr = "named symbol not found"; break;
        case CUDA_ERROR_LAUNCH_FAILED: *pStr = "unspecified launch failure"; break;
        default: *pStr = "unknown error"; break;
    }
    return CUDA_SUCCESS;
}

CUresult cuGetErrorName(CUresult error, const char **pStr) {
    if (!pStr) return CUDA_ERROR_INVALID_VALUE;
    switch (error) {
        case CUDA_SUCCESS: *pStr = "CUDA_SUCCESS"; break;
        case CUDA_ERROR_INVALID_VALUE: *pStr = "CUDA_ERROR_INVALID_VALUE"; break;
        case CUDA_ERROR_OUT_OF_MEMORY: *pStr = "CUDA_ERROR_OUT_OF_MEMORY"; break;
        case CUDA_ERROR_NOT_INITIALIZED: *pStr = "CUDA_ERROR_NOT_INITIALIZED"; break;
        case CUDA_ERROR_NO_DEVICE: *pStr = "CUDA_ERROR_NO_DEVICE"; break;
        case CUDA_ERROR_INVALID_DEVICE: *pStr = "CUDA_ERROR_INVALID_DEVICE"; break;
        case CUDA_ERROR_INVALID_IMAGE: *pStr = "CUDA_ERROR_INVALID_IMAGE"; break;
        case CUDA_ERROR_NOT_FOUND: *pStr = "CUDA_ERROR_NOT_FOUND"; break;
        case CUDA_ERROR_LAUNCH_FAILED: *pStr = "CUDA_ERROR_LAUNCH_FAILED"; break;
        default: *pStr = "CUDA_ERROR_UNKNOWN"; break;
    }
    return CUDA_SUCCESS;
}

}  // extern "C"
