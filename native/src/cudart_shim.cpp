#include "cuda_runtime.h"
#include "backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

struct CUevent_st {
    double timestamp_ms;
    bool recorded;
};

static int g_current_device = 0;

static cudaError_t ret_err(cudaError_t err) {
    if (err != cudaSuccess) {
        cm_set_last_error(static_cast<int>(err));
    }
    return err;
}

extern "C" {

cudaError_t cudaGetDeviceCount(int *count) {
    if (!count) return ret_err(cudaErrorInvalidValue);
    int n = cm_get_device_count();
    *count = n;
    return n > 0 ? cudaSuccess : ret_err(cudaErrorNoDevice);
}

cudaError_t cudaGetDevice(int *device) {
    if (!device) return ret_err(cudaErrorInvalidValue);
    *device = g_current_device;
    return cudaSuccess;
}

cudaError_t cudaSetDevice(int device) {
    int count = cm_get_device_count();
    if (device < 0 || device >= count) {
        return ret_err(cudaErrorInvalidDevice);
    }
    g_current_device = device;
    return cudaSuccess;
}

cudaError_t cudaGetDeviceProperties(struct cudaDeviceProp *prop, int device) {
    if (!prop) return ret_err(cudaErrorInvalidValue);
    if (device < 0 || device >= cm_get_device_count()) {
        return ret_err(cudaErrorInvalidDevice);
    }
    CudaMetalDeviceInfo info;
    if (cm_get_device_info(&info) != 0) {
        return ret_err(cudaErrorNoDevice);
    }

    std::memset(prop, 0, sizeof(*prop));
    std::snprintf(prop->name, sizeof(prop->name), "%s", info.name);
    prop->totalGlobalMem = info.total_mem;
    prop->sharedMemPerBlock = 32768;
    prop->regsPerBlock = 65536;
    prop->warpSize = info.warp_size;
    prop->memPitch = 2147483647;
    prop->maxThreadsPerBlock = info.max_threads_per_block;
    prop->maxThreadsDim[0] = info.max_threads_per_block;
    prop->maxThreadsDim[1] = info.max_threads_per_block;
    prop->maxThreadsDim[2] = 64;
    prop->maxGridSize[0] = 2147483647;
    prop->maxGridSize[1] = 65535;
    prop->maxGridSize[2] = 65535;
    prop->clockRate = 1400000;
    prop->totalConstMem = 65536;
    prop->major = 8;
    prop->minor = 0;
    prop->deviceOverlap = 1;
    prop->multiProcessorCount = info.multiprocessor_count;
    prop->integrated = 1;
    prop->canMapHostMemory = 1;
    prop->concurrentKernels = 1;
    prop->unifiedAddressing = 1;
    prop->memoryClockRate = 4000000;
    prop->memoryBusWidth = 128;
    prop->l2CacheSize = 4 * 1024 * 1024;
    prop->maxThreadsPerMultiProcessor = 2048;
    prop->managedMemory = 1;
    prop->concurrentManagedAccess = 1;
    prop->pageableMemoryAccess = 1;
    prop->directManagedMemAccessFromHost = 1;
    return cudaSuccess;
}

cudaError_t cudaDeviceSynchronize(void) {
    return cm_device_sync() == 0 ? cudaSuccess : ret_err(cudaErrorUnknown);
}

cudaError_t cudaDeviceReset(void) {
    return cm_device_sync() == 0 ? cudaSuccess : ret_err(cudaErrorUnknown);
}

cudaError_t cudaRuntimeGetVersion(int *runtimeVersion) {
    if (!runtimeVersion) return ret_err(cudaErrorInvalidValue);
    *runtimeVersion = CUDART_VERSION;
    return cudaSuccess;
}

cudaError_t cudaDriverGetVersion(int *driverVersion) {
    if (!driverVersion) return ret_err(cudaErrorInvalidValue);
    *driverVersion = CUDART_VERSION;
    return cudaSuccess;
}

cudaError_t cudaGetLastError(void) {
    return static_cast<cudaError_t>(cm_get_last_error());
}

cudaError_t cudaPeekAtLastError(void) {
    return static_cast<cudaError_t>(cm_peek_last_error());
}

const char *cudaGetErrorString(cudaError_t error) {
    switch (error) {
        case cudaSuccess: return "no error";
        case cudaErrorInvalidValue: return "invalid argument";
        case cudaErrorMemoryAllocation: return "out of memory";
        case cudaErrorInitializationError: return "initialization error";
        case cudaErrorLaunchFailure: return "unspecified launch failure";
        case cudaErrorInvalidDevice: return "invalid device ordinal";
        case cudaErrorInvalidMemcpyDirection: return "invalid copy direction";
        case cudaErrorInsufficientDriver: return "CUDA driver version is insufficient";
        case cudaErrorNoDevice: return "no CUDA-capable device is detected";
        case cudaErrorNotSupported: return "operation not supported";
        default: return "unknown error";
    }
}

const char *cudaGetErrorName(cudaError_t error) {
    switch (error) {
        case cudaSuccess: return "cudaSuccess";
        case cudaErrorInvalidValue: return "cudaErrorInvalidValue";
        case cudaErrorMemoryAllocation: return "cudaErrorMemoryAllocation";
        case cudaErrorInitializationError: return "cudaErrorInitializationError";
        case cudaErrorLaunchFailure: return "cudaErrorLaunchFailure";
        case cudaErrorInvalidDevice: return "cudaErrorInvalidDevice";
        case cudaErrorInvalidMemcpyDirection: return "cudaErrorInvalidMemcpyDirection";
        case cudaErrorInsufficientDriver: return "cudaErrorInsufficientDriver";
        case cudaErrorNoDevice: return "cudaErrorNoDevice";
        case cudaErrorNotSupported: return "cudaErrorNotSupported";
        default: return "cudaErrorUnknown";
    }
}

cudaError_t cudaMemGetInfo(size_t *free, size_t *total) {
    CudaMetalDeviceInfo info;
    if (cm_get_device_info(&info) != 0) return ret_err(cudaErrorNoDevice);
    if (free) *free = info.free_mem;
    if (total) *total = info.total_mem;
    return cudaSuccess;
}

cudaError_t cudaMalloc(void **devPtr, size_t size) {
    if (!devPtr) return ret_err(cudaErrorInvalidValue);
    void *p = cm_alloc(size);
    if (!p) return ret_err(cudaErrorMemoryAllocation);
    *devPtr = p;
    return cudaSuccess;
}

cudaError_t cudaMallocManaged(void **devPtr, size_t size, unsigned int flags) {
    (void)flags;
    return cudaMalloc(devPtr, size);
}

cudaError_t cudaMallocHost(void **ptr, size_t size) {
    return cudaMalloc(ptr, size);
}

cudaError_t cudaHostAlloc(void **pHost, size_t size, unsigned int flags) {
    (void)flags;
    return cudaMalloc(pHost, size);
}

cudaError_t cudaFree(void *devPtr) {
    if (!devPtr) return cudaSuccess;
    if (cm_free(devPtr) != 0) {
        return ret_err(cudaErrorInvalidValue);
    }
    return cudaSuccess;
}

cudaError_t cudaFreeHost(void *ptr) {
    return cudaFree(ptr);
}

cudaError_t cudaMemcpy(void *dst, const void *src, size_t count, enum cudaMemcpyKind kind) {
    (void)kind;
    if (count == 0) return cudaSuccess;
    if (!dst || !src) return ret_err(cudaErrorInvalidValue);
    return cm_memcpy(dst, src, count) == 0 ? cudaSuccess : ret_err(cudaErrorInvalidValue);
}

cudaError_t cudaMemcpyAsync(void *dst, const void *src, size_t count, enum cudaMemcpyKind kind, cudaStream_t stream) {
    (void)stream;
    return cudaMemcpy(dst, src, count, kind);
}

cudaError_t cudaMemset(void *devPtr, int value, size_t count) {
    if (count == 0) return cudaSuccess;
    if (!devPtr) return ret_err(cudaErrorInvalidValue);
    return cm_memset(devPtr, value, count) == 0 ? cudaSuccess : ret_err(cudaErrorInvalidValue);
}

cudaError_t cudaMemsetAsync(void *devPtr, int value, size_t count, cudaStream_t stream) {
    (void)stream;
    return cudaMemset(devPtr, value, count);
}

cudaError_t cudaStreamCreate(cudaStream_t *pStream) {
    if (!pStream) return ret_err(cudaErrorInvalidValue);
    void *s = cm_stream_create();
    if (!s) return ret_err(cudaErrorMemoryAllocation);
    *pStream = reinterpret_cast<cudaStream_t>(s);
    return cudaSuccess;
}

cudaError_t cudaStreamCreateWithFlags(cudaStream_t *pStream, unsigned int flags) {
    (void)flags;
    return cudaStreamCreate(pStream);
}

cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    return cm_stream_sync(stream) == 0 ? cudaSuccess : ret_err(cudaErrorUnknown);
}

cudaError_t cudaStreamDestroy(cudaStream_t stream) {
    cm_stream_destroy(stream);
    return cudaSuccess;
}

cudaError_t cudaEventCreate(cudaEvent_t *event) {
    if (!event) return ret_err(cudaErrorInvalidValue);
    *event = new CUevent_st{0.0, false};
    return cudaSuccess;
}

cudaError_t cudaEventCreateWithFlags(cudaEvent_t *event, unsigned int flags) {
    (void)flags;
    return cudaEventCreate(event);
}

cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
    if (!event) return ret_err(cudaErrorInvalidValue);
    cm_stream_sync(stream);
    event->timestamp_ms = cm_now_ms();
    event->recorded = true;
    return cudaSuccess;
}

cudaError_t cudaEventSynchronize(cudaEvent_t event) {
    if (!event) return ret_err(cudaErrorInvalidValue);
    return cudaSuccess;
}

cudaError_t cudaEventElapsedTime(float *ms, cudaEvent_t start, cudaEvent_t end) {
    if (!ms || !start || !end || !start->recorded || !end->recorded) {
        return ret_err(cudaErrorInvalidValue);
    }
    *ms = static_cast<float>(end->timestamp_ms - start->timestamp_ms);
    return cudaSuccess;
}

cudaError_t cudaEventDestroy(cudaEvent_t event) {
    delete event;
    return cudaSuccess;
}

}  // extern "C"
