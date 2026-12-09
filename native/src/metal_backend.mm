#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <Accelerate/Accelerate.h>
#include <mach/mach.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "backend.h"

namespace {

struct BufferEntry {
    __strong id<MTLBuffer> buffer;
    void *host_fallback;
    size_t size;
};

struct StreamEntry {
    __strong id<MTLCommandQueue> queue;
    __strong id<MTLCommandBuffer> last_cmd;
};

struct ModuleEntry {
    __strong id<MTLLibrary> library;
};

struct FunctionEntry {
    __strong id<MTLComputePipelineState> pipeline;
    __strong id<MTLFunction> fn;
    int num_buffer_args;
};

struct GlobalState {
    std::mutex mu;
    bool initialized = false;
    __strong id<MTLDevice> device = nil;
    __strong id<MTLCommandQueue> default_queue = nil;
    std::map<uintptr_t, BufferEntry> buffers;
    std::vector<StreamEntry *> streams;
};

GlobalState &state() {
    static GlobalState s;
    return s;
}

thread_local int tl_last_error = 0;

size_t query_physical_mem() {
    uint64_t mem = 0;
    size_t len = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0 && mem > 0) {
        return static_cast<size_t>(mem);
    }
    return 0;
}

size_t query_free_mem(size_t total_fallback) {
    mach_port_t host = mach_host_self();
    vm_size_t page_size = 0;
    host_page_size(host, &page_size);
    vm_statistics64_data_t vm_stat;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm_stat), &count) == KERN_SUCCESS) {
        uint64_t free_pages = vm_stat.free_count + vm_stat.inactive_count + vm_stat.purgeable_count;
        return static_cast<size_t>(free_pages * page_size);
    }
    return total_fallback / 2;
}

bool lookup_buffer_locked(const void *ptr, id<MTLBuffer> __autoreleasing *out_buf, size_t *out_offset, size_t *out_remaining) {
    if (!ptr) return false;
    uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    auto &bufs = state().buffers;
    auto it = bufs.upper_bound(addr);
    if (it == bufs.begin()) return false;
    --it;
    uintptr_t base = it->first;
    size_t sz = it->second.size;
    if (addr >= base && addr < base + sz) {
        if (out_buf) *out_buf = it->second.buffer;
        if (out_offset) *out_offset = static_cast<size_t>(addr - base);
        if (out_remaining) *out_remaining = sz - static_cast<size_t>(addr - base);
        return true;
    }
    return false;
}

id<MTLCommandQueue> queue_for_stream(void *stream) {
    if (stream) {
        auto *se = reinterpret_cast<StreamEntry *>(stream);
        if (se->queue) return se->queue;
    }
    return state().default_queue;
}

}  // namespace

extern "C" {

int cm_init(void) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(state().mu);
        if (state().initialized) {
            return 0;
        }
        state().device = MTLCreateSystemDefaultDevice();
        if (state().device) {
            state().default_queue = [state().device newCommandQueue];
        }
        state().initialized = true;
        return 0;
    }
}

int cm_get_device_count(void) {
    if (cm_init() != 0) return 0;
    return 1;
}

int cm_get_device_info(CudaMetalDeviceInfo *info) {
    if (!info) return -1;
    std::memset(info, 0, sizeof(*info));
    if (cm_init() != 0) return -1;

    @autoreleasepool {
        std::lock_guard<std::mutex> lock(state().mu);
        id<MTLDevice> dev = state().device;
        size_t phys = query_physical_mem();
        if (dev) {
            const char *dev_name = dev.name.UTF8String;
            std::snprintf(info->name, sizeof(info->name), "%s (CudaMetal)", dev_name ? dev_name : "Apple Silicon GPU");
            size_t recommended = static_cast<size_t>(dev.recommendedMaxWorkingSetSize);
            info->total_mem = recommended > 0 ? recommended : phys;
            info->max_threads_per_block = static_cast<int>(dev.maxThreadsPerThreadgroup.width);
        } else {
            char brand[128] = "Apple Silicon";
            size_t blen = sizeof(brand);
            sysctlbyname("machdep.cpu.brand_string", brand, &blen, nullptr, 0);
            std::snprintf(info->name, sizeof(info->name), "%s (CudaMetal Accelerate)", brand);
            info->total_mem = phys > 0 ? phys : (size_t)8 * 1024 * 1024 * 1024;
            info->max_threads_per_block = 1024;
        }
        size_t free_sys = query_free_mem(info->total_mem);
        info->free_mem = std::min(free_sys, info->total_mem);

        int ncpu = 8;
        size_t ncpu_len = sizeof(ncpu);
        sysctlbyname("hw.ncpu", &ncpu, &ncpu_len, nullptr, 0);
        info->multiprocessor_count = std::max(8, ncpu);
        if (info->max_threads_per_block <= 0) info->max_threads_per_block = 1024;
        info->warp_size = 32;
        info->available = 1;
        return 0;
    }
}

void *cm_alloc(size_t size) {
    if (cm_init() != 0) return nullptr;
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(state().mu);
        size_t alloc_size = size == 0 ? 16 : size;
        if (state().device) {
            id<MTLBuffer> buf = [state().device newBufferWithLength:alloc_size options:MTLResourceStorageModeShared];
            if (!buf) return nullptr;
            void *ptr = buf.contents;
            state().buffers[reinterpret_cast<uintptr_t>(ptr)] = BufferEntry{buf, nullptr, alloc_size};
            return ptr;
        }
        void *ptr = nullptr;
        if (posix_memalign(&ptr, 64, alloc_size) != 0 || !ptr) return nullptr;
        std::memset(ptr, 0, alloc_size);
        state().buffers[reinterpret_cast<uintptr_t>(ptr)] = BufferEntry{nil, ptr, alloc_size};
        return ptr;
    }
}

int cm_free(void *ptr) {
    if (!ptr) return 0;
    std::lock_guard<std::mutex> lock(state().mu);
    auto it = state().buffers.find(reinterpret_cast<uintptr_t>(ptr));
    if (it == state().buffers.end()) {
        return -1;
    }
    if (it->second.host_fallback) {
        std::free(it->second.host_fallback);
    }
    state().buffers.erase(it);
    return 0;
}

int cm_is_device_ptr(const void *ptr) {
    if (!ptr) return 0;
    std::lock_guard<std::mutex> lock(state().mu);
    return lookup_buffer_locked(ptr, nullptr, nullptr, nullptr) ? 1 : 0;
}

int cm_memcpy(void *dst, const void *src, size_t size) {
    if (size == 0) return 0;
    if (!dst || !src) return -1;
    std::memmove(dst, src, size);
    return 0;
}

int cm_memset(void *dst, int value, size_t count) {
    if (count == 0) return 0;
    if (!dst) return -1;
    std::memset(dst, value, count);
    return 0;
}

void *cm_stream_create(void) {
    if (cm_init() != 0) return nullptr;
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(state().mu);
        auto *se = new StreamEntry();
        se->queue = state().device ? [state().device newCommandQueue] : nil;
        se->last_cmd = nil;
        state().streams.push_back(se);
        return se;
    }
}

void cm_stream_destroy(void *stream) {
    if (!stream) return;
    std::lock_guard<std::mutex> lock(state().mu);
    auto *se = reinterpret_cast<StreamEntry *>(stream);
    auto &vec = state().streams;
    vec.erase(std::remove(vec.begin(), vec.end(), se), vec.end());
    delete se;
}

int cm_stream_sync(void *stream) {
    if (!stream) return cm_device_sync();
    @autoreleasepool {
        auto *se = reinterpret_cast<StreamEntry *>(stream);
        if (se->last_cmd) {
            [se->last_cmd waitUntilCompleted];
            se->last_cmd = nil;
        }
        return 0;
    }
}

int cm_device_sync(void) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(state().mu);
        for (auto *se : state().streams) {
            if (se && se->last_cmd) {
                [se->last_cmd waitUntilCompleted];
                se->last_cmd = nil;
            }
        }
        return 0;
    }
}

double cm_now_ms(void) {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

int cm_mps_sgemm(int transa, int transb,
                 int m, int n, int k,
                 float alpha,
                 const float *A, int lda,
                 const float *B, int ldb,
                 float beta,
                 float *C, int ldc,
                 void *stream) {
    if (cm_init() != 0 || !state().device) return -1;
    if (m <= 0 || n <= 0 || k <= 0) return 0;

    @autoreleasepool {
        id<MTLBuffer> bufA = nil, bufB = nil, bufC = nil;
        size_t offA = 0, offB = 0, offC = 0;
        {
            std::lock_guard<std::mutex> lock(state().mu);
            if (!lookup_buffer_locked(A, &bufA, &offA, nullptr) ||
                !lookup_buffer_locked(B, &bufB, &offB, nullptr) ||
                !lookup_buffer_locked(C, &bufC, &offC, nullptr) ||
                !bufA || !bufB || !bufC) {
                return -1;
            }
        }

        // Verify buffer alignment and leading dimensions for MPS
        if ((offA % 4) != 0 || (offB % 4) != 0 || (offC % 4) != 0) return -1;

        BOOL tA = (transa != 0);
        BOOL tB = (transb != 0);

        // Column-major C(m x n) = op(A)(m x k) * op(B)(k x n)
        // Equivalent row-major: C^T(n x m) = op(B)^T(n x k) * op(A)^T(k x m)
        NSUInteger rowsB_rm = tB ? k : n;
        NSUInteger colsB_rm = tB ? n : k;
        NSUInteger rowsA_rm = tA ? m : k;
        NSUInteger colsA_rm = tA ? k : m;

        NSUInteger rowBytesB = static_cast<NSUInteger>(ldb) * sizeof(float);
        NSUInteger rowBytesA = static_cast<NSUInteger>(lda) * sizeof(float);
        NSUInteger rowBytesC = static_cast<NSUInteger>(ldc) * sizeof(float);

        if (rowBytesB < colsB_rm * sizeof(float) ||
            rowBytesA < colsA_rm * sizeof(float) ||
            rowBytesC < static_cast<NSUInteger>(m) * sizeof(float)) {
            return -1;
        }

        // MPSMatrixMultiplication uses row-major descriptors
        MPSMatrixDescriptor *descLeft = [MPSMatrixDescriptor
            matrixDescriptorWithRows:rowsB_rm
                             columns:colsB_rm
                            rowBytes:rowBytesB
                            dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor *descRight = [MPSMatrixDescriptor
            matrixDescriptorWithRows:rowsA_rm
                             columns:colsA_rm
                            rowBytes:rowBytesA
                            dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor *descOut = [MPSMatrixDescriptor
            matrixDescriptorWithRows:static_cast<NSUInteger>(n)
                             columns:static_cast<NSUInteger>(m)
                            rowBytes:rowBytesC
                            dataType:MPSDataTypeFloat32];

        MPSMatrix *matLeft = [[MPSMatrix alloc] initWithBuffer:bufB offset:offB descriptor:descLeft];
        MPSMatrix *matRight = [[MPSMatrix alloc] initWithBuffer:bufA offset:offA descriptor:descRight];
        MPSMatrix *matOut = [[MPSMatrix alloc] initWithBuffer:bufC offset:offC descriptor:descOut];

        MPSMatrixMultiplication *mm = [[MPSMatrixMultiplication alloc]
            initWithDevice:state().device
             transposeLeft:tB
            transposeRight:tA
                resultRows:static_cast<NSUInteger>(n)
             resultColumns:static_cast<NSUInteger>(m)
           interiorColumns:static_cast<NSUInteger>(k)
                     alpha:static_cast<double>(alpha)
                      beta:static_cast<double>(beta)];

        id<MTLCommandQueue> q = queue_for_stream(stream);
        id<MTLCommandBuffer> cmd = [q commandBuffer];
        [mm encodeToCommandBuffer:cmd leftMatrix:matLeft rightMatrix:matRight resultMatrix:matOut];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.error != nil) {
            return -1;
        }
        return 0;
    }
}

void *cm_module_load_msl(const char *msl_source, char *err_buf, size_t err_cap) {
    if (!msl_source || cm_init() != 0 || !state().device) return nullptr;
    @autoreleasepool {
        NSError *err = nil;
        NSString *src = [NSString stringWithUTF8String:msl_source];
        if (!src) return nullptr;
        id<MTLLibrary> lib = [state().device newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            if (err_buf && err_cap > 0) {
                const char *msg = err.localizedDescription.UTF8String;
                std::snprintf(err_buf, err_cap, "%s", msg ? msg : "Metal compile error");
            }
            return nullptr;
        }
        auto *me = new ModuleEntry();
        me->library = lib;
        return me;
    }
}

void cm_module_unload(void *mod) {
    delete reinterpret_cast<ModuleEntry *>(mod);
}

void *cm_module_get_function(void *mod, const char *name) {
    if (!mod || !name) return nullptr;
    @autoreleasepool {
        auto *me = reinterpret_cast<ModuleEntry *>(mod);
        NSString *fn_name = [NSString stringWithUTF8String:name];
        id<MTLFunction> fn = [me->library newFunctionWithName:fn_name];
        if (!fn) return nullptr;
        NSError *err = nil;
        MTLAutoreleasedComputePipelineReflection reflection = nil;
        id<MTLComputePipelineState> pso = [state().device
            newComputePipelineStateWithFunction:fn
                                        options:MTLPipelineOptionBindingInfo
                                     reflection:&reflection
                                          error:&err];
        if (!pso) return nullptr;
        int max_buf_idx = -1;
        if (reflection) {
            for (id<MTLBinding> binding in reflection.bindings) {
                if (binding.type == MTLBindingTypeBuffer && static_cast<int>(binding.index) > max_buf_idx) {
                    max_buf_idx = static_cast<int>(binding.index);
                }
            }
        }
        auto *fe = new FunctionEntry();
        fe->fn = fn;
        fe->pipeline = pso;
        fe->num_buffer_args = max_buf_idx + 1;
        return fe;
    }
}

int cm_launch_kernel(void *func,
                     unsigned int grid_x, unsigned int grid_y, unsigned int grid_z,
                     unsigned int block_x, unsigned int block_y, unsigned int block_z,
                     unsigned int shared_mem_bytes, void *stream,
                     void **kernel_params, size_t *param_sizes, int num_params) {
    if (!func || cm_init() != 0 || !state().device) return -1;
    @autoreleasepool {
        auto *fe = reinterpret_cast<FunctionEntry *>(func);
        id<MTLCommandQueue> q = queue_for_stream(stream);
        id<MTLCommandBuffer> cmd = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:fe->pipeline];

        int count = (num_params >= 0) ? num_params : fe->num_buffer_args;
        if (kernel_params && count > 0) {
            for (int i = 0; i < count; ++i) {
                if (!kernel_params[i]) break;
                void *candidate_ptr = *reinterpret_cast<void **>(kernel_params[i]);
                id<MTLBuffer> buf = nil;
                size_t off = 0;
                bool is_buf = false;
                {
                    std::lock_guard<std::mutex> lock(state().mu);
                    is_buf = lookup_buffer_locked(candidate_ptr, &buf, &off, nullptr);
                }
                if (is_buf) {
                    [enc setBuffer:buf offset:off atIndex:static_cast<NSUInteger>(i)];
                } else {
                    size_t sz = (param_sizes && param_sizes[i] > 0) ? param_sizes[i] : sizeof(uint64_t);
                    [enc setBytes:kernel_params[i] length:sz atIndex:static_cast<NSUInteger>(i)];
                }
            }
        }

        if (shared_mem_bytes > 0) {
            [enc setThreadgroupMemoryLength:shared_mem_bytes atIndex:0];
        }

        MTLSize grid = MTLSizeMake(std::max(1u, grid_x), std::max(1u, grid_y), std::max(1u, grid_z));
        MTLSize tg = MTLSizeMake(std::max(1u, block_x), std::max(1u, block_y), std::max(1u, block_z));
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        return cmd.error ? -1 : 0;
    }
}

void cm_set_last_error(int err) {
    tl_last_error = err;
}

int cm_get_last_error(void) {
    int e = tl_last_error;
    tl_last_error = 0;
    return e;
}

int cm_peek_last_error(void) {
    return tl_last_error;
}

}  // extern "C"
