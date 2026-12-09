#ifndef CUDAMETAL_NATIVE_BACKEND_H
#define CUDAMETAL_NATIVE_BACKEND_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CudaMetalDeviceInfo {
    char name[256];
    size_t total_mem;
    size_t free_mem;
    int multiprocessor_count;
    int max_threads_per_block;
    int warp_size;
    int available;
} CudaMetalDeviceInfo;

int cm_init(void);
int cm_get_device_count(void);
int cm_get_device_info(CudaMetalDeviceInfo *info);

void *cm_alloc(size_t size);
int cm_free(void *ptr);
int cm_is_device_ptr(const void *ptr);
int cm_memcpy(void *dst, const void *src, size_t size);
int cm_memset(void *dst, int value, size_t count);

void *cm_stream_create(void);
void cm_stream_destroy(void *stream);
int cm_stream_sync(void *stream);
int cm_device_sync(void);

double cm_now_ms(void);

/* GPU-accelerated MPS SGEMM on column-major buffers. Returns 0 on success, -1 to fallback to Accelerate. */
int cm_mps_sgemm(int transa, int transb,
                 int m, int n, int k,
                 float alpha,
                 const float *A, int lda,
                 const float *B, int ldb,
                 float beta,
                 float *C, int ldc,
                 void *stream);

/* Metal compute module & kernel launch */
void *cm_module_load_msl(const char *msl_source, char *err_buf, size_t err_cap);
void cm_module_unload(void *mod);
void *cm_module_get_function(void *mod, const char *name);
int cm_launch_kernel(void *func,
                     unsigned int grid_x, unsigned int grid_y, unsigned int grid_z,
                     unsigned int block_x, unsigned int block_y, unsigned int block_z,
                     unsigned int shared_mem_bytes, void *stream,
                     void **kernel_params, size_t *param_sizes, int num_params);

/* Thread-local last CUDA error tracking */
void cm_set_last_error(int err);
int cm_get_last_error(void);
int cm_peek_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* CUDAMETAL_NATIVE_BACKEND_H */
