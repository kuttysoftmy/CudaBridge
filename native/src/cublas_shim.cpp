#include "cublas_v2.h"
#include "backend.h"

#include <Accelerate/Accelerate.h>
#include <cstdlib>

struct cublasContext {
    cudaStream_t stream;
};

static enum CBLAS_TRANSPOSE to_cblas_trans(cublasOperation_t op) {
    switch (op) {
        case CUBLAS_OP_T: return CblasTrans;
        case CUBLAS_OP_C: return CblasConjTrans;
        case CUBLAS_OP_N:
        default: return CblasNoTrans;
    }
}

extern "C" {

cublasStatus_t cublasCreate_v2(cublasHandle_t *handle) {
    if (!handle) return CUBLAS_STATUS_INVALID_VALUE;
    if (cm_init() != 0) return CUBLAS_STATUS_NOT_INITIALIZED;
    auto *ctx = new cublasContext{nullptr};
    *handle = ctx;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasDestroy_v2(cublasHandle_t handle) {
    delete handle;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSetStream_v2(cublasHandle_t handle, cudaStream_t streamId) {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    handle->stream = streamId;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasGetStream_v2(cublasHandle_t handle, cudaStream_t *streamId) {
    if (!handle || !streamId) return CUBLAS_STATUS_INVALID_VALUE;
    *streamId = handle->stream;
    return CUBLAS_STATUS_SUCCESS;
}

const char *cublasGetStatusString(cublasStatus_t status) {
    switch (status) {
        case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
        case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
        case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
        case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
        case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
        case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
        case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
        case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
        case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
        default: return "CUBLAS_STATUS_UNKNOWN";
    }
}

cublasStatus_t cublasSgemm_v2(cublasHandle_t handle,
                              cublasOperation_t transa, cublasOperation_t transb,
                              int m, int n, int k,
                              const float *alpha,
                              const float *A, int lda,
                              const float *B, int ldb,
                              const float *beta,
                              float *C, int ldc) {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta || !A || !B || !C || m < 0 || n < 0 || k < 0) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (m == 0 || n == 0 || k == 0) return CUBLAS_STATUS_SUCCESS;

    /* Try Apple M4 GPU execution via Metal Performance Shaders first */
    if (cm_mps_sgemm(transa != CUBLAS_OP_N ? 1 : 0,
                     transb != CUBLAS_OP_N ? 1 : 0,
                     m, n, k, *alpha, A, lda, B, ldb, *beta, C, ldc,
                     handle->stream) == 0) {
        return CUBLAS_STATUS_SUCCESS;
    }

    /* Fallback to Apple Accelerate BLAS (column-major) */
    cblas_sgemm(CblasColMajor,
                to_cblas_trans(transa),
                to_cblas_trans(transb),
                m, n, k,
                *alpha, A, lda, B, ldb, *beta, C, ldc);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasDgemm_v2(cublasHandle_t handle,
                              cublasOperation_t transa, cublasOperation_t transb,
                              int m, int n, int k,
                              const double *alpha,
                              const double *A, int lda,
                              const double *B, int ldb,
                              const double *beta,
                              double *C, int ldc) {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta || !A || !B || !C || m < 0 || n < 0 || k < 0) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (m == 0 || n == 0 || k == 0) return CUBLAS_STATUS_SUCCESS;
    cblas_dgemm(CblasColMajor,
                to_cblas_trans(transa),
                to_cblas_trans(transb),
                m, n, k,
                *alpha, A, lda, B, ldb, *beta, C, ldc);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSaxpy_v2(cublasHandle_t handle, int n,
                              const float *alpha,
                              const float *x, int incx,
                              float *y, int incy) {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !x || !y || n < 0) return CUBLAS_STATUS_INVALID_VALUE;
    cblas_saxpy(n, *alpha, x, incx, y, incy);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSscal_v2(cublasHandle_t handle, int n,
                              const float *alpha,
                              float *x, int incx) {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !x || n < 0) return CUBLAS_STATUS_INVALID_VALUE;
    cblas_sscal(n, *alpha, x, incx);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSdot_v2(cublasHandle_t handle, int n,
                             const float *x, int incx,
                             const float *y, int incy,
                             float *result) {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!x || !y || !result || n < 0) return CUBLAS_STATUS_INVALID_VALUE;
    *result = cblas_sdot(n, x, incx, y, incy);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSnrm2_v2(cublasHandle_t handle, int n,
                              const float *x, int incx,
                              float *result) {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!x || !result || n < 0) return CUBLAS_STATUS_INVALID_VALUE;
    *result = cblas_snrm2(n, x, incx);
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSgemv_v2(cublasHandle_t handle, cublasOperation_t trans,
                              int m, int n,
                              const float *alpha,
                              const float *A, int lda,
                              const float *x, int incx,
                              const float *beta,
                              float *y, int incy) {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!alpha || !beta || !A || !x || !y || m < 0 || n < 0) return CUBLAS_STATUS_INVALID_VALUE;
    cblas_sgemv(CblasColMajor, to_cblas_trans(trans), m, n, *alpha, A, lda, x, incx, *beta, y, incy);
    return CUBLAS_STATUS_SUCCESS;
}

}  // extern "C"
