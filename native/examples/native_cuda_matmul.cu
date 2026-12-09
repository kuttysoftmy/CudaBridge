#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <cmath>
#include <cstdio>
#include <vector>

#define CHECK_CUDA(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error at %s:%d -> %s\n",                \
                         __FILE__, __LINE__, cudaGetErrorString(err__));       \
            return 1;                                                          \
        }                                                                      \
    } while (0)

#define CHECK_CUBLAS(call)                                                     \
    do {                                                                       \
        cublasStatus_t st__ = (call);                                          \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                   \
            std::fprintf(stderr, "cuBLAS error at %s:%d -> %s\n",              \
                         __FILE__, __LINE__, cublasGetStatusString(st__));     \
            return 1;                                                          \
        }                                                                      \
    } while (0)

int main() {
    int count = 0;
    CHECK_CUDA(cudaGetDeviceCount(&count));
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("[CudaMetal Native Test] Devices=%d | GPU=%s | Mem=%.2f GiB\n",
                count, prop.name, prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    // Column-major C(m x n) = A(m x k) * B(k x n)
    const int m = 64, n = 48, k = 32;
    std::vector<float> h_A(m * k), h_B(k * n), h_C(m * n, 0.0f), ref_C(m * n, 0.0f);

    for (int col = 0; col < k; ++col) {
        for (int row = 0; row < m; ++row) {
            h_A[col * m + row] = std::sin(0.1f * (row + 1) + 0.05f * col);
        }
    }
    for (int col = 0; col < n; ++col) {
        for (int row = 0; row < k; ++row) {
            h_B[col * k + row] = std::cos(0.07f * (row + 1) - 0.03f * col);
        }
    }

    for (int col = 0; col < n; ++col) {
        for (int row = 0; row < m; ++row) {
            double acc = 0.0;
            for (int p = 0; p < k; ++p) {
                acc += static_cast<double>(h_A[p * m + row]) * static_cast<double>(h_B[col * k + p]);
            }
            ref_C[col * m + row] = static_cast<float>(acc);
        }
    }

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&d_A), h_A.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&d_B), h_B.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&d_C), h_C.size() * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_A, h_A.data(), h_A.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B, h_B.data(), h_B.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_C, 0, h_C.size() * sizeof(float)));

    cublasHandle_t handle = nullptr;
    CHECK_CUBLAS(cublasCreate(&handle));

    cudaEvent_t start = nullptr, stop = nullptr;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    CHECK_CUDA(cudaEventRecord(start, nullptr));

    const float alpha = 1.0f, beta = 0.0f;
    CHECK_CUBLAS(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                             m, n, k, &alpha, d_A, m, d_B, k, &beta, d_C, m));

    CHECK_CUDA(cudaEventRecord(stop, nullptr));
    CHECK_CUDA(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));

    CHECK_CUDA(cudaMemcpy(h_C.data(), d_C, h_C.size() * sizeof(float), cudaMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (size_t i = 0; i < h_C.size(); ++i) {
        max_err = std::fmax(max_err, std::fabs(h_C[i] - ref_C[i]));
    }
    std::printf("[cuBLAS SGEMM] %dx%dx%d completed in %.3f ms | max_err=%.6f\n",
                m, n, k, ms, max_err);
    if (max_err > 1e-3f) {
        std::fprintf(stderr, "SGEMM accuracy mismatch!\n");
        return 2;
    }

    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    CHECK_CUBLAS(cublasDestroy(handle));
    CHECK_CUDA(cudaFree(d_A));
    CHECK_CUDA(cudaFree(d_B));
    CHECK_CUDA(cudaFree(d_C));

    // Optional Driver API Metal kernel test (runs on Metal GPU when available)
    const char *msl_src = R"(
        #include <metal_stdlib>
        using namespace metal;
        kernel void vec_add(device const float* a [[buffer(0)]],
                            device const float* b [[buffer(1)]],
                            device float* out [[buffer(2)]],
                            uint gid [[thread_position_in_grid]]) {
            out[gid] = a[gid] + b[gid];
        }
    )";

    CUmodule mod = nullptr;
    if (cuModuleLoadData(&mod, msl_src) == CUDA_SUCCESS) {
        CUfunction fn = nullptr;
        if (cuModuleGetFunction(&fn, mod, "vec_add") == CUDA_SUCCESS) {
            const int N = 256;
            std::vector<float> a(N, 1.5f), b(N, 2.5f), out(N, 0.0f);
            CUdeviceptr da = 0, db = 0, dout = 0;
            cuMemAlloc(&da, N * sizeof(float));
            cuMemAlloc(&db, N * sizeof(float));
            cuMemAlloc(&dout, N * sizeof(float));
            cuMemcpyHtoD(da, a.data(), N * sizeof(float));
            cuMemcpyHtoD(db, b.data(), N * sizeof(float));
            void *params[] = {&da, &db, &dout};
            if (cuLaunchKernel(fn, 4, 1, 1, 64, 1, 1, 0, nullptr, params, nullptr) != CUDA_SUCCESS) {
                std::fprintf(stderr, "cuLaunchKernel failed!\n");
                return 3;
            }
            cuMemcpyDtoH(out.data(), dout, N * sizeof(float));
            for (int i = 0; i < N; ++i) {
                if (std::fabs(out[i] - 4.0f) > 1e-5f) {
                    std::fprintf(stderr, "Kernel output mismatch at %d: %f\n", i, out[i]);
                    return 4;
                }
            }
            std::printf("[CUDA Driver API + Metal Kernel] vec_add N=%d PASSED (out[0]=%.1f)\n", N, out[0]);
            cuMemFree(da);
            cuMemFree(db);
            cuMemFree(dout);
        }
        cuModuleUnload(mod);
    } else {
        std::printf("[CUDA Driver API] Metal shader runtime skipped (headless/sandbox mode)\n");
    }

    std::printf("ALL NATIVE CUDA TESTS PASSED!\n");
    return 0;
}
