#include <cuda_runtime.h>
#include <stdio.h>
#include <math.h>
#include <chrono>

// 融合的 Swish: f(x) = x * sigmoid(beta * x)
__global__ void swish_fused_kernel(const float* x, float* y, float beta, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float val = x[idx];
        float sig = 1.0f / (1.0f + expf(-beta * val));
        y[idx] = val * sig;
    }
}

// 非融合实现：先计算 sigmoid，再乘 x（模拟两个 kernel）
__global__ void sigmoid_kernel(const float* x, float* tmp, float beta, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        tmp[idx] = 1.0f / (1.0f + expf(-beta * x[idx]));
    }
}

__global__ void mul_kernel(const float* x, const float* tmp, float* y, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        y[idx] = x[idx] * tmp[idx];
    }
}

// 工具函数：检查 CUDA 错误
#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d - %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

int main() {
    const int N = 1 << 20; // 1M 元素
    const float beta = 0.8f;
    const int repeat = 100;
    const int warmup = 20;

    // 分配 host 内存
    float* h_x = new float[N];
    float* h_y_fused = new float[N];
    float* h_y_unfused = new float[N];
    for (int i = 0; i < N; ++i) h_x[i] = (float)(i % 1000) / 500.0f - 1.0f; // [-1, 1]

    // 分配 device 内存
    float *d_x, *d_y_fused, *d_tmp, *d_y_unfused;
    CUDA_CHECK(cudaMalloc(&d_x, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y_fused, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tmp, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y_unfused, N * sizeof(float)));

    // 拷贝输入数据到 GPU
    CUDA_CHECK(cudaMemcpy(d_x, h_x, N * sizeof(float), cudaMemcpyHostToDevice));

    // 配置启动参数
    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    // ---------- 1. 正确性测试 ----------
    swish_fused_kernel<<<blocks, threads>>>(d_x, d_y_fused, beta, N);
    // 非融合版本
    sigmoid_kernel<<<blocks, threads>>>(d_x, d_tmp, beta, N);
    mul_kernel<<<blocks, threads>>>(d_x, d_tmp, d_y_unfused, N);

    CUDA_CHECK(cudaMemcpy(h_y_fused, d_y_fused, N * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_y_unfused, d_y_unfused, N * sizeof(float), cudaMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (int i = 0; i < N; ++i) {
        float err = fabsf(h_y_fused[i] - h_y_unfused[i]);
        if (err > max_err) max_err = err;
    }
    printf("正确性验证：融合与非融合最大误差 = %e\n", max_err);

    // ---------- 2. 性能测试 ----------
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // 预热（非融合）
    for (int i = 0; i < warmup; ++i) {
        sigmoid_kernel<<<blocks, threads>>>(d_x, d_tmp, beta, N);
        mul_kernel<<<blocks, threads>>>(d_x, d_tmp, d_y_unfused, N);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // 计时非融合
    float time_unfused = 0.0f;
    cudaEventRecord(start, 0);
    for (int i = 0; i < repeat; ++i) {
        sigmoid_kernel<<<blocks, threads>>>(d_x, d_tmp, beta, N);
        mul_kernel<<<blocks, threads>>>(d_x, d_tmp, d_y_unfused, N);
    }
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&time_unfused, start, stop);
    time_unfused /= repeat;

    // 预热（融合）
    for (int i = 0; i < warmup; ++i) {
        swish_fused_kernel<<<blocks, threads>>>(d_x, d_y_fused, beta, N);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // 计时融合
    float time_fused = 0.0f;
    cudaEventRecord(start, 0);
    for (int i = 0; i < repeat; ++i) {
        swish_fused_kernel<<<blocks, threads>>>(d_x, d_y_fused, beta, N);
    }
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&time_fused, start, stop);
    time_fused /= repeat;

    // 计算带宽 (GB/s)
    // 前向读写：读 x，写 y；2 * N * 4 bytes
    double bytes = 2.0 * N * sizeof(float);
    double bw_unfused = bytes / (time_unfused / 1000.0) / 1e9;  // 注意 time_unfused 是两个 kernel 的总时间，所以带宽计算稍低
    double bw_fused   = bytes / (time_fused   / 1000.0) / 1e9;

    printf("\n=== 性能对比 (元素数: %d, 重复 %d 次) ===\n", N, repeat);
    printf("%-25s %-15s %-15s %-15s\n", "指标", "非融合", "融合", "加速比");
    printf("----------------------------------------------------------------------\n");
    printf("%-25s %-15.4f %-15.4f %-14.2fx\n", "平均延迟 (ms)", time_unfused, time_fused, time_unfused / time_fused);
    printf("%-25s %-15.2f %-15.2f\n", "有效带宽 (GB/s)", bw_unfused, bw_fused);

    // 清理
    delete[] h_x; delete[] h_y_fused; delete[] h_y_unfused;
    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_y_fused));
    CUDA_CHECK(cudaFree(d_tmp)); CUDA_CHECK(cudaFree(d_y_unfused));
    CUDA_CHECK(cudaEventDestroy(start)); CUDA_CHECK(cudaEventDestroy(stop));

    return 0;
}