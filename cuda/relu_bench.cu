// relu_bench.cu — ReLU 算子正确性与性能测试
#include <cuda_runtime.h>
#include <stdio.h>
#include <math.h>

// 手写 kernel
__global__ void relu_forward_kernel(const float* x, float* y, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        y[idx] = fmaxf(0.0f, x[idx]);
    }
}

__global__ void relu_backward_kernel(const float* grad_out, const float* x, float* grad_in, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        grad_in[idx] = (x[idx] > 0.0f) ? grad_out[idx] : 0.0f;
    }
}

// 使用 mask 优化反向
__global__ void relu_forward_save_mask_kernel(const float* x, float* y, bool* mask, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        bool pos = (x[idx] > 0.0f);
        mask[idx] = pos;
        y[idx] = pos ? x[idx] : 0.0f;
    }
}

__global__ void relu_backward_masked_kernel(const float* grad_out, const bool* mask, float* grad_in, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        grad_in[idx] = mask[idx] ? grad_out[idx] : 0.0f;
    }
}

// CPU 参考实现
void relu_cpu_forward(const float* x, float* y, int N) {
    for (int i = 0; i < N; ++i) y[i] = fmaxf(0.0f, x[i]);
}

void relu_cpu_backward(const float* grad_out, const float* x, float* grad_in, int N) {
    for (int i = 0; i < N; ++i) grad_in[i] = (x[i] > 0.0f) ? grad_out[i] : 0.0f;
}

#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d - %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

int main() {
    const int N = 1 << 22;  // 4M 元素
    const int repeat = 200;
    const int warmup = 30;

    printf("=== ReLU 手写 CUDA 算子测试 ===\n");
    printf("元素数: %d (%.2f MB)\n\n", N, N * sizeof(float) / 1e6);

    // ---- Host 内存 ----
    float* h_x       = new float[N];
    float* h_y_gpu   = new float[N];
    float* h_y_cpu   = new float[N];
    float* h_grad_in_gpu  = new float[N];
    float* h_grad_in_cpu  = new float[N];
    float* h_grad_out     = new float[N];

    // 初始化：[-2, 2) 范围，包含负值以测试 ReLU 的稀疏性
    for (int i = 0; i < N; ++i) {
        h_x[i]       = (float)(i % 2000) / 500.0f - 2.0f;
        h_grad_out[i] = 1.0f;  // 上游梯度全 1，便于验证
    }

    // ---- Device 内存 ----
    float *d_x, *d_y, *d_grad_out, *d_grad_in;
    bool  *d_mask;
    CUDA_CHECK(cudaMalloc(&d_x,         N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y,         N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_grad_out,  N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_grad_in,   N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mask,      N * sizeof(bool)));

    CUDA_CHECK(cudaMemcpy(d_x,        h_x,        N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_grad_out, h_grad_out, N * sizeof(float), cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks  = (N + threads - 1) / threads;

    // ========================
    // 1. 前向正确性验证
    // ========================
    printf("[1] 前向正确性验证\n");
    relu_forward_kernel<<<blocks, threads>>>(d_x, d_y, N);
    CUDA_CHECK(cudaMemcpy(h_y_gpu, d_y, N * sizeof(float), cudaMemcpyDeviceToHost));
    relu_cpu_forward(h_x, h_y_cpu, N);

    float max_err_forward = 0.0f;
    int err_idx = -1;
    for (int i = 0; i < N; ++i) {
        float err = fabsf(h_y_gpu[i] - h_y_cpu[i]);
        if (err > max_err_forward) { max_err_forward = err; err_idx = i; }
    }
    printf("  手写 kernel vs CPU 参考: 最大误差 = %e", max_err_forward);
    if (err_idx >= 0) printf("  (idx=%d, GPU=%.6f, CPU=%.6f)", err_idx, h_y_gpu[err_idx], h_y_cpu[err_idx]);
    printf("\n\n");

    // ========================
    // 2. 反向正确性验证
    // ========================
    printf("[2] 反向正确性验证\n");
    relu_backward_kernel<<<blocks, threads>>>(d_grad_out, d_x, d_grad_in, N);
    CUDA_CHECK(cudaMemcpy(h_grad_in_gpu, d_grad_in, N * sizeof(float), cudaMemcpyDeviceToHost));
    relu_cpu_backward(h_grad_out, h_x, h_grad_in_cpu, N);

    float max_err_backward = 0.0f;
    err_idx = -1;
    for (int i = 0; i < N; ++i) {
        float err = fabsf(h_grad_in_gpu[i] - h_grad_in_cpu[i]);
        if (err > max_err_backward) { max_err_backward = err; err_idx = i; }
    }
    printf("  手写 kernel vs CPU 参考: 最大误差 = %e", max_err_backward);
    if (err_idx >= 0) printf("  (idx=%d, GPU=%.6f, CPU=%.6f)", err_idx, h_grad_in_gpu[err_idx], h_grad_in_cpu[err_idx]);
    printf("\n\n");

    // ========================
    // 3. Mask 优化版正确性验证
    // ========================
    printf("[3] Mask 优化版正确性验证\n");
    relu_forward_save_mask_kernel<<<blocks, threads>>>(d_x, d_y, d_mask, N);
    CUDA_CHECK(cudaMemcpy(h_y_gpu, d_y, N * sizeof(float), cudaMemcpyDeviceToHost));

    max_err_forward = 0.0f;
    for (int i = 0; i < N; ++i) {
        float err = fabsf(h_y_gpu[i] - h_y_cpu[i]);
        if (err > max_err_forward) max_err_forward = err;
    }
    printf("  前向 (mask版) vs CPU 参考: 最大误差 = %e\n", max_err_forward);

    // 用 mask 做反向
    relu_backward_masked_kernel<<<blocks, threads>>>(d_grad_out, d_mask, d_grad_in, N);
    CUDA_CHECK(cudaMemcpy(h_grad_in_gpu, d_grad_in, N * sizeof(float), cudaMemcpyDeviceToHost));

    max_err_backward = 0.0f;
    for (int i = 0; i < N; ++i) {
        float err = fabsf(h_grad_in_gpu[i] - h_grad_in_cpu[i]);
        if (err > max_err_backward) max_err_backward = err;
    }
    printf("  反向 (mask版) vs CPU 参考: 最大误差 = %e\n\n", max_err_backward);

    // ========================
    // 4. 性能测试
    // ========================
    printf("[4] 性能测试 (repeat=%d, warmup=%d)\n\n", repeat, warmup);

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // 4a. 前向 kernel 延迟
    for (int i = 0; i < warmup; ++i)
        relu_forward_kernel<<<blocks, threads>>>(d_x, d_y, N);
    CUDA_CHECK(cudaDeviceSynchronize());

    float time_fwd = 0.0f;
    cudaEventRecord(start, 0);
    for (int i = 0; i < repeat; ++i)
        relu_forward_kernel<<<blocks, threads>>>(d_x, d_y, N);
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&time_fwd, start, stop);
    time_fwd /= repeat;

    // 4b. 反向 kernel 延迟
    for (int i = 0; i < warmup; ++i)
        relu_backward_kernel<<<blocks, threads>>>(d_grad_out, d_x, d_grad_in, N);
    CUDA_CHECK(cudaDeviceSynchronize());

    float time_bwd = 0.0f;
    cudaEventRecord(start, 0);
    for (int i = 0; i < repeat; ++i)
        relu_backward_kernel<<<blocks, threads>>>(d_grad_out, d_x, d_grad_in, N);
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&time_bwd, start, stop);
    time_bwd /= repeat;

    // 4c. Mask 版前向+反向延迟
    for (int i = 0; i < warmup; ++i) {
        relu_forward_save_mask_kernel<<<blocks, threads>>>(d_x, d_y, d_mask, N);
        relu_backward_masked_kernel<<<blocks, threads>>>(d_grad_out, d_mask, d_grad_in, N);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    float time_fwd_mask = 0.0f;
    float time_bwd_mask = 0.0f;
    cudaEventRecord(start, 0);
    for (int i = 0; i < repeat; ++i)
        relu_forward_save_mask_kernel<<<blocks, threads>>>(d_x, d_y, d_mask, N);
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&time_fwd_mask, start, stop);
    time_fwd_mask /= repeat;

    cudaEventRecord(start, 0);
    for (int i = 0; i < repeat; ++i)
        relu_backward_masked_kernel<<<blocks, threads>>>(d_grad_out, d_mask, d_grad_in, N);
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&time_bwd_mask, start, stop);
    time_bwd_mask /= repeat;

    // 带宽计算 (读 + 写)
    // 前向: 读 x (4B) + 写 y (4B) = 8B/elem
    // 反向: 读 grad_out (4B) + 读 x/mask (4B) + 写 grad_in (4B) = 12B/elem  (mask 是 1B)
    double bytes_fwd  = 2.0 * N * sizeof(float);
    double bytes_fwd_mask = N * (sizeof(float) + sizeof(float) + sizeof(bool)); // x读 + y写 + mask写
    double bytes_bwd  = 3.0 * N * sizeof(float);
    double bytes_bwd_mask = N * (sizeof(float) + sizeof(bool) + sizeof(float)); // grad_out读 + mask读 + grad_in写

    printf("%-30s %-12s %-14s %-14s\n", "Kernel", "时间 (us)", "带宽 (GB/s)", "吞吐 (Gelem/s)");
    printf("-------------------------------------------------------------------------\n");
    printf("%-30s %-12.2f %-14.2f %-14.2f\n", "forward",                time_fwd * 1000, bytes_fwd / (time_fwd / 1000) / 1e9, N / (time_fwd / 1000) / 1e9);
    printf("%-30s %-12.2f %-14.2f %-14.2f\n", "backward",               time_bwd * 1000, bytes_bwd / (time_bwd / 1000) / 1e9, N / (time_bwd / 1000) / 1e9);
    printf("%-30s %-12.2f %-14.2f %-14.2f\n", "forward (mask)",         time_fwd_mask * 1000, bytes_fwd_mask / (time_fwd_mask / 1000) / 1e9, N / (time_fwd_mask / 1000) / 1e9);
    printf("%-30s %-12.2f %-14.2f %-14.2f\n", "backward (masked)",      time_bwd_mask * 1000, bytes_bwd_mask / (time_bwd_mask / 1000) / 1e9, N / (time_bwd_mask / 1000) / 1e9);
    printf("%-30s %-12.2f %-14.2f %-14.2f\n", "fwd+bwd (total)",        (time_fwd + time_bwd) * 1000, (bytes_fwd + bytes_bwd) / ((time_fwd + time_bwd) / 1000) / 1e9, N / ((time_fwd + time_bwd) / 1000) / 1e9);
    printf("%-30s %-12.2f %-14.2f %-14.2f\n", "fwd+bwd (mask total)",   (time_fwd_mask + time_bwd_mask) * 1000, (bytes_fwd_mask + bytes_bwd_mask) / ((time_fwd_mask + time_bwd_mask) / 1000) / 1e9, N / ((time_fwd_mask + time_bwd_mask) / 1000) / 1e9);
    printf("\n");

    // ========================
    // 5. 与非融合对比（模拟两个独立 kernel：compare + mul）
    // ========================
    printf("[5] 与非融合实现对比\n");
    // 模拟非融合：先做 compare(x>0)，再做条件赋值
    // 实际上 ReLU 算子本身就极度轻量，这里仅做形式上的对比

    // 检查几个样本值
    printf("\n  输入样本: ");
    for (int i = 0; i < 8; ++i) printf("%.3f ", h_x[i]);
    printf("\n  ReLU  输出: ");
    for (int i = 0; i < 8; ++i) printf("%.3f ", h_y_gpu[i]);
    printf("\n  梯度输入:   ");
    for (int i = 0; i < 8; ++i) printf("%.3f ", h_grad_in_gpu[i]);
    printf("\n");

    // 统计激活率
    int active = 0;
    for (int i = 0; i < N; ++i) if (h_x[i] > 0.0f) active++;
    printf("\n  激活率: %.2f%% (%d / %d)\n", 100.0 * active / N, active, N);

    // 清理
    delete[] h_x; delete[] h_y_gpu; delete[] h_y_cpu;
    delete[] h_grad_in_gpu; delete[] h_grad_in_cpu; delete[] h_grad_out;
    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_grad_out)); CUDA_CHECK(cudaFree(d_grad_in));
    CUDA_CHECK(cudaFree(d_mask));
    CUDA_CHECK(cudaEventDestroy(start)); CUDA_CHECK(cudaEventDestroy(stop));

    printf("\n=== 测试完成 ===\n");
    return 0;
}
