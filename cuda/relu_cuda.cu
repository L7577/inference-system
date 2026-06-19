// relu_cuda.cu — 手写 ReLU 激活函数 CUDA 算子
// ReLU: f(x) = max(0, x)
// 导数: f'(x) = x > 0 ? 1 : 0
#include <cuda_runtime.h>

// ============================================================
// 前向 kernel：每个线程处理一个元素
// ============================================================
__global__ void relu_forward_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    const int N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float x = input[idx];
        output[idx] = fmaxf(0.0f, x);
    }
}

// 调用接口
void relu_forward_cuda(
    const float* input,
    float* output,
    int N,
    cudaStream_t stream)
{
    const int threads = 256;
    const int blocks = (N + threads - 1) / threads;
    relu_forward_kernel<<<blocks, threads, 0, stream>>>(input, output, N);
}

// ============================================================
// 反向 kernel：grad_input = grad_output * (input > 0 ? 1 : 0)
// ============================================================
__global__ void relu_backward_kernel(
    const float* __restrict__ grad_output,
    const float* __restrict__ input,   // 前向的输入，用于判断正负
    float* __restrict__ grad_input,
    const int N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // ReLU 导数: x > 0 → 1, x <= 0 → 0
        float grad = (input[idx] > 0.0f) ? grad_output[idx] : 0.0f;
        grad_input[idx] = grad;
    }
}

void relu_backward_cuda(
    const float* grad_output,
    const float* input,
    float* grad_input,
    int N,
    cudaStream_t stream)
{
    const int threads = 256;
    const int blocks = (N + threads - 1) / threads;
    relu_backward_kernel<<<blocks, threads, 0, stream>>>(grad_output, input, grad_input, N);
}

// ============================================================
// 融合版：in-place 前向 + 原地保存 mask 供反向使用（可选）
// 这里提供一个 masked 版本：将 input > 0 的位掩码写入 mask 数组，
// 反向时直接用 mask 查表，避免重复读 input（减少一次显存读取）
// ============================================================
__global__ void relu_forward_save_mask_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    bool* __restrict__ mask,   // 每个元素一个 bool，标记 x > 0
    const int N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float x = input[idx];
        bool positive = (x > 0.0f);
        mask[idx] = positive;
        output[idx] = positive ? x : 0.0f;
    }
}

// 使用 mask 的反向 kernel（减少一次 input 的显存读取）
__global__ void relu_backward_masked_kernel(
    const float* __restrict__ grad_output,
    const bool* __restrict__ mask,
    float* __restrict__ grad_input,
    const int N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        grad_input[idx] = mask[idx] ? grad_output[idx] : 0.0f;
    }
}
