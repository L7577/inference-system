// swish_cuda.cu
#include <cuda_runtime.h>

// 前向 kernel：每个线程处理一个元素
__global__ void swish_forward_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    const float beta,
    const int N) 
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float x = input[idx];
        float sig = 1.0f / (1.0f + expf(-beta * x));
        output[idx] = x * sig;
    }
}

// 调用接口
void swish_forward_cuda(
    const float* input,
    float* output,
    float beta,
    int N,
    cudaStream_t stream) 
{
    const int threads = 256;
    const int blocks = (N + threads - 1) / threads;
    swish_forward_kernel<<<blocks, threads, 0, stream>>>(input, output, beta, N);
}

__global__ void swish_backward_kernel(
    const float* __restrict__ grad_output,
    const float* __restrict__ input,   // 前向的输入
    float* __restrict__ grad_input,
    const float beta,
    const int N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float x = input[idx];
        float sig = 1.0f / (1.0f + expf(-beta * x));
        float grad = grad_output[idx];
        // Swish 导数: sig + beta * x * sig * (1 - sig)
        grad_input[idx] = grad * (sig + beta * x * sig * (1.0f - sig));
    }
}