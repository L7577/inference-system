import torch
import time
from torch.utils.cpp_extension import load_inline

# ================================
# 1. CUDA 源代码（融合前向+反向）
# ================================
cuda_src = """
#include <cuda_runtime.h>

__global__ void swish_forward_kernel(const float* x, float* y, float beta, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float val = x[idx];
        float sig = 1.0f / (1.0f + expf(-beta * val));
        y[idx] = val * sig;
    }
}

__global__ void swish_backward_kernel(const float* grad_y, const float* x, float* grad_x, float beta, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float val = x[idx];
        float sig = 1.0f / (1.0f + expf(-beta * val));
        float grad = grad_y[idx];
        grad_x[idx] = grad * (sig + beta * val * sig * (1.0f - sig));
    }
}

// 包装函数，供 Python 调用
torch::Tensor swish_forward_cuda(torch::Tensor x, float beta) {
    auto y = torch::empty_like(x);
    int N = x.numel();
    const int threads = 256;
    const int blocks = (N + threads - 1) / threads;
    swish_forward_kernel<<<blocks, threads>>>(
        x.data_ptr<float>(), y.data_ptr<float>(), beta, N);
    return y;
}

torch::Tensor swish_backward_cuda(torch::Tensor grad_y, torch::Tensor x, float beta) {
    auto grad_x = torch::empty_like(x);
    int N = x.numel();
    const int threads = 256;
    const int blocks = (N + threads - 1) / threads;
    swish_backward_kernel<<<blocks, threads>>>(
        grad_y.data_ptr<float>(), x.data_ptr<float>(), grad_x.data_ptr<float>(), beta, N);
    return grad_x;
}
"""

cpp_src = """
torch::Tensor swish_forward_cuda(torch::Tensor x, float beta);
torch::Tensor swish_backward_cuda(torch::Tensor grad_y, torch::Tensor x, float beta);
"""

# 编译并加载为 Python 模块
module = load_inline(
    name='fused_swish',
    cpp_sources=cpp_src,
    cuda_sources=cuda_src,
    functions=['swish_forward_cuda', 'swish_backward_cuda'],
    verbose=False
)

# ================================
# 2. 封装为 PyTorch 自定义 Function
# ================================
class SwishFused(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, beta):
        ctx.save_for_backward(x)
        ctx.beta = beta
        return module.swish_forward_cuda(x, beta)

    @staticmethod
    def backward(ctx, grad_y):
        x, = ctx.saved_tensors
        beta = ctx.beta
        grad_x = module.swish_backward_cuda(grad_y, x, beta)
        return grad_x, None

def swish_fused(x, beta=1.0):
    return SwishFused.apply(x, beta)

# PyTorch 原生非融合实现（用于对比）
def swish_pytorch(x, beta):
    return x * torch.sigmoid(beta * x)

# ================================
# 3. 正确性验证
# ================================
print("=== 正确性验证 ===")
x_test = torch.randn(5, 5, device='cuda', requires_grad=True)
beta = 0.5
y_fused = swish_fused(x_test, beta)
loss_fused = y_fused.sum()
loss_fused.backward()
grad_fused = x_test.grad.clone()

x_test2 = torch.randn(5, 5, device='cuda', requires_grad=True)
y_pyt = swish_pytorch(x_test2, beta)
loss_pyt = y_pyt.sum()
loss_pyt.backward()
grad_pyt = x_test2.grad.clone()

print("输出最大误差:", (y_fused - swish_pytorch(x_test, beta)).abs().max().item())
print("梯度最大误差:", (grad_fused - grad_pyt).abs().max().item())

# 梯度检查（更严格）
print("autograd 梯度检查:", torch.autograd.gradcheck(
    lambda x: swish_fused(x, beta), x_test.detach().requires_grad_(), eps=1e-3, atol=1e-3))

# ================================
# 4. 性能对比：单前向 + 前向反向联合
# ================================
N = 2**20  # 1M 元素，约 4 MB
x = torch.randn(N, device='cuda', dtype=torch.float32)
beta = 0.8
warmup = 20
repeat = 100

# 4.1 前向计时
# 原生版本
for _ in range(warmup): _ = swish_pytorch(x, beta)
torch.cuda.synchronize()
t0 = time.time()
for _ in range(repeat):
    y = swish_pytorch(x, beta)
torch.cuda.synchronize()
t_pyt_fwd = (time.time() - t0) / repeat

# 融合版本
for _ in range(warmup): _ = swish_fused(x, beta)
torch.cuda.synchronize()
t0 = time.time()
for _ in range(repeat):
    y = swish_fused(x, beta)
torch.cuda.synchronize()
t_fused_fwd = (time.time() - t0) / repeat

# 4.2 前向+反向计时
x.requires_grad = True
grad_y = torch.randn(N, device='cuda', dtype=torch.float32)

# 原生 (需重新构建计算图)
for _ in range(warmup):
    y_pyt = swish_pytorch(x, beta)
    y_pyt.backward(grad_y, retain_graph=False)
torch.cuda.synchronize()
t0 = time.time()
for _ in range(repeat):
    y_pyt = swish_pytorch(x, beta)
    y_pyt.backward(grad_y, retain_graph=False)
torch.cuda.synchronize()
t_pyt_full = (time.time() - t0) / repeat

# 融合
for _ in range(warmup):
    y_fused = swish_fused(x, beta)
    y_fused.backward(grad_y, retain_graph=False)
torch.cuda.synchronize()
t0 = time.time()
for _ in range(repeat):
    y_fused = swish_fused(x, beta)
    y_fused.backward(grad_y, retain_graph=False)
torch.cuda.synchronize()
t_fused_full = (time.time() - t0) / repeat

# 计算带宽 (读写字节数)
bytes_per_element = 4  # float32
# 前向：读 x，写 y；2 * N * 4 bytes
bw_fwd_pyt = (2 * N * bytes_per_element) / t_pyt_fwd / 1e9
bw_fwd_fused = (2 * N * bytes_per_element) / t_fused_fwd / 1e9
# 前向+反向：读 x, grad_y, 写 y, grad_x；4 * N * 4 bytes
bw_full_pyt = (4 * N * bytes_per_element) / t_pyt_full / 1e9
bw_full_fused = (4 * N * bytes_per_element) / t_fused_full / 1e9

print("\n=== 性能对比 (元素数: {}, 重复{}次) ===".format(N, repeat))
print(f"{'指标':<25}{'PyTorch原生':<15}{'融合Kernel':<15}{'加速比'}")
print("-" * 60)
print(f"{'前向时间 (ms)':<25}{t_pyt_fwd*1000:<15.4f}{t_fused_fwd*1000:<15.4f}{t_pyt_fwd/t_fused_fwd:.2f}x")
print(f"{'前向带宽 (GB/s)':<25}{bw_fwd_pyt:<15.2f}{bw_fwd_fused:<15.2f}")
print(f"{'前向+反向时间 (ms)':<25}{t_pyt_full*1000:<15.4f}{t_fused_full*1000:<15.4f}{t_pyt_full/t_fused_full:.2f}x")
print(f"{'前向+反向带宽 (GB/s)':<25}{bw_full_pyt:<15.2f}{bw_full_fused:<15.2f}")