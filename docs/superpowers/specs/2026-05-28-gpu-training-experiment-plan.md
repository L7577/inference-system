# GPU 编程与分布式训练实验计划

> 硬件环境：GTX 1050 Ti (4GB, Pascal, Compute Capability 6.1, 无 Tensor Core)
> 方案：本地 + 混合（CUDA/PyTorch 内部在本地，分布式阶段用单机多进程 Gloo 模拟 + 理论深入）

---

## 第一阶段：CUDA 编程与 GPU 基础

### 硬件认知

| 实验 | 内容 | 产出 |
|------|------|------|
| 1.1 | 用 `nvidia-smi -q` 全量导出一份 GPU 属性报告，逐字段解释 SM 数量(6)、CUDA Core(768)、显存带宽(112GB/s)、计算能力(6.1) | GPU 硬件卡片笔记 |
| 1.2 | 写 `deviceQuery.cu`，用 CUDA API (`cudaGetDeviceProperties`) 打印所有属性字段，与 `nvidia-smi` 交叉验证 | 确认开发环境可编译运行 |
| 1.3 | 画一张 1050 Ti 的存储层级图：Global Memory(4GB GDDR5) → L2(1MB) → Shared Memory(48KB/SM) → Register(65536/SM)，标注容量和延迟 | 手绘或 mermaid 图 |

环境准备：`nvcc --version`、`gcc --version`、安装 `cuda-samples`，确保能跑通 `vectorAdd` 示例。

### CUDA 编程模型

| 实验 | 内容 | 关键技能点 |
|------|------|-----------|
| 2.1 | **向量加法**：手写 `vectorAdd` kernel，处理不等分数据（N 不能整除 blockSize），对比 CPU 实现，计算加速比 | `threadIdx`, `blockIdx`, `blockDim` 索引计算；`cudaMalloc/cudaMemcpy` 流程 |
| 2.2 | **矩阵乘法（naive）**：全局内存实现 `A × B = C`，2D grid/block 映射。n=1024 计时，用 `nvprof --metrics all` 分析全局内存访问模式 | 2D 线程索引；合并访存 vs 非合并；显存带宽利用率 |
| 2.3 | **矩阵乘法（tiled）**：引入 `__shared__` 内存分块，每线程块先协作加载 tile 到共享内存再从共享内存计算。逐步调 tile size (8/16/32)，对比带宽提升 | `__syncthreads()` 屏障语义；shared memory bank conflict 识别 |
| 2.4 | **CUDA Stream 并发**：创建 2 个 stream，将 kernel 执行和数据传输 overlap。`cudaStreamCreate`, `cudaMemcpyAsync` | 异步 API；默认 stream vs 非默认 stream |

检查点：能用 `nvprof`/`ncu` 解释自己 GEMM kernel 的时间分布——多少时间在计算 vs 访存 vs 同步。

### 性能分析工具链

| 实验 | 内容 |
|------|------|
| 3.1 | `ncu --set full` 分析 tiled GEMM，解释 stall 原因（Long Scoreboard / Short Scoreboard / Not Predicated Off 等） |
| 3.2 | 用 `nsys profile` 生成 timeline，可视化 kernel/CUDA API/stream overlap |
| 3.3 | 用 `perf record` + FlameGraph 看 CPU 侧调用栈，确认 `cudaLaunchKernel` 耗时 |

### 阶段交付物

用 C++ 写一个 **GEMM 微基准**，支持：
- 多种实现（naive、tiled、调用 cuBLAS）
- 命令行指定 M/N/K
- 自动验证结果正确性（与 CPU 对比，允许浮点误差 1e-4）
- 输出耗时和 TFLOPS

---

## 第二阶段：PyTorch 内部原理

### Tensor 系统与 Dispatch

| 实验 | 内容 | 产出 |
|------|------|------|
| 1.1 | 写一个 Python 脚本，对 `tensor.to("cuda")`、切片、`reshape`、`contiguous()` 前后的 `storage().data_ptr()`、`stride()`、`shape`、`is_contiguous()` 做全量对比，画 stroage/stride/shape 三者关系的示意表格 | 理解 Tensor 是 View 层 + Storage 层的组合 |
| 1.2 | 阅读 `c10/core/TensorImpl.h` 关键字段（sizes, strides, storage_offset, numel），画出 Python Tensor → C++ TensorImpl → StorageImpl → DataPtr 的层级图 | 源码笔记 |
| 1.3 | 写一个简单的 C++ 函数（不用 CUDA），用 `torch::Tensor` API 做 element-wise add，编译链接 `libtorch`。对比用 `std::vector` 手写循环的性能 | 理解 dispatch 的 overhead |

### Autograd 引擎

| 实验 | 内容 | 关键技能点 |
|------|------|-----------|
| 2.1 | 写一个自定义 `torch.autograd.Function`：`MyLinear = MyMatmul() + MyBias()`，在 `forward` 里 `ctx.save_for_backward`，在 `backward` 里手算梯度。用 `torch.autograd.gradcheck` 验证梯度正确性 | autograd Function 生命周期；CTX 保存中间值 |
| 2.2 | 对 2.1 的模型挂上 `register_hook`，在前向和反向每个步骤打印 tensor shape 和 grad，可视化 DAG 结构 | 计算图的拓扑顺序 |
| 2.3 | 写一个 10 层 MLP，开 `torch.autograd.set_detect_anomaly(True)`，手动在某一层注入 NaN，观察 autograd 引擎如何定位错误 | 生产调试必备 |

### PyTorch C++ Extension

| 实验 | 内容 |
|------|------|
| 3.1 | 用 `torch.utils.cpp_extension.load_inline` 写一个简单的 CUDA kernel（element-wise relu），PyTorch 调用 → TORCH_CHECK → AT_DISPATCH_FLOATING_TYPES 流程走通 |
| 3.2 | 用 `setuptools` + `CUDAExtension` 构建正式的扩展模块，带 `setup.py`，产出 `.so` 文件 |
| 3.3 | 把第一阶段的 tiled GEMM 封装进去：Python 侧 `tiled_gemm(A, B)` → C++ 侧 dispatch → CUDA kernel → 返回 Tensor。用 `torch.testing.assert_close` 和 `torch.matmul` 对比正确性 |
| 3.4 | 在 1024×1024 矩阵上对比 `torch.matmul`(调用 cuBLAS) 和自己的 tiled GEMM，分析差距来源（没有 Tensor Core、无自动调优、Pascal SM 架构限制） |

### torch.compile 与 TorchInductor

| 实验 | 内容 |
|------|------|
| 4.1 | 写一个包含 `conv → relu → add` 的小模型。分别用 eager 和 `torch.compile` 执行，设置 `TORCH_LOGS="output_code"` 查看 Inductor 生成的 CUDA kernel 代码。逐段解释生成的 Triton kernel 做了什么 |
| 4.2 | 用 `torch.profiler.profile` 分析 eager vs compiled 的 kernel 序列差异：融合前几个 kernel？融合后少了几个？显存读写量对比 |
| 4.3 | 手动实现 `torch.compile` 的一个简化版：对一个带控制流(`if x.sum() > 0`)的函数，尝试用 `torch.jit.script` 捕获图，理解静态图 vs 动态图的折衷 |

### 阶段交付物

用 `torch.profiler` + TensorBoard 完成一份 **ResNet-18 前向推理分析报告**：
- 执行时间线（tracing），标注每个阶段
- 按算子(aten::conv2d, aten::batch_norm, aten::relu_)排序的耗时 Top 10
- 显存分配/释放时间线
- 用 `torch.compile` 重新跑，对比 kernel 数量、总耗时
- 写一个总结：为什么 conv+bn+relu 融合能减少耗时？（读-计算-写 vs 读-计算-写-再读-再计算-再写）

---

## 第三阶段：分布式训练系统

> 约束提醒：单卡 1050 Ti，本阶段全部用 `torch.distributed` 单机多进程模拟（一个进程 = 一张虚拟 GPU），CPU Gloo 通信代替 NCCL。核心目标是把通信原语的语义、数据流、代码逻辑完全搞透。

### 通信原语

| 实验 | 内容 | 关键点 |
|------|------|--------|
| 1.1 | **环境搭建**：用 `torch.distributed.run` 或 `torchrun` 在本地启动 4 个进程（`--nproc_per_node=4`），走通 `init_process_group("gloo")`，每个进程分配不同的 tensor，验证 `get_rank()` / `get_world_size()` | Gloo backend 替代 NCCL（用 CPU 通信即可验证语义） |
| 1.2 | **Broadcast**：rank 0 持有一个权重 tensor，`dist.broadcast(tensor, src=0)` 分发给所有 rank。各 rank 打印接收后内容，验证一致性 | 1→N 模式；初始化模型参数时用 |
| 1.3 | **All-Reduce**：每个 rank 持有一个随机梯度 tensor，`dist.all_reduce(tensor, op=ReduceOp.SUM)` 之后求平均（手动除 world_size）。对比每个 rank 的结果是否相同 | 求和→广播；梯度的分布式同步。画图：4 个 rank 各持有不同值 → ring all-reduce 两步（scatter-reduce + all-gather） |
| 1.4 | **All-Gather**：每个 rank 持有一个不重叠的 tensor 切片，`dist.all_gather` 后每个 rank 全量拼出完整 tensor。用 `torch.chunk` 预切分验证 | 序列并行中将切分的激活拼回全量 |
| 1.5 | **Reduce-Scatter**：各 rank 先做 reduce（求和），然后结果切分散到各 rank。用代码验证：`dist.reduce_scatter(output, input_list, op=ReduceOp.SUM)` 后，各 rank 的 output 是"完整和"的一段 | ZeRO-2/3 切分梯度/优化器状态的通信模式 |
| 1.6 | **All-to-All**：模拟 MoE 的门控路由——4 个 rank 各持有 4 个 token，按门控索引做 all-to-all 交换 | MoE expert 分布的核心 |

产出：**5 种通信原语速查表**——每个原语的输入 shape、输出 shape、通信量公式、典型 AI 场景。

### DDP 源码级理解

| 实验 | 内容 |
|------|------|
| 2.1 | 用 4 个进程跑一个简单的线性回归模型（`nn.Linear(10, 1)`），分别做 **单进程基准训练** 和 **DDP 训练**。记录损失下降曲线，验证两个曲线基本一致（DDP 等价性验证） |
| 2.2 | 在 DDP wrapper 的 `register_comm_hook` 中插入自定义 hook，打印每次通信的 tensor shape 和通信操作。画一张图：`forward → loss → backward(触发梯度计算) → autograd hook(触发 all-reduce) → optimizer.step` |
| 2.3 | 阅读 `torch/distributed/distributed_c10d.py` 的 `_DDPSink` 和 `_allreduce_fut` 实现。写一段文字描述：DDP 为什么要用 bucket 来分组梯度通信（`bucket_cap_mb` 参数的作用），以及 `find_unused_parameters` 为何会影响性能 |
| 2.4 | **梯度压缩实验**：实现一个最简单的压缩 hook——将梯度 float32 转为 float16 再 all-reduce，收到后再转回 float32。对比精度损失（用 `torch.allclose`）和理论上节省的通信量 |

### 并行策略理论与模拟

| 实验 | 内容 |
|------|------|
| 3.1 | **数据并行(DP)**：已通过 DDP 实验理解。写一个对比表格：DP/TP/PP 分别在什么算力规模下是瓶颈（DP：显存放不下模型时崩溃；TP：通信量大，跨节点带宽决定上限；PP：有 bubble time） |
| 3.2 | **张量并行(Toy)**：用 2 个进程，把 `nn.Linear(8, 8)` 的权重矩阵按列切分——rank0 持有 W[:, :4]，rank1 持有 W[:, 4:]。input 是完整 (1,8)，各 rank 做本地乘法得到 (1,4) 的部分输出，拼起来得到完整 (1,8)。手写切分和拼接逻辑，不依赖任何框架 |
| 3.3 | **流水线并行(Toy)**：用 `torch.distributed.P2POp`（send/recv）在 3 个进程间搭建一个 3 层 MLP，手动插入 `.backward()` 让梯度反向流动，观察每个 rank 的空闲时间(bubble)，计算 bubble 占比 |
| 3.4 | 根据 3.1-3.3 的实验，写一篇 500 字的总结：**"在 64 卡集群训练一个 70B 模型，为什么通常用 TP=2, PP=4, DP=8 而不是纯 DP"**——通信量、显存、吞吐三个维度论证 |

### NCCL 拓扑与通信代价估算

| 实验 | 内容 |
|------|------|
| 4.1 | 阅读 NVIDIA 官方 `nccl-tests` README。画出 Ring vs Tree 算法的差异：All-Reduce 用 Ring 做 reduce-scatter + all-gather 各需 N-1 步，每步传 size/N 数据量；总延迟 ∝ (N-1) × (size/N) / BW |
| 4.2 | 写 Python 代码计算：给定模型参数量(G)、GPU 数量(N)、节点内带宽(NVLink, 300GB/s)、节点间带宽(IB, 100GB/s)，估算一次 All-Reduce 的耗时。用这个算 a) 纯节点内 8 卡 b) 跨 4 节点各 2 卡 两种情况下的通信时间 |
| 4.3 | 阅读 NCCL 环境变量文档（`NCCL_DEBUG=INFO`, `NCCL_ALGO`, `NCCL_TOPO_FILE`）。理解为什么 NCCL 在启动时要做拓扑检测，以及 PXN(PCIe NVLink eXchange) 如何利用 NVSwitch 避免 CPU 中转 |

### 阶段交付物

**分布式训练模拟全景报告**：
1. 通信原语速查表
2. DDP 梯度同步流程图 + bucket 机制说明
3. 三种并行策略的适用场景对比表（通信量/显存/吞吐）
4. NCCL All-Reduce 代价模型 + 场景推算
5. 关键面试问答：5 道自问自答题，覆盖"DDP 和 FSDP 区别""通信原语怎么选的""Ring All-Reduce 延迟公式推导"

---

## 第四阶段：FSDP + 综合项目

### ZeRO 论文精读与手动模拟

| 实验 | 内容 | 产出 |
|------|------|------|
| 1.1 | 读 ZeRO 论文 Section 1-3，手写一份**显存会计表**：假设一个 7.5B 参数模型（FP16 参数 15GB + FP32 优化器状态 90GB + 梯度 15GB = 120GB），算 ZeRO-1/2/3 分别在 8/64/256 卡下的每卡显存 | 表格 + 公式推导 |
| 1.2 | **手动模拟 ZeRO-3 shard**：取一个 4 层 MLP（每层 `Linear(256,256)`），用 Python 原生切分参数：`list(model.parameters())` → 按 rank 均分成 4 份(假设 world_size=4)。每个 rank 只"持有"自己的参数分片，用 `torch.zeros_like` 占位其他 rank 的分片 | 理解 parameter sharding 就是 `dist.scatter` |
| 1.3 | **手动模拟 all-gather 重建**：forward 前，rank 0 用 `dist.all_gather` 把自己缺失的参数块从其他 rank"拉"回来，拼成完整模型 → 计算前向 → 立即释放非本地参数 → backward 时再次 all-gather → 计算梯度 → reduce-scatter 把梯度归约并切分回去 → 各 rank 用本地优化器更新本地参数分片。每个步骤前后用 `memory_allocated()` 打点，验证"释放"确实发生 | FSDP 核心循环 |

产出：一张手绘的 **FSDP 一轮训练参数生命周期图**：sharded state → all-gather → full param → compute forward → discard → all-gather → full param → compute backward → reduce-scatter gradients → optimizer step。标出每个阶段的显存占用。

### FSDP API 实操

| 实验 | 内容 | 关键点 |
|------|------|--------|
| 2.1 | 用 `FullyShardedDataParallel` 包装一个 3 层 Transformer（`d_model=256, nhead=4`），在 CPU 上用 Gloo backend + 2 进程跑通一轮 forward+backward。`summary()` 打印参数分布 | `auto_wrap_policy`, `sharding_strategy`, `cpu_offload` 等参数含义 |
| 2.2 | **对比实验**：同一个模型，分别用 a) 裸奔（单进程）b) DDP（2 进程）c) FSDP（2 进程, SHARD_GRAD_OP）d) FSDP（2 进程, FULL_SHARD）。打印每轮迭代的 `max_memory_allocated()`，验证 ZeRO 各阶段的显存节省比例 | 用显存数据证明 ZeRO-2 vs ZeRO-3 的区别 |
| 2.3 | 在 FSDP wrapper 的 `_reshard` 前后插入 hook，打印每次 reshard 的时机和耗时。写一个时间线分析：forward 耗时 vs all-gather 通信耗时 vs backward 耗时 vs reduce-scatter 耗时 | FSDP 通信开销来源 |
| 2.4 | 阅读 `torch/distributed/fsdp/_runtime_utils.py` 中 `_pre_forward` 和 `_post_forward` 的关键逻辑。用断点或 `print` 验证调用顺序：`_pre_forward` (all-gather params) → forward → `_post_forward` (reshard params) 的递归嵌套 | FSDP 源码结构认知 |

### FSDP 进阶主题

| 实验 | 内容 |
|------|------|
| 3.1 | **混合精度 + FSDP**：在 FSDP 上叠加 `torch.cuda.amp`（用 `ShardedGradScaler`），理解参数有 FP32（优化器）和 FP16（计算）两份拷贝时，FSDP 怎么管理 shard/all-gather。在 1050 Ti 上跑一个小模型，验证 amp+FSDP 可以进一步节省显存 |
| 3.2 | **activation checkpointing 叠加**：在 FSDP 模型上用 `torch.utils.checkpoint.checkpoint` 包装每个 Transformer block。跑正向+反向，记录显存峰值。写一段分析：FSDP + activation checkpointing 联合使用时的显存模型（参数 shard 占 X GB，重计算的激活占 Y GB） |
| 3.3 | **FSDP vs DeepSpeed ZeRO-3 对比**：不要求跑 DeepSpeed，但阅读两者配置的主要差异。写对比表：`fsdp_auto_wrap_policy` vs `zero3_config`, `SHARD_GRAD_OP` vs ZeRO-2 stage, activation offloading 支持差异。理解为什么 HuggingFace Trainer 同时支持两者 |
| 3.4 | 读 `torch/distributed/fsdp/_flat_param.py` 中 `FlatParameter` 的实现逻辑。理解为什么要 flatten 参数（减少 all-gather 次数、对齐通信粒度），以及 flatten 对 `named_parameters()` 的影响 |

### 综合大项目

**目标：从零部署一条 LoRA 微调 + 在线推理服务的完整链路。**

```
整个链路 = 模型导出 → LoRA微调(FSDP模拟) → 推理服务(vLLM风格分析)
```

#### 上半场 —— 模型准备与微调

下载 TinyLlama（1.1B）或 GPT-2（124M），在 1050 Ti 上跑通：
1. 加载预训练权重，挂 LoRA adapter（`lora_r=8, lora_alpha=16`），只训练 adapter 参数
2. 用 FSDP（2 进程，CPU Gloo 模拟）+ `auto_wrap_policy` 包装 LoRA 模型，验证 adapter 参数被 shard，预训练权重 frozen 不受影响
3. 在一小份文本数据（100 条 openassistant 或自定义数据）上训练 50 步，记录 loss 曲线
4. 保存 FSDP checkpoint：理解 `FULL_STATE_DICT` vs `SHARDED_STATE_DICT` 的区别，两种都保存一份并对比文件大小

#### 下半场 —— 推理服务分析

（1050 Ti 无法运行 vLLM，因此目标是对 vLLM 做源码级分析）

1. 读 `vllm/vllm/core/scheduler.py` 的 `Scheduler._schedule()` 函数，画连续批处理的流程图：请求到达 → 插入空闲 slot → 分配 KV cache block → 预填充 → 解码 → 释放 KV cache
2. 读 `vllm/vllm/model_executor/layers/attention.py`，理解 PagedAttention 的 block table 寻址机制：block_id → 物理 KV cache 偏移 → 注意力计算
3. 把自己的 tiled GEMM kernel 和 vLLM 选用的 attention kernel 做对照：差距在哪（对齐、Tile 大小、warp 占用率）
4. 写一份 **"如果我有 8 张 A100，我会怎么部署 TinyLlama"** 的架构设计：TP 怎么切 → 要不要 PP → FSDP 给 LoRA 微调用 → vLLM 给推理用 → Nginx 做前置负载均衡 → Prometheus+DCGM 做 GPU 监控

### 全链路复盘

| 任务 | 内容 |
|------|------|
| 终1 | 写完整学习笔记的 README：四个阶段、每个实验的代码仓库结构、关键命令速查 |
| 终2 | 准备 10 道面试自测题，覆盖 CUDA/PyTorch/分布式/FSDP，每道题写不超过 200 字的答案。示例："DDP backward 里 all-reduce 是怎么触发的？""ZeRO-3 的 parameter offload 为什么不做 all-gather 而用 broadcast？""1050 Ti 的 SM 数量是 6，为什么 block 数设为 12 比 6 好？" |
| 终3 | 用 `torch.profiler` 对 LoRA 训练的 FSDP 版本做完整分析，导出一张 TensorBoard timeline 截图，标注 shard/all-gather/resbard 的时间段 |

---

## 实验总览

| 阶段 | 核心实验数 | 交付物 |
|------|-----------|--------|
| CUDA | 10 | GEMM 微基准 + profile 报告 |
| PyTorch 内部 | 10 | ResNet-18 分析报告 + cpp extension |
| 分布式训练 | 14 | 分布式训练全景报告 + 通信原语速查表 |
| FSDP + 综合 | 12 | LoRA 微调全链路 + 面试自测题库 |
| **合计** | **46** | 5 份文档 + 若干代码库 |
