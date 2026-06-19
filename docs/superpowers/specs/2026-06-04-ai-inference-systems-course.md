# 《AI 推理系统实验》实验手册

面向：具备基础技能的工程师（后端/SRE/DevOps）

---

## 一、概述

从 PyTorch 模型到 K8s 生产部署，五个模块串一条完整链路。

| 不确定性   | 问题                                      | Module             |
| ---------- | ----------------------------------------- | ------------------ |
| 计算的     | 一次 forward 瓶颈在哪？计算还是显存带宽？ | 1: ONNX + TensorRT |
| 请求的     | 请求随机到达，逐个处理还是凑 batch？      | 2: Triton 推理服务 |
| 输出长度的 | LLM token 数不同，显存怎么分、怎么调度？  | 3: vLLM            |
| 服务生命的 | Pod 崩了、流量涨了、节点挂了，怎么自愈？  | 4: K8s 部署        |
| 以上叠加   | 四种同时存在                              | 5: 综合项目        |

### 应该已经会的

| 知识领域 | 具体要求                                                                       | 自检                                               |
| -------- | ------------------------------------------------------------------------------ | -------------------------------------------------- |
| Python   | PyTorch 搭模型、训练、推理                                                     | 写 ResNet-18 forward，输出每层 shape               |
| Linux    | 命令行、环境变量、Shell 脚本                                                   | `find` + `xargs` 批量操作                      |
| Docker   | Dockerfile、docker run、docker-compose                                         | 写 Dockerfile 打包 Flask 应用                      |
| K8s      | Pod/Service/Deployment/ConfigMap 基本概念，`kubectl apply/get/describe/logs` | 创建一个 Deployment 并暴露 Service                 |
| 网络基础 | HTTP/REST、gRPC 概念、端口映射                                                 | 解释 `localhost:8000/v2/health/ready` 各组成部分 |
| GPU 基础 | `nvidia-smi`、CUDA 概念、显存 vs 计算                                        | 用 `nvidia-smi` 查显存占用和 GPU 利用率          |

### 环境

- NVIDIA GPU (≥4GB 显存)，驱动 ≥525，CUDA ≥12.1
- Docker + nvidia-container-runtime
- Kind 或 minikube（Module 4 需要）
- 约 30GB 磁盘空间（Docker 镜像 + 模型权重）

### 参考

- 生态全景（硬件/芯片/引擎/服务框架对比）：[`ecosystem-reference.md`](./ecosystem-reference.md)

---

## 二、总体架构

```
                                ┌──────────────────────────────────┐
                                │        Module 5: 综合项目          │
                                │   LoRA 合并 + 推理网关 + K8s 部署  │
                                └──────────┬───────────────────────┤
                                           │ 依赖前 4 个模块全部产出  │
                                ┌──────────┴───────────────────────┘
                    ┌───────────┴───────────┐
                    │                       │
        ┌───────────▼──────────┐  ┌─────────▼────────────┐
        │  Module 3: LLM 推理   │  │  Module 4: K8s 部署    │
        │  vLLM / PagedAttention│  │  GPU 调度 / HPA / Helm │
        └───────────┬──────────┘  └─────────┬────────────┘
                    │                       │
        ┌───────────▼──────────┐  ┌─────────▼────────────┐
        │  Module 2: 模型服务   │  │  依赖 Module 2 的模型  │
        │  Triton / 动态批处理  │  │  依赖 Module 1 的引擎  │
        └───────────┬──────────┘  └──────────────────────┘
                    │
        ┌───────────▼──────────┐
        │  Module 1: 模型导出   │
        │  ONNX / TensorRT      │
        └──────────────────────┘
```

**依赖关系**：Module 1 → Module 2 → (Module 3 ∥ Module 4) → Module 5。Module 3 和 Module 4 可并行或交换顺序。

---

## 三、Module 1：模型导出与推理优化（ONNX + TensorRT）

> **参考用时**：约 14 小时
>
> **核心问题**：一个 PyTorch 模型经历了怎样的变换才能在 GPU 上高效执行？每一步损失了什么，又获得了什么？

### 3.1 本模块解决的问题

完成本模块后，应能：

1. 解释计算图 IR 的变换链路：PyTorch 动态图 → TorchScript 静态化 → ONNX 图表示 → TensorRT Engine
2. 独立完成 PyTorch → ONNX → TensorRT 的导出与验证
3. 用 `nsys` / `ncu` / `polygraphy` 分析推理性能瓶颈
4. 解释层融合的加速原理（kernel launch 次数减少 + GPU 显存读写量降低）
5. 对比 FP32 / FP16 / INT8 三种精度的量化原理和精度保证方法

### 3.2 理论背景

#### 3.2.1 计算图与中间表示（IR）

深度学习编译器将高层框架算子映射为底层硬件指令的过程中，中间表示（Intermediate Representation）起到抽象和优化的关键作用。

- **PyTorch 动态图 vs 静态图**：动态图（define-by-run）的优势是灵活（Python 控制流可直接用于模型逻辑），代价是无法做整图优化。静态图（define-and-run）的优劣反之。
- **ONNX 的本质**：是一个基于 protobuf 的图描述协议。它不执行任何计算，只描述"有哪些算子、数据如何流动"。理解 ModelProto → GraphProto → NodeProto 的三级结构。
- **ONNX opset 版本机制**：opset 版本定义了支持的算子集合和语义，高版本可能引入新算子或修改旧算子行为。本实验使用 `opset_version=17`。

#### 3.2.2 TensorRT 优化原理

TensorRT 是一个针对 NVIDIA GPU 的 JIT 编译器，核心是"图优化 + kernel 自动调优 + 精度降低"的组合，而非单纯的推理加速库。

**图优化（Graph Optimization）**

- **层融合（Layer Fusion）**：将 Conv + Bias + ReLU 合并为一个 kernel（CBR fusion）。加速来自两个层面——减少 kernel launch 次数（每次 ~5-10μs），以及中间结果不写回 GPU 显存（保留在 register/shared memory）。对于带宽受限的推理场景，减少 GPU 显存访问是主要的性能来源。
- **消除冗余操作**：去除 concat 前的 transpose、消除连续的 reshape
- **常量折叠**：编译期计算可确定的值

**Kernel 自动调优（Auto-Tuning）**

- 对每个融合后的算子层，从 kernel 候选池中选择针对当前 GPU 架构最优的实现
- 与 TVM 的 AutoTVM/Ansor 不同：TensorRT 使用预调优的 kernel 数据库，而非运行时搜索
- 不同 GPU 架构维护独立的候选池：Pascal (CC 6.x, 无 Tensor Core)、Turing (CC 7.5, 初代 Tensor Core)、Ampere (CC 8.0)、Hopper (CC 9.0, FP8 支持)

**精度降低（Precision Calibration）**

- FP32 → FP16：直接截断，对大部分推理场景精度损失可忽略（<0.1%）
- FP32 → INT8：需要校准（Calibration）——用代表性数据集跑 FP32 推理，统计每层激活值的分布范围，确定量化 scale
- INT8 校准算法：Entropy Calibration（最小化 KL 散度）vs MinMax Calibration vs Percentile Calibration

#### 3.2.3 精度量化的数学基础

INT8 量化的核心数学框架为 $q = \text{round}(r / S + Z)$，其中 $S$ 为 scale（量化步长），$Z$ 为零点（zero point）。量化误差主要来自 rounding error 和 clipping error——前者由连续值到离散值的舍入引入，后者由超出量化范围的异常值被截断引入。

混合精度量化（HAWQ 等）进一步放宽约束：不同层可以使用不同位宽，敏感层（如第一层和最后一层）保留较高精度，非敏感层可以激进量化。这部分属于进阶内容，具体阅读材料见下方统一阅读表。

> **🔄 生态系统对照：如果不用 TensorRT，其他厂商怎么做？**
>
> 本模块实验使用 TensorRT（NVIDIA 技术栈），但需要知道相同的"模型导出→推理优化"链路在其他平台上的等价实现：
>
> | 平台                  | PyTorch 导出的目标格式             | 推理优化引擎                     | 与 TensorRT 的差异                                                                    |
> | --------------------- | ---------------------------------- | -------------------------------- | ------------------------------------------------------------------------------------- |
> | **Intel**       | ONNX                               | OpenVINO™                       | 支持 Intel CPU/GPU/NPU，INT8 量化流程类似但使用 Pot (Post-training Optimization Tool) |
> | **AMD**         | ONNX                               | MIGraphX (AMD ROCm)              | API 设计与 TensorRT 高度相似；生态成熟度较低，部分算子不支持                          |
> | **Apple**       | CoreML (.mlmodel / .mlpackage)     | CoreML (ANE 编译器)              | 不经过 ONNX；`coremltools` 直接从 PyTorch/TF 转换；ANE 推理能效比远超 GPU           |
> | **华为 Ascend** | ONNX                               | CANN (Ascend Computing Language) | 类似 TensorRT 的图编译 + 算子调优；Ascend 910B 性能对标 A100                          |
> | **Google TPU**  | TensorFlow SavedModel / JAX → XLA | XLA (全图编译)                   | 不走 ONNX 路线，而是在框架层面做全图 JIT 编译                                         |
> | **Qualcomm**    | ONNX / TFLite                      | QNN (Qualcomm Neural Network)    | 专注移动端，量化 (INT8/INT4) 是默认路径                                               |
> | **跨平台**      | ONNX                               | ONNX Runtime (多 EP)             | 不是"加速器"，而是调度器——调用 TensorRT/OpenVINO 等后端                             |

### 3.3 基础实验

#### 实验 1.1：ONNX 导出与图结构分析（约 2 小时）

**步骤**：

1. 加载 `torchvision.models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)`，切换到 eval 模式
2. 构造 dummy input `torch.randn(1, 3, 224, 224)`
3. 使用 `torch.onnx.export()` 导出，`opset_version=17`，对比开启/关闭 `dynamic_axes` 的区别
4. 用 `onnx.checker.check_model()` 验证格式合法性
5. 用 `onnx.helper.printable_graph()` 打印图结构，人工识别 Conv + BN + ReLU 的排列
6. 用 `polygraphy inspect model resnet50.onnx --show layers` 按算子类型统计数量
7. 用 [Netron](https://netron.app/) 可视化，截图标注关键路径

**预期输出**：

- ONNX 文件大小约 200MB
- 图中约 100+ 个节点，`Conv` 节点约 53 个，对应 ResNet-50 的 53 个卷积层
- 输出文件 `resnet50.onnx`

**检查点**：

- ResNet-50 中哪些 Conv 伴随 BN 和 ReLU？哪些没有（如 stem 的第一个 Conv）？
- `dynamic_axes` 设为 `{0: "batch"}` 后，ONNX 图中哪些维度变成了 `"batch"` (symbolic)？
- ONNX 文件中 BN 的 `eps` 和 `momentum` 作为什么属性存储？

#### 实验 1.2：ONNX 精度验证（约 1 小时）

**步骤**：

1. 使用 `onnxruntime-gpu` 加载 ONNX 模型，指定 `CUDAExecutionProvider`
2. 对同一输入，分别跑 PyTorch 推理和 ONNX Runtime 推理 100 次
3. 逐元素对比输出：使用 `np.allclose(atol=1e-5, rtol=1e-3)`
4. 如果不相等，逐步排查：单步对比中间层输出，定位差异来源

**常见问题**：

- ONNX Runtime 报 `CUDAExecutionProvider not available`：检查 `onnxruntime-gpu` 是否正确安装，CUDA 版本是否匹配
- 精度不达标：可能原因有——BN 的 `eps` 在不同框架中默认值不同；`torch.nn.MaxPool2d(ceil_mode=True)` 在 ONNX opset 对应版本中的行为差异

**预期输出**：

- `allclose` 返回 `True`
- ONNX Runtime 推理延迟与 PyTorch 接近（单次推理 ~5-8ms）

**检查点**：

- 精度校验用 `rtol=1e-3, atol=1e-5` 而非 `1e-10` 的原因？（浮点累积误差经过多层后会被放大，且 FP16/FP32 转换本身引入舍入误差）
- 导出时 `model.train()` 和 `model.eval()` 的行为差异？（BN 使用运行时统计 vs 累积统计，dropout 开启 vs 关闭）

#### 实验 1.3：TensorRT Engine 构建（约 2 小时）

**步骤**：

```bash
# 方式 A：trtexec CLI（快速验证，推荐先用）
trtexec --onnx=resnet50.onnx \
        --saveEngine=resnet50_fp32.plan \
        --verbose \
        --workspace=2048

trtexec --onnx=resnet50.onnx \
        --saveEngine=resnet50_fp16.plan \
        --fp16 \
        --verbose \
        --workspace=2048

# 验证 Engine 结构
trtexec --loadEngine=resnet50_fp32.plan --dumpProfile
```

```python
# 方式 B：Python API（生产环境编程集成）
import tensorrt as trt

logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)  # 2GB

parser = trt.OnnxParser(network, logger)
with open("resnet50.onnx", "rb") as f:
    parser.parse(f.read())

# FP16
config.set_flag(trt.BuilderFlag.FP16)

# 序列化
plan = builder.build_serialized_network(network, config)
with open("resnet50_fp16.plan", "wb") as f:
    f.write(plan)
```

- `builder` / `builder_config` / `network` / `context` 四个核心对象的职责分离
- `build_serialized_network()` 是最耗时的步骤（可达数分钟），因为它做图优化 + kernel 自动调优
- Engine 文件是**平台相关**的（特定 GPU 架构 + TensorRT 版本 + CUDA 版本），不可跨版本移植
- `EXPLICIT_BATCH` 的含义：batch 维度由用户显式管理（从 TensorRT 7 开始成为默认）

**预期输出**：

- FP32 Engine 构建时间：约 2-3 分钟
- FP16 Engine 构建时间：约 1-2 分钟（搜索的 kernel 候选更少）
- Engine 文件大小：FP32 ~200MB，FP16 ~100MB

**检查点**：

- Engine 构建（分钟级）与推理（毫秒级）的时间差异体现了编译期 vs 运行期的什么 trade-off？
- 换到另一台 GPU（即使是同型号），`.plan` 文件能否直接复用？
- INT8 需要校准集而 FP16 不需要的原因？（FP16 直接截断 mantissa 位，INT8 需要确定每层的量化 scale 以最小化信息损失）

#### 实验 1.4：性能基准测试（约 2 小时）

**步骤**：

设计 **四组对比实验**：

| 配置                   | 框架         | 精度 | 预期相对延迟                      |
| ---------------------- | ------------ | ---- | --------------------------------- |
| PyTorch (eager)        | CUDA         | FP32 | 1.0×（baseline）                 |
| ONNX Runtime (CUDA EP) | ONNX Runtime | FP32 | ~1.0×                            |
| TensorRT               | TensorRT     | FP32 | ~1.5-2.0× faster                 |
| TensorRT               | TensorRT     | FP16 | ~1.5-2.0× faster（带宽节省为主） |

对每个配置测量：

- **延迟**：P50/P90/P99（warmup 50 次后测 500 次）
- **吞吐量**：batch_size = 1 / 8 / 32 / 64 时的 images/second
- **显存占用**：`torch.cuda.max_memory_allocated()` 或 `nvidia-smi`
- **首次推理延迟**（cold start）：包含 engine 加载和 CUDA context 初始化

**实验脚本模板（基准测试的统一接口）**：

```python
# benchmark.py
import time
import numpy as np
from dataclasses import dataclass
from typing import Callable

@dataclass
class BenchResult:
    name: str
    latency_p50_ms: float
    latency_p99_ms: float
    throughput_imgs_per_sec: float
    gpu_memory_mb: float

def benchmark(infer_fn: Callable, warmup: int = 50, repeats: int = 500) -> BenchResult:
    # warmup
    for _ in range(warmup):
        infer_fn()
    torch.cuda.synchronize()
  
    # measure
    latencies = []
    for _ in range(repeats):
        start = time.perf_counter()
        infer_fn()
        torch.cuda.synchronize()
        latencies.append((time.perf_counter() - start) * 1000)
  
    latencies = np.array(latencies)
    return BenchResult(...)
```

**预期输出**（以下数据以入门级 GPU (4GB 显存，无 Tensor Core，如 GTX 1060) 实测为准，更高性能 GPU 的延迟会更低）：

| 配置         | P50 (ms) | P99 (ms) | 吞吐 (img/s, bs=8) | 显存 (MB) |
| ------------ | -------- | -------- | ------------------ | --------- |
| PyTorch FP32 | ~8       | ~12      | ~120               | ~800      |
| ONNX RT FP32 | ~7.5     | ~11      | ~130               | ~600      |
| TRT FP32     | ~5       | ~8       | ~200               | ~500      |
| TRT FP16     | ~5       | ~8       | ~250               | ~350      |

**检查点**：

- ONNX Runtime 显存比 PyTorch 少的原因？（不保存 autograd 图）
- TRT FP16 在无 Tensor Core 的 GPU（如 Pascal 架构）上，FP16 计算速度与 FP32 相同，但仍有加速效果——加速来自 FP16 的 GPU 显存读写量减半。大多数推理场景是 GPU 显存带宽受限而非计算受限，带宽节省的收益往往大于计算节省。在有 Tensor Core 的 GPU（如 Ampere 架构）上，FP16 计算本身也更快，加速比更大。
- P99 延迟远高于 P50 的原因？（GPU clock boost 波动、CUDA context 中 queue 积压）

### 3.4 相关场景

#### 场景 A：EfficientNet-B0 的导出挑战

用 EfficientNet-B0 替换 ResNet-50，重复实验 1.1-1.4。关注：

- Swish/SiLU 激活函数在低 opset 下的兼容性（需要 opset ≥ 12）
- `squeeze_and_excitation` 分支中的全局平均池化 → FC → Sigmoid → 乘法 这个模式在 ONNX 中的表示
- 对比两个模型在相同 batch size 下的 fusions 数量差异

#### 场景 B：ONNX 简化（`onnxsim`）的效果分析

用 `onnxsim` 对导出的 ONNX 模型做图简化：

```bash
pip install onnxsim
python -m onnxsim resnet50.onnx resnet50_sim.onnx
```

对比简化前后的：

- 文件大小
- 节点数量
- 推理速度（在 ONNX Runtime 上）
- 用 `polygraphy inspect model` 对比简化前后被消除的冗余节点

**核心问题**：`onnxsim` 的"常量折叠"如何识别并消除 `reshape → transpose → reshape` 这种无效模式？

#### 场景 C：用 Nsight Systems 做端到端分析

```bash
nsys profile -o resnet50_trt_profile python benchmark.py
```

打开生成的 `.qdrep` 文件，分析：

- CUDA kernel 调用的时间线分布
- CPU 和 GPU 之间的同步点（`cudaDeviceSynchronize`）分布
- Memory copy（H2D / D2H）的耗时占比

#### 场景 D：INT8 校准实验（框架级，无 Tensor Core 的 GPU 上 INT8 加速有限但代码完整、原理不变）

```python
# 实现 Entropy Calibration 的简化版本
class EntropyCalibrator(trt.IInt8EntropyCalibrator2):
    def __init__(self, data_loader, cache_file="calibration.cache"):
        trt.IInt8EntropyCalibrator2.__init__(self)
        self.data_loader = data_loader
        self.cache_file = cache_file
        self.batch = next(iter(data_loader))
  
    def get_batch_size(self):
        return self.batch.shape[0]
  
    def get_batch(self, names):
        return [self.batch.cpu().numpy().ravel()]
  
    def read_calibration_cache(self):
        if os.path.exists(self.cache_file):
            with open(self.cache_file, "rb") as f:
                return f.read()
  
    def write_calibration_cache(self, cache):
        with open(self.cache_file, "wb") as f:
            f.write(cache)
```

校准集：从 ImageNet 验证集中随机抽取 500 张，resize 到 224×224。

### 3.5 阅读材料

下表统一列出本模块所有推荐阅读材料，按阅读时机分为三类。同一篇材料可能在多个阶段有不同阅读重点。

| 材料                                                                                                                                                    | 类型 | 阅读时机 | 阅读重点                                                                                     |
| ------------------------------------------------------------------------------------------------------------------------------------------------------- | ---- | -------- | -------------------------------------------------------------------------------------------- |
| [ONNX 官方文档 - IR 规范](https://github.com/onnx/onnx/blob/main/docs/IR.md)                                                                               | 文档 | 实验前   | graph, node, tensor, value_info 的 protobuf 定义                                             |
| `onnx/onnx.proto`                                                                                                                                     | 源码 | 实验前   | `ModelProto`, `GraphProto`, `NodeProto` 三级结构                                       |
| [NVIDIA TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)                                                          | 文档 | 实验前   | "Working with TensorRT" 全章：Builder, Network, Engine, Context 生命周期                     |
| [ONNX: Open Neural Network Exchange (2017)](https://arxiv.org/abs/1712.05877)                                                                              | 论文 | 实验中   | ONNX 的设计目标和 protobuf 选型理由                                                          |
| PyTorch `torch/onnx/utils.py` → `_export()`                                                                                                        | 源码 | 实验中   | ONNX 导出入口，tracing vs scripting 的选择逻辑                                               |
| `torch/onnx/symbolic_opset*.py`                                                                                                                       | 源码 | 实验中   | PyTorch ATen operator → ONNX operator 的映射表                                              |
| [ONNX Runtime + TensorRT EP 文档](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html)                                         | 文档 | 实验中   | ORT 的 EP 机制如何桥接 ONNX 和 TensorRT                                                      |
| TensorRT `include/NvInfer.h`                                                                                                                          | 源码 | 实验中   | `IBuilder`, `INetworkDefinition`, `IBuilderConfig`, `IExecutionContext` 四个核心接口 |
| `onnxruntime/core/providers/tensorrt/tensorrt_execution_provider.cc`                                                                                  | 源码 | 实验中   | ORT 如何将 ONNX graph 的子图交付给 TensorRT                                                  |
| [TensorRT Developer Guide - Best Practices](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/#best-practices)                                 | 文档 | 实验中   | 精度校准、workspace 管理、多 context 并发                                                    |
| [TVM: An Automated End-to-End Optimizing Compiler for Deep Learning (Chen et al., OSDI 2018)](https://arxiv.org/abs/1802.04799)                            | 论文 | 实验后   | 对比 TVM 的调度搜索与 TensorRT 的 kernel 数据库，理解两种编译器范式                          |
| [Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference (Jacob et al., CVPR 2018)](https://arxiv.org/abs/1712.05877) | 论文 | 实验后   | INT8 量化数学框架：$q = \text{round}(r / S + Z)$，量化误差分析                             |
| [Deep Compression (Han et al., ICLR 2016)](https://arxiv.org/abs/1510.00149)                                                                               | 论文 | 实验后   | 剪枝 + 量化 + 霍夫曼编码的系统性 pipeline                                                    |
| [HAWQ (Dong et al., CVPR 2019)](https://arxiv.org/abs/1905.03696)                                                                                          | 论文 | 实验后   | 混合精度量化：不同层使用不同位宽                                                             |

### 3.6 自检清单

完成本模块后，应能回答以下问题：

1. **基础**：解释 `torch.onnx.export(model, x, "m.onnx")` 执行时，PyTorch 内部做了什么？tracing 如何生成计算图？
2. **基础**：TensorRT 构建 Engine 需要几分钟，但推理只需几毫秒。这段时间里 TensorRT 做了什么？
3. **进阶**：一台 Pascal 架构的 GPU（无 Tensor Core）上，FP16 为什么仍然可能比 FP32 快？加速来自哪里？在 Ampere 架构上有 Tensor Core 的 GPU 上，情况又有什么不同？
4. **进阶**：ONNX opset 17 和 opset 11 有什么区别？举例说明哪个算子在高版本中行为发生了变化？
5. **研究**：TVM 通过 AutoTVM 搜索最优 kernel 调度，TensorRT 使用预调优的 kernel 数据库。两种方法各有什么优劣？什么场景下哪种更好？

---

## 四、Module 2：模型服务框架（Triton Inference Server）

> **参考用时**：约 10 小时
>
> **核心问题**：单次推理只要 5ms，为什么一个推理服务需要 Triton 这样的框架？它解决了"一个模型处理多个请求"过程中的什么问题？

### 4.1 本模块解决的问题

1. 理解推理服务的独有挑战：动态批处理、并发调度、模型生命周期管理
2. 配置 Triton Model Repository 并部署多模型服务
3. 使用 `perf_analyzer` 压测并找到最优的 instance_group 和 dynamic_batching 参数
4. 理解 Triton Backend 机制——同一个 Server 如何同时加载 TensorRT engine 和 Python 模型
5. 模型版本切换的热加载机制

### 4.2 理论背景

#### 4.2.1 推理服务的核心问题

**直接用 Flask 封装模型存在哪些问题？**

Flask + PyTorch 的方案存在几个根本性问题：

| 问题                   | Flask 方案                    | Triton 方案                                                          |
| ---------------------- | ----------------------------- | -------------------------------------------------------------------- |
| **动态批处理**   | 需手动实现请求队列 + 合并逻辑 | 内置 dynamic_batching，配置 `max_queue_delay` 即可                 |
| **并发模型实例** | 需手动管理 Python 进程/线程   | instance_group 声明式配置，Triton 管理生命周期                       |
| **模型热加载**   | 需重启 Flask 进程             | 模型仓库检测版本目录变化，自动加载新版本，旧版本处理完当前请求后卸载 |
| **健康检查**     | 需自行实现 `/health`        | 内置 `/v2/health/ready`, `/v2/health/live` 标准接口              |
| **Metrics**      | 需手动集成 Prometheus         | 内置 Prometheus metrics（请求数、延迟分位数、GPU 利用率）            |

#### 4.2.2 动态批处理（Dynamic Batching）原理

推理服务的请求到达是随机的。与其一个一个处理（GPU 利用率低），不如等一个短时间窗口，将到达的请求合并为一个 batch，调用一次 GPU kernel。

**详细机制**：

1. Triton 维护一个请求队列
2. 当有新请求到达或队列非空时，检查是否满足以下条件之一：
   - 队列中的请求数量 ≥ 某个 `preferred_batch_size`（如 8）
   - 队列中最早的请求等待时间 ≥ `max_queue_delay_microseconds`（如 100μs）
3. 满足条件则取出请求合并为 batch，执行推理
4. 结果分别返回给各个请求

**参数分析**：

- `preferred_batch_size: [8, 16]`：优先将请求合并到 8 或 16。Triton 会动态选择最接近当前队列长度的 preferred size
- `max_queue_delay_microseconds: 100`：最长等待 100μs。低延迟场景设 50-100，高吞吐场景可设 500-1000
- `max_batch_size`：绝对上限，由模型确定的

**动态批处理对 GPU 推理的价值**：

- GPU 的并行性在 batch size 增大时才能充分利用，更接近理论吞吐
- 但 batch 增大会增加单次推理延迟——这是吞吐与延迟之间的经典 tradeoff

#### 4.2.3 Triton Backend 机制

**架构**：

```
Client Request (HTTP/gRPC)
    │
    ▼
Triton Server Core (C++)
    │
    ├── TensorRT Backend (shared library: libtriton_tensorrt.so)
    ├── ONNX Runtime Backend (libtriton_onnxruntime.so)
    ├── Python Backend (libtriton_python.so)
    └── Custom Backend (user-provided .so)
```

- 每个 Backend 实现标准的 `TRITONBACKEND_Initialize/ModelInitialize/ModelInstanceExecute/ModelFinalize` API
- Triton 通过 Backend API 统一管理所有后端的模型加载、推理、卸载
- Python Backend 在独立进程中运行（`python_be.cc` 作为桥梁），通过共享内存传递 tensor

#### 4.2.4 Instance Group 调度

**Triton 的调度结构**：

```
Model
 ├── Instance Group 1 (GPU)
 │   ├── Instance 1  ← 请求可以并发路由到任意 instance
 │   └── Instance 2
 └── Instance Group 2 (CPU)
     └── Instance 3
```

- 同一 Instance Group 内的多个 instance 可以并发执行
- GPU instance 数不建议超过 GPU 数量，但对于小模型（>50% 空闲）可以设多
- 多 instance 的核心问题：**CUDA stream 并发 vs CUDA context 隔离**。Triton 为每个 GPU instance 创建独立的 CUDA stream

**讨论**：

- Triton 的 CUDA stream 隔离与 NVIDIA MPS (Multi-Process Service) 的差异及适用场景？
- 两个 instance 反而比一个慢的情况：GPU 显存不足导致 thrashing，两个 instance 竞争同一块 GPU 显存，频繁的 page fault 和 swap 操作拖慢整体吞吐

> **🔄 生态系统对照：如果不用 Triton，其他厂商怎么部署模型服务？**
>
> Triton 的实验体验是通用的（动态批处理、并发调度、健康检查），但需要知道其他平台上的等价方案：
>
> | 服务方案                        | 厂商/社区       | 适合谁                   | 与 Triton 的关键差异                                                            |
> | ------------------------------- | --------------- | ------------------------ | ------------------------------------------------------------------------------- |
> | **TorchServe**            | AWS / Meta      | PyTorch 原生用户         | 与 PyTorch 生态紧密集成，支持 `torch.package` 打包；动态批处理能力弱于 Triton |
> | **TF Serving**            | Google          | TensorFlow 存量模型      | 为 TF SavedModel 设计，通过 `tf2onnx` 也能加载 ONNX 但非原生                  |
> | **OpenVINO Model Server** | Intel           | Intel 硬件用户           | API 与 Triton 高度兼容（也支持 KServe gRPC 协议）；后端固定为 OpenVINO          |
> | **Seldon Core**           | Seldon (开源)   | 复杂推理图（多模型 DAG） | K8s 原生；最大特点是 Inference Graph——将多个模型编排为 DAG                    |
> | **BentoML**               | BentoML (开源)  | 需要统一打包格式的团队   | 不是"服务器"而是"打包+部署框架"，可与 Triton/TorchServe 集成                    |
> | **Kserve**                | Kubeflow (CNCF) | K8s 标准化推理平台       | 在 Triton/TorchServe 之上做了一层 K8s 抽象（InferenceService CRD）              |
>
> **讨论**：如果一家公司同时有 TensorFlow 训练的老模型和 PyTorch 训练的新模型，选哪个服务框架最合理？如果所有硬件都是 Intel Xeon + Intel Arc GPU，又该怎么办？

### 4.3 基础实验

#### 实验 2.1：Triton 启动与模型部署（约 1.5 小时）

**步骤**：

1. 将 Module 1 产出的 `resnet50_fp16.plan` 放入 Model Repository：

```
model_repository/
└── resnet50_tensorrt/
    ├── 1/
    │   └── model.plan
    └── config.pbtxt
```

2. 编写 `config.pbtxt`（完整版，带注释解释每个参数的作用）：

```protobuf
name: "resnet50_tensorrt"
platform: "tensorrt_plan"

# 模型支持的最大 batch size。设为 0 表示不支持 batching
max_batch_size: 32

input [
  {
    name: "input"
    data_type: TYPE_FP32
    # batch 维度由 Triton 框架管理（不在此声明）
    # 声明 shape 时不包含 batch 维度
    dims: [ 3, 224, 224 ]
  }
]

output [
  {
    name: "output"
    data_type: TYPE_FP32
    dims: [ 1000 ]
  }
]

# GPU 实例配置
instance_group [
  {
    count: 1        # 实例数量：4GB 显存有限设为 1；若 8GB+ 可设 2+
    kind: KIND_GPU  # KIND_CPU 用于纯 CPU 推理
    gpus: [ 0 ]     # 绑定到 GPU 0
  }
]

# 动态批处理
dynamic_batching {
  preferred_batch_size: [ 8, 16 ]
  max_queue_delay_microseconds: 100
}
```

3. 启动 Triton：

```bash
docker run --gpus all --rm \
  --name triton-server \
  -p 8000:8000 -p 8001:8001 -p 8002:8002 \
  -v $(pwd)/model_repository:/models \
  nvcr.io/nvidia/tritonserver:24.04-py3 \
  tritonserver --model-repository=/models --log-verbose=1
```

4. 验证：

```bash
curl localhost:8000/v2/health/ready      # 应返回 200
curl localhost:8000/v2/models/resnet50_tensorrt  # 查看模型元信息
```

- `8000` (HTTP), `8001` (gRPC), `8002` (metrics) 三个端口
- 观察 `--log-verbose=1` 输出中的 Backend 加载过程和 CUDA memory pool 分配
- Triton 启动时会对模型做一次预热推理，验证模型可用性

**常见问题**：

- 启动时 `unable to load model 'resnet50_tensorrt'`：检查 `config.pbtxt` 中 `dims` 是否与 Engine 的输入输出匹配
- CUDA out of memory：Triton 自身约需 1GB 显存，模型加载也需显存。以 4GB GPU 为例，留给模型仅 ~3GB；8GB+ GPU 则不会遇到此问题

#### 实验 2.2：HTTP/gRPC 客户端开发（约 1.5 小时）

**步骤**：

1. HTTP 客户端（Python，用 `tritonclient` 库）：

```python
import tritonclient.http as httpclient
from tritonclient.utils import InferenceServerException
import numpy as np

client = httpclient.InferenceServerClient(url="localhost:8000")

# 准备输入
input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)
inputs = [httpclient.InferInput("input", input_data.shape, "FP32")]
inputs[0].set_data_from_numpy(input_data)

# 指定输出
outputs = [httpclient.InferRequestedOutput("output")]

# 推理
results = client.infer(model_name="resnet50_tensorrt", inputs=inputs, outputs=outputs)
output = results.as_numpy("output")
print(f"Output shape: {output.shape}, predicted class: {np.argmax(output)}")
```

2. gRPC 客户端（异步流式）：

```python
import tritonclient.grpc as grpcclient
# gRPC 支持双向流，适合需要连续发送请求的场景
```

**对比 HTTP vs gRPC**：

| 维度   | HTTP               | gRPC                  |
| ------ | ------------------ | --------------------- |
| 协议   | HTTP/1.1 (文本)    | HTTP/2 (二进制)       |
| 序列化 | JSON               | Protocol Buffers      |
| 流式   | 不支持             | 支持双向流            |
| 延迟   | 高（序列化开销大） | 低（二进制+连接复用） |
| 调试   | 可用 curl          | 需要 grpcurl 或代码   |

#### 实验 2.3：perf_analyzer 性能压测（约 1.5 小时）

**步骤**：

```bash
# 1. 单并发基准测试
perf_analyzer -m resnet50_tensorrt \
  --concurrency-range 1:1 \
  --shape input:3,224,224 \
  --percentile=95

# 2. 扫描并发度（1-16），观察吞吐变化
perf_analyzer -m resnet50_tensorrt \
  --concurrency-range 1:16:2 \
  --shape input:3,224,224 \
  -f perf_result.csv

# 3. 关闭 dynamic_batching 后重新测试
# 修改 config.pbtxt 注释掉 dynamic_batching 块，重启 Triton
perf_analyzer -m resnet50_tensorrt \
  --concurrency-range 1:8 \
  --shape input:3,224,224
```

**要求产出**：

- 并发度 vs 吞吐 vs P95 延迟的三维关系图（用 matplotlib）
- 标注最优并发度（吞吐/延迟比最大的点）
- 对比有无 dynamic_batching 的吞吐差异，并解释

#### 实验 2.4：多模型管理（约 1 小时）

**步骤**：

1. 添加第二个模型（BERT-tiny ONNX）到 Model Repository
2. 同时加载两个模型，观察显存分配
3. 用 `perf_analyzer` 混合压测两个模型
4. 观察 GPU 利用率变化

**关键观察**：Triton 的 CUDA memory pool 在两个模型间如何划分？公平分配还是按需？

#### 实验 2.5：模型版本热切换（约 0.5 小时）

1. 在 `resnet50_tensorrt/2/` 放置一个新的 `.plan`（resnet18 导出）
2. 观察 Triton 日志——`1` 版本正在处理的请求等待完成后卸载，新请求路由到 `2`
3. 验证 `curl localhost:8000/v2/models/resnet50_tensorrt/versions` 显示两个版本

### 4.4 相关场景

#### 场景 A：Python Backend 开发

用 Triton Python Backend 部署一个自定义预处理模型——将原始图像 resize+normalize 后送入 TensorRT 模型。形成预处理+推理的 pipeline。

#### 场景 B：Model Analyzer 自动调优

```bash
model-analyzer profile \
  --model-repository $(pwd)/model_repository \
  --profile-models resnet50_tensorrt \
  --triton-launch-mode=docker \
  --output-model-repository-path results/
```

分析 model-analyzer 如何遍历 instance_group count × max_batch_size 的组合空间寻找帕累托最优配置。

#### 场景 C：集成 Prometheus + Grafana 监控

将 Triton 的 `/v2/metrics` 端点接入 Prometheus，用 Grafana Dashboard 可视化请求延迟分布和 GPU 利用率。

### 4.5 阅读材料

| 材料                                                                                                                                                                     | 类型 | 阅读时机 | 阅读重点                                                          |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---- | -------- | ----------------------------------------------------------------- |
| [Triton Architecture](https://github.com/triton-inference-server/server/blob/main/docs/user_guide/architecture.md)                                                          | 文档 | 实验前   | Backend API 的定义和生命周期，"Model Execution" 部分              |
| [Triton Model Configuration](https://github.com/triton-inference-server/server/blob/main/docs/user_guide/model_configuration.md)                                            | 文档 | 实验前   | `config.pbtxt` 的每个字段含义                                   |
| [Triton Dynamic Batching](https://github.com/triton-inference-server/server/blob/main/docs/user_guide/model_configuration.md#dynamic-batcher)                               | 文档 | 实验前   | Preferred batch, delay, queue policy                              |
| [NVIDIA Triton Inference Server: Design and Implementation](https://developer.nvidia.com/blog/nvidia-triton-inference-server/)                                              | 博客 | 实验中   | Triton 架构设计、动态批处理、并发执行、Backend API                |
| `triton-inference-server/core/src/dynamic_batch_scheduler.cc`                                                                                                          | 源码 | 实验中   | 动态批处理的参数检查、队列等待、batch 组建逻辑                    |
| `triton-inference-server/core/src/model.cc`                                                                                                                            | 源码 | 实验中   | 模型加载/卸载的生命周期管理                                       |
| `triton-inference-server/core/src/backend_model_instance.cc`                                                                                                           | 源码 | 实验中   | Instance 的创建和 CUDA stream 分配                                |
| [Clipper: A Low-Latency Online Prediction Serving System (Crankshaw et al., NSDI 2017)](https://www.usenix.org/conference/nsdi17/technical-sessions/presentation/crankshaw) | 论文 | 实验后   | 早期推理服务系统设计：batching 和 adaptive model selection 的动机 |
| [InferLine: ML Inference Pipeline Provisioning at Cloud Scale (soCC 2020)](https://arxiv.org/abs/2006.05576)                                                                | 论文 | 实验后   | 推理管线自动 provisioning，启发 Triton Model Analyzer 的设计      |

### 4.6 自检清单

1. **基础**：`dynamic_batching` 的 `max_queue_delay_microseconds` 设为 0 会怎样？设为非常大的值（如 1000000）会怎样？
2. **基础**：Triton 的 `max_batch_size` 和 `dynamic_batching.preferred_batch_size` 有什么关系？
3. **进阶**：在 4GB 显存的 GPU 上，Triton 的 GPU instance count 设为 2 会有什么问题？在 24GB 显存的 GPU 上呢？
4. **进阶**：`config.pbtxt` 中 `dims: [3, 224, 224]` 不包含 batch 维度的设计原因？Triton 如何管理 batch？
5. **研究**：Triton Backend API 如何解耦框架和调度？新增一个 MindSpore Backend 需要实现哪些接口？

---

## 五、Module 3：LLM 推理系统（vLLM）

> **参考用时**：约 15 小时
>
> **核心问题**：LLM 推理与 CNN 推理本质不同——自回归生成（每个 token 依赖之前所有 token）和可变长度输出使传统批处理失效。vLLM 如何通过 PagedAttention 和连续批处理解决这个问题的？

### 5.1 本模块解决的问题

1. 理解 Transformer decoder 推理的计算特征：prefill vs decode 两个阶段的计算量差异
2. 深入理解 KV Cache 的显存占用模型和传统实现的内碎片问题
3. 用自己的话解释 PagedAttention 如何将 OS 分页思想应用于 KV Cache 管理
4. 理解连续批处理（Continuous Batching）与静态批处理的区别
5. 用 vLLM 部署 Qwen2.5-1.5B，完成 TTFT/TPOT/Throughput 的压测分析

### 5.2 理论背景

#### 5.2.1 Transformer Decoder 推理的数学特征

**Prefill 阶段（首次前向）**：

输入 prompt 长度为 $L$，模型一次性处理所有 $L$ 个 token。计算复杂度：

- Self-attention：$O(L^2 \cdot d)$（Q×K 为 $L \times L$ 矩阵）
- FFN：$O(L \cdot d^2)$
- 当 $L$ 小时（如 128），attention 占比小，整体是**计算受限**（compute-bound）

**Decode 阶段（逐 token 生成）**：

每生成一个 token，只用新 token 做 query，与所有历史 token 的 key/value 做 attention：

- Self-attention：$O(L \cdot d)$（新 token 的 Q × 所有历史 K，为 $1 \times L$ 矩阵）
- FFN：$O(d^2)$（仅一个 token）
- 当 batch size 小时，是**显存带宽受限**（memory-bound）——大部分时间花在从显存加载权重

**关键比例**：在 decode 阶段，FFN 中的矩阵乘法是 $O(d^2)$ 的计算但需要加载 $O(d^2)$ 的权重，计算/显存比（arithmetic intensity）很低，因此成为瓶颈。

#### 5.2.2 KV Cache 的本质与内碎片问题

**KV Cache 的必要性**：

在每一层 self-attention 中，生成第 $t$ 个 token 时需要与第 $1$ 到第 $t-1$ 个 token 做 attention。如果每次重新计算所有历史 token 的 K 和 V，计算复杂度为 $O(t^2 \cdot d)$。缓存历史 K/V 后，降为 $O(t \cdot d)$——减少了约 50-80% 的计算量。

**传统实现的内存浪费**：

传统框架（HuggingFace Transformers、FasterTransformer）为每个请求预分配一个连续的内存块来存储 KV Cache，大小 = `max_seq_len × num_layers × 2 × num_kv_heads × head_dim × dtype_size`。

对于一个 max_seq_len=2048 的模型，即使实际只生成了 100 个 token，也分配了 2048 个位置——浪费约 95%。且内存块必须连续，导致外部碎片。

**量的估算**（以 7B 模型为例）：

- max_seq_len=2048, num_layers=32, num_kv_heads=32, head_dim=128, dtype=fp16
- 单个请求的 KV Cache：2048 × 32 × 2 × 32 × 128 × 2 bytes ≈ 1.07 GB
- 如果实际只用 256 tokens：实际需要 134 MB，浪费 936 MB

#### 5.2.3 PagedAttention 原理（vLLM 核心创新）

**类比 OS 虚拟内存的分页机制**：

| OS 虚拟内存  | PagedAttention                                          |
| ------------ | ------------------------------------------------------- |
| 逻辑地址空间 | 请求的 KV Cache（逻辑上连续）                           |
| 物理页框     | GPU 显存中的 KV Cache Block（固定大小，如 16 个 token） |
| 页表         | Block Table（映射逻辑 block ID → 物理 block 地址）     |
| 页缺失       | 分配新 block（从 free block pool）                      |
| 进程退出     | 释放该请求所有 block 回 pool                            |

**Block Table 寻址**：

```
逻辑 block 0 → block_table[0] → 物理 block 位置 → (layer * num_blocks_per_layer + physical_block_id) * block_size_bytes
逻辑 block 1 → block_table[1] → 另一个可能不连续的物理块
```

**关键收益**：

- 按需分配（不再预分配 max_seq_len），消除内部碎片
- 物理 block 不连续，消除外部碎片
- Block 固定大小（16/32 token），方便内存池管理
- KV Cache 复用：Beam search 中，不同 beam 共享 prompt 的 KV Cache block，只在使用时 copy-on-write（vLLM v0.6+ 支持）

**PagedAttention 的 GPU Kernel 实现**：

与标准 FlashAttention 不同，PagedAttention 的 kernel 需要在迭代 block 时查 block table 做间接寻址：

```python
# 伪代码
for block_idx in range(num_blocks):
    physical_addr = block_table[block_idx]
    kv_block = kv_cache[physical_addr]
    # 对这个 block 的 token 做 attention
    attention_block(query, kv_block.key, kv_block.value)
```

#### 5.2.4 连续批处理（Continuous Batching）

**静态批处理的问题**：

```
时间 →
请求1: [▇▇▇▇▇▅▅▅▅▅░░░░]  ← 提前结束，但 slot 被占用直到 batch 全部完成
请求2: [▇▇▇▇▇▇▇▇▇▇▇▇▇▇]  ← 最后一个完成的请求决定了整个 batch 的延迟
请求3: [░░░░░░░░▇▇▇▇▇▇▇▇]  ← 到达后需等待下一个 batch
```

**连续批处理**：

```
时间 →
请求1: [▇▇▇▇▇▅▅▅▅▅] done → slot 释放
请求2: [▇▇▇▇▇▆▆▆▆▆▆▆▆▆█]
请求3: [░░░░░░▅▅▅▅▅▅▅▅█] ← 到达后立即插入释放的 slot
请求4: [░░░░░░░░░░░░▅▅▅█] ← 新请求持续插入
```

在每个 decode step（生成一个 token 的迭代），scheduler 检查：

1. 哪些请求已完成（生成了 EOS 或达到 max_tokens）？释放其 block
2. 队列中有新请求吗？分配 block 并插入
3. 当前 batch 的所有请求跑一次 forward + sample

**注意**：连续批处理不是"一个 batch 中不同请求在不同 decode step"，而是"在每次 decode iteration 前重新组合 batch"。

#### 5.2.5 vLLM 整体架构

```
HTTP/gRPC Request
    │
    ▼
FastAPI Frontend (异步)
    │
    ▼
Scheduler (Python)
    ├── 管理请求队列 (waiting / running / swapped)
    ├── 每 iteration 决定 batch 组合
    ├── 分配/释放 KV Cache block
    └── 调度 prefill / decode
    │
    ▼
Worker (Python + CUDA)
    ├── ModelRunner: 执行 forward
    │   ├── prefill: 一次处理整个 prompt
    │   └── decode: 逐 token 生成
    └── CacheEngine: 管理 GPU/CPU KV Cache block 池
```

> **🔄 生态系统对照：如果不用 vLLM，LLM 推理还有哪些路线？**
>
> LLM 推理是当前 AI Infra 最活跃的方向，方案分化严重。你需要理解每条路线的取舍：
>
> | 方案                                      | 核心技术                                                      | 适用硬件                  | 与 vLLM 的关键差异                                                                                |
> | ----------------------------------------- | ------------------------------------------------------------- | ------------------------- | ------------------------------------------------------------------------------------------------- |
> | **TensorRT-LLM**                    | In-flight Batching, FP8/INT4 量化, Tensor Parallelism, 图编译 | NVIDIA GPU (H100/A100 等) | NVIDIA 官方维护；FP8 支持（vLLM 尚不支持）；性能通常是 NVIDIA 硬件上最高；学习曲线更陡            |
> | **TGI (Text Generation Inference)** | 水印 (watermark) 算法, token streaming, 动态批处理            | NVIDIA GPU (推荐)         | HuggingFace 生态原生支持；`transformers` 模型开箱即用；性能通常略低于 vLLM；社区活跃度不如 vLLM |
> | **SGLang**                          | RadixAttention (前缀树), 结构化生成, 异步 API                 | NVIDIA GPU                | UC Berkeley 新项目；RadixAttention 对多轮对话/前缀共享场景有额外优化；与 vLLM 共享部分后端        |
> | **llama.cpp**                       | CPU 优先, 整数量化 (Q4_0/Q5_K_M 等), Metal/CUDA 后端          | CPU (主要) + GPU (辅助)   | 消费级硬件上运行 7B/13B 模型的首选；量化技术独树一帜；不支持连续批处理                            |
> | **MLX (Apple)**                     | Apple Silicon 优化, 统一内存, lazy computation                | Apple M 系列芯片          | 利用 M 系列的统一内存架构（CPU/GPU 共享内存），无显存拷贝开销                                     |
> | **PowerInfer**                      | GPU-CPU 混合推理, 热/冷神经元分离                             | 消费级 GPU + 大内存 CPU   | 将"热门"神经元放在 GPU，"冷门"放在 CPU，适合显存不足的设备                                        |
> | **DeepSpeed-MII**                   | ZeRO-Inference, 多卡张量并行, 流水线并行                      | NVIDIA GPU (多卡)         | 针对超大模型（>70B）跨多卡部署的场景                                                              |
>
> **讨论**：
>
> - LLM 推理方案远多于 CNN 推理方案的原因：LLM 推理的优化维度更多（显存管理、批处理策略、量化、并行策略），且不同场景的最优组合不同
> - TensorRT-LLM vs vLLM 的技术哲学差异：前者是"编译优化"路线（提前构建 engine，运行时开销最小），后者是"调度优化"路线（Python scheduler 灵活调度，但 runtime overhead 更大）

### 5.3 基础实验

> **准备任务（在做任何实验之前完成）**：给定 Qwen2.5-1.5B 的模型参数（1.5B parameters, fp16），手算以下问题并将结果与 vLLM 启动日志对比：
>
> 1. 模型权重占多少 GPU 显存？
> 2. 剩余的 GPU 显存能分配多少个 KV Cache block（block_size=16）？
> 3. 如果 `max-num-seqs=8`，每个请求平均能分多少 block？对应的 `max-model-len` 是多少？
>
> **延伸**：用同样的公式，估算 Llama-3-8B（在 A100 80GB 上）能同时服务多少请求——这就是生产环境容量规划的基础。

#### 实验 3.1：vLLM 部署 Qwen2.5-1.5B（约 1.5 小时）

**步骤**：

```bash
# 使用 v0.8.5（最后一个支持 CUDA 12.4 的版本）
docker run --gpus all --rm \
  --name vllm-server \
  -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  vllm/vllm-openai:v0.8.5 \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.85 \
  --max-num-seqs 8 \
  --port 8000
```

**参数解释（每个都要讲解清楚）**：

- `--max-model-len 2048`：模型支持的最大 context 长度。决定了 KV Cache block 的最大数量
- `--gpu-memory-utilization 0.85`：vLLM 最多使用 85% 的 GPU 显存。剩余 15% 留给 CUDA context 和其他开销
- `--max-num-seqs 8`：最多同时处理 8 个序列（batch size 上限）
- `--block-size 16`（默认）：每个 KV Cache block 存 16 个 token。16 是 vLLM 论文中的推荐值

**验证**：

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")

# 测试普通对话
response = client.chat.completions.create(
    model="Qwen/Qwen2.5-1.5B-Instruct",
    messages=[{"role": "user", "content": "用三句话解释 PagedAttention 的原理"}],
    max_tokens=256,
    stream=True
)

for chunk in response:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

#### 实验 3.2：核心指标测量（约 2 小时）

**需要测量的三个核心指标**：

1. **TTFT (Time to First Token)**：用户发出请求到收到第一个 token 的时间

   - 包含：网络传输 + 请求排队 + prompt prefill + 第一个 token decode
   - 这是用户感知延迟的关键指标
2. **TPOT (Time per Output Token)**：每个后续 token 的生成时间（不含第一个）

   - 对长生成任务特别重要
   - decode 阶段的 token 间延迟应基本恒定
3. **Throughput**：每秒生成的总 token 数

   - 衡量系统的总体效率

**实验脚本**：

```python
import time
import asyncio
import aiohttp
import numpy as np

async def measure_single_request(session, prompt, max_tokens=128):
    """测量单个请求的 TTFT 和 TPOT"""
    ttft = None
    token_times = []
    start = time.perf_counter()
  
    payload = {
        "model": "Qwen/Qwen2.5-1.5B-Instruct",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True
    }
  
    async with session.post("http://localhost:8000/v1/chat/completions", json=payload) as resp:
        async for line in resp.content:
            if line.startswith(b"data: "):
                data = line[6:]
                if data == b"[DONE]":
                    break
                now = time.perf_counter()
                if ttft is None:
                    ttft = (now - start) * 1000  # ms
                token_times.append(now)
  
    total_time = (time.perf_counter() - start) * 1000
    num_tokens = len(token_times)
  
    tpot = []
    for i in range(1, len(token_times)):
        tpot.append((token_times[i] - token_times[i-1]) * 1000)
  
    return {
        "ttft_ms": ttft,
        "tpot_avg_ms": np.mean(tpot) if tpot else 0,
        "total_tokens": num_tokens,
        "total_time_ms": total_time,
        "throughput_tokens_per_sec": num_tokens / (total_time / 1000)
    }

async def run_concurrent_benchmark(concurrency_levels=[1, 2, 4, 8]):
    """在不同并发度下测量 TTFT 和 Throughput"""
    results = {}
  
    for concurrency in concurrency_levels:
        async with aiohttp.ClientSession() as session:
            tasks = [
                measure_single_request(session, f"Explain quantum computing in detail. Be comprehensive.")
                for _ in range(concurrency)
            ]
            results[concurrency] = await asyncio.gather(*tasks)
  
    return results
```

#### 实验 3.3：参数敏感性分析（约 2 小时）

**实验内容**：

对以下三个参数分别做 sensitivity analysis：

1. **`max-num-seqs` 变化**（4 → 8 → 16）

   - 固定 `gpu-memory-utilization=0.85`, `max-model-len=2048`
   - 测量每个配置下的最大吞吐量和 P99 TTFT
   - 预期：`max-num-seqs` 增大提升吞吐但增加显存压力（可能 OOM）
2. **`max-model-len` 变化**（1024 → 2048 → 4096）

   - 固定其他参数
   - 观察 KV Cache block 总数变化（可以从 vLLM 启动日志获取）
   - Block 总数 = ⌊(total_gpu_memory × gpu_memory_utilization - model_weight_memory) / (block_size × kv_cache_per_token_per_block)⌋
3. **`gpu-memory-utilization` 变化**（0.7 → 0.85 → 0.95）

   - 0.95 在小显存 GPU 上可能触发 OOM——关键点：`gpu-memory-utilization` 不能设为 1.0 的原因（剩余 GPU 显存需要留给 CUDA context、PyTorch 运行时开销、以及 KV Cache 的元数据）

#### 实验 3.4：Locust 压测（约 1.5 小时）

```python
# locustfile.py
from locust import HttpUser, task, between
import random

prompts = [
    "What is machine learning?",
    "Explain the transformer architecture.",
    "Write a Python function to sort a list.",
    "What is the difference between CNN and RNN?",
    "Describe the attention mechanism.",
]

class VLLMUser(HttpUser):
    wait_time = between(0.5, 2.0)  # 模拟用户思考时间
  
    @task
    def chat(self):
        prompt = random.choice(prompts)
        self.client.post("/v1/chat/completions", json={
            "model": "Qwen/Qwen2.5-1.5B-Instruct",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": random.choice([64, 128, 256])
        })
```

```bash
locust -f locustfile.py --host http://localhost:8000 --users 16 --spawn-rate 2 --run-time 120s --headless --csv results
```

**产出**：并发用户数 vs 平均响应时间 vs P95 的图表 + 错误率分析

### 5.4 相关场景

#### 场景 A：对比 `vllm.vllm.LLM` Python API

不使用 HTTP server，直接用 vLLM 的 Python API 做离线推理，对比：

- 相同的 `add_request` + `step` 循环如何模拟连续批处理
- 离线推理（无网络开销）和在线推理的延迟差异

```python
from vllm import LLM, SamplingParams

llm = LLM(model="Qwen/Qwen2.5-1.5B-Instruct", max_model_len=2048)
prompts = ["Hello, my name is"] * 8
sampling_params = SamplingParams(temperature=0.8, max_tokens=128)
outputs = llm.generate(prompts, sampling_params)
```

#### 场景 B：Prefix Caching 实验

vLLM 支持自动 prefix caching——当多个请求共享相同的 prompt prefix（如 system prompt）时，prefix 的 KV Cache block 被共享。

设计实验：10 个请求共享 128 token 的 system prompt，对比开启/关闭 prefix caching 的显存占用和首次请求的 TTFT。

#### 场景 C：Speculative Decoding 原理分析

不要求在小显存 GPU 上跑，但要求阅读相关论文，解释：

1. 为什么用一个"小 draft model"可以加速"大 target model"？
2. 投机性解码的"验证"步骤如何保证输出分布与原模型完全一致？
3. 为什么 batch_size=1 时加速效果最明显？

### 5.5 阅读材料

| 材料                                                                                  | 类型 | 阅读时机       | 阅读重点                                                                        |
| ------------------------------------------------------------------------------------- | ---- | -------------- | ------------------------------------------------------------------------------- |
| [PagedAttention/vLLM (Kwon et al., SOSP 2023)](https://arxiv.org/abs/2309.06180)         | 论文 | **必读** | Section 2: Background, Section 3: PagedAttention, Section 4: vLLM System Design |
| [Orca (Yu et al., OSDI 2022)](https://www.usenix.org/conference/osdi22/presentation/yu)  | 论文 | 必读           | Section 3: Iteration-level Scheduling——连续批处理的前身                       |
| [FlashAttention (Dao et al., NeurIPS 2022)](https://arxiv.org/abs/2205.14135)            | 论文 | 必读           | Section 2-3: IO 复杂度分析，理解 attention 为何是 memory-bound                  |
| [FlashAttention-2 (Dao, 2023)](https://arxiv.org/abs/2307.08691)                         | 论文 | 推荐           | 更好的 work partitioning，减少非矩阵乘法操作                                    |
| `vllm/core/scheduler.py` → `Scheduler._schedule()`                               | 源码 | 实验中         | 调度核心：如何从 waiting/running/swapped 三个队列中选取请求组成 batch           |
| `vllm/core/block_manager.py` → `BlockSpaceManager.allocate()`, `append_slot()` | 源码 | 实验中         | Block 的分配和追加逻辑                                                          |
| `vllm/worker/model_runner.py` → `ModelRunner.execute_model()`                    | 源码 | 实验中         | 单次 forward 的执行流程                                                         |
| `vllm/attention/ops/paged_attn.py` → `paged_attention_v1/v2()`                   | 源码 | 实验中         | PagedAttention CUDA kernel 的 Python 封装                                       |

**论文讨论问题**：

1. PagedAttention 的 block size 如何选择？16 vs 32 的 trade-off？
2. vLLM 论文声称 KV Cache 浪费可达 60-80%，但实际生产中观察到的往往更低——原因是什么？
3. Prefill 和 Decode 阶段计算特性不同，vLLM 如何处理 prefill 的调度？

**调度器源码精读任务**：画出 `_schedule()` 的流程图，标注以下分支：

- 没有 waiting 请求且 running 请求的 token budget 已满 → 跳过
- 有 waiting 请求且有空闲 slot → prefill
- running 请求完成了最后一个 token → 释放 block，移出 running
- GPU 显存不足 → 将部分 running 请求 swap 到 CPU

### 5.6 自检清单

1. **基础**：PagedAttention 的 block_size=16 意味着什么？选择 16 而非 1 或 1024 的 trade-off 是什么？
2. **基础**：连续批处理中，"插入新请求"发生在什么时机？prefill 和 decode 阶段如何共存于一个 batch？
3. **进阶**：在 4GB 显存的 GPU 上部署 Qwen2.5-1.5B (FP16, 约 3GB)，`max-model-len=2048, max-num-seqs=8` 会 OOM 吗？在 24GB GPU 上会吗？请手算显存分配证明你的结论。
4. **进阶**：vLLM 的 `gpu_memory_utilization=0.85` 和 `max_num_seqs=8` 之间的关系？增大 utilization 能否增大 max_num_seqs？
5. **研究**：PagedAttention 论文在实验部分声称"vLLM 比 HuggingFace Transformers 的吞吐提升 14-24 倍"。这个数字在什么条件下成立？在什么条件下会缩小？

---

## 六、Module 4：Kubernetes GPU 推理服务部署

> **参考用时**：约 8 小时
>
> **核心问题**：当你有了一个能在 Docker 里跑的推理服务后，如何让它 7×24 小时稳定运行、自动扩缩容、滚动更新不丢请求？Kubernetes 的 GPU 调度机制如何工作？

### 6.1 本模块解决的问题

1. 理解 K8s GPU 调度的原理：Device Plugin → nvidia.com/gpu → kube-scheduler 的协作机制
2. 独立部署 Triton 和 vLLM 到 K8s，配置健康检查和资源限制
3. 理解滚动更新中 Pod 的优雅终止和请求排干
4. 解释 HPA 用于 GPU 推理的局限性（冷启动问题）
5. 了解 GPU 共享方案（HAMi/MIG/MPS）的差异

### 6.2 理论背景

#### 6.2.1 K8s GPU 调度原理

```
┌──────────────────────────────────────────────────────┐
│  kube-scheduler                                      │
│  "这个 Pod 请求了 nvidia.com/gpu: 1，哪个 Node 有？"  │
└─────────────────────┬────────────────────────────────┘
                      │ 查看 Node 的可分配资源
┌─────────────────────▼────────────────────────────────┐
│  kubelet (每个 Node)                                  │
│  ├── Device Plugin (nvidia-device-plugin)             │
│  │   ├── 启动时扫描 /dev/nvidia* 发现 GPU             │
│  │   ├── 上报 nvidia.com/gpu 资源到 kubelet           │
│  │   └── Pod 调度后分配 GPU 设备                      │
│  └── Container Runtime (containerd)                   │
│      └── nvidia-container-runtime 将 GPU 设备映射入容器│
└──────────────────────────────────────────────────────┘
```

**关键机制**：

1. NVIDIA Device Plugin 以 DaemonSet 形式部署，在每个 GPU Node 上运行
2. 它向 kubelet 注册 `nvidia.com/gpu` 资源，上报该节点的 GPU 数量
3. 当调度器将 Pod 分配到节点后，kubelet 调用 Device Plugin 的 `Allocate()` 方法
4. Device Plugin 返回环境变量 `NVIDIA_VISIBLE_DEVICES=0`，containerd 据此将 GPU 映射入容器

#### 6.2.2 推理服务的健康检查设计

**Readiness Probe 的设计要点**：

推理服务启动慢（Triton 需要 10-30 秒加载模型，vLLM 需要 30-120 秒加载 LLM 权重）。如果 readiness probe 设计不当：

- `initialDelaySeconds` 太短 → Pod 在模型加载完前就被标记 Ready → 请求打到未就绪的服务
- 没有 `failureThreshold` → 临时抖动导致 Pod 被摘除

**Triton 的健康检查端点**：

- `/v2/health/ready`：所有模型都加载完成时返回 200
- `/v2/health/live`：Server 进程存活即返回 200（不检查模型状态）

**vLLM 需要自定义健康检查**：
vLLM 没有原生的 `/health` 端点，可以用 `/v1/models` 作为替代（返回模型列表即表示就绪）。

#### 6.2.3 模型存储策略

| 方案                | 实现                                               | 适用模型大小 | 冷启动时间         |
| ------------------- | -------------------------------------------------- | ------------ | ------------------ |
| Init Container + S3 | Pod 启动时用 `aws s3 cp` 下载模型到 `emptyDir` | < 1GB        | 慢（需下载）       |
| PVC + 预下载        | 提前将模型下载到 PVC，Pod 挂载                     | 任意         | 快（文件已存在）   |
| 镜像内嵌模型        | 将 `.plan` 文件打包进 Docker 镜像                | < 100MB      | 最快（随镜像分发） |

**本实验**：TensorRT engine (~200MB) 用镜像内嵌方式；LLM 模型 (~3GB) 用 PVC + 预下载方式。

#### 6.2.4 HPA 对于 GPU 推理的适用性

**GPU 推理扩容的特殊问题**：

- **冷启动慢**：模型加载时间远长于无状态 Web 服务
- **GPU 资源有限**：集群 GPU 总数固定，不像 CPU 可以过度分配
- **指标选择**：GPU 利用率不适合做扩容指标（低利用率可能仍有请求排队）

**更好的方案**：

- 基于请求队列长度（如 `vllm:num_requests_waiting`）做扩容
- 预热的 Pod pool（Keepalive pods）来减少冷启动
- KEDA (Kubernetes Event-Driven Autoscaling) 更适合推理场景

#### 6.2.5 GPU 共享技术对比

| 方案                                  | 粒度             | 隔离性 | 适用 GPU        | 原理                                  |
| ------------------------------------- | ---------------- | ------ | --------------- | ------------------------------------- |
| **MIG** (Multi-Instance GPU)    | 硬件级，固定切分 | 强     | A100/A30/H100   | GPU 原生支持，物理隔离                |
| **MPS** (Multi-Process Service) | 软件级，按进程   | 弱     | 所有 NVIDIA GPU | CUDA API 层面的并发共享               |
| **HAMi**                        | 软件级，按 Pod   | 中等   | 所有 NVIDIA GPU | 劫持 CUDA API，限制显存/SM            |
| **Time-slicing**                | 软件级，按时间片 | 弱     | 所有 NVIDIA GPU | GPU Operator 的 `time-slicing` 配置 |

> **🔄 生态系统对照：非 NVIDIA 的 GPU 共享方案**
>
> GPU 共享不是 NVIDIA 独有的问题。其他厂商的方案：
>
> - **AMD**：ROCm 下的 MIOpen 和 HIP 不支持 MIG 式的硬件分区。AMD 的 GPU 共享主要依赖 K8s Device Plugin + 时间片轮转
> - **Intel**：Intel GPU 通过 `intel-gpu-plugin` + SR-IOV（单根 I/O 虚拟化）实现更细粒度的隔离，部分 Flex 系列 GPU 支持硬件级虚拟化
> - **华为 Ascend**：Ascend NPU 通过 `volcano` + `hccl` Device Plugin 实现类似 NVIDIA MIG 的虚拟化功能（vNPU）
> - 跨平台趋势：K8s DRA (Dynamic Resource Allocation) 正在取代传统的 Device Plugin 模式，提供厂商无关的动态 GPU 资源分配

### 6.3 基础实验

#### 实验 4.1：minikube/Kind 环境搭建（约 1 小时）

```bash
# 本地用 Kind（轻量，不依赖 minikube 的 GPU 传递机制）
kind create cluster --name inference-lab

# 或者用 minikube（GPU 支持更好）
minikube start --driver=docker --gpus=all

# 安装 NVIDIA Device Plugin
kubectl create -f https://raw.githubusercontent.com/NVIDIA/k8s-device-plugin/main/deployments/static/nvidia-device-plugin.yml

# 验证 GPU 资源
kubectl describe node | grep nvidia.com/gpu
# 预期输出：nvidia.com/gpu: 1
```

#### 实验 4.2：Triton 部署到 K8s（约 1.5 小时）

创建 Deployment、Service、ConfigMap 的完整 YAML，讲解每个字段的必要性。核心文件：

`triton-deployment.yaml` 要点：

- `resources.limits.nvidia.com/gpu: 1`
- `readinessProbe` 使用 `/v2/health/ready`
- `volumeMounts` 挂载模型 ConfigMap 或 PVC
- `securityContext` 的最小权限原则

#### 实验 4.3：vLLM 部署到 K8s（约 1 小时）

同上，关注与 Triton 部署的差异：vLLM 不需要 Model Repository，而是通过命令行参数 `--model` 指定模型。

#### 实验 4.4：滚动更新验证（约 1 小时）

1. 修改模型版本标记 → `kubectl apply` → `kubectl rollout status`
2. 在滚动更新过程中持续发送请求（`while true; do curl ...; done`）
3. 观察是否有请求失败，分析失败原因（旧 Pod 被终止时可能丢弃未完成的请求）
4. 引入 `preStop` hook 实现优雅关闭

### 6.4 相关场景

#### 场景 A：Helm Chart 化

将 Triton 和 vLLM 的 K8s 部署 YAML 重构为 Helm Chart，支持 `values.yaml` 参数化：

- `replicaCount`, `gpu.count`, `model.name`, `model.version`, `hpa.enabled`

#### 场景 B：HPA 自动扩缩容

部署 metrics-server，基于自定义指标（请求排队数）配置 HPA，但讨论 GPU 扩容的冷启动问题。

#### 场景 C：GPU 监控栈

部署 DCGM Exporter + Prometheus + Grafana，配置 GPU 显存/利用率/温度的 Dashboard。

### 6.5 自检清单

1. **基础**：`resources.limits.nvidia.com/gpu: 1` 和 `resources.requests.nvidia.com/gpu: 1` 的区别？
2. **基础**：Readiness Probe 和 Liveness Probe 的区别？推理服务更需要精细 Readiness Probe 的原因？
3. **进阶**：滚动更新时，旧 Pod 正在处理一个推理请求（耗时 5 秒），直接 kill 会导致什么？如何避免？
4. **研究**：推理服务的 HPA 基于 GPU 利用率的局限性有哪些？设计一个更好的扩缩容指标方案。

---

## 七、Module 5：综合项目 — 推理网关 + 混合服务 + K8s 部署

> **参考用时**：约 8 小时
>
> **核心问题**：四种不确定性（计算、请求、输出长度、服务生命）同时存在时，你做所有 trade-off 决策。Module 1-4 教给你的武器，在这里用来打一场你指挥的仗。

### 7.1 项目背景与输入

**背景**：算法团队已经完成了 Qwen2.5-1.5B 的 LoRA 微调（微调脚本作为附录参考，不属于这套实验实验范围），你的任务是**将微调后的模型部署上线**。

**项目起点不是"从头训练/微调"，而是**：

1. 已经有一个原始模型 Qwen2.5-1.5B-Instruct
2. 已经有一个 LoRA adapter 权重文件（由实验提供或从公开 Hub 下载）
3. 已经有一个 TensorRT Engine（ResNet-50，由 Module 1 产出）

**你的任务**：

1. 合并 LoRA adapter 到原始模型，通过 ONNX/TensorRT 导出为推理 Engine
2. 部署推理网关（FastAPI），路由分类请求到 Triton（ResNet-50）、对话请求到 vLLM（Qwen2.5 + LoRA）
3. 在 K8s 上部署完整服务栈
4. 用 locust 做端到端压测
5. 在开始写代码之前，提交一份一页的技术方案（详见 7.7）

### 7.2 本模块解决的问题

完成本模块后，应能：

1. 独立完成 LoRA adapter 的合并与模型导出，理解合并操作对模型参数和推理开销的影响
2. 设计并实现一个推理网关，包含路由分发、超时控制、重试策略和健康检查聚合
3. 在 K8s 上同时部署 CNN 推理服务和 LLM 推理服务，管理 GPU 显存分配
4. 针对混合推理负载（短延迟分类 + 长文本生成）做端到端压测并分析瓶颈
5. 在编写代码之前完成技术方案，用实测数据验证方案决策的合理性

### 7.3 分析框架

Module 5 不同于前四个 Module——它不引入新工具，而是要求你将已学到的每个组件组合成一个可工作的系统。在做技术方案之前，需要先理清几个核心分析维度。

**四种不确定性的叠加**：

回顾概述中的四种不确定性，在本项目中它们同时存在：

| 不确定性   | 在本项目中的体现                                         | 对应决策                                                   |
| ---------- | -------------------------------------------------------- | ---------------------------------------------------------- |
| 计算的     | ResNet-50 推理一次 5ms vs Qwen2.5 生成一个 token 20-50ms | Gateway 需要为两类请求设不同的超时                         |
| 请求的     | 分类请求低频但要求低延迟，对话请求高频但容忍度更高       | 动态批处理参数需要分别调优                                 |
| 输出长度的 | 对话请求的 token 数不确定（64/128/256）                  | vLLM 的 `max-model-len` 和 `max-num-seqs` 的 trade-off |
| 服务生命的 | Pod 重启/滚动更新时保证请求不丢失                        | `preStop` hook + 优雅终止                                |

**LoRA 合并的本质**：

`model.load_adapter()` → `merge_and_unload()` 将 LoRA 的低秩矩阵 $A \times B$ 乘积累加到原始权重矩阵 $W$ 上：$W' = W + A \times B$。合并后的模型与原版相比：

- **参数量**：完全相同（LoRA 矩阵已被吸收进原始权重，不再有独立的 adapter 参数）
- **计算量（FLOPs）**：完全相同（前向传播的矩阵乘法维度不变）
- **GPU 显存占用**：完全相同（不额外加载 adapter 权重）

这意味着部署前无需重新 benchmark 模型的推理延迟——它和原始 Qwen2.5-1.5B 在推理性能上完全等价。部署前应优先验证的是**模型输出质量**（合并过程中是否有精度损失）。

**Gateway 设计中的关键 trade-off**：

- **超时设置**：设太短 → 正常慢请求被误杀；设太长 → 资源被 hung 请求占用。应以 P99 延迟为基准，超时 = P99 × 2~3
- **重试与雪崩**：下游已经过载时，重试会放大负载。解决方法是：限制重试次数（≤1）、使用指数退避、对已失败的 downstream 做熔断
- **健康检查聚合**：Gateway 的 `/health` 需要区分"部分故障"和"全部故障"。策略取决于业务：如果 `/chat` 和 `/classify` 是独立功能，则部分故障时仍返回 200 但标注 degraded；如果是强耦合，任一失败即 503

### 7.4 项目架构

```
                          ┌─────────────┐
                          │   Nginx      │  :80（可选，生产用）
                          │   (Ingress)  │
                          └──────┬──────┘
                                 │
                          ┌──────▼──────┐
                          │   Gateway   │  FastAPI :8080
                          │   /classify │→ Triton 路由
                          │   /chat     │→ vLLM 路由
                          │   /health   │ 聚合健康检查
                          └──┬───────┬──┘
                             │       │
                  ┌──────────▼─┐  ┌──▼──────────┐
                  │  Triton    │  │  vLLM       │
                  │  ResNet50  │  │  Qwen2.5    │
                  │  (传统CV)  │  │  (LLM对话)  │
                  └────────────┘  └─────────────┘
```

### 7.5 项目产出物

1. **LoRA 合并与模型导出脚本**（合并 adapter → ONNX → TensorRT）
2. **推理网关源码**（FastAPI，含路由、错误处理、重试、超时）
3. **Docker Compose** 一键启动全栈
4. **Helm Chart** K8s 生产部署
5. **技术方案**（事前提交，一页纸——详见 7.7）
6. **压测报告**：TTFT/TPOT/Throughput 在不同并发度下的关系，以及**技术方案中的决策 vs 实测结果的对比分析**
7. **最终演示**：10 分钟展示全栈 + 回答："如果重做一次，你会改变哪个决策？"

### 7.6 关键技术点

- LoRA adapter 合并：`model.load_adapter()` → `merge_and_unload()`，理解合并后的模型与原版在参数量和推理开销上完全相同
- Gateway 的超时 + 重试 + 熔断（`tenacity` 库）
- `docker-compose.yml` 中 GPU 资源声明（`deploy.resources.reservations.devices`）
- /health 端点的聚合逻辑：调用下游 /health，任一失败返回 503
- 模型更新流程：新模型 → 修改 ConfigMap → `kubectl rollout restart`

### 7.7 技术方案（事前提交，在写代码之前完成）

在编写任何代码之前，你提交一页纸的技术方案，回答以下四个问题。判断依据是每个回答的**理由**（不是"对错"）：

1. **显存分配决策**：你的 GPU 有 X GB 显存，同时跑 Triton（ResNet-50 TRT Engine）和 vLLM（Qwen2.5-1.5B + LoRA），显存怎么分？先给谁？剩下的给谁？你的分配方案中，vLLM 能支持的最大 `max-model-len` 是多少？（请手算）
2. **超时与重试策略**：假设 P99 延迟 SLO 是 100ms。Gateway 的超时设多长？如果下游超时，重试几次？重试会不会引起雪崩？为什么你的选择不会？
3. **模型性能评估**：LoRA 合并后的模型和原始 Qwen2.5-1.5B 相比，参数量、计算量（FLOPs）、显存占用——这三个维度有变化吗？没有的话为什么？有的话变化了什么？部署前你优先测哪个指标？
4. **健康检查聚合逻辑**：Gateway 的 `/health` 端点应聚合哪些下游信息？如果 vLLM 挂了但 Triton 正常，`/health` 返回什么（200 还是 503）？请给出理由。

**关键**：方案中每一个数字和选择都要给出理由。压测报告（7.5 第 6 项）必须包含方案决策 vs 实测结果的对比——"我预判 GPU 显存够用，但实测 Pod 被 OOMKilled，原因是忽略了 CUDA context 本身占 ~300MB。下次我会把 `gpu-memory-utilization` 从 0.90 调为 0.80。"

## 附录 A：关键论文阅读清单

| 论文                                                                                                   | 关联 Module | 必读程度       | 所属生态            |
| ------------------------------------------------------------------------------------------------------ | ----------- | -------------- | ------------------- |
| ONNX: Open Neural Network Exchange (2017)                                                              | M1          | 推荐           | 跨平台              |
| TVM (OSDI 2018)                                                                                        | M1          | 进阶           | 开源社区 (Apache)   |
| Deep Compression (ICLR 2016)                                                                           | M1          | 推荐           | 通用                |
| HAWQ (CVPR 2019)                                                                                       | M1 拓展     | 进阶           | 通用                |
| Clipper (NSDI 2017)                                                                                    | M2          | 推荐           | 通用                |
| **PagedAttention/vLLM (SOSP 2023)**                                                              | M3          | **必读** | vLLM (UC Berkeley)  |
| Orca (OSDI 2022)                                                                                       | M3          | 必读           | 通用                |
| FlashAttention (NeurIPS 2022)                                                                          | M3          | 必读           | 通用                |
| FlashAttention-2 (2023)                                                                                | M3          | 推荐           | 通用                |
| Megatron-LM (SC 2019)                                                                                  | M3 拓展     | 进阶           | NVIDIA              |
| GPipe (NeurIPS 2019)                                                                                   | M3 拓展     | 进阶           | Google              |
| ZeRO (SC 2020)                                                                                         | M3 拓展     | 进阶           | Microsoft DeepSpeed |
| [OpenVINO 技术白皮书](https://docs.openvino.ai/) - Model Optimization Guide                               | M1 拓展     | 推荐           | Intel               |
| [Apple CoreML - Model Conversion Guide](https://apple.github.io/coremltools/docs-guides/)                 | M1 拓展     | 推荐           | Apple               |
| [XLA: Optimizing Compiler for Machine Learning (TensorFlow)](https://www.tensorflow.org/xla/architecture) | M1 拓展     | 进阶           | Google              |
| [ROCm Documentation - MIGraphX](https://rocm.docs.amd.com/projects/MIGraphX/)                             | M1 拓展     | 进阶           | AMD                 |

> **关于训练系统论文的说明**：Megatron-LM、GPipe、ZeRO 本质上是训练系统的并行策略论文，不属于推理系统。此处列为 M3 拓展阅读是因为：理解训练阶段的张量并行/流水线并行/数据并行策略，有助于理解大型 LLM 推理部署中的模型拆分方案（如 vLLM 的 tensor-parallel 模式、TensorRT-LLM 的多卡部署）。你不需要理解训练细节，只需要理解"模型被如何切分"以及这种切分对推理的影响。
