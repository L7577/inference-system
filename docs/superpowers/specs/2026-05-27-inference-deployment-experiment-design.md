# AI 推理部署全链路实验方案

## 概述

**目标**：从 PyTorch 模型出发，完整走通 ONNX 导出 → TensorRT 优化 → Triton 服务 → vLLM LLM 推理 → K8s 部署的端到端链路。每个阶段产出独立可运行的代码和实验报告，形成面试可演示的"作品集"。

**约束**：本地 GTX 1050 Ti (4GB)，模型尽量小但足以体现技术要点。生产级配置以注释/配置文件形式保留，有 GPU 卡了即可切换。

**项目结构**：

```
gdbbbbbb/
├── 01-model-export/      # PyTorch → ONNX → TensorRT
├── 02-triton-serving/    # Triton Inference Server 多模型服务
├── 03-vllm-llm/          # vLLM LLM 推理服务
├── 04-k8s-deploy/        # K8s GPU 推理服务部署
├── 05-integration/       # 全链路一键演示
├── scripts/              # 公共工具脚本
└── docs/                 # 本文档 + 学习笔记
```

---

## 阶段一：01-model-export — PyTorch → ONNX → TensorRT

**目标**：吃透模型从 Python 到 GPU 优化引擎的转换全链路，能说清每一步的"损失"和"收益"。

### 模型选型

- **主力模型**：ResNet-50（ImageNet 预训练），~200MB，算子覆盖卷积/BN/ReLU/FC/MaxPool/Softmax
- **备选模型**：EfficientNet-B0，用于演示不同架构的导出差异（如 Swish/SiLU 激活的 ONNX 兼容性）

### 目录结构

```
01-model-export/
├── README.md              # 实验报告
├── requirements.txt       # torch, onnx, onnxruntime-gpu, tensorrt
├── export_onnx.py         # torch.onnx.export 导出脚本
├── verify_onnx.py         # ONNX 模型验证 + 精度对比
├── build_tensorrt.py      # TensorRT Engine 构建
├── benchmark.py           # 统一性能基准测试
├── bench_results/         # 基准测试结果 CSV
└── scripts/
    ├── inspect_onnx.py    # ONNX 图结构可视化
    └── trt_profile.sh     # nsys/trtexec 性能分析
```

### 实验步骤

**1.1 ONNX 导出**

- 加载 `torchvision.models.resnet50(pretrained=True)`，eval 模式
- 构造 dummy input `[1, 3, 224, 224]`
- `torch.onnx.export(model, x, "resnet50.onnx", opset_version=17, dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}})`
- 处理动态 batch 维度（动态 batch 比静态 batch 有什么 trade-off？—— 面试考点）
- 记录导出耗时、ONNX 文件大小

**1.2 ONNX 验证**

- `onnx.checker.check_model("resnet50.onnx")` 校验格式
- `onnxruntime-gpu` (CUDAExecutionProvider) 加载 ONNX，推理 1000 次
- 与 PyTorch 原始输出做逐元素对比：`np.allclose(pt_out, onnx_out, rtol=1e-3, atol=1e-5)`
- 使用 `onnx.helper.printable_graph` 查看图结构，人工识别融合机会（Conv+BN+Relu 在导出前是否已合并？）

**1.3 TensorRT Engine 构建**

两种方式都做，面试可能问到差异：

```bash
# 方式A：trtexec CLI（快速验证）
trtexec --onnx=resnet50.onnx \
        --saveEngine=resnet50_fp16.plan \
        --fp16 \
        --verbose

# 方式B：Python API（编程集成，显示 builder config/builder/context 三个核心对象）
```

- 构建 FP32 / FP16 两种 Engine
- INT8 需校准集，提供代码框架和注释说明（本地 1050 Ti 无 Tensor Core，INT8 收益有限，但不影响代码完整性）
- 记录构建时间、Engine 文件大小

**1.4 性能基准测试 (`benchmark.py`)**

对比四种配置：

| 配置 | 推理引擎 | 精度 | 预期延迟 (batch=1) |
|------|---------|------|-------------------|
| PyTorch FP32 | CUDA eager | FP32 | 基准 |
| ONNX Runtime | CUDA EP | FP32 | 接近 PyTorch |
| TensorRT | TRT | FP32 | 比 PyTorch 快 ~1.5x |
| TensorRT FP16 | TRT | FP16 | 比 PyTorch 快 ~2.5x |

测量指标：P50/P99 延迟、吞吐量（batch=1/8/32）、GPU 显存占用

**1.5 进阶实验（标记为可选项）**

- 用 `polygraphy inspect model resnet50.onnx` 查看算子列表
- 用 `nsys profile -o profile.qdrep python export_onnx.py` 看 kernel 调用次数差异
- 对比 ONNX 简化前（`onnxsim`）后的图和推理速度

### 面试追问准备

| 问题 | 要点 |
|------|------|
| ONNX 导出遇到算子不支持怎么办？ | opset 版本升级 / 自定义算子注册 / ATen fallback / 替换等价算子 |
| TensorRT INT8 精度如何保证？ | 校准数据集 + 动态范围截断 + entropy 校准算法 + 验证集评估 |
| 动态 batch 和静态 batch 各有什么优劣？ | 动态：灵活性好但可能有额外开销；静态：TRT 可以针对特定 batch 做极致 kernel 调优 |
| 层融合为什么能加速？ | 减少 kernel launch 开销 + 减少显存读写（中间结果不写回 global memory） |

---

## 阶段二：02-triton-serving — Triton Inference Server

**目标**：部署多模型推理服务，理解 Triton 的核心概念（Model Repository、动态批处理、实例组、并发执行），能用 perf_analyzer 调优。

### 模型选型

- `resnet50_tensorrt`：阶段一产出的 TensorRT Engine
- `bert_tiny_onnx`：一个小的 BERT-tiny ONNX 模型（HuggingFace 导出），用于演示多模型管理

### 目录结构

```
02-triton-serving/
├── README.md
├── model_repository/
│   ├── resnet50_tensorrt/
│   │   ├── 1/
│   │   │   └── model.plan        # TensorRT engine
│   │   └── config.pbtxt
│   └── bert_tiny_onnx/
│       ├── 1/
│       │   └── model.onnx
│       └── config.pbtxt
├── docker-compose.yml            # Triton 服务容器
├── client/
│   ├── infer_http.py             # HTTP 客户端
│   ├── infer_grpc.py             # gRPC 客户端（演示异步流式）
│   └── load_test.sh              # perf_analyzer 压测脚本
├── scripts/
│   ├── export_bert_onnx.py       # HuggingFace BERT → ONNX
│   └── check_repo.sh             # 验证模型仓库结构
└── results/
    └── perf_report.txt
```

### 核心配置：config.pbtxt

以 ResNet-50 TensorRT 为例：

```protobuf
name: "resnet50_tensorrt"
platform: "tensorrt_plan"
max_batch_size: 32

input [
  {
    name: "input"
    data_type: TYPE_FP32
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

instance_group [
  {
    count: 1
    kind: KIND_GPU
    gpus: [ 0 ]
  }
]

dynamic_batching {
  preferred_batch_size: [ 8, 16 ]
  max_queue_delay_microseconds: 100
}
```

BERT-tiny 用 ONNX 平台，演示不同 `instance_group` 配置（多实例 vs 单实例对比）。

### 实验步骤

**2.1 启动 Triton**

```bash
docker run --gpus all --rm \
  -p8000:8000 -p8001:8001 -p8002:8002 \
  -v $(pwd)/model_repository:/models \
  nvcr.io/nvidia/tritonserver:24.06-py3 \
  tritonserver --model-repository=/models
```

（本地 1050 Ti 用 `24.06-py3` 因显存仅 4GB 而 Triton 本身开销约 1GB+）

**2.2 客户端调用**

- HTTP：`POST /v2/models/resnet50_tensorrt/infer`，标准 JSON 请求
- gRPC：流式调用，对比延迟差异
- 编写 Python 客户端，封装为可复用的 `TritonClient` 类

**2.3 性能压测**

```bash
# perf_analyzer 基准测试
perf_analyzer -m resnet50_tensorrt \
  --concurrency-range 1:16 \
  --shape input:3,224,224 \
  --percentile=95

# 对比：关闭动态批处理
# 对比：instance_group count=2 vs count=1
```

记录并发度 vs 吞吐量 vs 延迟的曲线，找出最优配置。

**2.4 多模型实验**

- 同时加载 resnet50 和 bert_tiny，用 perf_analyzer 混合压测
- 观察 GPU 显存分配策略（Triton 的 CUDA memory pool 如何划分？）
- 模型版本切换：在 `resnet50_tensorrt/2/` 放置新版本，观察 Triton 的热加载行为

### 面试追问准备

| 问题 | 要点 |
|------|------|
| Triton 动态批处理怎么工作？ | 设置时间窗口 (max_queue_delay)，窗口内到达的请求按 preferred_batch_size 合并，调用一次 GPU kernel |
| Instance Group 如何调优？ | GPU 实例数一般 = GPU 数，多实例适合小模型（提高 GPU 利用率），但显存竞争可能反而降低吞吐 |
| Triton vs 直接 Flask 封模型的区别？ | 动态批处理 / 并发执行 / 模型版本管理 / 标准健康检查 + Prometheus metrics / 多框架支持 |
| Triton 的 backend 机制？ | 每个平台(tensorrt/onnx/python)有对应 backend.so，Triton 通过 backend API 统一管理生命周期 |

---

## 阶段三：03-vllm-llm — vLLM LLM 推理

**目标**：理解 vLLM 的核心创新（PagedAttention、连续批处理、KV Cache 管理），部署一个可用的 LLM 推理服务，通过压测验证性能特性。

### 模型选型

- **本地跑通用**：`Qwen/Qwen2.5-1.5B-Instruct`（约 3GB，1050 Ti 可勉强运行）
- **生产配置（配置文件形式）**：`meta-llama/Llama-3-8B-Instruct`（约 16GB），所有配置写好，切换环境即可使用

### 目录结构

```
03-vllm-llm/
├── README.md                    # vLLM 原理 + 实验报告
├── requirements.txt             # vllm, openai, locust
├── config/
│   ├── qwen2.5-1.5b.yaml       # 本地开发配置
│   └── llama-3-8b.yaml         # 生产配置（切换到云 GPU 使用）
├── scripts/
│   ├── start_server.sh          # 启动 vLLM OpenAI-compatible server
│   ├── test_stream.py           # 流式输出测试
│   └── test_batch.py            # 并发请求测试
├── load_test/
│   ├── locustfile.py            # locust 压测脚本
│   └── analyze.py               # 延迟分布分析
└── results/
    └── bench_results.csv
```

### 核心概念（实验前必读）

**PagedAttention 原理**：
- 传统实现：KV Cache 按最大长度连续分配，内部碎片严重（浪费可达 60%）
- vLLM 创新：将 KV Cache 分为固定大小的 Block（类似 OS 的分页），按需分配，消除内部碎片
- `gpu_memory_utilization` 参数控制：vLLM 预留多少显存比例给 KV Cache（默认 0.9）

**连续批处理 (Continuous Batching)**：
- 传统静态批处理：等待 batch 内所有请求完成才能进入下一批
- 连续批处理：有新请求到达立即插入正在执行的 batch 空闲槽位，已完成的请求立即释放槽位
- `max_num_seqs` 参数控制：一个 batch 最多容纳的序列数

### 实验步骤

**3.1 启动服务**

```bash
# 本地配置 (Qwen2.5-1.5B)
python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.85 \
  --max-num-seqs 8 \
  --port 8000

# 生产配置 (Llama-3-8B) -- 仅当切换到云 GPU 时
python -m vllm.entrypoints.openai.api_server \
  --model meta-llama/Llama-3-8B-Instruct \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 64 \
  --tensor-parallel-size 2 \  # 跨 2 张 GPU
  --port 8000
```

**3.2 功能验证**

- 用 OpenAI Python SDK 调用（vLLM 提供 OpenAI 兼容 API）：
  ```python
  from openai import OpenAI
  client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
  response = client.chat.completions.create(
      model="Qwen/Qwen2.5-1.5B-Instruct",
      messages=[{"role": "user", "content": "什么是 PagedAttention？"}],
      stream=True
  )
  ```
- 验证流式输出、max_tokens 截断、temperature 采样

**3.3 压测分析**

```python
# locustfile.py
from locust import HttpUser, task
class VLLMUser(HttpUser):
    @task
    def chat(self):
        self.client.post("/v1/chat/completions", json={
            "model": "Qwen/Qwen2.5-1.5B-Instruct",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 128
        })
```

对比实验：
1. 不同并发数 (1/4/8/16) 下的吞吐量、TTFT (Time to First Token)、TPOT (Time per Output Token)
2. 固定 prompt、变 max_tokens 时 KV Cache 分配对延迟的影响
3. `--max-num-seqs` 从 4 调到 16 时吞吐变化（继续增大可能因显存不足 OOM）

**3.4 关键指标收集**

- TTFT：首个 token 生成延迟（用户感知延迟的关键）
- TPOT：平均每个 token 生成时间
- Throughput：每秒生成 token 数
- GPU 利用率 + 显存占用（`nvidia-smi dmon`）

### 面试追问准备

| 问题 | 要点 |
|------|------|
| PagedAttention 如何解决显存碎片？ | 固定 Block 大小按需分配，类比 OS 分页；请求完成即释放 Block 回池；减少 60% 浪费 |
| 连续批处理 vs 静态批处理的区别？ | 静态批处理等待全 batch 完成才切换；连续批处理 token 级别动态插入/退出 |
| KV Cache 为什么重要？ | 解码阶段每 token 需与所有历史 token 做 attention，缓存 K/V 避免重复计算，计算量减少 ~80% |
| vLLM vs TGI 的选择？ | vLLM 吞吐更高（PagedAttention 显存利用率更好），TGI 生态更贴近 HuggingFace |

---

## 阶段四：04-k8s-deploy — K8s GPU 推理服务部署

**目标**：将 Triton 和 vLLM 服务生产级部署到 Kubernetes，掌握 GPU 调度、滚动更新、健康检查、HPA 自动扩缩容。

### 部署对象

- Triton Inference Server（ResNet50 TensorRT 模型）
- vLLM Server（Qwen2.5-1.5B）

### 目录结构

```
04-k8s-deploy/
├── README.md
├── helm/
│   └── inference-service/
│       ├── Chart.yaml
│       ├── values.yaml              # 核心配置（镜像、GPU资源、副本数、HPA）
│       ├── templates/
│       │   ├── deployment.yaml      # Deployment + GPU 资源限制
│       │   ├── service.yaml         # ClusterIP/LoadBalancer
│       │   ├── hpa.yaml             # HorizontalPodAutoscaler
│       │   ├── pvc.yaml             # 模型存储 PV/PVC
│       │   └── configmap.yaml       # Triton config.pbtxt / vLLM 启动参数
│       └── values-production.yaml   # 生产环境 override
├── kustomize/
│   └── overlays/
│       ├── dev/
│       └── production/
├── manifests/                        # 纯 YAML 版本（不用 Helm 时可手工 apply）
│   ├── triton-deployment.yaml
│   ├── vllm-deployment.yaml
│   └── ...
├── scripts/
│   ├── setup-kind.sh                # 本地 kind/minikube 集群搭建
│   ├── deploy.sh                    # 一键部署
│   └── test-endpoints.sh            # curl 验证健康检查
└── dashboard/
    └── grafana-dashboard.json       # GPU 监控仪表板（对接 DCGM Exporter）
```

### 核心配置要点

**GPU 资源声明**：
```yaml
resources:
  limits:
    nvidia.com/gpu: 1
```

**Pod 亲和性**（确保调度到 GPU 节点）：
```yaml
affinity:
  nodeAffinity:
    requiredDuringSchedulingIgnoredDuringExecution:
      nodeSelectorTerms:
      - matchExpressions:
        - key: nvidia.com/gpu.product
          operator: Exists
```

**Readiness Probe**（Triton 健康检查端点）：
```yaml
readinessProbe:
  httpGet:
    path: /v2/health/ready
    port: 8000
  initialDelaySeconds: 10
  periodSeconds: 5
```

**HPA 配置（概念级，本地 minikube 可能无 metrics server）**：
```yaml
metrics:
- type: Resource
  resource:
    name: nvidia.com/gpu
    target:
      type: Utilization
      averageUtilization: 70
```

**模型存储方案**：
- 方案 A：Init Container 从 S3/MinIO 拉取模型到 emptyDir（适合小模型）
- 方案 B：PVC 挂载预下载的模型（适合大模型，避免每次 Pod 重启重新下载）
- 实验中使用方案 A（更简单），代码中注释方案 B 供生产参考

### 实验步骤

**4.1 本地 K8s 环境搭建**
```bash
# minikube 或 kind
minikube start --driver=docker --gpus=all
kubectl create -f https://raw.githubusercontent.com/NVIDIA/k8s-device-plugin/main/nvidia-device-plugin.yml
```

**4.2 部署 Triton**

```bash
kubectl apply -f manifests/triton-deployment.yaml
kubectl apply -f manifests/triton-service.yaml
kubectl port-forward svc/triton-inference 8000:8000

# 验证
curl localhost:8000/v2/health/ready
```

**4.3 部署 vLLM**

```bash
kubectl apply -f manifests/vllm-deployment.yaml
kubectl apply -f manifests/vllm-service.yaml
```

**4.4 验证滚动更新**

修改模型版本号 → `kubectl apply` → `kubectl rollout status` → 观察旧 Pod 优雅终止 + 新 Pod 就绪的过程

### 面试追问准备

| 问题 | 要点 |
|------|------|
| GPU 如何调度到特定节点？ | nvidia-device-plugin 上报 `nvidia.com/gpu` 资源，调度器基于资源请求 + nodeAffinity/taint-toleration |
| 推理服务怎么做灰度发布？ | K8s 原生 RollingUpdate + readinessGate / 或者用 Istio 流量分割 |
| 模型文件怎么管理？ | 小模型 init container + S3 / 大模型预先下载到 PVC / 生产用 JuiceFS 等分布式缓存加速 |
| HPA 何时不适用？ | GPU 推理扩容受模型下载时间限制（冷启动慢），需结合预热池或预测式扩容 |

---

## 阶段五：05-integration — 全链路集成演示

**目标**：提供一个 `docker-compose up` 即可拉起的完整演示环境，展示 Triton + vLLM 混合推理网关。

### 架构

```
                    ┌─────────────────┐
                    │   Inference      │
                    │   Gateway        │
                    │   (FastAPI)      │
                    │   :8080          │
                    └───┬─────────┬───┘
                        │         │
              ┌─────────▼──┐  ┌──▼──────────┐
              │  Triton    │  │  vLLM       │
              │  :8000     │  │  :8001      │
              │  ResNet50  │  │  Qwen2.5    │
              └────────────┘  └─────────────┘
```

### 目录结构

```
05-integration/
├── README.md                  # 一键启动指南 + 架构说明
├── docker-compose.yml         # Triton + vLLM + Gateway 三服务编排
├── gateway/
│   ├── Dockerfile             # FastAPI 推理网关
│   ├── main.py                # 路由：/classify → Triton, /chat → vLLM
│   └── requirements.txt
├── model_repository/          # symlink 到 02 的仓库或独立存放
├── scripts/
│   └── demo.sh                # 演示脚本：依次调用分类 + 对话 API
└── nginx/
    └── nginx.conf             # 前端反向代理（可选）
```

### Gateway 路由设计

```python
@app.post("/v1/classify")
async def classify(image: UploadFile):
    """路由到 Triton ResNet-50"""
    result = await triton_client.infer(image)
    return {"class": result.label, "confidence": result.score}

@app.post("/v1/chat")
async def chat(request: ChatRequest):
    """路由到 vLLM"""
    return await vllm_client.chat(request.messages)

@app.get("/health")
async def health():
    """聚合健康检查"""
    return {"triton": triton_status, "vllm": vllm_status}
```

### 演示脚本

```bash
#!/bin/bash
# demo.sh — 全链路演示

echo "=== 1. 启动全部服务 ==="
docker-compose up -d

echo "=== 2. 等待健康检查 ==="
until curl -s http://localhost:8080/health | grep -q "ok"; do sleep 2; done

echo "=== 3. 图像分类测试 ==="
curl -X POST http://localhost:8080/v1/classify \
  -F "image=@test_images/cat.jpg"

echo "=== 4. LLM 对话测试 ==="
curl -X POST http://localhost:8080/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"什么是TensorRT?"}]}'

echo "=== 5. 查看 GPU 使用情况 ==="
docker exec triton nvidia-smi
```

### 面试可说的

- "我用 Gateway 模式解耦了前端和多个推理后端，Triton 管通用模型，vLLM 管 LLM"
- "健康检查聚合了两个后端的 `/health` 端点，任一下游故障都不会阻塞其他路由"
- "通过 docker-compose 可以 3 分钟内在一台 GPU 机器上拉起全套推理服务"

---

## 公共工具脚本（scripts/）

```
scripts/
├── check_env.sh        # 环境检查（CUDA 版本、Docker、kubectl、nvidia-smi）
├── install_deps.sh     # 一键安装所有 Python 依赖
└── clean.sh            # 清理临时文件、容器、模型缓存
```

---

## 学习路线与时间估算

| 阶段 | 内容 | 建议时长 | 核心产出 |
|------|------|---------|---------|
| 01-model-export | ONNX/TensorRT | 1 周 | export/verify/build/benchmark 四件套 |
| 02-triton-serving | Triton 多模型服务 | 1 周 | Model Repository + config.pbtxt + perf_analyzer 报告 |
| 03-vllm-llm | vLLM 原理与压测 | 1 周 | OpenAI API 服务 + locust 压测结果 |
| 04-k8s-deploy | K8s GPU 部署 | 1 周 | Helm Chart + manifests + 灰度发布验证 |
| 05-integration | 全链路集成 | 3 天 | docker-compose 一键演示 |
| **合计** | | **约 5 周** | 5 个独立可演示的"面试作品" |

## 面试价值矩阵

| 技术点 | 对应阶段 | 面试高频问题 |
|--------|---------|-------------|
| ONNX 导出/TensorRT 优化 | 01 | 层融合原理、INT8 量化、精度损失控制 |
| Triton 动态批处理 | 02 | 动态/静态批处理对比、instances 调优 |
| PagedAttention/KV Cache | 03 | 显存碎片怎么解决、TTFT 怎么优化 |
| GPU K8s 调度 | 04 | Device Plugin 原理、HPA 冷启动问题 |
| 推理网关设计 | 05 | 多模型路由、健康检查、容量规划 |
