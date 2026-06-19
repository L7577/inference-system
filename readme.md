

---

## 一、容器与虚拟化

### 1. 核心基础概念

- **容器 vs 虚拟机**

  - 虚拟机 (VM): 每个 VM 包含完整 Guest OS，通过 Hypervisor 模拟硬件，隔离性强但资源开销大。
  - 容器: 共享宿主机内核，通过 Namespace (隔离) 和 Cgroups (限制) 实现环境隔离，启动快、体积小。Docker 利用分层镜像 (UnionFS) 实现增量构建。
- **Docker 三要素**

  - 镜像: 只读模板，由 Dockerfile 构建，分层存储。
  - 容器: 镜像的运行实例，可写层叠加在镜像层之上。
  - 仓库: 存放镜像的位置 (Docker Hub / 私有 Harbor)。
- **Kubernetes 基础架构**

  - 控制平面组件: API Server (唯一入口)、etcd (状态存储)、Scheduler (调度 Pod)、Controller Manager (维护期望状态)。
  - Node 组件: kubelet (节点代理，负责 Pod 生命周期)、kube-proxy (实现 Service 网络规则)、Container Runtime (如 containerd)。
  - Pod: 最小调度单元，包含一个或多个紧密耦合的容器，共享 IPC、NET、UTS 命名空间及存储卷。Sidecar 模式常用于日志收集、代理等。
  - Service: 为 Pod 提供稳定访问入口，通过 Label Selector 关联后端 Pod。类型 ClusterIP (内部)、NodePort (节点端口)、LoadBalancer (云负载均衡)。kube-proxy 维护 iptables/IPVS 规则实现转发。
  - 网络 (CNI): 要求所有 Pod 跨节点直接通信，无需 NAT。常用插件 Calico (BGP/IPIP) 或 Flannel (VXLAN)。
  - 存储: Volume → 临时/宿主机目录；PersistentVolume (PV) + PersistentVolumeClaim (PVC) 抽象存储资源；StorageClass 动态供给；CSI 驱动对接外部存储。
  - 安全机制:
    - RBAC: 权限控制，用 Role/RoleBinding (命名空间) 或 ClusterRole/ClusterRoleBinding (集群级) 定义谁 (Subject) 能对什么 (Resource) 做什么 (Verb)。
    - Pod 安全: Pod Security Admission (PSA) 实施 baseline/restricted 标准，禁止特权容器、限制 capabilities 等。
    - NetworkPolicy: 作用于 Pod 的防火墙规则，控制入站/出站流量 (需 CNI 支持，如 Calico)。

### 2. GPU 共享与细粒度切分：HAMi 与 DRA

- **HAMi (异构算力虚拟化中间件)**

  - 核心作用: 在 Kubernetes 中实现 GPU 显存和计算单元的硬隔离，让多个容器共享一张 GPU。
  - 原理: 并非硬件虚拟化 (非 MIG)，而是基于“劫持”机制。
    - 部署设备插件和调度器扩展 (Scheduler Extender)，向 kubelet 上报“虚拟”GPU 资源。
    - 容器启动时注入环境变量 (如 `CUDA_DEVICE_MEMORY_LIMIT`, `CUDA_DEVICE_SM_LIMIT`)，配合预加载库 `libvgpu.so`，该库拦截 CUDA API 调用，强制限制显存申请和 SM 使用率，从而实现显存隔离与算力隔离。
  - 操作指南: 部署 HAMi 组件 → 在 Pod annotation 中指定 `hami.io/vgpu-devices-to-allocate` 和显存/核心限制 → 调度到有足够“虚拟 GPU”的节点。
- **DRA (Dynamic Resource Allocation，动态资源分配)**

  - Kubernetes 1.26+ 特性，用于分配“复杂”设备 (如 GPU、FPGA)，取代传统 Device Plugin 的静态分配局限。
  - 基本概念:
    - ResourceClaim: 用户申请资源的对象，描述需要什么资源。
    - ResourceClaimTemplate: 类似 PVC 模板，用于 StatefulSet 等需要为每个副本生成独立请求。
    - 资源驱动 (Resource Driver): 由厂商实现，负责创建具体资源并按需配置。
  - 工作流: 用户创建 ResourceClaim → 调度器延迟调度，待驱动分配完成并留下结构化参数 → Pod 引用该 Claim，kubelet 根据参数准备容器。
  - 与 GPU 结合: 可实现“先全配再选择”或“部分分配”，比如为 Pod 请求一张具有特定显存上限的 GPU，驱动动态配置，避免传统 Device Plugin “整卡分配”的粗粒度。

### 3. 面试常见追问

- “Pod 网络如何跨节点通信？”→ 通过 CNI 插件构建 overlay 网络，例如 Flannel 的 VXLAN 模式会将原始包封装进 UDP 再通过宿主机路由。
- “Service 负载均衡原理？”→ kube-proxy 监听 Service/Endpoints 变化，写入 iptables 规则 (随机概率匹配) 或 IPVS (支持更多算法)。
- “如何限制容器的 GPU 显存使用？”→ 可借助 HAMi 环境变量与劫持库，或使用 NVIDIA MIG (硬件分区，A100/A30 等)，或 vGPU 方案。
- “DRA 与 Device Plugin 区别？”
  → Device Plugin 仅能上报数量，分配整设备；DRA 允许驱动自定义参数，支持细粒度配置和动态参数化，实现“请求一部分能力”。

---

## 二、模型部署

### 1. 基本概念与导出

- **PyTorch 模型导出**

  - **TorchScript**: 将 Python 模型转为可优化的中间表示，支持保存/加载。
    - `torch.jit.trace()`: 追踪输入流，适合静态图。
    - `torch.jit.script()`: 解析 Python 代码，支持控制流，但要求代码符合 TorchScript 语法。
  - **ONNX 导出**: `torch.onnx.export(model, dummy_input, "model.onnx")`，将模型转化为开放格式 ONNX，可与多个推理引擎互通。
- **TensorFlow 模型**

  - SavedModel 格式: 包含计算图和变量，可直接用 TF Serving 部署。
  - 也可转为 ONNX (通过 tf2onnx)。

### 2. 推理加速引擎

- **TensorRT**

  - Nvidia 提供的高性能深度学习推理优化器。
  - 核心优化:
    1) **层融合** (Layer Fusion): 将卷积、偏置、激活合并为一个内核，减少内存往返。
    2) **精度校准**: 支持 FP32、FP16、INT8 (需要校准数据集)。INT8 大幅提升吞吐，需验证精度损失。
    3) **内核自动调优**: 针对特定 GPU 架构选择最优实现。
  - 工作流程: 导入 ONNX / TorchScript → 构建序列化 Engine → 运行时推理。
- **ONNX Runtime**

  - 跨平台、跨硬件推理加速引擎，不限于 Nvidia。
  - 支持执行提供者 (Execution Provider): CPU, CUDA, TensorRT, OpenVINO 等。若指定 TensorRT EP，自动调用 TensorRT 进行子图优化，可同时利用 ORT 图优化与 TRT 后端，获得更强性能。
  - 常见做法: 先用 `onnxruntime-gpu` (CUDA EP) 快速验证，再配置 TensorRT EP 追求极致延迟/吞吐。

### 3. Triton Inference Server

- 英伟达开源的模型服务框架，支持多框架、多模型并发、动态批处理。
- 核心概念:
  - **模型仓库** (Model Repository): 按目录组织，每个模型包含版本目录和 config.pbtxt 配置文件。
  - **config.pbtxt**: 指定平台 (tensorrt_plan, onnxruntime_onnx 等)、最大批处理大小、输入输出维度、动态批处理策略、实例组 (Instance Group) 指定 GPU/CPU 实例数。
  - **动态批处理** (Dynamic Batching): 服务器等待一个短时间窗口，将到达的独立请求合并成批次，提高 GPU 利用率。
  - **并发模型执行** (Concurrent Model Execution): 可同时加载同一模型的多个实例，处理并行请求。
  - **Model Analyzer**: 自动搜索最佳配置 (实例数、批处理大小)。
- 高并发构建: 使用 perf_analyzer 压测，调整实例组和动态批处理参数，利用 GPU MIG/Time-slicing 或 HAMi 实现多服务共享 GPU。

### 4. 操作示例

1. PyTorch 导出 ONNX，并用 `trtexec` 构建 TensorRT 引擎:`trtexec --onnx=model.onnx --saveEngine=model.plan --fp16`
2. 准备 Triton 模型仓库，配置 config.pbtxt 使用 tensorrt，启动容器:`nvcr.io/nvidia/tritonserver:23.10-py3`
3. 客户端通过 HTTP/gRPC 发送请求，Triton 自动批处理并返回结果。

### 5. 面试追问

- “TensorRT INT8 量化如何保证精度？” → 需要提供校准数据集，TensorRT 运行 FP32 推理收集激活分布，确定动态范围，尽量减小量化误差，最终还需在验证集上评估。
- “为什么用 Triton 而不用直接用 Flask 封装模型？” → 动态批处理、并发模型执行、多框架支持、模型版本管理、标准的健康检查和度量指标，适合生产环境高吞吐。
- “ONNX Runtime 的 TensorRT EP 与直接使用 TensorRT 有何区别？” → ORT 可进行额外的通用图优化，且允许模型部分算子回退到 CUDA 执行，提升兼容性，但可能引入额外开销。

---

## 三、监控与告警

### 1. 基础概念

- **Prometheus 架构**

  - 基于 Pull 模型，Prometheus Server 从配置的 Targets 拉取 Metrics (HTTP `/metrics` 端点)。
  - **Exporter**: 将非 Prometheus 格式指标转为标准格式，如 Node Exporter (主机), DCGM Exporter (NVIDIA GPU)。
  - **PromQL**: 查询语言，如 `rate(node_cpu_seconds_total[5m])` 计算 CPU 使用率。
  - 适合短期存储，通常搭配 Thanos/Cortex 做长期存储。
- **Grafana**

  - 可视化平台，数据源绑定 Prometheus，通过 Dashboard 展示图表，支持模板变量。
- **Alertmanager**

  - 接收 Prometheus 推送的告警，进行分组、抑制、静默，再路由到通知渠道 (企业微信、邮件等)。
  - 抑制规则可防止告警风暴: 如果机器宕机，抑制该机器上的服务告警。
- **GPU 指标采集**

  - NVIDIA DCGM (Data Center GPU Manager) 提供 GPU 遥测数据。部署 `dcgm-exporter` 容器 (DaemonSet)，将 GPU 利用率、显存、温度、功耗等转为 Prometheus 指标。
  - Grafana 可导入 NVIDIA DCGM Dashboard (如 ID: 12239) 快速可视化。

### 2. 操作指南

- 部署 Prometheus (可用 Operator)，添加 ServiceMonitor 抓取 dcgm-exporter。
- 编写告警规则:
  ```yaml
  - alert: GpuMemoryHigh
    expr: DCGM_FI_DEV_FB_USED / DCGM_FI_DEV_FB_TOTAL > 0.85
    for: 5m
    annotations:
      summary: "GPU显存使用率超过85%"
  ```
- 配置 Alertmanager 路由，通过 Webhook 发送到钉钉/飞书。

### 3. 面试追问

- “Prometheus pull 模型优点？” → 服务发现统一控制，不需要应用主动上报，可健康检查，可直接在 Prometheus 机器上验证 metric 正确性。
- “如何处理高基数 (high cardinality) 问题？” → 避免在指标标签中使用用户 ID、电子邮件等；使用 relabel_config 删除不必要的标签；考虑使用 recorder rules 预聚合。
- “告警抑制怎么配置？” → Alertmanager 的 `inhibit_rules`，例如 `severity: critical` 会抑制同 `alertname` 的 `severity: warning`。

---

## 四、自动化与 IaC

### 1. 基础概念

- **IaC (基础设施即代码)**用描述性代码定义和管理基础设施，实现版本控制、一致性、快速恢复。工具分为:

  - 配置管理: Ansible, Chef, Puppet (侧重软件安装、配置文件)
  - 资源编排: Terraform, CloudFormation (侧重资源创建)
- **Ansible 核心**

  - 无代理架构，通过 SSH 连接远程主机。
  - 组件:
    - **Inventory**: 主机清单，可分组。
    - **Playbook**: YAML 编排任务，包含多个 Play，每个 Play 映射一组主机和任务。
    - **Module**: 执行单元，如 `copy`、`template`、`command`、`apt`，保证幂等。
    - **Variables 与 Facts**: 变量可来自 Inventory、Playbook，事实是自动采集的远程主机信息。
  - 幂等性: 多次执行 Playbook，只有未达到期望状态时才执行变更操作。

### 2. 操作示例

- 编写一个 Playbook 部署 GPU 节点环境: 安装 Docker、NVIDIA Container Toolkit、kubeadm 依赖。
- 使用 `ansible-vault encrypt` 保护密钥。
- 在 CI/CD 中调用 `ansible-playbook` 实现自动部署。

### 3. 面试追问

- “Ansible 和 Terraform 区别？” → Ansible 侧重配置管理，通常是 mutable 基础设施；Terraform 声明资源状态，维持 desired state，更适合创建 immutable 资源。实际中可结合：Terraform 创建机器，Ansible 配置机器。
- “如何保证 Playbook 幂等性？” → 使用核心模块而非直接 command/shell，模块会先检查状态。例如 `apt: name=docker-ce state=present` 会先检查包是否已安装。
- “Ansible 如何加速执行？” → 启用 `pipelining` (减少 SSH 连接)，使用 `async` 并行任务，增加 forks 并发度，使用 Mitogen 插件。

---

## 五、编程与脚本

### 1. 基础概念与场景

- **Python 运维工具开发**

  - 使用 `subprocess` 调用系统命令；`paramiko` 或 `fabric` 实现远程 SSH；`psutil` 获取系统信息。
  - 构建 CLI 工具: `argparse` (标准库) 或 `Click` (更优雅)，打包成可执行命令。
  - 数据处理: `pandas` 分析日志 CSV，`matplotlib` 生成图表。
  - 压测脚本: 可用 `aiohttp`/`requests` + 多线程并发调用 Triton 推理 API，统计延迟分位数。也可结合 `locust` 自定义用户行为。
- **Shell 脚本**

  - 用于胶水任务: 批量重命名、文件操作、环境准备。
  - 常用: 控制流 `if/for`，`trap` 捕获退出信号清理资源，`set -euo pipefail` 增强健壮性。

### 2. 操作示例 (压测脚本)

```python
import concurrent.futures, requests, time, numpy as np
def request_inference():
    resp = requests.post(url, json=data)
    return resp.elapsed.total_seconds()
with concurrent.futures.ThreadPoolExecutor(max_workers=32) as executor:
    latencies = list(executor.map(lambda _: request_inference(), range(1000)))
print(f"P50: {np.percentile(latencies, 50)}, P99: {np.percentile(latencies, 99)}")
```

### 3. 面试追问

- “如何保证脚本异常处理完善？” → try/except 捕获关键异常，重试机制，日志记录，超时设置。
- “Shell 脚本 `set -e` 作用？” → 任何命令返回非零立即退出，避免错误传播。

---

## 六、全栈开发（辅助）

### 1. 基础概念

- **Vue 3**

  - 组合式 API (`setup()`) 替代 Options API，`ref` / `reactive` 声明响应式数据。
  - 组件通信: props 下传，emits 上抛，provide/inject 跨层级，Pinia 状态管理。
  - 构建工具: Vite 提供快速冷启动和 HMR。
- **Node.js 后端**

  - 常用框架 Express / Koa，RESTful 接口设计，JWT 身份认证 (jsonwebtoken 库)。
  - 访问数据库: 使用 ORM (如 Prisma) 或查询构建器。
- **容器化部署**

  - 多阶段 Docker 构建: 第一阶段编译前端静态文件 (node 镜像)，第二阶段使用 nginx 镜像仅复制 dist；Node.js 后端同理，第一阶段安装依赖，第二阶段仅复制运行时。
  - 使用 Docker Compose 编排前端+后端+数据库，或编写 K8s 资源文件部署。

### 2. 操作示例 (部署模式)

- 前端 `Dockerfile`:
  ```dockerfile
  FROM node:18 AS build
  WORKDIR /app
  COPY package*.json ./
  RUN npm ci
  COPY . .
  RUN npm run build

  FROM nginx:alpine
  COPY --from=build /app/dist /usr/share/nginx/html
  ```
- 将镜像推送到仓库，用 Kubernetes Deployment + Service + Ingress 暴露服务。

### 3. 面试追问

- “Vue 3 响应式原理简释？” → 基于 Proxy 代理对象，在 get 中跟踪依赖，set 中触发更新，比 Vue 2 的 `Object.defineProperty` 能侦测数组索引和新增属性。
- “如何优化镜像大小？” → 多阶段构建、使用 alpine 基础镜像、清除缓存、合并 RUN 命令减少层数。

---


## 第二阶段：系统设计与工程实践基础（详细展开）

这一阶段的目标是：**写出稳定、可调试、可扩展的后台系统**，熟练使用 Linux 生态工具，理解分布式系统的基本设计模式。

### 2.1 Linux 环境与工具链（从熟练到精通）

| 模块                 | 具体内容                                                                                     | 掌握程度                  |
| -------------------- | -------------------------------------------------------------------------------------------- | ------------------------- |
| **Shell 编程** | bash 变量、条件判断、循环、函数、管道、重定向、进程替换                                      | 能编写 50+ 行的自动化脚本 |
| **文本处理**   | `grep` (正则), `sed` (流编辑), `awk` (列处理), `sort`, `uniq`, `cut`, `tr`     | 能快速从日志中提取指标    |
| **进程管理**   | `ps`, `pstree`, `kill`, `jobs`, `nohup`, `systemd` 单元文件                      | 能解释孤儿/僵尸进程       |
| **网络诊断**   | `ss`/`netstat`, `ip`, `ping`, `traceroute`, `dig`, `nslookup`                  | 能判断端口监听状态和路由  |
| **系统监控**   | `top` (理解 CPU 各指标: us, sy, wa, hi, si, st), `htop`, `dstat`, `iotop`, `nload` | 能定位 CPU/内存/IO 瓶颈   |

**实践项目**：写一个 bash 脚本，定时检查某 GPU 进程的显存占用，若超过阈值则自动重启该进程并发送告警到 Telegram。

### 2.2 性能分析工具（进阶版）

| 工具           | 用途                        | 关键命令示例                                                        |
| -------------- | --------------------------- | ------------------------------------------------------------------- |
| `perf`       | CPU 性能剖析（采样）        | `perf top -g -p <pid>`，`perf record -e cycles -ag -- sleep 10` |
| `strace`     | 系统调用追踪                | `strace -c -p <pid>` 统计系统调用耗时                             |
| `ltrace`     | 库函数调用追踪              | `ltrace -e malloc+free ./program`                                 |
| `valgrind`   | 内存泄漏检测                | `valgrind --leak-check=full ./program`                            |
| `gdb`        | 运行时调试                  | `gdb attach <pid>`，`bt`，`info threads`                      |
| `py-spy`     | Python 程序采样（无需重启） | `py-spy top --pid <pid>`                                          |
| `flamegraph` | 生成火焰图                  | `perf script \| stackcollapse-perf.pl \| flamegraph.pl > flame.svg` |

**关键理解**：绝大多数性能问题都可以通过 **perf + 火焰图** 定位到函数级。

### 2.3 构建与调试工具

| 工具                        | 应用场景       | 学习要点                                                |
| --------------------------- | -------------- | ------------------------------------------------------- |
| `Make`/`CMake`          | C/C++ 项目构建 | 编写 CMakeLists.txt，管理第三方依赖，区分 Debug/Release |
| `gdb` / `lldb`          | C/C++ 调试     | 设置断点、查看内存、反汇编、条件断点、core dump 分析    |
| `asan` (AddressSanitizer) | 内存错误检测   | `g++ -fsanitize=address -g` 编译，捕获 use-after-free |
| `tsan` (ThreadSanitizer)  | 数据竞争检测   | 多线程程序必备                                          |

**实践项目**：下载一个开源 C 项目（如 Redis），用 CMake 重构其构建过程，然后用 asan+tsan 找出隐藏的内存/并发问题（如果没有，自己构造一个）。

### 2.4 分布式系统核心模式

这里不需要手写 Paxos，但必须理解以下概念并能在系统设计中应用：

| 模式                 | 核心思想                             | AI Infra 中的例子                          |
| -------------------- | ------------------------------------ | ------------------------------------------ |
| **重试与退避** | 临时故障时自动重试，指数退避防止雪崩 | 训练任务读取对象存储时遇到 throttling      |
| **超时与熔断** | 下游服务过慢则快速失败，避免资源耗尽 | 推理服务调用多个模型副本，某副本卡死则熔断 |
| **负载均衡**   | 将请求分散到多个后端                 | vLLM 推理网关轮询多个 worker               |
| **幂等性**     | 重复执行同一操作结果相同             | 训练 checkpoint 上传，重复上传不损坏数据   |
| **共识与选主** | 多节点中选举一个 leader 执行任务     | Kubeflow 的调度器选主，etcd 实现           |
| **分区与复制** | 拆分数据并多副本存储                 | 模型参数在多个 GPU 间划分（张量并行）      |

**必须阅读的经典论文**（了解核心思想，不必通读代码）：

- 《Fallacies of Distributed Computing》（分布式计算的八大误解）
- 《Designing Data-Intensive Applications》书中的第 5-9 章（分区、复制、事务、一致性）

### 2.5 存储系统基础

AI Infra 中主要打交道的是 **对象存储** (S3) 和 **并行文件系统** (Lustre/GPUDirect Storage)。

| 存储类型              | 访问接口                | 特点                   | AI 场景            |
| --------------------- | ----------------------- | ---------------------- | ------------------ |
| 块存储 (EBS)          | `/dev/vdX`            | 低延迟，单挂载         | 操作系统盘         |
| 文件存储 (NFS)        | POSIX (open/read/write) | 多节点共享，但有锁开销 | 小规模数据共享     |
| 对象存储 (S3)         | HTTP REST (GET/PUT)     | 无限容量，延迟高       | 数据集、模型备份   |
| 并行文件系统 (Lustre) | POSIX + 分布式锁优化    | 高吞吐，适合 HPC       | 大规模训练数据加载 |

**关键技能**：

- 使用 `s3cmd` 或 `boto3` 操作 S3，理解分段上传 (multipart upload)
- 在 Linux 上挂载 NFS 并测试性能 (`fio`)
- 理解 **POSIX 语义在分布式下的代价**：为什么 `ls -l` 在大目录下很慢？因为要获取每个文件的元数据。

**实践项目**：用 `minio` 搭建本地 S3 服务，写一个 Python 脚本实现断点续传下载大文件（5GB），并使用 ETag 验证完整性。

---

## 第三阶段：AI Infra 核心领域（详细展开）

### 3.1 异构计算与 GPU 编程

这是 AI Infra 的硬通货，学习曲线较陡，但掌握后竞争力极强。

#### 3.1.1 GPU 架构基础（NVIDIA 为主）

| 概念                                    | 解释                                          | 对性能的影响                            |
| --------------------------------------- | --------------------------------------------- | --------------------------------------- |
| **SM** (Streaming Multiprocessor) | 执行单元，包含多个 CUDA Core + Tensor Core    | SM 数量决定并行度                       |
| **Warp**                          | 32 个线程一组，以锁步执行                     | 分支发散会导致串行化                    |
| **Thread Block**                  | 在同一个 SM 上执行的线程组                    | 共享内存 (Shared Memory) 作用域为 Block |
| **Grid**                          | 所有 Block 的集合                             | 覆盖整个问题规模                        |
| **Global Memory**                 | 显存 (HBM/GDDR)                               | 访问延迟 ~400 周期，需要合并访问        |
| **Shared Memory**                 | 片上 SRAM（几十 KB 每 SM）                    | 延迟 ~30 周期，手动管理                 |
| **Register File**                 | 每个线程私有的寄存器                          | 溢出到 Local Memory 会变慢              |
| **Tensor Core**                   | 专门加速矩阵乘加的硬件单元 (FP16, BF16, INT8) | 吞吐是 CUDA Core 的 8-16 倍             |

**必读材料**：NVIDIA 官方 《CUDA C++ Programming Guide》 的第 2 章 (Programming Model) 和 第 5 章 (Performance Guidelines)。

#### 3.1.2 CUDA 编程基础

**学习路径** (由易到难)：

1. **向量加法**：学习 kernel 编写，理解 `<<<grid, block>>>` 语法，处理不等分数据。
2. **共享内存优化**：实现矩阵转置，对比使用共享内存 tile 前后的带宽。
3. **Stream 与并发**：用多个 CUDA Stream 将数据传输和 kernel 执行 overlap。
4. **原子操作**：实现直方图统计，理解 `atomicAdd` 的吞吐限制。
5. **动态并行**：在 kernel 中启动子 kernel（用于递归或不规则任务）。

**推荐实践**：手写一个 FP16 矩阵乘法的 kernel，使用 Tensor Core (通过 `wmma` 或 `mma` 内建函数)，并与 cuBLAS 对比精度和性能。

#### 3.1.3 关键库与工具

| 库          | 用途                              | 何时需要深入源码                                              |
| ----------- | --------------------------------- | ------------------------------------------------------------- |
| `cuBLAS`  | 基础线性代数 (GEMM)               | 通常只需调用，但需了解布局 (行主序/列主序) 对性能的影响       |
| `cuDNN`   | 深度学习原语 (卷积、激活、归一化) | 融合算子时选择算法 (`cudnnFindConvolutionForwardAlgorithm`) |
| `NCCL`    | 多 GPU 通信 (All-Reduce 等)       | 调试通信瓶颈时需理解其拓扑检测和算法选择                      |
| `CUTLASS` | 模板化 GEMM/Conv 实现             | 编写高性能自定义算子时参考                                    |

**工具**：

- `nvidia-smi`：查看显存、温度、功耗、GPU 利用率。
- `nsys` (NVIDIA Nsight Systems)：分析 kernel 执行、内存传输、CPU/GPU 同步。
- `nvprof` / `ncu` (Nsight Compute)：逐 kernel 分析指令停顿、缓存命中率。

**实践项目**：用 `torch.profiler` 分析一个 BERT 模型的前向传播，找出占用时间最多的 kernel，然后尝试用 `torch.compile` 或手写融合 kernel 优化它。

### 3.2 深度学习框架与编译器

#### 3.2.1 PyTorch 内部原理

| 组件                    | 作用                                             | 关键源码文件 (PyTorch)                    |
| ----------------------- | ------------------------------------------------ | ----------------------------------------- |
| **Tensor**        | 存储数据和元数据（shape, stride, dtype, device） | `c10/core/TensorImpl.h`                 |
| **Autograd**      | 自动微分，构建计算图并反向传播                   | `torch/csrc/autograd/engine.cpp`        |
| **DDP**           | 分布式数据并行，利用 NCCL 同步梯度               | `torch/distributed/distributed_c10d.py` |
| **torch.compile** | 图捕获 + 编译优化 (TorchInductor)                | `torch/_inductor/`                      |

**关键理解**：

- `out = a + b` 在 PyTorch 中会产生一个 `Add` 节点，延迟执行（动态图）。
- DDP 在 `backward()` 中自动插入 `all_reduce` 钩子，可以用 `register_comm_hook` 自定义通信与压缩。

**实践项目**：实现一个自定义 autograd Function（比如 `my_tanh`），然后用 `torch.profiler` 确认它的前向后向被正确调用。

#### 3.2.2 推理引擎与 ONNX

| 引擎                   | 特点                                            | 适用场景                 |
| ---------------------- | ----------------------------------------------- | ------------------------ |
| **ONNX Runtime** | 通用，支持多种硬件 (CPU/CUDA/OpenVINO/TensorRT) | 快速部署，不追求极致性能 |
| **TensorRT**     | NVIDIA 专用，算子融合、精度校准 (INT8/FP8)      | 对延迟/吞吐要求高的推理  |
| **OpenVINO**     | Intel CPU/GPU/VPU 优化                          | 边缘设备                 |
| **TFLite**       | 移动端/嵌入式                                   | 手机端模型               |

**工作流**：PyTorch → torch.onnx.export → ONNX → (simplifier) → TensorRT → .engine 文件。

**实践项目**：把一个 Stable Diffusion 的 UNet 导出为 ONNX，并用 TensorRT 优化，对比原始 PyTorch 的速度提升（目标：2-3 倍）。

#### 3.2.3 MLIR / TVM 基础（进阶）

- **MLIR** (Multi-Level Intermediate Representation)：将不同框架的算子映射到不同硬件的多级 IR。
- **TVM**：自动生成张量程序，使用 Ansor 搜索最优调度。
- **学习目标**：理解什么是“算子融合”（将 `conv + relu + add` 融合成一个 kernel），为什么能减少显存读写。

**实践项目**：用 TVM 为 CPU 编写一个自定义算子的 schedule，利用向量化和循环重排优化。

### 3.3 分布式训练系统

这是训练大模型的 **必考** 内容。

#### 3.3.1 并行策略详解

| 策略                      | 原理                                     | 通信模式           | 显存占用               |
| ------------------------- | ---------------------------------------- | ------------------ | ---------------------- |
| **数据并行 (DP)**   | 每张卡持有完整模型，处理不同 batch 数据  | All-Reduce 梯度    | 高（每卡拷贝模型）     |
| **张量并行 (TP)**   | 将一个算子（如线性层）的权重切分到多卡   | All-Reduce 激活    | 低（每卡持有部分权重） |
| **流水线并行 (PP)** | 按层切分，不同卡负责不同层               | 点对点（激活传递） | 中等（每卡部分层）     |
| **序列并行 (SP)**   | 长序列沿序列维度切分（用于 Transformer） | All-Gather 激活    | 解决长上下文显存       |

**混合并行 (3D)**：DP + TP + PP 一起使用，例如 64 卡训练：TP=2, PP=8, DP=4。

#### 3.3.2 通信原语与 NCCL

| 原语                     | 含义                              | AI 应用                 |
| ------------------------ | --------------------------------- | ----------------------- |
| **Broadcast**      | 1 → N                            | 模型参数初始化          |
| **All-Reduce**     | 所有节点求和/平均后分发给所有节点 | 梯度同步                |
| **All-Gather**     | 每个节点收集所有节点的数据        | 序列并行中的激活拼接    |
| **Reduce-Scatter** | 先局部归约再分散                  | ZeRO 中分割优化器状态   |
| **All-to-All**     | 每个节点向所有节点发送不同数据    | MoE (混合专家模型) 门控 |

**学习资源**：NCCL 官方文档中的 `nccl-tests`，跑通 `all_reduce_perf` 并理解带宽和延迟。

#### 3.3.3 ZeRO 与 FSDP

| ZeRO 阶段        | 分割内容                                  | 显存节省        | 通信增加                         |
| ---------------- | ----------------------------------------- | --------------- | -------------------------------- |
| **ZeRO-1** | 优化器状态 (Adam 的 momentum 和 variance) | 4x (以 64 卡计) | 与 DP 相同                       |
| **ZeRO-2** | + 梯度                                    | 8x              | 略高于 DP                        |
| **ZeRO-3** | + 模型参数                                | 64x             | 明显增加（参数 on-the-fly 重算） |

**FSDP** (PyTorch Fully Sharded Data Parallel) 是 ZeRO-3 的实现，其关键是 `shard` 参数、前向收集、后向释放。

**实践项目**：在 2 卡 GPU 上训练一个 1B 模型，分别使用 DDP 和 FSDP，监控显存占用和训练吞吐。

#### 3.3.4 弹性训练与容错

- 关键框架：`torch.distributed.elastic`，`Ray Train`。
- 技术点：周期性 checkpoint，节点加入/退出时的重新平衡 (rendezvous 机制)。

### 3.4 模型推理与服务

推理系统关注 **低延迟**、**高吞吐**、**低成本**。

#### 3.4.1 服务框架对比

| 框架                                      | 核心技术                            | 适用场景                        |
| ----------------------------------------- | ----------------------------------- | ------------------------------- |
| **vLLM**                            | PagedAttention、连续批处理          | LLM 在线服务 (吞吐比 HF 高 20x) |
| **TensorRT-LLM**                    | In-flight batching、量化 (FP8/INT4) | NVIDIA 卡上极致性能             |
| **TGI** (Text Generation Inference) | 令牌级流式、动态批处理              | 配合 HuggingFace 生态           |
| **DeepSpeed-MII**                   | 多卡张量并行推理                    | 超大模型（> 70B）               |

#### 3.4.2 核心优化技术详解

| 技术                     | 原理                                                            | 收益                    |
| ------------------------ | --------------------------------------------------------------- | ----------------------- |
| **连续批处理**     | 不等待一个请求完成，有新请求到达时插入正在运行的 batch 空闲槽位 | 吞吐提升 2-5 倍         |
| **PagedAttention** | 将 KV Cache 分页管理，消除内部碎片                              | 显存浪费从 60% 降至 10% |
| **KV Cache**       | 缓存之前 token 的 key/value 向量，避免重复计算                  | 解码阶段计算量减少 80%  |
| **投机性解码**     | 用小模型快速生成若干 token，大模型验证                          | 延迟降低 2-3 倍         |

**实践项目**：用 vLLM 部署 Llama 3 8B 模型，开启连续批处理，用 `wrk` 或 `locust` 压测，画出吞吐 vs 延迟曲线。

#### 3.4.3 容器化与 Kubernetes

AI Infra 工程师需要 **至少会写 Dockerfile 和 Helm Chart**，理解 K8s 的：

- **GPU 调度**：`nvidia.com/gpu` 资源，`device-plugin`。
- **亲和性**：nodeSelector / affinity / tolerations 确保 Pod 跑在有 GPU 的节点上。
- **HPA** (Horizontal Pod Autoscaler)：基于请求队列长度或 GPU 利用率自动扩缩容。
- **网络模式**：HostNetwork 用于 RDMA，Service 类型 (ClusterIP/LoadBalancer)。

**实践项目**：将一个 vLLM 服务打包成 Docker 镜像，使用 Deployment 部署到 minikube，配置 Service 暴露端口，并写一个 ConfigMap 存储模型路径。

### 3.5 AI 工作流与编排

- **Kubeflow**：K8s 原生 ML 平台，提供 Pipeline、Training Operator、KFServing。
- **Argo Workflows**：容器化工作流引擎，适合编写复杂的 DAG（数据预处理 -> 训练 -> 评估 -> 部署）。
- **MLflow**：实验跟踪 (记录超参数、指标、模型 artifact)、模型注册表。

**实践项目**：使用 MLflow 记录一次 PyTorch 训练的所有超参数和损失曲线，然后将最佳模型注册到 Model Registry，并用 MLflow 的 serving 功能部署。

---

## 学习资源与行动路线图（第三阶段聚焦）

| 阶段                | 重点学习资源                                                             | 建议时长 |
| ------------------- | ------------------------------------------------------------------------ | -------- |
| 第三阶段前置（GPU） | NVIDIA 《CUDA Programming Guide》前 5 章 + 完成向量加法/矩阵乘法 kernel  | 3 周     |
| 分布式训练          | DeepSpeed 官方教程 + PyTorch 分布式教程                                  | 4 周     |
| 推理系统            | vLLM 论文 + 代码走读 (重点看 `scheduler.py` 和 `paged_attention.py`) | 3 周     |
| 框架与编译器        | TVM 快速入门教程 +`torch.compile` 内部实现解析                         | 4 周     |
| 综合项目            | 复现一个 7B 模型的 LoRA 微调 + 部署为在线服务（全部自动化在 K8s 上）     | 6 周     |

**最后叮嘱**：第三阶段的每个子领域都可以花几个月深入研究，但作为 AI Infra 通才，你需要 **先了解全貌，再选择一个方向钻深**。推荐首选 **推理系统（vLLM）** 或 **分布式训练（DeepSpeed/FSDP）**，因为这是目前工业界最紧缺的能力。
