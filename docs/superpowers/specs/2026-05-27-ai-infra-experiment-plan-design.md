# AI Infra 实验计划 — 分层递进式

## 背景

基于 `readme.md` 三阶段内容（容器/K8s、GPU共享、模型部署、监控、IaC、编程脚本、全栈；Linux工具链、性能分析、分布式系统、存储；GPU编程、深度学习框架、分布式训练、推理服务），设计一套由易到难的实验计划。

## 约束

- **GPU**: 1× GTX 1050 Ti（4GB 显存，Pascal 架构，无 Tensor Core）
- **方案**: B — 广度优先，每个方向做 1-2 个代表性实验
- **节奏**: 灵活，可全天投入
- **偏好**: 分层递进式（方案二），按难度分三层，每层混合多主题

## 总览

```
Tier 1 (基础功)          Tier 2 (组合技)           Tier 3 (综合实战)
─────────────────────    ─────────────────────     ─────────────────────
① Shell GPU监控脚本  →   ⑦ K8s集群+GPU调度     →   ⑫ CUDA kernel编程
② Docker多阶段构建   →   ⑧ MinIO S3断点续传    →   ⑬ PyTorch内部剖析
③ Python并发压测     →   ⑨ perf+火焰图分析     →   ⑭ K8s生产级推理部署
④ Ansible环境部署    →   ⑩ 分布式模式实现      →   ⑮ DDP/FSDP对比实战
⑤ Prometheus+GPU监控 →   ⑪ Triton模型服务      →   ⑯ vLLM LLM推理服务
⑥ 模型导出→TensorRT
──────────────────────────────────────────────────→
         每个实验 ≈ 2-4小时, 总计 16 个, 约 40-50 小时
```

三层逻辑：
- **Tier 1** — 每个实验只涉及 1 个工具/概念，单文件/单机，写完就跑，几小时内出正反馈
- **Tier 2** — 需要 2-3 个组件配合（比如 K8s=API Server+kubelet+kubectl），做配置和联调
- **Tier 3** — 多个 Tier 1/2 技能自然组合，输出的是生产可用的产物

每个实验包含：目标、涉及技能、关键验证点。

---

## Tier 1：基础功（6 个实验）

### 实验 1：Shell — GPU 进程监控与告警脚本

- **目标**: 写一个 bash 脚本，用 `nvidia-smi` 循环检测 GPU 显存占用，超过阈值自动 kill 进程并告警
- **涉及**: `nvidia-smi` 解析、条件判断 (`if`/`for`)、`trap` 退出信号、`systemd` unit 文件
- **产出**: `gpu-watchdog.service` — 可安装的常驻监控服务
- **验证**: 手动占满显存，确认脚本自动 kill 进程并写入日志

### 实验 2：Docker — 多阶段构建部署 Web 应用

- **目标**: 写 Python Flask/FastAPI 简单 API，用多阶段 Docker 构建：build 阶段装依赖，run 阶段仅复制产物；对比单阶段 vs 多阶段镜像大小
- **涉及**: Dockerfile 指令（FROM/COPY/RUN/WORKDIR/CMD）、层缓存、`.dockerignore`、alpine 基础镜像
- **产出**: 一个 <50MB 的 API 镜像
- **验证**: `docker images` 对比镜像大小，`curl` 验证 API 可用

### 实验 3：Python — 并发推理压测脚本

- **目标**: 写 `concurrent.futures.ThreadPoolExecutor` 并发脚本，对 HTTP 端点发请求，收集延迟，输出 P50/P90/P99 + QPS
- **涉及**: `ThreadPoolExecutor`、`requests.Session` 连接池复用、`numpy.percentile`、超时与重试
- **产出**: `bench.py --url <url> --concurrency 32 --requests 1000` CLI 工具
- **验证**: 对实验 2 的 API 跑压测，输出分位数报告

### 实验 4：Ansible — GPU 节点环境部署 Playbook

- **目标**: 写 playbook 安装 Docker、NVIDIA Container Toolkit、kubeadm 依赖，确保幂等
- **涉及**: inventory、playbook、`ansible.builtin.apt` / `shell` 模块、`ansible_facts`、幂等性
- **产出**: `gpu-node-setup.yml` — 一键部署 GPU 节点环境
- **验证**: 在干净的 Ubuntu VM 上执行两次，第二次应零变更

### 实验 5：Prometheus + Grafana — GPU 指标采集与可视化

- **目标**: 部署 Prometheus（binary）+ dcgm-exporter（Docker），配置抓取 GPU 指标，Grafana 导入 DCGM Dashboard；写一条 PromQL 告警规则（显存 > 85%）
- **涉及**: Prometheus pull 模型、`prometheus.yml`、dcgm-exporter、PromQL、Grafana dashboard 变量
- **产出**: 一套可用的 GPU 监控栈 + 告警规则
- **验证**: 浏览器打开 Grafana，确认 GPU 温度/显存/利用率曲线实时更新

### 实验 6：模型导出 PyTorch → ONNX → TensorRT

- **目标**: 下载 ResNet-18 预训练模型 → `torch.onnx.export` → `onnx.checker` 验证 → `trtexec` 构建 TensorRT FP16 引擎 → 对比 ONNX Runtime (CUDA EP) 延迟
- **涉及**: ONNX 导出、TensorRT 引擎构建、延迟 benchmark
- **产出**: 延迟对比报告（PyTorch vs ONNX Runtime vs TensorRT）
- **验证**: 三者的推理延迟有显著差异（TRT 应最快）

---

## Tier 2：组合技（5 个实验）

### 实验 7：K8s 集群 + GPU 调度

- **目标**: 用 k3s/minikube 起单节点 K8s，部署 `nvidia-device-plugin`，写 Pod 申请 GPU 跑 `nvidia-smi`，理解资源调度
- **涉及**: K8s 控制面、device plugin、`nvidia.com/gpu` 资源、`nodeSelector`/`tolerations`
- **产出**: GPU Pod YAML + 调度策略说明
- **验证**: `kubectl describe node` 看到 GPU 资源，Pod 调度成功并输出 `nvidia-smi`

### 实验 8：MinIO + S3 断点续传

- **目标**: Docker 起 MinIO 模拟 S3，用 `boto3` 实现 5GB 大文件分段上传 + 断点续传 + ETag 校验
- **涉及**: S3 协议、multipart upload、`boto3`、ETag、断点恢复逻辑
- **产出**: `s3_resumable_upload.py` — 支持中断续传的上传工具
- **验证**: 中断后重启上传，最终 ETag 一致，文件 MD5 匹配

### 实验 9：perf + 火焰图性能分析

- **目标**: 写 CPU 密集程序，用 `perf record -g` 采样，生成火焰图 SVG，识别热点函数；对比 `py-spy`
- **涉及**: `perf` 采样、火焰图（FlameGraph 脚本）、`py-spy`、CPU 时间分析
- **产出**: 火焰图 SVG + 热点函数分析报告
- **验证**: 生成火焰图 SVG，能指出前 3 个热点函数并解释原因

### 实验 10：分布式系统模式 — 重试/退避/熔断/负载均衡

- **目标**: 用 Python 实现指数退避重试、熔断器（三态：关闭/打开/半开）、轮询负载均衡；写 mock 不稳定服务逐一对抗
- **涉及**: 指数退避算法、熔断器状态机、轮询 LB、超时处理
- **产出**: `distributed_patterns.py` — 3 个模式可独立测试
- **验证**: 日志输出完整状态转换（熔断 关闭→打开→半开→关闭），各模式对不稳定服务的表现正确

### 实验 11：Triton Inference Server — 模型服务

- **目标**: 实验 6 的 ResNet-18 TensorRT 引擎放入 Triton model repository；写 `config.pbtxt`（tensorrt_plan 平台、动态批处理）；`perf_analyzer` 压测对比 dynamic batching on vs off
- **涉及**: model repository 结构、`config.pbtxt`、dynamic batching、`perf_analyzer`
- **产出**: Triton 模型仓库 + 吞吐对比报告（batching on vs off）
- **验证**: dynamic batching on 时吞吐明显高于 off（同等并发下）

---

## Tier 3：综合实战（5 个实验）

### 实验 12：CUDA Kernel 编程 — 从向量加法到共享内存优化

- **目标**: 写 3 个 kernel：向量加法（入门）、矩阵乘法朴素版（全局内存）、矩阵乘法 tiled 版（共享内存）；用 `nvprof`/`ncu` 分析带宽和 stall；与 cuBLAS 对比
- **涉及**: `<<<grid,block>>>` 配置、shared memory、bank conflict、coalesced access、`nvprof`/`ncu`
- **注**: 1050 Ti 无 Tensor Core，wmma/mma 跳过；聚焦共享内存和合并访问
- **产出**: `matmul.cu` + 性能对比报告（naive vs tiled vs cuBLAS）
- **验证**: tiled 版带宽利用率比朴素版提升 3-5×；能解释 cuBLAS 快一个数量级的原因

### 实验 13：PyTorch 内部原理 — Autograd + Profiler + torch.compile

- **目标**: 实现自定义 `torch.autograd.Function`（如 `my_gelu`）；用 `torch.profiler` + Chrome trace 分析 BERT-tiny 前向/反向，标出最耗时 5 个 kernel；启用 `torch.compile`，观察 graph breaks 和 kernel 融合
- **涉及**: autograd 图构建、`torch.profiler`、`torch.compile`、graph capture
- **产出**: profiler trace 分析报告 + graph breaks 诊断
- **验证**: profiler trace 能解释前向/反向各算子耗时；compile 后 kernel 数量减少

### 实验 14：K8s 生产级推理部署

- **目标**: 把实验 11 的 Triton + ResNet-18 打包成完整 K8s 部署：Deployment（GPU 申请）、Service（ClusterIP）、ConfigMap、Ingress；配置 `livenessProbe`/`readinessProbe`；跑实验 3 的压测脚本验证
- **涉及**: K8s 资源编排、健康检查、Service 暴露、滚动更新
- **产出**: `k8s/` 目录含全部资源 YAML
- **验证**: `kubectl get all` 全部 Running；压测通过；`kubectl delete pod` 后自动重建并恢复服务

### 实验 15：DDP / FSDP 分布式训练对比

- **目标**: 训练 ~30M 参数 Transformer 小模型；DDP 部分单 GPU spawn 2 进程模拟多卡；FSDP 部分单进程 wrapping；`nvidia-smi` 持续记录显存，输出 DDP vs FSDP 峰值对比；阅读 FSDP `_shard_parameters` 源码理解 gather/free 时机
- **涉及**: DDP 启动方式、all-reduce 钩子、FSDP sharding 策略、显存分析
- **产出**: 显存曲线对比图 + DDP/FSDP 代码对比
- **验证**: FSDP 比 DDP 峰值显存低；能口头解释 FSDP 前向 gather / 后向 free 的时序

### 实验 16：vLLM — LLM 推理服务部署与压测

- **目标**: 用 vLLM 部署小模型（SmolLM2-135M 或 Qwen2.5-0.5B，4GB 可跑）；开启连续批处理；对比 vLLM vs 纯 HuggingFace pipeline 的吞吐；代码走读 `scheduler.py`（调度循环）和 `paged_attention.py`（KV Cache 页表管理）
- **涉及**: continuous batching、PagedAttention、KV Cache、调度器设计
- **产出**: 吞吐对比报告 + 调度器/PagedAttention 核心逻辑走读笔记
- **验证**: vLLM 在 32 并发下吞吐明显高于 HF baseline；能口头解释调度器状态机

---

## 决策记录

| 决策 | 结果 |
|------|------|
| 方案 | B — 广度优先 |
| 结构 | 方案二 — 分层递进式 |
| GPU 约束 | 1050 Ti — CUDA 可用，无 Tensor Core，单卡 |
| 覆盖范围 | 三阶段全领域，每领域 1-2 个代表性实验 |
| 总计 | 16 个实验，约 40-50 小时 |
