# AI 推理系统生态全景

> 参考材料。实验以 NVIDIA 技术栈为主线，此处列出其他平台方案供对照。本文档可独立阅读。

---

## 1. 核心概念辨析

在深入生态全景之前，先厘清三个经常被混淆的概念。这是理解本文档的基础。

```
┌──────────────────────────────────────────────────┐
│  服务框架层                                        │
│  Triton / vLLM / SGLang / TGI / KServe            │
│  解决："一万个请求怎么高效排队"                      │
└──────────────────┬───────────────────────────────┘
                   │ 调用
┌──────────────────▼───────────────────────────────┐
│  推理引擎层                                        │
│  TensorRT / MagicMind / TopsInference / ONNX RT    │
│  解决："一次推理怎么在特定硬件上跑到最快"             │
│  → 接收模型（ONNX/TF/PyTorch），输出优化执行代码     │
│  → 对标关系：MagicMind ≈ TensorRT                  │
└──────────────────┬───────────────────────────────┘
                   │ 运行在
┌──────────────────▼───────────────────────────────┐
│  软件工具链 / SDK 层                               │
│  CUDA+cuDNN / CANN / Neuware / TopsRider / MUSA    │
│  解决："如何在特定硬件上编程"                        │
│  → 提供编译器、算子库、运行时、调试工具               │
│  → 引擎依赖工具链，但引擎 ≠ 工具链                   │
└──────────────────┬───────────────────────────────┘
                   │ 驱动
┌──────────────────▼───────────────────────────────┐
│  硬件层                                            │
│  GPU / NPU / TPU / MLU / GCU / DCU / XPU ...       │
└──────────────────────────────────────────────────┘
```

**关键区分**：

- **推理引擎** 是一个特定概念：接收模型文件 → 图优化（算子融合、常量折叠、精度校准）→ 生成特定硬件可执行代码。它的输出是"一个能跑的优化程序"，不是"一套开发工具"。
- **软件工具链** 是更宽的概念：包含编译器、算子加速库、运行时、调试器、profiler 等整套开发环境。推理引擎依赖工具链提供的底层能力，但推理引擎本身是一个独立产品。
- 打个比方：推理引擎是"编译器"（gcc/clang），工具链是"整个 GNU 工具集"（gcc + gdb + make + binutils）。
- 本文档第 4 章列出各厂商的推理引擎时，会同时标注其依赖的工具链，避免混淆。

---

## 2. 硬件层：推理硬件的场景分化

AI 推理的硬件格局已经高度分化。不同场景对功耗、延迟、成本的约束完全不同，因此不存在"一种硬件统治所有场景"。

### 2.1 云端推理硬件

| 厂商      | 芯片/加速卡                    | 推理精度支持               | 互联                   | 定位              |
| --------- | ----------------------------- | ------------------------ | ---------------------- | ----------------- |
| NVIDIA    | H100/H200/B200/B100, L40S/L4   | FP64 → FP4 (NVFP4)       | NVLink/NVSwitch         | 绝对主导          |
| AMD       | MI300X/MI250X                  | FP64 → INT8              | Infinity Fabric         | 主要追赶者        |
| Google    | TPU v5p/v5e, Trillium (v6)     | BF16/INT8                | ICI (片间互联)          | 自研自用 + 云     |
| AWS       | Inferentia2, Trainium2         | FP16/BF16/INT8           | NeuronLink              | 绑定 AWS 生态     |
| Intel     | Gaudi 3                        | FP16/BF16/INT8           | 标准 Ethernet           | 性价比路线        |
| 华为      | Ascend 910B/910C               | FP16/BF16/INT8           | HCCS                    | 国产云端首选      |

**选型要点**：

- NVIDIA B200（Blackwell 架构）引入 **NVFP4**（4-bit 浮点），单卡推理吞吐相比 H100 提升 3-5×，推理成本下降约 15×（SemiAnalysis InferenceMAX 基准，2025）。
- AMD MI300X 配备 192GB HBM3 显存，大模型推理时显存容量有优势。
- Intel Gaudi 3 的 perf/$ 优于 H100/H200，但市场采用率不及预期，销售量疲软。2025 年 Intel 展示了 Gaudi 3 + B200 混合机架方案（Gaudi 3 做 Decode，B200 做 Prefill）。
- Google TPU 和 AWS Inferentia/Trainium 均绑定各自云平台，不独立出售。

### 2.2 边缘/嵌入式推理硬件

| 厂商      | 芯片/模组                           | 算力 (INT8)         | 功耗         | 典型场景             |
| --------- | --------------------------------- | ------------------- | ------------ | -------------------- |
| NVIDIA    | Jetson Orin (AGX/NX/Nano)          | 最高 275 TOPS        | 15–60W       | 自动驾驶、机器人     |
| Intel     | Meteor Lake NPU / Lunar Lake       | ~11 TOPS (NPU)      | 15–28W       | 笔记本端侧 AI        |
| Apple     | Neural Engine (M4/A18)             | ~38 TOPS            | <10W (ANE)   | 消费设备端推理       |
| 华为      | Ascend 310B                        | 22 TOPS             | 8W           | 智能摄像头、边缘网关 |
| 寒武纪    | MLU370-S4                          | 128 TOPS            | 75W          | 边缘服务器           |
| 瑞芯微    | RK3588 (NPU)                       | 6 TOPS              | <10W         | 嵌入式视觉           |

**选型要点**：

- **NPU 是边缘推理的核心趋势**——Apple ANE、Qualcomm Hexagon、Intel NPU、华为达芬奇都是专为推理设计的 ASIC，能效比远超 GPU。
- Jetson Orin 生态最成熟（CUDA 兼容），但单价最高。
- Apple ANE 在消费设备中能效比领先，但绑定 Apple 生态，不可独立使用。

### 2.3 移动端推理硬件

| 厂商      | 芯片                       | AI 加速单元        | 推理框架              |
| --------- | -------------------------- | ----------------- | --------------------- |
| Apple     | A18/M4                     | ANE               | CoreML               |
| Qualcomm  | Snapdragon 8 Gen 4         | Hexagon NPU       | QNN (Qualcomm Neural Network) |
| ARM       | Mali/Immortalis GPU        | —                 | NNAPI, ncnn          |
| 华为      | Kirin 达芬奇 NPU            | 达芬奇 NPU         | HiAI, MNN            |

**选型要点**：

- 移动端竞争逻辑与云端完全不同：比的是**二进制体积（<5MB）**、**内存占用（<500MB）**、**首帧延迟（<50ms）**，而非峰值吞吐。
- ncnn（腾讯）和 MNN（阿里）是中国 App 移动端推理的事实标准。

---

## 3. 模型来源：训练产出物到推理部署

推理部署的起点不是"从头写模型"，而是**训练框架产出的模型文件**。不同训练框架产出的格式不同，导致推理部署的第一道工序就是格式转换。

### 3.1 训练框架 → 推理部署路径

| 训练框架      | 典型产出格式                                     | → 推理部署路径                                                                                              |
| ------------- | ------------------------------------------------ | ----------------------------------------------------------------------------------------------------------- |
| **PyTorch**   | `.pt` / `.pth` (state_dict 或 TorchScript)      | TorchScript → ONNX → TensorRT/ONNX RT；`torch.export` → ExecuTorch（移动端）；`torch.compile` → Inductor（原生） |
| **TensorFlow** | SavedModel / HDF5 / Keras                       | TF Serving（原生）；`tf2onnx` → ONNX → TensorRT/ONNX RT；TFLite（移动端）                                  |
| **JAX**       | 参数 pytree（dict of arrays）                    | JAX → XLA → StableHLO → TensorRT/OpenVINO；JAX → ONNX（通过 jax2onnx）                                    |
| **PaddlePaddle** | 动态图参数 / 静态图模型                         | Paddle Inference / Paddle Lite / Paddle Serving（原生）；Paddle → ONNX                                        |
| **MindSpore** | MindIR (`.mindir`)                               | MindSpore Lite（端侧）/ MindSpore Serving（云侧）；MindIR → ONNX（有限支持）                                  |
| **通用中间格式** | —                                                | **ONNX** 作为跨框架最大公约数，ONNX Runtime 调度多硬件后端                                                    |

### 3.2 ONNX：最大公约数及其代价

ONNX 是推理生态的核心桥接层。不同框架导出到 ONNX，ONNX Runtime 再通过 Execution Provider（EP）机制调度多种硬件后端。

**收益**：

- 一套模型权重，多种硬件可跑（通过 ONNX Runtime 切换 EP）
- 厂商中立，避免框架锁定

**代价**：

- 算子覆盖不完整——不同框架的算子集不重叠，导出时可能遇到算子不支持的问题（需升级 opset、实现自定义算子或回退到框架原生推理）
- 无法充分利用特定硬件特性——ONNX 是"最小公分母"，牺牲了"充分利用特定硬件特性"换取了"到处能跑"
- opset 版本碎片化——旧 opset 语义可能变化，新 opset 可能不向后兼容（本实验使用 `opset_version=17`）

### 3.3 本课程的典型路径

```
PyTorch (.pt)
  │ torch.onnx.export(opset_version=17)
  ▼
ONNX (.onnx)
  │ trtexec / TensorRT Python API
  ▼
TensorRT Engine (.plan / .engine)
  │ Triton Inference Server
  ▼
生产推理服务
```

这就是这套实验 Module 1（模型导出与 TensorRT 优化）的核心流程。无论模型来自哪个训练框架，最终都要落到一个推理引擎上执行——这正是第 4 章的内容。

---

## 4. 推理引擎层

推理引擎是"框架无关"的底层优化器——接收一个 IR（通常是 ONNX 或其变体），输出针对特定硬件的优化执行代码。它回答的核心问题是：**一次推理怎么在特定硬件上跑到最快？**

### 4.1 国际厂商推理引擎

| 推理引擎              | 厂商        | 目标硬件                             | 核心优化技术                                              | 定位                         |
| --------------------- | ----------- | ------------------------------------ | --------------------------------------------------------- | ---------------------------- |
| **TensorRT**          | NVIDIA      | NVIDIA GPU（全系列）                 | 层融合、kernel 自动调优、FP16/INT8/FP8/FP4 量化、稀疏性优化 | NVIDIA GPU 上最强            |
| **ONNX Runtime**      | Microsoft   | CPU + GPU（CUDA/TensorRT/OpenVINO/DirectML EP） | 通用图优化 + 多 EP 后端                                  | 跨平台胶水层                 |
| **OpenVINO**           | Intel       | Intel CPU (x86), Intel GPU (Arc/Flex), Intel NPU | 图优化、INT8 量化、内存池复用                            | Intel 硬件上最强             |
| **MIGraphX**           | AMD         | AMD GPU（ROCm 生态）                 | 图优化、FP16/INT8 量化                                    | AMD GPU 上的 TensorRT 等价物 |
| **CoreML**             | Apple       | ANE + GPU + CPU                      | 模型转换 + ANE 编译器硬件特定优化                         | Apple 设备上最强             |
| **XLA**                | Google      | TPU + GPU + CPU                      | 全图编译（HLO → LLO），算子融合                          | TPU 唯一选择                 |
| **QNN**                | Qualcomm    | Snapdragon（Hexagon DSP + Adreno GPU） | 量化 + 内存池优化                                       | 高通设备官方推理方案         |

**关键认知**：

- **TensorRT 仅在 NVIDIA GPU 上运行**：选择 TensorRT = 选择 NVIDIA 硬件锁定。它是 NVIDIA 的"护城河"，不跨平台。
- **ONNX Runtime 是"瑞士军刀"**：通过 Execution Provider 机制，可调用 TensorRT/OpenVINO/DirectML 等后端。适合跨平台场景，但单硬件性能不如厂商自研引擎。
- **OpenVINO 在 Intel 集显上表现优异**：一台普通笔记本的 Intel Iris Xe GPU 跑 ResNet-50 INT8 可达 200+ FPS，远超预期。
- **TensorRT 引入了 NVFP4**（Blackwell 架构，2024）：几乎无损的 4-bit 精度，推理吞吐提升 3-5×。详见 TensorRT-LLM 部分。

### 4.2 国产厂商推理引擎

每个国产 AI 芯片厂商有三层：**硬件芯片 → 推理引擎 → 软件工具链**。下表以推理引擎为核心组织，这是理解国产生态的关键视角。

| 厂商       | 推理引擎                             | 运行在                          | 依赖的工具链                         | 对标                   |
| ---------- | ------------------------------------ | ------------------------------- | ------------------------------------ | ---------------------- |
| **华为**   | CANN 推理栈 (AscendCL + GE) + MindSpore Lite | Ascend 910B/910C/310B          | CANN（编译器/算子库/运行时）          | TensorRT              |
| **寒武纪** | **MagicMind** + XC-LLM              | 思元 MLU 590/370/270            | Neuware（CNML 图编译 + CNRT 运行时 + BangC 编程语言） | TensorRT              |
| **燧原**   | **TopsInference** + **vLLM-GCU**    | 云燧 GCU S60/i20/T20            | TopsRider 3.x 软件栈（TopsCC 编译器 + ECCL 通信库） | TensorRT + vLLM       |
| **壁仞**   | BIRENSUPA 推理栈                    | BR100/BR104, BR20X (2026)       | BIRENSUPA 平台（BRCC 编译器）        | TensorRT              |
| **昆仑芯** | **vLLM-Kunlun Plugin** + XPU SDK    | P800（XPU-P 架构）              | 百度百舸平台                         | vLLM                  |
| **摩尔线程** | MUSA 推理栈                          | MTT S4000/S80/S3000（MUSA 架构） | MUSA SDK（含 MUSIFY 迁移工具）        | CUDA                  |
| **海光**   | ROCm/HIP 推理 + 自研 DTK             | 深算 DCU 二号/三号 (BW1000)      | DTK (DCU Toolkit, HIP Runtime + ROCm) | ROCm/CUDA             |
| **天数智芯** | 兼容 vLLM / TGI / TensorRT          | 天垓 Gen3（训）+ 智铠 Gen1X（推） | 自研全栈软件套件                     | 通用 GPU（兼容 CUDA/HIP） |

#### 华为 Ascend

国产 AI 芯片的领跑者。芯片为自研达芬奇架构 NPU（910B 云端训练+推理、910C 迭代版、310B 边缘）。核心推理栈基于 **CANN**（AscendCL 运行时 + GE 图编译引擎），端侧使用 **MindSpore Lite**。2025 年 8 月，华为宣布 **CANN 8.0 全面开源**——拆分 30+ 独立代码仓库，成立 16 个 SIG，代码托管于 AtomGit。这是格局级事件：全栈自研的封闭生态首次对外开放。华为的独特优势是形成唯一完整的"芯片→CANN→MindSpore→MindX→ModelZoo"闭环，代价是开发者迁移入此生态的成本较高。

#### 寒武纪 Cambricon

国产 AI 芯片"第一股"。芯片为自研 MLU 架构（思元 590/370/270）。核心推理引擎是 **MagicMind**——**业界首个基于 MLIR 图编译技术达到商业化部署的推理引擎**，直接对标 NVIDIA TensorRT。MagicMind 跨框架支持 TensorFlow/PyTorch/ONNX/Caffe，将模型统一转换为 MagicMind IR 再编译为 MLU 可执行代码，支持 FP32/FP16/BF16/INT16/INT8/INT4 多精度。大模型推理使用 **XC-LLM** 引擎，支持 Qwen/Llama 等主流开源模型在寒武纪加速卡上部署。底层工具链 **Neuware** 包含 CNML 图编译库、CNRT 运行时、BangC 编程语言（类似 CUDA 但有独立编译工具链，迁移成本中等）。MagicMind 与 Neuware 的关系：MagicMind 是推理引擎（产品级），Neuware 是工具箱（开发者平台）。

#### 燧原 Enflame

腾讯重点投资的 AI 芯片公司。芯片为自研 GCU 架构（云燧 S60 推理、T20/T21 训练、i20 推理）。通用推理引擎为 **TopsInference**（基于 ONNX 生态，支持 INT8 量化校准和动态批处理），LLM 推理引擎为 **vLLM-GCU**（已开源，基于 vLLM v0.9.2，支持 Qwen/Llama/DeepSeek/Gemma/Mistral 等 20+ 主流模型）。工具链为 **TopsRider 3.x** 软件栈（包含 TopsCC 编译器、ECCL 集合通信库、TopsGraph AI 编译器）。燧原的差异化策略非常务实：不做自研推理引擎，直接适配最主流的开源 LLM 推理框架 vLLM，降低用户的迁移和学习成本。腾讯云的大规模部署提供了生产验证背书。

#### 昆仑芯 Baidu Kunlun

百度自研 AI 芯片。2024 年发布 **P800**（第三代 XPU-P 架构，FP16 算力 345 TFLOPS），IDC 2024 中国 GPU 市场排名第三（仅次于 NVIDIA 和华为）。推理引擎策略发生重大转变：从早期"与 PaddlePaddle 深度绑定"转向拥抱开源生态——2025 年 12 月开源 **vLLM-Kunlun Plugin**，基于 vLLM RFC #11162 硬件插件标准开发，支持 20+ 主流模型（Qwen/DeepSeek/Llama/GLM/InternVL 等）。已中标中国移动 2025-2026 年 AI 推理服务器集采项目。2025 年点亮国内首个自研三万卡集群。

#### 海光 Hygon

唯一走 AMD 兼容路线的国产厂商。深算 **DCU**（Deep Compute Unit）基于 AMD CDNA 授权演化，天然兼容 ROCm/HIP 生态。自研 **DTK（DCU Toolkit）** 软件栈完全兼容 CUDA 和 ROCm。独特优势：PyTorch ROCm 版可直接运行在 DCU 上，迁移成本最低。2024 年营收 87–95 亿元（国产 AI 芯片商业规模最大），2025 年发布深算三号 BW1000。已完成 DeepSeek V3/R1、Qwen3 等主流大模型适配。核心限制：技术路线依赖 AMD 授权延续性，长期自主性受地缘政治影响。

#### 壁仞 Biren

2022 年以 BR100 创下国内单芯片算力纪录（PFLOPS 级，Chiplet 封装双计算裸晶）。受美国制裁后转向推理市场。**BIRENSUPA** 软件平台兼容 CUDA 生态，通过动态批处理将单卡 LLM 推理吞吐推至 1200 tokens/秒。2025 年通过港交所聆讯，手握 24 份约束力订单（总价值 8.22 亿元）。下一代 BR20X 预计 2026 年商业化。BR20X 专为大模型推理优化。

#### 摩尔线程 Moore Threads

唯一"全功能 GPU"路线（同时支持图形渲染和 AI 推理）。自研 **MUSA** 架构，核心工具 **MUSIFY** 支持 CUDA 源码零成本编译到 MUSA 平台。MTT S80 对标消费级（RTX 3060 级别），MTT S4000 对标数据中心。**关键限制**："CUDA 兼容"是 API 层面的源码可编译，但底层 kernel 仍需针对 MUSA 架构重写和调优才能达到合理性能。

#### 天数智芯 Iluvatar Corex

走通用 GPU 路线（兼容 CUDA/HIP 生态）。产品双线：**天垓系列**（训练 GPU，Gen3 于 2024 年发布，支持 PCIe Gen5）和 **智铠系列**（推理 GPU，Gen1X 当前代）。推理策略是兼容主流开源引擎（vLLM/TGI/TensorRT）并做专项适配调优，而非自研推理引擎。支持 GPTQ/AWQ 等主流量化算法，单卡可运行百亿参数 LLM。2026 年 1 月港股上市，累计出货超 5.2 万片，服务超 290 家客户。

### 4.3 编译器基础设施：MLIR 与 TVM

**MLIR**（Multi-Level IR）是 LLVM 生态下的编译器基础设施，正在成为推理编译器的共同底层：

- **寒武纪 MagicMind**：业界首个基于 MLIR 达到商业化部署的推理引擎
- **ONNX Runtime**：正在向 MLIR 过渡（Olive 工具链的中间层）
- **Google IREE**：基于 MLIR 的端到端编译器，主要面向移动和边缘设备
- **TVM 社区**：正在从 Relay IR 向 MLIR-based Relax 迁移

**TVM**（Apache 社区）的设计思想值得理解，即使工业部署中使用不多：
- AutoTVM/Ansor：自动搜索最优 kernel 调度参数——证明了"自动调优"在深度学习编译器领域是可行且有效的
- 学术研究中广泛使用；工业部署因稳定性、算子覆盖率等原因较少
- 核心贡献：开创了"机器学习优化编译器"这个研究方向

### 4.4 引擎选型决策树

选引擎 ≈ 选硬件，这个决策基本是单向的：

```
你是 NVIDIA GPU 用户？
  ├── 是 → TensorRT（追求极致性能） / vLLM 或 SGLang（LLM 场景）
  └── 否 →
      你是 Intel 硬件用户？ → OpenVINO
      你是 AMD GPU 用户？ → MIGraphX / ROCm 原生推理
      你是 Apple 设备用户？ → CoreML
      你是国产芯片用户？ → 回到 4.2 表，查对应厂商的推理引擎
      你需要跨硬件平台？ → ONNX Runtime + 对应 EP
      你是 TPU 用户？ → XLA（唯一选择）
```

---

## 5. 服务框架层：从单次推理到在线服务

推理引擎解决"一次推理怎么快"，服务框架解决"一万个请求怎么高效排队、调度和扩缩容"。

### 5.1 通用模型服务框架

适用于 CV（图像分类/检测/分割）、NLP（文本分类/NER）、语音识别等输入输出尺寸相对确定的模型。

| 服务框架                    | 厂商/社区        | 核心技术                                            | 适用场景                                             |
| --------------------------- | ---------------- | --------------------------------------------------- | ---------------------------------------------------- |
| **Triton Inference Server** | NVIDIA           | 动态批处理、多模型并发、Model Analyzer、多 Backend 支持 | NVIDIA GPU 环境通用模型服务首选                      |
| **TorchServe**              | AWS/Meta         | 模型版本管理、A/B 测试、自定义 Handler                | PyTorch 原生模型服务                                 |
| **BentoML**                 | BentoML（社区）  | 统一打包格式（bento）、多框架支持                     | 团队协作：数据科学家打包模型 → 工程师部署            |
| **Seldon Core**             | Seldon（社区）   | K8s 原生、多模型编排图（Inference Graph）             | 复杂推理管线（多模型串联）                            |
| **KServe**                  | Kubeflow（社区） | K8s 原生、Serverless 推理、InferenceService CRD       | 基于 K8s 的标准化推理平台                            |

### 5.2 LLM 推理服务框架

**为什么 LLM 需要独立的服务框架？**

LLM 推理和传统 CNN 推理有本质区别：

|                    | 传统 CNN                     | LLM（自回归生成）                            |
| ------------------ | ---------------------------- | -------------------------------------------- |
| **输入**           | 固定尺寸（如 224×224）        | 可变 token 数（几个到几万个）                  |
| **输出**           | 固定尺寸（如 1000 类 logits） | 可变 token 数（1 → 几千）                    |
| **计算模式**       | 一次 forward                 | 多次 forward（每步依赖前一步结果）            |
| **显存瓶颈**       | 权重 + 激活                  | 权重 + **KV Cache**（全新的显存瓶颈）         |
| **批处理策略**     | 凑同样尺寸的图 → 一起算       | 请求长度不同 → 需要 PagedAttention/RadixAttention |

因此，Triton 的通用动态批处理对 LLM 不够用——需要专门的调度策略和显存管理。

**主流 LLM 服务框架**：

| 服务框架            | 厂商/社区                  | 核心技术                                                   | 定位                                  |
| ------------------- | ------------------------- | ---------------------------------------------------------- | ------------------------------------- |
| **vLLM**            | UC Berkeley / PyTorch 基金会 | PagedAttention、连续批处理 (Continuous Batching)、KV Cache 管理 | LLM 推理首选开源方案                  |
| **SGLang**          | 社区（已加入 PyTorch 生态） | **RadixAttention**（基于 Radix 树的前缀缓存）、原生结构化输出、多模态支持 | 多轮对话/Agent 场景领先               |
| **TensorRT-LLM**    | NVIDIA                    | In-flight Batching、FP8/FP4/NVFP4 量化、Tensor Parallelism | NVIDIA GPU 上 LLM 推理极致性能       |
| **TGI**             | HuggingFace               | 水印 (watermark) 算法、token streaming                     | HuggingFace 生态首选                  |

### 5.3 vLLM vs SGLang

两个都是开源 LLM 推理框架，但设计哲学和最佳场景不同：

| 维度               | vLLM                                  | SGLang                                          |
| ------------------ | ------------------------------------- | ----------------------------------------------- |
| **显存管理**       | PagedAttention（页表式）              | **RadixAttention**（Radix 树，自动前缀复用）      |
| **前缀缓存**       | 支持但较被动                           | **自动 + 高效**（多轮对话 2–5× 吞吐加速）         |
| **结构化输出**     | 后处理方式                             | **原生支持**（正则约束解码）                      |
| **多模态**         | 实验性支持                             | **原生支持**（LLaVA, Qwen-VL 等）                 |
| **高并发 (100+)**  | 更稳定、社区验证充分                   | 中低并发占优，极端并发时 vLLM 更稳                |
| **并行策略**       | TP, PP, DP (Router)                   | TP, DP, Expert Parallelism                      |
| **社区**           | PyTorch Foundation，生态更大           | 增长快（20k+ stars），已加入 PyTorch 生态         |

**选择原则**：

- **多轮对话 / Agent 场景** → 优先 SGLang（RadixAttention 有质的差异，前缀缓存命中时 2-5× 加速）
- **简单 Q&A / 单轮推理 / 高并发** → vLLM 更稳定、更成熟、部署更简单
- **追求极致吞吐 + NVIDIA GPU** → TensorRT-LLM（性能最强但配置复杂度最高）
- **国产硬件上的 LLM 推理** → 查看厂商是否提供 vLLM 适配（昆仑芯 vLLM-Kunlun Plugin、燧原 vLLM-GCU、天数智芯 vLLM 适配）

### 5.4 PD 分离：Prefill 与 Decode 的架构分化

大模型推理分为两个计算特征截然不同的阶段：

```
Prefill（预填充）阶段：
  一次性处理全部输入 prompt token
  → 计算密集 (compute-bound)，需要高算力 GPU

Decode（逐 token 生成）阶段：
  逐个生成输出 token，每步依赖前一步的 KV Cache
  → 显存带宽密集 (memory-bound)，需要大显存
```

**PD 分离**（Prefill-Decode Disaggregation）= 用不同硬件/实例分别处理 Prefill 和 Decode：

```
客户端请求
    │
    ▼
Prefill 实例（高算力 GPU：H100/B200）
    │ KV Cache（通过网络传输，如 RDMA）
    ▼
Decode 实例（大显存 GPU：MI300X 192GB，或低成本加速卡：Gaudi 3）
    │
    ▼
返回生成的 token 序列
```

**优势**：

- Prefill 和 Decode 可独立扩缩容（Decode 通常需要更多实例，因为自回归生成时间长）
- 可以用不同硬件做不同阶段（如 Intel 展示了 Gaudi 3 做 Decode + B200 做 Prefill 的混合机架）
- 提高集群整体利用率，减少 GPU 闲置

**支持现状**：vLLM 和 SGLang 均已支持 PD 分离模式。这是大模型推理部署的关键架构趋势——理解 PD 分离，是理解大规模 LLM 推理服务架构的分水岭。

---

## 6. 国产 AI 芯片生态全景

在信创政策和国产替代背景下，国内 AI 芯片市场已形成多条技术路线并行的格局。本实验虽然使用 NVIDIA GPU，但理解国产方案的技术路线和生态定位，是从事 AI 推理部署工作必须掌握的维度。

### 6.1 三条技术路线

所有国产 AI 芯片厂商，最终都可归入以下三条技术路线之一：

```
┌──────────────────────────────────────────────────────────────┐
│  路线① 全栈自研                                                │
│  芯片架构 → 推理引擎 → 工具链 → 框架适配，全部自主研发            │
│  代表：华为 Ascend、寒武纪 MLU、燧原 GCU、壁仞 BR、昆仑芯 XPU   │
│  优势：不受外部授权约束，长期自主可控                             │
│  代价：生态冷启动困难，开发者迁移成本高                            │
├──────────────────────────────────────────────────────────────┤
│  路线② AMD 兼容                                                │
│  基于 AMD CDNA 技术授权，自然融入 ROCm/HIP 开源生态               │
│  代表：海光 DCU                                                 │
│  优势：PyTorch ROCm 版直接可用，迁移成本最低                      │
│  代价：技术路线依赖 AMD 授权延续性，受地缘政治影响                 │
├──────────────────────────────────────────────────────────────┤
│  路线③ CUDA 兼容                                               │
│  API 层面兼容 CUDA 生态，源码可编译，二进制不兼容                  │
│  代表：摩尔线程 (MUSA)、天数智芯 (天垓/智铠)                     │
│  优势：降低开发者迁移成本，"CUDA 代码零成本迁移"                   │
│  代价：底层 kernel 仍需针对硬件重写才能达到合理性能                  │
│  关键认知："CUDA 兼容 ≠ CUDA 同等性能"——这是最大的误解           │
└──────────────────────────────────────────────────────────────┘
```

### 6.2 厂商全景

| 厂商       | 芯片系列                                       | 推理引擎                         | 技术路线   | 商业验证                                             |
| ---------- | --------------------------------------------- | -------------------------------- | ---------- | ---------------------------------------------------- |
| **华为**   | Ascend 910B/910C (训+推), 310B (边缘)          | CANN 推理栈 + MindSpore Lite     | 全栈自研   | 多个国产云平台大规模上线；CANN 8.0 已全面开源           |
| **寒武纪** | 思元 590/370/270 (MLU)                         | MagicMind + XC-LLM               | 全栈自研   | 阿里云/百度云部署；MagicMind 业界首个 MLIR 商业化引擎     |
| **燧原**   | 云燧 S60 (推) / T20/T21 (训) / i20 (推, GCU)    | TopsInference + vLLM-GCU         | 全栈自研   | 腾讯云大规模部署；vLLM-GCU 已开源                       |
| **壁仞**   | BR100/BR104, BR20X (2026)                      | BIRENSUPA                        | 全栈自研   | 港股上市；手握 24 份约束力订单 (8.22 亿元)               |
| **昆仑芯** | P800 (XPU-P, 三代)                             | vLLM-Kunlun Plugin + XPU SDK     | 全栈自研   | IDC 2024 中国 GPU 市场第三；中标中国移动集采              |
| **摩尔线程** | MTT S4000/S3000/S80 (MUSA)                     | MUSA 推理栈                       | CUDA 兼容  | 港股上市；唯一"全功能 GPU"（图形 + AI）                |
| **海光**   | 深算二号/三号 BW1000 (DCU)                      | ROCm/HIP 推理 + DTK               | AMD 兼容   | 年营收 87–95 亿元 (2024)；国产路线商业规模最大           |
| **天数智芯** | 天垓 Gen3 (训) + 智铠 Gen1X (推)               | 兼容 vLLM / TGI / TensorRT        | CUDA 兼容  | 港股上市 (2026.01)；累计出货 5.2 万片，290+ 客户         |

各厂商的详细分析、推理引擎与工具链的关系，请参见第 4.2 节。

### 6.3 市场关键趋势 (2025-2026)

- **CANN 开源是格局级事件**（2025 年 8 月）：华为将 CANN 8.0 全面开源，拆分为 30+ 独立代码仓库，成立 16 个 SIG。这是国产 AI 软件栈从封闭走向开放的转折点，将显著降低华为 Ascend 生态的开发者迁移成本。
- **vLLM 正在成为国产硬件的共同推理引擎**：昆仑芯、燧原、天数智芯都在适配 vLLM 而非自研 LLM 推理引擎——这条路线比自研引擎务实得多，直接享受 vLLM 社区的技术红利。
- **港股扎堆上市，国产 GPU 进入资本化阶段**：壁仞、摩尔线程、天数智芯、昆仑芯（科创板）均在 2025-2026 年冲刺 IPO，商业化进程加速。
- **国产化能力是稀缺高薪技能**：未来 3-5 年，能够"让 PyTorch 模型在昇腾/寒武纪/燧原上高效运行"的工程师将极其稀缺——无论你的基础角色是后端、SRE 还是 DevOps。

---

## 7. 为什么这套实验选择 NVIDIA 技术栈

这是一个必须回答的问题。如果所有实验都在 NVIDIA 上完成，你需要理解这个选择的依据，以及它的局限性。

### 7.1 选择 NVIDIA 的理由

1. **生态成熟度**：CUDA 生态发展了 15 年以上，TensorRT/Triton/vLLM 的文档、社区、debug 资源最丰富。遇到问题时，Stack Overflow、GitHub Issues、NVIDIA 官方论坛有大量现成答案。
2. **工业界占有率**：云端 AI 推理 GPU 市场 NVIDIA 占比 >80%（2024 年数据），学完后就业适用面最广。
3. **工具链完整**：从 Nsight Systems 性能分析到 DCGM 监控，从 TensorRT 优化到 Triton 部署，工具链覆盖整个开发到运维链路。国产方案目前还不具备同等完整的工具链。
4. **概念的可迁移性**：层融合、动态批处理、量化校准、PagedAttention 这些概念跨硬件成立。学会 TensorRT 后再学 OpenVINO/CoreML/MagicMind，核心原理相同，差异在 API 和工具。NVIDIA 技术栈是学习这些概念的最佳"教材"。

### 7.2 NVIDIA 技术栈的局限性

1. **硬件绑定**：TensorRT 引擎（`.plan` 格式）只能在 NVIDIA GPU 上运行。选择 TensorRT = 放弃跨硬件平台的可移植性。
2. **非开放标准**：NVIDIA 的 `.plan` 文件格式、kernel 数据库、优化算法都是闭源的。
3. **成本**：NVIDIA 数据中心 GPU 价格高、供应紧张。Intel/AMD/华为方案在某些场景下有更好的 perf/$。
4. **边缘和移动端不是 NVIDIA 的主场**：Jetson 系列在嵌入式中有一席之地，但 Apple ANE、Qualcomm DSP、Intel NPU 在各自领域更有优势。
5. **国产化替代趋势**：在信创政策推动下，未来 3-5 年国产芯片的市场份额将显著增长。仅掌握 NVIDIA 技术栈可能不够——理解第 4.2 节和第 6 章的国产方案，是工程师长期竞争力的重要组成部分。

### 7.3 实验中的生态对比机制

- 每个模块的理论部分会插入**跨厂商对比框**，标注"如果换成 AMD/Intel/Apple 怎么做"。
- Module 1 特别讨论 ONNX Runtime 的跨平台 EP 机制——这是理解"一套模型适配多种硬件"的技术基础。
- 综合项目（Module 5）中，你可以选择将自己的推理服务部署到非 NVIDIA 后端（如 ONNX Runtime + OpenVINO EP 在 Intel GPU 上运行）。
