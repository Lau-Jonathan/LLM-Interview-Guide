# 推理优化技术

## 目录
- [1. 推理基础](#1-推理基础)
- [2. KV Cache优化](#2-kv-cache优化)
- [3. 量化技术](#3-量化技术)
- [4. 批处理优化](#4-批处理优化)
- [5. 推理框架](#5-推理框架)
- [6. 分布式推理](#6-分布式推理)

---

## 1. 推理基础

### Q1: LLM推理的两个阶段是什么？

**答案：**

```
┌─────────────────────────────────────────────────────────────┐
│                 LLM 推理两阶段                               │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  阶段1: Prefill (预填充)                                    │
│  ────────────────────                                       │
│  • 处理整个输入prompt                                       │
│  • 并行计算所有token的KV                                    │
│  • 计算密集型（Compute-bound）                              │
│  • 时间与输入长度成正比                                     │
│                                                             │
│  阶段2: Decode (解码)                                       │
│  ──────────────────                                         │
│  • 逐个生成output token                                     │
│  • 每次只处理1个token                                       │
│  • 内存密集型（Memory-bound）                               │
│  • 需要读取所有KV Cache                                     │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

**性能特点：**

| 阶段 | 瓶颈 | 特点 |
|------|------|------|
| Prefill | 计算 | 可高度并行，GPU利用率高 |
| Decode | 内存带宽 | 串行生成，GPU利用率低 |

### Q2: 影响推理延迟的因素有哪些？

**答案：**

**1. 首Token延迟（Time To First Token, TTFT）**
```
TTFT ≈ Prefill时间
影响因素：
- 输入长度
- 模型大小
- 批大小
```

**2. 输出延迟（Time Per Output Token, TPOT）**
```
TPOT ≈ 单个Decode步骤时间
影响因素：
- 模型大小
- KV Cache大小
- 内存带宽
```

**3. 总延迟**
```
Total Latency = TTFT + TPOT × 输出长度
```

**优化方向：**
```
减少TTFT → 优化Prefill（Flash Attention、并行化）
减少TPOT → 优化Decode（KV Cache优化、投机解码）
```

### Q3: 什么是内存带宽瓶颈？

**答案：**

**Decode阶段的瓶颈分析：**

```python
# 每个Decode步骤需要：
# 1. 读取模型参数
# 2. 读取KV Cache
# 3. 计算（很少）
# 4. 写入新的KV

# 计算量 vs 内存访问量
compute = batch_size * hidden_dim * hidden_dim  # 计算FLOPS
memory = model_params + kv_cache_size           # 需要读取的字节

# 算术强度 (Arithmetic Intensity)
AI = compute / memory  # FLOPS / Bytes

# 当AI很低时，GPU算力无法被充分利用
# Decode阶段AI通常 < 1，严重受限于内存带宽
```

**GPU内存带宽参考：**
| GPU | 显存带宽 |
|-----|---------|
| A100 40GB | 1.6 TB/s |
| A100 80GB | 2.0 TB/s |
| H100 80GB | 3.35 TB/s |
| H200 141GB | 4.8 TB/s |

---

## 2. KV Cache优化

### Q4: 什么是KV Cache？为什么需要？

**答案：**

**KV Cache = 缓存已计算的Key和Value**

```
没有KV Cache时，生成第n个token需要：
- 重新计算前n-1个token的K和V
- 复杂度：O(n²)

有KV Cache时：
- 复用之前计算的K和V
- 只计算当前token的K和V
- 复杂度：O(n)
```

**KV Cache大小计算：**
```python
kv_cache_size = 2 * num_layers * seq_len * num_heads * head_dim * batch_size * dtype_size

# 示例：LLaMA-7B, batch=1, seq_len=4096, fp16
# = 2 * 32 * 4096 * 32 * 128 * 1 * 2 bytes
# = 2GB
```

### Q5: 如何减少KV Cache的显存占用？

**答案：**

**1. MQA/GQA（减少KV头数）**
```
MHA: 每个头独立的K、V → KV大小 = 2 * n_heads * head_dim
GQA: 多个头共享K、V   → KV大小 = 2 * n_groups * head_dim
MQA: 所有头共享K、V   → KV大小 = 2 * head_dim
```

**2. 量化KV Cache**
```python
# FP16 → INT8
kv_cache_int8 = quantize(kv_cache_fp16, dtype=torch.int8)
# 显存减半，精度损失很小
```

**3. PagedAttention（vLLM）**
```
传统：预分配连续显存，造成浪费
PagedAttention：
- 将KV Cache分成固定大小的页（blocks）
- 动态分配，按需使用
- 减少内存碎片
- 支持更大batch size
```

**4. Sliding Window Attention**
```
只缓存最近的w个token的KV
适用于不需要很长依赖的场景
Mistral使用此方法
```

### Q6: PagedAttention的原理是什么？

**答案：**

```
┌─────────────────────────────────────────────────────────────┐
│                  PagedAttention 原理                         │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  传统方式（连续分配）：                                      │
│  ┌──────────────────────────────────────────┐              │
│  │ Seq1 KV Cache          │ 空闲（浪费）     │              │
│  └──────────────────────────────────────────┘              │
│  ┌──────────────────────────────────────────┐              │
│  │ Seq2 KV Cache │ 空闲（浪费）              │              │
│  └──────────────────────────────────────────┘              │
│                                                             │
│  PagedAttention（分页分配）：                                │
│  ┌─────┬─────┬─────┬─────┬─────┬─────┐                    │
│  │ S1  │ S1  │ S2  │ S1  │ S2  │ Free│  ← 物理页          │
│  │ B0  │ B1  │ B0  │ B2  │ B1  │     │                    │
│  └─────┴─────┴─────┴─────┴─────┴─────┘                    │
│                                                             │
│  Block Table:                                               │
│  Seq1: [0, 1, 3]  → 逻辑块到物理块的映射                    │
│  Seq2: [2, 4]                                               │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

**优势：**
1. **减少内存碎片**：按需分配，不浪费
2. **支持更大batch**：相同显存服务更多请求
3. **高效的内存共享**：Prefix Caching

---

## 3. 量化技术

### Q7: 什么是模型量化？常见方法有哪些？

**答案：**

**量化 = 用低精度数值表示模型权重/激活值**

```
FP32 (4字节) → FP16 (2字节) → INT8 (1字节) → INT4 (0.5字节)
```

**常见量化方法：**

| 方法 | 类型 | 说明 |
|------|------|------|
| GPTQ | 权重量化 | 基于二阶信息的PTQ |
| AWQ | 权重量化 | 保护重要权重 |
| SmoothQuant | W8A8 | 平滑激活值分布 |
| GGUF | 权重量化 | llama.cpp格式 |
| bitsandbytes | 动态量化 | NF4/INT8 |

### Q8: GPTQ量化的原理是什么？

**答案：**

**GPTQ = 基于Hessian的逐层量化**

```python
# 核心思想：最小化量化误差
# argmin ||WX - Q(W)X||²

# 步骤：
# 1. 收集校准数据，计算Hessian矩阵
# 2. 逐列量化权重
# 3. 使用Hessian信息补偿误差

def gptq_quantize(W, H, bits=4):
    """
    W: 原始权重矩阵
    H: Hessian矩阵 (X @ X.T)
    """
    Q = torch.zeros_like(W)
    E = torch.zeros_like(W)

    for i in range(W.shape[1]):
        # 量化第i列
        q = quantize_column(W[:, i], bits)
        Q[:, i] = q

        # 计算误差
        err = (W[:, i] - q) / H[i, i]

        # 补偿后续列
        W[:, i+1:] -= err.unsqueeze(1) * H[i, i+1:].unsqueeze(0)

    return Q
```

### Q9: AWQ量化的原理是什么？

**答案：**

**AWQ = Activation-aware Weight Quantization**

**核心观察：** 1%的显著权重（salient weights）对模型性能影响很大

```
传统量化：对所有权重同等对待
AWQ：识别并保护重要权重
```

**实现方式：**
```python
# 1. 找出重要权重（通过激活值幅度）
importance = activation_magnitude * weight_magnitude

# 2. 对重要权重进行缩放保护
scale = importance / importance.mean()

# 3. 量化时考虑缩放
W_scaled = W * scale
W_quant = quantize(W_scaled)
W_final = W_quant / scale  # 推理时需要反缩放
```

### Q10: INT4 vs INT8量化如何选择？

**答案：**

| 维度 | INT8 | INT4 |
|------|------|------|
| 压缩比 | 2x | 4x |
| 精度损失 | 极小 | 小 |
| 推理速度 | 快 | 更快 |
| 适用场景 | 对精度敏感 | 对速度敏感 |
| 支持 | 广泛 | 需要特定框架 |

**选择建议：**
```
精度优先 → INT8（如医疗、金融场景）
速度优先 → INT4（如实时对话）
资源受限 → INT4（如边缘设备）
```

---

## 4. 批处理优化

### Q11: 什么是Continuous Batching？

**答案：**

**传统Static Batching的问题：**
```
请求1: [████████████████████] 128 tokens
请求2: [████████]             32 tokens
请求3: [████████████]         64 tokens

所有请求必须等最长的完成，GPU利用率低
```

**Continuous Batching：**
```
时间 →

请求1: [████████████████████]
请求2: [████████]
请求3:     [████████████]
请求4:         [████████████████]
请求5:             [████████]

新请求动态加入，完成的请求立即退出
GPU始终保持高利用率
```

**实现：**
```python
class ContinuousBatcher:
    def __init__(self, max_batch_size):
        self.active_requests = []
        self.waiting_queue = []

    def step(self):
        # 移除已完成的请求
        self.active_requests = [r for r in self.active_requests if not r.is_done()]

        # 添加新请求
        while len(self.active_requests) < self.max_batch_size and self.waiting_queue:
            self.active_requests.append(self.waiting_queue.pop(0))

        # 批量推理
        if self.active_requests:
            outputs = self.model.forward_batch(self.active_requests)
            for req, out in zip(self.active_requests, outputs):
                req.append_token(out)
```

### Q12: 如何优化Prefill阶段？

**答案：**

**1. Flash Attention**
```python
# 标准Attention: O(n²) 显存
# Flash Attention: O(n) 显存，通过分块计算

# 不需要存储完整的n×n注意力矩阵
# 使用在线softmax算法分块计算
```

**2. Chunked Prefill**
```python
# 将长输入分成多个chunk
# 避免单次Prefill占用过多资源
# 允许Prefill和Decode交替执行

def chunked_prefill(input_ids, chunk_size=512):
    chunks = split_into_chunks(input_ids, chunk_size)
    kv_cache = None
    for chunk in chunks:
        kv_cache = model.prefill(chunk, kv_cache)
    return kv_cache
```

**3. Prefix Caching**
```python
# 缓存常见前缀的KV Cache
# 如：System Prompt的KV可以复用

prefix_cache = {}

def get_kv_cache(prompt):
    # 检查是否有可复用的前缀
    for cached_prefix, cached_kv in prefix_cache.items():
        if prompt.startswith(cached_prefix):
            return cached_kv, prompt[len(cached_prefix):]
    return None, prompt
```

---

## 5. 推理框架

### Q13: vLLM的核心优化有哪些？

**答案：**

**vLLM核心特性：**

```
┌─────────────────────────────────────────────────────────────┐
│                    vLLM 优化技术                             │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  1. PagedAttention                                          │
│     • KV Cache分页管理                                      │
│     • 减少内存碎片                                          │
│     • 支持更大batch                                         │
│                                                             │
│  2. Continuous Batching                                     │
│     • 动态批处理                                            │
│     • 最大化GPU利用率                                       │
│                                                             │
│  3. Optimized CUDA Kernels                                  │
│     • Flash Attention                                       │
│     • 融合算子                                              │
│                                                             │
│  4. Tensor Parallelism                                      │
│     • 多GPU推理                                             │
│                                                             │
│  5. Prefix Caching                                          │
│     • 共享前缀的KV Cache                                    │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

**使用示例：**
```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="meta-llama/Llama-2-7b-hf",
    tensor_parallel_size=2,  # 2卡并行
    gpu_memory_utilization=0.9,
)

sampling_params = SamplingParams(
    temperature=0.8,
    top_p=0.95,
    max_tokens=256,
)

outputs = llm.generate(["Hello, my name is"], sampling_params)
```

### Q14: TensorRT-LLM的优势是什么？

**答案：**

**TensorRT-LLM = NVIDIA官方LLM推理优化库**

**优势：**
1. **深度优化的CUDA Kernels**：针对NVIDIA GPU特别优化
2. **In-flight Batching**：类似Continuous Batching
3. **多种量化支持**：FP8、INT8、INT4
4. **多GPU/多节点**：支持Tensor/Pipeline并行

**与vLLM对比：**

| 特性 | vLLM | TensorRT-LLM |
|------|------|--------------|
| 易用性 | 高 | 中等 |
| NVIDIA优化 | 好 | 最佳 |
| 社区 | 活跃 | NVIDIA主导 |
| 量化支持 | 多种 | FP8最优 |
| 部署复杂度 | 低 | 中等 |

### Q15: 什么是投机解码（Speculative Decoding）？

**答案：**

**投机解码 = 用小模型预测，大模型验证**

```
┌─────────────────────────────────────────────────────────────┐
│                 Speculative Decoding                         │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  传统Decode：                                                │
│  大模型: T1 → T2 → T3 → T4 → T5  (5次前向传播)            │
│                                                             │
│  投机解码：                                                  │
│  小模型: 快速生成 [T1, T2, T3, T4, T5]  (推测)             │
│  大模型: 并行验证所有token  (1次前向传播)                   │
│          [✓,  ✓,  ✓,  ✗,  -]                               │
│          接受T1,T2,T3，从T4重新生成                         │
│                                                             │
│  加速比: 取决于小模型准确率                                  │
│          准确率高 → 加速明显                                │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

**实现示例：**
```python
def speculative_decode(prompt, draft_model, target_model, gamma=4):
    """
    gamma: 每次推测的token数
    """
    generated = []

    while not is_done(generated):
        # 1. 小模型快速生成gamma个token
        draft_tokens = draft_model.generate(prompt + generated, num_tokens=gamma)

        # 2. 大模型并行验证
        # 一次前向传播计算所有位置的概率
        target_probs = target_model.forward(prompt + generated + draft_tokens)

        # 3. 接受/拒绝
        accepted = []
        for i, token in enumerate(draft_tokens):
            if accept_token(token, target_probs[i], draft_probs[i]):
                accepted.append(token)
            else:
                # 从目标分布重新采样
                new_token = sample(target_probs[i])
                accepted.append(new_token)
                break

        generated.extend(accepted)

    return generated
```

---

## 6. 分布式推理

### Q16: Tensor Parallelism vs Pipeline Parallelism？

**答案：**

**Tensor Parallelism（张量并行）：**
```
将单层的计算分配到多个GPU

GPU0: W[:, :d/2]   GPU1: W[:, d/2:]
         │                  │
         └────── AllReduce ─┘
                    │
                  输出

优点：低延迟
缺点：通信开销大，扩展性有限
适用：单节点多卡
```

**Pipeline Parallelism（流水线并行）：**
```
将不同层分配到不同GPU

GPU0: Layer 0-7
        │
GPU1: Layer 8-15
        │
GPU2: Layer 16-23
        │
GPU3: Layer 24-31

优点：通信开销小，扩展性好
缺点：存在流水线气泡，延迟较高
适用：多节点
```

**选择建议：**
```
单节点多卡 → Tensor Parallelism
多节点     → Pipeline Parallelism (或混合)
追求低延迟 → Tensor Parallelism
追求吞吐量 → Pipeline Parallelism
```

### Q17: 如何计算多GPU推理的配置？

**答案：**

```python
def estimate_gpu_config(model_params_b, gpu_memory_gb, dtype="fp16"):
    """估算所需GPU数量"""
    # 模型显存
    bytes_per_param = {"fp32": 4, "fp16": 2, "int8": 1, "int4": 0.5}
    model_memory = model_params_b * 1e9 * bytes_per_param[dtype]

    # KV Cache预留（约30-50%）
    available_for_model = gpu_memory_gb * 1e9 * 0.6

    # 所需GPU数
    num_gpus = math.ceil(model_memory / available_for_model)

    return num_gpus

# 示例
# LLaMA-70B, FP16, A100-80GB
# 模型: 70B * 2 = 140GB
# 单卡可用: 80 * 0.6 = 48GB
# 需要: ceil(140/48) = 3卡（实际推荐4卡）
```

---

## 性能调优清单

```
┌─────────────────────────────────────────────────────────────┐
│                   推理优化清单                               │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  □ 选择合适的量化级别（INT8/INT4）                          │
│  □ 启用KV Cache量化                                         │
│  □ 使用PagedAttention（vLLM）                              │
│  □ 启用Continuous Batching                                  │
│  □ 使用Flash Attention                                      │
│  □ 配置合适的batch size                                     │
│  □ 考虑投机解码（如果有小模型）                             │
│  □ 启用Prefix Caching（如果有重复前缀）                     │
│  □ 多GPU时选择合适的并行策略                                │
│  □ 监控GPU利用率和内存使用                                  │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

---

## 总结

推理优化的核心：

1. **理解瓶颈**：Prefill是计算密集，Decode是内存密集
2. **KV Cache**：PagedAttention、量化、MQA/GQA
3. **量化**：GPTQ、AWQ、INT4/INT8选择
4. **批处理**：Continuous Batching最大化利用率
5. **框架选择**：vLLM易用，TensorRT-LLM性能最优
6. **分布式**：根据场景选择TP或PP

掌握这些内容，推理优化相关的面试问题就能轻松应对！
