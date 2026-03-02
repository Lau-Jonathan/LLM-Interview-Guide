# LLM 预训练技术

## 目录
- [1. 预训练基础](#1-预训练基础)
- [2. 训练目标](#2-训练目标)
- [3. 数据处理](#3-数据处理)
- [4. 分布式训练](#4-分布式训练)
- [5. 训练优化](#5-训练优化)
- [6. Scaling Laws](#6-scaling-laws)

---

## 1. 预训练基础

### Q1: 什么是预训练？为什么要预训练？

**答案：**

**预训练 = 在大规模无标注数据上训练模型获得通用能力**

```
预训练数据: 网页、书籍、代码、对话等 (TB级别)
       │
       ▼
   ┌─────────────┐
   │   预训练     │  → 学习语言知识、世界知识
   └──────┬──────┘
          │
          ▼
   预训练模型 (Foundation Model)
          │
          ├──── 微调 → 特定任务模型
          ├──── 指令微调 → 对话模型
          └──── RAG → 知识增强应用
```

**为什么要预训练：**
1. **学习通用知识**：语法、语义、常识、专业知识
2. **迁移学习**：预训练知识可迁移到下游任务
3. **数据效率**：下游任务只需少量数据
4. **涌现能力**：大规模预训练带来惊人能力

### Q2: 主流LLM的预训练数据有哪些？

**答案：**

**常见数据源：**

| 数据源 | 规模 | 特点 |
|--------|------|------|
| Common Crawl | PB级 | 网页数据，需要大量清洗 |
| Wikipedia | ~20GB | 高质量百科知识 |
| Books | 数十GB | 书籍，长文本 |
| GitHub | 数百GB | 代码数据 |
| arXiv | 数十GB | 学术论文 |
| StackOverflow | 数GB | 技术问答 |

**数据配比（示例）：**
```
LLaMA训练数据配比：
- CommonCrawl: 67%
- C4: 15%
- GitHub: 4.5%
- Wikipedia: 4.5%
- Books: 4.5%
- ArXiv: 2.5%
- StackExchange: 2%
```

### Q3: 预训练数据如何清洗？

**答案：**

**清洗流程：**

```python
def data_cleaning_pipeline(raw_data):
    # 1. 语言过滤
    data = filter_language(raw_data, target_lang="en")

    # 2. 质量过滤
    data = filter_by_quality(data)

    # 3. 去重
    data = deduplicate(data)

    # 4. 敏感内容过滤
    data = filter_sensitive(data)

    # 5. 格式标准化
    data = normalize_format(data)

    return data
```

**质量过滤策略：**
```python
def filter_by_quality(doc):
    # 长度过滤
    if len(doc) < 100 or len(doc) > 100000:
        return False

    # 特殊字符比例
    special_ratio = count_special_chars(doc) / len(doc)
    if special_ratio > 0.3:
        return False

    # 重复内容检测
    if has_excessive_repetition(doc):
        return False

    # 困惑度过滤（使用小模型）
    perplexity = compute_perplexity(doc)
    if perplexity > threshold:
        return False

    return True
```

**去重方法：**
```python
# 1. 精确去重
hashes = set()
for doc in documents:
    h = hash(doc)
    if h in hashes:
        continue
    hashes.add(h)

# 2. 模糊去重（MinHash + LSH）
from datasketch import MinHash, MinHashLSH

lsh = MinHashLSH(threshold=0.8, num_perm=128)
for doc in documents:
    minhash = MinHash(num_perm=128)
    for word in doc.split():
        minhash.update(word.encode())
    # 检查是否已存在相似文档
    if not lsh.query(minhash):
        lsh.insert(doc_id, minhash)
```

---

## 2. 训练目标

### Q4: 什么是Next Token Prediction？

**答案：**

**Next Token Prediction = 预测下一个Token**

```
输入:  [The, cat, sat, on, the]
目标:  [cat, sat, on, the, mat]

损失函数: Cross-Entropy Loss
L = -1/N * Σ log P(x_t | x_<t)
```

**代码实现：**
```python
def compute_loss(model, input_ids):
    # input_ids: [batch, seq_len]
    # 模型输出: [batch, seq_len, vocab_size]
    logits = model(input_ids)

    # 移位：用位置i的logits预测位置i+1的token
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = input_ids[..., 1:].contiguous()

    # 计算交叉熵
    loss = F.cross_entropy(
        shift_logits.view(-1, vocab_size),
        shift_labels.view(-1)
    )
    return loss
```

### Q5: MLM vs CLM有什么区别？

**答案：**

**MLM（Masked Language Modeling）- BERT风格**
```
输入:  The [MASK] sat on the [MASK]
目标:  预测被mask的词

特点：
- 双向上下文
- 适合理解任务
- 不适合生成
```

**CLM（Causal Language Modeling）- GPT风格**
```
输入:  The cat sat on the
目标:  预测下一个词 "mat"

特点：
- 单向（从左到右）
- 适合生成任务
- 自回归生成
```

**对比：**

| 特性 | MLM (BERT) | CLM (GPT) |
|------|-----------|-----------|
| 方向 | 双向 | 单向 |
| 训练目标 | 填空 | 续写 |
| 生成能力 | 弱 | 强 |
| 理解能力 | 强 | 强（大规模后） |
| 代表模型 | BERT, RoBERTa | GPT, LLaMA |

### Q6: 什么是Multi-Token Prediction？

**答案：**

**Multi-Token Prediction = 同时预测多个未来Token**

```
传统（1-token）:
输入: [A, B, C] → 预测: [D]

Multi-Token (k=4):
输入: [A, B, C] → 预测: [D, E, F, G]
```

**实现方式：**
```python
class MultiTokenPredictionHead(nn.Module):
    def __init__(self, hidden_size, vocab_size, k=4):
        self.k = k
        # 每个未来位置一个预测头
        self.heads = nn.ModuleList([
            nn.Linear(hidden_size, vocab_size)
            for _ in range(k)
        ])

    def forward(self, hidden_states):
        # 返回k个预测
        return [head(hidden_states) for head in self.heads]

def compute_mtp_loss(model, input_ids, k=4):
    hidden = model.get_hidden_states(input_ids)
    predictions = model.mtp_head(hidden)

    total_loss = 0
    for i, pred in enumerate(predictions):
        # 第i个头预测第i+1个未来token
        shift_pred = pred[..., :-(i+1), :]
        shift_labels = input_ids[..., (i+1):]
        total_loss += F.cross_entropy(shift_pred, shift_labels)

    return total_loss / k
```

**优势：**
- 提升训练效率
- 学习更长程依赖
- DeepSeek-V3使用此方法

---

## 3. 数据处理

### Q7: Tokenization有哪些常见方法？

**答案：**

**1. BPE（Byte Pair Encoding）**
```python
# 迭代合并最频繁的字符对
vocabulary = list(all_characters)
for _ in range(num_merges):
    pairs = count_pairs(corpus)
    most_frequent = max(pairs, key=pairs.get)
    vocabulary.append(merge(most_frequent))
    corpus = apply_merge(corpus, most_frequent)
```

**2. WordPiece（BERT）**
```python
# 类似BPE，但使用似然而非频率
# 选择能最大化语言模型似然的合并
```

**3. SentencePiece（支持任意语言）**
```python
import sentencepiece as spm
spm.SentencePieceTrainer.train(
    input='corpus.txt',
    model_prefix='tokenizer',
    vocab_size=32000,
    model_type='bpe'  # 或 'unigram'
)
```

**对比：**

| 方法 | 代表模型 | 特点 |
|------|---------|------|
| BPE | GPT, LLaMA | 基于频率 |
| WordPiece | BERT | 基于似然 |
| Unigram | T5 | 概率模型 |
| SentencePiece | 多种 | 语言无关 |

### Q8: 如何处理长文档？

**答案：**

**策略1：截断**
```python
def truncate(text, max_length):
    tokens = tokenizer.encode(text)
    return tokens[:max_length]
```

**策略2：滑动窗口**
```python
def sliding_window(text, window_size, stride):
    tokens = tokenizer.encode(text)
    chunks = []
    for i in range(0, len(tokens), stride):
        chunk = tokens[i:i+window_size]
        chunks.append(chunk)
    return chunks
```

**策略3：文档拼接（预训练常用）**
```python
def pack_documents(documents, max_length):
    """将多个短文档拼接成一个训练样本"""
    current_chunk = []
    current_length = 0

    for doc in documents:
        doc_tokens = tokenizer.encode(doc) + [EOS_TOKEN]
        if current_length + len(doc_tokens) <= max_length:
            current_chunk.extend(doc_tokens)
            current_length += len(doc_tokens)
        else:
            yield current_chunk
            current_chunk = doc_tokens
            current_length = len(doc_tokens)
```

---

## 4. 分布式训练

### Q9: 分布式训练有哪些并行策略？

**答案：**

```
┌─────────────────────────────────────────────────────────────┐
│                 分布式训练并行策略                           │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  1. Data Parallelism (数据并行)                             │
│     ┌────┐ ┌────┐ ┌────┐ ┌────┐                           │
│     │GPU0│ │GPU1│ │GPU2│ │GPU3│  每个GPU完整模型          │
│     └────┘ └────┘ └────┘ └────┘  不同数据batch            │
│        │      │      │      │                              │
│        └──────┴──────┴──────┘                              │
│                  AllReduce梯度                              │
│                                                             │
│  2. Tensor Parallelism (张量并行)                           │
│     Layer切分到多个GPU                                      │
│     GPU0: W[:, :d/2]   GPU1: W[:, d/2:]                   │
│     每层都需要AllReduce                                     │
│                                                             │
│  3. Pipeline Parallelism (流水线并行)                       │
│     不同层在不同GPU                                         │
│     GPU0: Layer 0-7                                        │
│     GPU1: Layer 8-15                                       │
│     GPU2: Layer 16-23                                      │
│     GPU3: Layer 24-31                                      │
│                                                             │
│  4. 混合并行 (3D Parallelism)                               │
│     结合以上三种                                            │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### Q10: 什么是ZeRO优化？

**答案：**

**ZeRO（Zero Redundancy Optimizer）= DeepSpeed的核心优化**

**显存占用分析：**
```
训练时显存 = 模型参数 + 梯度 + 优化器状态 + 激活值

假设参数量Φ，使用Adam+FP16混合精度：
- 参数(FP16): 2Φ bytes
- 梯度(FP16): 2Φ bytes
- 优化器状态(FP32): 12Φ bytes (参数副本4 + 动量4 + 方差4)
总计: 16Φ bytes
```

**ZeRO三个阶段：**

| 阶段 | 分片内容 | 显存节省 |
|------|---------|---------|
| ZeRO-1 | 优化器状态 | ~4x |
| ZeRO-2 | 优化器状态 + 梯度 | ~8x |
| ZeRO-3 | 优化器状态 + 梯度 + 参数 | ~N倍(N=GPU数) |

**使用示例：**
```python
# DeepSpeed配置
ds_config = {
    "zero_optimization": {
        "stage": 3,  # ZeRO-3
        "offload_optimizer": {"device": "cpu"},
        "offload_param": {"device": "cpu"},
    },
    "bf16": {"enabled": True},
    "gradient_accumulation_steps": 4,
}
```

### Q11: FSDP是什么？

**答案：**

**FSDP（Fully Sharded Data Parallel）= PyTorch原生的ZeRO-3实现**

```python
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

# 包装模型
model = FSDP(
    model,
    sharding_strategy=ShardingStrategy.FULL_SHARD,  # 类似ZeRO-3
    mixed_precision=MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
    ),
    auto_wrap_policy=size_based_auto_wrap_policy,
)

# 正常训练
for batch in dataloader:
    loss = model(batch)
    loss.backward()
    optimizer.step()
```

**FSDP vs DeepSpeed ZeRO：**

| 特性 | FSDP | DeepSpeed |
|------|------|-----------|
| 集成度 | PyTorch原生 | 第三方库 |
| 易用性 | 较好 | 配置复杂 |
| 功能 | 基础 | 更丰富 |
| CPU Offload | 支持 | 支持 |
| 优化程度 | 好 | 最好 |

---

## 5. 训练优化

### Q12: 如何稳定大模型训练？

**答案：**

**常见问题和解决方案：**

| 问题 | 解决方案 |
|------|---------|
| Loss发散 | 降低学习率、梯度裁剪 |
| Loss尖刺 | 跳过异常batch |
| 训练不稳定 | 使用BF16而非FP16 |
| 梯度消失 | Pre-Norm、残差连接 |

**稳定训练技巧：**

```python
# 1. 梯度裁剪
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

# 2. 学习率Warmup
def get_lr(step, warmup_steps, max_lr):
    if step < warmup_steps:
        return max_lr * step / warmup_steps
    return max_lr

# 3. Loss尖刺跳过
if loss > 10 * running_avg_loss:
    print(f"Skipping batch with loss {loss}")
    continue

# 4. 使用BF16
model = model.to(torch.bfloat16)
```

### Q13: 训练超参数如何设置？

**答案：**

**常见超参数配置：**

```python
config = {
    # 学习率
    "learning_rate": 3e-4,  # 随模型增大而减小
    "min_lr": 3e-5,         # 最小学习率

    # Warmup
    "warmup_steps": 2000,   # 或warmup_ratio=0.01

    # 学习率调度
    "lr_scheduler": "cosine",

    # 批大小
    "batch_size": 4M tokens,  # 大模型常用

    # 优化器
    "optimizer": "AdamW",
    "weight_decay": 0.1,
    "beta1": 0.9,
    "beta2": 0.95,

    # 训练稳定
    "gradient_clip": 1.0,
    "dropout": 0.0,  # 预训练通常不用dropout
}
```

**学习率与模型规模的关系：**
```
1B模型: lr ≈ 3e-4
7B模型: lr ≈ 3e-4
13B模型: lr ≈ 2e-4
70B模型: lr ≈ 1.5e-4
```

---

## 6. Scaling Laws

### Q14: 什么是Scaling Laws？

**答案：**

**Scaling Laws = 描述模型性能与规模关系的定律**

**Chinchilla Scaling Laws：**
```
L(N, D) = E + A/N^α + B/D^β

其中：
- L: 损失
- N: 参数量
- D: 训练数据量（tokens）
- E, A, B, α, β: 常数
```

**最优配置（Chinchilla）：**
```
计算预算固定时，最优配置：
N ≈ D / 20

即：模型参数量 × 20 ≈ 训练token数

例如：
- 7B模型应训练 ~140B tokens
- 70B模型应训练 ~1.4T tokens
```

### Q15: 如何根据Scaling Laws规划训练？

**答案：**

```python
def estimate_training_config(compute_budget_flops):
    """
    根据计算预算估算最优配置

    FLOPs ≈ 6 * N * D
    其中N是参数量，D是token数
    """
    # Chinchilla最优：D ≈ 20N
    # 代入：FLOPs ≈ 6 * N * 20N = 120N²
    optimal_N = (compute_budget_flops / 120) ** 0.5
    optimal_D = 20 * optimal_N

    return {
        "parameters": optimal_N,
        "tokens": optimal_D,
        "estimated_flops": 6 * optimal_N * optimal_D
    }

# 示例
# 如果有10^23 FLOPs的计算预算
config = estimate_training_config(1e23)
# optimal_N ≈ 29B参数
# optimal_D ≈ 580B tokens
```

**实际考虑：**
- 数据质量可能比数量更重要
- 推理成本也需要考虑
- 过度训练（更多tokens）可以提升小模型性能

---

## 总结

LLM预训练的核心要点：

1. **数据**：质量、多样性、清洗去重
2. **目标**：Next Token Prediction为主流
3. **分布式**：Data/Tensor/Pipeline并行
4. **优化**：ZeRO、混合精度、梯度裁剪
5. **规模**：遵循Scaling Laws规划

掌握这些内容，预训练相关的面试问题就能轻松应对！
