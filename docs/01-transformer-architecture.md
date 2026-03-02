# Transformer 架构详解

## 目录
- [1. 基础概念](#1-基础概念)
- [2. Self-Attention机制](#2-self-attention机制)
- [3. Multi-Head Attention](#3-multi-head-attention)
- [4. 位置编码](#4-位置编码)
- [5. 前馈神经网络](#5-前馈神经网络)
- [6. 归一化技术](#6-归一化技术)
- [7. 架构变体](#7-架构变体)

---

## 1. 基础概念

### Q1: 什么是Transformer？为什么它能取代RNN/LSTM？

**答案：**

Transformer是2017年Google在"Attention Is All You Need"论文中提出的一种基于自注意力机制的神经网络架构。

**取代RNN/LSTM的原因：**

| 特性 | RNN/LSTM | Transformer |
|------|----------|-------------|
| 并行计算 | 序列依赖，无法并行 | 完全并行计算 |
| 长距离依赖 | 梯度消失问题 | 直接建模任意距离 |
| 训练效率 | O(n)步骤 | O(1)步骤 |
| 可扩展性 | 难以扩展 | 易于扩展到大规模 |

**核心创新：**
1. **自注意力机制**：允许每个位置直接关注序列中的所有其他位置
2. **位置编码**：显式编码位置信息，弥补丢失的顺序信息
3. **并行计算**：所有位置同时计算，大幅提升训练速度

### Q2: Transformer的整体架构是什么？

**答案：**

```
输入序列
    │
    ▼
┌─────────────────────────────────────────┐
│           Input Embedding               │
│         + Positional Encoding           │
└─────────────────┬───────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────┐
│         Encoder Block × N               │
│  ┌───────────────────────────────────┐  │
│  │   Multi-Head Self-Attention       │  │
│  │   + Add & Norm                    │  │
│  ├───────────────────────────────────┤  │
│  │   Feed-Forward Network            │  │
│  │   + Add & Norm                    │  │
│  └───────────────────────────────────┘  │
└─────────────────┬───────────────────────┘
                  │
                  ▼
              输出表示
```

**关键组件：**
1. **Embedding层**：将token转换为向量
2. **位置编码**：注入位置信息
3. **Multi-Head Attention**：多头注意力层
4. **Feed-Forward Network**：前馈神经网络
5. **Add & Norm**：残差连接 + 层归一化

### Q3: Encoder-Only、Decoder-Only、Encoder-Decoder架构的区别？

**答案：**

| 架构类型 | 代表模型 | 注意力类型 | 适用任务 |
|---------|---------|-----------|---------|
| Encoder-Only | BERT, RoBERTa | 双向注意力 | 分类、NER、句子相似度 |
| Decoder-Only | GPT, LLaMA, Qwen | 因果注意力（单向） | 文本生成、对话 |
| Encoder-Decoder | T5, BART | 双向+交叉注意力 | 翻译、摘要、问答 |

**为什么大模型都用Decoder-Only？**
1. 训练目标统一（Next Token Prediction）
2. 自回归生成自然流畅
3. Scaling Law表现更好
4. 工程实现更简单

---

## 2. Self-Attention机制

### Q4: Self-Attention的计算过程是什么？请写出数学公式。

**答案：**

**计算步骤：**

1. **线性变换**：将输入X分别投影到Q、K、V空间
```
Q = X · W_Q    (Query)
K = X · W_K    (Key)
V = X · W_V    (Value)
```

2. **计算注意力分数**：
```
Attention(Q, K, V) = softmax(QK^T / √d_k) · V
```

**公式解释：**
- `QK^T`：计算Query和Key的点积，得到相似度矩阵
- `√d_k`：缩放因子，防止点积值过大导致softmax梯度消失
- `softmax`：归一化为概率分布
- `· V`：加权求和Value向量

**代码实现：**
```python
import torch
import torch.nn.functional as F
import math

def self_attention(Q, K, V, mask=None):
    d_k = Q.shape[-1]

    # 计算注意力分数
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

    # 应用mask（可选）
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)

    # Softmax归一化
    attn_weights = F.softmax(scores, dim=-1)

    # 加权求和
    output = torch.matmul(attn_weights, V)

    return output, attn_weights
```

### Q5: 为什么要除以√d_k？

**答案：**

**原因：防止点积值过大导致softmax梯度消失**

假设Q和K的每个元素都是独立同分布的随机变量，均值为0，方差为1。

- `Q · K`的每个元素是d_k个乘积的和
- 根据方差性质：`Var(Q · K) = d_k`
- 标准差为：`√d_k`

**不缩放的问题：**
- 当d_k很大时（如768、1024），点积值会很大
- softmax在输入值很大时，梯度趋近于0
- 导致训练不稳定

**缩放后：**
- 将方差归一化到1
- softmax输入在合理范围内
- 梯度稳定，训练效果好

### Q6: Self-Attention的计算复杂度是多少？

**答案：**

**时间复杂度：O(n² · d)**
- n：序列长度
- d：隐藏层维度

**空间复杂度：O(n² + n · d)**
- 注意力矩阵：O(n²)
- 中间表示：O(n · d)

**复杂度分析：**
```
操作                    时间复杂度      空间复杂度
───────────────────────────────────────────────
Q = X · W_Q            O(n · d²)       O(n · d)
K = X · W_K            O(n · d²)       O(n · d)
V = X · W_V            O(n · d²)       O(n · d)
QK^T                   O(n² · d)       O(n²)
softmax(·)             O(n²)           O(n²)
· V                    O(n² · d)       O(n · d)
```

**瓶颈：O(n²)的注意力矩阵**
- 限制了输入序列长度
- 长上下文优化的核心问题

### Q7: 什么是因果注意力（Causal Attention）？如何实现？

**答案：**

**定义：** 因果注意力确保每个位置只能关注自己和之前的位置，防止信息泄露。

**实现方式：使用下三角Mask**

```python
def causal_attention(Q, K, V):
    seq_len = Q.shape[-2]
    d_k = Q.shape[-1]

    # 计算注意力分数
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

    # 创建因果mask（下三角矩阵）
    mask = torch.tril(torch.ones(seq_len, seq_len))

    # 将未来位置设为负无穷
    scores = scores.masked_fill(mask == 0, float('-inf'))

    # Softmax归一化
    attn_weights = F.softmax(scores, dim=-1)

    output = torch.matmul(attn_weights, V)
    return output
```

**Mask示例（seq_len=4）：**
```
     pos0  pos1  pos2  pos3
pos0 [  1     0     0     0  ]
pos1 [  1     1     0     0  ]
pos2 [  1     1     1     0  ]
pos3 [  1     1     1     1  ]
```

---

## 3. Multi-Head Attention

### Q8: 什么是Multi-Head Attention？为什么需要多头？

**答案：**

**定义：** 将Q、K、V分成多个头，每个头独立计算注意力，最后拼接。

```
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) · W_O

where head_i = Attention(Q · W_Q^i, K · W_K^i, V · W_V^i)
```

**为什么需要多头：**

1. **捕获不同子空间的信息**
   - 不同的头可以关注不同类型的关系
   - 如：语法关系、语义关系、位置关系

2. **增加模型表达能力**
   - 单头注意力的表达能力有限
   - 多头相当于集成多个注意力模式

3. **稳定训练**
   - 类似于集成学习的效果
   - 减少单一注意力模式的偏差

**代码实现：**
```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)

    def forward(self, Q, K, V, mask=None):
        batch_size = Q.size(0)

        # 线性变换并分头
        Q = self.W_Q(Q).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_K(K).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_V(V).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        # 计算注意力
        attn_output, _ = self_attention(Q, K, V, mask)

        # 拼接并输出变换
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.d_k)
        output = self.W_O(attn_output)

        return output
```

### Q9: MHA、MQA、GQA、MLA的区别是什么？

**答案：**

| 方法 | 全称 | K/V头数量 | KV Cache大小 | 代表模型 |
|------|------|----------|-------------|---------|
| MHA | Multi-Head Attention | h个 | 大 | GPT-3, BERT |
| MQA | Multi-Query Attention | 1个 | 小 | PaLM, Falcon |
| GQA | Grouped-Query Attention | g个(1<g<h) | 中等 | LLaMA-2, Qwen |
| MLA | Multi-head Latent Attention | 低秩压缩 | 更小 | DeepSeek-V2/V3 |

**详细对比：**

**MHA（标准多头注意力）：**
```
每个头有独立的 Q, K, V 投影
KV Cache: 2 × n_layers × n_heads × seq_len × head_dim
```

**MQA（多查询注意力）：**
```
所有头共享同一组 K, V
KV Cache减少到: 2 × n_layers × seq_len × head_dim
优点：推理速度快
缺点：可能损失模型质量
```

**GQA（分组查询注意力）：**
```
将头分成g组，组内共享 K, V
是MHA和MQA的折中方案
LLaMA-2使用8组，平衡效率和质量
```

**MLA（多头潜在注意力）：**
```
DeepSeek提出，使用低秩分解压缩KV
KV = W_down @ latent @ W_up
显著减少KV Cache同时保持质量
```

### Q10: 如何选择注意力头的数量？

**答案：**

**一般原则：**
- `d_model` 应该能被 `num_heads` 整除
- 每个头的维度 `d_k = d_model / num_heads`
- 常见配置：d_k = 64 或 128

**常见模型配置：**

| 模型 | d_model | num_heads | d_k |
|------|---------|-----------|-----|
| BERT-base | 768 | 12 | 64 |
| BERT-large | 1024 | 16 | 64 |
| GPT-3 175B | 12288 | 96 | 128 |
| LLaMA-7B | 4096 | 32 | 128 |
| LLaMA-70B | 8192 | 64 | 128 |

---

## 4. 位置编码

### Q11: 为什么Transformer需要位置编码？

**答案：**

**原因：Self-Attention是位置无关的**

- Self-Attention对输入的处理是对称的
- 交换两个token的位置，输出也会相应交换
- 丢失了序列的顺序信息

**类比：**
```
"我 喜欢 你" vs "你 喜欢 我"
没有位置信息，模型无法区分这两个句子
```

### Q12: 常见的位置编码方法有哪些？

**答案：**

#### 1. 绝对位置编码

**正弦/余弦编码（原始Transformer）：**
```python
PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

**优点：**
- 无需学习，即插即用
- 可以外推到训练时未见过的长度

**可学习位置编码（BERT, GPT）：**
```python
self.position_embeddings = nn.Embedding(max_position, d_model)
```

**优点：** 可以学习任务相关的位置模式
**缺点：** 无法外推到超过max_position的长度

#### 2. 相对位置编码

**Transformer-XL / XLNet：**
- 只编码token之间的相对距离
- 可以处理任意长度的序列

**ALiBi（Attention with Linear Biases）：**
```python
# 在注意力分数上加上线性偏置
scores = QK^T - m * |i - j|  # m是头特定的斜率
```

#### 3. 旋转位置编码（RoPE）

**原理：通过旋转矩阵编码位置**

```python
# 对Q和K应用旋转变换
Q_rotated = Q * cos(m*θ) + rotate_half(Q) * sin(m*θ)
K_rotated = K * cos(n*θ) + rotate_half(K) * sin(n*θ)
```

**优点：**
- 结合了绝对和相对位置编码的优点
- 良好的外推性能
- 被LLaMA、Qwen、ChatGLM等广泛采用

### Q13: RoPE的原理是什么？为什么能外推？

**答案：**

**核心思想：** 将位置信息编码到向量的旋转角度中

**数学原理：**
```
对于位置m的query q和位置n的key k：
q_m = R(m*θ) * q  # 旋转m*θ角度
k_n = R(n*θ) * k  # 旋转n*θ角度

q_m · k_n = q · R((m-n)*θ) · k
```

**关键洞察：**
- 点积只依赖于相对位置 (m-n)
- 自然实现了相对位置编码
- 绝对位置信息仍然保留在旋转角度中

**外推能力：**
- 使用NTK-aware插值
- 动态调整基频
- YaRN等技术进一步提升

**代码实现：**
```python
def apply_rope(x, cos, sin):
    # x: (batch, seq_len, num_heads, head_dim)
    x1 = x[..., ::2]   # 偶数维度
    x2 = x[..., 1::2]  # 奇数维度

    # 应用旋转
    rotated = torch.cat([
        x1 * cos - x2 * sin,
        x1 * sin + x2 * cos
    ], dim=-1)

    return rotated
```

---

## 5. 前馈神经网络

### Q14: FFN在Transformer中的作用是什么？

**答案：**

**结构：**
```python
FFN(x) = activation(x · W_1 + b_1) · W_2 + b_2
```

**作用：**
1. **非线性变换**：Attention是线性操作，FFN引入非线性
2. **特征变换**：将注意力输出映射到更高维空间再映射回来
3. **知识存储**：研究表明FFN是存储事实知识的主要位置

**维度变化：**
```
输入: d_model → 中间层: 4*d_model → 输出: d_model
```

### Q15: 常见的激活函数有哪些？

**答案：**

| 激活函数 | 公式 | 使用模型 |
|---------|------|---------|
| ReLU | max(0, x) | 原始Transformer |
| GELU | x * Φ(x) | BERT, GPT-2 |
| SwiGLU | Swish(xW) * (xV) | LLaMA, PaLM |
| GeGLU | GELU(xW) * (xV) | GPT-J |

**SwiGLU的优势：**
```python
# SwiGLU = Swish(x @ W_gate) * (x @ W_up)
# 然后再 @ W_down

def swiglu(x, W_gate, W_up, W_down):
    gate = F.silu(x @ W_gate)  # Swish = SiLU
    up = x @ W_up
    return (gate * up) @ W_down
```

- 引入门控机制
- 更好的梯度流动
- 实践中效果更好

---

## 6. 归一化技术

### Q16: Layer Normalization vs Batch Normalization？

**答案：**

| 特性 | Batch Norm | Layer Norm |
|------|-----------|------------|
| 归一化维度 | batch维度 | 特征维度 |
| 依赖batch size | 是 | 否 |
| 适用场景 | CV | NLP, Transformer |
| 推理时 | 需要统计量 | 不需要 |

**Layer Norm公式：**
```python
def layer_norm(x, gamma, beta, eps=1e-5):
    mean = x.mean(dim=-1, keepdim=True)
    std = x.std(dim=-1, keepdim=True)
    return gamma * (x - mean) / (std + eps) + beta
```

**为什么Transformer用Layer Norm：**
1. 序列长度可变，Batch Norm不适用
2. 推理时batch size可能为1
3. Layer Norm在每个样本内部归一化，更稳定

### Q17: Pre-Norm vs Post-Norm？

**答案：**

**Post-Norm（原始Transformer）：**
```python
x = x + Attention(LayerNorm(x))  # ❌ 错误
x = LayerNorm(x + Attention(x))  # ✓ Post-Norm
```

**Pre-Norm（现代LLM）：**
```python
x = x + Attention(LayerNorm(x))  # ✓ Pre-Norm
```

**对比：**

| 特性 | Post-Norm | Pre-Norm |
|------|-----------|----------|
| 训练稳定性 | 较差 | 更好 |
| 深层网络 | 需要warmup | 更容易训练 |
| 最终性能 | 略好 | 略差 |
| 使用情况 | BERT | GPT, LLaMA |

**Pre-Norm训练更稳定的原因：**
- 残差路径上没有归一化
- 梯度可以直接流过残差连接
- 不需要复杂的学习率warmup

### Q18: RMSNorm是什么？为什么很多模型使用它？

**答案：**

**RMSNorm（Root Mean Square Normalization）：**

```python
def rms_norm(x, gamma, eps=1e-5):
    rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + eps)
    return gamma * x / rms
```

**与Layer Norm的区别：**
- 不计算均值，只计算RMS
- 没有偏置项
- 计算量减少约7-64%

**优势：**
1. 计算效率更高
2. 实践中效果相当
3. 被LLaMA、Qwen等广泛采用

---

## 7. 架构变体

### Q19: LLaMA架构的主要特点？

**答案：**

```
LLaMA架构创新：
1. Pre-Norm + RMSNorm
2. SwiGLU激活函数
3. RoPE位置编码
4. 无bias（除了Attention的QKV和FFN的输出层）
5. GQA（LLaMA-2）
```

**LLaMA配置示例（7B）：**
```python
config = {
    "hidden_size": 4096,
    "num_hidden_layers": 32,
    "num_attention_heads": 32,
    "intermediate_size": 11008,  # 约2.7倍hidden_size
    "vocab_size": 32000,
    "max_position_embeddings": 4096,
    "rms_norm_eps": 1e-6,
}
```

### Q20: DeepSeek架构的创新点？

**答案：**

**DeepSeek-V2/V3的主要创新：**

1. **MLA（Multi-head Latent Attention）**
```
传统: KV Cache = 2 * n_layers * n_heads * seq_len * head_dim
MLA:  KV Cache = 2 * n_layers * seq_len * compressed_dim

通过低秩分解大幅压缩KV Cache
```

2. **DeepSeekMoE**
```
使用更细粒度的专家
共享专家 + 路由专家
更好的负载均衡
```

3. **Multi-Token Prediction**
```
同时预测多个未来token
提升训练效率
```

### Q21: 如何计算Transformer模型的参数量？

**答案：**

**参数组成：**

```python
# 1. Embedding层
vocab_size * d_model

# 2. 每个Transformer层
# - Attention: 4 * d_model * d_model (Q, K, V, O)
# - FFN: 2 * d_model * d_ff (或3个用于GLU变体)
# - LayerNorm: 2 * d_model (或仅d_model用于RMSNorm)

# 3. 输出层（通常与Embedding共享）
# 如果不共享: vocab_size * d_model
```

**计算示例（LLaMA-7B）：**
```python
d_model = 4096
n_layers = 32
d_ff = 11008
vocab_size = 32000

# Embedding
embed_params = vocab_size * d_model  # 131M

# 每层
attn_params = 4 * d_model * d_model  # 67M
ffn_params = 3 * d_model * d_ff      # 135M (SwiGLU有3个矩阵)
norm_params = 2 * d_model            # 8K

per_layer = attn_params + ffn_params + norm_params  # ~202M
all_layers = per_layer * n_layers    # ~6.5B

total = embed_params + all_layers    # ~6.7B
```

---

## 面试常见代码题

### 题目1: 实现Scaled Dot-Product Attention

```python
import torch
import torch.nn.functional as F
import math

def scaled_dot_product_attention(Q, K, V, mask=None, dropout=None):
    """
    Args:
        Q: (batch, num_heads, seq_len, d_k)
        K: (batch, num_heads, seq_len, d_k)
        V: (batch, num_heads, seq_len, d_v)
        mask: (batch, 1, 1, seq_len) or (batch, 1, seq_len, seq_len)
    Returns:
        output: (batch, num_heads, seq_len, d_v)
        attention_weights: (batch, num_heads, seq_len, seq_len)
    """
    d_k = Q.shape[-1]

    # 计算注意力分数
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

    # 应用mask
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)

    # Softmax
    attention_weights = F.softmax(scores, dim=-1)

    # Dropout
    if dropout is not None:
        attention_weights = dropout(attention_weights)

    # 加权求和
    output = torch.matmul(attention_weights, V)

    return output, attention_weights
```

### 题目2: 实现完整的Multi-Head Attention

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)

        # 线性变换
        Q = self.W_Q(query)
        K = self.W_K(key)
        V = self.W_V(value)

        # 分头: (batch, seq_len, d_model) -> (batch, num_heads, seq_len, d_k)
        Q = Q.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        # 计算注意力
        attn_output, attn_weights = scaled_dot_product_attention(
            Q, K, V, mask, self.dropout
        )

        # 合并头: (batch, num_heads, seq_len, d_k) -> (batch, seq_len, d_model)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, -1, self.d_model)

        # 输出变换
        output = self.W_O(attn_output)

        return output, attn_weights
```

### 题目3: 实现RoPE位置编码

```python
def precompute_freqs_cis(dim, max_seq_len, theta=10000.0):
    """预计算旋转频率"""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    t = torch.arange(max_seq_len)
    freqs = torch.outer(t, freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # e^(i*theta)
    return freqs_cis

def apply_rotary_emb(xq, xk, freqs_cis):
    """应用旋转位置编码"""
    # 将实数张量转为复数
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))

    # 广播频率
    freqs_cis = freqs_cis.unsqueeze(0).unsqueeze(2)  # (1, seq_len, 1, dim//2)

    # 应用旋转
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(-2)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(-2)

    return xq_out.type_as(xq), xk_out.type_as(xk)
```

---

## 总结

Transformer架构是现代LLM的基础，面试中需要深入理解：

1. **Self-Attention**：计算过程、复杂度、因果mask
2. **Multi-Head Attention**：多头的作用、MHA/MQA/GQA/MLA
3. **位置编码**：绝对/相对位置编码、RoPE原理
4. **FFN**：激活函数、GLU变体
5. **归一化**：Layer Norm、Pre-Norm、RMSNorm
6. **架构变体**：LLaMA、DeepSeek等现代架构

掌握这些内容，Transformer相关的面试问题就能游刃有余！
