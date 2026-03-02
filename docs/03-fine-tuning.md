# 微调技术详解

## 目录
- [1. 微调基础](#1-微调基础)
- [2. 全量微调](#2-全量微调)
- [3. 参数高效微调 PEFT](#3-参数高效微调-peft)
- [4. 指令微调](#4-指令微调)
- [5. 对齐技术](#5-对齐技术)
- [6. 实践问题](#6-实践问题)

---

## 1. 微调基础

### Q1: 什么是微调（Fine-tuning）？为什么需要微调？

**答案：**

**定义：** 在预训练模型的基础上，使用特定任务/领域的数据继续训练，使模型适应特定任务。

**为什么需要微调：**

| 预训练模型 | 微调后 |
|-----------|--------|
| 通用知识 | 领域专业知识 |
| 通用能力 | 特定任务能力 |
| 可能产生幻觉 | 更准确可控 |
| 风格不可控 | 输出风格一致 |

**微调的类型：**
1. **全量微调（Full Fine-tuning）**：更新所有参数
2. **参数高效微调（PEFT）**：只更新部分参数
3. **指令微调（Instruction Tuning）**：使用指令数据微调
4. **对齐微调（Alignment）**：RLHF/DPO等对齐人类偏好

### Q2: 微调 vs RAG，如何选择？

**答案：**

| 场景 | 推荐方案 | 原因 |
|------|---------|------|
| 需要最新信息 | RAG | 微调数据会过时 |
| 私有知识库查询 | RAG | 无需重新训练 |
| 改变模型行为/风格 | 微调 | RAG无法改变模型本身 |
| 学习新任务格式 | 微调 | 需要模型学习新模式 |
| 领域专业术语 | 微调+RAG | 两者互补 |
| 减少幻觉 | 微调 | 在特定领域更可靠 |

**决策流程：**
```
知识是否频繁更新？
    ├── 是 → RAG
    └── 否 → 是否需要改变模型行为？
              ├── 是 → 微调
              └── 否 → 是否需要外部知识？
                        ├── 是 → RAG
                        └── 否 → 直接使用预训练模型
```

### Q3: 微调需要多少数据？

**答案：**

**经验法则：**

| 任务类型 | 数据量建议 | 说明 |
|---------|-----------|------|
| 简单分类 | 100-1000 | 类别清晰 |
| 复杂分类 | 1000-10000 | 多类别或模糊边界 |
| 指令微调 | 1000-100000 | 质量比数量重要 |
| 领域适应 | 10000+ | 需要学习领域知识 |
| 对齐训练 | 10000-100000 | 人类偏好数据 |

**关键原则：**
1. **质量 > 数量**：1000条高质量数据 > 10000条低质量数据
2. **多样性很重要**：覆盖各种场景和边界情况
3. **数据平衡**：避免类别不平衡
4. **验证集必须有**：至少留出10-20%做验证

---

## 2. 全量微调

### Q4: 全量微调的优缺点？

**答案：**

**优点：**
- 模型充分适应目标任务
- 理论上能达到最好效果
- 所有参数都能调整

**缺点：**
- 显存占用大（需要存储所有梯度和优化器状态）
- 训练时间长
- 容易过拟合（特别是小数据集）
- 灾难性遗忘风险高

**显存估算（全量微调）：**
```
显存 ≈ 模型参数 × (
    2 (参数本身, fp16) +
    2 (梯度, fp16) +
    4 (优化器状态1, fp32) +
    4 (优化器状态2, fp32)
) + 激活值

7B模型全量微调约需: 7B × 12 bytes ≈ 84GB + 激活值
```

### Q5: 如何减少全量微调的显存占用？

**答案：**

**1. 混合精度训练（Mixed Precision）**
```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()
with autocast():
    outputs = model(inputs)
    loss = criterion(outputs, labels)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

**2. 梯度累积（Gradient Accumulation）**
```python
accumulation_steps = 4
for i, batch in enumerate(dataloader):
    loss = model(batch) / accumulation_steps
    loss.backward()

    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

**3. 梯度检查点（Gradient Checkpointing）**
```python
from torch.utils.checkpoint import checkpoint

# 不保存中间激活值，需要时重新计算
output = checkpoint(layer, input)
```

**4. DeepSpeed ZeRO**
```python
# ZeRO Stage 1: 优化器状态分片
# ZeRO Stage 2: 优化器状态 + 梯度分片
# ZeRO Stage 3: 优化器状态 + 梯度 + 参数分片
```

---

## 3. 参数高效微调 PEFT

### Q6: 什么是LoRA？原理是什么？

**答案：**

**LoRA（Low-Rank Adaptation）原理：**

冻结预训练权重W，添加低秩分解的增量：

```
W' = W + ΔW = W + BA

其中：
- W: 原始权重矩阵 (d × k)
- B: 低秩矩阵 (d × r)
- A: 低秩矩阵 (r × k)
- r: 秩，远小于d和k（通常r=8,16,32）
```

**为什么有效：**
1. **低秩假设**：任务适应的权重变化是低秩的
2. **参数效率**：只需训练 r×(d+k) 个参数，而非 d×k
3. **无推理延迟**：可以将BA合并到W中

**代码实现：**
```python
class LoRALayer(nn.Module):
    def __init__(self, original_layer, r=8, alpha=16):
        super().__init__()
        self.original_layer = original_layer
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        # 冻结原始权重
        self.original_layer.weight.requires_grad = False

        # LoRA矩阵
        d, k = original_layer.weight.shape
        self.lora_A = nn.Parameter(torch.zeros(r, k))
        self.lora_B = nn.Parameter(torch.zeros(d, r))

        # 初始化
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x):
        # 原始输出 + LoRA增量
        original_output = self.original_layer(x)
        lora_output = (x @ self.lora_A.T @ self.lora_B.T) * self.scaling
        return original_output + lora_output
```

### Q7: LoRA的超参数如何选择？

**答案：**

**关键超参数：**

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| r (rank) | 低秩矩阵的秩 | 8-64 |
| alpha | 缩放因子 | 16-32，通常等于2r |
| target_modules | 应用LoRA的层 | q_proj, v_proj, k_proj, o_proj |
| dropout | LoRA的dropout | 0.05-0.1 |

**选择建议：**

```python
# 简单任务（分类、简单生成）
r = 8, alpha = 16

# 复杂任务（复杂推理、多任务）
r = 32-64, alpha = 64

# 资源受限
r = 4, alpha = 8

# 应用到哪些层
target_modules = ["q_proj", "v_proj"]  # 最小配置
target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]  # 推荐
target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                  "gate_proj", "up_proj", "down_proj"]  # 全面
```

### Q8: QLoRA是什么？相比LoRA有什么优势？

**答案：**

**QLoRA = 量化 + LoRA**

```
1. 将预训练模型量化到4bit (NF4量化)
2. 在量化模型上应用LoRA
3. LoRA参数仍以fp16/bf16计算
```

**关键技术：**
1. **NF4（4-bit NormalFloat）**：针对正态分布优化的量化格式
2. **双重量化**：对量化常数再次量化
3. **分页优化器**：处理显存峰值

**显存对比（7B模型）：**

| 方法 | 显存占用 |
|------|---------|
| 全量微调 | ~84GB |
| LoRA (fp16) | ~14GB |
| QLoRA (4bit) | ~6GB |

**代码使用：**
```python
from transformers import BitsAndBytesConfig
from peft import LoraConfig, get_peft_model

# 4bit量化配置
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

# 加载量化模型
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
)

# 应用LoRA
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
)
model = get_peft_model(model, lora_config)
```

### Q9: 其他PEFT方法有哪些？

**答案：**

#### 1. Adapter
```
在Transformer层中插入小型神经网络

结构：Linear(d, r) → ReLU → Linear(r, d)
参数量：2 × d × r per layer
```

#### 2. Prefix-Tuning
```
在输入前添加可学习的"虚拟token"

[PREFIX_1, PREFIX_2, ..., PREFIX_k, 实际输入]

只训练PREFIX的embedding
```

#### 3. P-Tuning v2
```
在每一层都添加可学习的prefix

比Prefix-Tuning效果更好
适用于NLU任务
```

#### 4. IA³ (Infused Adapter by Inhibiting and Amplifying Inner Activations)
```
学习缩放向量，而非矩阵

参数量极小：每层只需 d 个参数
效果接近LoRA
```

**对比总结：**

| 方法 | 参数量 | 效果 | 适用场景 |
|------|--------|------|---------|
| LoRA | 中 | 好 | 通用 |
| QLoRA | 中 | 好 | 显存受限 |
| Adapter | 中 | 中 | 多任务 |
| Prefix-Tuning | 小 | 中 | NLG |
| P-Tuning v2 | 小 | 中 | NLU |
| IA³ | 极小 | 中 | 资源极限 |

---

## 4. 指令微调

### Q10: 什么是指令微调（Instruction Tuning）？

**答案：**

**定义：** 使用"指令-输入-输出"格式的数据对模型进行微调，使模型能够理解和遵循人类指令。

**数据格式示例：**
```json
{
  "instruction": "将以下英文翻译成中文",
  "input": "Hello, how are you?",
  "output": "你好，你好吗？"
}
```

**常见指令数据集：**
- Alpaca (52K)
- Dolly (15K)
- FLAN (1.8M)
- ShareGPT (对话数据)
- OpenOrca

### Q11: SFT数据格式是怎样的？

**答案：**

**单轮对话格式：**
```
<s>[INST] {instruction}

{input} [/INST] {output}</s>
```

**多轮对话格式（ChatML）：**
```
<|im_start|>system
你是一个有帮助的助手。<|im_end|>
<|im_start|>user
你好，请介绍一下自己。<|im_end|>
<|im_start|>assistant
你好！我是一个AI助手，我可以帮助你回答问题、提供信息和完成各种任务。<|im_end|>
<|im_start|>user
你能做什么？<|im_end|>
<|im_start|>assistant
我可以：
1. 回答各种知识性问题
2. 帮助写作和编程
3. 进行翻译
4. 分析和总结文本
...
<|im_end|>
```

**Loss Mask策略：**
```python
# 只计算assistant回复部分的loss
# system和user部分不计算loss

labels = input_ids.clone()
# 将非assistant部分设为-100（忽略）
labels[~assistant_mask] = -100
```

### Q12: 如何构建高质量的SFT数据？

**答案：**

**数据质量原则：**

1. **多样性**
   - 覆盖不同任务类型（问答、写作、代码、推理等）
   - 覆盖不同难度级别
   - 覆盖不同领域

2. **准确性**
   - 答案必须正确
   - 格式必须一致
   - 无歧义

3. **复杂度渐进**
   - 简单到复杂的任务分布
   - 包含多步推理任务

4. **指令清晰**
   - 指令明确无歧义
   - 包含必要的上下文

**数据清洗步骤：**
```python
def clean_sft_data(data):
    cleaned = []
    for item in data:
        # 1. 去除过短或过长的样本
        if len(item['output']) < 10 or len(item['output']) > 4096:
            continue

        # 2. 去除重复
        if item['output'] in seen_outputs:
            continue

        # 3. 检查格式
        if not validate_format(item):
            continue

        # 4. 过滤低质量回答
        if contains_refusal(item['output']):
            continue

        cleaned.append(item)
    return cleaned
```

---

## 5. 对齐技术

### Q13: 什么是RLHF？流程是什么？

**答案：**

**RLHF（Reinforcement Learning from Human Feedback）流程：**

```
┌─────────────────────────────────────────────────────────┐
│                     RLHF 三阶段                          │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  Stage 1: SFT (Supervised Fine-Tuning)                  │
│  ─────────────────────────────────────                  │
│  使用高质量示例数据微调基础模型                            │
│                                                         │
│                         ▼                               │
│                                                         │
│  Stage 2: Reward Model Training                         │
│  ─────────────────────────────────                      │
│  收集人类偏好数据：对同一prompt的多个回复排序               │
│  训练奖励模型学习人类偏好                                  │
│                                                         │
│                         ▼                               │
│                                                         │
│  Stage 3: PPO Training                                  │
│  ─────────────────────────                              │
│  使用PPO算法，根据奖励模型的反馈优化SFT模型                 │
│  加入KL散度约束防止偏离太远                                │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

**PPO优化目标：**
```
max E[r(x,y) - β·KL(π_θ || π_ref)]

其中：
- r(x,y): 奖励模型分数
- KL: 与参考模型的KL散度
- β: KL惩罚系数
```

### Q14: 什么是DPO？相比RLHF有什么优势？

**答案：**

**DPO（Direct Preference Optimization）：**

直接从偏好数据优化，无需单独训练奖励模型。

**核心思想：**
```
将RLHF的优化目标转换为直接优化的形式

Loss = -log σ(β · (log π(y_w|x)/π_ref(y_w|x) - log π(y_l|x)/π_ref(y_l|x)))

其中：
- y_w: 偏好的回答（winner）
- y_l: 不偏好的回答（loser）
- π: 当前策略
- π_ref: 参考策略（初始SFT模型）
```

**DPO vs RLHF：**

| 特性 | RLHF | DPO |
|------|------|-----|
| 训练阶段 | 3阶段 | 1阶段 |
| 需要奖励模型 | 是 | 否 |
| 训练稳定性 | 较差 | 更好 |
| 实现复杂度 | 高 | 低 |
| 计算资源 | 多 | 少 |
| 效果 | 好 | 接近 |

**代码示例：**
```python
from trl import DPOTrainer

trainer = DPOTrainer(
    model=model,
    ref_model=ref_model,
    beta=0.1,  # KL惩罚系数
    train_dataset=dataset,
    tokenizer=tokenizer,
)
trainer.train()
```

### Q15: 什么是GRPO？DeepSeek如何使用？

**答案：**

**GRPO（Group Relative Policy Optimization）：**

DeepSeek-R1使用的强化学习方法，改进了传统PPO。

**核心改进：**

1. **组内相对奖励**
```
对同一prompt生成多个回复（一组）
使用组内相对排名作为奖励，而非绝对奖励值
减少奖励模型的偏差
```

2. **无需奖励模型**
```
使用规则奖励（如答案正确性）
结合格式奖励（如推理步骤清晰）
```

3. **优势估计**
```
A_i = (r_i - mean(r)) / std(r)

使用组内标准化的优势函数
```

**DeepSeek-R1训练流程：**
```
1. 冷启动：少量高质量CoT数据SFT
2. 推理RL：使用GRPO强化推理能力
3. 拒绝采样：筛选高质量样本
4. 全面SFT：混合各种任务数据
5. 对齐RL：最终对齐
```

### Q16: 偏好数据如何收集？

**答案：**

**收集方式：**

1. **人工标注**
```
给标注员展示同一问题的多个回答
让他们选择更好的或排序
```

2. **AI辅助标注**
```
使用GPT-4等强模型评分
结合人工审核
```

3. **自动构造**
```
使用规则判断（如代码能否运行）
使用事实核查（答案是否正确）
```

**数据格式：**
```json
{
  "prompt": "解释什么是机器学习",
  "chosen": "机器学习是人工智能的一个分支，它使计算机系统能够从数据中学习和改进...",
  "rejected": "机器学习就是让机器学习东西。"
}
```

---

## 6. 实践问题

### Q17: 什么是灾难性遗忘？如何解决？

**答案：**

**灾难性遗忘（Catastrophic Forgetting）：**
微调后模型忘记预训练学到的知识，或之前微调任务的能力。

**解决方案：**

1. **使用PEFT方法**
```
LoRA等方法冻结原始参数
新知识存储在额外参数中
原始能力得以保留
```

2. **数据混合**
```python
# 混合原始预训练数据和微调数据
mixed_dataset = concatenate([
    pretrain_data.sample(frac=0.1),  # 10%预训练数据
    finetune_data
])
```

3. **正则化方法**
```python
# EWC (Elastic Weight Consolidation)
# 对重要参数施加更强的正则化
loss = task_loss + λ * Σ F_i * (θ_i - θ*_i)²
```

4. **Replay方法**
```
保存旧任务的少量样本
训练时混合新旧任务数据
```

5. **渐进式学习**
```
使用较小的学习率
逐步适应新任务
```

### Q18: 微调时学习率如何设置？

**答案：**

**推荐学习率范围：**

| 微调方式 | 学习率范围 |
|---------|-----------|
| 全量微调 | 1e-5 ~ 5e-5 |
| LoRA | 1e-4 ~ 3e-4 |
| QLoRA | 2e-4 ~ 3e-4 |

**学习率调度策略：**

```python
# 1. Cosine调度（推荐）
scheduler = get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps=100,
    num_training_steps=total_steps
)

# 2. Linear调度
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=100,
    num_training_steps=total_steps
)
```

**Warmup的作用：**
- 训练初期使用较小学习率
- 让模型逐渐适应新数据分布
- 防止训练初期震荡

### Q19: 如何判断微调是否过拟合？

**答案：**

**过拟合信号：**
1. 训练loss持续下降，验证loss上升
2. 在训练数据上表现好，测试数据上差
3. 模型开始"背诵"训练数据

**监控指标：**
```python
# 记录训练和验证loss
train_losses = []
val_losses = []

for epoch in range(num_epochs):
    train_loss = train_one_epoch()
    val_loss = evaluate()

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    # 早停检查
    if val_loss > min(val_losses) * 1.1:  # 验证loss上升10%
        print("可能过拟合，考虑早停")
```

**防止过拟合：**
1. **早停（Early Stopping）**
2. **增加Dropout**
3. **数据增强**
4. **减小模型容量（如减小r）**
5. **增加训练数据**
6. **权重衰减**

### Q20: 微调的完整代码示例

**答案：**

```python
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset
import torch

# 1. 加载模型和分词器
model_name = "meta-llama/Llama-2-7b-hf"

# 量化配置（可选，用于QLoRA）
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

# 2. 准备模型
model = prepare_model_for_kbit_training(model)

# 3. LoRA配置
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# 4. 准备数据
def format_instruction(sample):
    return f"""### Instruction:
{sample['instruction']}

### Input:
{sample['input']}

### Response:
{sample['output']}"""

def tokenize(sample):
    result = tokenizer(
        format_instruction(sample),
        truncation=True,
        max_length=512,
        padding="max_length",
    )
    result["labels"] = result["input_ids"].copy()
    return result

dataset = load_dataset("your_dataset")
tokenized_dataset = dataset.map(tokenize, remove_columns=dataset["train"].column_names)

# 5. 训练参数
training_args = TrainingArguments(
    output_dir="./output",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    warmup_ratio=0.03,
    lr_scheduler_type="cosine",
    logging_steps=10,
    save_steps=100,
    evaluation_strategy="steps",
    eval_steps=100,
    bf16=True,
    optim="paged_adamw_8bit",
    report_to="tensorboard",
)

# 6. 训练
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["validation"],
)
trainer.train()

# 7. 保存
model.save_pretrained("./lora_adapter")

# 8. 合并（可选）
merged_model = model.merge_and_unload()
merged_model.save_pretrained("./merged_model")
```

---

## 面试常见代码题

### 题目1: 实现LoRA层

```python
import torch
import torch.nn as nn
import math

class LoRALinear(nn.Module):
    def __init__(self, original_linear, r=8, alpha=16, dropout=0.0):
        super().__init__()
        self.original_linear = original_linear
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        in_features = original_linear.in_features
        out_features = original_linear.out_features

        # 冻结原始权重
        self.original_linear.weight.requires_grad = False
        if self.original_linear.bias is not None:
            self.original_linear.bias.requires_grad = False

        # LoRA参数
        self.lora_A = nn.Parameter(torch.zeros(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # 初始化
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x):
        original_output = self.original_linear(x)
        lora_output = self.dropout(x) @ self.lora_A.T @ self.lora_B.T * self.scaling
        return original_output + lora_output

    def merge(self):
        """合并LoRA权重到原始层"""
        self.original_linear.weight.data += (self.lora_B @ self.lora_A * self.scaling)
```

### 题目2: 实现DPO Loss

```python
import torch
import torch.nn.functional as F

def dpo_loss(
    policy_chosen_logps,    # 当前策略对chosen的log概率
    policy_rejected_logps,  # 当前策略对rejected的log概率
    ref_chosen_logps,       # 参考策略对chosen的log概率
    ref_rejected_logps,     # 参考策略对rejected的log概率
    beta=0.1
):
    """
    DPO Loss计算

    L_DPO = -E[log σ(β * (log π(y_w|x)/π_ref(y_w|x) - log π(y_l|x)/π_ref(y_l|x)))]
    """
    # 计算log ratio
    chosen_logratios = policy_chosen_logps - ref_chosen_logps
    rejected_logratios = policy_rejected_logps - ref_rejected_logps

    # DPO loss
    logits = beta * (chosen_logratios - rejected_logratios)
    loss = -F.logsigmoid(logits).mean()

    # 计算准确率（chosen的reward是否大于rejected）
    chosen_rewards = beta * chosen_logratios
    rejected_rewards = beta * rejected_logratios
    accuracy = (chosen_rewards > rejected_rewards).float().mean()

    return loss, chosen_rewards.mean(), rejected_rewards.mean(), accuracy
```

---

## 总结

微调是让LLM适应特定任务的核心技术：

1. **全量微调 vs PEFT**：根据资源和需求选择
2. **LoRA/QLoRA**：目前最流行的PEFT方法
3. **指令微调**：使模型遵循指令
4. **RLHF/DPO**：对齐人类偏好
5. **实践细节**：学习率、数据质量、过拟合防控

掌握这些内容，微调相关的面试问题就能应对自如！
