"""
LoRA (Low-Rank Adaptation) 实现示例
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Dict, List


class LoRALayer(nn.Module):
    """
    LoRA层：为线性层添加低秩适应

    W' = W + BA
    其中 W 是冻结的原始权重，B和A是可训练的低秩矩阵
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 8,
        alpha: int = 16,
        dropout: float = 0.0,
    ):
        """
        Args:
            in_features: 输入维度
            out_features: 输出维度
            r: LoRA秩（低秩矩阵的维度）
            alpha: 缩放因子
            dropout: LoRA的dropout率
        """
        super().__init__()
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        # LoRA矩阵
        # A: (r, in_features)
        # B: (out_features, r)
        self.lora_A = nn.Parameter(torch.zeros(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # 初始化
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)  # B初始化为0，确保初始时LoRA输出为0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        计算LoRA的增量输出

        Args:
            x: 输入张量 (..., in_features)

        Returns:
            LoRA增量 (..., out_features)
        """
        # x @ A^T @ B^T * scaling
        return self.dropout(x) @ self.lora_A.T @ self.lora_B.T * self.scaling


class LinearWithLoRA(nn.Module):
    """
    带LoRA的线性层

    将原始Linear层与LoRA适应层组合
    """

    def __init__(
        self,
        linear: nn.Linear,
        r: int = 8,
        alpha: int = 16,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.linear = linear
        self.lora = LoRALayer(
            in_features=linear.in_features,
            out_features=linear.out_features,
            r=r,
            alpha=alpha,
            dropout=dropout,
        )

        # 冻结原始权重
        self.linear.weight.requires_grad = False
        if self.linear.bias is not None:
            self.linear.bias.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 原始输出 + LoRA增量
        return self.linear(x) + self.lora(x)

    def merge(self):
        """将LoRA权重合并到原始权重中"""
        self.linear.weight.data += (
            self.lora.lora_B @ self.lora.lora_A * self.lora.scaling
        )

    def unmerge(self):
        """从原始权重中移除LoRA权重"""
        self.linear.weight.data -= (
            self.lora.lora_B @ self.lora.lora_A * self.lora.scaling
        )


def apply_lora_to_model(
    model: nn.Module,
    target_modules: List[str],
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.0,
) -> nn.Module:
    """
    将LoRA应用到模型的指定层

    Args:
        model: 原始模型
        target_modules: 要应用LoRA的模块名称列表
        r: LoRA秩
        alpha: 缩放因子
        dropout: dropout率

    Returns:
        应用了LoRA的模型
    """

    def _replace_module(parent: nn.Module, name: str, new_module: nn.Module):
        name_parts = name.split('.')
        for part in name_parts[:-1]:
            parent = getattr(parent, part)
        setattr(parent, name_parts[-1], new_module)

    # 遍历所有模块
    for name, module in model.named_modules():
        # 检查是否需要应用LoRA
        if any(target in name for target in target_modules):
            if isinstance(module, nn.Linear):
                # 创建带LoRA的线性层
                lora_layer = LinearWithLoRA(
                    module, r=r, alpha=alpha, dropout=dropout
                )
                _replace_module(model, name, lora_layer)
                print(f"Applied LoRA to {name}")

    return model


def get_lora_parameters(model: nn.Module) -> Dict[str, torch.Tensor]:
    """获取所有LoRA参数"""
    lora_params = {}
    for name, param in model.named_parameters():
        if 'lora_' in name and param.requires_grad:
            lora_params[name] = param
    return lora_params


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """统计模型参数量"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable

    return {
        'total': total,
        'trainable': trainable,
        'frozen': frozen,
        'trainable_ratio': trainable / total * 100
    }


# ============ 简单的Transformer模型用于演示 ============

class SimpleMLP(nn.Module):
    """简单MLP用于演示"""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.act = nn.GELU()

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class SimpleAttention(nn.Module):
    """简单Attention用于演示"""

    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        batch_size, seq_len, _ = x.shape

        Q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, V)

        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        return self.o_proj(out)


class SimpleTransformerBlock(nn.Module):
    """简单Transformer块"""

    def __init__(self, d_model: int, num_heads: int, d_ff: int):
        super().__init__()
        self.attention = SimpleAttention(d_model, num_heads)
        self.mlp = SimpleMLP(d_model, d_ff)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class SimpleTransformer(nn.Module):
    """简单Transformer模型"""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        num_layers: int
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([
            SimpleTransformerBlock(d_model, num_heads, d_ff)
            for _ in range(num_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, x):
        x = self.embedding(x)
        for layer in self.layers:
            x = layer(x)
        x = self.ln_f(x)
        return self.head(x)


# ============ 测试代码 ============

if __name__ == "__main__":
    # 创建简单模型
    model = SimpleTransformer(
        vocab_size=1000,
        d_model=256,
        num_heads=4,
        d_ff=512,
        num_layers=4
    )

    print("原始模型参数统计:")
    stats = count_parameters(model)
    print(f"  Total: {stats['total']:,}")
    print(f"  Trainable: {stats['trainable']:,}")

    # 应用LoRA
    print("\n应用LoRA...")
    target_modules = ['q_proj', 'v_proj']  # 只对Q和V应用LoRA
    model = apply_lora_to_model(model, target_modules, r=8, alpha=16)

    print("\n应用LoRA后参数统计:")
    stats = count_parameters(model)
    print(f"  Total: {stats['total']:,}")
    print(f"  Trainable: {stats['trainable']:,}")
    print(f"  Frozen: {stats['frozen']:,}")
    print(f"  Trainable ratio: {stats['trainable_ratio']:.2f}%")

    # 测试前向传播
    print("\n测试前向传播...")
    x = torch.randint(0, 1000, (2, 32))
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")

    # 展示LoRA参数
    print("\nLoRA参数:")
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"  {name}: {param.shape}")

    # 测试合并
    print("\n测试LoRA权重合并...")
    for name, module in model.named_modules():
        if isinstance(module, LinearWithLoRA):
            module.merge()
            print(f"Merged LoRA weights in {name}")

    print("\nAll tests passed!")
