"""
Attention机制实现示例
包含：Self-Attention、Multi-Head Attention、RoPE等
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor = None,
    dropout: nn.Dropout = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Scaled Dot-Product Attention

    Args:
        query: (batch, num_heads, seq_len, head_dim)
        key: (batch, num_heads, seq_len, head_dim)
        value: (batch, num_heads, seq_len, head_dim)
        mask: (batch, 1, 1, seq_len) or (batch, 1, seq_len, seq_len)
        dropout: Dropout层

    Returns:
        output: (batch, num_heads, seq_len, head_dim)
        attention_weights: (batch, num_heads, seq_len, seq_len)
    """
    d_k = query.shape[-1]

    # 计算注意力分数: Q @ K^T / sqrt(d_k)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

    # 应用mask（如因果mask）
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))

    # Softmax归一化
    attention_weights = F.softmax(scores, dim=-1)

    # Dropout（训练时）
    if dropout is not None:
        attention_weights = dropout(attention_weights)

    # 加权求和
    output = torch.matmul(attention_weights, value)

    return output, attention_weights


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention

    将输入投影到多个头，每个头独立计算注意力，最后拼接
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        # QKV投影
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)

        # 输出投影
        self.W_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            query: (batch, seq_len, d_model)
            key: (batch, seq_len, d_model)
            value: (batch, seq_len, d_model)
            mask: attention mask

        Returns:
            output: (batch, seq_len, d_model)
            attention_weights: (batch, num_heads, seq_len, seq_len)
        """
        batch_size = query.size(0)

        # 线性投影
        Q = self.W_q(query)
        K = self.W_k(key)
        V = self.W_v(value)

        # 分头: (batch, seq_len, d_model) -> (batch, num_heads, seq_len, head_dim)
        Q = Q.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

        # 计算注意力
        attn_output, attn_weights = scaled_dot_product_attention(
            Q, K, V, mask, self.dropout
        )

        # 合并头: (batch, num_heads, seq_len, head_dim) -> (batch, seq_len, d_model)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, -1, self.d_model)

        # 输出投影
        output = self.W_o(attn_output)

        return output, attn_weights


class CausalSelfAttention(nn.Module):
    """
    因果自注意力（用于GPT等自回归模型）

    使用下三角mask确保每个位置只能看到之前的位置
    """

    def __init__(self, d_model: int, num_heads: int, max_seq_len: int, dropout: float = 0.1):
        super().__init__()
        self.mha = MultiHeadAttention(d_model, num_heads, dropout)

        # 注册因果mask
        mask = torch.tril(torch.ones(max_seq_len, max_seq_len))
        self.register_buffer('causal_mask', mask.view(1, 1, max_seq_len, max_seq_len))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = x.size(1)
        mask = self.causal_mask[:, :, :seq_len, :seq_len]
        return self.mha(x, x, x, mask)


# ============ RoPE位置编码 ============

def precompute_freqs_cis(dim: int, max_seq_len: int, theta: float = 10000.0):
    """
    预计算RoPE的cos和sin值

    Args:
        dim: 每个头的维度
        max_seq_len: 最大序列长度
        theta: 基频

    Returns:
        freqs_cis: 复数形式的频率 (max_seq_len, dim//2)
    """
    # 计算频率
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))

    # 位置索引
    t = torch.arange(max_seq_len)

    # 外积得到每个位置每个维度的角度
    freqs = torch.outer(t, freqs)

    # 转换为复数形式 e^(i*theta)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)

    return freqs_cis


def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    应用旋转位置编码

    Args:
        xq: query张量 (batch, num_heads, seq_len, head_dim)
        xk: key张量 (batch, num_heads, seq_len, head_dim)
        freqs_cis: 预计算的频率 (seq_len, head_dim//2)

    Returns:
        旋转后的xq, xk
    """
    # 将实数张量视为复数: (batch, num_heads, seq_len, head_dim//2, 2) -> complex
    xq_complex = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_complex = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))

    # 调整freqs_cis的形状以便广播
    freqs_cis = freqs_cis.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, head_dim//2)

    # 应用旋转（复数乘法）
    xq_rotated = xq_complex * freqs_cis
    xk_rotated = xk_complex * freqs_cis

    # 转回实数
    xq_out = torch.view_as_real(xq_rotated).flatten(-2)
    xk_out = torch.view_as_real(xk_rotated).flatten(-2)

    return xq_out.type_as(xq), xk_out.type_as(xk)


class RoPEAttention(nn.Module):
    """带RoPE位置编码的注意力"""

    def __init__(self, d_model: int, num_heads: int, max_seq_len: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        # 预计算RoPE频率
        freqs_cis = precompute_freqs_cis(self.head_dim, max_seq_len)
        self.register_buffer('freqs_cis', freqs_cis)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None):
        batch_size, seq_len, _ = x.shape

        # 投影
        Q = self.W_q(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.W_k(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.W_v(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # 应用RoPE
        freqs_cis = self.freqs_cis[:seq_len]
        Q, K = apply_rotary_emb(Q, K, freqs_cis)

        # 计算注意力
        output, _ = scaled_dot_product_attention(Q, K, V, mask)

        # 合并头
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)

        return self.W_o(output)


# ============ GQA (Grouped Query Attention) ============

class GroupedQueryAttention(nn.Module):
    """
    Grouped Query Attention

    多个Query头共享一组KV头，减少KV Cache大小
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_kv_heads: int,  # KV头数量，通常小于num_heads
        dropout: float = 0.1
    ):
        super().__init__()
        assert num_heads % num_kv_heads == 0

        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.num_queries_per_kv = num_heads // num_kv_heads
        self.head_dim = d_model // num_heads

        self.W_q = nn.Linear(d_model, num_heads * self.head_dim, bias=False)
        self.W_k = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.W_v = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.W_o = nn.Linear(num_heads * self.head_dim, d_model, bias=False)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None):
        batch_size, seq_len, _ = x.shape

        # 投影
        Q = self.W_q(x).view(batch_size, seq_len, self.num_heads, self.head_dim)
        K = self.W_k(x).view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
        V = self.W_v(x).view(batch_size, seq_len, self.num_kv_heads, self.head_dim)

        # 转置
        Q = Q.transpose(1, 2)  # (batch, num_heads, seq_len, head_dim)
        K = K.transpose(1, 2)  # (batch, num_kv_heads, seq_len, head_dim)
        V = V.transpose(1, 2)

        # 扩展KV以匹配Query头数
        # (batch, num_kv_heads, seq_len, head_dim) -> (batch, num_heads, seq_len, head_dim)
        K = K.repeat_interleave(self.num_queries_per_kv, dim=1)
        V = V.repeat_interleave(self.num_queries_per_kv, dim=1)

        # 计算注意力
        output, _ = scaled_dot_product_attention(Q, K, V, mask, self.dropout)

        # 合并头
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)

        return self.W_o(output)


# ============ 测试代码 ============

if __name__ == "__main__":
    # 测试参数
    batch_size = 2
    seq_len = 16
    d_model = 64
    num_heads = 8

    # 创建测试输入
    x = torch.randn(batch_size, seq_len, d_model)

    # 测试Multi-Head Attention
    print("Testing Multi-Head Attention...")
    mha = MultiHeadAttention(d_model, num_heads)
    output, weights = mha(x, x, x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Attention weights shape: {weights.shape}")

    # 测试Causal Self-Attention
    print("\nTesting Causal Self-Attention...")
    csa = CausalSelfAttention(d_model, num_heads, max_seq_len=128)
    output, weights = csa(x)
    print(f"Output shape: {output.shape}")

    # 测试RoPE Attention
    print("\nTesting RoPE Attention...")
    rope_attn = RoPEAttention(d_model, num_heads, max_seq_len=128)
    output = rope_attn(x)
    print(f"Output shape: {output.shape}")

    # 测试GQA
    print("\nTesting Grouped Query Attention...")
    gqa = GroupedQueryAttention(d_model, num_heads=8, num_kv_heads=2)
    output = gqa(x)
    print(f"Output shape: {output.shape}")

    print("\nAll tests passed!")
