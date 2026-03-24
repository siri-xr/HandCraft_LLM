import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class ScaledDotProductAttention(nn.Module):
    def __init__(self):
        """
        缩放点积注意力模块
        这是一个纯函数式的模块，不包含可学习参数（参数在 Multi-Head Attention 层）
        """
        super(ScaledDotProductAttention, self).__init__()
    
    def forward(self, Q, K, V, mask=None):
        """
        前向传播
        公式: Attention(Q, K, V) = softmax( (Q * K^T) / sqrt(d_k) ) * V
        
        :param Q: 查询张量 (Query), 形状: (batch_size, n_heads, seq_len, d_k)
        :param K: 键张量 (Key), 形状: (batch_size, n_heads, seq_len, d_k)
        :param V: 值张量 (Value), 形状: (batch_size, n_heads, seq_len, d_k)
        :param mask: 掩码张量, 形状: (batch_size, n_heads, seq_len, seq_len) 或可广播形状
        :return: 注意力输出, 注意力权重权重分数
        """
        # 1. 计算注意力分数 (Scores)
        # d_k 是 Q 的最后一个维度大小
        d_k = Q.size(-1)

        # 矩阵乘法: Q * K^T
        # 我们对 K 的最后两个维度进行转置 (seq_len 和 d_k 交换)
        # scores 形状: (batch_size, n_heads, seq_len, seq_len)
        scores = torch.matmul(Q, K.transpose(-2,-1)) / math.sqrt(d_k)

        # 2. 应用掩码 (Masking)
        # 在训练 Decoder 时，我们需要把“未来”的 Token 信息遮住
        # 将被掩盖的位置填充为一个极小的负数 (负无穷)，这样经过 softmax 后权重就接近 0
        if mask is not None:
            # fill_ 是原地操作，将 mask 为 0 的位置填成 -1e9
            scores = scores.masked_fill(mask == 0, -1e9)
        
        # 3. 计算 Softmax 得到权重分布 (Weights)
        # 在最后一个维度 (每一行) 做 softmax，确保每行权重之和为 1
        attn_weights = F.softmax(scores, dim=-1)

        # 4. 加权求和得到最终输出
        # 输出形状: (batch_size, n_heads, seq_len, d_k)
        output = torch.matmul(attn_weights, V)

        return output, attn_weights
    
# ==========================================
# 测试主函数 (微观机制验证)
# ==========================================
if __name__ == '__main__':
    # 为了测试方便，我们模拟多头注意力的中间状态
    batch_size = 1
    n_heads = 2
    seq_len = 5
    d_k = 64
    
    # 随机生成 Q, K, V
    # 形状通常为 (batch, head, seq_len, d_k)
    Q = torch.randn(batch_size, n_heads, seq_len, d_k)
    K = torch.randn(batch_size, n_heads, seq_len, d_k)
    V = torch.randn(batch_size, n_heads, seq_len, d_k)
    
    attention_layer = ScaledDotProductAttention()
    
    # --- 测试 1: 无掩码情况 ---
    out, weights = attention_layer(Q, K, V)
    print("--- 测试 1: 无掩码 ---")
    print(f"输出形状: {out.shape}") # 期望: (1, 2, 5, 64)
    print(f"权重形状: {weights.shape}") # 期望: (1, 2, 5, 5)
    print(f"第一行权重之和: {weights[0, 0, 0].sum().item():.2f} (应该是 1.0)\n")

    # --- 测试 2: 带掩码情况 (模拟自回归 Decoder) ---
    # 生成一个下三角掩码 (Triangular Mask)
    # 1 0 0
    # 1 1 0
    # 1 1 1
    mask = torch.tril(torch.ones(seq_len, seq_len)).unsqueeze(0).unsqueeze(0)
    
    out_m, weights_m = attention_layer(Q, K, V, mask=mask)
    print("--- 测试 2: 带下三角掩码 ---")
    print(f"第一头部的权重矩阵 (注意右上角是否全为 0):\n{weights_m[0, 0].detach().numpy().round(2)}")

