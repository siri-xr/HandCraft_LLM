import torch
import torch.nn as nn

from stage1_vanilla_transformer.step02_scaled_dot_product_attention import ScaledDotProductAttention

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model = 512, n_heads = 8):
        """
        初始化多头注意力机制
        :param d_model: 模型的整体特征维度 (例如 512)
        :param n_heads: 注意力头的数量 (例如 8)
        """
        super(MultiHeadAttention, self).__init__()
        self.d_model = d_model
        self.n_heads = n_heads

        # 确保总维度能被头数整除，否则无法均匀切分
        assert d_model % n_heads == 0, "d_model 必须能被 n_heads 整除"

        # 计算每个头的维度 d_k (例如 512 / 8 = 64)
        self.d_k = d_model // n_heads

        # 定义四个线性变换矩阵 (也就是 Q, K, V 的权重和最终输出的权重)
        # 注意：这里我们是对整个 d_model 进行一次性映射，而不是写 8 个单独的 Linear 层。
        # 这是底层代码极具效率的一种做法，之后再用 reshape 进行逻辑上的切分。
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

        # 实例化我们复用的核心注意力模块
        self.attention = ScaledDotProductAttention()

    def split_heads(self, x:torch.Tensor):
        """
        工具函数：将形状为 (batch_size, seq_len, d_model) 的张量
        变形并转置为 (batch_size, n_heads, seq_len, d_k)
        """
        # 1. view: 在物理内存上切分维度 (d_model 被拆成了 n_heads * d_k)
        # 形状变成: (batch_size, seq_len, n_heads, d_k)
        batch_size, seq_len, d_model = x.size()

        # 2. transpose: 交换 seq_len (维度1) 和 n_heads (维度2)
        # 为什么？因为我们希望 ScaledDotProductAttention 是在 seq_len 和 d_k 之间进行计算
        # 必须把 n_heads 移到前面当成类似于 batch 的维度处理
        # 形状变成: (batch_size, n_heads, seq_len, d_k)
        x = x.view(batch_size, seq_len, self.n_heads, self.d_k)

        return x.transpose(1,2)
    
    def forward(self, Q, K, V, mask=None):
        """
        多头注意力的前向传播
        对于 Self-Attention，输入的 Q, K, V 通常是同一个张量
        """
        batch_size = Q.size(0)

        # 1. 线性映射 (Linear Projections)
        # 此时 Q, K, V 的形状都是 (batch_size, seq_len, d_model)
        Q = self.W_q(Q)
        K = self.W_k(K)
        V = self.W_v(V)

        # 2. 切分成多头 (Split Heads)
        # 形状都变成了 (batch_size, n_heads, seq_len, d_k)
        Q = self.split_heads(Q)
        K = self.split_heads(K)
        V = self.split_heads(V)

        # 4. 调用上一步写的核心计算公式
        # attn_output 形状: (batch_size, n_heads, seq_len, d_k)
        attn_output, attn_weights = self.attention(Q, K, V, mask)

        # 5. 拼接多头 (Concat Heads)
        # 先把 n_heads 和 seq_len 换回来 -> (batch_size, seq_len, n_heads, d_k)
        # contiguous() 是因为 transpose 会打乱内存连续性，view 要求内存必须连续
        attn_output = attn_output.transpose(1,2).contiguous()

        # 再通过 view 把 n_heads 和 d_k 拍扁拼接成 d_model
        # 形状变回: (batch_size, seq_len, d_model)
        attn_output = attn_output.view(batch_size, -1, self.d_model)

        # 6. 最终的线性映射 (Final Linear Projection)
        output = self.W_o(attn_output)

        return output, attn_weights

# ==========================================
# 测试主函数 (微观机制验证)
# ==========================================
if __name__ == '__main__':
    # 设定测试参数
    BATCH_SIZE = 2
    SEQ_LEN = 5
    D_MODEL = 512
    N_HEADS = 8
    
    print(f"初始化多头注意力机制 (D_MODEL={D_MODEL}, N_HEADS={N_HEADS})")
    mha = MultiHeadAttention(d_model=D_MODEL, n_heads=N_HEADS)
    
    # 模拟输入：假设这是从上一层 (比如词嵌入 + 位置编码) 过来的输出张量
    # 对于自注意力机制 (Self-Attention)，Q, K, V 来源于同一个输入
    dummy_input = torch.randn(BATCH_SIZE, SEQ_LEN, D_MODEL)
    print(f"输入张量形状: {dummy_input.shape}")
    
    # 前向传播测试
    output, weights = mha(dummy_input, dummy_input, dummy_input)
    
    print(f"\n--- 测试结果 ---")
    print(f"最终输出张量形状: {output.shape} <-- 期望: (2, 5, 512) (与输入形状完全一致)")
    print(f"注意力权重矩阵形状: {weights.shape} <-- 期望: (2, 8, 5, 5) (batch_size, n_heads, seq_len, seq_len)")