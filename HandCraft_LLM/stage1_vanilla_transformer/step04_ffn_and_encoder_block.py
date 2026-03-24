import torch
import torch.nn as nn

from stage1_vanilla_transformer.step03_multi_head_attention import MultiHeadAttention

# ==========================================
# 模块 1: 基于位置的前馈神经网络 (Position-wise FFN)
# ==========================================

class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout):
        """
        初始化 FFN
        :param d_model: 模型的特征维度 (输入和输出维度，如 512)
        :param d_ff: 隐藏层的维度 (通常是 d_model 的 4 倍，如 2048)
        """
        super(PositionwiseFeedForward, self).__init__()
        # 第一层：将维度从 512 放大到 2048
        self.w_1 = nn.Linear(d_model, d_ff)
        # 第二层：将维度从 2048 压缩回 512
        self.w_2 = nn.Linear(d_ff, d_model)
        # 激活函数：经典 Transformer 使用 ReLU
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        前向传播
        公式: FFN(x) = max(0, xW1 + b1)W2 + b2
        """
        # x 的形状始终保持为 (batch_size, seq_len, d_model) 或中间态的 d_ff
        # 这里的 Linear 层会自动在最后一个维度 (特征维度) 上起作用
        # 相当于对序列中的每一个 Token (位置) 独立且等同地进行操作，所以叫 Position-wise
        return self.w_2(self.dropout(self.relu(self.w_1(x))))

# ==========================================
# 模块 2: 残差连接与层归一化 (Add & Norm)
# ==========================================
class AddNorm(nn.Module):
    def __init__(self, d_model, dropout=0.1):
        super(AddNorm, self).__init__()
        # LayerNorm 是在特征维度 (d_model) 上进行归一化
        # 它会让每个 Token 的 512 个特征值的均值变为 0，方差变为 1
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer_output):
        """
        前向传播
        :param x: 原始输入张量 (也就是残差/捷径)
        :param sublayer_output: 子层 (如 MHA 或 FFN) 处理后的输出张量
        """
        return x + self.dropout(self.norm(sublayer_output))
    
class EncoderBlock(nn.Module):
    def __init__(self, d_model=512, n_heads=8, d_ff=2048, dropout = 0.1):
        """
        初始化一个完整的 Encoder Block
        """
        super(EncoderBlock, self).__init__()
        # 1. 多头自注意力子层
        self.attention = MultiHeadAttention(d_model, n_heads)
        # 2. 第一个 Add & Norm (服务于注意力层)
        self.add_norm1 = AddNorm(d_model, dropout)

        # 3. 前馈神经网络子层
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        # 4. 第二个 Add & Norm (服务于 FFN)
        self.add_norm2 = AddNorm(d_model, dropout)
    
    def forward(self, x, mask=None):
        """
        输入一个包含 Token 信息的张量，输出经过深度特征提取后的张量
        """
        # --- 第一部分: 多头注意力机制 ---
        # 注意：自注意力机制中，Q, K, V 都是输入 x
        # attention 方法返回 (输出张量, 注意力权重)，我们这里只取输出张量
        atten_output, _ = self.attention(Q = x, K = x, V = x, mask = mask)

        # 残差连接与归一化 (注意：x 是原始输入，作为残差传进去)
        x = self.add_norm1(x, atten_output)

        # --- 第二部分: 前馈神经网络 ---
        ffn_output = self.feed_forward(x)

        # 再次残差连接与归一化
        x = self.add_norm2(x, ffn_output)

        return x
    
# ==========================================
# 测试主函数 (微观机制验证)
# ==========================================
if __name__ == '__main__':
    # 测试参数
    BATCH_SIZE = 2
    SEQ_LEN = 5
    D_MODEL = 512
    
    # 模拟输入：假设这是从 step01 (词嵌入+位置编码) 传过来的数据
    dummy_input = torch.randn(BATCH_SIZE, SEQ_LEN, D_MODEL)
    print(f"--- Encoder Block 测试 ---")
    print(f"输入张量形状: {dummy_input.shape}")
    
    # 实例化一个 Encoder Block
    encoder_block = EncoderBlock(d_model=D_MODEL)
    
    # 前向传播
    # 现实中，Encoder 的 mask 通常用于遮蔽 padding (填充的无意义词)
    # 这里为了简便，我们先不传 mask
    output = encoder_block(dummy_input)
    
    print(f"输出张量形状: {output.shape} <-- 期望: (2, 5, 512)")
    print("测试通过！不管中间经历了多少次切分、放大、缩小，最终吐出的形状始终如一。")