import os
import sys

# 自动获取当前文件所在的根目录 (HandCraft_LLM) 并加入环境
# 这样无论你的项目放在 C 盘还是 D 盘都能运行
root_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_path not in sys.path:
    sys.path.insert(0, root_path)

import torch
import torch.nn as nn

from stage1_vanilla_transformer.step03_multi_head_attention import MultiHeadAttention
from stage1_vanilla_transformer.step04_ffn_and_encoder_block import PositionwiseFeedForward


"""
layernorm:平移(减去均值,数据对齐到0)+缩放(除以标准差,让数据的方差变为1)
经过多次实验，证明：“平移”操作对模型的拟合能力几乎没有帮助，反而白白消耗了大量 GPU 算力！ 真正起作用的是“缩放”。
RMSNorm (均方根归一化) 诞生了。它直接砍掉了减去均值的步骤，只保留缩放操作。
"""

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        """
        初始化 RMSNorm
        :param dim: 特征维度 (d_model)
        :param eps: 一个极小的值，防止除以 0 导致数值爆炸 (大模型通常用 1e-6 或 1e-5)
        """
        super(RMSNorm, self).__init__()
        self.eps = eps
        # 这是一个可训练的缩放参数 (相当于 LayerNorm 中的 gamma)
        # 初始值全为 1，模型会在训练中自己学着调整每个特征通道的缩放比例
        self.weight = nn.Parameter(torch.ones(dim))
    def forward(self, x:torch.Tensor) -> torch.Tensor:
        """
        前向传播
        公式: x / RMS(x) * weight
        """
        # 1. 计算均方 (Root Mean Square 的平方部分)
        # x.pow(2) 计算每个元素的平方
        # mean(-1, keepdim=True) 在最后一个维度(特征维度)上求平均，并保持维度不消失
        # 结果形状: (batch_size, seq_len, 1)
        variance = x.pow(2).mean(-1,keepdim=True)

        # 2. 计算倒数平方根并乘以 x (这就是归一化操作)
        # torch.rsqrt(variance + eps) 相当于 1.0 / sqrt(variance + eps)
        # 底层用 rsqrt 会比先算 sqrt 再算除法在 GPU 上快非常多，这是工程优化的细节！
        x_normed = x * torch.rsqrt(variance + self.eps)
        
        # 3. 乘以可学习的缩放参数
        return self.weight * x_normed
    
# ==========================================
# 模块 2: 现代纯解码器块 (Modern Decoder-Only Block)
# ==========================================
class ModernDecoderBlock(nn.Module):
    def __init__(self, d_model: int = 512, n_heads: int = 8, d_ff: int = 2048, dropout: float = 0.1):
        """
        注意：这里不再有 Cross-Attention 层！
        """
        super(ModernDecoderBlock, self).__init__()

        # 1 掩码多头自注意力
        self.self_attn = MultiHeadAttention(d_model, n_heads)

        # 2 前馈神经网络
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)

        # 3. 两个 RMSNorm (替换掉了原来的 LayerNorm)
        self.attn_norm = RMSNorm(d_model)
        self.ffn_norm = RMSNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        前向传播：极其干净的 Pre-Norm 架构
        """
        # --- 第一步: 掩码自注意力 ---
        # 【Pre-Norm 微观机制】：Norm 只作用于进入 Attention 的分支，
        # 主干道 x 保持干净，直接加上计算结果！
        normed_x = self.attn_norm(x)
        attn_out, _ = self.self_attn(Q=normed_x, K=normed_x, V=normed_x, mask = mask)
        x = x + self.dropout(attn_out)

        # --- 第二步: 前馈神经网络 ---
        # 同理，主干道 x 继续保持干净
        normed_x2 = self.ffn_norm(x)
        ffn_out = self.ffn(normed_x2)
        x = x + self.dropout(ffn_out)

        return x
    
# ==========================================
# 测试主函数 (见证现代架构的极简美学)
# ==========================================
if __name__ == '__main__':
    # 超参数设定
    BATCH_SIZE = 2
    SEQ_LEN = 10
    D_MODEL = 512
    
    print("--- 现代 Decoder-Only Block 测试 ---")
    
    # 模拟输入数据 (已经过 Embedding 的张量)
    dummy_input = torch.randn(BATCH_SIZE, SEQ_LEN, D_MODEL)
    print(f"输入张量形状: {dummy_input.shape}")
    
    # 生成一个下三角因果掩码 (防止看未来)
    mask = torch.tril(torch.ones(SEQ_LEN, SEQ_LEN)).unsqueeze(0).unsqueeze(0)
    
    # 实例化现代大模型 Block
    modern_block = ModernDecoderBlock(d_model=D_MODEL)
    
    # 前向传播
    output = modern_block(dummy_input, mask=mask)
    
    print(f"输出张量形状: {output.shape} <-- 期望依然是 (2, 10, 512)")
    print("\n测试通过！你现在拥有了一个砍掉累赘、采用 Pre-RMSNorm 的极简大模型核心组件。")
    print("如果你去看 LLaMA 官方的开源代码，它的 TransformerBlock 骨架跟这个几乎一模一样！")