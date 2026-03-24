import os
import sys

# 自动获取当前文件所在的根目录 (HandCraft_LLM) 并加入环境
# 这样无论你的项目放在 C 盘还是 D 盘都能运行
root_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_path not in sys.path:
    sys.path.insert(0, root_path)


import torch
import torch.nn as nn
import torch.nn.functional as F

from stage2_modern_llm.step01_rmsnorm_and_decoder_only import RMSNorm
from stage2_modern_llm.step02_swiglu_activation import SwiGLUFeedForward
from stage2_modern_llm.step03_rope import precompute_freqs_cis, apply_rotary_emb

# ==========================================
# 1. 现代多头注意力 (集成了 RoPE)
# ==========================================
class ModernAttention(nn.Module):
    def __init__(self, d_model:int, n_heads:int):
        super(ModernAttention, self).__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, freqs_cos, freqs_sin, mask=None):
        bsz, seqlen, _ = x.shape

        # 映射并拆分多头
        xq, xk, xv = self.W_q(x), self.W_k(x), self.W_v(x)
        xq = xq.view(bsz, seqlen, self.n_heads, self.head_dim)
        xk = xk.view(bsz, seqlen, self.n_heads, self.head_dim)
        xv = xv.view(bsz, seqlen, self.n_heads, self.head_dim)

        # 【核心微观步骤：注入 RoPE】
        # 注意：只对 Q 和 K 旋转，V 保持原样
        xq, xk = apply_rotary_emb(xq, xk, freqs_cos, freqs_sin)

        # 准备计算 Attention (把 head 调到前面)
        xq = xq.transpose(1, 2)
        xk = xk.transpose(1, 2)
        xv = xv.transpose(1, 2)

        # 计算缩放点积注意力
        scores = torch.matmul(xq, xk.transpose(-2,-1)) / torch.sqrt(torch.tensor(self.head_dim))
        if mask is not None:
            scores = scores + mask
        
        probs = F.softmax(scores.float(), dim=-1).type_as(xq)
        output = torch.matmul(probs, xv)

        output = output.transpose(1,2).contiguous().view(bsz, seqlen, -1)
        return self.W_o(output)
    
# ==========================================
# 2. 现代 Transformer Block (LLaMA 风格)
# ==========================================
class ModernBlock(nn.Module):
    def __init__(self, d_model:int, n_heads:int, d_ff:int):
        super(ModernBlock, self).__init__()
        self.attention_norm = RMSNorm(d_model)
        self.attention = ModernAttention(d_model, n_heads)

        self.ffn_norm = RMSNorm(d_model)
        self.feed_forward = SwiGLUFeedForward(d_model, d_ff)

    def forward(self, x, freqs_cos, freqs_sin, mask=None):
        # 支路 1: Attention
        x = self.attention_norm(x)
        h = x + self.attention(x, freqs_cos, freqs_sin, mask)

        # 支路 2: SwiGLU FFN
        out = h + self.feed_forward(self.ffn_norm(h))
        return out

# ==========================================
# 测试主函数
# ==========================================
if __name__ == '__main__':
    # 模拟一个微型 LLaMA 参数
    D_MODEL = 512
    N_HEADS = 8
    D_FF = 1376 # 8/3 * 512
    SEQ_LEN = 10
    
    # 1. 预计算 RoPE 频率
    cos, sin = precompute_freqs_cis(D_MODEL // N_HEADS, SEQ_LEN)
    
    # 2. 实例化 Block
    block = ModernBlock(D_MODEL, N_HEADS, D_FF)
    
    # 3. 模拟输入 (Batch=2, Seq=10, Dim=512)
    x = torch.randn(2, SEQ_LEN, D_MODEL)
    
    # 4. 前向传播
    output = block(x, cos, sin)
    
    print(f"现代 Block 输出形状: {output.shape}")
    print("恭喜！你已经完成了大模型最核心的单层组装。")


