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

from stage5_fine_tuning.step01_lora_linear import LoRALinear
from stage2_modern_llm.step03_rope import apply_rotary_emb, precompute_freqs_cis

# ==========================================
# 核心功能: 带有 LoRA 微调机制的现代注意力层
# ==========================================
class LoRAModernAttention(nn.Module):
    def __init__(self, d_model: int, n_heads:int, r: int = 8):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        # 1. 对 W_q 和 W_v 采用 LoRA 替换， 
        self.W_q = LoRALinear(in_features=d_model, out_features=d_model, r=r)
        self.W_v = LoRALinear(in_features=d_model, out_features=d_model, r=r)

        # 2. 对 W_k 和 W_o 保持原生结构，并强制冻结（微调下的真实场景）
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        self.W_k.weight.requires_grad = False
        self.W_o.weight.requires_grad = False
    
    def forward(self, x, freqs_cos, freqs_sin, mask = None):
        """
        前向传播逻辑与原生 ModernAttention 100% 保持一致！
        底层自动处理 LoRA 旁路的计算。
        """
        bsz, seqlen, _ = x.shape
        
        # 这里的 W_q 和 W_v 调用，实际上执行了 base_out + lora_out 的融合计算
        xq = self.W_q(x)
        xk = self.W_k(x)
        xv = self.W_v(x)

        # 拆分多头
        xq = xq.view(bsz, seqlen, self.n_heads, self.head_dim)
        xk = xk.view(bsz, seqlen, self.n_heads, self.head_dim)
        xv = xv.view(bsz, seqlen, self.n_heads, self.head_dim)

        # 注入 RoPE 旋转位置编码
        xq, xk = apply_rotary_emb(xq, xk, freqs_cos, freqs_sin)

        xq = xq.transpose(1, 2)
        xk = xk.transpose(1, 2)
        xv = xv.transpose(1, 2)

        scores = torch.matmul(xq, xk.transpose(-2,-1)) / (self.head_dim ** 0.5)
        if mask is not None:
            scores = scores + mask
        
        probs = F.softmax(scores.float(), dim = -1).type_as(xq)
        output = torch.matmul(probs, xv)

        output = output.transpose(1,2).contiguous().view(bsz, seqlen, -1)
        return self.W_o(output)
    
# ==========================================
# 测试主函数 (见证真正的“四两拨千斤”)
# ==========================================
if __name__ == '__main__':
    D_MODEL = 4096  # LLaMA-7B 级别的隐藏层维度
    N_HEADS = 32    # LLaMA-7B 级别的头数
    LORA_R = 8      # 极小的秩
    
    print("--- 初始化 LoRA Attention 层 (模拟 7B 模型规模) ---")
    attn_layer = LoRAModernAttention(d_model=D_MODEL, n_heads=N_HEADS, r=LORA_R)
    
    # 统计参数
    total_params = 0
    trainable_params = 0
    
    for name, param in attn_layer.named_parameters():
        num_params = param.numel()
        total_params += num_params
        if param.requires_grad:
            trainable_params += num_params
            print(f"可训练张量发现: {name} | 参数量: {num_params}")

    print("\n--- 显存账本大清算 ---")
    print(f"该 Attention 层总参数量: {total_params:,}")
    print(f"其中可训练参数量 (LoRA): {trainable_params:,}")
    
    ratio = (trainable_params / total_params) * 100
    print(f"-> 真正需要交给优化器 (Optimizer) 更新的参数占比: 仅为 {ratio:.4f}%！")
    
    # 跑通一下前向传播
    # 1. 预计算极短的 RoPE
    SEQ_LEN = 5
    cos, sin = precompute_freqs_cis(D_MODEL // N_HEADS, SEQ_LEN)
    
    # 2. 伪造输入数据并计算
    x_dummy = torch.randn(1, SEQ_LEN, D_MODEL)
    out = attn_layer(x_dummy, cos, sin)
    
    print(f"\n前向传播测试成功，输出形状: {out.shape}")