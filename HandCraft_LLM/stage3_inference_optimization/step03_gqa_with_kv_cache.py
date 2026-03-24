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

from stage3_inference_optimization.step02_grouped_query_attention import repeat_kv

# ==========================================
# 终极形态: 支持 GQA 和 KV Cache 的现代注意力机制
# ==========================================
class ModernInferenceAttention(nn.Module):
    def __init__(self, d_model: int=512, n_heads: int=8, n_kv_heads: int=2):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.head_dim = d_model // n_heads

        # Q 是全尺寸的，K 和 V 是缩水版
        self.W_q = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.W_k = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.W_v = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.W_o = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

    def forward(self, x:torch.Tensor, kv_cache:tuple=None):
        """
        :param x: 当前输入张量 (Batch, Seq, D_model)
        :param kv_cache: 历史缓存 (past_K, past_V)
        """
        batch_size, seq_len, _ = x.shape
        # 1. 计算当前的 Q, K, V (K 和 V 的头数是 n_kv_heads)
        xq = self.W_q(x).view(batch_size, seq_len, self.n_heads, self.head_dim)
        xk = self.W_k(x).view(batch_size, seq_len, self.n_kv_heads, self.head_dim)
        xv = self.W_v(x).view(batch_size, seq_len, self.n_kv_heads, self.head_dim)

        # 2. 【核心动作 1：取档与拼接】
        if kv_cache is not None:
            past_k, past_v = kv_cache
            # 沿着 seq_len 维度(dim=1) 拼接历史记录和当前的新 Token
            xk = torch.cat([past_k, xk], dim = 1)
            xv = torch.cat([past_v, xv], dim = 1)

        # 3. 【核心动作 2：存档保存！】
        # 我们把这个极度省空间的 (batch, full_seq_len, n_kv_heads, head_dim) 存起来
        new_kv_cache = (xk, xv)

        # 4. 【核心动作 3：临时克隆】
        # 为了应对计算，强行把 K, V 撑大到 n_heads 以对齐 Q
        xk_repeated = repeat_kv(xk, self.n_rep)
        xv_repeated = repeat_kv(xv, self.n_rep)

        # 5. 准备矩阵乘法 (把 seq_len 和 head 维度换位置)
        # 换位后形状: (batch, n_heads, seq_len, head_dim)
        xq = xq.transpose(1, 2)
        xk_repeated = xk_repeated.transpose(1, 2)
        xv_repeated = xv_repeated.transpose(1, 2)
        
        # 6. 计算 Attention
        scores = torch.matmul(xq, xk_repeated.transpose(-2, -1)) / (self.head_dim ** 0.5)
        probs = F.softmax(scores, dim=-1)
        output = torch.matmul(probs, xv_repeated)
        
        # 7. 合并输出
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        return self.W_o(output), new_kv_cache

# ==========================================
# 测试主函数 (见证最强推理架构的运转)
# ==========================================
if __name__ == '__main__':
    D_MODEL = 512
    N_HEADS = 8
    N_KV_HEADS = 2 # 4倍压缩比！
    HEAD_DIM = D_MODEL // N_HEADS
    
    attn = ModernInferenceAttention(D_MODEL, N_HEADS, N_KV_HEADS)
    
    print("--- 阶段 1: Prefill (预填充历史 Prompt) ---")
    # 假设用户输入了 100 个词的 Prompt
    prompt_tokens = torch.randn(1, 100, D_MODEL)
    out_prefill, cache = attn(prompt_tokens)
    
    print(f"预填充输出形状: {out_prefill.shape}")
    print(f"Cache 中 K 的真实头数: {cache[0].shape[2]} <-- 只有 2 个头！极大节省显存！")
    print(f"Cache 中 K 的序列长度: {cache[0].shape[1]}")
    
    print("\n--- 阶段 2: Decoding (自回归生成下一个词) ---")
    # 吐出第 101 个词，此时我们只传 1 个 Token 进去，并带上刚才的 cache
    new_token = torch.randn(1, 1, D_MODEL)
    out_decode, new_cache = attn(new_token, kv_cache=cache)
    
    print(f"单步解码输出形状: {out_decode.shape}")
    print(f"Cache 中 K 的序列长度更新为: {new_cache[0].shape[1]} <-- 历史长度从 100 变成了 101！")
    
    print("\n恭喜！你不仅搞懂了它们是怎么运行的，还清晰地掌控了显存是如何被完美压榨的！")
