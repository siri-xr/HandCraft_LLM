import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================
# 支持 KV Cache 的多头注意力机制
# ==========================================
class KVCacheAttention(nn.Module):
    def __init__(self, d_model: int = 512, n_heads: int = 8):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x:torch.Tensor, kv_cache:tuple=None):
        """
        前向传播
        :param x: 当前输入的张量。
                  在预填充(Prefill)阶段，形状是 (batch, seq_len, d_model)
                  在生成(Decoding)阶段，形状是 (batch, 1, d_model) <-- 每次只进一个词！
        :param kv_cache: 历史缓存，格式为 (past_K, past_V)
        :return: (当前步的输出张量, 更新后的 kv_cache)
        """
        batch_size, seq_len, _ = x.shape

        # 1. 无论是一次性输入一句话，还是只输入一个词，都先计算当下的 Q, K, V
        xq = self.W_q(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1,2)
        xk = self.W_k(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1,2)
        xv = self.W_v(x).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1,2)

        # 此时 xq, xk, xv 的形状都是 (batch, n_heads, seq_len, head_dim)
        
        # 2. 核心微观操作：更新 KV Cache
        if kv_cache is not None:
            # past_k, past_v shape = [batch, n_heads, past_seq_len, head_dim]
            past_k, past_v = kv_cache
            # 沿着 seq_len 维度 (dim=2) 进行拼接
            # 把以前的记忆和当前的词 拼在一起
            xk = torch.cat([past_k, xk], dim=2)
            xv = torch.cat([past_v, xv], dim=2)

        # 将当前的完整 K, V 打包成新的 cache，准备传给下一步
        new_kv_cache = (xk, xv)

        # 3. 计算注意力
        # xq 的 seq_len 通常是1，但 xk 的 seq_len 是一只在增长的历史总长度 L
        # scores 的形状: (batch, n_heads, 1, head_dim) @ (batch, n_heads, head_dim, L) 
        #             -> (batch, n_heads, 1, L)
        scores = torch.matmul(xq, xk.transpose(-2,-1)) / (self.head_dim ** 0.5)
        
        # 注意：在自回归 Decoding 阶段，由于 xq 永远只有当前最新的 1 个词，
        # 它天然只能看到过去所有的词，不会看到未来，所以这里甚至连 Mask 都不需要加！
        probs = F.softmax(scores, dim = -1)

        # 4. 乘以 Value
        # (batch, n_heads, 1, L) @ (batch, n_heads, L, head_dim) -> (batch, n_heads, 1, head_dim)
        output = torch.matmul(probs, xv)

        # 5. 恢复形状输出
        output = output.transpose(1,2).contiguous().view(batch_size, seq_len, self.d_model)
        output = self.W_o(output)

        return output, new_kv_cache

# ==========================================
# 测试主函数 (见证性能提升的微观本质)
# ==========================================
if __name__ == '__main__':
    D_MODEL = 64
    N_HEADS = 2
    
    # 实例化模型
    attn = KVCacheAttention(d_model=D_MODEL, n_heads=N_HEADS)
    # 为了保证对比测试的准确性，关闭梯度
    attn.eval() 
    
    print("--- 场景 1: 没有 KV Cache 的传统生成 (傻瓜式重复) ---")
    # 假设我们已经生成了 3 个词 [A, B, C]
    history_tokens = torch.randn(1, 3, D_MODEL) 
    
    # 现在预测第 4 个词，传统方法要把 3 个词全塞进去，取最后一个输出
    out_traditional, _ = attn(history_tokens)
    # 提取最后一个 Token 的特征向量
    feature_traditional = out_traditional[:, -1:, :]
    print(f"传统计算提取的特征形状: {feature_traditional.shape}")
    
    print("\n--- 场景 2: 使用 KV Cache 的现代生成 (极致优雅) ---")
    # 第 1 步：Prefill (预填充) 阶段。我们先把前 2 个词 [A, B] 喂进去，建立初始 Cache
    token_1_2 = history_tokens[:, 0:2, :] 
    _, current_cache = attn(token_1_2)
    print(f"建立 Cache！当前 Cache 中 K 的序列长度: {current_cache[0].shape[2]}")
    
    # 第 2 步：Decoding (解码) 阶段。现在轮到预测第 3 个词 [C] 的输出了！
    # 【惊艳之处】：我们只传入第 3 个词这 1 个 Token！
    token_3 = history_tokens[:, 2:3, :] 
    out_with_cache, updated_cache = attn(token_3, kv_cache=current_cache)
    
    print(f"使用 Cache 计算提取的特征形状: {out_with_cache.shape}")
    print(f"更新后 Cache 中 K 的序列长度: {updated_cache[0].shape[2]}")
    
    # 验证两次计算的数值是否完全一致 (存在极小的浮点数误差是正常的)
    diff = torch.max(torch.abs(feature_traditional - out_with_cache))
    print(f"\n两次计算的数值最大差异: {diff.item():.6f}")
    if diff < 1e-5:
        print(">> 测试通过！两种方法计算结果完全一致，但使用 KV Cache 避免了 O(N^2) 的重复矩阵相乘！")