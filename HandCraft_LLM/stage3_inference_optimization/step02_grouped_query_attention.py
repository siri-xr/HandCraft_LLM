import torch
import torch.nn as nn
import torch.nn.functional as F

"""
在理论模型里，我们说“8 个 Q 共享 2 个 K”。但在 PyTorch 底层代码里，GPU 其实并不懂什么叫“共享”。
为了能让矩阵乘法跑通，我们必须在送进乘法器之前，强行把 2 个 K 复制粘贴成 8 个 K。

这看起来似乎多做了一步“无用功”，但关键在于：这个复制操作是在当前计算步发生的，用完就立刻丢弃了（被垃圾回收了）。
而真正保存在全局内存中、随着句子变长而无限膨胀的那个 KV Cache 字典，里面存的依然是那少得可怜的“2 个 K”。

用极其廉价的即时计算力（expand），去换取极其昂贵的持久化显存（KV Cache VRAM）。这就是现代 AI 系统工程最美妙的地方。
"""


# ==========================================
# 工具函数: 物理复制 KV 头 (微观核心动作)
# ==========================================
def repeat_kv(x: torch.Tensor, n_rep: int)-> torch.Tensor:
    """
    将 n_kv_heads 复制扩展成 n_heads, 以便与 Q 对齐计算
    :param x: 形状为 (batch_size, seq_len, n_kv_heads, head_dim)
    :param n_rep: 每个 KV 头需要被复制的次数 (n_heads // n_kv_heads)
    :return: 形状为 (batch_size, seq_len, n_heads, head_dim)
    """
    batch_size, seq_len, n_kv_heads, head_dim = x.shape

    if n_rep == 1:
        return x
    
    # 插入一个新维度，形状变化: (B, S, n_kv, D) -> (B, S, n_kv, 1, D)
    x_with_new_dim = x[:, :, :, None, :]

    # 定义扩张后的目标形状,
    # 希望在刚才那个长度为 1 的“空夹层”上，填充 n_rep 个重复的内容
    target_shape = (batch_size, seq_len, n_kv_heads, n_rep, head_dim)

    # 执行逻辑上的维度扩张 (Expand)
    # expand 不会真正复制内存中的数据，它只是通过修改步长（stride）来逻辑上“变多”
    # 比如：[K1, K2] 经过复制 n_rep=2 会变成 [K1, K1, K2, K2] 因为是分组共享，所以要这么做
    expanded_x = x_with_new_dim.expand(target_shape)
    return expanded_x.reshape(batch_size, seq_len, n_kv_heads * n_rep, head_dim)

# ==========================================
# 现代大模型标配: 分组查询注意力 (GQA)
# ==========================================
class GroupedQueryAttention(nn.Module):
    def __init__(self, d_model: int = 512, n_heads: int = 8, n_kv_heads: int = 2):
        """
        :param d_model: 模型总维度
        :param n_heads: Query 头的数量 (必须能被 n_kv_heads 整除)
        :param n_kv_heads: Key 和 Value 头的数量。
                           如果 n_kv_heads == n_heads，这就是传统的 MHA。
                           如果 n_kv_heads == 1，这就是极端的 MQA。
        """
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads

        # 必须能整除，否则无法均匀分组
        assert n_heads % n_kv_heads == 0
        self.n_rep = n_heads // n_kv_heads

        self.head_dim = d_model // n_heads

        # 【微观节省点 1：参数量变少了！】
        # W_q 依然输出完整的 d_model 维度 (n_heads * head_dim)
        self.W_q = nn.Linear(d_model, n_heads * self.head_dim, bias=False)

        # W_k 和 W_v 的输出维度变小了！只有 (n_kv_heads * head_dim)
        # 这意味着模型的权重文件也变小了
        self.W_k = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.W_v = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)

        self.W_o = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
    
    def forward(self, x: torch.Tensor, mask: torch.Tensor = None):
        """
        这里为了专注 GQA 逻辑，暂时省略 KV Cache 和 RoPE 的代码。
        如果是真实推理，存进 Cache 的是复制前（即较小）的 xk 和 xv。
        """
        batch_size, seq_len, _ = x.shape

        # 1. 线性映射得到 Q, K, V
        xq = self.W_q(x)
        xk = self.W_k(x)
        xv = self.W_v(x)

        # 2. # 2. 变形分离出 Head 维度
        # xq 形状: (batch, seq, n_heads, head_dim)
        xq = xq.view(batch_size, seq_len, self.n_heads, self.head_dim)
        # xk, xv 形状: (batch, seq, n_kv_heads, head_dim) <-- 注意这里是较小的 n_kv_heads
        xk = xk.view(batch_size, seq_len, self.n_kv_heads, self.head_dim)
        xv = xv.view(batch_size, seq_len, self.n_kv_heads, self.head_dim)

        # 3. 【核心微观步骤：重复 K 和 V 头以对齐 Q】
        # 经过这一步，xk 和 xv 的形状被物理撑爆到了 (batch, seq, n_heads, head_dim)
        xk = repeat_kv(xk, self.n_rep)
        xv = repeat_kv(xv, self.n_rep)

        # 4. 准备计算点积 (把 seq 和 head 换位)
        xq = xq.transpose(1, 2)  # (batch, n_heads, seq, head_dim)
        xk = xk.transpose(1, 2)
        xv = xv.transpose(1, 2)

        # 5. 标准的 Scaled Dot-Product Attention
        scores = torch.matmul(xq, xk.transpose(-2,-1)) / (self.head_dim ** 0.5)
        if mask is not None:
            scores = scores + mask
        
        probs = F.softmax(scores, dim=-1)
        output = torch.matmul(probs, xv)

        # 6. 合并头并映射输出
        output = output.transpose(1,2).contiguous().view(batch_size, seq_len, -1)
        return self.W_o(output)

# ==========================================
# 测试主函数 (见证显存开销的断崖式下跌)
# ==========================================
if __name__ == '__main__':
    D_MODEL = 512
    N_HEADS = 8
    
    # 场景 1: 传统 MHA (n_kv_heads = 8)
    mha = GroupedQueryAttention(D_MODEL, N_HEADS, n_kv_heads=8)
    # 场景 2: 现代 GQA (n_kv_heads = 2) - 类似 LLaMA 3 8B 的比例 (32/8=4倍压缩)
    gqa = GroupedQueryAttention(D_MODEL, N_HEADS, n_kv_heads=2)
    
    print("--- 宏观参数量对比 ---")
    mha_params = sum(p.numel() for p in mha.parameters())
    gqa_params = sum(p.numel() for p in gqa.parameters())
    print(f"MHA 总参数量: {mha_params}")
    print(f"GQA 总参数量: {gqa_params}")
    print(f"-> 权重体积缩小了约 {100 - (gqa_params/mha_params*100):.1f}%\n")
    
    print("--- 微观 KV Cache 显存对比 (核心意义) ---")
    # 假设我们缓存了 2048 个历史 Token，Batch = 1
    # 对于 1 个头，它的 K 张量大小是 (1, 2048, head_dim)
    head_dim = D_MODEL // N_HEADS
    
    cache_elements_mha = 1 * 2048 * 8 * head_dim * 2 # 乘以2是因为有 K 和 V
    cache_elements_gqa = 1 * 2048 * 2 * head_dim * 2
    
    print(f"MHA 需要缓存的元素个数: {cache_elements_mha}")
    print(f"GQA 需要缓存的元素个数: {cache_elements_gqa}")
    print(f"-> 在极其漫长的推理中，你的显存占用被生生砍掉了 {(8-2)/8 * 100}%！")

