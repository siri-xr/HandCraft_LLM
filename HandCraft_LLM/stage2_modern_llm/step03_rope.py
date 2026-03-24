import torch
import torch.nn as nn

# 在 LLaMA 的实现中，它不是相邻结对，而是前半部分和后半部分结对。
# 假设输入向量 $x = [x_1, x_2, x_3, x_4]$，其中 $(x_1, x_3)$ 是一对，$(x_2, x_4)$ 是一对。

# ==========================================
# 模块 1: 预计算旋转频率 (Precompute Frequencies)
# ==========================================
def precompute_freqs_cis(dim:int, end:int, theta:float = 10000.0):
    """
    预先计算所有可能位置的 cos 和 sin 值
    :param dim: 每个注意力头的维度 (d_k)
    :param end: 支持的最大序列长度 (比如 2048 或 4096)
    :param theta: 基础频率 (大模型通常用 10000.0，长文本模型可能调大如 500000.0)
    :return: 预计算好的 cos 和 sin 张量，形状为 (end, dim/2)
    """
    # 1. 计算频率: freq_i = 10000^(-2i/d)
    # 取值范围 i 从 0 到 dim / 2 (不包括 dim/2)
    # 注意公式: 这里用 dim // 2 是因为实部虚部各占了一半

    # 生成 [0, 2, 4, ... , dim-2] 的偶数序列，对应公式里的 2i 部分，长度为 dim/2
    # 因为 RoPE 是把维度两两成对（实部和虚部）进行旋转的。
    # 一个 64 维的向量有 32 对，所以我们只需要 32 个不同的频率。
    even_indices = torch.arange(0, dim, 2).float()
    # 计算指数部分 2i / d, 将偶数序列除以总维度，此时的值域在 [0,1) 之间
    exponents = even_indices / dim
    # 计算底数的幂， 公式的分母部分
    base_powers = theta ** exponents
    # 取倒数，得到最终的频率
    freqs = 1.0 / base_powers

    # 2. 生成绝对位置序列:[0,1,2,...,end-1]
    t = torch.arange(end, device=freqs.device, dtype=torch.float32)

    # 3. 计算外积，得到每个位置每个维度的旋转弧度
    # freqs.shape = (dim/2,) t.shape=(end,)
    # theta_matrix.shape = (end, dim/2)
    # 因为 \theta_i = position * freq_i
    theta_matrix = torch.outer(t, freqs)

    # 为了与 LLaMA 源码保持一致，我们将其直接计算为 cos 和 sin
    # 后续计算时，我们会把这半维度的 cos/sin 复制一份变成全维度
    freqs_cos = torch.cos(theta_matrix)
    freqs_sin = torch.sin(theta_matrix)

    return freqs_cos, freqs_sin

# ==========================================
# 模块 2: 向量旋转核心逻辑 (Rotate Half)
# ==========================================
def rotate_half(x:torch.Tensor) -> torch.Tensor:
    """
    将输入张量的最后一个维度的后半部分移到前面并取负
    输入: [x1, x2, ..., x_{d/2}, y1, y2, ..., y_{d/2}]
    输出: [-y1, -y2, ..., -y_{d/2}, x1, x2, ..., x_{d/2}]
    这完美对应了复数旋转中的 (-x_1*sin, x_0*sin) 逻辑。
    """
    half_dim = x.shape[-1] // 2
    # 前半部分 （实部）
    x1 = x[...,:half_dim]
    # 后半部分（虚部）
    x2 = x[...,half_dim:]
    # 拼接并取负
    return torch.cat((-x2,x1), dim=-1)

# ==========================================
# 模块 3: 应用旋转位置编码 (Apply RoPE)
# ==========================================
def apply_rotary_emb(xq: torch.Tensor, xk: torch.Tensor, 
                     freqs_cos: torch.Tensor, freqs_sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    将预计算的 cos 和 sin 应用到 Query 和 Key 上。
    :param xq: Query 张量，形状如 (batch, seq_len, n_heads, head_dim)
    :param xk: Key 张量，形状如 (batch, seq_len, n_heads, head_dim)
    :param freqs_cos: 当前序列长度的 cos 缓存，形状需广播为一致
    :param freqs_sin: 当前序列长度的 sin 缓存，形状需广播为一致
    """
    # LLaMA 技巧：把一半维度的 cos/sin 沿着最后一个维度复制拼接，拼成完整的 head_dim
    # 例如：[cos_0, cos_1] 变成 [cos_0, cos_1, cos_0, cos_1]
    # 在 LLaMA 的实现中，它不是相邻结对，而是前半部分和后半部分结对。
    # 假设输入向量 $x = [x_1, x_2, x_3, x_4]$，其中 $(x_1, x_3)$ 是一对，$(x_2, x_4)$ 是一对。
    # 频率只有一半： 维度是 4，但旋转只需要 2 个角度 $\theta_1, \theta_2$。
    # 计算好的 freqs_cos： 是 [c1, c2]（对应 $\theta_1, \theta_2$ 的余弦）。
    # 直接做 x * freqs_cos，维度对不上（4 vs 2）。 所以把 [c1, c2] 复制一遍，变成 [c1, c2, c1, c2]。
    # cos 和 sin 的维度是 (Seq_Len, head_dim)，因为频率 i 本来是由d_model 确定下来的，但现在是多头
    cos = torch.cat([freqs_cos, freqs_cos], dim=-1)
    sin = torch.cat([freqs_sin, freqs_sin], dim=-1)

    # 调整维度以支持广播 (假设 xq 的维度是 4 维: batch, seq, head, dim)
    # 我们需要把 cos 和 sin 的形状从 (seq_len, head_dim) 变成 (1, seq_len, 1, head_dim)
    cos = cos.unsqueeze(0).unsqueeze(2)
    sin = sin.unsqueeze(0).unsqueeze(2)

    # 核心公式: Q_rotated = (Q * cos) + (rotated_half(Q) * sin)
    xq_out = (xq * cos) + (rotate_half(xq) * sin)
    xk_out = (xk * cos) + (rotate_half(xk) * sin)

    return xq_out, xk_out

# ==========================================
# 测试主函数 (验证你的笔记中提到的三大核心性质)
# ==========================================
if __name__ == "__main__":
    HEAD_DIM = 6
    MAX_LEN = 128

    print("--- 现代大模型 RoPE 机制测试 ---")

    # 1. 预计算 cos 和 sin
    freqs_cos, freqs_sin = precompute_freqs_cis(dim=HEAD_DIM, end=MAX_LEN)

    # 2. 准备测试向量 (对应你笔记里的数据)
    # 为了适配 batch 和 n_heads 维度，我们将其 reshape 为 (1, 1, 1, HEAD_DIM)
    # 代表: 1个句子，1个词，1个注意力头，6个特征维度
    x = torch.tensor([1, 0, 2, 1, 1, 2]).float().view(1, 1, 1, HEAD_DIM)
    y = torch.tensor([1, 5, 8, 3, 8, 3]).float().view(1, 1, 1, HEAD_DIM)
    
    print(f"\n【验证性质 1：模长不变性（语义保持）】")
    print(f"原始向量 x 模长: {torch.norm(x):.4f}")

    for pos in [0, 1, 10, 100]:
        # 截取对应位置的 cos 和 sin
        cos_pos = freqs_cos[pos:pos+1, :]
        sin_pos = freqs_sin[pos:pos+1, :]
        # 应用旋转
        x_rot, _ = apply_rotary_emb(x, x, cos_pos, sin_pos)
        print(f"位置 {pos} 旋转后模长: {torch.norm(x_rot):.4f}")

    print(f"\n【验证性质 2：相对位置决定注意力分数】")
    # 测试三种距离：距离都为 2 的情况，以及距离为 -2 的情况
    test_positions = [(0, 2), (100, 102), (6, 4)]
    
    for pos_x, pos_y in test_positions:
        cos_x, sin_x = freqs_cos[pos_x:pos_x+1, :], freqs_sin[pos_x:pos_x+1, :]
        cos_y, sin_y = freqs_cos[pos_y:pos_y+1, :], freqs_sin[pos_y:pos_y+1, :]
        
        x_rot, _ = apply_rotary_emb(x, x, cos_x, sin_x) # 只是借用函数，只转 x
        y_rot, _ = apply_rotary_emb(y, y, cos_y, sin_y) # 只是借用函数，只转 y
        
        # 计算点积分数
        # 降维回 1D 计算内积
        dot_product = torch.dot(x_rot.flatten(), y_rot.flatten())
        print(f"词 x (位置 {pos_x}) 与 词 y (位置 {pos_y}) 的内积 (相对距离 {pos_y - pos_x}): {dot_product:.2f}")
