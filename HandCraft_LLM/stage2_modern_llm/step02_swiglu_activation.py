import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================
# 现代大模型的标配：基于 SwiGLU 的前馈神经网络
# ==========================================

class SwiGLUFeedForward(nn.Module):
    def __init__(self, d_model: int = 512, d_ff: int = None, dropout: float = 0.1):
        """
        初始化 SwiGLU FFN
        :param d_model: 模型的特征维度
        :param d_ff: 隐藏层维度。注意：为了保持参数量与原版 Transformer 一致，
                     大模型通常不会使用 4 倍的 d_model，而是使用 8/3 倍。
        """
        super(SwiGLUFeedForward, self).__init__()
        # 【微观机制：参数量平衡魔法】
        # 经典 FFN 只有两层参数 (W1, W2)，中间维度是 4 * d_model
        # SwiGLU 有三层参数 (W1, W2, W3)。为了让总计算量不变，
        # LLaMA 等模型通常把隐藏层维度缩小，一般取 (8/3) * d_model，然后再向上取整。
        if d_ff is None:
            hidden_dim = int(2 * d_model * 4 / 3)
            # 通常还会将 hidden_dim 对齐到某个固定数值（比如 256 的倍数）以优化 GPU 计算
            # 这里为了简单，我们直接使用缩放后的值
            self.d_ff = hidden_dim
        else:
            self.d_ff = d_ff
        
        # W1 : 负责生产“门控信号” (Gate)
        self.w1 = nn.Linear(d_model, self.d_ff, bias=False)
        # W3:负责生成“线性内容” Value
        self.w3 = nn.Linear(d_model, self.d_ff, bias=False)

        # W2:负责将相乘后的特征映射回 d_model
        self.w2 = nn.Linear(self.d_ff, d_model, bias=False)

        # 注意：现代大模型的 Linear 层通常会去掉 bias (bias=False)
        # 这也是为了极简和提升计算速度，同时在极大规模数据下，bias 的作用微乎其微。

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        """
        # 1 兵分两路，分别计算 Gate 和 Value
        gate = self.w1(x)
        value = self.w3(x)

        # 2 Gate 通过 SiLU 激活函数，pytorch中自带F.silu
        # SiLU 公式: x * sigmoid(x) 它是平滑的，且在负数区域有一点点非零梯度
        activated_gate = F.silu(gate)

        # 3. 将 Gate 和 Value 逐元素相乘
        # 这一步是 SwiGLU 的灵魂：动态特征过滤
        swiglu_out = activated_gate * value

        # 4. 最后通过 W2 映射回原始维度
        return self.dropout(self.w2(swiglu_out))

# ==========================================
# 测试主函数 (微观机制验证与对比)
# ==========================================
if __name__ == '__main__':
    BATCH_SIZE = 2
    SEQ_LEN = 10
    D_MODEL = 512
    
    print("--- 现代激活机制 SwiGLU 测试 ---")
    
    # 模拟输入
    dummy_input = torch.randn(BATCH_SIZE, SEQ_LEN, D_MODEL)
    print(f"输入张量形状: {dummy_input.shape}")
    
    # 实例化 SwiGLU
    modern_ffn = SwiGLUFeedForward(d_model=D_MODEL)
    
    # 前向传播
    output = modern_ffn(dummy_input)
    
    print(f"输出张量形状: {output.shape} <-- 期望是 (2, 10, 512)")
    print(f"SwiGLU 内部隐藏层维度 (d_ff): {modern_ffn.d_ff} <-- 这是经过平衡计算后的维度")
    
    # 验证一下我们没有写错代码，张量内部能正常计算且没有出现 NaN
    print(f"计算是否出现 NaN: {torch.isnan(output).any().item()}")
    print("测试通过！你的大模型心脏已经换上了涡轮增压引擎。")

    