import torch
import torch.nn as nn
import math

# ==========================================
# 核心功能: 带有 LoRA 旁路的线性层 (替代原生 nn.Linear)
# ==========================================
class LoRALinear(nn.Module):
    def __init__(self, in_features:int, out_features:int, r:int = 8, lora_alpha: int = 16, dropout: float = 0.05):
        """
        :param in_features: 输入特征维度
        :param out_features: 输出特征维度
        :param r: 秩 (Rank)。通常取 8, 16, 32 等极小值。控制参数量。
        :param lora_alpha: 缩放因子。用于稳定训练，通常是 r 的 2 倍。
        :param dropout: 防止过拟合的 Dropout 比例。
        """
        super().__init__()

        # 1. 原生权重
        self.linear = nn.Linear(in_features, out_features, bias=False)
        # 强行关闭原生权重的梯度，不让它参与训练更新
        self.linear.weight.requires_grad = False

        # 2. 旁路网络
        self.r = r
        self.lora_alpha = lora_alpha
        # 按照原论文，缩放系数为 alpha / r
        self.scaling = self.lora_alpha / self.r

        # A 矩阵: 负责降维 (in_features -> r)\
        self.lora_A = nn.Linear(in_features, r, bias = False)
        # B 矩阵: 负责升维 (r -> out_features)
        self.lora_B = nn.Linear(r, out_features, bias = False)

        self.dropout = nn.Dropout(p=dropout)

        # 3 执行 lora 矩阵的初始化
        self.reset_parameters()

    def reset_parameters(self):
        """
        初始化矩阵 A 和 B, 保证训练初始状态对原模型零干扰
        """
        # 矩阵 A: 采用 Kaiming 均匀分布随机初始化 (Pytorch Linear 默认)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        # 矩阵 B: 强行初始化为全 0
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x:torch.Tensor):

        base_out = self.linear(x)

        # 第二路：走 LoRA 小道 (先 dropout, 再过 A 降维, 再过 B 升维, 最后乘以缩放因子)
        lora_out = self.lora_B(self.lora_A(self.dropout(x))) * self.scaling

        return base_out + lora_out

# ==========================================
# 测试主函数 (验证 0 干扰初始化与前向传播)
# ==========================================
if __name__ == '__main__':
    # 模拟一个大模型的 Q 投影层 (比如 4096 维)
    # 为了能在 CPU 上快速跑通，我们用小一点的数字：512
    D_MODEL = 512
    R = 8
    
    # 1. 实例化我们的 LoRA 层
    lora_layer = LoRALinear(in_features=D_MODEL, out_features=D_MODEL, r=R)
    
    # 2. 模拟输入数据 (Batch=2, Seq=10, Dim=512)
    x = torch.randn(2, 10, D_MODEL)
    
    print("--- 宏观：参数量对比测试 ---")
    frozen_params = sum(p.numel() for p in lora_layer.linear.parameters())
    trainable_params = sum(p.numel() for p in lora_layer.parameters() if p.requires_grad)
    
    print(f"被冻结的原生参数量: {frozen_params}")
    print(f"新增的可训练 LoRA 参数量: {trainable_params}")
    print(f"-> 仅用 {trainable_params/frozen_params*100:.2f}% 的参数就能微调这个大层！\n")
    
    print("--- 微观：零干扰初始化验证 ---")
    # 为了验证 B 全为 0 的效果，我们必须关闭 Dropout 带来的随机性
    lora_layer.eval() 
    
    # 获取仅通过原生层的输出
    base_out = lora_layer.linear(x)
    # 获取通过带有 LoRA 旁路的整体输出
    lora_out = lora_layer(x)
    
    # 比较两者的差异
    diff = torch.max(torch.abs(base_out - lora_out)).item()
    print(f"原生输出与 LoRA 输出的最大数值差异: {diff}")
    if diff == 0.0:
        print(">> 验证通过！矩阵 B 的全 0 初始化完美生效，LoRA 在初始状态下像空气一样透明。")