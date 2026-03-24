import torch
import torch.nn as nn
import time

# ==========================================
# 终极形态: 支持一键合并权重的 LoRA 层
# ==========================================
class LoRALinearDeploy(nn.Module):
    def __init__(self, in_features: int, out_features: int, r: int = 8, lora_alpha: int = 16):
        super().__init__()
        
        # 1. 原生权重
        self.linear = nn.Linear(in_features, out_features, bias=False)
        self.linear.weight.requires_grad = False

        # 2. LoRA 旁路
        self.r = r
        self.scaling = lora_alpha / r
        self.lora_A = nn.Linear(in_features, r, bias=False)
        self.lora_B = nn.Linear(r, out_features, bias=False)

        # 初始化
        nn.init.kaiming_uniform_(self.lora_A.weight)
        nn.init.zeros_(self.lora_B.weight)

        self.merged = False
    
    def merge_weights(self):
        if self.merged:
            print("已经合并过了，无需重复操作。")
            return

        # 【微观核心 2：矩阵乘法】
        # lora_B.weight 形状: (out_features, r)
        # lora_A.weight 形状: (r, in_features)
        # 乘积 delta_w 形状: (out_features, in_features)
        delta_w = torch.matmul(self.lora_B.weight, self.lora_A.weight) * self.scaling

        # 使用 .data 进行原地修改，避开 Autograd 的追踪
        self.linear.weight.data += delta_w

        self.merged = True

    def forward(self, x):
        """
        前向传播：根据是否合并，切换计算路线
        """
        if self.merged:
            # 部署模式：零延迟，直接走原生线路！
            return self.linear(x)
        else:
            # 训练模式：兵分两路
            return self.linear(x) + self.lora_B(self.lora_A(x)) * self.scaling
        
# ==========================================
# 测试主函数 (见证数学意义上的完美等价)
# ==========================================
if __name__ == '__main__':
    D_IN, D_OUT, R = 4096, 4096, 8
    
    # 实例化网络
    layer = LoRALinearDeploy(D_IN, D_OUT, r=R)
    
    # 模拟训练过程：为了让结果明显，我们强行给 B 矩阵赋一些随机值
    # (打破它全 0 的初始状态，假装它已经学到了知识)
    nn.init.normal_(layer.lora_B.weight, mean=0, std=0.01)
    
    # 伪造一个输入数据
    x = torch.randn(1, 10, D_IN)
    
    print("\n--- 1. 训练态 (未合并) 的输出 ---")
    # 强制让 CPU 算慢一点以便我们能测量时间
    start_t = time.perf_counter()
    out_unmerged = layer(x)
    time_unmerged = time.perf_counter() - start_t
    print(f"未合并前向传播耗时: {time_unmerged * 1000:.4f} ms")
    
    print("\n--- 2. 执行熔炼 ---")
    layer.merge_weights()
    
    print("\n--- 3. 部署态 (已合并) 的输出 ---")
    start_t = time.perf_counter()
    out_merged = layer(x)
    time_merged = time.perf_counter() - start_t
    print(f"已合并前向传播耗时: {time_merged * 1000:.4f} ms")
    
    print("\n--- 4. 严苛的数学等价性检验 ---")
    # 检查两个张量是否在浮点误差允许的范围内完全一致
    diff = torch.max(torch.abs(out_unmerged - out_merged)).item()
    print(f"两次输出的最大数值差异: {diff:.8f}")
    
    if diff < 1e-5:
        print(">> 大满贯验证通过！合并前后的输出在数学上是 100% 绝对等价的！")
        print(">> 你得到了一个智商更高，但推理速度和原版一样快的完美模型。")
    else:
        print("没有成功")