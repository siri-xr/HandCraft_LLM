import os
import sys

# 自动获取当前文件所在的根目录 (HandCraft_LLM) 并加入环境
# 这样无论你的项目放在 C 盘还是 D 盘都能运行
root_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_path not in sys.path:
    sys.path.insert(0, root_path)

import torch
import torch.nn as nn
import torch.optim as optim

# 导入我们在 step01 写的 LoRA 线性层
from stage5_fine_tuning.step01_lora_linear import LoRALinear

# ==========================================
# 核心功能: 模拟 LoRA 的前向传播、计算 Loss 与反向更新
# ==========================================
def simulate_lora_training():
    D_MODEL = 512
    R = 8
    BATCH_SIZE = 2
    SEQ_LEN = 10
    
    print("--- 1. 初始化模型与优化器 ---")
    # 实例化 LoRA 层
    lora_layer = LoRALinear(in_features=D_MODEL, out_features=D_MODEL, r=R)
    
    # 【微观核心 1：配置优化器】
    # 我们绝对不能把模型的所有参数都扔给优化器！
    # 必须过滤出 requires_grad == True 的参数（即只有 A 和 B 矩阵）
    trainable_params = [p for p in lora_layer.parameters() if p.requires_grad]
    
    # 使用大模型微调常用的 AdamW 优化器，学习率稍微设大一点以便观察
    optimizer = optim.AdamW(trainable_params, lr=1e-3)
    
    # 定义一个简单的均方误差损失函数 (MSE)
    loss_fn = nn.MSELoss()

    print("\n--- 2. 准备数据与前向传播 ---")
    # 伪造输入数据 X
    X = torch.randn(BATCH_SIZE, SEQ_LEN, D_MODEL)
    # 伪造目标标签 Y_target (假设这是我们希望模型输出的正确答案)
    Y_target = torch.randn(BATCH_SIZE, SEQ_LEN, D_MODEL)
    
    # 前向传播
    Y_pred = lora_layer(X)
    
    print("\n--- 3. 反向传播前的梯度状态检查 ---")
    # .grad 属性存储了反向传播计算出的梯度矩阵
    print(f"原生 W 矩阵的梯度: {lora_layer.linear.weight.grad}")
    print(f"LoRA A 矩阵的梯度: {lora_layer.lora_A.weight.grad}")
    
    print("\n--- 4. 计算 Loss 并反向传播 (洪荒之力释放) ---")
    # 计算预测值和真实值之间的差距
    loss = loss_fn(Y_pred, Y_target)
    print(f"当前 Loss 值: {loss.item():.4f}")
    
    # 【微观核心 2：反向传播】
    # 这一行代码触发了底层的 C++ 自动微分引擎，沿着计算图往回求导
    loss.backward()
    
    print("\n--- 5. 反向传播后的梯度状态大揭秘 ---")
    print(f"原生 W 矩阵的梯度: {lora_layer.linear.weight.grad}  <-- 被完美冻结，没有消耗任何显存！")
    
    # A 和 B 的梯度不再是 None 了，它们包含了更新的方向和幅度
    grad_A = lora_layer.lora_A.weight.grad
    grad_B = lora_layer.lora_B.weight.grad
    print(f"LoRA A 矩阵的梯度形状: {grad_A.shape} | 是否为空: {grad_A is None}")
    print(f"LoRA B 矩阵的梯度形状: {grad_B.shape} | 是否为空: {grad_B is None}")
    
    print("\n--- 6. 优化器更新参数 (模型正在进化) ---")
    # 记录更新前 A 矩阵的某一个权重值
    weight_before = lora_layer.lora_A.weight[0, 0].item()
    
    # 优化器根据刚才算出的梯度，正式修改 A 和 B 的权重
    optimizer.step()
    # 清空梯度，为下一次循环做准备
    optimizer.zero_grad()
    
    # 记录更新后的值
    weight_after = lora_layer.lora_A.weight[0, 0].item()
    print(f"LoRA A 矩阵某个权重值变化: {weight_before:.6f} -> {weight_after:.6f}")
    print(">> 结论：虽然巨大的主干网络纹丝不动，但微小的旁路网络已经悄悄学会了新的数据特征！")

if __name__ == '__main__':
    simulate_lora_training()