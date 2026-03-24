import torch
import torch.nn.functional as F

# ==========================================
# 核心功能: 带有温度控制的采样策略
# ==========================================
def temperature_sample(logits: torch.Tensor, temperature:float=1.0):
    """
    根据温度系数对 logits 进行采样
    :param logits: 模型最后一层输出的原始打分，形状通常为 (batch_size, vocab_size) 或 (vocab_size,)
    :param temperature: 温度系数 T
    :return: 采样出的 Token ID
    """
    # 【微观边界情况处理】
    # 如果温度为 0，相当于要求绝对的确定性，直接退化为贪婪搜索 (Greedy Search)
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1)

    # 1. 应用温度缩放(Temperature Scaling)
    # 把所有的原始打分除以温度 T
    # 相对大小发生着的差距发生着变化
    scaled_logits = logits / temperature

    # 2. 计算 Softmax 概率分布
    # dim=-1 确保在词汇表的维度上进行概率归一化
    probs = F.softmax(scaled_logits, dim=-1)

    # 3. 根据概率分布进行随机采样
    # torch.multinomial 是 PyTorch 提供的多项式分布采样函数。
    # 它会根据 probs 中定义的概率大小来“掷骰子”。概率越大的位置，被抽中的几率越高。
    # num_samples=1 表示我们只需要抽出 1 个词。
    sampled_id = torch.multinomial(probs, num_samples=1)
    return sampled_id

# ==========================================
# 测试主函数 (见证概率被“扭曲”的过程)
# ==========================================
if __name__ == '__main__':
    # 假设我们的词表只有 4 个词：[苹果, 香蕉, 汽车, 狗]
    # 这是大模型吐出的原始 Logits
    mock_logits = torch.tensor([[10.0, 8.0, 5.0, 2.0]])
    
    print(f"原始 Logits: {mock_logits.tolist()[0]}")
    
    # 测试三种不同的温度
    temperatures = [0.1, 1.0, 2.0]
    
    for t in temperatures:
        print(f"\n--- 温度 T = {t} ---")
        
        # 为了直观打印出被扭曲后的概率分布，我们单独算一下
        scaled = mock_logits / t
        probs = F.softmax(scaled, dim=-1)
        # 将概率转为百分比方便阅读
        prob_percentages = [f"{p*100:.2f}%" for p in probs[0].tolist()]
        print(f"Softmax 概率分布: {prob_percentages}")
        
        # 模拟 10 次采样，看看模型在当前温度下的“行为模式”
        # 你会发现：
        # T=0.1 时，几乎 10 次全都是抽中索引 0 (苹果)
        # T=2.0 时，偶尔能抽中索引 1 (香蕉) 甚至索引 2 (汽车)
        samples = [temperature_sample(mock_logits, temperature=t).item() for _ in range(10)]
        print(f"连续抽样 10 次的结果: {samples}")

"""
单纯的温度采样有一个致命弱点。
当词表达到几万级别时，即使温度 $T=1.0$，那成千上万个极低概率的“长尾词”（比如生僻字、乱码）加在一起的概率总和依然不小。
一旦抽中一次，模型就会瞬间“胡言乱语”。
为了彻底切断这种长尾灾难，我们需要在采样前加入硬性截断机制。
这就是为什么当今大模型的接口参数里，永远都有 Top-k 和 Top-p。
"""