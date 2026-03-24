import os
import sys

# 自动获取当前文件所在的根目录 (HandCraft_LLM) 并加入环境
# 这样无论你的项目放在 C 盘还是 D 盘都能运行
root_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_path not in sys.path:
    sys.path.insert(0, root_path)

import torch
import torch.nn.functional as F

from stage4_decoding.step01_temperature_sampling import temperature_sample

# ==========================================
# 核心功能: 带有 Top-k 截断的采样策略
# ==========================================
def top_k_sample(logits:torch.Tensor,k:int=50, temperature:float=1.0):
    """
    Top-k 采样
    :param logits: 模型最后一层的输出，形状 (batch_size, vocab_size)
    :param k: 只保留排名前 k 的词。如果 k=0，则不进行截断。
    :param temperature: 温度系数
    :return: 采样出的 Token ID
    """
    # 0. 复制一份 logits 避免修改原始张量 (防范原地操作导致的意外 bug)\
    logits = logits.clone()

    # 1. 【微观核心：Top-k 过滤】
    if k > 0:
        # 保护机制: k 不能超过词表的最大长度
        k = min(k, logits.size(-1))

        # torch.topk 是 Pytorch 提供的高效排序函数
        # 它返回两个张量: 前k大的值,前k大的值的索引
        # top_values 的形状是 (batch_size, k)
        top_values, _ = torch.topk(logits, k, dim=-1)

        # 提取及格线 (阈值)：即每个 batch 中第 k 大的那个值
        # 使用 [:, -1] 取出最后一个元素，然后 unsqueeze(1) 保持维度形状为 (batch_size, 1) 
        # 以便后续进行广播比较
        kth_values = top_values[:, -1].unsqueeze(1)

        # 掩码打击!
        # 将所有严格小于及格线的 logits 强行替换为负无穷
        logits[logits < kth_values] = -float('Inf')
    
    # 2. 过滤完成后,复用上一节写好的温度采样机制
    # (内部包含了除以 temperature 和 Softmax + multinomial 的过程)
    return temperature_sample(logits, temperature)

# ==========================================
# 测试主函数 (见证差生被“开除”的过程)
# ==========================================
if __name__ == '__main__':
    # 假设我们的词表有 6 个词：[苹果, 香蕉, 汽车, 狗, 乱码A, 乱码B]
    # Logits 打分如下：
    mock_logits = torch.tensor([[10.0, 9.0, 8.5, 8.0, 2.0, -5.0]])
    
    print(f"原始 Logits 打分: {mock_logits.tolist()[0]}")
    
    # 我们设置 k = 3，只让前 3 名参与抽奖
    K_VAL = 3
    TEMP = 1.0
    
    print(f"\n--- 执行 Top-{K_VAL} 截断 ---")
    
    # 为了直观展示，我们手动拆解一下内部发生的变化
    top_v, _ = torch.topk(mock_logits, K_VAL)
    threshold = top_v[:, -1].item()
    print(f"1. 找到前 {K_VAL} 名的分数: {top_v.tolist()[0]}")
    print(f"2. 确定及格线 (阈值): {threshold}")
    
    # 模拟掩码操作
    masked_logits = mock_logits.clone()
    masked_logits[masked_logits < threshold] = -float('Inf')
    print(f"3. 掩码打击后的 Logits: {masked_logits.tolist()[0]}")
    
    # 计算最终的 Softmax 概率
    probs = F.softmax(masked_logits / TEMP, dim=-1)
    prob_percentages = [f"{p*100:.2f}%" for p in probs[0].tolist()]
    print(f"4. 重新分配后的 Softmax 概率: {prob_percentages}")
    
    print("\n结论：你可以看到，排在后面的词概率变成了绝对的 0.00%。")
    print("模型现在无论掷多少次骰子，都绝对不可能抽到'乱码'了！")
    
    # 实际调用我们封装好的函数
    sampled_id = top_k_sample(mock_logits, k=K_VAL, temperature=TEMP)
    print(f"\n最终采样结果: 抽中了词表索引 [{sampled_id.item()}]")

"""
这一步你需要留意的工程微操：dim=-1 与 广播机制
在代码 logits[logits < kth_values] = -float('Inf') 中，隐藏着 PyTorch 极其强大的张量运算能力：

logits 的形状是 (batch_size, vocab_size)（比如 (2, 32000)）。

kth_values 的形状是 (batch_size, 1)（比如 (2, 1)）。

当执行 < 比较操作时，PyTorch 会利用广播机制（Broadcasting），自动将 kth_values 的那个 1 复制扩展成 32000。
这意味着，它会自动用 Batch 0 的阈值去卡 Batch 0 里的 32000 个词；
用 Batch 1 的阈值去卡 Batch 1 里的 32000 个词。
全程无需写 for 循环，在 GPU 底层瞬间完成几十万次比较和赋值！
"""

"""
Top-k 解决了一个大问题，但它自己也带来了一个新问题：过于一刀切（死板）。
场景 A（平局）： 假设前 10 个词的分数都极高（比如 [10, 9.9, 9.8... 9.1]），大家都很合适。
如果你设置 $k=3$，强行踢掉后面 7 个极度合理的词，模型的表达就会变得单调。
场景 B（一枝独秀）： 假设第 1 个词分数极高（15.0），第 2 个词分数就断崖式下跌（2.0）。
如果你设置 $k=3$，保镖还是会把第 2、第 3 名放进来。这在本质上依然放进来两个“烂词”。
太死板了，只认名次，不认分差！
"""