import torch
import torch.nn.functional as F
"""
宏观结论：Top-p 能根据当前概率分布的“平缓”或“陡峭”程度，动态且智能地调整候选词的数量。

微观原理：累积与平移的张量艺术在 PyTorch 的张量世界里，实现这种“动态预算截断”需要经过 5 个极其精巧的微观步骤：
排序 (Sort)： 把所有 Logits 从大到小排好队，把对应的概率也算出来。
累加 (Cumsum)： 把排好队的概率一个个加起来，生成一个“累加概率数组”。
    概率：[0.5, 0.3, 0.1, ...]
    累加：[0.5, 0.8, 0.9, ...]
寻找越界点 (Masking)： 找出累加值大于 $p$ 的位置。如果 $p=0.85$：
    越界判断：[False, False, True, ...]
【核心微观细节：向右平移】： 这是极其关键的一步！
    在上面这个例子里，第 3 个词的加入让累加值达到了 0.9（超过了 0.85）。
    我们必须把这个越界的词也保留下来！ 因为如果不保留它，总概率只有 0.8，没达到 0.85 的预算。
    所以我们要把掩码数组向右平移一位，变成 [False, False, False, True]，
    并强制第 1 个词永远为 False。
恢复原位 (Scatter)： 我们刚才把数组打乱排序了，现在需要把 $-\infty$ 塞回它们原本对应的索引里。
"""
# ==========================================
# 核心功能: 带有 Top-p (Nucleus) 的采样策略
# ==========================================
def top_p_sample(logits:torch.Tensor, p:float=0.9, tempreature:float=1.0):
    """
    Top-p 采样 (核采样)
    :param logits: 形状为 (batch_size, vocab_size)
    :param p: 累积概率阈值 (0.0 到 1.0)
    :param temperature: 温度系数
    """
    # 0. 保护原始数据并应用温度
    logits = logits.clone() / tempreature

    # 1. 降序排序 Logits
    # sorted_logits 是排好序的值，sorted_indices 是它们在原数组中的位置(门牌号)
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)

    # 2. 计算累计概率 (Cumulative Sum)
    # Notes: 必须先通过 Softmax 转成概率,再去算累加
    sorted_probs = F.softmax(sorted_logits, dim=-1)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

    # 3. 找到需要被剔除的索引 (累积概率 > p 的部分)
    sorted_indices_to_remove = cumulative_probs > p

    # 4. 【微观细节：向右平移一位】
    # 将掩码向右平移，确保那个刚好使累积概率超过 p 的 Token 被保留
    # clone() 是为了防止原地修改带来的不可预知错误
    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
    # 强制永远保留概率最大的那个词，哪怕它的概率已经大于 p
    sorted_indices_to_remove[..., 0] = 0

    # 5. 掩码打击！把要剔除的地方变成负无穷
    sorted_logits[sorted_indices_to_remove] = -float('Inf')

    # 6. 【微观细节：物归原主 (Scatter)】
    # 把打乱排序并打好掩码的 logits，根据 sorted_indices 放回原来的位置
    # scatter_ 的作用：把 src 里的数据，按照 index 提供的索引，扔回 dim 指定的维度里
    logits.scatter_(dim=-1, index=sorted_indices, src=sorted_logits)

    # 7. 重新归一化并采样
    probs = F.softmax(logits, dim=-1)
    sampled_id = torch.multinomial(probs, num_samples=1)

    return sampled_id

# ==========================================
# 测试主函数 (见证 Top-p 的动态伸缩能力与实际采样)
# ==========================================
if __name__ == '__main__':
    # 我们测试两种不同的概率分布：
    # 分布 A: 悬殊极大 (一枝独秀)。词 0 占绝对优势。
    logits_spiky = torch.tensor([[10.0, 2.0, 1.0, 0.5, 0.1, -1.0]])
    
    # 分布 B: 极其平缓 (众生平等)。前几个词分数差不多。
    logits_flat = torch.tensor([[5.0, 4.9, 4.8, 4.7, 4.6, 4.5]])
    
    P_VAL = 0.9 # 我们的预算是 90%
    
    def analyze_top_p(logits, name):
        print(f"\n--- 测试分布: {name} ---")
        probs = F.softmax(logits, dim=-1)
        prob_percentages = [f"{p*100:.1f}%" for p in probs[0].tolist()]
        print(f"原始概率分布: {prob_percentages}")
        
        # 排序并计算累加概率
        sorted_logits, _ = torch.sort(logits, descending=True)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        cum_percentages = [f"{p*100:.1f}%" for p in cum_probs[0].tolist()]
        print(f"累加概率轨迹: {cum_percentages}")
        
        kept_count = (cum_probs <= P_VAL).sum().item() + 1
        print(f"预算 P={P_VAL} 最终保留了前 {kept_count} 个词！(相当于动态 k={kept_count})")
        
    # 1. 先进行微观过程分析
    analyze_top_p(logits_spiky, "悬殊极大分布 (Spiky)")
    analyze_top_p(logits_flat, "平缓分布 (Flat)")

    # 2. 真正调用我们封装好的 top_p_sample 函数！
    print("\n==========================================")
    print("实际调用 top_p_sample 函数进行连续抽样测试")
    print("==========================================")
    
    # 对两种分布各进行 5 次独立采样，看看结果的差异
    spiky_samples = [top_p_sample(logits_spiky, p=P_VAL).item() for _ in range(5)]
    flat_samples = [top_p_sample(logits_flat, p=P_VAL).item() for _ in range(5)]
    
    print(f"Spiky 分布 (动态k=1) 连续 5 次采样结果: {spiky_samples}")
    print("-> 解释: 因为第一个词占据了绝大优势，Top-p 极其自信，每次只在池子里留了 1 个词，所以结果永远是 0。")
    
    print(f"Flat 分布 (动态k=5) 连续 5 次采样结果:  {flat_samples}")
    print("-> 解释: 因为大家分数接近，Top-p 很宽容地把前 5 个词都放进了池子，所以你能看到 0 到 4 的随机变化，而排名最后的词 (索引5) 绝对不会出现。")

"""
这一步的核心感悟：极其优雅的 scatter_
在写这段代码时，最容易让人崩溃的就是**“乱序再复原”**的问题。
我们在第 1 步打乱了原始数组的顺序去算累加。如果不复原，我们后面生成的 Token ID 就会是错乱的。

PyTorch 提供的 scatter_ 函数（带有下划线代表原地修改）是解决这个问题的神级操作：
logits.scatter_(dim=-1, index=sorted_indices, src=sorted_logits)

它的微观逻辑就是：拿着 src 里的数据，问 index 要门牌号，然后塞回 logits 对应的房间里。 
这也是深度学习工程化中，处理索引映射最地道、最高效的写法。
"""

"""
在真实的开源库（如 Hugging Face transformers）中，这三者通常是串联使用的：

先用 Temperature 放缩 Logits。

再用 Top-k 砍掉十万八千里的绝对垃圾词（硬截断）。

最后用 Top-p 动态挑选最终的候选池（软截断）。
"""