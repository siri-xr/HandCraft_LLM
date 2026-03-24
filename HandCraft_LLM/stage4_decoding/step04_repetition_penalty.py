import torch
import torch.nn.functional as F

# ==========================================
# 核心功能: 带有分段惩罚机制的 Logits 处理
# 防止重复输出
# ==========================================
def apply_repetition_penalty(logits:torch.Tensor, generate_tokens:list[int], penalty: float = 1.2):
    """
    对已经生成过的 Token 施加重复惩罚
    :param logits: 形状为 (batch_size, vocab_size)
    :param generated_tokens: 历史生成的 token id 列表 (即上下文)
    :param penalty: 惩罚系数，严格大于 1.0。越大惩罚越重。
    """
    # 如果惩罚系数 <= 1.0 或者没有历史 token, 直接原样返回
    if penalty <= 1.0 or not generate_tokens:
        return logits

    # 0. 克隆原始 logits 防止原地修改带来的污染
    penalized_logits = logits.clone()

    # 1. 提取历史里路中出现过的独一无二的token集合(加速去重)
    unique_tokens = list(set(generate_tokens))

    # 2. 取出这些 token 对应的打分
    # shape: (batch_size, num_unique_tokens)
    score = penalized_logits[:, unique_tokens]

    # 3. 【微观核心：分段惩罚计算】
    # 使用 torch.where 进行向量化的条件判断
    # 如果 score > 0, 执行 score / penalty
    # 如果 score <= 0, 执行 score * penalty
    penalized_score = torch.where(
        score > 0,
        score / penalty,
        score * penalty
    )

    # 4. 把惩罚后的分数放回原来的位置
    penalized_logits[:, unique_tokens] = penalized_score

    return penalized_logits

# ==========================================
# 测试主函数 (见证“复读机”被强制打断的过程)
# ==========================================
if __name__ == '__main__':
    # 假设词表：[我, 是, 一, 个, 人, 苹果, 香蕉]
    # 我们之前的句子已经生成了：[我, 是, 一, 个] -> 对应的 ID 为 [0, 1, 2, 3]
    history = [0, 1, 2, 3]
    
    # 模型此时极度想复读，给出的 Logits 中，“一”(索引2) 和 “个”(索引3) 的分数畸高！
    # 同时给了一个负数分数的词(索引5: 苹果) 来测试负数惩罚逻辑
    mock_logits = torch.tensor([[5.0, 5.0, 12.0, 11.0, 6.0, -2.0, 1.0]])
    
    print(f"历史生成 Tokens: {history}")
    print(f"惩罚前 Logits: {mock_logits.tolist()[0]}")
    
    # 计算惩罚前的概率分布
    probs_before = F.softmax(mock_logits, dim=-1)
    print(f"惩罚前 概率最高词: 索引 {torch.argmax(probs_before).item()} (概率 {probs_before[0, 2]*100:.1f}%)")
    
    # 施加 1.5 倍的严厉惩罚
    PENALTY_FACTOR = 2.1
    penalized_logits = apply_repetition_penalty(mock_logits, history, penalty=PENALTY_FACTOR)
    
    print(f"\n--- 施加 {PENALTY_FACTOR} 倍惩罚后 ---")
    
    # 打印每个词分数的具体变化
    for i in range(mock_logits.size(1)):
        old = mock_logits[0, i].item()
        new = penalized_logits[0, i].item()
        change = "被惩罚↓" if old != new else "未改变"
        print(f"Token [{i}]: {old:5.1f} -> {new:5.1f} ({change})")
    
    # 计算惩罚后的概率分布
    probs_after = F.softmax(penalized_logits, dim=-1)
    print(f"\n惩罚后 概率最高词: 索引 {torch.argmax(probs_after).item()} (原复读词概率骤降至 {probs_after[0, 2]*100:.1f}%)")
    
    print("\n结论：你可以看到，由于'一'(2) 和 '个'(3) 在历史中出现过，它们的高分被无情腰斩。")
    print("原本默默无闻的'人'(4) 凭借干净的历史记录，成功上位成了最大概率的候选词！死循环被成功打破。")

"""
在工业级的大模型生成代码（比如 Hugging Face 的 generate 函数）中，它们是按极其严格的顺序串联执行的：

Repetition Penalty (先纠错)： 拿着上下文历史，先把那些想复读的词降权。

Temperature (调性格)： 将全盘的 Logits 放缩，放大或平滑概率差距。

Top-k (硬截断)： 踢掉绝对不可能的长尾垃圾词，变成负无穷。

Top-p (软截断)： 根据累加预算，动态保留最终的候选池，其余变成负无穷。

Softmax + Multinomial (掷骰子)： 把处理完的 Logits 变成概率并随机抽取最终的 1 个词。
"""