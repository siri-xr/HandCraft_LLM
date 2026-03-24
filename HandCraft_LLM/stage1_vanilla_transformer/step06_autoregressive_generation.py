import torch

from stage1_vanilla_transformer.step05_transformer import Transformer

# ==========================================
# 工具函数: 生成因果掩码 (防止 Decoder 看未来)
# ==========================================
def generate_causal_mask(size:int):
    """
    生成一个下三角矩阵，右上角全为 0。
    然后在模型内部会被转化为负无穷。
    """
    mask = torch.tril(torch.ones(size,size))
    # 增加 batch 和 head 维度以便广播: (1, 1, size, size)
    return mask.unsqueeze(0).unsqueeze(0)

# ==========================================
# 核心功能: 贪婪自回归生成 (Greedy Decoding)
# ==========================================
def greedy_decode(model:Transformer, src, src_mask, max_len:int, start_symbol_id, end_symbol_id):
    """
    自回归生成的核心循环
    :param model: 训练好(或初始化好)的 Transformer 模型
    :param src: 源语言输入序列 (Batch_size 必须为 1，为了演示简单)
    :param src_mask: 源语言的 Padding 掩码
    :param max_len: 允许生成的最大长度
    :param start_symbol_id: <SOS> (Start of Sequence) 的 Token ID
    :param end_symbol_id: <EOS> (End of Sequence) 的 Token ID
    """
    
    # 确保模型处于推理模式(关闭dropout等)
    model.eval()

    # 【微观机制 1: Encoder 只跑一次！】
    # 源句子是固定的，所以 Encoder 提取特征的过程只需要执行一次
    # 这也是为什么大模型有 "Prefill" (预填充) 阶段的概念
    src_emb = model.src_embed(src)
    memory = model.encoder(src_emb, src_mask)

    # 初始化 Decoder 的输入，一开始只有一个 <SOS> 标志
    # 形状: (1, 1) -> (batch_size=1, seq_len=1)
    tgt = torch.ones(1, 1).fill_(start_symbol_id).type_as(src)

    print(f"\n--- 开始自回归生成 ---")
    print(f"初始状态: {tgt[0].tolist()}")

    for step in range(max_len - 1):
        # 【微观机制 2: 动态生成因果掩码】
        # 随着生成的词越来越多，我们的 mask 也要跟着变大
        tgt_mask = generate_causal_mask(tgt.size(1)).type_as(src.data)

        # 运行 Decoder
        tgt_emb = model.tgt_embed(tgt)
        # 注意：这里传入的 enc_outputs 就是上面 Encoder 跑出来并缓存的 memory
        out = model.decoder(tgt_emb, memory, tgt_mask, src_mask)

        # 经过最后的线性层，得到词表上的概率分布 (Logits)
        # 形状: (batch_size=1, current_seq_len, vocab_size)
        logits = model.generator(out)

        # 【微观机制 3: 贪婪搜索 (Greedy Search)】
        # 我们只关心**最后一个时间步**预测出的下一个词
        next_word_logits = logits[:, -1, :]

        # 取出概率最大的那个词的 ID
        next_word_id = torch.argmax(next_word_logits, dim=-1)

        # 将新预测的词拼接到 tgt 中，作为下一步的输入
        tgt = torch.cat([tgt, next_word_id.unsqueeze(0)], dim=1)

        print(f"第 {step + 1} 步预测出 Token: {next_word_id.item()} | 当前句子: {tgt[0].tolist()}")

        # 【微观机制 4: 终止条件】
        # 如果模型吐出了 <EOS>，立刻停止生成
        if next_word_id.item() == end_symbol_id:
            print(">> 遇到 <EOS> 结束符，生成终止。")
            break
    
    return tgt


# ==========================================
# 测试主函数 (见证奇迹的时刻)
# ==========================================
if __name__ == '__main__':
    # 1. 设定词表和特殊符号
    SRC_VOCAB = 100
    TGT_VOCAB = 100
    SOS_ID = 0  # Start Of Sequence
    EOS_ID = 1  # End Of Sequence
    
    # 2. 实例化模型 (使用极小的参数以便快速运行)
    model = Transformer(src_vocab_size=SRC_VOCAB, tgt_vocab_size=TGT_VOCAB, 
                        d_model=64, n_heads=2, n_layers=2)
    
    # 3. 准备源输入数据
    # 假设源句子有 4 个词: [15, 23, 8, 45]
    src_sequence = torch.tensor([[15, 23, 8, 45]])
    
    # 4. 执行生成
    # 注意：因为模型是随机初始化的没有训练过，所以它会吐出一串毫无逻辑的随机 Token ID。
    # 但只要能一个接一个地吐出来，就说明我们的架构彻底通了！
    generated_sequence = greedy_decode(
        model=model,
        src=src_sequence,
        src_mask=None,
        max_len=10,
        start_symbol_id=SOS_ID,
        end_symbol_id=EOS_ID
    )
    
    print(f"\n最终生成的完整序列: {generated_sequence[0].tolist()}")