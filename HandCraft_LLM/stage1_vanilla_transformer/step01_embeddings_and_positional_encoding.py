"""
在经典transformer中，输入序列变成模型能理解的张良分为两块：
第一块是词嵌入(Token Embedding)，把离散的Token ID映射成连续的稠密向量
第二块是绝对位置编码，因为attention机制本身没有序列顺序的概念，需要手动把“位置信息”加进去
"""
import torch
import torch.nn as nn
import math

# 模块1：词嵌入
class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model):
        """
        初始化词嵌入层
        :param vocab_size: 词表大小 (也就是总共有多少个不同的 Token)
        :param d_model: 模型的隐藏层维度 (比如 512)
        """
        super(TokenEmbedding, self).__init__()
        # Embedding 就是一个查表操作，没有任何计算在里面
        # 在模型刚刚初始化时，nn.Embedding 矩阵里的这 数字全都是随机生成的浮点数。此时，它们没有任何意义。
        # 但是，由于它是模型的一部分（属于 nn.Parameter），在模型训练的过程中，随着反向传播（Backpropagation）和梯度下降，这个矩阵里的数字会被不断地更新和微调。
        # 训练到最后，神奇的事情发生了：语义相近的词（比如“国王”和“皇帝”），而“国王”和“苹果”的向量距离则会非常远。
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.d_model = d_model

    def forward(self, x:torch.Tensor) -> torch.Tensor:
        """
        前向传播
        :param x: 输入的 Token ID 张量，形状为 (batch_size, seq_len)
        :return: 词向量张量，形状为 (batch_size, seq_len, d_model)
        """
        # 按照论文，Embedding 后的结果需要乘以 d_model 的平方根进行缩放
        # 这样可以使得 Embedding 的方差与后面的 Positional Encoding 在同一数量级
        # embedding 就是一个查表操作，没有任何计算在里面
        return self.embedding(x) * math.sqrt(self.d_model)
    
# 模块2：绝对位置编码
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len = 5000, dropout = 0.1):
        """
        初始化 正弦/余弦 绝对位置编码
        :param d_model: 模型的隐藏层维度
        :param max_len: 模型支持的最大序列长度
        :param dropout: Dropout 概率
        """
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p = dropout)

        # 创建一个全零张量，形状为 (max_len, d_model), 用于存放位置编码
        pe = torch.zeros(max_len, d_model)

        # 创建一个位置张量 (0,1,2,...,max_len-1),形状从 (max_len,) 变成(max_len,1)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)

        # 计算除数项 div_term (利用对数计算优化指数，防止数值溢出)
        # 对应公式中的 10000^(2i/d_model)
        div_term = torch.exp(torch.arange(0,d_model,2)).float()*(-math.log(10000.0)/d_model)

        # 偶数维度应用 sin, 奇数维度应用 cos
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # 增强 batch 维度，变成 (1, max_len. d_model) ,方便后续广播相加
        pe = pe.unsqueeze(0)

        # 将 pe 注册为 buffer
        # 因为位置编码是固定的，不需要梯度更新
        # 但是我们又希望它能随着模型被保存到 state_dict 中,并且能自动被移到 GPU 上
        self.register_buffer('pe', pe)

    def forward(self, x:torch.Tensor):
        """
        将位置编码加到词嵌入上
        :param x: 词嵌入张量，形状为 (batch_size, seq_len, d_model)
        :return: 注入位置信息后的张量，形状同上
        """
        # x.size(1) 是当前的序列长度 seq_len
        # 从预先计算好的 pe 中截取前 seq_len 个位置的编码，直接与 x 相加
        # PyTorch 会自动在 batch 维度上进行广播机制 (Broadcasting)
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

# 模块 3:组合层 将 Embedding 和 PE 组合以便调用
class TransformerInput(nn.Module):
    def __init__(self, vocab_size, d_model, max_len = 5000, dropout = 0.1):
        super(TransformerInput, self).__init__()
        self.embedding = TokenEmbedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embedding(x)
        x = self.pos_encoding(x)
        return x

# ==========================================
# 测试主函数 (测试与验证)
# ==========================================
if __name__ == '__main__':
    # 1. 设定超参数
    VOCAB_SIZE = 1000  # 假设我们的词表只有1000个字
    D_MODEL = 512      # 经典的 Transformer 维度大小
    BATCH_SIZE = 2     # 一次处理 2 句话
    SEQ_LEN = 10       # 每句话有 10 个 Token
    
    # 2. 模拟输入 (随机生成一些 Token ID)
    # 形状: (batch_size, seq_len) -> (2, 10)
    # 取值范围: [0, VOCAB_SIZE - 1]
    dummy_input = torch.randint(0, VOCAB_SIZE, (BATCH_SIZE, SEQ_LEN))
    
    print(f"--- 输入信息 ---")
    print(f"输入张量形状: {dummy_input.shape}")
    print(f"第一句话的 Token IDs: {dummy_input[0].tolist()}\n")

    # 3. 实例化我们的输入模块
    transformer_input_layer = TransformerInput(vocab_size=VOCAB_SIZE, d_model=D_MODEL)
    
    # 4. 前向传播
    output = transformer_input_layer(dummy_input)
    
    # 5. 验证结果
    print(f"--- 输出信息 ---")
    print(f"输出张量形状: {output.shape}  <-- 期望形状应该是 (BATCH_SIZE, SEQ_LEN, D_MODEL)")
    print(f"张量是否包含 NaN: {torch.isnan(output).any().item()}")

    # 打印第一句话、第一个 Token 的部分特征值看看
    print(f"第一句话第1个Token的前5个维度的值: \n{output[0, 0, :5]}")