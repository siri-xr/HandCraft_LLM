import torch
import torch.nn as nn
import copy

# 导入词嵌入与位置编码组合层 (来自 1.1)
from stage1_vanilla_transformer.step01_embeddings_and_positional_encoding import TransformerInput
# 导入多头注意力机制 (来自 1.3)
from stage1_vanilla_transformer.step03_multi_head_attention import MultiHeadAttention
# 导入前馈网络、残差归一化和单层 Encoder (来自 1.4)
from stage1_vanilla_transformer.step04_ffn_and_encoder_block import PositionwiseFeedForward, AddNorm, EncoderBlock

# ==========================================
# 模块 1: 完整的 Encoder (多层堆叠)
# ==========================================

class Encoder(nn.Module):
    def __init__(self, layer:EncoderBlock, n_layers):
        """
        :param layer: 单层 EncoderBlock 的实例
        :param n_layers: 堆叠的层数 (如 6 层)
        """
        super(Encoder,self).__init__()
        # 使用 copy.deepcopy 深度克隆 N 个完全独立、参数不共享的层
        # 用 nn.ModuleList 包裹，让 PyTorch 能识别这些层的参数
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(n_layers)])
    
    def forward(self, x, mask=None):
        for layer in self.layers:
            x = layer(x, mask)
        return x

# ==========================================
# 模块 2: 单层 Decoder Block (解码器块)
# ==========================================
class DecoderBlock(nn.Module):
    def __init__(self, d_model=512, n_heads=8, d_ff=2048, dropout=0.1):
        super(DecoderBlock, self).__init__()
        # 1 掩码多头自注意力
        self.self_attn = MultiHeadAttention(d_model, n_heads)
        self.add_norm1 = AddNorm(d_model, dropout)

        # 2 交叉注意力 Q 来自decoder，K和V 来自Encoder
        self.cross_attn = MultiHeadAttention(d_model, n_heads)
        self.add_norm2 = AddNorm(d_model, dropout)

        # 3 前馈神经网络
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.add_norm3 = AddNorm(d_model, dropout)

    def forward(self, x, enc_outputs, tgt_mask=None, src_mask=None):
        """
        :param x: Decoder的当前输入
        :param enc_outputs: Encoder的最终输出 (包含了源语言的全部语义)
        :param tgt_mask: 目标序列的下三角掩码 (防止看未来)
        :param src_mask: 源序列的 Padding 掩码
        """

        # 第一步：掩码自注意力（注意自己，不能看未来的词）
        attn1, _ = self.self_attn(Q = x, K = x, V = x, mask=tgt_mask)
        x = self.add_norm1(x, attn1)

        # 第二步：交叉注意力 （Transformer 翻译/问答 的核心）
        # Q 是 Decoder 刚处理好的 x，它在问："我现在该生成什么？"
        # K, V 是 Encoder 的输出 enc_outputs，它回答："这是我理解的全部源信息。"
        # 输入的 enc_outputs 相同，但 self.W_k 和 self.W_v 是两套独立训练、完全不同的权重矩阵。
        # Decoder 每一层去“跨界”找 Encoder 借信息时，借的永远是 Encoder 最后一层吐出的终极特征。
        # src_mask 解决的是另一个工程痛点：补丁（Padding）噪音。
        attn2, _ = self.cross_attn(Q = x, K = enc_outputs, V = enc_outputs, mask=src_mask)
        x = self.add_norm2(x, attn2)

        # 第三步：前馈神经网络
        ffn_out = self.ffn(x)
        x = self.add_norm3(x, ffn_out)

        return x

# ==========================================
# 模块 3: 完整的 Decoder (多层堆叠)
# ==========================================
class Decoder(nn.Module):
    def __init__(self, layer:DecoderBlock, n_layers:int):
        super(Decoder, self).__init__()
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(n_layers)])

    def forward(self, x, enc_outputs, tgt_mask=None, src_mask=None):
        for layer in self.layers:
            x = layer(x, enc_outputs, tgt_mask, src_mask)
        return x
    
# ==========================================
# 模块 4: 终极组装 —— Transformer
# ==========================================
class Transformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=512, n_heads=8, d_ff=2048, n_layers=6, dropout=0.1):
        super(Transformer, self).__init__()
        
        # 1. 词嵌入与位置编码 (分为源端 src 和目标端 tgt)
        self.src_embed = TransformerInput(src_vocab_size, d_model, dropout=dropout)
        self.tgt_embed = TransformerInput(tgt_vocab_size, d_model, dropout=dropout)

        # 2. 实例化单层 Block，再堆叠成 Encoder 和 Decoder
        enc_layer = EncoderBlock(d_model, n_heads, d_ff, dropout)
        self.encoder = Encoder(enc_layer, n_layers)
        dec_layer = DecoderBlock(d_model, n_heads, d_ff, dropout)
        self.decoder = Decoder(dec_layer, n_layers)

        # 3. 最后的线性映射层：将 d_model 维度的特征映射回词表大小，准备输出概率
        self.generator = nn.Linear(d_model, tgt_vocab_size)
    
    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        # Encoder 提取特征
        src_emb = self.src_embed(src)
        enc_outputs = self.encoder(src_emb, src_mask)

        # Decoder 进行生成
        tgt_emb = self.tgt_embed(tgt)
        dec_outputs = self.decoder(tgt_emb, enc_outputs, tgt_mask, src_mask)

        # 映射到词表维度
        # 形状: (batch_size, tgt_seq_len, tgt_vocab_size)
        logits = self.generator(dec_outputs)

        return logits

# ==========================================
# 测试主函数 (见证奇迹的时刻)
# ==========================================
if __name__ == '__main__':
    # 超参数设定
    SRC_VOCAB = 1000
    TGT_VOCAB = 2000
    D_MODEL = 128   # 为了测试跑得快，设小一点
    N_HEADS = 4
    N_LAYERS = 2    # 只堆叠 2 层测试
    BATCH_SIZE = 2
    SRC_LEN = 5
    TGT_LEN = 4
    
    # 构建模型
    model = Transformer(src_vocab_size=SRC_VOCAB, tgt_vocab_size=TGT_VOCAB, 
                        d_model=D_MODEL, n_heads=N_HEADS, n_layers=N_LAYERS)
    print("模型组装完毕！\n")
    
    # 模拟输入数据 (Token IDs)
    src_input = torch.randint(0, SRC_VOCAB, (BATCH_SIZE, SRC_LEN))
    tgt_input = torch.randint(0, TGT_VOCAB, (BATCH_SIZE, TGT_LEN))
    
    # 制作目标序列的因果掩码 (下三角矩阵，防止 Decoder 看未来)
    # 形状: (TGT_LEN, TGT_LEN) -> 扩展到能和 Attention Scores 广播
    tgt_mask = torch.tril(torch.ones(TGT_LEN, TGT_LEN)).unsqueeze(0).unsqueeze(0)
    
    print("--- 前向传播测试 ---")
    print(f"Encoder 输入形状: {src_input.shape}")
    print(f"Decoder 输入形状: {tgt_input.shape}")
    
    # 运行模型
    output_logits = model(src_input, tgt_input, tgt_mask=tgt_mask)
    
    print(f"\n最终输出 Logits 形状: {output_logits.shape}")
    print(f"期望形状应该是: (BATCH_SIZE={BATCH_SIZE}, TGT_LEN={TGT_LEN}, TGT_VOCAB={TGT_VOCAB})")
    print("测试成功！模型实现了从源语言输入到目标语言概率分布的完整映射。")