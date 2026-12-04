"""Encoder-Decoder Transformer，移植自 The Annotated Transformer（Harvard NLP，2022 版）。

https://nlp.seas.harvard.edu/annotated-transformer/

类名与结构保持与原版 notebook 一致，方便实验报告直接对照引用。
相对原版的改动（代码中均以 "[changed]" 标出）：
  * Generator 直接返回 logits（不做 log_softmax），这样损失可以用 F.cross_entropy；另加 `log_probs()`。
  * MultiHeadedAttention 默认走 F.scaled_dot_product_attention（快速路径）；手写的 `attention()`
    仍然保留，需要保存注意力权重（可视化）时自动改用它。
  * mask 填充值用当前 dtype 的最小值代替 -1e9（在 fp16/bf16 autocast 下不会溢出）。
  * SublayerConnection 除 pre-norm（原版 notebook）外，还支持 post-norm（原论文）。
  * 可选用 torch.nn.LayerNorm 代替手写 LayerNorm。
  * 可选可学习的位置编码。
  * 可选目标端 embedding 与输出层（Generator）共享权重。

张量形状约定（全文通用）：
  B = batch 大小，S = 源端长度，T = 目标端长度，d = d_model，h = 头数，d_k = d / h，V = 词表大小。
  mask 统一为 bool 张量，True 表示"可以看到（attend）"该位置。
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# [changed] 关闭 F.scaled_dot_product_attention 的 cuDNN 后端，改用 flash / memory-efficient attention。
# 在 H100 / H20 等新 GPU 上，bf16 / fp16 时 PyTorch 会优先选 cuDNN 后端，而它每遇到一个新的序列长度，
# 都要在 CPU 上重新构建一次计算图（约 7 ms，GPU 上的计算只要几十微秒）。解码时每一步的长度都不同，
# 实测 H20 上 beam search 因此慢了约 18 倍，训练也慢约 9%。2080 Ti 等旧 GPU 本来就不用这个后端，不受影响。
if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
    torch.backends.cuda.enable_cudnn_sdp(False)


class EncoderDecoder(nn.Module):
    """标准的 Encoder-Decoder 结构（论文图 1 的整体框架）。

    encoder / decoder：N 层堆叠；src_embed / tgt_embed：词向量 + 位置编码；
    generator：把 decoder 输出的隐状态投影到目标词表。
    """

    def __init__(self, encoder, decoder, src_embed, tgt_embed, generator):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.generator = generator

    def forward(self, src, tgt, src_mask, tgt_mask):
        """编码源句并在 teacher forcing 下解码目标句。

        src: (B, S)，tgt: (B, T)，src_mask: (B, 1, S)，tgt_mask: (B, T, T)
        返回 decoder 隐状态 (B, T, d)；注意这里不经过 generator，logits 由损失函数计算。
        """
        return self.decode(self.encode(src, src_mask), src_mask, tgt, tgt_mask)

    def encode(self, src, src_mask):
        """返回 memory：(B, S, d)，供 decoder 的 cross-attention 使用。"""
        return self.encoder(self.src_embed(src), src_mask)

    def decode(self, memory, src_mask, tgt, tgt_mask):
        """返回 (B, T, d)。推理时每一步都会用完整前缀重新调用（不使用 KV cache）。"""
        return self.decoder(self.tgt_embed(tgt), memory, src_mask, tgt_mask)

    # [changed] 可视化辅助：打开后各注意力层会把权重保存在 .attn 中
    def store_attention(self, flag: bool = True):
        for m in self.modules():
            if isinstance(m, MultiHeadedAttention):
                m.store_attn = flag
        return self


class Generator(nn.Module):
    """标准的"线性层 (+ softmax)"生成步：d_model -> V。"""

    def __init__(self, d_model, vocab):
        super().__init__()
        self.proj = nn.Linear(d_model, vocab)

    def forward(self, x):
        # [changed] 返回 logits；原版为 log_softmax(self.proj(x), dim=-1)。
        # F.cross_entropy 内部自带 log_softmax，且融合实现更省显存。
        return self.proj(x)

    def log_probs(self, x):
        """解码时使用：先转 float32 再做 log_softmax，避免 fp16 下精度不足。"""
        return F.log_softmax(self.proj(x).float(), dim=-1)


def clones(module, N):
    """复制 N 个结构相同、参数互相独立的层。"""
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


class LayerNorm(nn.Module):
    """手写 LayerNorm（原版 notebook 实现），可通过 `model.layernorm: annotated` 启用。

    注意它与 nn.LayerNorm 有两处细微差别：用的是无偏标准差 std（除以 n-1），
    且 eps 加在 std 上而不是方差上。
    """

    def __init__(self, features, eps=1e-6):
        super().__init__()
        self.a_2 = nn.Parameter(torch.ones(features))   # 缩放 gamma
        self.b_2 = nn.Parameter(torch.zeros(features))  # 平移 beta
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.a_2 * (x - mean) / (std + self.eps) + self.b_2


def make_norm(size, kind="torch"):
    # [changed] 默认用 nn.LayerNorm：有融合 kernel，在 autocast 下数值更稳定
    if kind == "annotated":
        return LayerNorm(size)
    return nn.LayerNorm(size, eps=1e-6)


class Encoder(nn.Module):
    """编码器：N 个 EncoderLayer 堆叠。"""

    def __init__(self, layer, N, final_norm: nn.Module):
        super().__init__()
        self.layers = clones(layer, N)
        # pre-norm 时每层输出没有经过归一化，需要在最后补一个 LayerNorm；
        # post-norm 时每层已经以 LayerNorm 结尾，这里用 Identity。
        self.norm = final_norm

    def forward(self, x, mask):
        """x: (B, S, d)，mask: (B, 1, S)。依次通过每一层。"""
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


class SublayerConnection(nn.Module):
    """残差连接 + LayerNorm，包裹每个子层（自注意力 / 交叉注意力 / FFN）。

    pre_norm=True : x + dropout(sublayer(norm(x)))   （原版 notebook 的做法，深层训练更稳定）
    pre_norm=False: norm(x + dropout(sublayer(x)))   （原论文的做法，即 "Post-LN"）
    """

    def __init__(self, size, dropout, pre_norm=True, norm_kind="torch"):
        super().__init__()
        self.norm = make_norm(size, norm_kind)
        self.dropout = nn.Dropout(dropout)
        self.pre_norm = pre_norm

    def forward(self, x, sublayer):
        """sublayer 是一个可调用对象（层或 lambda），输入输出形状都是 (B, L, d)。"""
        if self.pre_norm:
            return x + self.dropout(sublayer(self.norm(x)))
        return self.norm(x + self.dropout(sublayer(x)))


class EncoderLayer(nn.Module):
    """编码器层 = 自注意力 + 前馈网络，各自包在一个 SublayerConnection 里。"""

    def __init__(self, size, self_attn, feed_forward, dropout, pre_norm=True, norm_kind="torch"):
        super().__init__()
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout, pre_norm, norm_kind), 2)
        self.size = size

    def forward(self, x, mask):
        # 自注意力：query / key / value 都来自 x 本身
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask))
        return self.sublayer[1](x, self.feed_forward)


class Decoder(nn.Module):
    """解码器：N 个 DecoderLayer 堆叠，带 mask。"""

    def __init__(self, layer, N, final_norm: nn.Module):
        super().__init__()
        self.layers = clones(layer, N)
        self.norm = final_norm

    def forward(self, x, memory, src_mask, tgt_mask):
        """x: (B, T, d)，memory: (B, S, d)，src_mask: (B, 1, S)，tgt_mask: (B, T, T)。"""
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.norm(x)


class DecoderLayer(nn.Module):
    """解码器层 = 带 mask 的自注意力 + 对编码器输出的交叉注意力 + 前馈网络。"""

    def __init__(self, size, self_attn, src_attn, feed_forward, dropout, pre_norm=True, norm_kind="torch"):
        super().__init__()
        self.size = size
        self.self_attn = self_attn
        self.src_attn = src_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout, pre_norm, norm_kind), 3)

    def forward(self, x, memory, src_mask, tgt_mask):
        m = memory
        # 1) 目标端自注意力：tgt_mask 同时屏蔽 padding 和"未来"位置
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, tgt_mask))
        # 2) 交叉注意力：query 来自解码器，key / value 来自编码器输出 memory
        x = self.sublayer[1](x, lambda x: self.src_attn(x, m, m, src_mask))
        return self.sublayer[2](x, self.feed_forward)


def subsequent_mask(size, device=None):
    """屏蔽后续位置的因果 mask。返回 bool (1, size, size)，True 表示可以看到。

    例如 size=3 时为下三角矩阵：
        [[T, F, F],
         [T, T, F],
         [T, T, T]]
    第 i 行表示第 i 个位置只能看到位置 0..i。
    """
    attn_shape = (1, size, size)
    mask = torch.triu(torch.ones(attn_shape, dtype=torch.bool, device=device), diagonal=1)
    return ~mask


def attention(query, key, value, mask=None, dropout=None):
    """缩放点积注意力：softmax(Q K^T / sqrt(d_k)) V（论文式 (1)）。

    query: (B, h, T, d_k)，key / value: (B, h, S, d_k)，mask 可广播到 (B, h, T, S)。
    返回 (输出 (B, h, T, d_k), 注意力权重 (B, h, T, S))。
    """
    d_k = query.size(-1)
    # 除以 sqrt(d_k)：防止点积随维度增大而过大，导致 softmax 进入梯度很小的饱和区
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        # [changed] 原版为 masked_fill(mask == 0, -1e9)；-1e9 在 fp16 下会溢出，改用 dtype 最小值
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    p_attn = scores.softmax(dim=-1)
    if dropout is not None:
        p_attn = dropout(p_attn)
    return torch.matmul(p_attn, value), p_attn


class MultiHeadedAttention(nn.Module):
    """多头注意力：把 d_model 拆成 h 个 d_k 维的子空间分别做注意力，再拼接回来。"""

    def __init__(self, h, d_model, dropout=0.1, use_sdpa=True):
        """h：头数；d_model 必须能被 h 整除。"""
        super().__init__()
        assert d_model % h == 0
        # 假设 d_v 总是等于 d_k
        self.d_k = d_model // h
        self.h = h
        # 4 个线性层：W_Q、W_K、W_V，以及拼接后的输出投影 W_O
        self.linears = clones(nn.Linear(d_model, d_model), 4)
        self.attn = None
        self.dropout = nn.Dropout(p=dropout)
        self.use_sdpa = use_sdpa
        self.store_attn = False  # [changed] 设为 True 时把注意力权重保存在 self.attn，供可视化使用

    def forward(self, query, key, value, mask=None):
        """query: (B, T, d)，key / value: (B, S, d)。

        mask: bool，形状 (B, 1, S)（只屏蔽 padding）或 (B|1, T, S)（再加上因果约束）；True 表示可以看到。
        返回 (B, T, d)。
        """
        if mask is not None:
            # 所有 h 个头共用同一个 mask：插入 head 维 -> (B, 1, 1|T, S)
            mask = mask.unsqueeze(1)
        nbatches = query.size(0)

        # 1) 批量完成线性投影 d_model => h x d_k，并把 head 维换到前面：(B, h, L, d_k)
        query, key, value = [
            lin(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
            for lin, x in zip(self.linears, (query, key, value))
        ]

        # 2) 对所有头一起计算注意力。
        #    SDPA 是 PyTorch 的融合实现（FlashAttention / memory-efficient kernel），但拿不到注意力权重；
        #    需要可视化时退回手写的 attention()。两条路径的数值一致性见 tests/test_model.py。
        if self.use_sdpa and not self.store_attn:
            x = F.scaled_dot_product_attention(
                query, key, value, attn_mask=mask,
                dropout_p=self.dropout.p if self.training else 0.0,
            )
            self.attn = None
        else:
            x, attn = attention(query, key, value, mask=mask, dropout=self.dropout)
            self.attn = attn.detach() if self.store_attn else None

        # 3) 用 view 把各头"拼接"回 (B, T, d)，再经过输出投影 W_O
        x = x.transpose(1, 2).contiguous().view(nbatches, -1, self.h * self.d_k)
        del query, key, value
        return self.linears[-1](x)


class PositionwiseFeedForward(nn.Module):
    """逐位置前馈网络：FFN(x) = max(0, x W_1 + b_1) W_2 + b_2（论文式 (2)），d -> d_ff -> d。"""

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(self.w_1(x).relu()))


class Embeddings(nn.Module):
    """词向量层，输出乘以 sqrt(d_model)（论文 3.4 节），使其与位置编码处于相近的量级。"""

    def __init__(self, d_model, vocab, padding_idx=None):
        super().__init__()
        self.lut = nn.Embedding(vocab, d_model, padding_idx=padding_idx)
        self.d_model = d_model

    def forward(self, x):
        return self.lut(x) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):
    """正弦位置编码（论文 3.5 节）：

        PE(pos, 2i)   = sin(pos / 10000^(2i/d))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d))
    """

    def __init__(self, d_model, dropout, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # 一次性预先算好位置编码；div_term 在对数空间计算，数值更稳定
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d)
        # buffer：跟随 .to(device) 移动，但不是参数；persistent=False 表示不写入 checkpoint
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x):
        """x: (B, L, d)，加上前 L 个位置的编码后做 dropout。"""
        x = x + self.pe[:, : x.size(1)].requires_grad_(False)
        return self.dropout(x)


class LearnedPositionalEmbedding(nn.Module):
    """[changed] 对比实验：可学习的绝对位置编码（每个位置一个可训练向量，长度上限为 max_len）。"""

    def __init__(self, d_model, dropout, max_len=512):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.pos = nn.Embedding(max_len, d_model)

    def forward(self, x):
        positions = torch.arange(x.size(1), device=x.device)
        return self.dropout(x + self.pos(positions).unsqueeze(0))


def make_model(
    src_vocab,
    tgt_vocab,
    N=6,
    d_model=512,
    d_ff=2048,
    h=8,
    dropout=0.1,
    *,
    pre_norm=True,
    norm_kind="torch",
    pos_encoding="sinusoidal",
    max_len=512,
    use_sdpa=True,
    tie_tgt_embed=True,
    src_pad=None,
    tgt_pad=None,
):
    """根据超参数构建完整模型。默认值即 Transformer-base（论文表 3）。

    关键字参数对应 configs/*.yaml 中的 model.* 字段（见 build_model_from_config）；
    src_pad / tgt_pad 为两端的 <pad> id，对应 embedding 行会被初始化为 0 且不参与更新。
    """
    c = copy.deepcopy
    attn = MultiHeadedAttention(h, d_model, dropout, use_sdpa=use_sdpa)
    ff = PositionwiseFeedForward(d_model, d_ff, dropout)
    if pos_encoding == "sinusoidal":
        # 正弦编码没有参数，预先多算一些长度，推理时遇到稍长的句子也不会越界
        position = PositionalEncoding(d_model, dropout, max_len=max(max_len, 1024))
    elif pos_encoding == "learned":
        position = LearnedPositionalEmbedding(d_model, dropout, max_len=max_len)
    else:
        raise ValueError(pos_encoding)

    def final_norm():
        return make_norm(d_model, norm_kind) if pre_norm else nn.Identity()

    # 每个子模块都用 deepcopy 得到独立参数
    model = EncoderDecoder(
        Encoder(EncoderLayer(d_model, c(attn), c(ff), dropout, pre_norm, norm_kind), N, final_norm()),
        Decoder(DecoderLayer(d_model, c(attn), c(attn), c(ff), dropout, pre_norm, norm_kind), N, final_norm()),
        nn.Sequential(Embeddings(d_model, src_vocab, src_pad), c(position)),
        nn.Sequential(Embeddings(d_model, tgt_vocab, tgt_pad), c(position)),
        Generator(d_model, tgt_vocab),
    )

    # 原版注释："This was important from their code."
    # 用 Glorot / fan_avg（xavier_uniform）初始化所有矩阵参数。
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    # xavier 初始化会覆盖 padding 行，这里重新置零
    for emb, pad in ((model.src_embed[0].lut, src_pad), (model.tgt_embed[0].lut, tgt_pad)):
        if pad is not None:
            with torch.no_grad():
                emb.weight[pad].zero_()

    if tie_tgt_embed:
        # 目标端 embedding 与输出投影共享同一个 (V, d) 矩阵（论文 3.4 节），
        # 对 gpt2 这样 5 万词的大词表能省下约 25M 参数。
        model.generator.proj.weight = model.tgt_embed[0].lut.weight
    return model


def build_model_from_config(mcfg: dict, meta: dict):
    """mcfg：配置文件中的 model 段；meta：数据目录下 meta.json（词表大小与特殊 token id）。"""
    return make_model(
        meta["src_vocab_size"],
        meta["tgt_vocab_size"],
        N=mcfg["N"],
        d_model=mcfg["d_model"],
        d_ff=mcfg["d_ff"],
        h=mcfg["h"],
        dropout=mcfg["dropout"],
        pre_norm=mcfg.get("pre_norm", True),
        norm_kind=mcfg.get("layernorm", "torch"),
        pos_encoding=mcfg.get("pos_encoding", "sinusoidal"),
        max_len=mcfg.get("max_len", 512),
        use_sdpa=mcfg.get("use_sdpa", True),
        tie_tgt_embed=mcfg.get("tie_tgt_embed", True),
        src_pad=meta["src_pad"],
        tgt_pad=meta["tgt_pad"],
    )
