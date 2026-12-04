"""The Annotated Transformer 中的 `Batch`：保存一个 batch 的数据和对应的 mask。

[changed] 源端与目标端使用不同的词表（bert-base-chinese / gpt2），因此两端的 pad id 不同；
mask 统一为 bool 张量（True = 可以看到）。
"""

from __future__ import annotations

import torch

from .model import subsequent_mask


class Batch:
    """训练时使用的 batch，附带 mask。

    src: (B, S)      源端 id（以源端 <eos> 结尾，之后为 padding）
    tgt: (B, T + 1)  <bos> y_1 ... y_T <eos>（含 padding）；拆成解码器输入和预测目标：
        self.tgt   = tgt[:, :-1]  = <bos> y_1 ... y_T         解码器输入 (B, T)
        self.tgt_y = tgt[:, 1:]   = y_1  ... y_T <eos>        每个位置要预测的下一个词 (B, T)
    即"右移一位"的 teacher forcing：位置 t 看到 y_<t，预测 y_t。
    """

    def __init__(self, src, tgt=None, src_pad=0, tgt_pad=0):
        self.src = src
        self.src_mask = (src != src_pad).unsqueeze(-2)  # (B, 1, S)：只屏蔽源端 padding
        if tgt is not None:
            self.tgt = tgt[:, :-1]
            self.tgt_y = tgt[:, 1:]
            self.tgt_mask = self.make_std_mask(self.tgt, tgt_pad)  # (B, T, T)
            self.ntokens = int((self.tgt_y != tgt_pad).sum())  # 非 pad 的目标 token 数，用于归一化损失

    @staticmethod
    def make_std_mask(tgt, pad):
        """构造同时屏蔽 padding 和未来位置的 mask：(B, 1, T) & (1, T, T) -> (B, T, T)。"""
        tgt_mask = (tgt != pad).unsqueeze(-2)
        return tgt_mask & subsequent_mask(tgt.size(-1), device=tgt.device)

    def pin_memory(self):
        """DataLoader(pin_memory=True) 会调用：把所有张量放到锁页内存，加快拷贝到 GPU 的速度。"""
        for k, v in list(vars(self).items()):
            if torch.is_tensor(v):
                setattr(self, k, v.pin_memory())
        return self

    def to(self, device, non_blocking=True):
        """把所有张量移动到 device（配合锁页内存可以异步拷贝）。"""
        for k, v in list(vars(self).items()):
            if torch.is_tensor(v):
                setattr(self, k, v.to(device, non_blocking=non_blocking))
        return self
