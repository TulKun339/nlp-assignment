"""损失函数与学习率调度。

`LabelSmoothing` 和 `rate` 是原版 notebook 的实现；训练默认用 `smoothed_ce`（PyTorch 融合的
cross entropy，更快、更省显存）。两者有一个细微差别：PyTorch 把平滑概率质量 ε 平均分给全部 V 个类别
（包括正确答案），notebook 则分给 V-2 个类别（排除正确答案和 <pad>）。
可以用 `train.loss_impl=annotated` 切换到原版实现做对比。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def rate(step, model_size, factor, warmup):
    """Noam 学习率调度（论文 5.3 节）：

        lrate = factor * d_model^(-0.5) * min(step^(-0.5), step * warmup^(-1.5))

    前 warmup 步线性增大，之后按 step^(-0.5) 衰减，峰值出现在 step = warmup。
    配合 LambdaLR 使用（优化器的基础 lr 设为 1.0，这里的返回值就是实际学习率）。
    LambdaLR 第一次调用时 step = 0，0 的负数次幂无定义，所以把 step 置为 1。
    """
    if step == 0:
        step = 1
    return factor * (model_size ** (-0.5) * min(step ** (-0.5), step * warmup ** (-1.5)))


class LabelSmoothing(nn.Module):
    """标签平滑（原版 notebook 实现）。输入为 log 概率，用 KL 散度与平滑后的目标分布比较。

    目标分布：正确类别为 1 - ε，<pad> 类别为 0，其余 V-2 个类别各为 ε / (V-2)；
    gold 为 <pad> 的位置整行置 0（不计入损失）。返回所有位置损失之和。

    注意：KL 散度 = 交叉熵 - 目标分布的熵，因此它的数值比 smoothed_ce 小一个常数，两种实现的 loss 不能直接比较，
    比较困惑度（由不带平滑的 NLL 计算）即可。它要显式构造 (N, V) 的目标分布，显存占用明显大于 smoothed_ce，
    在 11GB 的卡上可能需要减小 max_tokens（同时增大 update_freq）。
    """

    def __init__(self, size, padding_idx, smoothing=0.0):
        super().__init__()
        self.criterion = nn.KLDivLoss(reduction="sum")
        self.padding_idx = padding_idx
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing
        self.size = size
        self.true_dist = None

    def forward(self, x, target):
        """x: (N, V) log 概率；target: (N,) gold id。"""
        assert x.size(1) == self.size
        true_dist = x.data.clone()
        true_dist.fill_(self.smoothing / (self.size - 2))
        true_dist.scatter_(1, target.data.unsqueeze(1), self.confidence)
        true_dist[:, self.padding_idx] = 0
        mask = torch.nonzero(target.data == self.padding_idx)
        if mask.dim() > 0 and mask.numel() > 0:
            true_dist.index_fill_(0, mask.squeeze(-1), 0.0)
        # [changed] 原版还会把 true_dist 存到 self.true_dist，并再 clone 一份传给 criterion；
        # 二者各占一个 (N, V) 的 float32 张量（N=8192、V=50258 时约 1.6GB），这里都省掉了。
        # true_dist 由 x.data 克隆而来，本身不带梯度。
        return self.criterion(x, true_dist)


def smoothed_ce(logits, target, pad, smoothing=0.1):
    """返回 (带标签平滑的 token 损失之和, 不带平滑的 NLL 之和)；pad 位置不计入。

    logits: (N, V)，target: (N,)
    返回的是"和"而不是"平均"：训练循环会在梯度累积和多卡之间按全局 token 数统一归一化。
    第二项 NLL 只用于计算困惑度 ppl = exp(NLL / ntokens)，不参与反向传播。
    """
    logits = logits.float()  # 在 float32 下计算 softmax，避免 fp16 精度问题
    loss = F.cross_entropy(logits, target, ignore_index=pad, label_smoothing=smoothing, reduction="sum")
    with torch.no_grad():
        nll = F.cross_entropy(logits, target, ignore_index=pad, reduction="sum") if smoothing > 0 else loss.detach()
    return loss, nll


class LossCompute:
    """Generator + 损失函数（替代原版 notebook 中的 SimpleLossCompute）。

    impl="torch"：F.cross_entropy（默认）；impl="annotated"：原版 LabelSmoothing（KLDiv）。
    """

    def __init__(self, generator, pad, smoothing=0.1, impl="torch", vocab_size=None):
        self.generator = generator
        self.pad = pad
        self.smoothing = smoothing
        self.impl = impl
        if impl == "annotated":
            self.criterion = LabelSmoothing(vocab_size, pad, smoothing)

    def __call__(self, x, y):
        """x: 解码器输出 (B, T, d)；y: gold (B, T)。返回 (loss_sum, nll_sum)。"""
        logits = self.generator(x)
        logits = logits.reshape(-1, logits.size(-1))  # (B*T, V)
        y = y.reshape(-1)
        if self.impl == "annotated":
            lp = F.log_softmax(logits.float(), dim=-1)
            loss = self.criterion(lp, y)
            with torch.no_grad():
                nll = F.nll_loss(lp, y, ignore_index=self.pad, reduction="sum")
            return loss, nll
        return smoothed_ce(logits, y, self.pad, self.smoothing)
