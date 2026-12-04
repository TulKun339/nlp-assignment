"""复现原版 notebook 的 "A First Example"：学习复制一串随机符号。

端到端验证移植后的代码（模型、mask、Batch、原版 LabelSmoothing、Noam 学习率、greedy_decode）。
CPU 上约需一分钟；若这个测试不过，说明模型或 mask 的实现有问题。
"""
import torch
from torch.optim.lr_scheduler import LambdaLR

from nmt.batch import Batch
from nmt.decode import greedy_decode
from nmt.losses import LabelSmoothing, rate
from nmt.model import make_model


def data_gen(V, batch_size, nbatches):
    """生成复制任务的随机数据：src 与 tgt 相同，第一个位置固定为 1（充当 <bos>），0 为 pad。"""
    for _ in range(nbatches):
        data = torch.randint(1, V, size=(batch_size, 10))
        data[:, 0] = 1
        src = data.requires_grad_(False).clone().detach()
        tgt = data.requires_grad_(False).clone().detach()
        yield Batch(src, tgt, 0, 0)


def test_copy_task():
    torch.manual_seed(0)
    V = 11
    criterion = LabelSmoothing(size=V, padding_idx=0, smoothing=0.0)
    model = make_model(V, V, N=2, tie_tgt_embed=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.5, betas=(0.9, 0.98), eps=1e-9)
    lr_scheduler = LambdaLR(optimizer, lr_lambda=lambda step: rate(step, model_size=512, factor=1.0, warmup=400))
    for _ in range(15):
        model.train()
        for b in data_gen(V, 80, 20):
            out = model(b.src, b.tgt, b.src_mask, b.tgt_mask)
            lp = model.generator.log_probs(out)
            loss = criterion(lp.reshape(-1, V), b.tgt_y.reshape(-1)) / b.ntokens  # 按 token 平均
            loss.backward()
            optimizer.step(); optimizer.zero_grad(set_to_none=True); lr_scheduler.step()
    model.eval()
    # 原版 notebook 解码时用 0 作为起始符，但 0 在训练中从未出现过；这里改用训练时的起始符 1
    src = torch.LongTensor([[1, 3, 5, 7, 9, 2, 4, 6, 8, 10]])
    src_mask = torch.ones(1, 1, 10, dtype=torch.bool)
    ys = greedy_decode(model, src, src_mask, max_len=10, start_symbol=1)
    print(ys)
    assert ys.tolist() == src.tolist()
