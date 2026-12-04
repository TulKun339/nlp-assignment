"""二进制平行语料 + 按 token 数分桶组 batch（替代原版依赖的 torchtext 迭代器）。

磁盘格式（由 scripts/binarize.py 写出），每个划分 `<split>`（train / valid）包含：
  <split>.src.ids.npy   所有句子的 token id 首尾相接拼成的一维 int32 数组
  <split>.src.off.npy   int64 偏移量，长度为 n + 1；第 i 句为 ids[off[i]:off[i+1]]
  <split>.tgt.ids.npy / <split>.tgt.off.npy   目标端，格式相同
文件中的 id 不含特殊 token；Collator 组 batch 时再加上源端 <eos> 和目标端 <bos> ... <eos>。

这种"扁平数组 + 偏移量"的格式可以用 mmap 打开，几百万句也几乎不占内存，
DataLoader 的多个 worker 进程之间还能共享操作系统的页缓存。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from .batch import Batch


class ParallelDataset(Dataset):
    """按下标返回 (源端 id 数组, 目标端 id 数组)，均为 int64、不含特殊 token。"""

    def __init__(self, bin_dir: str | Path, split: str):
        bin_dir = Path(bin_dir)
        # ids 很大，用 mmap 按需读取；off 较小，直接读进内存
        self.src_ids = np.load(bin_dir / f"{split}.src.ids.npy", mmap_mode="r")
        self.src_off = np.load(bin_dir / f"{split}.src.off.npy")
        self.tgt_ids = np.load(bin_dir / f"{split}.tgt.ids.npy", mmap_mode="r")
        self.tgt_off = np.load(bin_dir / f"{split}.tgt.off.npy")
        assert len(self.src_off) == len(self.tgt_off)
        # 句长 *包含* collate 时添加的特殊 token，分桶时按这个长度计算 padding 后的大小
        self.src_lens = np.diff(self.src_off).astype(np.int32) + 1  # + <eos>
        self.tgt_lens = np.diff(self.tgt_off).astype(np.int32) + 2  # + <bos>, <eos>

    def __len__(self):
        return len(self.src_off) - 1

    def __getitem__(self, i):
        s = self.src_ids[self.src_off[i]: self.src_off[i + 1]]
        t = self.tgt_ids[self.tgt_off[i]: self.tgt_off[i + 1]]
        return np.asarray(s, dtype=np.int64), np.asarray(t, dtype=np.int64)


class TokenBucketSampler(Sampler):
    """按 token 数组 batch：每个 batch 是一组下标，保证 padding 后的大小 n * max_len 不超过 `max_tokens`。

    为什么不按固定句子数组 batch：句长差异很大，固定句数时长句 batch 容易爆显存、短句 batch 又吃不满 GPU；
    把长度相近的句子放在一起，还能显著减少 padding 浪费。

    每个 epoch 的流程：按长度排序（相同长度随机打乱）→ 顺序贪心装箱 → 打乱 batch 的顺序
    → 多卡（DDP）时按 batch 轮流分给各 rank（截断到能整除，保证每个 rank 的 batch 数相同，
    否则各卡步数不一致会卡在 all-reduce 上）。
    """

    def __init__(self, src_lens, tgt_lens, max_tokens, shuffle=True, seed=0,
                 num_replicas=1, rank=0, max_sentences=None):
        self.lens = np.maximum(src_lens, tgt_lens)  # 以两端中较长的一端为准
        self.max_tokens = max_tokens
        self.max_sentences = max_sentences or 10**9
        self.shuffle = shuffle
        self.seed = seed
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self._batches = None

    def set_epoch(self, epoch):
        """每个 epoch 开始前调用：换一个随机种子重新分桶。各 rank 种子相同，所以划分一致。"""
        self.epoch = epoch
        self._batches = None

    def _make_batches(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        if self.shuffle:
            # lexsort 以最后一个键为主键：先按长度排序，长度相同时按随机数排序
            order = np.lexsort((rng.random(len(self.lens)), self.lens))
        else:
            order = np.argsort(self.lens, kind="stable")
        batches, cur, cur_max = [], [], 0
        lens = self.lens
        for idx in order:
            l = int(lens[idx])
            new_max = max(cur_max, l)
            # 加入这句后 padding 大小超出预算（或句数超限）：先结束当前 batch，再开新 batch
            if cur and (new_max * (len(cur) + 1) > self.max_tokens or len(cur) >= self.max_sentences):
                batches.append(cur)
                cur, new_max = [], l
            cur.append(int(idx))
            cur_max = new_max
        if cur:
            batches.append(cur)
        if self.shuffle:
            perm = rng.permutation(len(batches))
            batches = [batches[i] for i in perm]
        if self.num_replicas > 1:
            n = len(batches) // self.num_replicas * self.num_replicas
            batches = batches[self.rank:n:self.num_replicas]
        return batches

    def __iter__(self):
        if self._batches is None:
            self._batches = self._make_batches()
        yield from self._batches

    def __len__(self):
        if self._batches is None:
            self._batches = self._make_batches()
        return len(self._batches)


class Collator:
    """把若干 (src, tgt) 样本补齐成一个 Batch，同时加上特殊 token：

        src -> s_1 ... s_n <eos> <pad> ...
        tgt -> <bos> t_1 ... t_m <eos> <pad> ...
    """

    def __init__(self, meta: dict):
        self.src_pad, self.src_eos = meta["src_pad"], meta["src_eos"]
        self.tgt_pad, self.tgt_bos, self.tgt_eos = meta["tgt_pad"], meta["tgt_bos"], meta["tgt_eos"]

    def __call__(self, samples):
        B = len(samples)
        S = max(len(s) for s, _ in samples) + 1  # + <eos>
        T = max(len(t) for _, t in samples) + 2  # + <bos>, <eos>
        src = torch.full((B, S), self.src_pad, dtype=torch.long)
        tgt = torch.full((B, T), self.tgt_pad, dtype=torch.long)
        for i, (s, t) in enumerate(samples):
            src[i, : len(s)] = torch.from_numpy(s)
            src[i, len(s)] = self.src_eos
            tgt[i, 0] = self.tgt_bos
            tgt[i, 1: len(t) + 1] = torch.from_numpy(t)
            tgt[i, len(t) + 1] = self.tgt_eos
        return Batch(src, tgt, self.src_pad, self.tgt_pad)


def collate_src_only(src_lists, src_pad, src_eos):
    """推理用：把若干条源端 id 列表（不含特殊 token）补齐成 (B, S) 的 LongTensor，并加上 <eos>。"""
    S = max(len(s) for s in src_lists) + 1
    src = torch.full((len(src_lists), S), src_pad, dtype=torch.long)
    for i, s in enumerate(src_lists):
        src[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        src[i, len(s)] = src_eos
    return src


def make_loader(bin_dir, split, meta, max_tokens, shuffle, seed=0, num_replicas=1, rank=0,
                num_workers=4):
    """构建 (dataset, sampler, DataLoader)。训练循环每个 epoch 需要调用 sampler.set_epoch()。"""
    ds = ParallelDataset(bin_dir, split)
    sampler = TokenBucketSampler(ds.src_lens, ds.tgt_lens, max_tokens, shuffle=shuffle, seed=seed,
                                 num_replicas=num_replicas, rank=rank)
    # batch_sampler 直接给出每个 batch 的下标列表；persistent_workers 避免每个 epoch 重新创建 worker 进程
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=Collator(meta),
                        num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                        persistent_workers=num_workers > 0)
    return ds, sampler, loader
