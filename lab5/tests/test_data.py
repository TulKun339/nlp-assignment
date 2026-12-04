"""数据管线测试：分桶 sampler 与 collate。"""
import numpy as np

from nmt.data import Collator, TokenBucketSampler


def test_sampler_covers_all_and_respects_budget():
    """每个样本恰好出现一次；每个 batch 的 句数 × 最长句长 不超过 max_tokens；换 epoch 后重新打乱。"""
    rng = np.random.default_rng(0)
    src, tgt = rng.integers(1, 60, 1000), rng.integers(1, 60, 1000)
    s = TokenBucketSampler(src, tgt, max_tokens=500, shuffle=True, seed=3)
    batches = list(s)
    flat = sorted(i for b in batches for i in b)
    assert flat == list(range(1000))
    lens = np.maximum(src, tgt)
    assert all(len(b) * lens[b].max() <= 500 for b in batches)
    s.set_epoch(1)
    assert [b for b in s] != batches  # 已重新打乱


def test_sampler_ddp_equal_shards():
    """多卡时各 rank 的 batch 数相同，且不同 rank 之间没有重复样本。"""
    lens = np.arange(1, 101)
    shards = [list(TokenBucketSampler(lens, lens, 300, seed=0, num_replicas=3, rank=r)) for r in range(3)]
    assert len({len(x) for x in shards}) == 1
    ids = [i for sh in shards for b in sh for i in b]
    assert len(ids) == len(set(ids))


def test_collate_specials():
    """特殊 token 的位置正确（id 取自 bert-base-chinese / gpt2：src_eos=[SEP]=102，tgt_bos=tgt_eos=50256）。"""
    meta = dict(src_pad=0, src_eos=102, tgt_pad=50257, tgt_bos=50256, tgt_eos=50256)
    b = Collator(meta)([(np.array([5, 6]), np.array([7])), (np.array([5]), np.array([8, 9, 10]))])
    assert b.src.tolist() == [[5, 6, 102], [5, 102, 0]]
    assert b.tgt.tolist() == [[50256, 7, 50256, 50257], [50256, 8, 9, 10]]
    assert b.tgt_y.tolist() == [[7, 50256, 50257, 50257], [8, 9, 10, 50256]]
    assert b.ntokens == 6
