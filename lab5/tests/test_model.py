"""模型与解码的正确性测试（用一个很小的随机初始化模型，在 CPU 上运行）。"""
import torch

from nmt.batch import Batch
from nmt.decode import beam_search, beam_search_frozen, greedy_decode_batch, strip_special
from nmt.model import make_model, subsequent_mask


def tiny(**kw):
    """2 层、d_model=32 的小模型；dropout=0 并设为 eval 模式，保证输出确定。"""
    torch.manual_seed(0)
    return make_model(20, 30, N=2, d_model=32, d_ff=64, h=4, dropout=0.0, src_pad=0, tgt_pad=0, **kw).eval()


def rand_batch():
    """3 句随机数据，其中第 0 句源端和第 1 句目标端带 padding。"""
    g = torch.Generator().manual_seed(1)
    src = torch.randint(3, 20, (3, 7), generator=g)
    src[0, 5:] = 0
    tgt = torch.randint(3, 30, (3, 6), generator=g)
    tgt[1, 4:] = 0
    return Batch(src, tgt, 0, 0)


def test_subsequent_mask():
    """因果 mask 是下三角的 bool 矩阵。"""
    m = subsequent_mask(4)
    assert m.dtype == torch.bool and m.shape == (1, 4, 4)
    assert torch.equal(m[0], torch.tril(torch.ones(4, 4, dtype=torch.bool)))


def test_shapes_and_tying():
    """输出形状正确，且目标端 embedding 与输出层确实共享同一个权重张量。"""
    model, b = tiny(), rand_batch()
    out = model(b.src, b.tgt, b.src_mask, b.tgt_mask)
    assert out.shape == (3, 5, 32)
    assert model.generator(out).shape == (3, 5, 30)
    assert model.generator.proj.weight is model.tgt_embed[0].lut.weight


def test_sdpa_matches_handwritten_attention():
    """PyTorch 的 SDPA 快速路径与手写 attention() 的结果一致。"""
    b = rand_batch()
    m1, m2 = tiny(use_sdpa=True), tiny(use_sdpa=False)
    o1 = m1(b.src, b.tgt, b.src_mask, b.tgt_mask)
    o2 = m2(b.src, b.tgt, b.src_mask, b.tgt_mask)
    assert torch.allclose(o1, o2, atol=1e-5)


def test_causal_and_padding_invariance():
    """mask 是否生效：改动未来位置或 padding 位置的内容，不应影响其它位置的输出。"""
    model, b = tiny(), rand_batch()
    out = model(b.src, b.tgt, b.src_mask, b.tgt_mask)
    # 改动目标端第 3 个位置之后的 token，前 3 个位置的输出不应变化
    tgt2 = b.tgt.clone(); tgt2[:, 3:] = 5
    out2 = model(b.src, tgt2, b.src_mask, Batch.make_std_mask(tgt2, 0))
    assert torch.allclose(out[:, :3], out2[:, :3], atol=1e-5)
    # 改动源端 padding 位置的内容，任何输出都不应变化
    src2 = b.src.clone(); src2[0, 5:] = 7
    out3 = model(src2, b.tgt, b.src_mask, b.tgt_mask)
    assert torch.allclose(out, out3, atol=1e-5)


def test_beam1_equals_greedy():
    """beam_size=1、不做长度惩罚（alpha=0）时，两种 beam search 都与 greedy 解码结果完全相同；beam=5 能正常运行。
    另外检查三种解码都与 batch 的组成无关：每句单独解码与放在 batch 中解码的结果相同（最大长度按句计算）。

    alpha>0 时 beam_search 在生成 <eos> 后仍可能继续搜索、找到归一化分数更高的结果，不再等价于 greedy。
    """
    model, b = tiny(), rand_batch()
    kw = dict(bos=1, eos=2, pad=0, max_len_a=0, max_len_b=8)
    g = greedy_decode_batch(model, b.src, b.src_mask, **kw)
    for search in (beam_search, beam_search_frozen):
        bm = search(model, b.src, b.src_mask, beam_size=1, len_penalty=0.0, **kw)
        assert torch.equal(g, bm), search.__name__
        b5 = search(model, b.src, b.src_mask, beam_size=5, **kw)
        assert b5.size(0) == 3

    # 源句长度不同（5 和 7），每句的最大长度也不同；随机模型很少生成 <eos>，多数句子会写到各自的上限
    kw = dict(bos=1, eos=2, pad=0, max_len_a=1.0, max_len_b=2)
    decoders = [("greedy", lambda s, m: greedy_decode_batch(model, s, m, **kw))] + [
        (f.__name__, lambda s, m, f=f: f(model, s, m, beam_size=5, len_penalty=1.0, **kw))
        for f in (beam_search, beam_search_frozen)]
    for name, dec in decoders:
        together = [strip_special(r, 2, 0) for r in dec(b.src, b.src_mask).tolist()]
        for i in range(3):
            n_src = int(b.src_mask[i].sum())  # 单独解码时去掉 padding
            alone = dec(b.src[i:i + 1, :n_src], b.src_mask[i:i + 1, :, :n_src])
            assert strip_special(alone[0].tolist(), 2, 0) == together[i], (name, i)
