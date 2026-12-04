"""解码：原版 notebook 的 greedy_decode，批量 greedy 解码，以及两种批量 beam search
（beam_search：默认，已结束的候选移出 beam，用可证明的上界判断何时停止；
beam_search_frozen：简化版，已结束的候选仍占着 beam 的位置，保留用于对比）。

没有使用 KV cache：每一步都把整个已生成前缀重新送进解码器（与原版 notebook 相同）。
复杂度是 O(T^2)，但实现简单，在 GPU 上翻译 2000 句的测试集也足够快。

各函数返回的 id 序列都不含开头的 <bos>；句子结束后的位置用 <pad> 填充，用 strip_special() 去掉。
"""

from __future__ import annotations

import torch

from .model import subsequent_mask


@torch.no_grad()
def greedy_decode(model, src, src_mask, max_len, start_symbol):
    """原版 notebook 实现：单句、固定解码 max_len - 1 步（不会在 <eos> 处提前停止），返回值含起始符。

    仅用于 tests/test_copy_task.py 复现原版示例；实际翻译用 greedy_decode_batch。
    """
    memory = model.encode(src, src_mask)
    ys = torch.zeros(1, 1).fill_(start_symbol).type_as(src.data)
    for _ in range(max_len - 1):
        out = model.decode(memory, src_mask, ys, subsequent_mask(ys.size(1), device=src.device))
        prob = model.generator(out[:, -1])
        _, next_word = torch.max(prob, dim=1)
        next_word = next_word.data[0]
        ys = torch.cat([ys, torch.zeros(1, 1).type_as(src.data).fill_(next_word)], dim=1)
    return ys


def _step_log_probs(model, memory, src_mask, ys, pad, bos, eos):
    """对当前前缀 ys (N, L) 计算下一个词的 log 概率 (N, V)；禁止生成 <pad> 和 <bos>。"""
    out = model.decode(memory, src_mask, ys, subsequent_mask(ys.size(1), device=ys.device))
    lp = model.generator.log_probs(out[:, -1])  # 只取最后一个位置，(N, V) float32
    lp[:, pad] = float("-inf")
    if bos != eos:  # gpt2 的 bos 和 eos 是同一个 token，这时不能屏蔽
        lp[:, bos] = float("-inf")
    return lp


def _max_lens(src_mask, a, b, cap):
    """每句的最大解码步数 min(a * 源句长度 + b, cap)，返回 (B,) 的 long 张量。

    按句计算（而不是按 batch 中最长的句子），这样一句话的译文不受同一 batch 中其它句子的影响。
    """
    src_len = src_mask.reshape(src_mask.size(0), -1).sum(-1).float()
    return (src_len * a + b).long().clamp(max=cap)


@torch.no_grad()
def greedy_decode_batch(model, src, src_mask, bos, eos, pad, max_len_a=1.5, max_len_b=10, max_len_cap=256):
    """批量 greedy 解码：每一步取概率最大的词。返回 (B, L) 生成的 id（不含 <bos>），已结束的句子用 pad 填充。"""
    memory = model.encode(src, src_mask)
    B = src.size(0)
    ys = torch.full((B, 1), bos, dtype=torch.long, device=src.device)
    finished = torch.zeros(B, dtype=torch.bool, device=src.device)
    limit = _max_lens(src_mask, max_len_a, max_len_b, max_len_cap)
    for step in range(1, int(limit.max()) + 1):
        lp = _step_log_probs(model, memory, src_mask, ys, pad, bos, eos)
        nxt = lp.argmax(-1).masked_fill(finished, pad)
        ys = torch.cat([ys, nxt[:, None]], dim=1)
        finished |= (nxt == eos) | (step >= limit)  # 生成了 <eos>，或到达该句的最大长度
        if finished.all():  # 所有句子都已结束，提前停止
            break
    return ys[:, 1:]


def _filter_top_k_top_p(probs, top_k=0, top_p=0.0):
    """把 (N, V) 概率中不在 top-k / top-p（nucleus）支撑集内的位置置 0，并重新归一化。"""
    if top_k and top_k > 0:
        k = min(top_k, probs.size(-1))
        kth = probs.topk(k, dim=-1).values[:, -1:]
        probs = probs.masked_fill(probs < kth, 0.0)
    if top_p and top_p > 0:
        sorted_probs, sorted_idx = probs.sort(dim=-1, descending=True)
        cum = sorted_probs.cumsum(-1)
        # 保留“累积概率刚跨过 p”之前的 token（含跨过 p 的那个），即最小的 nucleus 集合
        keep = (cum - sorted_probs) < top_p
        keep[:, 0] = True
        mask = torch.zeros_like(probs, dtype=torch.bool).scatter_(1, sorted_idx, keep)
        probs = probs.masked_fill(~mask, 0.0)
    return probs / probs.sum(-1, keepdim=True)


@torch.no_grad()
def sample_decode(model, src, src_mask, bos, eos, pad, top_k=0, top_p=0.0, temperature=1.0,
                  max_len_a=1.5, max_len_b=10, max_len_cap=256, generator=None):
    """批量采样解码（温度 / top-k / top-p），返回 (B, L) 生成的 id（不含 <bos>），已结束的句子用 pad 填充。

    temperature 缩放 log 概率（<1 更保守，>1 更随机）；top_k > 0 只保留概率最高的 k 个 token；
    top_p ∈ (0, 1] 为 nucleus 采样，只保留累积概率达到 p 的最小集合。三者可以同时使用。
    generator 用于复现（见 nmt.translate --seed）。temperature <= 0 时等价于 greedy，请直接走 greedy_decode_batch。
    """
    if temperature <= 0:
        raise ValueError("temperature 必须为正；temperature=0 的等价设置请用 greedy 解码")
    memory = model.encode(src, src_mask)
    B = src.size(0)
    ys = torch.full((B, 1), bos, dtype=torch.long, device=src.device)
    finished = torch.zeros(B, dtype=torch.bool, device=src.device)
    limit = _max_lens(src_mask, max_len_a, max_len_b, max_len_cap)
    for step in range(1, int(limit.max()) + 1):
        lp = _step_log_probs(model, memory, src_mask, ys, pad, bos, eos)  # (B, V)，已屏蔽 <pad>/<bos>
        probs = (lp / temperature).exp()
        probs = _filter_top_k_top_p(probs, top_k, top_p)
        nxt = torch.multinomial(probs, 1, generator=generator).squeeze(1)
        nxt = nxt.masked_fill(finished, pad)  # 已结束的句子继续填 pad
        ys = torch.cat([ys, nxt[:, None]], dim=1)
        finished |= (nxt == eos) | (step >= limit)
        if finished.all():  # 所有句子都已结束，提前停止
            break
    return ys[:, 1:]


@torch.no_grad()
def beam_search(model, src, src_mask, bos, eos, pad, beam_size=5, len_penalty=1.0,
                max_len_a=1.5, max_len_b=10, max_len_cap=256):
    """批量 beam search，使用 GNMT 长度惩罚 lp(L) = ((5 + L) / 6) ** alpha。

    每个源句始终保留 K 条未结束的候选（live beam）。每一步：
      1. 从 K × V 个扩展中取累计 log 概率最高的 2K 个；
      2. 其中排在前 K 名、以 <eos> 结尾的，按归一化分数 score / lp(L) 移入该句的"已完成"列表，不再占用 beam；
      3. 其余候选中最好的 K 个作为新的 live beam（2K 个里至多 K 个是 <eos>，所以总能选满 K 个）。
    停止条件：live beam 的累计 log 概率只会越来越小，而 alpha >= 0 时 lp(L) 最大为 lp(最大长度)，所以任何 live beam 将来的
    归一化分数都不会超过 当前分数 / lp(最大长度)。当某句已有至少 K 个完成的候选、且这个上界不超过其中最好的分数时，
    再扩展也选不出更好的结果，停止该句（与 HuggingFace 的 early_stopping="never" 相同）。
    注意：fairseq 默认"攒满 K 个完成的候选就停止"，最先完成的往往是短句，alpha 较大时会过早停止、偏向短译文。
    最大长度按句计算（min(max_len_a * 源句长度 + max_len_b, max_len_cap)），到达后该句结束。
    到达最大长度仍没有任何完成的候选时，才退而用剩下的 live beam（按当前长度归一化）：
    写到上限都没生成 <eos> 的前缀不是完整的译文，alpha 较大时让它们和完成的候选一起比较，
    往往会让“重复到上限”的退化译文胜出。
    最后在已完成的候选中按归一化分数选最优。不做长度归一化（alpha=0）时，累计 log 概率总是偏向短句。

    返回 (B, L)：生成的 id（不含 <bos>，以 <eos> 结尾），较短的句子用 pad 补齐。
    """
    B, K = src.size(0), beam_size
    device = src.device
    memory = model.encode(src, src_mask)
    # 每个源句复制 K 份，按 [句0的K个beam, 句1的K个beam, ...] 排列成 (B*K, ...)
    memory = memory.repeat_interleave(K, dim=0)
    src_mask = src_mask.repeat_interleave(K, dim=0)

    ys = torch.full((B * K, 1), bos, dtype=torch.long, device=device)  # live beam 的前缀（含 <bos>）
    scores = torch.zeros(B, K, device=device)  # live beam 的累计 log 概率
    scores[:, 1:] = float("-inf")  # t=0 时所有 beam 完全相同：只从 beam 0 扩展，避免选出 K 个重复候选
    finalized = [[] for _ in range(B)]  # 每句已完成的候选：(归一化分数, token 列表)
    done = [False] * B

    def norm(score, length):
        return score / (((5.0 + length) / 6.0) ** len_penalty)

    max_steps = _max_lens(src_mask[::K], max_len_a, max_len_b, max_len_cap).tolist()  # 每句的最大长度
    # 每句长度惩罚的最大值，用于停止条件中的上界（alpha < 0 时 lp 随长度递减，最大值在 L = 1 处）
    lp_max = [max(((5.0 + m) / 6.0) ** len_penalty, 1.0) for m in max_steps]
    for step in range(1, max(max_steps) + 1):
        lp = _step_log_probs(model, memory, src_mask, ys, pad, bos, eos)  # (B*K, V)
        V = lp.size(-1)
        cand = (scores.view(-1, 1) + lp).view(B, K * V)  # 每个源句的 K*V 个候选
        top_scores, top_idx = cand.topk(2 * K, dim=-1)  # (B, 2K)，按分数从高到低
        beam_idx = torch.div(top_idx, V, rounding_mode="floor")  # 来自哪条 live beam
        tok = top_idx % V  # 追加的是哪个词
        is_eos = tok == eos

        # 2) 前 K 名中以 <eos> 结尾的候选移入已完成列表（长度 step 含 <eos>）
        eos_top = is_eos[:, :K] & torch.isfinite(top_scores[:, :K])
        if eos_top.any():
            prefixes = ys.view(B, K, -1)
            for b, j in eos_top.nonzero().tolist():
                if done[b]:
                    continue
                toks = prefixes[b, beam_idx[b, j], 1:].tolist() + [eos]
                finalized[b].append((norm(top_scores[b, j].item(), step), toks))

        # 3) 非 <eos> 候选中最好的 K 个继续扩展
        live_scores = top_scores.masked_fill(is_eos, float("-inf"))
        scores, pos = live_scores.topk(K, dim=-1)  # (B, K)，pos 为在 2K 个候选中的位置
        sel_beam = beam_idx.gather(1, pos)
        sel_tok = tok.gather(1, pos)
        ys = ys.view(B, K, -1).gather(1, sel_beam[..., None].expand(-1, -1, ys.size(-1)))
        ys = torch.cat([ys, sel_tok[..., None]], dim=-1).view(B * K, -1)

        # 停止条件（见函数说明）：live beam 的分数上界不可能超过已完成的最好候选时，该句结束
        best_live = scores.max(dim=-1).values.tolist()
        prefixes = None
        for b in range(B):
            if done[b]:
                continue
            if len(finalized[b]) >= K and best_live[b] / lp_max[b] <= max(f[0] for f in finalized[b]):
                done[b] = True
            elif step >= max_steps[b]:
                done[b] = True  # 到达该句的最大长度
                if not finalized[b]:
                    # 没有任何完成的候选：退而使用 live beam（没有 <eos>，长度为已生成的 token 数）
                    prefixes = ys.view(B, K, -1) if prefixes is None else prefixes
                    for k in range(K):
                        if torch.isfinite(scores[b, k]):
                            toks = prefixes[b, k, 1:].tolist()
                            finalized[b].append((norm(scores[b, k].item(), len(toks)), toks))
        if all(done):
            break

    best = [max(f, key=lambda x: x[0])[1] for f in finalized]
    L = max(len(t) for t in best)
    out = torch.full((B, L), pad, dtype=torch.long, device=device)
    for b, t in enumerate(best):
        out[b, : len(t)] = torch.tensor(t, dtype=torch.long, device=device)
    return out


@torch.no_grad()
def beam_search_frozen(model, src, src_mask, bos, eos, pad, beam_size=5, len_penalty=1.0,
                max_len_a=1.5, max_len_b=10, max_len_cap=256):
    """简化版批量 beam search（"冻结"已结束的候选），保留用于对比；默认请用 beam_search。

    每个源句维护 K 条候选（beam），每一步从 K × V 个扩展中选出累计 log 概率最高的 K 个。
    已结束（生成过 <eos>）的 beam 被"冻结"：只能以 0 代价追加 <pad>，分数不再变化，
    这样所有 beam 都可以放在一个规整的 (B, K, L) 张量里一起计算。
    最后按长度归一化后的分数 score / lp(L) 选出每句的最优结果；
    不做归一化的话，累计 log 概率总是偏向短句（alpha=0 即不惩罚）。

    与 beam_search 的区别：已结束的候选仍占着 K 个位置之一，并且在搜索过程中按未归一化的累计分数参与排序，
    长度惩罚只在最后对留下的 K 个候选重新排序。因此较早结束的短候选会挤占位置，增大 alpha 让译文变长的效果
    比 beam_search 弱（可用 nmt.translate --beam-impl frozen 对比）。
    """
    B, K = src.size(0), beam_size
    device = src.device
    memory = model.encode(src, src_mask)
    # 每个源句复制 K 份，按 [句0的K个beam, 句1的K个beam, ...] 排列成 (B*K, ...)
    memory = memory.repeat_interleave(K, dim=0)
    src_mask = src_mask.repeat_interleave(K, dim=0)

    ys = torch.full((B * K, 1), bos, dtype=torch.long, device=device)
    scores = torch.zeros(B, K, device=device)  # 每条 beam 的累计 log 概率
    scores[:, 1:] = float("-inf")  # t=0 时所有 beam 完全相同：只从 beam 0 扩展，避免选出 K 个重复候选
    finished = torch.zeros(B, K, dtype=torch.bool, device=device)
    lengths = torch.zeros(B, K, dtype=torch.long, device=device)  # 不含 pad 的生成长度（含 <eos>）
    limit = _max_lens(src_mask[::K], max_len_a, max_len_b, max_len_cap)  # 每句的最大长度 (B,)

    for step in range(1, int(limit.max()) + 1):
        lp = _step_log_probs(model, memory, src_mask, ys, pad, bos, eos)  # (B*K, V)
        V = lp.size(-1)
        fin = finished.view(-1)
        if fin.any():
            # 冻结已结束的 beam：唯一允许的扩展是 <pad>，代价为 0
            lp[fin] = float("-inf")
            lp[fin, pad] = 0.0
        cand = (scores.view(-1, 1) + lp).view(B, K * V)  # 每个源句的 K*V 个候选
        top_scores, top_idx = cand.topk(K, dim=-1)  # (B, K)
        beam_idx = torch.div(top_idx, V, rounding_mode="floor")  # 来自哪条旧 beam
        tok = top_idx % V  # 追加的是哪个词

        # 按 beam_idx 重排旧前缀，再接上新词
        ys = ys.view(B, K, -1).gather(1, beam_idx[..., None].expand(-1, -1, ys.size(-1)))
        ys = torch.cat([ys, tok[..., None]], dim=-1).view(B * K, -1)
        prev_fin = finished.gather(1, beam_idx)
        lengths = lengths.gather(1, beam_idx) + (~prev_fin).long()
        finished = prev_fin | (tok == eos) | (step >= limit)[:, None]  # 到达该句的最大长度后也冻结
        scores = top_scores
        if finished.all():
            break

    lp_norm = ((5.0 + lengths.float()) / 6.0) ** len_penalty
    best = (scores / lp_norm).argmax(-1)  # (B,)
    ys = ys.view(B, K, -1)[torch.arange(B, device=device), best]
    return ys[:, 1:]


def strip_special(ids_row, eos, pad):
    """在第一个 <eos> 处截断，并去掉 pad。"""
    out = []
    for t in ids_row:
        if t == eos:
            break
        if t != pad:
            out.append(t)
    return out
