"""用训练好的 checkpoint 翻译文件（中 -> 英），可选用 sacreBLEU 打分。

python -m nmt.translate --ckpt runs/base/checkpoint_best.pt \
    --input data/raw/test/newstest2019.zh --ref data/raw/test/newstest2019.en \
    --output runs/base/newstest2019.hyp --beam 5

输入每行一个中文句子，输出每行一个英文译文（行与行一一对应）。
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from .data import collate_src_only
from .decode import (beam_search, beam_search_frozen, greedy_decode_batch, sample_decode,
                     strip_special)
from .evaluate import score
from .model import build_model_from_config
from .text import normalize
from .tokenizer import decode, encode, load_tokenizers
from .utils import load_checkpoint, read_lines


@torch.no_grad()
def translate_ids(model, src_lists, meta, device, beam=1, max_tokens=6000, len_penalty=1.0,
                  max_len_a=1.5, max_len_b=10, max_src_len=None, amp_dtype=None, beam_impl="standard",
                  sample_kwargs=None):
    """src_lists：源端 id 列表（不含特殊 token）。返回生成的 id 列表，顺序与输入一致。

    先按长度排序再组 batch，以减少 padding。源句截断到 max_src_len 个 token（含 [SEP]），译文最多 max_src_len 个 token；
    max_src_len 默认取 binarize.py 的 --max-len（meta["max_len"]），与训练数据的长度上限一致。
    beam=1 时用 greedy 解码，否则用 beam search（beam_impl="standard" 为标准实现，"frozen" 为简化版，见 nmt/decode.py）。
    sample_kwargs 不为 None 时改用采样解码（temperature / top-k / top-p，只支持 beam=1）。
    """
    model.eval()
    max_src_len = max_src_len or meta.get("max_len", 256)
    src_lists = [s[: max_src_len - 1] for s in src_lists]
    order = sorted(range(len(src_lists)), key=lambda i: len(src_lists[i]))
    results = [None] * len(src_lists)
    # beam search 会把有效 batch 放大 beam 倍，所以按 beam 缩小每个 batch 的 token 预算
    budget = max(max_tokens // max(beam, 1), 1)
    i = 0
    while i < len(order):
        # 贪心地确定本 batch 的范围 order[i:j]，使 句数 × 最长句长 不超过 budget
        j, cur_max = i, 0
        while j < len(order):
            cur_max = max(cur_max, len(src_lists[order[j]]) + 1)
            if (j - i + 1) * cur_max > budget and j > i:
                break
            j += 1
        idx = order[i:j]
        src = collate_src_only([src_lists[k] for k in idx], meta["src_pad"], meta["src_eos"]).to(device)
        src_mask = (src != meta["src_pad"]).unsqueeze(-2)
        kw = dict(bos=meta["tgt_bos"], eos=meta["tgt_eos"], pad=meta["tgt_pad"],
                  max_len_a=max_len_a, max_len_b=max_len_b, max_len_cap=max_src_len)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            if beam > 1:
                search = beam_search if beam_impl == "standard" else beam_search_frozen
                out = search(model, src, src_mask, beam_size=beam, len_penalty=len_penalty, **kw)
            elif sample_kwargs is not None:
                out = sample_decode(model, src, src_mask, **kw, **sample_kwargs)
            else:
                out = greedy_decode_batch(model, src, src_mask, **kw)
        for k, row in zip(idx, out.tolist()):
            results[k] = strip_special(row, meta["tgt_eos"], meta["tgt_pad"])
        i = j
    return results


def translate_texts(model, texts, src_tok, tgt_tok, meta, device, **kw):
    """文本 -> 文本：规范化（与训练数据相同，见 nmt/text.py）→ 分词 → translate_ids → 反分词。"""
    ids = translate_ids(model, encode(src_tok, [normalize(t) for t in texts]), meta, device, **kw)
    # 译文中偶尔会出现换行符等空白（如 gpt2 的 token 198），统一替换成一个空格，保证输出文件与输入逐行对应
    return [" ".join(h.split()) for h in decode(tgt_tok, ids)]


def load_model(ckpt_path, device):
    """从 checkpoint 恢复模型（配置和 meta 都存在 checkpoint 里），返回 (model, cfg, meta)。"""
    ck = load_checkpoint(ckpt_path)
    cfg, meta = ck["config"], ck["meta"]
    model = build_model_from_config(cfg["model"], meta)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), cfg, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--input", required=True, help="每行一个中文句子")
    ap.add_argument("--output", required=True)
    ap.add_argument("--ref", help="英文参考译文；提供时打印 sacreBLEU / chrF")
    ap.add_argument("--tok-dir", help="分词器目录，默认为 checkpoint 配置中的 <bin_dir>/tokenizers")
    ap.add_argument("--beam", type=int, default=5, help="beam 大小；1 = greedy")
    ap.add_argument("--len-penalty", type=float, default=1.0, help="GNMT 长度惩罚的 alpha（默认 1.0）；0 = 不惩罚")
    ap.add_argument("--beam-impl", choices=["standard", "frozen"], default="standard",
                    help="standard：已结束的候选移出 beam（默认）；frozen：已结束的候选仍占着 beam 位置（简化版，用于对比）")
    ap.add_argument("--top-k", type=int, default=0, help="采样解码：只保留概率最高的 k 个 token（0 = 不过滤）")
    ap.add_argument("--top-p", type=float, default=0.0, help="采样解码：nucleus 采样阈值 p（0 = 不过滤）")
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="采样解码的温度（1.0 = 原分布；0 = 等价于 greedy，此时改用 greedy 解码）")
    ap.add_argument("--seed", type=int, help="采样解码的随机种子（固定后结果可复现）")
    ap.add_argument("--max-tokens", type=int, default=6000, help="每个 batch 的源端 token 预算（会再除以 beam）")
    ap.add_argument("--amp", choices=["auto", "bf16", "fp16", "none"], default="auto")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    model, cfg, meta = load_model(args.ckpt, device)
    tok_dir = args.tok_dir or Path(cfg["data"]["bin_dir"]) / "tokenizers"
    src_tok, tgt_tok = load_tokenizers(tok_dir)
    # 混合精度的选择逻辑与训练时相同；CPU 上一律用 float32
    amp = args.amp
    if amp == "auto":
        amp = "bf16" if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 else "fp16"
    amp = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None}[amp]
    if device.type == "cpu":
        amp = None

    texts = read_lines(args.input)
    # 采样解码：temperature != 1 / top-k > 0 / top-p > 0 时启用，且只能配合 beam=1
    if args.temperature < 0:
        raise SystemExit("--temperature 不能为负（0 表示等价于 greedy）")
    sampling = args.top_k > 0 or args.top_p > 0 or args.temperature not in (0.0, 1.0)
    sample_kwargs = None
    if sampling:
        if args.beam != 1:
            raise SystemExit("采样解码请设置 --beam 1（不能与 beam search 同时使用）")
        generator = None
        if args.seed is not None:
            generator = torch.Generator(device=device)
            generator.manual_seed(args.seed)
        sample_kwargs = dict(top_k=args.top_k, top_p=args.top_p, temperature=args.temperature,
                             generator=generator)
    t0 = time.time()
    hyps = translate_texts(model, texts, src_tok, tgt_tok, meta, device, beam=args.beam,
                           max_tokens=args.max_tokens, len_penalty=args.len_penalty, amp_dtype=amp,
                           beam_impl=args.beam_impl, sample_kwargs=sample_kwargs)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text("\n".join(hyps) + "\n", encoding="utf-8")
    print(f"translated {len(texts)} sentences in {time.time() - t0:.1f}s -> {args.output}")
    if args.ref:
        refs = read_lines(args.ref)
        for k, v in score(hyps, refs).items():
            print(f"{k}: {v}")


if __name__ == "__main__":
    main()
