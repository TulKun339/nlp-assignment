"""对反分词后的英文译文计算 sacreBLEU / chrF。

python -m nmt.evaluate --hyp hyp.en --ref ref.en

sacreBLEU 在内部用固定的分词规则（英文默认 13a）处理原始文本，因此不同系统的分数可以直接比较；
不要先对译文做自定义分词再算 BLEU。gpt2 的 byte-level BPE 能无损还原原文，所以译文可以直接送进来。
"""

from __future__ import annotations

import argparse

import sacrebleu

from .utils import read_lines


def score(hyps: list[str], refs: list[str]) -> dict:
    """语料级 BLEU 与 chrF（一个参考译文）。bleu_detail 含 n-gram 精确率和长度惩罚 BP，方便写报告时分析。"""
    assert len(hyps) == len(refs), f"{len(hyps)} hyps vs {len(refs)} refs"
    bleu = sacrebleu.corpus_bleu(hyps, [refs])  # 英文目标端默认使用 13a 分词
    chrf = sacrebleu.corpus_chrf(hyps, [refs])
    return {"BLEU": round(bleu.score, 2), "chrF": round(chrf.score, 2), "bleu_detail": str(bleu)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hyp", required=True, help="系统译文，每行一句")
    ap.add_argument("--ref", required=True, help="参考译文，每行一句，行数须与 --hyp 一致")
    args = ap.parse_args()
    hyps, refs = read_lines(args.hyp), read_lines(args.ref)
    for k, v in score(hyps, refs).items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
