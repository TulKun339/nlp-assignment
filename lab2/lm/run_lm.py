"""实验二（编程部分）一键运行脚本。

用法（在 lab2/lm 目录下）：
    python run_lm.py

依次完成：
    (a) basicTokenize / nltkTokenize 分词与 Top-10 词频统计；
    (b) 前 100 个高频词的 Zipf 图（线性坐标 + 双对数坐标）；
    (c) 未平滑二元模型在训练集 / 验证集上的困惑度；
    (d) add-α 平滑在不同 α 下的困惑度曲线。

(e) 为文字论述题，不在本脚本中实现。
图片保存到 lm/figures/ 下的 zipf.png 与 alpha_ppl.png。
"""

import importlib.util
import math
import os
import sys
from collections import Counter
from pathlib import Path

from tokenize import basicTokenize, nltkTokenize, topKWords, splitSentences

from ngram_lm import trainBigram

# lm/tokenize.py 与标准库的 tokenize 模块同名，而脚本目录又位于 sys.path 首位，
# 于是 `import tokenize` 会拿到本项目自己的分词模块。matplotlib / nltk 等库内部
# 依赖标准库的 tokenize.open，这里按文件路径重新加载标准库版本并注册回去。
_spec = importlib.util.spec_from_file_location(
    "tokenize", Path(os.__file__).resolve().parent / "tokenize.py"
)
_stdlib_tokenize = importlib.util.module_from_spec(_spec)
sys.modules["tokenize"] = _stdlib_tokenize
_spec.loader.exec_module(_stdlib_tokenize)

import matplotlib

matplotlib.use("Agg")  # 无图形界面的环境下也能保存图片
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"
FIG_DIR = BASE_DIR / "figures"

TRAIN_FILE = "brown-train.txt"
VAL_FILE = "brown-val.txt"

ALPHAS = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]


def readText(path):
    """读取 UTF-8 文本。"""
    return path.read_text(encoding="utf-8")


def tokenizeCorpus(text, tokenizer):
    """先按标点切句，再逐句分词，返回 list[list[str]]。"""
    return [tokenizer(sentence) for sentence in splitSentences(text)]


def flatten(sentences):
    """把句子列表展平成一个词列表。"""
    return [word for sentence in sentences for word in sentence]


def formatPpl(value):
    """格式化困惑度，inf 单独标记。"""
    return "inf" if math.isinf(value) else f"{value:.2f}"


def printTopK(label, tokens, k=10):
    """打印词列表中出现频率最高的 k 个词。"""
    print(f"[{label}] 总词数 = {len(tokens)}，词表大小 = {len(set(tokens))}")
    for rank, (word, freq) in enumerate(topKWords(tokens, k), start=1):
        print(f"  {rank:>2}. {word!r:<14} {freq:>8}")


def plotZipf(tokens, out_path, top_k=100):
    """画前 top_k 个高频词的频率-排名图（线性 + 双对数）。"""
    counts = [freq for _, freq in Counter(tokens).most_common(top_k)]
    ranks = list(range(1, len(counts) + 1))

    fig, (ax_linear, ax_log) = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax in (ax_linear, ax_log):
        ax.set_xlabel("Rank")
        ax.set_ylabel("Frequency")
        ax.grid(True, which="both", linestyle=":", linewidth=0.6)

    ax_linear.plot(ranks, counts, color="#2b6cb0", marker="o", markersize=3)
    ax_linear.set_title(f"Top-{top_k} word frequencies (linear scale)")

    ax_log.loglog(ranks, counts, color="#c05621", marker="o", markersize=3)
    ax_log.set_title(f"Top-{top_k} word frequencies (log-log scale)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Zipf 图已保存 -> {out_path}")


def plotAlphaCurve(alphas, train_ppls, val_ppls, out_path):
    """画训练集 / 验证集困惑度随 α 变化的曲线（双对数坐标）。"""
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(alphas, train_ppls, color="#2b6cb0", marker="o", label="train")
    ax.plot(alphas, val_ppls, color="#c05621", marker="s", label="validation")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel("Perplexity")
    ax.set_title(r"Perplexity vs. add-$\alpha$ smoothing")
    ax.grid(True, which="both", linestyle=":", linewidth=0.6)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"α-困惑度曲线已保存 -> {out_path}")


def main():
    train_path = DATA_DIR / TRAIN_FILE
    val_path = DATA_DIR / VAL_FILE
    for path in (train_path, val_path):
        if not path.exists():
            raise SystemExit(f"缺少数据文件 {path}，请先按 README 把 Brown 语料放进 data/。")

    FIG_DIR.mkdir(exist_ok=True)
    train_text = readText(train_path)
    val_text = readText(val_path)

    # ---------- (a) 分词与 Top-10 词频 ----------
    print("=" * 64)
    print("(a) 分词与 Top-10 词频")
    print("=" * 64)
    basic_sents = tokenizeCorpus(train_text, basicTokenize)
    nltk_sents = tokenizeCorpus(train_text, nltkTokenize)
    basic_tokens = flatten(basic_sents)
    nltk_tokens = flatten(nltk_sents)

    print(f"训练集句子数 = {len(basic_sents)}")
    print()
    printTopK("basicTokenize", basic_tokens)
    print()
    printTopK("nltkTokenize", nltk_tokens)

    # ---------- (b) Zipf 定律 ----------
    print()
    print("=" * 64)
    print("(b) Zipf 定律（前 100 个高频词）")
    print("=" * 64)
    plotZipf(nltk_tokens, FIG_DIR / "zipf.png")

    # ---------- (c) 未平滑二元模型 ----------
    # (c)(d)(e) 统一使用 basicTokenize + bigram
    val_sents = tokenizeCorpus(val_text, basicTokenize)

    print()
    print("=" * 64)
    print("(c) 未平滑二元语言模型")
    print("=" * 64)
    model = trainBigram(basic_sents, alpha=0.0)
    print(f"词表大小 |V| = {model.vocabSize}，训练集被预测词数 = {model.nTokens}")

    train_res = model.perplexity(basic_sents)
    val_res = model.perplexity(val_sents)

    print(f"训练集困惑度 = {formatPpl(train_res['ppl'])}")
    print(f"验证集困惑度 = {formatPpl(val_res['ppl'])}")
    if math.isinf(val_res["ppl"]):
        print(f"  验证集出现 {val_res['nZeroBigrams']} 个零概率二元组（log 0 = -inf），"
              f"故困惑度为无穷大。")
    print(f"验证集被映射为 <unk> 的词占比 = {val_res['nOOV'] / val_res['nTokens']:.2%}")

    # ---------- (d) add-α 平滑 ----------
    print()
    print("=" * 64)
    print("(d) add-α 平滑")
    print("=" * 64)
    print(f"{'alpha':<10}{'train_ppl':>16}{'val_ppl':>16}")

    alphas = []
    train_ppls = []
    val_ppls = []
    for alpha in ALPHAS:
        model.alpha = alpha  # 计数不变，只改平滑强度
        train_ppl = model.perplexity(basic_sents)["ppl"]
        val_ppl = model.perplexity(val_sents)["ppl"]
        alphas.append(alpha)
        train_ppls.append(train_ppl)
        val_ppls.append(val_ppl)
        print(f"{alpha:<10g}{train_ppl:>16.2f}{val_ppl:>16.2f}")

    plotAlphaCurve(alphas, train_ppls, val_ppls, FIG_DIR / "alpha_ppl.png")

    best_alpha, best_val_ppl = min(zip(alphas, val_ppls), key=lambda pair: pair[1])
    print(f"验证集困惑度最低的 α = {best_alpha:g}（{best_val_ppl:.2f}）")


if __name__ == "__main__":
    main()
