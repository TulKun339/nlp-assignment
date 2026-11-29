#!/usr/bin/env python3
"""实验四 2(a)：中文维基语料预处理。

流程：读取 JSON 数组/JSONL -> 繁转简 -> 清洗 -> jieba 分词 -> data/corpus.txt。
同时统计语料规模、min_count 词表大小，以及三个评测集的覆盖率。

用法（在 lab4 目录下）：
    python word2vec/preprocess.py
    python word2vec/preprocess.py --limit 2000 --output data/corpus.debug.txt
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

import jieba
from opencc import OpenCC

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = BASE_DIR.parent / "data" / "wikipedia-cn-20230720-filtered.json"
DEFAULT_OUTPUT = BASE_DIR.parent / "data" / "corpus.txt"
DEFAULT_EVAL_DIR = BASE_DIR.parent / "data" / "eval"
DEFAULT_RESULTS_DIR = BASE_DIR / "results"

EVAL_FILES = ("wordsim-240.txt", "wordsim-297.txt", "COS960.txt")

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HTML_RE = re.compile(r"<[^>]{1,200}>")
# 只保留中文、英文和数字；标点、空白与其他符号在分词后统一丢弃
TOKEN_RE = re.compile(r"[0-9a-z\u4e00-\u9fff]+")


def iter_json_array(path: Path, chunk_size: int = 1 << 20):
    """流式读取一个 JSON 数组，避免把 500MB 文件整体载入内存。"""
    decoder = json.JSONDecoder()
    with path.open("r", encoding="utf-8") as f:
        buf = ""
        pos = 0
        started = False
        eof = False
        while True:
            if pos >= len(buf):
                if eof:
                    return
                buf = f.read(chunk_size)
                pos = 0
                if not buf:
                    eof = True
                    return
            # 跳过空白、逗号和 BOM
            while pos < len(buf) and buf[pos] in " \t\r\n,\ufeff":
                pos += 1
            if pos >= len(buf):
                continue
            if not started:
                if buf[pos] != "[":
                    raise ValueError(f"{path} 不是 JSON 数组")
                started = True
                pos += 1
                continue
            if buf[pos] == "]":
                return
            try:
                obj, end = decoder.raw_decode(buf, pos)
            except json.JSONDecodeError:
                if eof:
                    raise
                more = f.read(chunk_size)
                if more:
                    # 保留未解析的半截对象，接上后续内容
                    buf = buf[pos:] + more
                    pos = 0
                else:
                    eof = True
                continue
            yield obj
            pos = end
            if pos > chunk_size:
                buf = buf[pos:]
                pos = 0


def iter_records(path: Path):
    """兼容 JSON 数组与 JSONL 两种格式。"""
    with path.open("r", encoding="utf-8") as f:
        head = f.read(4096).lstrip("\ufeff \t\r\n")
    if head.startswith("["):
        yield from iter_json_array(path)
    else:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)


def extract_text(record) -> str:
    if isinstance(record, str):
        return record
    if isinstance(record, dict):
        for key in ("completion", "text", "content"):
            value = record.get(key)
            if isinstance(value, str) and value.strip():
                return value
    return ""


def tokenize(text: str, converter: OpenCC) -> list[str]:
    text = converter.convert(text)
    text = unicodedata.normalize("NFKC", text)
    text = URL_RE.sub(" ", text)
    text = HTML_RE.sub(" ", text)
    tokens = []
    for token in jieba.lcut(text, cut_all=False):
        token = token.strip().lower()
        if token and TOKEN_RE.fullmatch(token):
            tokens.append(token)
    return tokens


def read_pairs(path: Path) -> list[tuple[str, str, float]]:
    pairs = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            try:
                score = float(parts[2])
            except ValueError:
                continue
            pairs.append((parts[0], parts[1], score))
    return pairs


def coverage(pairs, counts, min_count: int) -> dict:
    unique_words = []
    seen = set()
    for word1, word2, _ in pairs:
        for word in (word1, word2):
            if word not in seen:
                seen.add(word)
                unique_words.append(word)
    covered_words = [w for w in unique_words if counts.get(w, 0) >= min_count]
    covered_pairs = sum(
        1
        for w1, w2, _ in pairs
        if counts.get(w1, 0) >= min_count and counts.get(w2, 0) >= min_count
    )
    oov_examples = [w for w in unique_words if counts.get(w, 0) < min_count][:20]
    return {
        "total_pairs": len(pairs),
        "covered_pairs": covered_pairs,
        "pair_coverage": covered_pairs / len(pairs) if pairs else 0.0,
        "unique_words": len(unique_words),
        "covered_words": len(covered_words),
        "word_coverage": len(covered_words) / len(unique_words) if unique_words else 0.0,
        "oov_examples": oov_examples,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="中文维基语料预处理（繁转简 + jieba 分词）")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--min-count", type=int, default=5)
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 条记录，0 表示全部")
    parser.add_argument("--progress", type=int, default=2000, help="每处理 N 条打印一次进度")
    parser.add_argument("--opencc-config", default="t2s")
    parser.add_argument(
        "--userdict",
        type=Path,
        action="append",
        default=None,
        help="可选的自定义词典，可重复传入；用于测试能否提高评测集覆盖率",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        sys.exit(f"找不到输入文件：{args.input}")

    jieba.setLogLevel(logging.WARNING)
    if args.userdict:
        for path in args.userdict:
            jieba.load_userdict(str(path))
    converter = OpenCC(args.opencc_config)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    counts: Counter[str] = Counter()
    n_records = 0
    n_with_text = 0
    n_tokens = 0
    start = time.perf_counter()

    with args.output.open("w", encoding="utf-8", newline="\n") as fout:
        for record in iter_records(args.input):
            n_records += 1
            text = extract_text(record)
            if not text:
                continue
            n_with_text += 1
            tokens = tokenize(text, converter)
            if tokens:
                fout.write(" ".join(tokens) + "\n")
                counts.update(tokens)
                n_tokens += len(tokens)
            if args.limit and n_records >= args.limit:
                break
            if args.progress and n_records % args.progress == 0:
                elapsed = time.perf_counter() - start
                print(
                    f"[{n_records}] tokens={n_tokens} elapsed={elapsed:.1f}s",
                    file=sys.stderr,
                )

    elapsed = time.perf_counter() - start
    vocab_size = sum(1 for c in counts.values() if c >= args.min_count)

    eval_stats = {}
    rows = []
    for name in EVAL_FILES:
        path = args.eval_dir / name
        if not path.exists():
            eval_stats[name] = {"missing": True}
            continue
        stats = coverage(read_pairs(path), counts, args.min_count)
        eval_stats[name] = stats
        rows.append((name, stats))

    summary = {
        "input": str(args.input),
        "output": str(args.output),
        "records": n_records,
        "records_with_text": n_with_text,
        "tokens": n_tokens,
        "unique_tokens": len(counts),
        "min_count": args.min_count,
        "vocab_size": vocab_size,
        "elapsed_seconds": round(elapsed, 1),
        "eval": eval_stats,
    }
    stats_path = args.results_dir / "preprocess_stats.json"
    stats_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    coverage_path = args.results_dir / "eval_coverage.tsv"
    with coverage_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(
            "dataset\tunique_words\tcovered_words\tword_coverage\t"
            "total_pairs\tcovered_pairs\tpair_coverage\n"
        )
        for name, stats in rows:
            f.write(
                f"{name}\t{stats['unique_words']}\t{stats['covered_words']}\t"
                f"{stats['word_coverage']:.4f}\t{stats['total_pairs']}\t"
                f"{stats['covered_pairs']}\t{stats['pair_coverage']:.4f}\n"
            )

    print(f"记录数：{n_records}（含正文 {n_with_text}）")
    print(f"token 数：{n_tokens}")
    print(f"unique token 数：{len(counts)}")
    print(f"min_count={args.min_count} 词表大小：{vocab_size}")
    print(f"耗时：{elapsed:.1f}s")
    for name, stats in rows:
        print(
            f"{name}: 词覆盖 {stats['covered_words']}/{stats['unique_words']} "
            f"({stats['word_coverage']:.2%})，词对覆盖 "
            f"{stats['covered_pairs']}/{stats['total_pairs']} ({stats['pair_coverage']:.2%})"
        )
    print(f"统计已写入：{stats_path}")
    print(f"覆盖率已写入：{coverage_path}")


if __name__ == "__main__":
    main()
