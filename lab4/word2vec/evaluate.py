#!/usr/bin/env python3
"""实验四 2(c)：词向量内在评测（自己实现，不调用 gensim）。

包含三部分：
1. 三个中文词相似度数据集上的 Spearman 相关（未登录词对跳过）；
2. 指定查询词的 Top-N 最近邻；
3. COS960 上模型排序与人工排序差异最大的词对。

用法（在 lab4 目录下）：
    python word2vec/evaluate.py --label baseline
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_VECTORS = BASE_DIR.parent / "output" / "sg_w5.txt"
DEFAULT_EVAL_DIR = BASE_DIR.parent / "data" / "eval"
DEFAULT_RESULTS_DIR = BASE_DIR / "results"

EVAL_FILES = ("wordsim-240.txt", "wordsim-297.txt", "COS960.txt")
DEFAULT_QUERIES = [
    "北京",
    "语言",
    "苹果",
    "计算机",
    "足球",
    "孔子",
    "春节",
    "快乐",
    "银行",
    "小米",
    "病毒",
    "鼠标",
]


def load_vectors(path: Path):
    """读取 word2vec 文本格式，返回 (words, L2 归一化矩阵, word->row, 维度)。"""
    if not path.exists():
        raise FileNotFoundError(f"找不到词向量文件：{path}")
    with path.open("r", encoding="utf-8") as f:
        header = f.readline().strip().split()
        if len(header) != 2:
            raise ValueError(f"{path} 首行不是“词数 维度”")
        n, dim = int(header[0]), int(header[1])
        matrix = np.zeros((n, dim), dtype=np.float32)
        words = []
        row = 0
        for line in f:
            parts = line.rstrip("\n").split()
            if len(parts) < dim + 1:
                continue
            try:
                vector = np.asarray(parts[1 : dim + 1], dtype=np.float32)
            except ValueError:
                continue
            words.append(parts[0])
            matrix[row] = vector
            row += 1
            if row >= n:
                break
    if row == 0:
        raise ValueError(f"{path} 中没有读到词向量")
    matrix = matrix[:row]
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix /= np.maximum(norms, 1e-12)
    index = {word: i for i, word in enumerate(words)}
    return words, matrix, index, dim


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


def evaluate_dataset(pairs, index, matrix) -> dict:
    cosines = []
    gold = []
    covered = 0
    unique_words = set()
    for word1, word2, score in pairs:
        unique_words.add(word1)
        unique_words.add(word2)
        i = index.get(word1)
        j = index.get(word2)
        if i is None or j is None:
            continue
        cosines.append(float(matrix[i] @ matrix[j]))
        gold.append(score)
        covered += 1

    rho = float("nan")
    if covered >= 3 and len(set(cosines)) > 1:
        rho = float(spearmanr(cosines, gold).statistic)

    covered_words = sum(1 for word in unique_words if word in index)
    return {
        "total_pairs": len(pairs),
        "covered_pairs": covered,
        "pair_coverage": covered / len(pairs) if pairs else 0.0,
        "unique_words": len(unique_words),
        "covered_words": covered_words,
        "word_coverage": covered_words / len(unique_words) if unique_words else 0.0,
        "spearman": rho,
    }


def neighbors_for(query, words, matrix, index, topn: int):
    if topn <= 0:
        return []
    query_index = index.get(query)
    if query_index is None:
        return []
    scores = matrix @ matrix[query_index]
    scores[query_index] = -np.inf
    k = min(topn, len(scores))
    candidates = np.argpartition(-scores, k - 1)[:k]
    candidates = candidates[np.argsort(-scores[candidates])]
    return [(words[i], float(scores[i])) for i in candidates]


def cos960_errors(pairs, index, matrix, topk: int):
    records = []
    for word1, word2, human_score in pairs:
        i = index.get(word1)
        j = index.get(word2)
        if i is None or j is None:
            continue
        records.append(
            {
                "word1": word1,
                "word2": word2,
                "human_score": human_score,
                "model_cosine": float(matrix[i] @ matrix[j]),
            }
        )
    if not records:
        return []

    model_ranks = rankdata([-r["model_cosine"] for r in records], method="average")
    human_ranks = rankdata([-r["human_score"] for r in records], method="average")
    for record, model_rank, human_rank in zip(records, model_ranks, human_ranks):
        record["model_rank"] = float(model_rank)
        record["human_rank"] = float(human_rank)
        record["rank_diff"] = abs(float(model_rank) - float(human_rank))
    records.sort(key=lambda r: r["rank_diff"], reverse=True)
    return records[:topk]


def read_train_meta(path: Path) -> dict:
    if not path.exists():
        return {}
    meta = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            meta[key.strip()] = value.strip()
    return meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="词向量内在评测")
    parser.add_argument("--vectors", type=Path, default=DEFAULT_VECTORS)
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--label", default="baseline", help="本次实验标签，用于命名结果文件")
    parser.add_argument("--topn", type=int, default=10)
    parser.add_argument("--errors-topk", type=int, default=5)
    parser.add_argument("--queries", nargs="*", default=None)
    parser.add_argument("--train-meta", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)

    words, matrix, index, dim = load_vectors(args.vectors)
    print(f"词表大小：{len(words)}，维度：{dim}")

    datasets = {}
    tsv_lines = [
        "dataset\ttotal_pairs\tcovered_pairs\tpair_coverage\t"
        "unique_words\tcovered_words\tword_coverage\tspearman"
    ]
    for name in EVAL_FILES:
        path = args.eval_dir / name
        if not path.exists():
            print(f"[跳过] 找不到评测集：{path}")
            continue
        stats = evaluate_dataset(read_pairs(path), index, matrix)
        datasets[name] = stats
        tsv_lines.append(
            f"{name}\t{stats['total_pairs']}\t{stats['covered_pairs']}\t"
            f"{stats['pair_coverage']:.4f}\t{stats['unique_words']}\t"
            f"{stats['covered_words']}\t{stats['word_coverage']:.4f}\t"
            f"{stats['spearman']:.6f}"
        )
        print(
            f"{name}: 词对 {stats['covered_pairs']}/{stats['total_pairs']}，"
            f"词覆盖 {stats['word_coverage']:.2%}，Spearman={stats['spearman']:.4f}"
        )

    similarity_path = args.results_dir / f"{args.label}_similarity.tsv"
    similarity_path.write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")

    queries = args.queries if args.queries else DEFAULT_QUERIES
    neighbor_rows = []
    neighbor_summary = {}
    for query in queries:
        neighbors = neighbors_for(query, words, matrix, index, args.topn)
        if not neighbors:
            print(f"[跳过] 查询词不在词表中：{query}")
            continue
        neighbor_summary[query] = neighbors
        for rank, (word, score) in enumerate(neighbors, start=1):
            neighbor_rows.append(f"{query}\t{rank}\t{word}\t{score:.6f}")
    neighbor_path = args.results_dir / f"{args.label}_neighbors.tsv"
    neighbor_path.write_text(
        "query\trank\tneighbor\tcosine\n" + "\n".join(neighbor_rows) + "\n",
        encoding="utf-8",
    )

    error_rows = []
    cos960_path = args.eval_dir / "COS960.txt"
    if cos960_path.exists():
        errors = cos960_errors(
            read_pairs(cos960_path), index, matrix, args.errors_topk
        )
        for record in errors:
            error_rows.append(
                f"{record['word1']}\t{record['word2']}\t{record['human_score']}\t"
                f"{record['model_cosine']:.6f}\t{record['model_rank']:.1f}\t"
                f"{record['human_rank']:.1f}\t{record['rank_diff']:.1f}"
            )
    error_path = args.results_dir / f"{args.label}_cos960_errors.tsv"
    error_path.write_text(
        "word1\tword2\thuman_score\tmodel_cosine\tmodel_rank\thuman_rank\trank_diff\n"
        + "\n".join(error_rows)
        + "\n",
        encoding="utf-8",
    )

    meta_path = args.train_meta or (
        args.results_dir / f"train_meta_{args.label}.txt"
    )
    summary = {
        "label": args.label,
        "vectors": str(args.vectors),
        "vocab_size": len(words),
        "dim": dim,
        "datasets": datasets,
        "queries": neighbor_summary,
        "training": read_train_meta(meta_path),
    }
    summary_path = args.results_dir / f"{args.label}_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"相似度结果：{similarity_path}")
    print(f"最近邻结果：{neighbor_path}")
    print(f"COS960 误差：{error_path}")
    print(f"汇总结果：{summary_path}")


if __name__ == "__main__":
    main()
