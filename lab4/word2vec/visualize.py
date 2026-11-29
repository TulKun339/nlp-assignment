#!/usr/bin/env python3
"""实验四 2(e)：词向量可视化（PCA / t-SNE）。

生成：
    word2vec/figures/pca.png        语义类别降维散点图
    word2vec/figures/tsne.png
    word2vec/figures/neighbors.png  查询词及其 Top-N 最近邻

用法（在 lab4 目录下）：
    python word2vec/visualize.py --label baseline
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from evaluate import DEFAULT_VECTORS, load_vectors, neighbors_for

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_FIGURES_DIR = BASE_DIR / "figures"

CATEGORIES = {
    "省份": [
        "北京", "上海", "天津", "重庆", "河北", "山西", "辽宁", "吉林",
        "黑龙江", "江苏", "浙江", "安徽", "福建", "江西", "山东", "河南",
        "湖北", "湖南", "广东", "海南", "四川", "贵州", "云南", "陕西",
        "甘肃", "青海", "台湾", "内蒙古", "广西", "西藏", "宁夏", "新疆",
    ],
    "动物": [
        "猫", "狗", "马", "牛", "羊", "猪", "鸡", "鸭", "鹅", "兔",
        "老虎", "狮子", "大象", "猴子", "熊", "狼", "鹿", "熊猫",
        "企鹅", "鲸鱼", "鲨鱼", "海豚", "狐狸", "松鼠", "青蛙", "蛇",
        "乌龟", "孔雀",
    ],
    "颜色": [
        "红色", "橙色", "黄色", "绿色", "青色", "蓝色", "紫色", "黑色",
        "白色", "灰色", "粉红", "棕色", "金色", "银色", "褐色",
    ],
    "朝代": [
        "夏朝", "商朝", "周朝", "秦朝", "汉朝", "三国", "晋朝", "隋朝",
        "唐朝", "宋朝", "元朝", "明朝", "清朝",
    ],
    "职业": [
        "教师", "医生", "护士", "律师", "工程师", "程序员", "会计", "记者",
        "警察", "消防员", "司机", "厨师", "演员", "歌手", "画家", "作家",
        "科学家", "农民", "工人", "商人", "运动员", "飞行员",
    ],
    "体育": [
        "足球", "篮球", "排球", "网球", "乒乓球", "羽毛球", "棒球",
        "高尔夫", "游泳", "跑步", "跳远", "跳高", "体操", "举重",
        "拳击", "柔道", "跆拳道", "击剑", "射击", "射箭", "滑雪",
        "滑冰", "马拉松",
    ],
}

QUERIES = ["北京", "苹果", "计算机", "足球", "孔子", "快乐"]
FONT_CANDIDATES = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "WenQuanYi Micro Hei",
    "Arial Unicode MS",
]


def setup_font() -> None:
    available = {font.name for font in font_manager.fontManager.ttflist}
    for name in FONT_CANDIDATES:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    else:
        print("[警告] 未找到中文字体，图中汉字可能显示为方块")
    plt.rcParams["axes.unicode_minus"] = False


def collect_words(index):
    words, labels, missing = [], [], {}
    for category, items in CATEGORIES.items():
        present = [word for word in items if word in index]
        missing[category] = [word for word in items if word not in index]
        for word in present:
            words.append(word)
            labels.append(category)
    return words, labels, missing


def scatter_plot(coords, words, labels, title, out_path: Path) -> None:
    categories = list(dict.fromkeys(labels))
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    plt.figure(figsize=(14, 10))
    for i, category in enumerate(categories):
        idx = [j for j, label in enumerate(labels) if label == category]
        plt.scatter(
            coords[idx, 0],
            coords[idx, 1],
            s=70,
            color=colors[i % 10],
            label=category,
            alpha=0.85,
            edgecolors="none",
        )
    for (x, y), word in zip(coords, words):
        plt.annotate(
            word,
            (x, y),
            fontsize=7,
            xytext=(3, 3),
            textcoords="offset points",
        )
    plt.title(title)
    plt.legend(loc="best", fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def run_tsne(matrix, seed: int, perplexity: float):
    n = len(matrix)
    if n <= 3:
        raise ValueError("样本太少，无法运行 t-SNE")
    perplexity = float(min(perplexity, max(2, n - 1)))
    return TSNE(
        n_components=2,
        perplexity=perplexity,
        random_state=seed,
        init="pca",
        learning_rate="auto",
    ).fit_transform(matrix)


def neighbor_plot(words, matrix, index, queries, topn, seed, out_path: Path) -> None:
    groups = {}
    for query in queries:
        neighbors = neighbors_for(query, words, matrix, index, topn)
        if neighbors:
            groups[query] = neighbors
        else:
            print(f"[跳过] 查询词不在词表中：{query}")

    order = []
    group_of = {}
    for query, neighbors in groups.items():
        for word in [query] + [w for w, _ in neighbors]:
            if word not in group_of:
                group_of[word] = query
                order.append(word)
    if len(order) <= 3:
        print("[跳过] 可用的近邻词太少，未生成 neighbors.png")
        return

    vectors = matrix[[index[word] for word in order]]
    coords = run_tsne(vectors, seed, perplexity=min(10, max(2, len(order) - 1)))

    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    plt.figure(figsize=(14, 12))
    for i, query in enumerate(groups):
        members = [j for j, word in enumerate(order) if group_of[word] == query]
        plain = [j for j in members if order[j] != query]
        if plain:
            plt.scatter(
                coords[plain, 0],
                coords[plain, 1],
                s=70,
                color=colors[i % 10],
                label=f"{query} 的近邻",
                alpha=0.85,
                edgecolors="none",
            )
        query_index = order.index(query)
        plt.scatter(
            coords[query_index, 0],
            coords[query_index, 1],
            s=260,
            marker="*",
            color=colors[i % 10],
            edgecolors="black",
            linewidths=0.8,
            label=f"查询词：{query}",
        )
    for (x, y), word in zip(coords, order):
        plt.annotate(
            word,
            (x, y),
            fontsize=8,
            xytext=(3, 3),
            textcoords="offset points",
        )
    plt.title(f"查询词及其 Top-{topn} 最近邻（t-SNE）")
    plt.legend(loc="best", fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="词向量 PCA / t-SNE 可视化")
    parser.add_argument("--vectors", type=Path, default=DEFAULT_VECTORS)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--topn", type=int, default=10)
    parser.add_argument("--perplexity", type=float, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--queries", nargs="*", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_font()
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    words, matrix, index, dim = load_vectors(args.vectors)
    print(f"词表大小：{len(words)}，维度：{dim}")

    plot_words, labels, missing = collect_words(index)
    for category, items in missing.items():
        if items:
            print(f"[提示] {category} 中不在词表里的词：{', '.join(items)}")
    print(f"可视化词数：{len(plot_words)}，类别数：{len(set(labels))}")

    plot_matrix = matrix[[index[word] for word in plot_words]]

    pca_coords = PCA(n_components=2, random_state=args.seed).fit_transform(plot_matrix)
    pca_path = args.figures_dir / "pca.png"
    scatter_plot(pca_coords, plot_words, labels, "语义类别词向量的 PCA 投影", pca_path)

    tsne_coords = run_tsne(plot_matrix, args.seed, args.perplexity)
    tsne_path = args.figures_dir / "tsne.png"
    scatter_plot(
        tsne_coords, plot_words, labels, "语义类别词向量的 t-SNE 投影", tsne_path
    )

    queries = args.queries if args.queries else QUERIES
    neighbors_path = args.figures_dir / "neighbors.png"
    neighbor_plot(
        words, matrix, index, queries, args.topn, args.seed, neighbors_path
    )

    print(f"已生成：{pca_path}")
    print(f"已生成：{tsne_path}")
    print(f"已生成：{neighbors_path}")


if __name__ == "__main__":
    main()
