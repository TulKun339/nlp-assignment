"""一键跑出实验三编程部分的全部结果与图。

用法（任意目录下均可）::

    python run_sentiment.py

运行结束后会在 ``sentiment/figures/`` 下生成 ``lambda_acc.png``。
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from features import load_data, build_vocab, vectorize
from logistic_regression import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, os.pardir, "data")
FIG_DIR = os.path.join(HERE, "figures")

# 固定随机种子，保证结果可复现
SEED = 42
LR = 0.1
EPOCHS = 30
BATCH_SIZE = 32


def load_splits():
    """读取训练集与开发集。"""
    train_labels, train_docs = load_data(os.path.join(DATA_DIR, "train.txt"))
    dev_labels, dev_docs = load_data(os.path.join(DATA_DIR, "dev.txt"))
    return train_labels, train_docs, dev_labels, dev_docs


def prepare(use_unigram, use_bigram, min_count=1):
    """建立词表并把训练集、开发集向量化。

    词表只在训练集上建立，开发集中的未登录特征在 vectorize 中被丢弃。
    """
    train_labels, train_docs, dev_labels, dev_docs = load_splits()
    vocab = build_vocab(train_docs, use_unigram, use_bigram, min_count=min_count)
    X_train = vectorize(train_docs, vocab, use_unigram, use_bigram)
    X_dev = vectorize(dev_docs, vocab, use_unigram, use_bigram)
    return X_train, train_labels, X_dev, dev_labels, len(vocab)


def accuracy(model, X, y):
    """计算准确率。"""
    correct = sum(1 for x, label in zip(X, y) if model.predict(x) == label)
    return correct / len(y)


def train_model(use_unigram, use_bigram, reg=0.0, min_count=1,
                lr=LR, epochs=EPOCHS, batch_size=BATCH_SIZE):
    """抽取特征、训练逻辑回归并返回模型与各项准确率。"""
    X_train, y_train, X_dev, y_dev, n_features = prepare(
        use_unigram, use_bigram, min_count)

    model = LogisticRegression(
        n_features, lr=lr, epochs=epochs, reg=reg,
        batch_size=batch_size, seed=SEED)
    model.fit(X_train, y_train)

    train_acc = accuracy(model, X_train, y_train)
    dev_acc = accuracy(model, X_dev, y_dev)
    return model, n_features, train_acc, dev_acc


def experiment_2a():
    """2(a)：无正则的 unigram / bigram 两个独立模型。"""
    print("=" * 56)
    print("2(a) 无正则：unigram vs bigram")
    print("=" * 56)
    results = {}
    for name, use_unigram, use_bigram in [
            ("unigram", True, False),
            ("bigram", False, True)]:
        _, n_features, train_acc, dev_acc = train_model(use_unigram, use_bigram)
        results[name] = (n_features, train_acc, dev_acc)
        print("{:<8s} 特征数={:>7d}  训练准确率={:.4f}  开发准确率={:.4f}".format(
            name, n_features, train_acc, dev_acc))
    return results


def experiment_2b():
    """2(b)：unigram 特征下 λ ∈ {0, 1e-2, 1e-1, 1, 10} 的准确率曲线。"""
    print("=" * 56)
    print("2(b) unigram + ℓ2 正则：λ 对准确率的影响")
    print("=" * 56)
    lambdas = [0.0, 1e-2, 1e-1, 1.0, 10.0]
    train_accs, dev_accs = [], []
    for lam in lambdas:
        _, n_features, train_acc, dev_acc = train_model(
            True, False, reg=lam)
        train_accs.append(train_acc)
        dev_accs.append(dev_acc)
        print("λ={:<6g}  训练准确率={:.4f}  开发准确率={:.4f}".format(
            lam, train_acc, dev_acc))

    # 补充探测：题设网格的下界以下是否还存在更优的 λ
    _, _, extra_train, extra_dev = train_model(True, False, reg=1e-3)
    print("补充 λ=1e-3  训练准确率={:.4f}  开发准确率={:.4f}".format(
        extra_train, extra_dev))

    os.makedirs(FIG_DIR, exist_ok=True)
    plt.figure(figsize=(6.0, 4.0))
    positions = list(range(len(lambdas)))
    plt.plot(positions, train_accs, marker="o", label="Train")
    plt.plot(positions, dev_accs, marker="s", label="Dev")
    plt.xticks(positions, ["0", "1e-2", "1e-1", "1", "10"])
    plt.xlabel(r"$\lambda$")
    plt.ylabel("Accuracy")
    plt.title("Unigram logistic regression: accuracy vs. $\\lambda$")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "lambda_acc.png"), dpi=150)
    plt.close()
    print("图片已保存到 sentiment/figures/lambda_acc.png")
    return lambdas, train_accs, dev_accs


def experiment_2c():
    """2(c)：改进方案——unigram + bigram 混合特征。"""
    print("=" * 56)
    print("2(c) 改进：unigram + bigram 混合特征")
    print("=" * 56)
    for min_count in (1, 2):
        _, n_features, train_acc, dev_acc = train_model(
            True, True, min_count=min_count)
        print("混合特征 min_count={}  特征数={:>7d}  训练准确率={:.4f}  "
              "开发准确率={:.4f}".format(
                  min_count, n_features, train_acc, dev_acc))


def main():
    train_labels, train_docs, dev_labels, dev_docs = load_splits()
    print("训练集 {} 条，开发集 {} 条".format(
        len(train_labels), len(dev_labels)))

    experiment_2a()
    experiment_2b()
    experiment_2c()


if __name__ == "__main__":
    main()
