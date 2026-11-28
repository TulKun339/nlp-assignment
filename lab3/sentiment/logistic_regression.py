"""从零实现的逻辑回归：小批量 SGD + ℓ2 正则。

目标函数（单样本）::

    L = -[y log p + (1 - y) log(1 - p)] + λ ||w||²

其中 p = sigmoid(w·x + b)。按题目定义 R(θ) = λ||θ||²，其梯度为 2λw；
正则项只作用于权重 w，不作用于偏置 b。
"""

import numpy as np


def sigmoid(z):
    """数值稳定的 sigmoid，避免 |z| 很大时 exp 溢出。"""
    if z >= 0:
        return 1.0 / (1.0 + np.exp(-z))
    exp_z = np.exp(z)
    return exp_z / (1.0 + exp_z)


class LogisticRegression:
    """二分类逻辑回归，特征用 ``{下标: 计数}`` 的稀疏字典表示。"""

    def __init__(self, n_features, lr=0.1, epochs=30, reg=0.0,
                 batch_size=32, seed=42):
        self.n_features = n_features
        self.lr = lr
        self.epochs = epochs
        self.reg = reg
        self.batch_size = batch_size
        self.seed = seed

        # 参数初始化：权重取很小的随机数，偏置为 0
        rng = np.random.RandomState(seed)
        self.w = rng.normal(0.0, 0.01, size=n_features)
        self.b = 0.0

    def _score(self, x):
        """计算 w·x + b，x 是稀疏字典。"""
        if not x:
            return self.b
        index = np.fromiter(x.keys(), dtype=np.int64, count=len(x))
        value = np.fromiter(x.values(), dtype=np.float64, count=len(x))
        return float(self.w[index] @ value) + self.b

    def predict_proba(self, x):
        """返回 P(y = 1 | x)。"""
        return sigmoid(self._score(x))

    def predict(self, x):
        """给定单个样本输出 0 / 1 预测。"""
        return 1 if self.predict_proba(x) >= 0.5 else 0

    def fit(self, X, y):
        """在训练集上做小批量随机梯度下降。"""
        y = np.asarray(y, dtype=np.float64)
        n = len(X)
        if n == 0:
            return self

        # 预先把稀疏字典转成 numpy 数组，避免训练循环里反复转换
        samples = []
        for x in X:
            if x:
                index = np.fromiter(x.keys(), dtype=np.int64, count=len(x))
                value = np.fromiter(x.values(), dtype=np.float64, count=len(x))
            else:
                index = np.empty(0, dtype=np.int64)
                value = np.empty(0, dtype=np.float64)
            samples.append((index, value))

        rng = np.random.RandomState(self.seed)
        for _ in range(self.epochs):
            order = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                batch = order[start:start + self.batch_size]
                grad_w = np.zeros_like(self.w)
                grad_b = 0.0
                for i in batch:
                    index, value = samples[i]
                    z = float(self.w[index] @ value) + self.b
                    coef = sigmoid(z) - y[i]
                    if index.size:
                        grad_w[index] += coef * value
                    grad_b += coef

                batch_size = len(batch)
                grad_w /= batch_size
                grad_b /= batch_size
                # ℓ2 正则梯度 2λw，偏置不参与
                grad_w += 2.0 * self.reg * self.w

                self.w -= self.lr * grad_w
                self.b -= self.lr * grad_b

        return self
