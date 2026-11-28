# nlp-fall2026-lab3

姓名：赵振为  
学号：202311581273

## 环境说明

- Python 3（开发与测试使用 3.11）
- 仅依赖 `numpy`、`matplotlib` 与标准库，未使用 `sklearn`、`torch` 等现成模型或优化器
- 安装依赖：

```bash
pip install numpy matplotlib
```

## 数据准备

将实验数据放入 `data/` 目录，文件结构如下（数据文件不提交到仓库）：

```
data/
|-- train.txt   # 训练集
`-- dev.txt     # 开发集
```

每行格式为 `标签（1 正面 / 0 负面） 词1 词2 ...`，词之间以空格分隔。

## 复现方式

```bash
cd sentiment
python run_sentiment.py
```

脚本会依次完成：

1. 2(a)：分别训练无正则的 unigram 与 bigram 逻辑回归，打印训练集/开发集准确率；
2. 2(b)：在 unigram 特征上扫描 `λ ∈ {0, 1e-2, 1e-1, 1, 10}`，打印准确率并生成
   `sentiment/figures/lambda_acc.png`；
3. 2(c)：训练 unigram + bigram 混合特征模型，打印与基线的对比结果。

随机种子固定为 `42`，重复运行结果一致。

## 报告

理论部分与编程部分均写在 `report/report.tex` 中，编译方式：

```bash
cd report
xelatex report.tex
```

（`ctexart` 文档类，建议使用 XeLaTeX 编译。）
