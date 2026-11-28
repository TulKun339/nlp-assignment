# 实验二：n-gram 语言模型与平滑

北京语言大学 信息科学学院 · 自然语言处理（2026 秋）

| 姓名     | 学号           |
| -------- | -------------- |
| `赵振为` | `202311581273` |

本仓库包含实验二的理论推导与编程实现。编程部分在 Brown 语料上从零实现二元（bigram）语言模型、对数空间困惑度计算与 add-α（Laplace）平滑，并分析分词差异、Zipf 定律以及平滑强度对困惑度的影响。语言模型全部用 Python 标准库实现，未调用 `nltk.lm`、`sklearn` 等现成实现。

## 目录结构

```text
lab2/
|-- README.md
|-- data/                 # 数据集（不提交）
|   |-- brown-train.txt
|   `-- brown-val.txt
|-- lm/
|   |-- tokenize.py       # basicTokenize / nltkTokenize / topKWords / splitSentences
|   |-- ngram_lm.py       # BigramLM：计数、add-α 平滑、困惑度
|   |-- run_lm.py         # 一键跑出全部结果与图片
|   `-- figures/          # zipf.png、alpha_ppl.png
`-- report/
    |-- report.tex        # 理论 + 编程的完整报告
    `-- report.pdf        # 编译产物
```

## 环境说明

- Python 3.9 及以上（实测 3.14.10）
- 依赖：`matplotlib`、`nltk`（仅用于分词）
- 安装：

```bash
pip install matplotlib nltk
```

`nltkTokenize` 使用 `word_tokenize(text, preserve_line=True)`。切句由 `splitSentences` 按标点规则完成，因此不需要下载 `punkt` / `punkt_tab`；若想改用 NLTK 默认的句内切分，可执行：

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

## 数据准备

数据文件不纳入版本控制，请把以下两个文件放入 `lab2/data/`：

| 用途           | 文件                   |
| -------------- | ---------------------- |
| 语言模型训练集 | `data/brown-train.txt` |
| 语言模型验证集 | `data/brown-val.txt`   |

## 如何复现

```bash
cd lab2/lm
python run_lm.py
```

也可以在仓库根目录执行 `python lab2/lm/run_lm.py`。脚本用 `__file__` 定位数据与输出目录，不依赖本地绝对路径。

运行后：

- 控制台依次输出 (a) 两种分词的 Top-10 词频、(c) 未平滑模型的训练 / 验证困惑度、(d) 各 α 的困惑度；
- 生成 `lm/figures/zipf.png`（前 100 个高频词，线性 + 双对数坐标）与 `lm/figures/alpha_ppl.png`（训练 / 验证困惑度随 α 变化，双对数坐标）。

编译报告：

```bash
cd lab2/report
xelatex report.tex
xelatex report.tex
```

## 实现约定

- 句子切分：数据文件是单行整段文本，先按 `. ! ?` 之后的空白切句，再逐句分词。
- 词表固定：由训练集构建，含 `</s>` 与 `<unk>`，不含 `<s>`（`P(<s>)` 不计）；验证集中的未登录词统一映射为 `<unk>`。
- 语料中的低频词已被预先替换为字面量 `UNK`，训练时一并并入 `<unk>`，与验证集 OOV 的处理保持一致。
- 困惑度在对数空间计算：`PPL = exp(-1/N * sum(log P(w_i | w_{i-1})))`，其中 `N` 不含 `<s>`、含 `</s>`。未平滑模型遇到零概率二元组时返回 `inf` 并统计其个数，不会崩溃。
- add-α 平滑：`P(w | h) = (C(h, w) + α) / (C(h) + α|V|)`。计数与 α 解耦，七组 α 只需统计一次计数。
- `lm/tokenize.py` 与标准库 `tokenize` 同名，`run_lm.py` 会在导入 matplotlib / nltk 之前重新注册标准库版本，避免模块遮蔽导致的报错。

## 主要结果

采用 `basicTokenize` + bigram（n = 2）的未平滑模型：

| 指标         | 训练集 | 验证集 |
| ------------ | ------ | ------ |
| 困惑度       | 64.94  | `inf`  |
| 零概率二元组 | 0      | 51209  |

验证集中有 10.34% 的词被映射为 `<unk>`。未平滑模型在验证集上出现零概率二元组，`log 0 = -inf`，因此困惑度为无穷大。

add-α 平滑后：

| α          | 1e-5    | 1e-4    | 1e-3   | 1e-2   | 1e-1    | 1       | 10      |
| ---------- | ------- | ------- | ------ | ------ | ------- | ------- | ------- |
| 训练集 PPL | 65.44   | 69.32   | 91.36  | 180.99 | 542.01  | 2065.98 | 6531.42 |
| 验证集 PPL | 2557.06 | 1347.50 | 879.80 | 839.03 | 1215.84 | 2573.92 | 6384.47 |

验证集困惑度在 α = 1e-2 附近最低（839.03）。

分词对比：`basicTokenize` 共 643336 个词、词表 22976；`nltkTokenize` 共 702771 个词、词表 15944。前者把标点粘在词尾，使词表偏大；后者将标点单独成词。

Zipf 图（`lm/figures/zipf.png`）显示词频随排名迅速衰减，双对数坐标下近似为一条直线，符合 Zipf 定律。
