# 实验四：中文词向量（word2vec）

姓名：赵振为　学号：202311581273

## 环境

- 操作系统：Windows 11 家庭版
- 机器：AMD Ryzen 9 7945HX（16 物理核 / 32 逻辑核），内存 15.7 GB
- Python：conda 环境 `nlp2026`，Python 3.11.18
- Python 依赖：`numpy scipy matplotlib scikit-learn jieba opencc-python-reimplemented`
- 训练工具链：MSYS2 的 **MSYS 环境**（不是 Git Bash / MINGW64），
  `gcc 13.3.0`、`GNU Make 4.4.1`、`git`
  （缺少时在 MSYS 中执行 `pacman -S --needed git gcc make`）

```bash
conda activate nlp2026
pip install numpy scipy matplotlib scikit-learn jieba opencc-python-reimplemented
```

## 训练路线

路线 A：Google 官方 C 代码
<https://github.com/tmikolov/word2vec>，固定 commit
`20c129af10659f7c50e86e3be406df663beff438`（`20c129a`）。
`train.sh` 自动克隆到 `third_party/word2vec/`（已被 `.gitignore` 忽略）并编译。

## 目录

```text
lab4/
|-- README.md
|-- .gitignore
|-- data/                  # 原始 JSON、corpus.txt、eval/（不提交）
|-- output/                # 词向量 sg_w5.txt（不提交，约 756 MiB）
|-- word2vec/
|   |-- preprocess.py
|   |-- train.sh
|   |-- evaluate.py
|   |-- visualize.py
|   |-- results/           # 小体积结果文件（提交）
|   `-- figures/           # pca.png / tsne.png / neighbors.png（提交）
`-- report/
    |-- report.tex
    |-- refs.bib
    `-- report.pdf
```

## 预处理结果

全量中文维基语料：

| 项目 | 数值 |
|---|---:|
| 文章数 | 254,547 |
| 分词后 token 数 | 82,851,002 |
| unique token 数 | 1,805,406 |
| min_count=5 词表大小 | 415,020 |
| 预处理耗时 | 639.2 s（约 10 分 39 秒） |
| `data/corpus.txt` 大小 | 522,266,624 B（约 498 MiB） |

三个评测集的覆盖率（以 min_count=5 的词表为准）：

| 数据集 | 总词对 | 覆盖词对 | 词对覆盖率 | 词覆盖率 |
|---|---:|---:|---:|---:|
| wordsim-240 | 240 | 239 | 99.58% | 99.69% |
| wordsim-297 | 297 | 292 | 98.32% | 98.43% |
| COS960 | 960 | 801 | 83.44% | 89.45% |

详细统计与未登录词例子见 `word2vec/results/preprocess_stats.json` 和
`eval_coverage.tsv`。

## 训练配置与耗时

基线参数：

| 参数 | 值 |
|---|---|
| 模型 | skip-gram（`-cbow 0`） |
| 向量维度 | 200 |
| 窗口 | 5 |
| 负采样 | 5 |
| 下采样阈值 | 1e-4 |
| min_count | 5 |
| 迭代轮数 | 5 |
| 线程数 | 8 |

实际执行的命令（由 `train.sh` 展开）：

```bash
third_party/word2vec/word2vec \
  -train data/corpus.txt -output output/sg_w5.txt \
  -cbow 0 -size 200 -window 5 -negative 5 -hs 0 \
  -sample 1e-4 -min-count 5 -iter 5 -threads 8 -binary 0
```

| 项目 | 数值 |
|---|---:|
| 训练词表大小 | 415,021（含换行对应的 `</s>`） |
| 训练词数 | 81,034,276 |
| 训练耗时 | 624 s（约 10 分 24 秒） |
| 吞吐 | 约 87.0K words/thread/sec |
| 输出文件 | `output/sg_w5.txt`（792,224,392 B，约 756 MiB） |

训练日志：`word2vec/results/train_log_baseline.txt`；元信息：
`word2vec/results/train_meta_baseline.txt`。

## 评测结果

未登录词对会被跳过，表中同时给出词对覆盖率：

| 数据集 | 总词对 | 覆盖词对 | 词对覆盖率 | Spearman ρ |
|---|---:|---:|---:|---:|
| wordsim-240 | 240 | 239 | 99.58% | **0.5448** |
| wordsim-297 | 297 | 292 | 98.32% | **0.5932** |
| COS960 | 960 | 801 | 83.44% | **0.4491** |

结果文件：

- `word2vec/results/baseline_similarity.tsv`：三个数据集的覆盖率与 Spearman ρ
- `word2vec/results/baseline_neighbors.tsv`：12 个查询词的 Top-10 近邻
- `word2vec/results/baseline_cos960_errors.tsv`：COS960 中模型排序与人工排序差异最大的 5 个词对
- `word2vec/results/baseline_summary.json`：以上结果的汇总

近邻示例（余弦相似度）：

- 北京 → 上海 0.6798、沈阳 0.6381
- 计算机 → 电脑 0.7807、软件 0.7646
- 足球 → 篮球 0.7335、联赛 0.7198
- 苹果 → 水果 0.6277、草莓 0.5950

## 可视化结果

`python word2vec/visualize.py` 使用 6 个语义类别、133 个词生成：

- `word2vec/figures/pca.png`
- `word2vec/figures/tsne.png`
- `word2vec/figures/neighbors.png`（北京、苹果、计算机、足球、孔子、快乐及其 Top-10 近邻）

## 如何复现

1. 准备数据（不提交）：

   ```text
   data/wikipedia-cn-20230720-filtered.json
   data/eval/wordsim-240.txt
   data/eval/wordsim-297.txt
   data/eval/COS960.txt
   ```

   语料可从手册给出的镜像下载：

   ```bash
   curl.exe -L -o data/wikipedia-cn-20230720-filtered.json \
     https://hf-mirror.com/datasets/pleisto/wikipedia-cn-20230720-filtered/resolve/main/wikipedia-cn-20230720-filtered.json
   ```

2. 在 `nlp2026` 中预处理：

   ```powershell
   cd C:\_zhaozhenwei\code\nlp-assignment\lab4
   python word2vec\preprocess.py
   ```

3. 在 MSYS 环境中训练（先安装 git、gcc、make）：

   ```bash
   pacman -S --needed git gcc make
   cd /c/_zhaozhenwei/code/nlp-assignment/lab4
   bash word2vec/train.sh
   ```

4. 回到 `nlp2026` 评测和可视化：

   ```powershell
   python word2vec\evaluate.py --label baseline
   python word2vec\visualize.py
   ```

## 超参数对比（2(d)）

`train.sh` 的所有超参数都可以用环境变量覆盖，例如窗口大小：

```bash
WINDOW=2 RUN_NAME=w2 bash word2vec/train.sh
WINDOW=10 RUN_NAME=w10 bash word2vec/train.sh
python word2vec/evaluate.py --vectors output/sg_w2.txt --label w2
python word2vec/evaluate.py --vectors output/sg_w10.txt --label w10
```

其余可覆盖的变量：`SIZE`、`NEGATIVE`、`SAMPLE`、`MIN_COUNT`、`ITER`、
`THREADS`、`OUTPUT`、`RUN_NAME`。训练耗时记录在各 `train_meta_*.txt` 中。

## Windows 注意事项

- `jieba.enable_parallel()` 依赖 `fork`，Windows 上不可用；`preprocess.py`
  使用单进程分词。
- `train.sh` 需要 `git`、`gcc`、`make`。在 MSYS2 的 **MSYS** 终端中执行：

  ```bash
  pacman -S --needed git gcc make
  cd /c/_zhaozhenwei/code/nlp-assignment/lab4
  bash word2vec/train.sh
  ```

  不要用 PowerShell 或 Git Bash 直接运行。本机使用 MSYS 的
  GNU Make 4.4.1 和 gcc 13.3.0；若没有安装 git，会出现
  `train.sh: line 47: git: command not found`。
- `train.sh` 必须保持 LF 换行；在 MSYS 中执行时若出现 `bash\r` 错误，
  请把换行符改为 LF。
- 绘图字体在 `visualize.py` 中按 `Microsoft YaHei`、`SimHei`、
  `Noto Sans CJK SC` 的顺序自动选择。
- 词向量文件较大，`output/` 与 `*.bin/*.vec/*.npy/*.kv` 已在 `.gitignore` 中忽略。
