# 实验五：Transformer 机器翻译（中 → 英）

姓名：赵振为　　学号：202311581273

本仓库是实验五的完整实现与结果：Transformer 中译英系统的训练、解码、可视化与错误分析，包括基线训练、对比实验、解码策略、注意力可视化、编程扩展（采样解码）和实验报告。

## 环境

- GPU：NVIDIA GeForce RTX 4060 Laptop GPU（8 GB）
- Python 3.11.18（conda 环境 `nlp2026`）
- PyTorch 2.5.1（CUDA 12.1，bf16 训练）、transformers 4.57.6、tokenizers 0.22.2、sacrebleu 2.6.0、swanlab 0.10.6、matplotlib 3.11.2
- 训练与评测均在本地完成（未使用课程服务器；无多卡）

## 数据

- 训练 / 验证：`data/bin/wmt19-300k`（WMT19 中英 30 万句对；train 299,999 句，valid 3,981 句）
- 测试：`data/raw/test/newstest2019.zh` / `newstest2019.en`（各 2,000 句）

## 目录结构

```
configs/     配置文件（lab5.yaml 为基线）
nmt/         模型、训练、解码、评测、可视化（含题五的采样解码）
scripts/     预处理、checkpoint 平均、画曲线、错误抽样、提交自检
tests/       单元测试（pytest）
results/     训练日志、生效配置、译文、scores.tsv、错误抽样
figures/     训练曲线、对比曲线、注意力热力图
report/      报告 LaTeX 源码与 PDF
ckpt/        教师提供的预训练 checkpoint（题三使用）
runs/        训练输出（checkpoint、config.json；不入库）
```

## 复现

训练（15000 次更新，约 10 个 epoch）：

```bash
python -m nmt.train --config configs/lab5.yaml
```

在 newstest2019 上评测（beam 5，长度惩罚 1.0）：

```bash
python -m nmt.translate --ckpt runs/lab5/checkpoint_best.pt \
  --input data/raw/test/newstest2019.zh --ref data/raw/test/newstest2019.en \
  --output results/hyp/lab5_beam5.hyp --beam 5 --len-penalty 1.0 \
  --tok-dir data/bin/wmt19-300k/tokenizers
```

对比实验只需加 `--set` 并换输出目录：

```bash
python -m nmt.train --config configs/lab5.yaml --set model.pre_norm=false train.out_dir=runs/lab5_postln
python -m nmt.train --config configs/lab5.yaml --set model.pos_encoding=learned train.out_dir=runs/lab5_learnedpos
```

注意力热力图（CPU 上运行）：

```bash
python -m nmt.viz --ckpt ckpt/base_best.pt --tok-dir data/bin/wmt19-300k/tokenizers \
  --text "黑猫坐在红色的地毯上。" --out figures/attn_cat --layer -1 --avg-heads
```

画曲线 / 错误抽样：

```bash
python scripts/plot_curve.py --swanlab-run Zhaozhenwei99/lab05/iixgj1rs
python scripts/plot_curve.py --out figures/curve_ablation.png \
  --compare baseline=Zhaozhenwei99/lab05/iixgj1rs postln=Zhaozhenwei99/lab05/83ag1gj0 learnedpos=Zhaozhenwei99/lab05/5xnz6ct8
python scripts/sample_errors.py --n 30 --seed 1 \
  --hyp base=results/hyp/base_avg5_beam5.hyp --hyp lab5=results/hyp/lab5_beam5.hyp \
  --out results/error_samples.tsv
```

单元测试：

```bash
pytest tests -q
```

## 题一：训练基线

设置（`configs/lab5.yaml`，未修改）：3 层 Transformer，d_model=256、d_ff=1024、h=4，dropout 0.1，pre-norm，标签平滑 0.1，Adam + Noam 学习率（warmup 4000），15000 次更新，混合精度 bf16，23.9M 参数，显存峰值约 6.3 GB。

- 设备：RTX 4060 Laptop GPU（8 GB）
- 总耗时：约 4 小时 12 分（两次进程：0 → 9000 步 3:30:19，续训 9000 → 15000 步 0:41:30；第一段受 GPU 功耗限制降频影响，数值偏慢）

训练曲线见 `figures/curve_lab5.png`：

| 指标 | step 1000 | step 15000 |
| --- | --- | --- |
| train loss | 6.75 | 3.45 |
| valid ppl | 823.3 | 38.0 |
| valid greedy BLEU@500 | 0.29 | 11.53 |

newstest2019 结果（`results/scores.tsv`）：

| model | ckpt | beam | len_penalty | BLEU | chrF | BP | ratio | seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lab5 | runs/lab5/checkpoint_best.pt | 5 | 1.0 | 12.57 | 40.85 | 0.836 | 0.849 | 94.0 |

验证集与测试集指标不能直接比较：

1. 验证 BLEU 用 greedy 解码，测试集用 beam=5 + 长度惩罚 1.0，后者通常更高；
2. 验证 BLEU 只取前 500 句，样本少、波动大；
3. 两个集合领域不同（验证集来自 WMT19 训练数据分布，测试集是 newstest2019 新闻）；
4. 训练中每 1000 步按验证 BLEU 保存 `checkpoint_best.pt`，验证指标带有选点偏差。

## 题二：对比实验

在基线配置上各只改一个字段，其余（数据、最大 token 数、更新步数、warmup 等）完全不变：

| 实验 | 改动 | `--set` |
| --- | --- | --- |
| 基线 | — | — |
| post-norm | Pre-LN → Post-LN | `model.pre_norm=false` |
| learned-pos | 正弦位置编码 → 可学习 | `model.pos_encoding=learned` |

三个模型都在 newstest2019 上用 beam=5、长度惩罚 1.0 评测，显著性检验用 sacreBLEU 配对 bootstrap（1000 次重采样，基线为对照）。

| 模型 | 参数量 | 训练耗时 | 最低 valid ppl | best valid greedy BLEU@500 | 测试 BLEU | chrF | p 值 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| lab5（基线） | 23.9M | 约 4h12m | 37.96 | 11.53 | 12.57 | 40.85 | — |
| lab5_postln | 23.9M | 约 1h44m | 38.10 | 10.84 | 12.00 | 39.66 | 0.003 |
| lab5_learnedpos | 24.0M | 约 1h24m | 40.68 | 10.26 | 11.51 | 39.84 | 0.001 |

对比曲线见 `figures/curve_ablation.png`。

结论：

1. **Post-LN 略差**：验证 ppl 与基线基本相同（38.1 vs 38.0），测试 BLEU 低 0.57，配对 bootstrap 显示显著（p = 0.003）。3 层小模型 + 4000 步 warmup 下，pre-norm 的梯度更稳定；post-norm 的残差恒等路径被 LayerNorm 打断，深层优化更难。
2. **可学习位置编码更差**：valid ppl 高 2.6（40.7 vs 38.0），测试 BLEU 低 1.06（p = 0.001），且多 0.1M 参数。30 万句对、15000 步的规模下，可学习位置向量训练不充分，正弦编码的归纳偏置更划算。
3. 两项改动都没有提升，说明基线（pre-norm + 正弦编码）在小数据量下已是较优选择；差异虽只有 0.5–1.1 BLEU，但配对 bootstrap 均判定显著。
4. 基线耗时（4h12m）明显偏长，是训练期间 GPU 被功耗/温度限制拖慢所致；对比实验在正常状态下约 1.5 小时，表格中的耗时不作为效率比较依据。

## 题三：解码策略

用 `ckpt/base_avg5.pt`（6 层、512 维、3M 句对）在 newstest2019 上做解码消融：

| beam | 长度惩罚 α | BLEU | chrF | BP | 长度比 | 耗时 (s) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.0 | 22.30 | 53.04 | 0.881 | 0.888 | 21.2 |
| 5 | 1.0 | 23.71 | 54.20 | 0.903 | 0.907 | 135.2 |
| 10 | 1.0 | 23.68 | 54.04 | 0.896 | 0.901 | 258.0 |
| 5 | 0 | 22.84 | 52.99 | 0.859 | 0.868 | 81.0 |
| 5 | 0.6 | 23.13 | 53.34 | 0.871 | 0.878 | 97.3 |
| 5 | 2.0 | 15.74 | 53.39 | 1.000 | 1.572 | 194.9 |
| 5（frozen） | 2.0 | 24.05 | 54.81 | 0.931 | 0.933 | 88.0 |

不同模型（beam 5，α=1.0）：

| 模型 | 训练数据 | 参数量 | BLEU | chrF |
| --- | --- | --- | --- | --- |
| base_best | 3M 句对 | 约 60M | 23.13 | 53.76 |
| base_avg5 | 3M 句对 | 约 60M | 23.71 | 54.20 |
| small3M_avg5 | 3M 句对 | 23.9M | 18.16 | 48.70 |
| lab5（基线） | 300k 句对 | 23.9M | 12.57 | 40.85 |

结论：

1. beam 1 → 5 提升 1.41 BLEU；5 → 10 反而 -0.03 且耗时翻倍，beam=5 已接近饱和。
2. 长度惩罚 α 从 0 → 0.6 → 1.0 单调变好；α=0 时长度比 0.868、BP 0.859，短译文被 BP 二次惩罚。
3. α=2.0 时译文长度膨胀到 1.57 倍、BLEU 跌到 15.74。这是长度归一化把搜索引向“越长越好”的搜索错误，不是模型不会翻译；frozen 实现因已结束候选仍占 beam、解码提前终止，反而得到 24.05，不能据此认为 frozen 实现更强（实现差异与 α 的影响混在了一起）。
4. checkpoint 平均有效：base_best 23.13 → base_avg5 23.71（+0.58）；同架构下数据 3M vs 300k 带来 +5.59（18.16 vs 12.57），模型规模 6 层 vs 3 层带来 +5.55（23.71 vs 18.16），两者贡献相当。

## 题四：注意力可视化与错误分析

### `--avg-heads` 的实现

`nmt/viz.py` 中注意力张量形状为 `(B, h, T, S)`，`--avg-heads` 取第 0 个样本后对头维求平均：

```python
if args.avg_heads:
    plot_avg(enc.self_attn.attn[0].mean(0), src_lab, src_lab, ..., out / "enc_self_avg.png")
    plot_avg(dec.self_attn.attn[0].mean(0), tgt_out, tgt_in, ..., out / "dec_self_avg.png")
    plot_avg(dec.src_attn.attn[0].mean(0), tgt_out, src_lab, ..., out / "dec_cross_avg.png")
else:
    plot_heads(...)  # 每个头一张子图
```

每个 query 行在所有 key 上的权重和为 1，对头求平均后仍是合法分布，可以直接看作“总体对齐”；单头图能看个别头的专门职责，头平均图更平滑。

### 热力图

- `figures/attn_cat/dec_cross_avg.png`：例 1“黑猫坐在红色的地毯上。”最后一层交叉注意力（头平均）
- `figures/attn_future/dec_cross_avg.png`：例 2“她还没有对自己的未来做出重要的决定。”；同目录的 `dec_cross.png` 是单头版本
- `figures/attn_custom/dec_cross_avg.png`：自选第三句“人工智能正在改变翻译行业。”
- `figures/attn_cat_layer0/dec_cross_avg.png`：例 1 第一层，用于和最后一层对比

观察：词级对齐在头平均图上很明显（cat↔猫、sat↔坐、red↔红）；偏离对角线主要来自中英语序差异（“红色的地毯”→“red carpet”）和中文逐字切分（一个英文词对应多个汉字列）。第一层更偏词面、局部，最后一层更抽象；单头图里个别头明显盯住某个位置，头平均后信息被平滑。

### 错误分析

用 `scripts/sample_errors.py --n 30 --seed 1` 从 newstest2019 抽 30 句（随机种子 1，样本见 `results/error_samples.tsv`），对 `base_avg5` 与 `lab5` 逐句人工标注：

| 错误类型 | base（30 句） | lab5（30 句） | 典型例子 |
| --- | --- | --- | --- |
| 漏译 | 1 | 4 | lab5：“我们对祖国……”→ our（漏掉“祖国”） |
| 重复 / 过译 | 2 | 5 | base：“(Agencies)” 重复 18 次；lab5：“spring spring spring” |
| 错译 | 6 | 25 | 英烈→Eritrea（base）；出入口→exports（lab5） |
| 专有名词 | 6 | 9 | 乌镇→Ulu（base）；三峡→Yangtze River Delta（lab5） |
| 数字与单位 | 0 | 6 | 2.6 billion→$26 billion per day（lab5） |
| 语序 / 语法 | 2 | 7 | “shallow buried in drip irrigation zone”（base） |

结论：

1. 大模型在句子结构、语义完整性和长句稳定性上明显更好：30 句里 base 有 12 句存在错误，lab5 约 25 句。
2. 两者共同的弱点是专有名词和数字单位（人名、地名、机构、金额），base 也会把“英烈”译成 Eritrea、把“农发行”译成 IFAD。
3. lab5 的错误以漏译、错译和重复为主，长句上尤其明显，说明 30 万句对 + 小模型容量不足，难以像 3M 数据的大模型那样保持稳定对齐。
4. 同一句里可能同时有多个错误类型，表中按“出现该类错误”计数，故各类之和大于出错的句数。

## 题五：编程扩展 B（采样解码）

实现：

- `nmt/decode.py` 新增 `sample_decode()`：每步 `log_probs / temperature` → top-k 过滤 → nucleus(top-p) 过滤 → 重新归一化 → `torch.multinomial` 采样；继续屏蔽 `<pad>`/`<bos>`，生成 `<eos>` 后填 pad，批量提前停止。
- `nmt/translate.py` 新增 `--top-k`、`--top-p`、`--temperature`、`--seed`；任一采样参数启用时强制 `--beam 1`，`--temperature 0` 等价于 greedy；`--seed` 固定随机数生成器，保证结果可复现。
- 验证：开发阶段用单元测试检查 top-k/top-p 的支撑集（top-p 保留“累积概率刚跨过阈值”的最小集合）与归一化；相同 `--seed` 两次运行，译文与 BLEU 完全一致。
- 采样不使用长度惩罚；`results/scores.tsv` 中采样行的 `len_penalty` 列统一填 1.0。

用 `ckpt/base_avg5.pt` 在 newstest2019 上对比（beam 1，`--seed 1`）：

| 解码设置 | BLEU | chrF | BP | 长度比 | 耗时 (s) |
| --- | --- | --- | --- | --- | --- |
| greedy | 22.30 | 53.04 | 0.881 | 0.888 | 21.2 |
| top-k 10 | 13.25 | 45.20 | 0.859 | 0.868 | 23.8 |
| top-k 50 | 11.92 | 43.10 | 0.861 | 0.870 | 23.4 |
| top-p 0.9 | 10.82 | 40.41 | 0.844 | 0.855 | 28.3 |
| top-p 0.9 + 温度 0.7 | 16.76 | 48.22 | 0.871 | 0.879 | 26.5 |

结论：

1. 采样以 BLEU 换多样性：温度 1.0 时 BLEU 从 greedy 的 22.30 掉到 10–13。模型输出分布很尖，一步采样到低概率 token 后错误会沿前缀累积。
2. 降温有效：温度 0.7 把 BLEU 拉回 16.76，但仍低于 greedy——只要保留随机性，就必然会偏离每步的 argmax。
3. top-k 比 top-p 稳：top-p=0.9 在长尾分布上保留更多候选，随机性更大、BLEU 更低（10.82 vs top-k 50 的 11.92）；top-k 的候选数固定，更好控制。
4. 采样适合需要多样性的场景（生成多个候选、数据增强、交互式改写）；追求翻译指标最优仍然用 beam search。

## SwanLab

- 项目：https://swanlab.cn/@Zhaozhenwei99/lab05
- 基线：https://swanlab.cn/@Zhaozhenwei99/lab05/runs/iixgj1rs （`202311581273-lab5`）
- post-norm：https://swanlab.cn/@Zhaozhenwei99/lab05/runs/83ag1gj0 （`202311581273-lab5_postln`）
- learned-pos：https://swanlab.cn/@Zhaozhenwei99/lab05/runs/5xnz6ct8 （`202311581273-lab5_learnedpos`）

## 说明

- `results/logs/train_lab5.log` 在第一次训练时被 `Tee-Object` 覆盖过一次，缺少 step 2000–9000 的 stdout；该区间指标以 SwanLab 运行 `iixgj1rs` 为准，`figures/curve_lab5.png` 由 SwanLab 的完整数据绘制。
- 基线训练耗时受 GPU 降频影响，不作为架构效率的比较依据。
