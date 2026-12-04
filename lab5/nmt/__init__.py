"""实验五：基于 The Annotated Transformer 的 WMT19 中→英神经机器翻译。

模块一览（详见 README.md）：
  model.py / batch.py / losses.py   annotated-transformer 核心（模型、Batch 与 mask、损失与学习率）
  tokenizer.py                      预训练分词器（bert-base-chinese / gpt2）
  data.py                           mmap 数据集、按 token 分桶的 sampler、collate
  train.py                          训练循环（梯度累积、混合精度、DDP）
  decode.py / translate.py          greedy / beam search 解码与文件翻译
  evaluate.py / viz.py              sacreBLEU 评测、注意力可视化
"""
