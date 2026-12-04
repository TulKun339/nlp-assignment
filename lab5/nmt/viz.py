"""注意力热力图（替代原版 notebook 中的 altair 图表）。

python -m nmt.viz --ckpt runs/base/checkpoint_best.pt --text "巴黎-随着经济危机不断加深和蔓延。" \
    --out runs/base/attn --layer -1

加 --avg-heads 时对多头取平均，每种注意力只画一张图（enc_self_avg.png / dec_self_avg.png / dec_cross_avg.png）；
不加则每个头一张子图（enc_self.png / dec_self.png / dec_cross.png）。

先用 beam search 翻译输入句，再把译文 teacher forcing 地送回模型一次，记录指定层的
编码器自注意力、解码器自注意力和解码器交叉注意力（所有头），各输出一张图：
enc_self.png / dec_self.png / dec_cross.png。在 CPU 上运行，不占用 GPU。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 无图形界面的服务器上也能保存图片
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from .batch import Batch  # noqa: E402
from .data import collate_src_only  # noqa: E402
from .tokenizer import encode, load_tokenizers  # noqa: E402
from .text import normalize  # noqa: E402
from .translate import load_model, translate_ids  # noqa: E402

# 中文字体：按顺序使用已安装的第一个；都没有时退回 DejaVu Sans（汉字会显示为方框）
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Source Han Sans SC", "WenQuanYi Micro Hei",
                                   "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def plot_heads(attn, row_labels, col_labels, title, path):
    """每个头画一个子图（每行 4 个）。attn: (h, T, S)；行 = query 位置（生成的 token），列 = key 位置。"""
    h = attn.size(0)
    cols = min(4, h)
    rows = (h + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows), squeeze=False)
    for k in range(rows * cols):
        ax = axes[k // cols][k % cols]
        if k >= h:
            ax.axis("off")
            continue
        ax.imshow(attn[k].float().cpu().numpy(), cmap="viridis", aspect="auto", vmin=0, vmax=1)
        ax.set_title(f"head {k}", fontsize=9)
        ax.set_xticks(range(len(col_labels)), col_labels, rotation=90, fontsize=6)
        ax.set_yticks(range(len(row_labels)), row_labels, fontsize=6)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_avg(attn, row_labels, col_labels, title, path):
    """头平均后的注意力热力图。attn: (T, S)；行 = query 位置，列 = key 位置。"""
    fig, ax = plt.subplots(figsize=(max(6.0, 0.24 * len(col_labels) + 3), max(4.0, 0.3 * len(row_labels) + 2)))
    a = attn.float().cpu().numpy()
    im = ax.imshow(a, cmap="viridis", aspect="auto", vmin=0.0, vmax=float(a.max()))
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("key")
    ax.set_ylabel("query")
    ax.set_xticks(range(len(col_labels)), col_labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(row_labels)), row_labels, fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--text", required=True, help="要翻译并可视化的一个中文句子")
    ap.add_argument("--out", default="attn", help="输出图片的目录")
    ap.add_argument("--layer", type=int, default=-1, help="可视化第几层（0 起；-1 为最后一层）")
    ap.add_argument("--avg-heads", action="store_true",
                    help="对注意力头取平均，每种注意力只画一张图（*_avg.png）")
    ap.add_argument("--tok-dir", help="分词器目录，默认为 checkpoint 配置中的 <bin_dir>/tokenizers")
    args = ap.parse_args()

    device = torch.device("cpu")
    model, cfg, meta = load_model(args.ckpt, device)
    src_tok, tgt_tok = load_tokenizers(args.tok_dir or Path(cfg["data"]["bin_dir"]) / "tokenizers")
    max_len = meta.get("max_len", 256)
    # 与训练数据相同的规范化（如全角标点转半角）；按 translate_ids 的方式截断，保证可视化的就是翻译的那个源句
    src_ids = [encode(src_tok, [normalize(args.text)])[0][: max_len - 1]]
    hyp = translate_ids(model, src_ids, meta, device, beam=5)[0]
    print("hyp:", tgt_tok.decode(hyp))

    # 打开注意力保存，把译文 teacher forcing 地送回模型一次
    src = collate_src_only(src_ids, meta["src_pad"], meta["src_eos"])
    tgt = torch.tensor([[meta["tgt_bos"]] + hyp[: max_len - 1] + [meta["tgt_eos"]]])  # 解码器输入不超过 max_len 个位置
    b = Batch(src, tgt, meta["src_pad"], meta["tgt_pad"])
    model.store_attention(True)
    with torch.no_grad():
        model(b.src, b.tgt, b.src_mask, b.tgt_mask)
    # 坐标轴标签：源端用 WordPiece 子词；目标端把 byte-level token 转回可读字符串。
    # 解码器第 i 个位置的输入是 tgt_in[i]（<bos> y_1 ... y_T），它的 query 用来生成 tgt_out[i]（y_1 ... y_T <eos>），
    # 所以 cross-attention / 解码器自注意力的“行”标为生成的 token，解码器自注意力的“列”（key）标为输入 token。
    src_lab = src_tok.convert_ids_to_tokens(src[0].tolist())

    def readable(ids):
        return [tgt_tok.convert_tokens_to_string([t]) or t for t in tgt_tok.convert_ids_to_tokens(ids)]

    tgt_in = readable(b.tgt[0].tolist())
    tgt_out = readable(b.tgt_y[0].tolist())
    tgt_out[-1] = "<eos>"  # gpt2 的 <eos> 与 <bos> 是同一个 token，单独标出来
    tgt_in[0] = "<bos>"

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    L = args.layer
    enc, dec = model.encoder.layers[L], model.decoder.layers[L]
    # .attn 形状为 (B=1, h, T, S)，取第 0 个样本
    if args.avg_heads:
        # 头平均：注意力权重按列（key）归一化，直接对 h 维求平均仍是合法的概率分布
        plot_avg(enc.self_attn.attn[0].mean(0), src_lab, src_lab,
                 f"encoder self-attn (head avg), layer {L}", out / "enc_self_avg.png")
        plot_avg(dec.self_attn.attn[0].mean(0), tgt_out, tgt_in,
                 f"decoder self-attn (head avg), layer {L}", out / "dec_self_avg.png")
        plot_avg(dec.src_attn.attn[0].mean(0), tgt_out, src_lab,
                 f"decoder cross-attn (head avg), layer {L}", out / "dec_cross_avg.png")
    else:
        plot_heads(enc.self_attn.attn[0], src_lab, src_lab, f"encoder self-attn, layer {L}", out / "enc_self.png")
        plot_heads(dec.self_attn.attn[0], tgt_out, tgt_in, f"decoder self-attn, layer {L}", out / "dec_self.png")
        plot_heads(dec.src_attn.attn[0], tgt_out, src_lab, f"decoder cross-attn, layer {L}", out / "dec_cross.png")
    print("figures ->", out)


if __name__ == "__main__":
    main()
