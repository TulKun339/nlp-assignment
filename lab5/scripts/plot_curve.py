"""画训练曲线（作业一第 4 步）：train loss / valid ppl / valid greedy BLEU@500。

数据来源二选一：
  1) 本地训练日志（默认）
  2) SwanLab 上的实验（--swanlab-run 用户名/项目/run_id），数据更完整

日志中的两类行（由 nmt/train.py 打印）：
  ep 3 step 4200 | loss 6.012 ppl 240.5 | lr 4.20e-04 gnorm 0.51 | 13.2k tgt-tok/s | mem 6.3G
  [valid] step 4000 | loss 5.900 ppl 215.4 | greedy BLEU@500 4.21

用法（在 lab5 目录下）：
  python scripts/plot_curve.py
  python scripts/plot_curve.py --log results/logs/train_lab5.log --out figures/curve_lab5.png
  python scripts/plot_curve.py --swanlab-run Zhaozhenwei99/lab05/iixgj1rs

  # 题二：基线与两个对比模型的验证曲线画在一起（数据源可以是 SwanLab 运行或日志）
  python scripts/plot_curve.py --out figures/curve_ablation.png \
      --compare 基线=Zhaozhenwei99/lab05/iixgj1rs \
                对比1=results/logs/train_lab5_postln.log \
                对比2=results/logs/train_lab5_learnedpos.log

日志是 PowerShell 的 Tee-Object 写的，可能是 UTF-16（带 BOM）也可能是 UTF-8，这里自动识别；
续训后同一步数可能出现两次，按后出现的为准。日志不完整时（漏了几段）用 --swanlab-run 从云端取。
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # 无显示器环境（如后台运行）也能出图
import matplotlib.pyplot as plt


def read_log(path: Path) -> str:
    """按 BOM 判断编码读取日志，并去掉残留的 BOM 字符。"""
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = raw.decode("utf-16", errors="replace")
    elif raw[:3] == b"\xef\xbb\xbf":
        text = raw[3:].decode("utf-8", errors="replace")
    else:
        text = raw.decode("utf-8", errors="replace")
    return text.replace("\ufeff", "")


def parse_log(text: str):
    """返回 (train_steps, train_loss, valid_steps, valid_loss, valid_ppl, valid_bleu)，均按步数排序。"""
    train = {}  # step -> (loss, ppl)
    valid = {}  # step -> (loss, ppl, bleu)
    for line in text.splitlines():
        m = re.match(r"ep \d+ step (\d+) \| loss ([\d.]+) ppl ([\d.]+)", line)
        if m:
            train[int(m.group(1))] = (float(m.group(2)), float(m.group(3)))
            continue
        m = re.search(r"\[valid\] step (\d+) \| loss ([\d.]+) ppl ([\d.]+) \| greedy BLEU@\d+ ([\d.]+)", line)
        if m:
            valid[int(m.group(1))] = (float(m.group(2)), float(m.group(3)), float(m.group(4)))
    ts = sorted(train)
    vs = sorted(valid)
    return (ts, [train[s][0] for s in ts],
            vs, [valid[s][0] for s in vs], [valid[s][1] for s in vs], [valid[s][2] for s in vs])


def fetch_swanlab(run_path: str):
    """从 SwanLab 取同样的四个指标（train/loss、valid/loss、valid/ppl、valid/bleu_greedy）。"""
    from swanlab import Api  # 只有用这个模式时才需要 SwanLab

    data = Api().run(run_path).metrics(
        ["train/loss", "valid/loss", "valid/ppl", "valid/bleu_greedy"], all=True, ignore_timestamp=True)
    series = {item["key"]: {p["step"]: p["value"] for p in item["metrics"]} for item in data["list"]}

    ts = sorted(series["train/loss"])
    vs = sorted(series["valid/ppl"])
    return (ts, [series["train/loss"][s] for s in ts],
            vs, [series["valid/loss"][s] for s in vs], [series["valid/ppl"][s] for s in vs],
            [series["valid/bleu_greedy"][s] for s in vs])


def load_source(src: str):
    """src 是 SwanLab 的 用户名/项目/run_id，或训练日志路径；返回 parse_log 同样的元组。"""
    if src.count("/") == 2 and not Path(src).exists():
        print(f"从 SwanLab 读取 {src}")
        return fetch_swanlab(src)
    path = Path(src)
    if not path.exists():
        raise SystemExit(f"找不到日志：{path}（也不是 SwanLab 路径 用户名/项目/run_id）")
    print(f"从日志读取 {path}")
    return parse_log(read_log(path))


def plot_compare(specs, out_path: Path, title: str):
    """对比模式：specs 为 [(名称, 数据源)]，画 valid ppl 与 valid BLEU 两个面板并标图例。"""
    models = [(name, load_source(src)) for name, src in specs]
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 6.5), sharex=True)
    xmax = 0
    for i, (name, (_ts, _tl, vs, _vl, vp, vb)) in enumerate(models):
        if not vs:
            raise SystemExit(f"{name} 没有验证数据")
        c = colors[i % len(colors)]
        axes[0].plot(vs, vp, marker="o", ms=4, color=c, label=name)
        axes[1].plot(vs, vb, marker="o", ms=4, color=c, label=name)
        xmax = max(xmax, vs[-1])
        j = min(range(len(vp)), key=lambda k: vp[k])
        k = max(range(len(vb)), key=lambda t: vb[t])
        print(f"{name}: 最低 valid ppl {vp[j]:.2f} @ {vs[j]}；最好 valid greedy BLEU@500 "
              f"{vb[k]:.2f} @ {vs[k]}")
    axes[0].set_ylabel("valid ppl")
    axes[0].set_yscale("log")
    axes[0].set_title(title)
    axes[1].set_ylabel("valid greedy BLEU@500")
    axes[1].set_xlabel("update step")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.set_xlim(0, xmax)
        ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"已保存 {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="results/logs/train_lab5.log", help="训练日志路径")
    ap.add_argument("--swanlab-run", help="改为从 SwanLab 取数，格式 用户名/项目/run_id")
    ap.add_argument("--compare", nargs="*", metavar="名称=数据源",
                    help="对比模式，如 基线=Zhaozhenwei99/lab05/iixgj1rs postLN=results/logs/train_lab5_postln.log")
    ap.add_argument("--out", default="figures/curve_lab5.png", help="输出图片路径")
    ap.add_argument("--title", default=None,
                    help="标题（对比模式默认 “lab5 ablation: baseline vs ...”）")
    args = ap.parse_args()

    if args.compare:
        specs = []
        for item in args.compare:
            if "=" not in item:
                raise SystemExit(f"--compare 每项应为 名称=数据源，收到 {item!r}")
            name, src = item.split("=", 1)
            specs.append((name, src))
        title = args.title or "lab5 ablation: " + " vs ".join(name for name, _ in specs)
        plot_compare(specs, Path(args.out), title)
        return

    ts, tl, vs, vl, vp, vb = load_source(args.swanlab_run or args.log)
    title = args.title or "lab5 baseline: 3 layers, d_model=256, wmt19-300k"

    if not ts or not vs:
        raise SystemExit("没有解析到训练或验证数据，确认日志来自 nmt.train，或改用 --swanlab-run")

    print(f"训练点 {len(ts)} 个（step {ts[0]}–{ts[-1]}），验证点 {len(vs)} 个（step {vs[0]}–{vs[-1]}）")
    gaps = [(a, b) for a, b in zip(ts, ts[1:]) if b - a > 100]
    if gaps:
        print("WARNING 日志缺少部分训练点，曲线会在这些区间断开：" + "，".join(f"{a}->{b}" for a, b in gaps))
    if len(vs) < ts[-1] // 1000:
        print(f"WARNING 验证点只有 {len(vs)} 个，应有 {ts[-1] // 1000} 个（每 1000 步一次），日志可能不完整")

    best_i = max(range(len(vs)), key=lambda i: vb[i])
    print(f"best valid: greedy BLEU@500 {vb[best_i]:.2f} @ step {vs[best_i]}，"
          f"valid loss {vl[best_i]:.3f}，ppl {vp[best_i]:.1f}")

    fig, axes = plt.subplots(3, 1, figsize=(7.5, 8.5), sharex=True)

    ax = axes[0]
    ax.plot(ts, tl, color="#1f77b4", lw=1.0)
    ax.set_ylabel("train loss")
    ax.set_title(title)

    ax = axes[1]
    ax.plot(vs, vp, marker="o", ms=4, color="#2ca02c")
    ax.set_ylabel("valid ppl")
    ax.set_yscale("log")

    ax = axes[2]
    ax.plot(vs, vb, marker="o", ms=4, color="#d62728")
    ax.annotate(f"best {vb[best_i]:.2f} @ {vs[best_i]}", (vs[best_i], vb[best_i]),
                textcoords="offset points", xytext=(-8, -16), ha="right", va="top", fontsize=8)
    ax.set_ylabel("valid greedy BLEU@500")
    ax.set_xlabel("update step")

    for ax in axes:
        ax.grid(alpha=0.3)
        ax.set_xlim(0, ts[-1])
    fig.tight_layout()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"已保存 {out_path}")


if __name__ == "__main__":
    main()
