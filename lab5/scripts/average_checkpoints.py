"""对最近 N 个 checkpoint 的参数取平均（checkpoint averaging），通常能比单个 checkpoint 高零点几 BLEU。

python scripts/average_checkpoints.py --dir runs/base --last 5 --out runs/base/checkpoint_avg5.pt

只平均浮点参数；输出文件不含优化器状态，可直接用于 nmt.translate，但不能用来续训。
可用的 checkpoint 个数受 train.keep_last 限制。
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能 import 项目根目录下的 nmt 包
from nmt.utils import checkpoint_steps, load_checkpoint  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="训练输出目录，如 runs/base")
    ap.add_argument("--last", type=int, default=5, help="平均步数最大的 N 个 checkpoint_<step>.pt")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ckpts = [Path(args.dir) / f"checkpoint_{s}.pt" for s in checkpoint_steps(args.dir)]
    ckpts = ckpts[-args.last:]
    if not ckpts:
        raise SystemExit(f"{args.dir} 中没有 checkpoint_<step>.pt")
    if len(ckpts) < args.last:
        print(f"WARNING: 只找到 {len(ckpts)} 个 checkpoint（--last {args.last}），检查 train.keep_last")
    print("averaging:", [p.name for p in ckpts])
    avg, base = None, None
    for p in ckpts:
        ck = load_checkpoint(p)
        sd = ck["model"]
        if avg is None:
            base = ck  # 沿用第一个 checkpoint 的 config / meta / state
            # 用 float64 累加，减少舍入误差
            avg = {k: v.clone().double() if v.is_floating_point() else v.clone() for k, v in sd.items()}
        else:
            for k, v in sd.items():
                if v.is_floating_point():
                    avg[k] += v.double()
    for k, v in avg.items():
        if v.is_floating_point():
            avg[k] = (v / len(ckpts)).float()
    base.update(model=avg, optimizer=None, scheduler=None, scaler=None)
    torch.save(base, args.out)
    print("->", args.out)


if __name__ == "__main__":
    main()
