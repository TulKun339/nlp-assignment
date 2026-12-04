"""抽样对比多个模型的译文，辅助题四的错误分析。

python scripts/sample_errors.py --n 30 --seed 1 \
    --hyp base=results/hyp/base_avg5_beam5.hyp \
    --hyp lab5=results/hyp/lab5_beam5.hyp \
    --out results/error_samples.tsv

输入默认是 newstest2019 的源文与参考译文；按固定随机种子抽取 n 句，输出 TSV（idx、src、ref、各模型译文），
方便逐条标注错误类型（漏译 / 重复 / 错译 / 专有名词 / 数字 / 语序）。
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path


def read_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/raw/test/newstest2019.zh")
    ap.add_argument("--ref", default="data/raw/test/newstest2019.en")
    ap.add_argument("--hyp", nargs="+", action="append", required=True, metavar="名称=译文路径",
                    help="可给多个（也可分多次写 --hyp），如 base=results/hyp/base_avg5_beam5.hyp")
    ap.add_argument("--n", type=int, default=30, help="抽样句数")
    ap.add_argument("--seed", type=int, default=1, help="随机种子（写进报告的表格标题）")
    ap.add_argument("--out", default="results/error_samples.tsv")
    args = ap.parse_args()

    src, ref = read_lines(Path(args.src)), read_lines(Path(args.ref))
    systems = []
    for item in [x for group in args.hyp for x in group]:
        if "=" not in item:
            raise SystemExit(f"--hyp 每项应为 名称=路径，收到 {item!r}")
        name, path = item.split("=", 1)
        hyps = read_lines(Path(path))
        if len(hyps) != len(src):
            raise SystemExit(f"{path} 有 {len(hyps)} 行，源文有 {len(src)} 行，行数不一致")
        systems.append((name, hyps))

    idx = sorted(random.Random(args.seed).sample(range(len(src)), min(args.n, len(src))))
    header = ["idx", "src", "ref"] + [name for name, _ in systems]
    rows = [[str(i), src[i], ref[i]] + [h[i] for _, h in systems] for i in idx]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # TSV 中的换行会破坏行结构，统一替换成空格
    out.write_text("\n".join("\t".join(c.replace("\n", " ") for c in r) for r in [header] + rows) + "\n",
                   encoding="utf-8")
    print(f"抽样 {len(idx)} 句（seed={args.seed}）-> {out}")
    for r in rows[:3]:
        print("-" * 60)
        for k, v in zip(header, r):
            print(f"{k}: {v}")


if __name__ == "__main__":
    main()
