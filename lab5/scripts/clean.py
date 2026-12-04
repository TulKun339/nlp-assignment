"""对 WMT19 zh-en 做规范化、过滤、去重（可选随机采样子集）。

python scripts/clean.py --raw data/raw/wmt19/zh-en --out data/clean --workers 32
python scripts/clean.py --raw data/raw/wmt19/zh-en --out data/clean_3M --sample 3000000   # 300 万句对子集

输出：<out>/train.{zh,en}、<out>/valid.{zh,en}、<out>/stats.json（各过滤规则丢弃的句对数）
验证集（newstest2018）只做规范化，不做过滤，以保证评测结果可以和公开结果对比。

WMT19 的训练数据混合了多个来源（News Commentary、UN 平行语料、CWMT 等），噪声不少：
空行、原文未翻译、长度严重不匹配、HTML 残留、重复句对等。过滤规则见 keep()，阈值均可通过命令行调整。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能 import 项目根目录下的 nmt 包
from nmt.text import normalize  # noqa: E402  与翻译时的输入规范化保持一致

# 汉字（CJK 扩展 A、基本区、兼容区）
CJK = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
LATIN = re.compile(r"[A-Za-z]")

ARGS = None  # 由 worker 进程的 initializer 设置


def keep(zh: str, en: str, a) -> str | None:
    """保留时返回 None，否则返回丢弃原因（写入 stats.json 统计）。"""
    if not zh or not en:  # 任一端为空
        return "empty"
    if zh == en:  # 原文未翻译，直接复制
        return "identical"
    n_zh = len(zh.replace(" ", ""))  # 中文按字符计
    n_en = len(en.split())  # 英文按空格分词计
    if n_zh > a.max_zh_chars or n_en > a.max_en_words:
        return "too_long"
    n_cjk = len(CJK.findall(zh))  # 中文端汉字比例过低：多半是代码、表格、纯英文
    if n_cjk == 0 or n_cjk / n_zh < a.min_cjk_ratio:
        return "zh_not_chinese"
    if not LATIN.search(en) or CJK.search(en):  # 英文端没有拉丁字母或混入汉字
        return "en_not_english"
    # 长度比异常：多半是错位或只翻译了一部分（很短的句子不判断，比例不可靠）
    if n_en >= 3 and not (a.ratio_min <= n_zh / n_en <= a.ratio_max):
        return "length_ratio"
    return None


def _init(args):
    global ARGS
    ARGS = args


def process_batch(task):
    """处理一个 parquet row group，返回 (原始句对数, 保留的句对, 各丢弃原因的计数)。"""
    path, rg = task
    tbl = pq.ParquetFile(path).read_row_group(rg, columns=["translation"])
    col = tbl.column("translation").combine_chunks()
    zhs, ens = col.field("zh").to_pylist(), col.field("en").to_pylist()
    kept, reasons = [], {}
    for zh, en in zip(zhs, ens):
        zh, en = normalize(zh or ""), normalize(en or "")
        r = keep(zh, en, ARGS)
        if r is None:
            kept.append((zh, en))
        else:
            reasons[r] = reasons.get(r, 0) + 1
    return len(zhs), kept, reasons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/wmt19/zh-en")
    ap.add_argument("--out", default="data/clean")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-rows", type=int, default=0, help="读到 N 个原始句对后停止（调试用）")
    ap.add_argument("--sample", type=int, default=0, help="去重后随机保留 N 个句对；0 = 全部保留")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-zh-chars", type=int, default=250, help="中文最多字符数")
    ap.add_argument("--max-en-words", type=int, default=150, help="英文最多词数")
    ap.add_argument("--min-cjk-ratio", type=float, default=0.3, help="中文端汉字占比下限")
    ap.add_argument("--ratio-min", type=float, default=0.5, help="中文字符数 / 英文词数 的下限")
    ap.add_argument("--ratio-max", type=float, default=5.0, help="中文字符数 / 英文词数 的上限")
    args = ap.parse_args()
    raw, out = Path(args.raw), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---------------- 验证集：只做规范化
    for vp in sorted(raw.glob("validation-*.parquet")):
        col = pq.read_table(vp, columns=["translation"]).column("translation").combine_chunks()
        zhs = [normalize(x) for x in col.field("zh").to_pylist()]
        ens = [normalize(x) for x in col.field("en").to_pylist()]
        (out / "valid.zh").write_text("\n".join(zhs) + "\n", encoding="utf-8")
        (out / "valid.en").write_text("\n".join(ens) + "\n", encoding="utf-8")
        print(f"valid: {len(zhs)} pairs")

    # ---------------- 训练集：并行处理每个 row group，在主进程中去重
    files = sorted(raw.glob("train-*.parquet"))
    if not files:
        print("no train shards found; done")
        return
    tasks = [(str(f), rg) for f in files for rg in range(pq.ParquetFile(f).num_row_groups)]
    seen, pairs = set(), []
    stats = {"raw": 0, "dropped": {}, "duplicate": 0}
    with Pool(args.workers, initializer=_init, initargs=(args,)) as pool:
        for i, (n, kept, reasons) in enumerate(pool.imap(process_batch, tasks, chunksize=1)):
            stats["raw"] += n
            for k, v in reasons.items():
                stats["dropped"][k] = stats["dropped"].get(k, 0) + v
            for zh, en in kept:
                h = hash((zh, en))  # 去重集合只存 64 位哈希值而不是原文，节省内存（碰撞概率可忽略）
                if h in seen:
                    stats["duplicate"] += 1
                    continue
                seen.add(h)
                pairs.append((zh, en))
            if i % 20 == 0:
                print(f"  {i + 1}/{len(tasks)} row groups, raw {stats['raw']:,}, kept {len(pairs):,}", flush=True)
            if args.max_rows and stats["raw"] >= args.max_rows:
                pool.terminate()
                break
    stats["clean"] = len(pairs)
    if args.sample and args.sample < len(pairs):
        # 在全部数据上均匀采样，而不是取前若干个分片（分片按子语料排列，取前面的分片会有偏差）
        rng = np.random.default_rng(args.seed)
        idx = np.sort(rng.choice(len(pairs), size=args.sample, replace=False))
        pairs = [pairs[i] for i in idx]
    stats["written"] = len(pairs)

    with open(out / "train.zh", "w", encoding="utf-8") as fz, open(out / "train.en", "w", encoding="utf-8") as fe:
        for zh, en in pairs:
            fz.write(zh + "\n")
            fe.write(en + "\n")
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
