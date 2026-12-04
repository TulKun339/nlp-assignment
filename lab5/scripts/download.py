"""下载 WMT19 zh-en（HF parquet 格式）以及 newstest2019 中→英测试集（通过 sacrebleu）。

python scripts/download.py --out data/raw                                       # 全部（训练集约 3.6 GB）
python scripts/download.py --out data/raw --no-train                            # 只下载验证集和测试集（冒烟测试用）
python scripts/download.py --out data/raw --endpoint https://hf-mirror.com      # 通过镜像下载

HF `wmt/wmt19` zh-en：训练集 25,984,574 个句对，分成 13 个 parquet 分片；验证集为 newstest2018（3,981 句）。
分片是按子语料依次拼接的（分片 0 从 news-commentary 开始），因此取子集时应在所有分片上随机采样
（scripts/clean.py --sample），而不是只取前几个分片。
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

# 在本机网络上 hf-xet 会卡住（分片一直停在 0 字节），huggingface.co 的并行连接在约 7 MB 后会被断开；
# 关闭 xet、走 hf-mirror.com 的普通 HTTP 下载比较稳定（单连接约 4.5 MB/s）。
# HF_ENDPOINT 必须在 import huggingface_hub 之前设置，所以这里手动预先解析 --endpoint。
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
if "--endpoint" in sys.argv:
    os.environ["HF_ENDPOINT"] = sys.argv[sys.argv.index("--endpoint") + 1]

from huggingface_hub import snapshot_download  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--no-train", action="store_true", help="不下载训练集")
    ap.add_argument("--train-shards", type=int, nargs="*", help="只下载这些分片，如 0 1")
    ap.add_argument("--endpoint", help="HF 服务地址，如 https://hf-mirror.com")
    ap.add_argument("--workers", type=int, default=4, help="并行下载的连接数")
    args = ap.parse_args()
    out = Path(args.out)

    patterns = ["zh-en/validation-*.parquet"]
    if not args.no_train:
        if args.train_shards:
            patterns += [f"zh-en/train-{i:05d}-of-*.parquet" for i in args.train_shards]
        else:
            patterns += ["zh-en/train-*.parquet"]
    snapshot_download("wmt/wmt19", repo_type="dataset", allow_patterns=patterns,
                      local_dir=out / "wmt19", max_workers=args.workers)
    print("parquet ->", out / "wmt19" / "zh-en")

    # 测试集直接用 sacrebleu 自带的官方版本，保证与公开结果一致
    test_dir = out / "test"
    test_dir.mkdir(parents=True, exist_ok=True)
    for side, fname in (("src", "newstest2019.zh"), ("ref", "newstest2019.en")):
        res = subprocess.run([sys.executable, "-m", "sacrebleu", "-t", "wmt19", "-l", "zh-en", "--echo", side],
                             check=True, capture_output=True, text=True)
        (test_dir / fname).write_text(res.stdout, encoding="utf-8")
    n = len((test_dir / "newstest2019.zh").read_text(encoding="utf-8").splitlines())
    print(f"test  -> {test_dir} ({n} sentences)")


if __name__ == "__main__":
    main()
