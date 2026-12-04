"""用预训练分词器对清洗后的文本分词，保存为扁平的 int32 数组（格式见 nmt/data.py）。

python scripts/binarize.py --clean data/clean_3M --out data/bin/wmt19-3M --workers 32
  [--src-tokenizer bert-base-chinese --tgt-tokenizer gpt2 --max-len 256]

输出：<out>/{train,valid}.{src,tgt}.{ids,off}.npy、<out>/valid.ref.en、<out>/tokenizers/、<out>/meta.json
加上特殊 token 后超过 --max-len 的训练句对会被丢弃；验证集不丢弃，只截断。
valid.ref.en 是未分词的英文原文，训练中计算 BLEU 时作为参考译文。
需要联网下载分词器（只在本地运行）；之后整个 <out> 目录可以离线使用。
"""

import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能 import 项目根目录下的 nmt 包
from nmt.tokenizer import encode, load_tokenizers, prepare_tokenizers  # noqa: E402

TOK = None  # 每个 worker 进程各自加载一份 (src_tok, tgt_tok)


def _init(tok_dir):
    global TOK
    # 已经用多进程并行了，关闭 HF tokenizers 内部的多线程，避免线程数过多
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    TOK = load_tokenizers(tok_dir)


def _encode_chunk(chunk):
    zhs, ens = chunk
    return encode(TOK[0], zhs), encode(TOK[1], ens)


def read_lines(p):
    with open(p, encoding="utf-8") as f:
        return [l.rstrip("\n") for l in f]


def chunks(zhs, ens, size):
    for i in range(0, len(zhs), size):
        yield zhs[i:i + size], ens[i:i + size]


def binarize_split(name, zhs, ens, out, tok_dir, workers, max_len, drop_long):
    """分词并写出一个划分；返回统计信息（句对数、丢弃数、token 总数、平均 / P99 长度）。"""
    src_ids, tgt_ids, src_lens, tgt_lens = [], [], [], []
    dropped = 0
    with Pool(workers, initializer=_init, initargs=(str(tok_dir),)) as pool:
        # imap 保持输入顺序，因此输出与原文逐行对齐
        for k, (S, T) in enumerate(pool.imap(_encode_chunk, chunks(zhs, ens, 5000))):
            for s, t in zip(S, T):
                # 源端 +1（<eos>），目标端 +2（<bos>、<eos>）；分词后为空的句对也丢弃
                if drop_long and (len(s) + 1 > max_len or len(t) + 2 > max_len or not s or not t):
                    dropped += 1
                    continue
                s, t = s[: max_len - 1], t[: max_len - 2]
                src_ids.append(np.asarray(s, dtype=np.int32))
                tgt_ids.append(np.asarray(t, dtype=np.int32))
                src_lens.append(len(s))
                tgt_lens.append(len(t))
            if k % 50 == 0:
                print(f"  {name}: {min((k + 1) * 5000, len(zhs)):,}/{len(zhs):,}", flush=True)
    for side, ids, lens in (("src", src_ids, src_lens), ("tgt", tgt_ids, tgt_lens)):
        # off[i] 为第 i 句在扁平数组中的起始位置，off[-1] 为总长度
        off = np.zeros(len(lens) + 1, dtype=np.int64)
        np.cumsum(lens, out=off[1:])
        flat = np.concatenate(ids) if ids else np.zeros(0, dtype=np.int32)
        np.save(out / f"{name}.{side}.ids.npy", flat)
        np.save(out / f"{name}.{side}.off.npy", off)
    s, t = np.array(src_lens), np.array(tgt_lens)
    st = {"pairs": len(s), "dropped": dropped, "src_tokens": int(s.sum()), "tgt_tokens": int(t.sum()),
          "src_len_mean": round(float(s.mean()), 1), "tgt_len_mean": round(float(t.mean()), 1),
          "src_len_p99": int(np.percentile(s, 99)), "tgt_len_p99": int(np.percentile(t, 99))}
    print(f"{name}: {st}")
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", default="data/clean", help="clean.py 的输出目录")
    ap.add_argument("--out", required=True)
    ap.add_argument("--src-tokenizer", default="bert-base-chinese")
    ap.add_argument("--tgt-tokenizer", default="gpt2")
    ap.add_argument("--max-len", type=int, default=256, help="含特殊 token 的最大句长")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    clean, out = Path(args.clean), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 分词器保存在数据目录中，保证训练 / 解码与分词时用的是完全相同的分词器
    tok_dir = out / "tokenizers"
    meta = prepare_tokenizers(args.src_tokenizer, args.tgt_tokenizer, tok_dir)
    meta["max_len"] = args.max_len
    print("tokenizers:", meta)

    splits = {}
    vz, ve = read_lines(clean / "valid.zh"), read_lines(clean / "valid.en")
    splits["valid"] = binarize_split("valid", vz, ve, out, tok_dir, min(args.workers, 4), args.max_len, False)
    (out / "valid.ref.en").write_text("\n".join(ve) + "\n", encoding="utf-8")
    tz, te = read_lines(clean / "train.zh"), read_lines(clean / "train.en")
    assert len(tz) == len(te)
    splits["train"] = binarize_split("train", tz, te, out, tok_dir, args.workers, args.max_len, True)
    meta["splits"] = splits
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print("meta ->", out / "meta.json")


if __name__ == "__main__":
    main()
