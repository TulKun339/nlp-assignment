"""使用 HuggingFace hub 上的预训练分词器（只借用分词器，不使用模型权重）。

默认配置：
  zh（源端）：bert-base-chinese —— WordPiece；汉字逐字切分，英文按 WordPiece 切分；21128 个 id
  en（目标端）：gpt2 —— byte-level BPE，可以无损还原原文（便于直接用 sacreBLEU 评测）；50257 个 id（另加 <pad>）

`prepare_tokenizers` 下载分词器、补齐缺失的特殊 token，并保存到二进制数据目录中。
之后训练和解码都从这个目录加载，完全离线且可复现（cs66 无法访问 huggingface.co）。
"""

from __future__ import annotations

import json
from pathlib import Path

from transformers import AutoTokenizer


def _load(name_or_path, **kw):
    tok = AutoTokenizer.from_pretrained(name_or_path, **kw)
    tok.model_max_length = 10**9  # 关闭 "sequence longer than 512" 警告；长度由 binarize.py 的 --max-len 控制
    return tok


def _ensure_specials(tok, side):
    """确保分词器有 pad / eos（目标端还需要 bos）；缺少的就新增。

    bert-base-chinese 已有 [PAD]、[SEP]（当 eos 用）、[CLS]；gpt2 只有 <|endoftext|>（bos 和 eos 都是它），
    没有 pad，因此会新增一个 <pad>，目标端词表变成 50258。
    """
    add = {}
    if tok.pad_token is None:
        add["pad_token"] = "<pad>"
    if tok.eos_token is None and tok.sep_token is None:
        add["eos_token"] = "</s>"
    if side == "tgt" and tok.bos_token is None and tok.cls_token is None:
        add["bos_token"] = "<s>"
    if add:
        tok.add_special_tokens(add)
    return tok


def special_ids(src_tok, tgt_tok) -> dict:
    """汇总词表大小和特殊 token id，写入 meta.json，训练和解码都依赖它。"""
    def eos(t):
        return t.eos_token_id if t.eos_token_id is not None else t.sep_token_id

    def bos(t):
        return t.bos_token_id if t.bos_token_id is not None else t.cls_token_id

    return {
        "src_vocab_size": len(src_tok),
        "tgt_vocab_size": len(tgt_tok),
        "src_pad": src_tok.pad_token_id,
        "src_eos": eos(src_tok),
        "tgt_pad": tgt_tok.pad_token_id,
        "tgt_bos": bos(tgt_tok),
        "tgt_eos": eos(tgt_tok),
    }


def prepare_tokenizers(src_name: str, tgt_name: str, out_dir: str | Path, src_lowercase=True) -> dict:
    """下载并保存源端 / 目标端分词器到 out_dir/{src,tgt}，返回 meta 字典。"""
    out_dir = Path(out_dir)
    src_tok = _load(src_name)
    if src_lowercase and type(src_tok).__name__.startswith("Bert"):
        # bert-base-chinese 的词表是小写的，但 hub 上的配置以 lowercase=False 加载，
        # 这会让所有含大写字母的英文词（"iPhone"、"GDP"）都变成 [UNK]，所以强制小写。
        src_tok = _load(src_name, do_lower_case=True)
    src_tok = _ensure_specials(src_tok, "src")
    tgt_tok = _ensure_specials(_load(tgt_name), "tgt")
    src_tok.save_pretrained(out_dir / "src")
    tgt_tok.save_pretrained(out_dir / "tgt")
    meta = special_ids(src_tok, tgt_tok)
    meta.update(src_tokenizer=src_name, tgt_tokenizer=tgt_name)
    return meta


def load_tokenizers(tok_dir: str | Path):
    """从 <bin_dir>/tokenizers 加载本地保存的分词器，返回 (src_tok, tgt_tok)。"""
    tok_dir = Path(tok_dir)
    return _load(tok_dir / "src"), _load(tok_dir / "tgt")


def encode(tok, texts: list[str]) -> list[list[int]]:
    """批量编码，返回不含特殊 token 的原始 id（eos / bos 在 data.Collator 中添加）。"""
    return tok(texts, add_special_tokens=False, return_attention_mask=False,
               return_token_type_ids=False)["input_ids"]


def decode(tok, ids_batch) -> list[str]:
    """批量解码为文本，跳过特殊 token；不做额外的空格清理，以保证 gpt2 的无损还原。"""
    return tok.batch_decode(ids_batch, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def load_meta(bin_dir: str | Path) -> dict:
    """读取 <bin_dir>/meta.json。"""
    return json.loads((Path(bin_dir) / "meta.json").read_text())
