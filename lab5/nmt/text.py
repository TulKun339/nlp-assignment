"""文本规范化。训练数据（scripts/clean.py）与翻译时的输入（nmt/translate.py、nmt/viz.py）必须用同一个函数处理。

例如 NFKC 会把中文的全角标点"，（）：！？；"转成半角：训练数据经过了这一步，其中从未出现全角标点，
对应的词向量从未被训练过；翻译时如果不做同样的处理，测试集中几乎每句都有这些标点，BLEU 会明显下降。
"""

from __future__ import annotations

import re
import unicodedata

# 简短的 HTML 标签和常见实体
HTML = re.compile(r"<[^>]{1,40}>|&(?:amp|lt|gt|quot|nbsp|#\d+);")
# 控制字符、零宽字符（U+200B–U+200F）和 BOM（U+FEFF）
CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f​-‏﻿]")
WS = re.compile(r"\s+")


def normalize(s: str) -> str:
    """NFKC 规范化 → 删除控制字符 → HTML 标签替换为空格 → 合并连续空白。"""
    s = unicodedata.normalize("NFKC", s)  # 全角转半角、兼容字符转标准形式（如 "ＡＢＣ１２３" -> "ABC123"）
    s = CTRL.sub("", s)
    s = HTML.sub(" ", s)
    return WS.sub(" ", s).strip()
