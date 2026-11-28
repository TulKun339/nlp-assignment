"""分词与词频统计工具。

提供实验需要的两个分词函数（basicTokenize / nltkTokenize）、Top-k 词频统计，
以及按句末标点切句的辅助函数。
"""

import re
from collections import Counter

# 句末标点（. ! ?）之后的空白处视为句子边界。
# 这是简单的规则切分，不处理 Mr. / Jr. 之类的缩写。
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def basicTokenize(text):
    """仅按空白字符切分。"""
    return text.split()


def nltkTokenize(text):
    """使用 NLTK 的 word_tokenize 切分。

    preserve_line=True 表示不做句内再分句——调用前我们已经按句切好，
    这样也可以少依赖一份 punkt 数据。
    """
    from nltk.tokenize import word_tokenize

    return word_tokenize(text, preserve_line=True)


def topKWords(words, k=10):
    """统计词列表中出现频率最高的 k 个词。

    参数:
        words: 词列表。
        k: 返回的词数。

    返回:
        [(词, 频次), ...]，按频次降序。
    """
    return Counter(words).most_common(k)


def splitSentences(text):
    """把整段文本按句末标点切成句子列表。"""
    return [sent.strip() for sent in _SENTENCE_SPLIT.split(text.strip()) if sent.strip()]
