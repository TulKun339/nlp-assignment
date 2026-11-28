"""二元（bigram）语言模型，支持 add-α（Laplace）平滑。

概率估计：
    P(w | h) = (C(h, w) + α) / (C(h) + α|V|)      (α > 0)
    P(w | h) =  C(h, w) / C(h)                    (α = 0，未平滑)

计数与平滑参数相互独立：fit() 只统计计数，之后修改 alpha 即可在同一套计数上
得到不同平滑强度的模型，无需重新统计。
"""

import math
from collections import Counter, defaultdict

START = "<s>"
END = "</s>"
UNK = "<unk>"

# 语料中低频词已被预先替换为字面量 "UNK"，训练时统一并入 <unk>。
_RAW_UNK = "UNK"

_NEG_INF = float("-inf")


class BigramLM:
    """基于计数的二元语言模型。"""

    def __init__(self, alpha=0.0):
        self.alpha = float(alpha)
        self.vocab = set()  # 训练集词表，含 </s> 与 <unk>，不含 <s>
        self.bigramCounts = {}  # 上下文 -> {当前词: 次数}
        self.contextCounts = Counter()  # 上下文 -> 总次数 C(h)
        self.nTokens = 0  # 训练集中被预测的词数（不含 <s>，含 </s>）
        self.nSentences = 0

    @property
    def vocabSize(self):
        """|V|，add-α 分母中要用到。"""
        return len(self.vocab)

    def fit(self, sentences):
        """在已分词的句子列表上统计计数。

        参数:
            sentences: list[list[str]]，每个元素是一句分好词的句子。

        返回:
            self，便于链式调用。
        """
        vocab = {UNK, END}
        bigrams = defaultdict(Counter)
        contexts = Counter()
        n_tokens = 0

        for sentence in sentences:
            # 句首补 <s>、句尾补 </s>；语料中的 "UNK" 并入 <unk>
            seq = [START] + [UNK if w == _RAW_UNK else w for w in sentence] + [END]
            for word in seq[1:]:
                vocab.add(word)
            for context, word in zip(seq, seq[1:]):
                bigrams[context][word] += 1
                contexts[context] += 1
            n_tokens += len(seq) - 1

        self.vocab = vocab
        self.bigramCounts = {context: dict(counter) for context, counter in bigrams.items()}
        self.contextCounts = contexts
        self.nTokens = n_tokens
        self.nSentences = len(sentences)
        return self

    def normalize(self, tokens):
        """把未登录词（含语料中的 "UNK"）映射为 <unk>。"""
        return [word if word in self.vocab else UNK for word in tokens]

    def logProb(self, context, word):
        """返回 log P(word | context)。

        未平滑且该二元组计数为 0 时返回 -inf，由调用方统计，不会抛异常。
        """
        total = self.contextCounts.get(context, 0)
        count = self.bigramCounts.get(context, {}).get(word, 0)

        if self.alpha > 0.0:
            return math.log((count + self.alpha) / (total + self.alpha * self.vocabSize))
        if count == 0:
            return _NEG_INF
        return math.log(count / total)

    def perplexity(self, sentences):
        """在对数空间计算语句集合的困惑度。

        PPL = exp(-1/N * Σ log P(w_i | w_{i-1}))，N 为被预测的词数
        （不含 <s>，含 </s>）。

        返回:
            dict，包含:
                ppl          困惑度（存在零概率二元组时为 inf）
                logProb      总对数概率（存在零概率二元组时为 -inf）
                nTokens      被预测的词数 N
                nZeroBigrams 零概率二元组个数
                nOOV         被映射为 <unk> 的词数（含语料中的 "UNK" 标记）
        """
        total_logp = 0.0
        n_tokens = 0
        n_zero = 0
        n_oov = 0

        for sentence in sentences:
            n_oov += sum(1 for word in sentence if word not in self.vocab)
            seq = [START] + self.normalize(sentence) + [END]
            n_tokens += len(seq) - 1
            for context, word in zip(seq, seq[1:]):
                logp = self.logProb(context, word)
                if logp == _NEG_INF:
                    n_zero += 1
                else:
                    total_logp += logp

        if n_zero > 0:
            log_prob = _NEG_INF
            ppl = math.inf
        else:
            log_prob = total_logp
            ppl = math.exp(-total_logp / n_tokens)

        return {
            "ppl": ppl,
            "logProb": log_prob,
            "nTokens": n_tokens,
            "nZeroBigrams": n_zero,
            "nOOV": n_oov,
        }


def trainBigram(sentences, alpha=0.0):
    """训练并返回一个二元语言模型。"""
    return BigramLM(alpha).fit(sentences)
