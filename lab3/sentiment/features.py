"""数据加载与 unigram / bigram 特征抽取。

数据每行格式为：``标签（1 正面 / 0 负面） 词1 词2 ...``，
词之间以空格分隔。训练集和开发集必须共用同一套下标映射，
因此词表只在训练集上建立，开发集中未登录的特征直接忽略。
"""


def load_data(path):
    """读取数据文件，返回 (labels, docs)，docs 是分好词的列表。"""
    labels, docs = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            labels.append(int(parts[0]))
            docs.append(parts[1:])
    return labels, docs


def extract_features(tokens, use_unigram=True, use_bigram=False):
    """把一篇文档转成 {特征名: 计数}。

    unigram 特征名就是词本身；bigram 特征名是两个词用空格连接，
    因此两类特征名不会冲突。
    """
    feats = {}
    if use_unigram:
        for token in tokens:
            feats[token] = feats.get(token, 0) + 1
    if use_bigram:
        for left, right in zip(tokens, tokens[1:]):
            name = left + " " + right
            feats[name] = feats.get(name, 0) + 1
    return feats


def build_vocab(docs, use_unigram=True, use_bigram=False, min_count=1):
    """在训练文档上建立 {特征名: 下标} 的词表。"""
    counts = {}
    for tokens in docs:
        for name, count in extract_features(tokens, use_unigram, use_bigram).items():
            counts[name] = counts.get(name, 0) + count
    vocab = {}
    for name in sorted(counts):
        if counts[name] >= min_count:
            vocab[name] = len(vocab)
    return vocab


def vectorize(docs, vocab, use_unigram=True, use_bigram=False):
    """把文档转成稀疏特征 ``[{下标: 计数}, ...]``，未登录特征丢弃。"""
    vectors = []
    for tokens in docs:
        vector = {}
        for name, count in extract_features(tokens, use_unigram, use_bigram).items():
            index = vocab.get(name)
            if index is not None:
                vector[index] = vector.get(index, 0) + count
        vectors.append(vector)
    return vectors
