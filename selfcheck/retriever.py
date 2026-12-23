"""Простой лексический поиск релевантных фрагментов (BM25 без внешних библиотек).

Это упрощённая часть подхода RAG: поиск по ключевым словам без векторных представлений.
"""
import math
import re
from collections import Counter

_WORD = re.compile(r"[а-яёa-z0-9]+", re.I)


def tokenize(text):
    # грубая нормализация: нижний регистр и усечение окончаний длинных слов
    return [w[:6] if len(w) > 6 else w for w in (x.lower() for x in _WORD.findall(text))]


class BM25:
    def __init__(self, fragments, k1=1.5, b=0.75):
        self.fragments = list(fragments)
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(f.text + " " + f.topic)) for f in self.fragments]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avg = (sum(self.lens) / len(self.lens)) if self.lens else 0.0
        df = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def search(self, query, top_k=3):
        q = tokenize(query)
        scored = []
        for i, d in enumerate(self.docs):
            s = 0.0
            for t in q:
                if t in d:
                    f = d[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * self.lens[i] / (self.avg or 1)))
            if s > 0:
                scored.append((s, self.fragments[i]))
        scored.sort(key=lambda x: -x[0])
        return scored[:top_k]
