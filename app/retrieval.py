"""Keyword search (BM25) and rank fusion. Pure Python, no heavy dependencies.

Dense embeddings are good at paraphrases ("how long is maternity leave") but weak on
exact tokens like committee names, thresholds and clause numbers. BM25 is the
opposite. Running both and fusing the rankings gives the best of each.
"""

import math
import re
from collections import Counter
from collections.abc import Hashable, Sequence

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")

STOPWORDS = set(
    """a an and are as at be but by can do does for from has have how i if in into is it its
    me my of on or our so than that the their them then there these they this to us was we
    what when where which who why will with you your""".split()
)


def tokenize(text: str) -> list[str]:
    tokens = TOKEN_RE.findall(text.lower())
    return [t.replace(",", "") for t in tokens if t not in STOPWORDS]


class BM25:
    """Okapi BM25 over a fixed list of documents."""

    def __init__(self, docs: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(d) for d in docs]
        self.doc_freqs = [Counter(toks) for toks in self.doc_tokens]
        self.doc_len = [len(toks) for toks in self.doc_tokens]
        self.n = len(docs)
        self.avgdl = (sum(self.doc_len) / self.n) if self.n else 0.0

        df: Counter = Counter()
        for toks in self.doc_tokens:
            df.update(set(toks))
        self.idf = {t: math.log(1 + (self.n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for freqs, length in zip(self.doc_freqs, self.doc_len):
            s = 0.0
            for t in q:
                f = freqs.get(t)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * length / (self.avgdl or 1))
                s += self.idf[t] * f * (self.k1 + 1) / denom
            out.append(s)
        return out

    def top_k(self, query: str, k: int) -> list[int]:
        """Indices of the k best-scoring documents (documents scoring 0 are dropped)."""
        scored = [(s, i) for i, s in enumerate(self.scores(query)) if s > 0]
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [i for _, i in scored[:k]]


def reciprocal_rank_fusion(rankings: Sequence[Sequence[Hashable]], k: int = 60) -> list[Hashable]:
    """Merge several ranked lists. An item's score is the sum of 1 / (k + rank) over the lists it appears in.

    k=60 is the value from the original RRF paper (Cormack et al., 2009) and works well without tuning.
    """
    scores: dict[Hashable, float] = {}
    first_seen: dict[Hashable, int] = {}
    order = 0
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
            if item not in first_seen:
                first_seen[item] = order
                order += 1
    return sorted(scores, key=lambda item: (-scores[item], first_seen[item]))
