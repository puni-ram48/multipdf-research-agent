"""
Keyword (BM25) search and rank fusion for hybrid retrieval.

Dense embeddings match meaning but are weak on short, generic questions
("How big is the dataset?", "What are their baselines?"), where the answer
hinges on exact words and numbers. BM25 scores exact term matches, weighted
by how rare each term is in the paper. The two ranked lists are merged with
Reciprocal Rank Fusion.

BM25 is implemented here (Okapi BM25 with the Lucene IDF) rather than
pulled from a package: it is ~30 lines, needs no dependency, and the
per-session indexes are small (tens to a few hundred chunks).
"""
import math
import re
from collections import Counter
from typing import Dict, List, Sequence

from langchain_core.documents import Document

_STOPWORDS = frozenset("""
a an the and or but if of to in on at by for with from as into about over than then
is are was were be been being am do does did done has have had having can could will would
should may might must shall it its this that these those there here they them their theirs
we our ours you your he she his her i me my what which who whom whose when where why how
not no yes so such very also just only more most other some any each all both few many much
use used using based paper papers propose proposed approach work show shows shown
""".split())

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def tokenize(text: str) -> List[str]:
    """Lowercase word/number tokens, stopwords removed, naive plural folding (datasets -> dataset)."""
    tokens = []
    for tok in _TOKEN.findall(text.lower()):
        if tok in _STOPWORDS:
            continue
        if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss") and not tok[0].isdigit():
            tok = tok[:-1]
        tokens.append(tok)
    return tokens


class KeywordIndex:
    """Okapi BM25 over a fixed list of chunks."""

    def __init__(self, docs: Sequence[Document], k1: float = 1.5, b: float = 0.75):
        self.docs = list(docs)
        self.k1, self.b = k1, b
        self.term_freqs: List[Counter] = [Counter(tokenize(d.page_content)) for d in self.docs]
        self.lengths = [sum(tf.values()) for tf in self.term_freqs]
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        doc_freq: Counter = Counter()
        for tf in self.term_freqs:
            doc_freq.update(tf.keys())
        n = len(self.docs)
        self.idf: Dict[str, float] = {
            term: math.log((n - df + 0.5) / (df + 0.5) + 1.0) for term, df in doc_freq.items()
        }

    def scores(self, query: str) -> List[float]:
        terms = [t for t in set(tokenize(query)) if t in self.idf]
        out = []
        for tf, length in zip(self.term_freqs, self.lengths):
            score = 0.0
            norm = self.k1 * (1 - self.b + self.b * length / self.avg_len) if self.avg_len else self.k1
            for term in terms:
                f = tf.get(term, 0)
                if f:
                    score += self.idf[term] * f * (self.k1 + 1) / (f + norm)
            out.append(score)
        return out

    def search(self, query: str, k: int) -> List[Document]:
        """Top-k chunks with a positive score (chunks sharing no query term are never returned)."""
        ranked = sorted(zip(self.scores(query), range(len(self.docs))), key=lambda p: (-p[0], p[1]))
        return [self.docs[i] for score, i in ranked[:k] if score > 0]


def reciprocal_rank_fusion(rankings: Sequence[Sequence[Document]], k: int = 60) -> List[Document]:
    """
    Merge ranked lists: score(chunk) = sum over lists of 1 / (k + rank).
    Uses ranks only, so the incompatible score scales of BM25 and cosine
    similarity never need to be normalised or weighted.
    """
    scores: Dict[str, float] = {}
    by_id: Dict[str, Document] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            cid = doc.metadata.get("chunk_id") or str(id(doc))
            by_id[cid] = doc
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    order = sorted(scores, key=lambda cid: -scores[cid])
    return [by_id[cid] for cid in order]
