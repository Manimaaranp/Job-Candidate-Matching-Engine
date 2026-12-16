"""C2 - Text representation: TF-IDF baseline vs self-trained word2vec.

* TF-IDF is fitted on training CVs only (no information from val/test).
* word2vec (gensim) is trained on training CVs only, for every combination
  of CBOW/skip-gram x {100, 300} dims x {5, 10} window.
* Document vectors: plain mean pooling and TF-IDF-weighted mean pooling.
* OOV handling (explicit): a token missing from the word2vec vocabulary is
  first normalised (version digits / punctuation stripped, e.g. 'python3' ->
  'python', 'node.js' -> 'nodejs'); if still missing it is skipped and
  counted. A document with no known tokens gets the zero vector, so its
  cosine similarity is 0 (it is ranked last rather than crashing).
"""
from __future__ import annotations

import re
from itertools import product

import numpy as np
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer

from . import config


def _identity(x):
    return x


def fit_tfidf(train_token_lists) -> TfidfVectorizer:
    vec = TfidfVectorizer(analyzer=_identity, min_df=2, max_df=0.8,
                          sublinear_tf=True, norm="l2")
    vec.fit(train_token_lists)
    return vec


def train_word2vec(token_lists, sg: int, vector_size: int, window: int,
                   seed: int = config.SEED) -> Word2Vec:
    return Word2Vec(sentences=list(token_lists), sg=sg, vector_size=vector_size,
                    window=window, seed=seed, **config.W2V_COMMON)


def w2v_configs():
    g = config.W2V_GRID
    for sg, dim, win in product(g["sg"], g["vector_size"], g["window"]):
        yield {"sg": sg, "vector_size": dim, "window": win,
               "name": f"{'sg' if sg else 'cbow'}_d{dim}_w{win}"}


_OOV_NORM = re.compile(r"[\d.\-+#]+")


_UK_US = [(re.compile(r"ise$"), "ize"), (re.compile(r"isation$"), "ization"),
          (re.compile(r"our$"), "or"), (re.compile(r"ence$"), "ense"),
          (re.compile(r"ement$"), "ment"), (re.compile(r"tre$"), "ter")]


def lookup(token: str, kv):
    """Return the vector for token, with an explicit OOV fallback chain:
    1. exact match
    2. strip version digits / punctuation   ('python3' -> 'python', 'node.js' -> 'nodejs')
    3. British -> American spelling          ('behaviour' -> 'behavior', 'minimise' -> 'minimize')
    4. hyphenated compound -> mean of its known parts ('front-of-house' -> mean(front, house))
    5. give up: return None (caller skips the token and counts it as OOV)
    """
    if token in kv.key_to_index:
        return kv[token]
    alt = _OOV_NORM.sub("", token)
    if alt and alt in kv.key_to_index:
        return kv[alt]
    for pat, rep in _UK_US:
        us = pat.sub(rep, token)
        if us != token and us in kv.key_to_index:
            return kv[us]
    if "-" in token:
        parts = [kv[p] for p in token.split("-") if p in kv.key_to_index]
        if parts:
            return np.mean(parts, axis=0)
    return None


class DocEmbedder:
    """Turns token lists into fixed-size vectors via (weighted) mean pooling."""

    def __init__(self, kv, tfidf: TfidfVectorizer | None = None):
        self.kv = kv
        self.dim = kv.vector_size
        self.idf = None
        if tfidf is not None:
            self.idf = dict(zip(tfidf.get_feature_names_out(), tfidf.idf_))
            self.default_idf = float(np.max(tfidf.idf_))  # rare unseen word
        self.n_tokens = 0
        self.n_oov = 0

    def embed(self, tokens, weighted: bool = False) -> np.ndarray:
        vecs, weights = [], []
        counts = {}
        for t in tokens:
            counts[t] = counts.get(t, 0) + 1
        for t, c in counts.items():
            self.n_tokens += c
            v = lookup(t, self.kv)
            if v is None:
                self.n_oov += c
                continue
            if weighted:
                # tf-idf weight: sublinear tf x idf
                w = (1 + np.log(c)) * self.idf.get(t, self.default_idf)
            else:
                w = c
            vecs.append(v)
            weights.append(w)
        if not vecs:
            return np.zeros(self.dim, dtype=np.float32)
        return np.average(np.vstack(vecs), axis=0, weights=np.asarray(weights)).astype(np.float32)

    def embed_many(self, token_lists, weighted: bool = False) -> np.ndarray:
        return np.vstack([self.embed(t, weighted) for t in token_lists])

    @property
    def oov_rate(self) -> float:
        return self.n_oov / self.n_tokens if self.n_tokens else 0.0


def cosine_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Cosine similarity between every row of A and every row of B (dense)."""
    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
    return A @ B.T


PROBE_WORDS = ["python", "sql", "excel", "java", "nurse", "accounting",
               "recruitment", "chef", "autocad", "teacher"]


def nearest_neighbours(kv, words=PROBE_WORDS, topn=8) -> dict:
    out = {}
    for w in words:
        if w in kv.key_to_index:
            out[w] = [(n, round(float(s), 3)) for n, s in kv.most_similar(w, topn=topn)]
        else:
            out[w] = "OOV"
    return out
