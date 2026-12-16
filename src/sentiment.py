"""C7 - Sentiment analysis of candidate feedback (binary positive / negative).

Negation handling: after a negation cue ("not", "no", "never", "n't", ...)
every following token up to the next punctuation mark gets a NOT_ prefix
(Das & Chen 2001 / Pang et al. 2002 style). So "not happy" becomes
"NOT_happy", which the classifier can learn as a negative feature that is
different from "happy".
"""
from __future__ import annotations

import re

import numpy as np

from .preprocess import lemmatize

NEG_CUES = {"not", "no", "never", "nobody", "nothing", "none", "nor", "cannot",
            "hardly", "without", "didn't", "wasn't", "isn't", "don't", "doesn't",
            "couldn't", "won't", "wouldn't", "haven't", "hasn't", "weren't", "aren't"}
_TOK = re.compile(r"[a-z]+(?:'[a-z]+)?|[.,!?;:]")
# Small stop list for short texts: we must NOT remove negations
SENT_STOP = {"the", "a", "an", "and", "to", "of", "i", "my", "me", "was", "were", "is",
             "it", "for", "with", "in", "on", "at", "that", "this", "be", "had", "have",
             "they", "we", "our", "you", "your", "their", "as", "by", "from", "after"}


def tokenize_sentiment(text: str, negation: bool = True) -> list[str]:
    toks = _TOK.findall(text.lower())
    out, negate = [], False
    for t in toks:
        if t in ".,!?;:":
            negate = False
            continue
        if t in NEG_CUES or t.endswith("n't"):
            negate = negation
            out.append("NEG")              # keep the cue itself as a feature
            continue
        if t in SENT_STOP:
            continue
        t = lemmatize(t)
        out.append(f"NOT_{t}" if negate else t)
    return out


def strip_not(tokens):
    """For word2vec look-ups: NOT_x has no embedding, so use x and flip sign
    of its vector (a simple, explainable negation trick)."""
    return [(t[4:], -1.0) if t.startswith("NOT_") else (t, 1.0) for t in tokens]


def embed_sentiment(token_lists, kv) -> tuple[np.ndarray, float]:
    """Mean-pooled word2vec features with negation-flipped vectors.
    Returns (matrix, OOV rate)."""
    from .representations import lookup
    X, n_tok, n_oov = [], 0, 0
    for toks in token_lists:
        vecs = []
        for t, sign in strip_not(toks):
            if t == "NEG":
                continue
            n_tok += 1
            v = lookup(t, kv)
            if v is None:
                n_oov += 1
                continue
            vecs.append(sign * v)
        X.append(np.mean(vecs, axis=0) if vecs else np.zeros(kv.vector_size))
    return np.vstack(X).astype(np.float32), (n_oov / n_tok if n_tok else 0.0)
