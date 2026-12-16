"""Ranking and classification metrics, implemented explicitly so each formula
can be explained in the viva.

All ranking metrics take `rel`, the binary relevance vector *in ranked order*
(rel[0] is the label of the top-ranked CV).
"""
from __future__ import annotations

import numpy as np


def precision_at_k(rel: np.ndarray, k: int) -> float:
    return float(np.mean(rel[:k]))


def recall_at_k(rel: np.ndarray, k: int) -> float:
    total = rel.sum()
    return float(rel[:k].sum() / total) if total else 0.0


def average_precision(rel: np.ndarray) -> float:
    """AP = mean of P@i over the ranks i at which a relevant item appears."""
    hits = np.where(rel == 1)[0]
    if len(hits) == 0:
        return 0.0
    precisions = [(rel[: i + 1].sum()) / (i + 1) for i in hits]
    return float(np.mean(precisions))


def ndcg_at_k(rel: np.ndarray, k: int) -> float:
    """Binary-gain NDCG: DCG = sum rel_i / log2(i+1), normalised by ideal DCG."""
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float(np.sum(rel[:k] * discounts[: len(rel[:k])]))
    ideal = np.sort(rel)[::-1][:k]
    idcg = float(np.sum(ideal * discounts[: len(ideal)]))
    return dcg / idcg if idcg > 0 else 0.0


def reciprocal_rank(rel: np.ndarray) -> float:
    hits = np.where(rel == 1)[0]
    return 1.0 / (hits[0] + 1) if len(hits) else 0.0


def evaluate_ranking(scores: np.ndarray, labels: np.ndarray, ks=(5, 10, 20)) -> dict:
    """scores, labels: arrays of shape (n_jds, n_cvs). Returns metrics
    averaged over JDs (MAP = mean AP, MRR = mean RR)."""
    per_jd = []
    for s, y in zip(scores, labels):
        order = np.argsort(-s, kind="stable")
        rel = y[order]
        m = {f"P@{k}": precision_at_k(rel, k) for k in ks}
        m.update({f"R@{k}": recall_at_k(rel, k) for k in ks})
        m["MAP"] = average_precision(rel)
        m["NDCG@10"] = ndcg_at_k(rel, 10)
        m["MRR"] = reciprocal_rank(rel)
        per_jd.append(m)
    keys = per_jd[0].keys()
    return {k: float(np.mean([m[k] for m in per_jd])) for k in keys}


def classification_report(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Accuracy, per-class P/R/F1 and macro-F1 for binary {0,1} labels."""
    out = {"accuracy": float(np.mean(y_true == y_pred))}
    f1s = []
    for c in (0, 1):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        out[f"precision_{c}"], out[f"recall_{c}"], out[f"f1_{c}"] = float(p), float(r), float(f)
        f1s.append(f)
    out["macro_f1"] = float(np.mean(f1s))
    return out
