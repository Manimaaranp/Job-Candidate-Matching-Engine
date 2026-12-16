"""C1 - Experimental design: candidate-level split, pair labels, corpus stats."""
from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


def split_candidates(cvs: pd.DataFrame, seed: int = config.SEED) -> pd.DataFrame:
    """Assign every CV (= candidate) to exactly one of train/val/test.

    Splitting by candidate (not by (JD, CV) pair) guarantees that the same
    CV never appears in both training and evaluation pairs, so the models
    cannot memorise a CV's text. The split is stratified by category so all
    job families appear in every split.
    """
    tr, va, te = config.SPLIT
    idx = np.arange(len(cvs))
    train_idx, rest_idx = train_test_split(
        idx, test_size=va + te, stratify=cvs["Category"], random_state=seed)
    val_idx, test_idx = train_test_split(
        rest_idx, test_size=te / (va + te),
        stratify=cvs["Category"].iloc[rest_idx], random_state=seed)
    split = np.empty(len(cvs), dtype=object)
    split[train_idx], split[val_idx], split[test_idx] = "train", "val", "test"
    cvs = cvs.copy()
    cvs["split"] = split
    return cvs


def build_pairs(cvs: pd.DataFrame, jds: pd.DataFrame) -> pd.DataFrame:
    """Cartesian product JD x CV with proxy label (same category = shortlist)."""
    rows = []
    for j, jd in jds.iterrows():
        for i, cv in cvs.iterrows():
            rows.append((j, i, jd["jd_id"], cv["ID"], cv["split"],
                         int(cv["Category"] == jd["Category"])))
    return pd.DataFrame(rows, columns=["jd_idx", "cv_idx", "jd_id", "cv_id", "split", "label"])


def corpus_stats(cvs: pd.DataFrame, jds: pd.DataFrame, pairs: pd.DataFrame) -> dict:
    lengths = cvs["tokens"].str.len()
    vocab = Counter(t for toks in cvs["tokens"] for t in toks)
    train_vocab = Counter(t for toks in cvs.loc[cvs.split == "train", "tokens"] for t in toks)
    section_coverage = {s: float((cvs[s].str.len() > 0).mean())
                        for s in ("summary", "skills", "experience", "education")}
    stats = {
        "n_cvs_raw": int(cvs.attrs.get("n_raw", len(cvs))),
        "n_cvs_clean": int(len(cvs)),
        "n_categories": int(cvs["Category"].nunique()),
        "n_jds": int(len(jds)),
        "tokens_per_cv": {"mean": float(lengths.mean()), "median": float(lengths.median()),
                          "min": int(lengths.min()), "max": int(lengths.max())},
        "total_tokens": int(lengths.sum()),
        "vocab_size_all": len(vocab),
        "vocab_size_train": len(train_vocab),
        "vocab_size_train_min3": sum(1 for c in train_vocab.values() if c >= 3),
        "section_coverage": section_coverage,
        "split_sizes": cvs["split"].value_counts().to_dict(),
        "pairs_per_split": pairs["split"].value_counts().to_dict(),
        "positive_rate_per_split": pairs.groupby("split")["label"].mean().round(4).to_dict(),
        "positives_per_jd_test": pairs[pairs.split == "test"].groupby("jd_id")["label"].sum().to_dict(),
        "category_counts": cvs["Category"].value_counts().to_dict(),
        "jd_tokens": {r.jd_id: len(r.tokens) for r in jds.itertuples()},
        "top_tokens": vocab.most_common(25),
        "seed": config.SEED,
    }
    return stats


def save_json(obj, name: str) -> None:
    with open(config.RESULTS / name, "w") as f:
        json.dump(obj, f, indent=2, default=str)
