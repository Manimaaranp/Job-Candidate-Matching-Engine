"""C7 in production - flag negative candidate feedback for follow-up.

Usage
    python flag_feedback.py --text "Never heard back after my interview." "Lovely recruiter, quick process."
    python flag_feedback.py --csv new_feedback.csv --column text --out flagged.csv

Requires `python run_all.py` to have been run once: it saves the sentiment
model that scored best on the *validation* split to artifacts/sentiment_model.pkl.

Output per text:
    flag        "NEGATIVE - follow up" or "ok"
    score       for the NN: probability that the feedback is negative;
                for the SVM: -(decision value), > 0 means negative (larger = more confident)
    negation    the negation-marked tokens, so a recruiter can see what the model read
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd

if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "42":
    os.environ["PYTHONHASHSEED"] = "42"
    os.execv(sys.executable, [sys.executable] + sys.argv)

from src import config, sentiment  # noqa: E402


def load_model():
    path = config.ARTIFACTS / "sentiment_model.pkl"
    if not path.exists():
        sys.exit("artifacts/sentiment_model.pkl not found - run `python run_all.py` first.")
    with open(path, "rb") as f:
        return pickle.load(f)


def features(texts, M):
    toks = [sentiment.tokenize_sentiment(t, negation=True) for t in texts]
    if M["features"].startswith("tfidf"):
        toks_bi = [t + [f"{a}_{b}" for a, b in zip(t, t[1:])] for t in toks]
        X = M["vectorizer"].transform(toks_bi).toarray()
    else:  # word2vec features from the CV-trained embedding
        from gensim.models import Word2Vec
        kv = Word2Vec.load(str(config.ARTIFACTS / "w2v_best.model")).wv
        X, _ = sentiment.embed_sentiment(toks, kv)
    return M["scaler"].transform(X), toks


def flag(texts) -> pd.DataFrame:
    M = load_model()
    X, toks = features(list(texts), M)
    if M["model_type"] == "svm":
        margin = X @ M["svm_w"] + M["svm_b"]          # > 0 = positive class
        negative = margin < 0
        score = np.round(-margin, 2)
    else:
        import torch
        from src.nn import MLP
        net = MLP(M["n_features"], M["hparams"]["hidden"], dropout=0.3)
        net.load_state_dict(M["nn_state"]); net.eval()
        with torch.no_grad():
            p_pos = torch.sigmoid(net(torch.tensor(X, dtype=torch.float32))).numpy()
        negative = p_pos < 0.5
        score = np.round(1 - p_pos, 3)
    return pd.DataFrame({
        "text": list(texts),
        "flag": np.where(negative, "NEGATIVE - follow up", "ok"),
        "score": score,
        "negation": [" ".join(t) for t in toks],
    })


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--text", nargs="+", help="one or more feedback texts")
    g.add_argument("--csv", help="CSV file with one feedback text per row")
    ap.add_argument("--column", default="text", help="text column in the CSV (default: text)")
    ap.add_argument("--out", help="optional CSV path for the flagged output")
    a = ap.parse_args()
    texts = a.text if a.text else pd.read_csv(a.csv)[a.column].astype(str).tolist()
    res = flag(texts)
    M = load_model()
    print(f"Model: {M['model_type'].upper()} on {M['features']} features "
          f"(chosen on validation, macro-F1 {M['val_macro_f1']:.3f})\n")
    with pd.option_context("display.max_colwidth", 70, "display.width", 200):
        print(res.drop(columns=["negation"]).to_string(index=False))
    n_neg = (res.flag != "ok").sum()
    print(f"\n{n_neg} of {len(res)} texts flagged for follow-up.")
    if a.out:
        res.to_csv(a.out, index=False)
        print(f"Saved to {a.out}")


if __name__ == "__main__":
    main()
