"""C8 - Rank candidates for a job description.

Usage
    python rank.py --jd data/jds/financial_analyst.txt
    python rank.py --jd my_new_job.txt --top 20 --pool all --out shortlist.csv
    python rank.py --jd-text "We need a registered nurse with BLS and EMR experience ..."

Requires `python run_all.py` to have been run once (it creates artifacts/).

For each candidate the output shows:
    semantic      cosine similarity between JD and CV (TF-IDF or word2vec,
                  whichever won on validation)
    skill_match   share of the JD's skills found in the CV (C3 matcher)
    final_score   alpha * minmax(semantic) + (1 - alpha) * skill_match  (C4)
    p_shortlist   probability from the C6 neural network classifier
    svm_margin    decision value of the C5 from-scratch SVM (> 0 = shortlist)
    matched / missing skills, as an explanation for the recruiter
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys

if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "42":
    os.environ["PYTHONHASHSEED"] = "42"
    os.execv(sys.executable, [sys.executable] + sys.argv)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from gensim.models import Word2Vec  # noqa: E402

from src import config, preprocess, representations as rep, skills  # noqa: E402
from src.nn import MLP  # noqa: E402


def load_artifacts():
    A = config.ARTIFACTS
    if not (A / "models.pkl").exists():
        sys.exit("artifacts/ not found - run `python run_all.py` first.")
    with open(A / "tfidf.pkl", "rb") as f:
        tfidf = pickle.load(f)
    with open(A / "skills.pkl", "rb") as f:
        sk = pickle.load(f)
    with open(A / "models.pkl", "rb") as f:
        models = pickle.load(f)
    w2v = Word2Vec.load(str(A / "w2v_best.model"))
    cvs = pd.read_pickle(A / "cvs.pkl")
    return tfidf, w2v, sk, models, cvs


def rank(jd_text: str, top: int = 10, pool: str = "test") -> pd.DataFrame:
    tfidf, w2v, sk, M, cvs = load_artifacts()
    mask = np.ones(len(cvs), bool) if pool == "all" else (cvs.split == pool).values
    cvs = cvs[mask].reset_index(drop=True)
    cv_skills = [s for s, m in zip(sk["cv_skills"], mask) if m]

    jd_tokens = preprocess.preprocess(jd_text)
    matcher = skills.SkillMatcher(threshold=M["skill_threshold"])
    jd_sk = matcher.extract(jd_text)

    # semantic similarity (both, final one chosen on validation)
    cos_tfidf = (tfidf.transform([jd_tokens]) @ tfidf.transform(cvs.tokens).T).toarray()[0]
    emb = rep.DocEmbedder(w2v.wv, tfidf)
    e_jd = emb.embed(jd_tokens, M["weighted_pooling"])
    E_cv = emb.embed_many(cvs.tokens, M["weighted_pooling"])
    cos_w2v = rep.cosine_matrix(e_jd[None, :], E_cv)[0]
    sem = cos_tfidf if M["semantic"] == "tfidf" else cos_w2v

    cov = np.array([skills.skill_scores(jd_sk, c)[0] for c in cv_skills])
    jac = np.array([skills.skill_scores(jd_sk, c)[1] for c in cv_skills])
    alpha = M["alpha"][M["semantic"]]
    sem_n = (sem - sem.min()) / (sem.max() - sem.min() + 1e-12)
    final = alpha * sem_n + (1 - alpha) * cov

    # classifier features (same construction as run_all.build_features)
    X = np.hstack([np.column_stack([cos_tfidf, cos_w2v, cov, jac]),
                   E_cv * e_jd, np.abs(E_cv - e_jd)])
    Xs = M["scaler"].transform(X)
    net = MLP(M["n_features"], M["nn_hparams"]["hidden"])
    net.load_state_dict(M["nn_state"]); net.eval()
    with torch.no_grad():
        p = torch.sigmoid(net(torch.tensor(Xs, dtype=torch.float32))).numpy()
    margin = Xs @ M["svm_w"] + M["svm_b"]

    out = pd.DataFrame({
        "cv_id": cvs.ID, "category": cvs.Category, "cv_title": cvs.title.astype(str).str[:45],
        "semantic": sem.round(3), "skill_match": cov.round(3), "final_score": final.round(3),
        "p_shortlist": p.round(3), "svm_margin": margin.round(2),
        "matched_skills": [", ".join(sorted(jd_sk & c)) for c in cv_skills],
        "missing_skills": [", ".join(sorted(jd_sk - c)[:6]) for c in cv_skills],
    })
    # one-line, human-readable reason for each candidate
    sem_pct = pd.Series(sem).rank(pct=True).values
    n_jd = max(len(jd_sk), 1)
    why = []
    for k, c in enumerate(cv_skills):
        have, miss = sorted(jd_sk & c), sorted(jd_sk - c)
        txt = (f"text similarity in top {max(1, round(100 * (1 - sem_pct[k]))):d}% of pool; "
               f"has {len(have)}/{n_jd} JD skills")
        if have:
            txt += f" ({', '.join(have[:4])}{', ...' if len(have) > 4 else ''})"
        if miss:
            txt += f"; missing {', '.join(miss[:3])}{', ...' if len(miss) > 3 else ''}"
        txt += f"; classifier: {'shortlist' if p[k] >= 0.5 else 'not shortlist'} (p={p[k]:.2f})"
        why.append(txt)
    out["why"] = why
    out = out.sort_values("final_score", ascending=False).head(top).reset_index(drop=True)
    out.index = out.index + 1
    out.attrs["jd_skills"] = sorted(jd_sk)
    out.attrs["semantic"] = M["semantic"]
    out.attrs["alpha"] = alpha
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--jd", help="path to a job description text file")
    g.add_argument("--jd-text", help="job description as a string")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--pool", choices=["test", "val", "train", "all"], default="test",
                    help="which candidates to rank (default: held-out test candidates)")
    ap.add_argument("--out", help="optional CSV path for the full shortlist")
    a = ap.parse_args()
    text = open(a.jd, encoding="utf-8").read() if a.jd else a.jd_text
    res = rank(text, a.top, a.pool)
    print(f"\nJD skills detected ({len(res.attrs['jd_skills'])}): {', '.join(res.attrs['jd_skills'])}")
    print(f"Fusion: final = {res.attrs['alpha']} * minmax({res.attrs['semantic']} cosine) "
          f"+ {1 - res.attrs['alpha']:.1f} * skill_match\n")
    cols = ["cv_id", "category", "cv_title", "semantic", "skill_match", "final_score", "p_shortlist", "svm_margin"]
    with pd.option_context("display.max_colwidth", 45, "display.width", 250):
        print(res[cols].to_string())
    print("\nWhy each candidate is ranked here:")
    for i, r in res.iterrows():
        print(f"  {i:>2}. {r.cv_title.strip() or 'CV ' + str(r.cv_id)} ({r.category}): {r.why}")
    if a.out:
        res.to_csv(a.out)
        print(f"\nSaved to {a.out}")


if __name__ == "__main__":
    main()
