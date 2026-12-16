"""Run the full pipeline end-to-end (C1 - C7) and save every reported number.

    python run_all.py            # full run (~15-25 min on a laptop CPU)
    python run_all.py --fast     # smaller word2vec grid, for a quick check

Outputs:
    results/*.json, results/*.csv   all numbers used in the report
    results/figures/*.png           all plots
    results/summary.md              human-readable summary of key results
    artifacts/                      fitted models used by rank.py
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

# PYTHONHASHSEED must be fixed before the interpreter starts to make every
# hash-dependent step deterministic, so re-launch ourselves if it is not set.
if os.environ.get("PYTHONHASHSEED") != "42":
    os.environ["PYTHONHASHSEED"] = "42"
    os.execv(sys.executable, [sys.executable] + sys.argv)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402  # type: ignore[reportMissingImports]
import pandas as pd  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402

from src import config, data, metrics, preprocess, representations as rep, sentiment, skills  # noqa: E402
from src.nn import NNClassifier  # noqa: E402
from src.svm import LinearSVM  # noqa: E402

R, F, A = config.RESULTS, config.FIGURES, config.ARTIFACTS
LOG = []


def log(msg):
    stamp = time.strftime("%H:%M:%S")
    print(f"[{stamp}] {msg}", flush=True)
    LOG.append(msg)


def dump(obj, name):
    with open(R / name, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def md_table(df: pd.DataFrame) -> str:
    """Markdown table without extra dependencies."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def r4(d):
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in d.items()}


# =============================================================================
# C1 - data preparation
# =============================================================================
def stage_c1():
    log("C1: loading and preprocessing CVs")
    cvs = preprocess.load_cvs()
    jds = preprocess.load_jds()
    cvs = data.split_candidates(cvs)
    pairs = data.build_pairs(cvs, jds)
    stats = data.corpus_stats(cvs, jds, pairs)
    dump(stats, "c1_corpus_stats.json")
    # category distribution plot
    fig, ax = plt.subplots(figsize=(8, 5))
    cvs["Category"].value_counts().sort_values().plot.barh(ax=ax, color="#4C72B0")
    ax.set_xlabel("number of CVs"); ax.set_title("CVs per category (after cleaning)")
    fig.tight_layout(); fig.savefig(F / "c1_category_counts.png", dpi=150); plt.close(fig)
    log(f"C1: {len(cvs)} CVs, vocab {stats['vocab_size_all']}, splits {stats['split_sizes']}")
    return cvs, jds, pairs


# =============================================================================
# C2 - representations
# =============================================================================
def label_matrix(jds, cv_subset):
    return np.array([[int(c == j) for c in cv_subset["Category"]] for j in jds["Category"]])


def stage_c2(cvs, jds, fast=False):
    log("C2: TF-IDF baseline")
    tr = cvs[cvs.split == "train"]
    va = cvs[cvs.split == "val"]
    tfidf = rep.fit_tfidf(tr["tokens"])
    Y_val = label_matrix(jds, va)
    S = (tfidf.transform(jds["tokens"]) @ tfidf.transform(va["tokens"]).T).toarray()
    rows = [{"representation": "tfidf", "pooling": "-", **r4(metrics.evaluate_ranking(S, Y_val))}]

    models, oov, nn_probes = {}, {}, {}
    configs = list(rep.w2v_configs())
    if fast:
        configs = [c for c in configs if c["window"] == 5 and c["vector_size"] == 100]
    for c in configs:
        t0 = time.perf_counter()
        m = rep.train_word2vec(tr["tokens"], c["sg"], c["vector_size"], c["window"])
        secs = time.perf_counter() - t0
        models[c["name"]] = m
        emb = rep.DocEmbedder(m.wv, tfidf)
        for weighted in (False, True):
            S = rep.cosine_matrix(emb.embed_many(jds["tokens"], weighted),
                                  emb.embed_many(va["tokens"], weighted))
            rows.append({"representation": c["name"],
                         "pooling": "tfidf-weighted" if weighted else "mean",
                         "train_seconds": round(secs, 1),
                         **r4(metrics.evaluate_ranking(S, Y_val))})
        # OOV statistics on val CVs and JDs (unseen text)
        e2 = rep.DocEmbedder(m.wv); e2.embed_many(va["tokens"]); oov_cv = e2.oov_rate
        e3 = rep.DocEmbedder(m.wv); e3.embed_many(jds["tokens"]); oov_jd = e3.oov_rate
        oov[c["name"]] = {"vocab_size": len(m.wv), "oov_rate_val_cvs": round(oov_cv, 4),
                          "oov_rate_jds": round(oov_jd, 4)}
        nn_probes[c["name"]] = rep.nearest_neighbours(m.wv)
        log(f"C2: {c['name']} trained in {secs:.0f}s")

    table = pd.DataFrame(rows)
    table.to_csv(R / "c2_representations_val.csv", index=False)
    w2v_rows = table[table.representation != "tfidf"]
    best = w2v_rows.sort_values(["MAP", "NDCG@10"], ascending=False).iloc[0]
    best_name, best_pool = best["representation"], best["pooling"]
    log(f"C2: best word2vec = {best_name} / {best_pool} (val MAP {best['MAP']:.4f})")

    # OOV examples: JD words unknown to the best model
    kv = models[best_name].wv
    jd_oov = sorted({t for toks in jds["tokens"] for t in toks if rep.lookup(t, kv) is None})
    dump({"best_config": best_name, "best_pooling": best_pool, "oov": oov,
          "jd_oov_examples": jd_oov[:60],
          "nearest_neighbours_best": nn_probes[best_name],
          "nearest_neighbours_all": nn_probes,
          "settings": {**config.W2V_COMMON, "grid": config.W2V_GRID,
                       "trained_on": "training-split CVs only"}},
         "c2_word2vec.json")

    # plot: val MAP per config and pooling
    fig, ax = plt.subplots(figsize=(9, 4.5))
    piv = w2v_rows.pivot(index="representation", columns="pooling", values="MAP")
    piv.plot.bar(ax=ax, rot=30)
    ax.axhline(table.loc[0, "MAP"], color="k", ls="--", label="TF-IDF baseline")
    ax.set_ylabel("validation MAP"); ax.set_title("C2: word2vec configurations vs TF-IDF")
    ax.legend(); fig.tight_layout(); fig.savefig(F / "c2_w2v_grid_map.png", dpi=150); plt.close(fig)

    models[best_name].save(str(A / "w2v_best.model"))
    with open(A / "tfidf.pkl", "wb") as f:
        pickle.dump(tfidf, f)
    return tfidf, models[best_name], best_pool == "tfidf-weighted", models


# =============================================================================
# C3 - skill matching
# =============================================================================
def stage_c3(cvs, jds):
    log("C3: evaluating skill matcher on labelled pairs")
    pairs = pd.read_csv(config.SKILL_DIR / "skill_pairs_labelled.csv")
    summary, per_pair = skills.evaluate_pairs(pairs)
    per_pair.to_csv(R / "c3_skill_pairs_predictions.csv", index=False)
    summary["failure_cases"] = per_pair[per_pair.error != ""][
        ["mention_a", "mention_b", "label", "type", "sim_levenshtein",
         "sim_trigram_jaccard", "sim_token_set", "error"]].to_dict("records")
    dump(summary, "c3_skill_matcher.json")
    threshold = summary["threshold_tuning"]["chosen_threshold"]
    log(f"C3: threshold {threshold}, full matcher {summary['full_matcher']}")

    # precision/recall vs threshold for the raw measures
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, sweep in summary["raw_measures"].items():
        ts = [float(t) for t in sweep]
        axes[0].plot(ts, [sweep[t]["precision"] for t in sweep], marker="o", label=name)
        axes[1].plot(ts, [sweep[t]["recall"] for t in sweep], marker="o", label=name)
    for ax, t in zip(axes, ["precision", "recall"]):
        ax.set_xlabel("threshold"); ax.set_ylabel(t); ax.set_title(f"raw string similarity: {t}")
    axes[0].legend(); fig.tight_layout(); fig.savefig(F / "c3_similarity_sweep.png", dpi=150); plt.close(fig)

    log("C3: extracting skills from all CVs and JDs")
    matcher = skills.SkillMatcher(threshold=threshold)
    cv_sk = [matcher.extract(t, s) for t, s in zip(cvs["text"], cvs["skills"])]
    jd_sk = [matcher.extract(t) for t in jds["text"]]
    dump({j: sorted(s) for j, s in zip(jds["jd_id"], jd_sk)}, "c3_jd_skills.json")
    with open(A / "skills.pkl", "wb") as f:
        pickle.dump({"cv_skills": cv_sk, "jd_skills": jd_sk, "threshold": threshold}, f)
    return cv_sk, jd_sk, threshold


# =============================================================================
# Scores for every (JD, CV) pair - shared by C4 and the classifiers
# =============================================================================
def pair_scores(cvs, jds, tfidf, kv, weighted, cv_sk, jd_sk):
    X_cv = tfidf.transform(cvs["tokens"]); X_jd = tfidf.transform(jds["tokens"])
    cos_tfidf = (X_jd @ X_cv.T).toarray()
    emb = rep.DocEmbedder(kv, tfidf)
    E_cv = emb.embed_many(cvs["tokens"], weighted)
    E_jd = emb.embed_many(jds["tokens"], weighted)
    cos_w2v = rep.cosine_matrix(E_jd, E_cv)
    cov = np.zeros_like(cos_tfidf); jac = np.zeros_like(cos_tfidf)
    for j, js in enumerate(jd_sk):
        for i, cs in enumerate(cv_sk):
            cov[j, i], jac[j, i] = skills.skill_scores(js, cs)
    return {"tfidf": cos_tfidf, "w2v": cos_w2v, "skill": cov, "skill_jaccard": jac,
            "E_cv": E_cv, "E_jd": E_jd, "cv_sk": cv_sk, "jd_sk": jd_sk}


def minmax_rows(S):
    lo, hi = S.min(axis=1, keepdims=True), S.max(axis=1, keepdims=True)
    return (S - lo) / (hi - lo + 1e-12)


# =============================================================================
# C4 - ranking
# =============================================================================
RELATED = {  # adjacent job families -> plausible label noise
    "FINANCE": {"ACCOUNTANT", "BANKING", "CONSULTANT", "BUSINESS-DEVELOPMENT"},
    "INFORMATION-TECHNOLOGY": {"ENGINEERING", "CONSULTANT", "DIGITAL-MEDIA", "AVIATION"},
    "ENGINEERING": {"CONSTRUCTION", "AUTOMOBILE", "AVIATION", "INFORMATION-TECHNOLOGY"},
    "HR": {"CONSULTANT", "BUSINESS-DEVELOPMENT", "PUBLIC-RELATIONS"},
    "SALES": {"BUSINESS-DEVELOPMENT", "APPAREL", "BPO", "PUBLIC-RELATIONS"},
    "HEALTHCARE": {"FITNESS"},
    "TEACHER": {"ARTS", "FITNESS"},
    "CHEF": {"FITNESS"},
}


def stage_c4(cvs, jds, S):
    log("C4: ranking evaluation")
    val = (cvs.split == "val").values
    test = (cvs.split == "test").values
    Y = label_matrix(jds, cvs)

    def fuse(sem, alpha):
        return alpha * minmax_rows(sem) + (1 - alpha) * S["skill"]

    # tune alpha on validation CVs only
    alphas = np.round(np.arange(0, 1.01, 0.1), 2)
    tuning = {}
    best_alpha = {}
    for sem in ("tfidf", "w2v"):
        tuning[sem] = {}
        for a in alphas:
            m = metrics.evaluate_ranking(fuse(S[sem], a)[:, val], Y[:, val])
            tuning[sem][str(a)] = round(m["MAP"], 4)
        best_alpha[sem] = float(max(alphas, key=lambda a: (tuning[sem][str(a)], -abs(a - 0.5))))
    log(f"C4: best alpha {best_alpha}")

    configs = {
        "TF-IDF only": S["tfidf"],
        "word2vec only": S["w2v"],
        "skill-match only": S["skill"],
        f"fused TF-IDF + skill (a={best_alpha['tfidf']})": fuse(S["tfidf"], best_alpha["tfidf"]),
        f"fused word2vec + skill (a={best_alpha['w2v']})": fuse(S["w2v"], best_alpha["w2v"]),
    }
    rows = []
    for name, sc in configs.items():
        rows.append({"configuration": name, **r4(metrics.evaluate_ranking(sc[:, test], Y[:, test]))})
    table = pd.DataFrame(rows)
    table.to_csv(R / "c4_ranking_test.csv", index=False)
    dump({"alpha_tuning_val_MAP": tuning, "best_alpha": best_alpha,
          "fusion_rule": "score = a * minmax(cosine) + (1 - a) * skill_coverage"},
         "c4_fusion.json")

    fig, ax = plt.subplots(figsize=(6, 4))
    for sem in tuning:
        ax.plot(alphas, [tuning[sem][str(a)] for a in alphas], marker="o", label=f"{sem} + skill")
    ax.set_xlabel("alpha (weight on semantic similarity)"); ax.set_ylabel("validation MAP")
    ax.set_title("C4: fusion weight tuning"); ax.legend(); fig.tight_layout()
    fig.savefig(F / "c4_alpha_tuning.png", dpi=150); plt.close(fig)

    # choose the best fused system on validation for error analysis / rank.py
    sem_final = max(("tfidf", "w2v"), key=lambda s: tuning[s][str(best_alpha[s])])
    final = fuse(S[sem_final], best_alpha[sem_final])

    # ---- error analysis: top-10 test CVs for two JDs
    test_idx = np.where(test)[0]
    err_rows = []
    for jd_id in config.ERROR_ANALYSIS_JDS:
        j = int(np.where(jds.jd_id == jd_id)[0][0])
        cat = jds.Category.iloc[j]
        # counterfactual ranks: where would this CV be under each component alone?
        sem_rank = pd.Series(-S[sem_final][j, test_idx]).rank(method="min").values
        sk_rank = pd.Series(-S["skill"][j, test_idx]).rank(method="min").values
        order = np.argsort(-final[j, test_idx])[:10]
        for rank, o in enumerate(order, 1):
            i = test_idx[o]
            rel = int(cvs.Category.iloc[i] == cat)
            cause, note = "", ""
            if not rel:
                # which component pushed this non-relevant CV into the top 10?
                in_sem, in_sk = sem_rank[o] <= 10, sk_rank[o] <= 10
                if in_sem and in_sk:
                    cause = "both components (top 10 under each alone)"
                elif in_sem:
                    cause = "semantic similarity component"
                elif in_sk:
                    cause = "skill-match component"
                else:
                    cause = "fusion (high on both, top 10 under neither alone)"
                if cvs.Category.iloc[i] in RELATED.get(cat, set()):
                    note = "adjacent job family: likely proxy-label noise, a recruiter might shortlist"
            err_rows.append({
                "jd": jd_id, "rank": rank, "cv_id": cvs.ID.iloc[i],
                "cv_category": cvs.Category.iloc[i], "cv_title": str(cvs.title.iloc[i])[:60],
                "relevant": rel, "final": round(float(final[j, i]), 3),
                f"cos_{sem_final}": round(float(S[sem_final][j, i]), 3),
                "skill_coverage": round(float(S["skill"][j, i]), 3),
                "rank_semantic_only": int(sem_rank[o]),
                "rank_skill_only": int(sk_rank[o]),
                "matched_skills": ", ".join(sorted(S["jd_sk"][j] & S["cv_sk"][i])),
                "blamed_component": cause, "label_note": note})
    pd.DataFrame(err_rows).to_csv(R / "c4_error_analysis_top10.csv", index=False)
    log("C4: done")
    return table, best_alpha, sem_final


# =============================================================================
# Pair features for the classifiers (C5, C6)
# =============================================================================
def build_features(pairs, S):
    """Per (JD, CV) pair: [cos_tfidf, cos_w2v, skill_coverage, skill_jaccard,
    JD*CV (element-wise), |JD-CV|] - document embeddings + skill features."""
    j, i = pairs.jd_idx.values, pairs.cv_idx.values
    scal = np.column_stack([S["tfidf"][j, i], S["w2v"][j, i], S["skill"][j, i], S["skill_jaccard"][j, i]])
    Ejd, Ecv = S["E_jd"][j], S["E_cv"][i]
    return np.hstack([scal, Ejd * Ecv, np.abs(Ejd - Ecv)]).astype(np.float64)


def split_xy(pairs, X):
    out = {}
    for s in ("train", "val", "test"):
        m = (pairs.split == s).values
        out[s] = (X[m], pairs.label.values[m])
    return out


# =============================================================================
# C5 - SVM from scratch
# =============================================================================
def stage_c5(D):
    log("C5: SVM hyper-parameter search on validation")
    (Xtr, ytr), (Xva, yva), (Xte, yte) = D["train"], D["val"], D["test"]
    grid = []
    for lr in (0.0003, 0.001, 0.01, 0.1):
        for lam in (0.0, 1e-4, 1e-3, 1e-2):
            m = LinearSVM(lr=lr, lam=lam, epochs=80).fit(Xtr, ytr, Xva, yva)
            for ep in (5, 10, 20, 40, 80):
                grid.append({"lr": lr, "lambda": lam, "epochs": ep,
                             "val_macro_f1": round(m.history["val_f1"][ep - 1], 4)})
    grid = pd.DataFrame(grid)
    grid.to_csv(R / "c5_svm_grid.csv", index=False)
    b = grid.sort_values(["val_macro_f1", "epochs"], ascending=[False, True]).iloc[0]
    best = {"lr": float(b.lr), "lam": float(b["lambda"]), "epochs": int(b.epochs)}
    log(f"C5: best {best} val F1 {b.val_macro_f1}")

    svm = LinearSVM(**best).fit(Xtr, ytr, Xva, yva)
    res = {"best_hparams": best, "test": r4(metrics.classification_report(yte, svm.predict(Xte))),
           "train_time_s": round(svm.train_time, 2)}

    # learning-rate and regularisation experiments
    exps = {
        f"lr too high (10)": dict(lr=10.0, lam=best["lam"]),
        f"lr chosen ({best['lr']})": dict(lr=best["lr"], lam=best["lam"]),
        f"lr too low (1e-5)": dict(lr=1e-5, lam=best["lam"]),
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, kw in exps.items():
        m = LinearSVM(epochs=40, **kw).fit(Xtr, ytr, Xva, yva)
        axes[0].plot(range(1, 41), m.history["train_loss"], label=name)
        res.setdefault("lr_experiments", {})[name] = {
            "final_train_loss": round(m.history["train_loss"][-1], 4),
            "val_macro_f1": round(m.history["val_f1"][-1], 4)}
    axes[0].set_yscale("log"); axes[0].set_xlabel("epoch"); axes[0].set_ylabel("training objective")
    axes[0].set_title("SVM: effect of learning rate"); axes[0].legend()
    for lam in (0.0, best["lam"], 1.0):
        m = LinearSVM(lr=best["lr"], lam=lam, epochs=40).fit(Xtr, ytr, Xva, yva)
        axes[1].plot(range(1, 41), m.history["val_f1"], label=f"lambda={lam}")
        res.setdefault("lambda_experiments", {})[str(lam)] = {
            "w_norm": round(m.history["w_norm"][-1], 3),
            "train_f1": round(metrics.classification_report(ytr, m.predict(Xtr))["macro_f1"], 4),
            "val_macro_f1": round(m.history["val_f1"][-1], 4)}
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("validation macro-F1")
    axes[1].set_title("SVM: effect of regularisation"); axes[1].legend()
    fig.tight_layout(); fig.savefig(F / "c5_svm_lr_lambda.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(svm.history["train_loss"], label="train objective")
    ax.plot(svm.history["val_loss"], label="validation objective")
    ax.set_xlabel("epoch"); ax.set_ylabel("regularised hinge loss"); ax.set_title("SVM loss curve (chosen settings)")
    ax.legend(); fig.tight_layout(); fig.savefig(F / "c5_svm_loss_curve.png", dpi=150); plt.close(fig)

    # sklearn sanity check: same objective => C = 1 / (lambda * n)
    lam = best["lam"] if best["lam"] > 0 else 1e-4
    C = 1.0 / (lam * len(ytr))
    t0 = time.perf_counter()
    sk = LinearSVC(C=C, loss="hinge", class_weight="balanced", max_iter=20000,
                   random_state=config.SEED).fit(Xtr, ytr)
    sk_time = time.perf_counter() - t0
    cos_w = float(np.dot(sk.coef_[0], svm.w) / (np.linalg.norm(sk.coef_[0]) * np.linalg.norm(svm.w) + 1e-12))
    res["sklearn_linearsvc"] = {"C": C, "test": r4(metrics.classification_report(yte, sk.predict(Xte))),
                                "train_time_s": round(sk_time, 2),
                                "cosine(w_ours, w_sklearn)": round(cos_w, 3),
                                "agreement_on_test": round(float(np.mean(sk.predict(Xte) == svm.predict(Xte))), 4)}

    # L1 vs L2 (sklearn allowed for the L1 comparison)
    l1l2 = {}
    for pen in ("l1", "l2"):
        mdl = LinearSVC(C=0.05, penalty=pen, loss="squared_hinge", dual=False,
                        class_weight="balanced", max_iter=20000, random_state=config.SEED).fit(Xtr, ytr)
        l1l2[pen] = {"nonzero_weights": int(np.sum(np.abs(mdl.coef_) > 1e-6)),
                     "n_features": int(mdl.coef_.shape[1]),
                     "test": r4(metrics.classification_report(yte, mdl.predict(Xte)))}
    res["l1_vs_l2"] = l1l2
    dump(res, "c5_svm.json")
    return svm, res


# =============================================================================
# C6 - neural network + comparison with the SVM
# =============================================================================
def stage_c6(D, D_raw, svm_best):
    log("C6: neural network")
    (Xtr, ytr), (Xva, yva), (Xte, yte) = D["train"], D["val"], D["test"]
    grid = []
    for hidden in (32, 128):
        for lr in (1e-3, 1e-2):
            m = NNClassifier(hidden=hidden, lr=lr).fit(Xtr, ytr, Xva, yva)
            grid.append({"hidden": hidden, "lr": lr, "best_epoch": m.best_epoch,
                         "val_macro_f1": round(metrics.classification_report(yva, m.predict(Xva))["macro_f1"], 4)})
    grid = pd.DataFrame(grid); grid.to_csv(R / "c6_nn_grid.csv", index=False)
    b = grid.sort_values("val_macro_f1", ascending=False).iloc[0]
    best = {"hidden": int(b.hidden), "lr": float(b.lr)}
    nn_model = NNClassifier(**best).fit(Xtr, ytr, Xva, yva)
    res = {"best_hparams": best, "best_epoch": nn_model.best_epoch,
           "test": r4(metrics.classification_report(yte, nn_model.predict(Xte))),
           "train_time_s": round(nn_model.train_time, 2)}
    log(f"C6: best {best}, test {res['test']['macro_f1']}")

    # overfitting: train vs validation loss per epoch without early stopping
    long = NNClassifier(**best, epochs=80, patience=10_000).fit(Xtr, ytr, Xva, yva)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(long.history["train_loss"], label="train loss")
    ax.plot(long.history["val_loss"], label="validation loss")
    ax.axvline(nn_model.best_epoch - 1, color="k", ls="--", label="early-stopping epoch")
    ax.set_xlabel("epoch"); ax.set_ylabel("weighted BCE"); ax.set_title("NN: overfitting without early stopping")
    ax.legend(); fig.tight_layout(); fig.savefig(F / "c6_nn_loss_curve.png", dpi=150); plt.close(fig)

    # feature-scaling sensitivity: train both models on unscaled features
    (Rtr, _), (Rva, _), (Rte, _) = D_raw["train"], D_raw["val"], D_raw["test"]
    svm_raw = LinearSVM(**svm_best["best_hparams"]).fit(Rtr, ytr)
    nn_raw = NNClassifier(**best).fit(Rtr, ytr, Rva, yva)
    res["scaling_sensitivity"] = {
        "svm_scaled_f1": res_svm_f1(svm_best),
        "svm_unscaled_f1": round(metrics.classification_report(yte, svm_raw.predict(Rte))["macro_f1"], 4),
        "nn_scaled_f1": res["test"]["macro_f1"],
        "nn_unscaled_f1": round(metrics.classification_report(yte, nn_raw.predict(Rte))["macro_f1"], 4)}

    # learning curves: macro-F1 vs training-set size, both models
    rng = np.random.default_rng(config.SEED)
    fracs = [0.05, 0.1, 0.25, 0.5, 1.0]
    lc = {"svm": {"train": [], "val": []}, "nn": {"train": [], "val": []}}
    for f in fracs:
        idx = rng.permutation(len(ytr))[: max(50, int(f * len(ytr)))]
        s = LinearSVM(**svm_best["best_hparams"]).fit(Xtr[idx], ytr[idx])
        n = NNClassifier(**best).fit(Xtr[idx], ytr[idx], Xva, yva)
        for name, mdl in (("svm", s), ("nn", n)):
            lc[name]["train"].append(metrics.classification_report(ytr[idx], mdl.predict(Xtr[idx]))["macro_f1"])
            lc[name]["val"].append(metrics.classification_report(yva, mdl.predict(Xva))["macro_f1"])
    res["learning_curves"] = {"fractions": fracs, **lc}
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, c in (("svm", "#4C72B0"), ("nn", "#DD8452")):
        ax.plot(fracs, lc[name]["train"], c=c, ls="--", marker="o", label=f"{name.upper()} train")
        ax.plot(fracs, lc[name]["val"], c=c, marker="o", label=f"{name.upper()} validation")
    ax.set_xscale("log"); ax.set_xlabel("fraction of training pairs"); ax.set_ylabel("macro-F1")
    ax.set_title("Learning curves"); ax.legend(); fig.tight_layout()
    fig.savefig(F / "c6_learning_curves.png", dpi=150); plt.close(fig)

    res["comparison"] = pd.DataFrame([
        {"model": "Linear SVM (scratch)", **{k: svm_best["test"][k] for k in ("accuracy", "macro_f1")},
         "train_time_s": svm_best["train_time_s"]},
        {"model": "Feed-forward NN", **{k: res["test"][k] for k in ("accuracy", "macro_f1")},
         "train_time_s": res["train_time_s"]},
    ]).to_dict("records")
    dump(res, "c6_nn.json")
    return nn_model, res


def res_svm_f1(svm_res):
    return svm_res["test"]["macro_f1"]


# =============================================================================
# C7 - sentiment
# =============================================================================
def plot_cm(cm, title, path):
    fig, ax = plt.subplots(figsize=(3.4, 3))
    ax.imshow(cm, cmap="Blues")
    for (r, c), v in np.ndenumerate(cm):
        ax.text(c, r, str(v), ha="center", va="center")
    ax.set_xticks([0, 1], ["neg", "pos"]); ax.set_yticks([0, 1], ["neg", "pos"])
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title, fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def confusion(y, p):
    return np.array([[np.sum((y == a) & (p == b)) for b in (0, 1)] for a in (0, 1)])


def stage_c7(kv_cv):
    log("C7: sentiment analysis")
    fb = pd.read_csv(config.FEEDBACK_CSV)
    y = (fb.label == "positive").astype(int).values
    idx = np.arange(len(fb))
    tr, rest = train_test_split(idx, test_size=0.3, stratify=y, random_state=config.SEED)
    va, te = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=config.SEED)
    res = {"n": int(len(fb)), "class_balance": fb.label.value_counts().to_dict(),
           "split_sizes": {"train": len(tr), "val": len(va), "test": len(te)}, "runs": {}}

    feats, vecs = {}, {}
    for neg in (True, False):
        toks = [sentiment.tokenize_sentiment(t, negation=neg) for t in fb.text]
        vec = TfidfVectorizer(analyzer=rep._identity, ngram_range=(1, 1), min_df=1, sublinear_tf=True)
        # unigrams + bigrams built manually so the analyzer stays a pure function
        toks_bi = [t + [f"{a}_{b}" for a, b in zip(t, t[1:])] for t in toks]
        vec.fit([toks_bi[i] for i in tr])
        feats[f"tfidf{'_neg' if neg else '_noneg'}"] = vec.transform(toks_bi).toarray()
        vecs[f"tfidf{'_neg' if neg else '_noneg'}"] = vec
        if neg:
            Xw, oov = sentiment.embed_sentiment(toks, kv_cv)
            feats["w2v_cv_corpus"] = Xw
            res["w2v_oov_rate_on_feedback"] = round(oov, 4)
    res["example_negation_tokens"] = sentiment.tokenize_sentiment(
        "Not happy, I never heard back but the recruiter wasn't rude.")

    deploy = None   # model used by flag_feedback.py: best on *validation*
    for fname, X in feats.items():
        sc = StandardScaler().fit(X[tr])
        Xs = sc.transform(X)
        for mname in ("svm", "nn"):
            if mname == "svm":
                best = None
                for lr in (0.001, 0.01, 0.1):
                    for lam in (1e-4, 1e-3, 1e-2, 1e-1):
                        m = LinearSVM(lr=lr, lam=lam, epochs=50, batch_size=16).fit(Xs[tr], y[tr])
                        f = metrics.classification_report(y[va], m.predict(Xs[va]))["macro_f1"]
                        if best is None or f > best[0]:
                            best = (f, m, {"lr": lr, "lam": lam})
            else:
                best = None
                for hidden in (16, 64):
                    m = NNClassifier(hidden=hidden, lr=1e-3, epochs=200, batch_size=16,
                                     patience=15, dropout=0.3).fit(Xs[tr], y[tr], Xs[va], y[va])
                    f = metrics.classification_report(y[va], m.predict(Xs[va]))["macro_f1"]
                    if best is None or f > best[0]:
                        best = (f, m, {"hidden": hidden})
            _, model, hp = best
            if fname != "tfidf_noneg" and (deploy is None or best[0] > deploy["val_macro_f1"]):
                deploy = {"features": fname, "model_type": mname, "val_macro_f1": best[0],
                          "scaler": sc, "vectorizer": vecs.get(fname), "hparams": hp}
                if mname == "svm":
                    deploy.update(svm_w=model.w, svm_b=model.b)
                else:
                    deploy.update(nn_state=model.model.state_dict(), n_features=X.shape[1])
            pred = model.predict(Xs[te])
            rep_ = metrics.classification_report(y[te], pred)
            cm = confusion(y[te], pred)
            key = f"{mname}_{fname}"
            res["runs"][key] = {"hparams": hp, "val_macro_f1": round(best[0], 4),
                                "test": r4(rep_), "confusion_matrix[[TN,FP],[FN,TP]]": cm.tolist()}
            if fname != "tfidf_noneg":
                plot_cm(cm, f"{mname.upper()} + {fname}\nmacro-F1 {rep_['macro_f1']:.3f}",
                        F / f"c7_cm_{key}.png")
            # misclassified examples for discussion
            wrong = te[pred != y[te]]
            res["runs"][key]["errors"] = fb.text.values[wrong][:8].tolist()
    table = pd.DataFrame([{"run": k, "macro_f1": v["test"]["macro_f1"], "accuracy": v["test"]["accuracy"]}
                          for k, v in res["runs"].items()])
    table.to_csv(R / "c7_sentiment_test.csv", index=False)
    res["deployed_model"] = {k: deploy[k] for k in ("features", "model_type", "val_macro_f1", "hparams")}
    with open(A / "sentiment_model.pkl", "wb") as f:
        pickle.dump(deploy, f)
    dump(res, "c7_sentiment.json")
    log("C7: done")
    return table


# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="small word2vec grid for a quick check")
    args = ap.parse_args()
    config.set_seed()
    t_start = time.time()

    cvs, jds, pairs = stage_c1()
    tfidf, w2v, weighted, _ = stage_c2(cvs, jds, fast=args.fast)
    cv_sk, jd_sk, thr = stage_c3(cvs, jds)
    S = pair_scores(cvs, jds, tfidf, w2v.wv, weighted, cv_sk, jd_sk)
    rank_table, best_alpha, sem_final = stage_c4(cvs, jds, S)

    log("Building pair features for classifiers")
    X = build_features(pairs, S)
    D_raw = split_xy(pairs, X)
    scaler = StandardScaler().fit(D_raw["train"][0])
    D = split_xy(pairs, scaler.transform(X))
    config.set_seed()
    svm, svm_res = stage_c5(D)
    config.set_seed()
    nn_model, nn_res = stage_c6(D, D_raw, svm_res)
    config.set_seed()
    sent_table = stage_c7(w2v.wv)

    # artefacts for rank.py
    cvs[["ID", "Category", "split", "title", "tokens", "skills", "text"]].to_pickle(A / "cvs.pkl")
    with open(A / "models.pkl", "wb") as f:
        pickle.dump({"scaler": scaler, "svm_w": svm.w, "svm_b": svm.b,
                     "nn_state": nn_model.model.state_dict(), "nn_hparams": nn_res["best_hparams"],
                     "n_features": X.shape[1], "alpha": best_alpha, "semantic": sem_final,
                     "weighted_pooling": weighted, "skill_threshold": thr}, f)

    # human-readable summary
    with open(R / "summary.md", "w") as f:
        f.write(f"# Results summary (seed {config.SEED})\n\n")
        f.write("## C4 ranking on test candidates\n\n" + md_table(rank_table) + "\n\n")
        f.write("## C5/C6 shortlist classification (test pairs)\n\n")
        f.write(md_table(pd.DataFrame(nn_res["comparison"])) + "\n\n")
        f.write(f"sklearn LinearSVC: {svm_res['sklearn_linearsvc']['test']['macro_f1']} macro-F1\n\n")
        f.write("## C7 sentiment (test)\n\n" + md_table(sent_table) + "\n\n")
        f.write(f"Total runtime: {(time.time() - t_start) / 60:.1f} min\n")
    with open(R / "run_log.txt", "w") as f:
        f.write("\n".join(LOG))
    log(f"Finished in {(time.time() - t_start) / 60:.1f} min. See results/summary.md")


if __name__ == "__main__":
    main()
