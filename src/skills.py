"""C3 - Skill extraction and matching with string similarity.

Pipeline for one document:
1. Normalise text (lower-case, unify separators) and generate word n-grams
   (n = 1..4) as candidate skill mentions. For the CV's "skills" section the
   comma/line separated items are also used as candidates.
2. Exact alias lookup in the lexicon (handles abbreviations and known
   variants, e.g. sklearn -> scikit-learn, py -> python, MySQL -> sql).
3. Fuzzy fallback for candidates from the skills section only: the
   candidate is compared to every alias that shares a character trigram
   (blocking) using three similarity measures implemented below; it is
   accepted if the hybrid score >= THRESHOLD.

Similarity measures (all in [0, 1]):
* levenshtein_ratio   = 1 - edit_distance / max(len_a, len_b)
* trigram_jaccard     = |T(a) & T(b)| / |T(a) | T(b)|, T = padded char trigrams
* token_set_ratio     = fuzzy ratio on the sorted token intersection /
                        remainders (word-order and duplicate insensitive)
"""
from __future__ import annotations

import json
import re
from functools import lru_cache

import numpy as np

from . import config

THRESHOLD = 0.70  # tuned on the dev half of the labelled pairs (results/skill_matcher.json)


# --------------------------------------------------------------------------
# String similarity measures
# --------------------------------------------------------------------------
def levenshtein(a: str, b: str) -> int:
    """Classic dynamic-programming edit distance (insert/delete/substitute = 1)."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def levenshtein_ratio(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    return 1.0 - levenshtein(a, b) / max(len(a), len(b))


def char_trigrams(s: str) -> set[str]:
    s = f"  {s} "
    return {s[i:i + 3] for i in range(len(s) - 2)}


def trigram_jaccard(a: str, b: str) -> float:
    A, B = char_trigrams(a), char_trigrams(b)
    return len(A & B) / len(A | B) if A | B else 0.0


def token_set_ratio(a: str, b: str) -> float:
    """Same idea as fuzzywuzzy's token_set_ratio, implemented from scratch."""
    ta, tb = set(a.split()), set(b.split())
    inter = " ".join(sorted(ta & tb))
    ra = " ".join(sorted(ta - tb))
    rb = " ".join(sorted(tb - ta))
    s1 = inter
    s2 = (inter + " " + ra).strip()
    s3 = (inter + " " + rb).strip()
    cands = [levenshtein_ratio(s2, s3)]
    if inter:
        cands += [levenshtein_ratio(s1, s2), levenshtein_ratio(s1, s3)]
    return max(cands)


MEASURES = {
    "levenshtein": levenshtein_ratio,
    "trigram_jaccard": trigram_jaccard,
    "token_set": token_set_ratio,
}


def hybrid_similarity(a: str, b: str) -> float:
    """Average of the three measures - each one fails differently, so the
    mean is more robust than any single measure."""
    return float(np.mean([f(a, b) for f in MEASURES.values()]))


# --------------------------------------------------------------------------
# Normalisation
# --------------------------------------------------------------------------
_NORM_SUBS = [
    (re.compile(r"[–—_]"), " "),
    (re.compile(r"\s+"), " "),
]


def normalise_mention(s: str) -> str:
    s = s.lower().strip(" .,;:()[]-*•")
    for pat, rep in _NORM_SUBS:
        s = pat.sub(rep, s)
    return s.strip()


def compact(s: str) -> str:
    """Remove separators so 'Hyper V', 'hyper-v' and 'H.A.C.C.P' collapse."""
    return re.sub(r"[^a-z0-9+#]", "", s.lower())


def strip_version(s: str) -> str:
    """'python3' -> 'python', 'windows 10' -> 'windows', 'html5' -> 'html'."""
    return re.sub(r"(?<=[a-z])\s?\d+(\.\d+)*$", "", s).strip()


# --------------------------------------------------------------------------
# Matcher
# --------------------------------------------------------------------------
class SkillMatcher:
    def __init__(self, lexicon_path=config.SKILL_DIR / "skill_lexicon.json",
                 threshold: float = THRESHOLD, measure: str = "hybrid"):
        self.lexicon: dict[str, list[str]] = json.loads(open(lexicon_path).read())
        self.alias2skill: dict[str, str] = {}
        for skill, aliases in self.lexicon.items():
            for a in [skill] + aliases:
                self.alias2skill[normalise_mention(a)] = skill
        self.compact2skill = {compact(a): sk for a, sk in self.alias2skill.items() if len(compact(a)) >= 3}
        self.threshold = threshold
        self.sim = hybrid_similarity if measure == "hybrid" else MEASURES[measure]
        # trigram -> aliases index used for blocking in fuzzy matching
        self.tri_index: dict[str, set[str]] = {}
        for a in self.alias2skill:
            for t in char_trigrams(a):
                self.tri_index.setdefault(t, set()).add(a)
        self.max_n = max(len(a.split()) for a in self.alias2skill)

    # ---- single mention -> canonical skill (or None)
    @lru_cache(maxsize=500_000)
    def canonicalise(self, mention: str, fuzzy: bool = True):
        m = normalise_mention(mention)
        if not m:
            return None
        if m in self.alias2skill:
            return self.alias2skill[m]
        mv = strip_version(m)
        if mv in self.alias2skill:
            return self.alias2skill[mv]
        if compact(m) in self.compact2skill:
            return self.compact2skill[compact(m)]
        # containment: a multi-word mention whose longest known sub-phrase is an alias
        words = m.split()
        for n in range(len(words) - 1, 0, -1):
            hits = {self.alias2skill[" ".join(words[i:i + n])]
                    for i in range(len(words) - n + 1)
                    if " ".join(words[i:i + n]) in self.alias2skill}
            if len(hits) == 1:
                return hits.pop()
            if hits:
                break
        if not fuzzy or len(m) < 4 or len(m.split()) > self.max_n + 1:
            return None
        cands = set()
        for t in char_trigrams(m):
            cands |= self.tri_index.get(t, set())
        best, best_s = None, 0.0
        for a in cands:
            if abs(len(a) - len(m)) > max(3, 0.5 * len(m)):
                continue
            s = self.sim(m, a)
            if s > best_s:
                best, best_s = a, s
        if best is not None and best_s >= self.threshold:
            return self.alias2skill[best]
        return None

    def same_skill(self, a: str, b: str) -> bool:
        """Decision used for the labelled pair evaluation."""
        ca, cb = self.canonicalise(a), self.canonicalise(b)
        if ca is not None and cb is not None:
            return ca == cb
        return self.sim(normalise_mention(a), normalise_mention(b)) >= self.threshold

    # ---- document -> set of canonical skills
    def extract(self, text: str, skills_section: str = "") -> set[str]:
        found = set()
        toks = re.findall(r"[a-z0-9][a-z0-9+#./&\-]*", text.lower())
        toks = [t.strip(".") for t in toks]
        for n in range(1, self.max_n + 1):
            for i in range(len(toks) - n + 1):
                g = " ".join(toks[i:i + n])
                s = self.alias2skill.get(g) or self.alias2skill.get(strip_version(g))
                if s:
                    found.add(s)
        # fuzzy matching on itemised skills (short phrases, typos, variants)
        for item in re.split(r"[,\n;|•/]", skills_section):
            item = normalise_mention(item)
            if 2 <= len(item) <= 40:
                s = self.canonicalise(item)
                if s:
                    found.add(s)
        return found


def skill_scores(jd_skills: set[str], cv_skills: set[str]) -> tuple[float, float]:
    """coverage = share of JD skills present in CV (recall of requirements);
    jaccard   = overlap of the two skill sets."""
    if not jd_skills:
        return 0.0, 0.0
    inter = len(jd_skills & cv_skills)
    return inter / len(jd_skills), inter / len(jd_skills | cv_skills)


# --------------------------------------------------------------------------
# Evaluation on hand-labelled pairs
# --------------------------------------------------------------------------
def _prf(y, p):
    y, p = np.asarray(y), np.asarray(p)
    tp = int(((p == 1) & (y == 1)).sum())
    fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3),
            "tp": tp, "fp": fp, "fn": fn}


def tune_threshold(pairs_df, grid=(0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9)):
    """Pick the fuzzy threshold of the full matcher that maximises F1 on a
    *dev* half of the labelled pairs; report on the held-out half."""
    from sklearn.model_selection import train_test_split
    dev, test = train_test_split(pairs_df, test_size=0.5, stratify=pairs_df.label,
                                 random_state=config.SEED)
    scores = {}
    for t in grid:
        m = SkillMatcher(threshold=t)
        pred = [int(m.same_skill(a, b)) for a, b in zip(dev.mention_a, dev.mention_b)]
        scores[t] = _prf(dev.label.values, pred)
    best = max(grid, key=lambda t: (scores[t]["f1"], t))
    m = SkillMatcher(threshold=best)
    pred = [int(m.same_skill(a, b)) for a, b in zip(test.mention_a, test.mention_b)]
    return best, {"dev_sweep": {str(k): v for k, v in scores.items()},
                  "chosen_threshold": best, "test_half": _prf(test.label.values, pred)}


def evaluate_pairs(pairs_df, thresholds=(0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)):
    """Returns (summary dict, per-pair dataframe).

    * raw measures: similarity(normalised a, normalised b) >= t
      (string similarity alone, no lexicon)
    * full matcher: lexicon aliases + version stripping + hybrid fuzzy fallback
    """
    a = [normalise_mention(x) for x in pairs_df.mention_a]
    b = [normalise_mention(x) for x in pairs_df.mention_b]
    y = pairs_df.label.values
    out = {"n_pairs": int(len(y)), "n_positive": int(y.sum()), "raw_measures": {}}
    df = pairs_df.copy()
    for name, f in list(MEASURES.items()) + [("hybrid", hybrid_similarity)]:
        sims = np.array([f(x, z) for x, z in zip(a, b)])
        df[f"sim_{name}"] = sims.round(3)
        out["raw_measures"][name] = {str(t): _prf(y, (sims >= t).astype(int)) for t in thresholds}
    best_t, tuning = tune_threshold(pairs_df)
    out["threshold_tuning"] = tuning
    matcher = SkillMatcher(threshold=best_t)
    pred = np.array([int(matcher.same_skill(x, z)) for x, z in zip(pairs_df.mention_a, pairs_df.mention_b)])
    df["pred_matcher"] = pred
    out["full_matcher"] = _prf(y, pred)
    out["full_matcher_threshold"] = matcher.threshold
    df["error"] = np.where(pred == y, "", np.where(pred == 1, "FP", "FN"))
    return out, df
