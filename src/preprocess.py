"""C1 - Data preparation.

* Reads each CV from its PDF file (pypdf text extraction); the job category
  is the name of the folder the PDF sits in.
* Splits the extracted text into structured sections (summary, skills,
  experience, education, other) by detecting section-heading lines
  (e.g. "Skills", "Work History", "Education and Training").
* Cleans, tokenises, normalises and lemmatises text.
* Removes residual personal-data placeholders (e.g. "Company Name",
  "City, State") and any e-mail / phone / URL patterns as an extra
  anonymisation safeguard.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

from . import config

# --------------------------------------------------------------------------
# NLTK resources (downloaded once; see README)
# --------------------------------------------------------------------------
import nltk


def _ensure_nltk() -> None:
    for pkg, path in [("wordnet", "corpora/wordnet"),
                      ("omw-1.4", "corpora/omw-1.4"),
                      ("stopwords", "corpora/stopwords")]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)


_ensure_nltk()
from nltk.corpus import stopwords, wordnet  # noqa: E402
from nltk.stem import WordNetLemmatizer  # noqa: E402

_LEMMATIZER = WordNetLemmatizer()
STOPWORDS = set(stopwords.words("english")) | {
    # template / anonymisation artefacts that carry no signal
    "company", "name", "city", "state", "current", "present", "month", "year",
    "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "sept",
    "oct", "nov", "dec", "january", "february", "march", "april", "june",
    "july", "august", "september", "october", "november", "december",
}
# words that look like stopwords but matter for negation (used in C7)
NEGATIONS = {"not", "no", "never", "nor", "n't", "cannot", "without", "hardly"}

# --------------------------------------------------------------------------
# PDF reading and section parsing
# --------------------------------------------------------------------------
# Heading line (lower-cased) -> structured field. Built from the most frequent
# short title-case lines in the corpus (see decision log).
HEADINGS = {
    "summary": ["summary", "professional summary", "executive summary", "profile",
                "professional profile", "executive profile", "career overview", "career focus",
                "objective", "career objective", "summary of qualifications", "qualifications summary"],
    "skills": ["skills", "highlights", "skill highlights", "core qualifications", "technical skills",
               "computer skills", "summary of skills", "core strengths", "qualifications",
               "areas of expertise", "key skills", "skills summary", "core competencies"],
    "experience": ["experience", "professional experience", "work history", "work experience",
                   "relevant experience", "employment history", "military experience",
                   "experience and accomplishments", "professional history"],
    "education": ["education", "education and training", "educational background",
                  "certifications", "certification", "licenses", "licenses and certifications",
                  "training", "education and certifications"],
    "other": ["accomplishments", "core accomplishments", "additional information", "languages",
              "interests", "professional affiliations", "affiliations", "personal information",
              "activities and honors", "presentations", "publications", "awards", "volunteer work",
              "community service", "references"],
}
HEADING2FIELD = {h: f for f, hs in HEADINGS.items() for h in hs}


def read_pdf(path) -> str:
    """Extract plain text from a PDF, page by page (pypdf keeps line breaks)."""
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def split_sections(text: str) -> dict[str, str]:
    """Return {title, summary, skills, experience, education, other}.

    A line is a heading if, after stripping, it exactly matches a known
    heading (case-insensitive). Text before the first heading is the title
    line (the candidate's job title; names are blank in this dataset).
    """
    out = {k: [] for k in ("title", "summary", "skills", "experience", "education", "other")}
    # PDF extraction wraps long lines: a line starting in lower case continues the previous one
    def is_heading(line):
        key = re.sub(r"[^a-z ]", "", line.strip().lower()).strip()
        return key in HEADING2FIELD and len(line.strip()) < 45

    lines = []
    for line in text.split("\n"):
        if (lines and line[:1].islower() and not is_heading(lines[-1])
                and not lines[-1].rstrip().endswith((",", ";", ":"))):
            lines[-1] = lines[-1].rstrip() + " " + line.strip()
        else:
            lines.append(line)
    current = "title"
    for line in lines:
        if is_heading(line):
            current = HEADING2FIELD[re.sub(r"[^a-z ]", "", line.strip().lower()).strip()]
            continue
        if line.strip():
            out[current].append(line.strip())
    return {k: "\n".join(v) for k, v in out.items()}


# --------------------------------------------------------------------------
# Cleaning / normalisation / tokenisation / lemmatisation
# --------------------------------------------------------------------------
_PII_PATTERNS = [
    (re.compile(r"\S+@\S+\.\S+"), " "),                         # e-mail
    (re.compile(r"(https?://|www\.)\S+"), " "),                  # URLs
    (re.compile(r"\+?\d[\d\-\s().]{7,}\d"), " "),               # phone-like
    (re.compile(r"\bCompany Name\b|\bCity\s*,\s*State\b", re.I), " "),
]
# Keep technical tokens such as c++, c#, .net, node.js, scikit-learn
_TOKEN_RE = re.compile(r"pl/sql|ci/cd|[a-z][a-z0-9]*(?:[+#]+|(?:[.\-][a-z0-9]+)+)?|\.net")


def anonymise(text: str) -> str:
    for pat, rep in _PII_PATTERNS:
        text = pat.sub(rep, text)
    return text


def normalise(text: str) -> str:
    text = anonymise(text)
    text = text.lower()
    text = text.replace("’", "'").replace("－", " ")
    return text


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(normalise(text))


# Technical terms that WordNet would damage (e.g. 'sas' -> 'sa', 'pandas' -> 'panda')
PROTECTED = {"sas", "pandas", "aws", "ios", "jenkins", "kubernetes", "analytics",
             "windows", "excel", "ms", "cs", "os", "gis", "hris", "hvac", "vmware",
             "data", "ads", "mas", "dos", "js", "sharepoint", "keras", "numpy", "spss",
             "sous", "hours", "basics"}


@lru_cache(maxsize=200_000)
def lemmatize(token: str) -> str:
    """WordNet lemma: noun first, verb only for non-nouns (e.g. 'managed'->'manage').

    Technical tokens containing digits or symbols are left unchanged so that
    'python3' or 'c++' are not damaged.
    """
    if not token.isalpha() or token in PROTECTED:
        return token
    lemma = _LEMMATIZER.lemmatize(token, "n")
    # only fall back to the verb lemma if the word is not a known noun:
    # 'managed' -> 'manage', but 'accounting'/'nursing'/'engineering' stay nouns
    if lemma == token and not wordnet.synsets(token, pos="n"):
        lemma = _LEMMATIZER.lemmatize(token, "v")
    return lemma


def preprocess(text: str, remove_stop: bool = True, keep_negation: bool = False) -> list[str]:
    """Full pipeline: normalise -> tokenise -> stopword removal -> lemmatise."""
    toks = tokenize(text)
    out = []
    for t in toks:
        if remove_stop and t in STOPWORDS and not (keep_negation and t in NEGATIONS):
            continue
        if len(t) < 2 and t not in {"c", "r"}:   # keep single-letter languages C / R
            continue
        out.append(lemmatize(t))
    return out


# --------------------------------------------------------------------------
# Corpus loading
# --------------------------------------------------------------------------
def load_cvs(pdf_dir=config.RAW_PDF_DIR, cache=True) -> pd.DataFrame:
    """Read every <CATEGORY>/<ID>.pdf, split sections, clean, tokenise.

    PDF extraction takes a few minutes, so the raw text is cached in
    artifacts/pdf_text_cache.pkl (delete it to force re-extraction).
    """
    import pickle
    files = sorted(Path(pdf_dir).glob("*/*.pdf"))
    if not files:
        raise FileNotFoundError(
            f"No PDFs found in {pdf_dir}. Unzip the Kaggle archive and copy its "
            "data/data/<CATEGORY>/ folders into data/raw/resumes/ (see README).")
    cache_path = config.ARTIFACTS / "pdf_text_cache.pkl"
    texts = {}
    if cache and cache_path.exists():
        texts = pickle.loads(cache_path.read_bytes())
    missing = [f for f in files if f"{f.parent.name}/{f.name}" not in texts]
    for i, f in enumerate(missing, 1):
        texts[f"{f.parent.name}/{f.name}"] = read_pdf(f)
        if i % 250 == 0:
            print(f"  extracted {i}/{len(missing)} PDFs", flush=True)
    if missing and cache:
        cache_path.write_bytes(pickle.dumps(texts))
    df = pd.DataFrame({"ID": [f.stem for f in files],
                       "Category": [f.parent.name for f in files],
                       "raw_text": [texts[f"{f.parent.name}/{f.name}"] for f in files]})
    n_raw = len(df)
    df = df[df["raw_text"].str.split().str.len() >= 50]          # drop empty/near-empty CVs
    df = df.drop_duplicates(subset=["raw_text"]).reset_index(drop=True)
    sections = pd.DataFrame(list(df["raw_text"].apply(split_sections)))
    df = pd.concat([df[["ID", "Category", "raw_text"]], sections], axis=1)
    df["text"] = df["raw_text"].apply(anonymise)
    df["tokens"] = df["text"].apply(preprocess)
    df["skill_tokens"] = df["skills"].apply(preprocess)
    df.attrs["n_raw"] = n_raw
    return df.drop(columns=["raw_text"])


def load_jds(jd_dir=config.JD_DIR) -> pd.DataFrame:
    rows = []
    for jd_id, cat in config.JD_CATEGORY.items():
        text = (jd_dir / f"{jd_id}.txt").read_text(encoding="utf-8")
        rows.append({"jd_id": jd_id, "Category": cat, "text": text,
                     "tokens": preprocess(text)})
    return pd.DataFrame(rows)
