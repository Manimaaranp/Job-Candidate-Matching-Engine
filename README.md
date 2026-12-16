# Job–Candidate Matching Engine 

An end-to-end NLP pipeline that, given a job description (JD), ranks candidate CVs, explains each ranking
with a score breakdown, and flags negative candidate feedback. It uses only the methods from the module:
TF-IDF, self-trained word2vec, string similarity, a from-scratch linear SVM and a feed-forward neural network.
No pre-trained transformer or LLM embeddings are used anywhere.

| Component | Where |
|---|---|
| C1 Data preparation, candidate-level split, corpus statistics | `src/preprocess.py`, `src/data.py` |
| C2 TF-IDF vs word2vec (CBOW / skip-gram, 2 dims x 2 windows), mean vs TF-IDF-weighted pooling, OOV handling | `src/representations.py` |
| C3 Skill lexicon and matcher (Levenshtein, char-trigram Jaccard, token-set ratio), 133 labelled pairs | `src/skills.py`, `data/skills/` |
| C4 Cosine ranking, score fusion, P@k / R@k / MAP / NDCG@10 / MRR, top-10 error analysis | `run_all.py` (`stage_c4`), `src/metrics.py` |
| C5 Linear SVM from scratch (hinge + L2, mini-batch subgradient descent) | `src/svm.py` |
| C6 Feed-forward neural network (PyTorch) | `src/nn.py` |
| C7 Sentiment of candidate feedback (SVM and NN, TF-IDF and word2vec) | `src/sentiment.py`, `data/feedback/` |
| C8 Demo: ranked shortlist with score breakdown and a "why" line per candidate; negative-feedback flagging | `rank.py`, `flag_feedback.py`, `demo.ipynb` |

## 1. Setup (clean machine)

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Tested with Python 3.13 on Linux (CPU only, no GPU needed). Besides the libraries permitted by the
brief, the only addition is `pypdf`, used purely to read text out of the CV PDF files (no NLP). NLTK data (WordNet, stopwords) downloads
automatically on first run.

### Data

1. **CVs (PDF files)**: download the Kaggle *Resume Dataset* by Sneha Anbhawal
   (https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset) and unzip it. Copy the 24 category
   folders from `archive/data/data/` into `data/raw/resumes/`, so the files sit at
   `data/raw/resumes/<CATEGORY>/<ID>.pdf` (e.g. `data/raw/resumes/HR/10399912.pdf`).
   That's 2,484 anonymised CV PDFs; **the category is taken from the folder name**. The pipeline reads
   only the PDFs (text extracted with `pypdf`); the archive's `Resume.csv` is not used. The PDFs are
   not committed to the repository.
2. **Job descriptions**: `data/jds/*.txt`, 8 JDs of 298 to 352 words written in the style of LinkedIn job
   posts, one per job family (IT, Engineering, Finance, HR, Sales (retail), Healthcare, Teacher, Chef).
3. **Skill lexicon and labelled pairs**: `data/skills/skill_lexicon.json` (154 skills, 430+ aliases) and
   `data/skills/skill_pairs_labelled.csv` (133 hand-labelled pairs: 86 same-skill, 47 confusable).
4. **Candidate feedback**: `data/feedback/feedback.csv`, 336 short AI-generated feedback texts and
   recruiter notes (181 positive, 155 negative), written to include negation, contrast ("nice people
   but…") and sarcasm. No real people or data.

## 2. Run everything

```bash
python run_all.py            # full pipeline, about 15 to 20 minutes on a laptop CPU (the first run also extracts the PDFs, ~4 min)
python run_all.py --fast     # 2 word2vec configs only, about 3 minutes (smoke test)
```

This writes:

* `results/*.json`, `results/*.csv`: every number in the report
* `results/figures/*.png`: every plot in the report
* `results/summary.md`: the headline tables
* `artifacts/`: fitted models used by `rank.py` and the notebook, plus `pdf_text_cache.pkl`
  (text extracted from the PDFs, about 4 minutes the first time; delete it to re-extract)

## 3. Rank candidates for a JD

```bash
python rank.py --jd data/jds/financial_analyst.txt              # top 10 held-out test candidates
python rank.py --jd data/jds/sous_chef.txt --top 20 --pool all  # rank the whole corpus
python rank.py --jd-text "Registered nurse with BLS, ACLS and Epic EMR experience ..."
```

Or open `demo.ipynb` (`jupyter notebook demo.ipynb`). Each candidate gets `semantic` (cosine),
`skill_match` (JD skill coverage), `final_score` (fusion), `p_shortlist` (NN probability),
`svm_margin` (SVM decision value), the matched and missing skills, and a one-line explanation, e.g.
*"text similarity in top 2% of pool; has 9/14 JD skills (catering, food cost, …); missing haccp, …;
classifier: shortlist (p=0.99)"*.

## 3b. Flag negative candidate feedback

```bash
python flag_feedback.py --text "Never heard back after my interview." "Quick and friendly process."
python flag_feedback.py --csv new_feedback.csv --column text --out flagged.csv
```

Each text is marked `NEGATIVE - follow up` or `ok`, with a confidence score. The model is the
sentiment classifier that scored best on the validation split in C7 (saved by `run_all.py`).

## 4. Reproducibility

* One seed, `SEED = 42` in `src/config.py`, is used for Python `random`, NumPy, scikit-learn splits,
  gensim (`seed=42, workers=1`) and PyTorch (`torch.manual_seed`, deterministic algorithms).
* `PYTHONHASHSEED=42` is enforced: `run_all.py` re-launches itself with it set.
* The split is by **candidate** (each CV is in exactly one of train/val/test, stratified by category),
  so no CV text leaks from training into evaluation pairs. TF-IDF and word2vec are fitted on training
  CVs only.
* All hyper-parameters are chosen on the validation split. The test split is used once, for the
  reported numbers.

## 5. Repository layout

```
run_all.py            full pipeline (C1-C7) -> results/, artifacts/
rank.py               C8 command-line ranking tool
flag_feedback.py      C8 command-line tool that flags negative candidate feedback
demo.ipynb            C8 notebook demo
src/
  config.py           paths, seeds, experiment grid
  preprocess.py       PDF text extraction, section splitting, cleaning, tokenising, lemmatising
  data.py             candidate split, (JD, CV) pair labels, corpus statistics
  representations.py  TF-IDF, word2vec, pooling, OOV handling, nearest neighbours
  skills.py           string similarity measures, skill matcher, pair evaluation
  metrics.py          ranking and classification metrics
  svm.py              linear SVM from scratch
  nn.py               feed-forward network
  sentiment.py        negation-aware tokenisation, sentiment features
data/                 JDs, skill lexicon, labelled pairs, feedback (resume PDFs not committed)
results/              numbers and figures produced by run_all.py
docs/                 report, decision log, viva guide
```

## 6. Ethics

Only public, already-anonymised CVs and synthetic text are used. As an extra safeguard,
`preprocess.anonymise` strips e-mail addresses, URLs, phone-number patterns and the dataset's
"Company Name / City, State" placeholders. Only job titles and categories, never CV body text,
are shown in the outputs.
