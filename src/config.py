"""Central configuration: paths, seeds and experiment settings.

Every random process in the project reads its seed from here so that all
reported numbers can be reproduced exactly.
"""
from pathlib import Path
import os
import random

import numpy as np

SEED = 42  # global seed used everywhere (numpy, random, gensim, torch, sklearn)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
# Kaggle archive layout: data/raw/resumes/<CATEGORY>/<ID>.pdf  (category = folder name)
RAW_PDF_DIR = DATA / "raw" / "resumes"
JD_DIR = DATA / "jds"
SKILL_DIR = DATA / "skills"
FEEDBACK_CSV = DATA / "feedback" / "feedback.csv"
ARTIFACTS = ROOT / "artifacts"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

for _p in (ARTIFACTS, RESULTS, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

# Each job description file is aligned to exactly one Kaggle category.
# Label for a (JD, CV) pair = 1 if CV category == JD category else 0.
JD_CATEGORY = {
    "it_support_engineer": "INFORMATION-TECHNOLOGY",
    "mechanical_engineer": "ENGINEERING",
    "financial_analyst": "FINANCE",
    "hr_generalist": "HR",
    "sales_associate": "SALES",
    "registered_nurse": "HEALTHCARE",
    "secondary_teacher": "TEACHER",
    "sous_chef": "CHEF",
}

# JDs used for the detailed top-10 error analysis in C4
ERROR_ANALYSIS_JDS = ["it_support_engineer", "financial_analyst"]

# Candidate-level split proportions (train / validation / test)
SPLIT = (0.70, 0.15, 0.15)

# word2vec grid (C2): architecture x dimensionality x window
W2V_GRID = {
    "sg": [0, 1],            # 0 = CBOW, 1 = skip-gram
    "vector_size": [100, 300],
    "window": [5, 10],
}
W2V_COMMON = dict(min_count=3, epochs=10, negative=5, sample=1e-3, workers=1)

TOP_K = [5, 10, 20]


def set_seed(seed: int = SEED) -> None:
    """Fix every source of randomness we use."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        # single thread: identical floating-point summation order on every machine,
        # and much faster than multi-threading for our small matrices
        torch.set_num_threads(1)
    except ImportError:
        pass
