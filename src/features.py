"""Text + metadata features for roll calls."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

ISSUE_COLS = ["issue_co", "issue_di", "issue_ec", "issue_hr", "issue_me", "issue_nu", "issue_none"]
META_COLS = ["importantvote", "amend", "para"]


class RollCallFeaturizer:
    """TF-IDF (word 1-2 grams) on cleaned text + issue dummies + vote-type flags + bias."""

    def __init__(self, min_df: int = 3, max_features: int = 6000, meta_weight: float = 1.0):
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=min_df, max_features=max_features,
                                   sublinear_tf=True, stop_words="english")
        self.meta_weight = meta_weight

    def fit(self, rolls):
        self.vec.fit(rolls["text"].values)
        return self

    def tfidf(self, rolls):
        return self.vec.transform(rolls["text"].values)

    def transform(self, rolls):
        T = self.tfidf(rolls)
        cols = [c for c in ISSUE_COLS + META_COLS if c in rolls.columns]
        M = rolls[cols].values.astype(float) * self.meta_weight
        bias = np.ones((len(rolls), 1))
        return sp.hstack([T, sp.csr_matrix(M), sp.csr_matrix(bias)]).tocsr()

    @property
    def vocab(self):
        return self.vec.get_feature_names_out()
