"""Cold-start baselines. Every model returns an (R_test x C x 3) probability tensor."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import TruncatedSVD

from features import ISSUE_COLS

ALPHA = 1.0  # Laplace smoothing


def vote_tensor(votes, rc_index, C):
    """Dense (R x C) matrix with -1 for missing."""
    R = len(rc_index)
    M = -np.ones((R, C), dtype=int)
    M[votes["ri"].values, votes["ci"].values] = votes["y"].values
    return M


def majority(R, C, M_train):
    p = np.array([(M_train == k).sum() for k in range(3)], float)
    p /= p.sum()
    out = np.zeros((R, C, 3)); out[:] = p
    return out


def country_prior(R, M_train):
    C = M_train.shape[1]
    cnt = np.stack([(M_train == k).sum(0) for k in range(3)], -1).astype(float) + ALPHA
    p = cnt / cnt.sum(-1, keepdims=True)
    return np.broadcast_to(p, (R, C, 3)).copy()


def country_issue_prior(rolls_tr, rolls_te, M_train):
    """Mixture over the roll call's issue tags of country x issue vote distributions."""
    C = M_train.shape[1]
    base = country_prior(1, M_train)[0]
    out = np.zeros((len(rolls_te), C, 3))
    tabs = {}
    for ic in ISSUE_COLS:
        idx = np.where(rolls_tr[ic].values == 1)[0]
        sub = M_train[idx]
        cnt = np.stack([(sub == k).sum(0) for k in range(3)], -1).astype(float)
        tabs[ic] = (cnt + 5 * base) / (cnt.sum(-1, keepdims=True) + 5)   # shrink to country prior
    for r, (_, row) in enumerate(rolls_te.iterrows()):
        tags = [ic for ic in ISSUE_COLS if row[ic] == 1]
        out[r] = np.mean([tabs[t] for t in tags], axis=0) if tags else base
    return out


def text_knn(S_te_tr, M_train, k=10, exclude_mask=None):
    """Similarity-weighted average of each country's votes on the k most similar past roll calls.
    S_te_tr: (R_te x R_tr) cosine similarity. exclude_mask: boolean (R_te x R_tr) to forbid."""
    C = M_train.shape[1]
    S = S_te_tr.copy()
    if exclude_mask is not None:
        S[exclude_mask] = -1
    base = country_prior(1, M_train)[0]
    nn = np.argsort(-S, axis=1)[:, :k]
    out = np.zeros((S.shape[0], C, 3))
    onehot = np.stack([(M_train == j) for j in range(3)], -1).astype(float)  # R_tr x C x 3
    for r in range(S.shape[0]):
        w = np.clip(S[r, nn[r]], 0, None) ** 2 + 1e-6
        oh = onehot[nn[r]]                                   # k x C x 3
        num = (w[:, None, None] * oh).sum(0) + 0.5 * base     # prior pseudo-count
        out[r] = num / num.sum(-1, keepdims=True)
    return out


def per_country_logreg(X_tr, M_train, X_te, C_reg=1.0):
    C = M_train.shape[1]
    base = country_prior(1, M_train)[0]
    out = np.zeros((X_te.shape[0], C, 3))
    for c in range(C):
        idx = np.where(M_train[:, c] >= 0)[0]
        yc = M_train[idx, c]
        classes = np.unique(yc)
        if len(idx) < 20 or len(classes) < 2:
            out[:, c] = base[c]
            continue
        clf = LogisticRegression(C=C_reg, max_iter=2000, class_weight=None)
        clf.fit(X_tr[idx], yc)
        P = np.zeros((X_te.shape[0], 3))
        P[:, clf.classes_] = clf.predict_proba(X_te)
        P = 0.98 * P + 0.02 * base[c]
        out[:, c] = P / P.sum(1, keepdims=True)
    return out


class GBMStack:
    """Gradient boosting over engineered (country, roll call) features:
    country priors, country x issue priors, text-kNN vote estimate, country ideal point,
    and an SVD of the roll call's TF-IDF vector."""

    def __init__(self, n_svd=20, seed=0):
        self.n_svd, self.seed = n_svd, seed

    def _feats(self, P_ci, P_knn, Usvd, Xsvd, issues):
        R, C, _ = P_ci.shape
        rows = []
        rows.append(P_ci.reshape(R * C, 3))
        rows.append(P_knn.reshape(R * C, 3))
        rows.append(np.repeat(Usvd[None], R, 0).reshape(R * C, -1))
        rows.append(np.repeat(Xsvd[:, None, :], C, 1).reshape(R * C, -1))
        rows.append(np.repeat(issues[:, None, :], C, 1).reshape(R * C, -1))
        # interaction: country loading x roll-call text factor (first 3 each)
        inter = (np.repeat(Usvd[None, :, :3], R, 0) * np.repeat(Xsvd[:, None, :3], C, 1)).reshape(R * C, -1)
        rows.append(inter)
        return np.hstack(rows)

    def fit_predict(self, rolls_tr, rolls_te, M_train, T_tr, T_te, S_tr_tr, S_te_tr, U_country):
        svd = TruncatedSVD(self.n_svd, random_state=self.seed).fit(T_tr)
        Xs_tr, Xs_te = svd.transform(T_tr), svd.transform(T_te)
        # leave-one-session-out kNN for training rows (no self / same-session leakage)
        sess = rolls_tr["session"].values
        excl = sess[:, None] == sess[None, :]
        P_knn_tr = text_knn(S_tr_tr, M_train, exclude_mask=excl)
        P_knn_te = text_knn(S_te_tr, M_train)
        P_ci_tr = country_issue_prior(rolls_tr, rolls_tr, M_train)
        P_ci_te = country_issue_prior(rolls_tr, rolls_te, M_train)
        I_tr = rolls_tr[ISSUE_COLS].values.astype(float)
        I_te = rolls_te[ISSUE_COLS].values.astype(float)
        F_tr = self._feats(P_ci_tr, P_knn_tr, U_country, Xs_tr, I_tr)
        F_te = self._feats(P_ci_te, P_knn_te, U_country, Xs_te, I_te)
        y = M_train.reshape(-1)
        m = y >= 0
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
                                             l2_regularization=1.0, random_state=self.seed)
        clf.fit(F_tr[m], y[m])
        P = clf.predict_proba(F_te)
        out = np.zeros((F_te.shape[0], 3)); out[:, clf.classes_] = P
        R, C = rolls_te.shape[0], M_train.shape[1]
        return out.reshape(R, C, 3)
