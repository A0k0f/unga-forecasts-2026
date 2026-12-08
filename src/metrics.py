"""Evaluation metrics over (R x C x 3) probability tensors against a (R x C) vote matrix (-1 = missing)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, balanced_accuracy_score


def evaluate(P, M, mask=None):
    """P: R x C x 3 probabilities; M: R x C votes (-1 missing); mask: optional R x C bool to restrict."""
    m = M >= 0
    if mask is not None:
        m &= mask
    y = M[m]
    p = P[m]
    yhat = p.argmax(-1)
    onehot = np.eye(3)[y]
    out = {
        "n": int(m.sum()),
        "acc": float((yhat == y).mean()),
        "macro_f1": float(f1_score(y, yhat, average="macro", labels=[0, 1, 2], zero_division=0)),
        "bal_acc": float(balanced_accuracy_score(y, yhat)),
        "nll": float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-9, None)).mean()),
        "brier": float(((p - onehot) ** 2).sum(-1).mean()),
    }
    f1s = f1_score(y, yhat, average=None, labels=[0, 1, 2], zero_division=0)
    out.update({"f1_no": float(f1s[0]), "f1_abstain": float(f1s[1]), "f1_yes": float(f1s[2])})
    return out
