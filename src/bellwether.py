"""Bellwether (panel) selection strategies.

All selectors return an ordered list of country indices (a *path*); the first k entries form the
size-k panel, so one path yields every k on the evaluation grid.
"""
from __future__ import annotations

import numpy as np

from tcip import expected_fisher, ordinal_probs


def random_path(cand, kmax, rng):
    return list(rng.permutation(cand)[:kmax])


def consensus_path(cand, M_hist, kmax):
    """Countries that most often vote with the majority (a 'barometer' heuristic)."""
    maj = np.array([np.bincount(row[row >= 0], minlength=3).argmax() if (row >= 0).any() else 2
                    for row in M_hist])
    agree = ((M_hist == maj[:, None]) & (M_hist >= 0)).sum(0) / np.maximum((M_hist >= 0).sum(0), 1)
    order = sorted(cand, key=lambda c: -agree[c])
    return order[:kmax]


def entropy_path(cand, M_hist, kmax):
    """Countries with the most unpredictable (highest-entropy) historical votes; ignores redundancy."""
    cnt = np.stack([(M_hist == k).sum(0) for k in range(3)], -1) + 1.0
    p = cnt / cnt.sum(-1, keepdims=True)
    H = -(p * np.log(p)).sum(-1)
    order = sorted(cand, key=lambda c: -H[c])
    return order[:kmax]


def dopt_static_path(cand, model, kmax, n_scen=400, seed=0, Lam=None, presence=None):
    """Bayesian D-optimal design, greedy (monotone submodular => (1-1/e) guarantee).
    f(S) = E_r[ log det( Lam + sum_{c in S} w_c(z_r) u~_c u~_c^T ) ], expectation over historical
    roll-call positions z_r (scenarios); w_c = expected Fisher information of an ordinal vote,
    multiplied by the country's historical participation rate (an absent country yields no vote)."""
    rng = np.random.default_rng(seed)
    Z = model.Z_train[rng.choice(len(model.Z_train), size=min(n_scen, len(model.Z_train)), replace=False)]
    if Lam is None:
        Lam = np.linalg.inv(model.Sigma_e)
    Ut = np.hstack([np.ones((model.U.shape[0], 1)), model.U])          # C x D
    Wf = expected_fisher(model.eta(Z), model.th0, model.th1)          # S x C
    if presence is not None:
        Wf = Wf * presence[None, :]
    Minv = np.repeat(np.linalg.inv(Lam)[None], len(Z), 0)              # S x D x D
    chosen, remaining, gains = [], list(cand), []
    for _ in range(min(kmax, len(remaining))):
        cand_arr = np.array(remaining)
        q = np.einsum("cd,sde,ce->sc", Ut[cand_arr], Minv, Ut[cand_arr])   # S x |cand|
        gain = np.log1p(Wf[:, cand_arr] * q).mean(0)
        best = cand_arr[gain.argmax()]
        gains.append(float(gain.max()))
        chosen.append(int(best)); remaining.remove(best)
        u = Ut[best]
        Mu = Minv @ u                                                  # S x D
        denom = 1.0 / np.maximum(Wf[:, best], 1e-12) + np.einsum("d,sd->s", u, Mu)
        Minv = Minv - np.einsum("sd,se->sde", Mu, Mu) / denom[:, None, None]
    return chosen, gains


def bald_scores(mp, zs, Hs, w, cand, n_mc=6, rng=None):
    """Mutual information I(y_c ; z | data) under the mixture posterior (BALD), via MC samples."""
    rng = rng or np.random.default_rng(0)
    samples, sw = [], []
    for z, H, wi in zip(zs, Hs, w):
        if wi < 1e-4:
            continue
        cov = np.linalg.inv(H)
        L = np.linalg.cholesky(cov + 1e-9 * np.eye(len(z)))
        S = z[None, :] + rng.standard_normal((n_mc, len(z))) @ L.T
        samples.append(S); sw.append(np.full(n_mc, wi / n_mc))
    Zs = np.vstack(samples); sw = np.concatenate(sw); sw /= sw.sum()
    m = mp.m
    eta = m.a[cand][None, :] + Zs[:, [0]] + Zs[:, 1:] @ m.U[cand].T   # S x |cand|
    P = ordinal_probs(eta, m.th0, m.th1)                               # S x |cand| x 3
    Pbar = np.einsum("s,sck->ck", sw, P)
    H_marg = -(Pbar * np.log(Pbar)).sum(-1)
    H_cond = -np.einsum("s,sc->c", sw, (P * np.log(P)).sum(-1))
    return H_marg - H_cond
