"""End-to-end experiment pipeline.

Stage 1 (tuning):  fit on train sessions (46-66), select hyper-parameters on validation (67-69).
Stage 2 (final):   refit on train+val (46-69), evaluate once on test (70-74).

Outputs -> results/ (json, csv, npz) ; figures are produced by make_figures.py.
Usage:  python src/run_experiments.py [--fast]
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time

import numpy as np
import pandas as pd

import baselines as B
import bellwether as BW
import data as D
import metrics
import tcip
from features import RollCallFeaturizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)
K_GRID = [0, 1, 2, 3, 5, 8, 10, 15, 20]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------------------------- setup
class Split:
    def __init__(self, d: D.UNData, fit_splits, eval_split):
        self.cidx = {c: i for i, c in enumerate(d.countries)}
        self.C = len(self.cidx)
        rc = d.rolls
        self.fit = rc[rc["split"].isin(fit_splits)].reset_index(drop=True)
        self.ev = rc[rc["split"] == eval_split].reset_index(drop=True)
        self.vfit, self.Mfit = self._mat(d.votes, self.fit)
        self.vev, self.Mev = self._mat(d.votes, self.ev)
        self.fz = RollCallFeaturizer().fit(self.fit)
        self.Xfit, self.Xev = self.fz.transform(self.fit), self.fz.transform(self.ev)
        self.Tfit, self.Tev = self.fz.tfidf(self.fit), self.fz.tfidf(self.ev)
        self.S_ev_fit = (self.Tev @ self.Tfit.T).toarray()
        self.S_fit_fit = (self.Tfit @ self.Tfit.T).toarray()
        self.novelty = 1 - self.S_ev_fit.max(1)            # 1 - max cosine sim to any past roll call

    def _mat(self, votes, rolls):
        ridx = {r: i for i, r in enumerate(rolls["rcid"])}
        vv = votes[votes["rcid"].isin(ridx)].copy()
        vv["ri"] = vv["rcid"].map(ridx)
        vv["ci"] = vv["country_code"].map(self.cidx)
        return vv, B.vote_tensor(vv, ridx, self.C)

    def fit_tcip(self, **kw):
        return tcip.TCIP(**kw).fit(self.vfit.ci.values, self.vfit.ri.values, self.vfit.y.values,
                                   self.Xfit, self.C)


def pools(C, seed, force=()):
    rng = np.random.default_rng(1000 + seed)
    perm = [c for c in rng.permutation(C) if c not in force]
    half = C // 2 - len(force)
    cand = sorted(list(force) + perm[:half])
    targ = sorted(perm[half:])
    return np.array(cand), np.array(targ)


# ---------------------------------------------------------------------------------- predictors
class PanelKNN:
    """Text-kNN whose neighbour weights are multiplied by exp(beta*(agreements - disagreements))
    with the observed panel votes (a strong nonparametric few-shot baseline)."""

    def __init__(self, sp: Split, K=10, beta=1.0):
        self.sp, self.K, self.beta = sp, K, beta
        self.onehot = np.stack([(sp.Mfit == j) for j in range(3)], -1).astype(float)
        self.base = B.country_prior(1, sp.Mfit)[0]

    def predict(self, r, oc, oy):
        S = self.sp.S_ev_fit[r]
        nn = np.argsort(-S)[: self.K]
        w = np.clip(S[nn], 0, None) ** 2 + 1e-6
        if len(oc):
            nv = self.sp.Mfit[nn][:, oc]
            agree = ((nv == oy) & (nv >= 0)).sum(1)
            dis = ((nv != oy) & (nv >= 0)).sum(1)
            w = w * np.exp(self.beta * (agree - dis - (agree - dis).max()))
        num = (w[:, None, None] * self.onehot[nn]).sum(0) + 0.5 * self.base
        return num / num.sum(-1, keepdims=True)


class VoteAlike:
    """Each target copies the observed vote of its historically most-similar panel member."""

    def __init__(self, sp: Split, fallback):
        M = sp.Mfit
        C = M.shape[1]
        both = (M[:, :, None] >= 0) & (M[:, None, :] >= 0)
        same = (M[:, :, None] == M[:, None, :]) & both
        self.agree = same.sum(0) / np.maximum(both.sum(0), 1)
        np.fill_diagonal(self.agree, -1)
        self.fallback = fallback

    def predict(self, r, oc, oy):
        P = self.fallback.predict(r, np.array([], int), np.array([], int)).copy()
        if len(oc) == 0:
            return P
        best = oc[self.agree[:, oc].argmax(1)]
        vote = dict(zip(oc, oy))
        for c in range(P.shape[0]):
            P[c] = 0.05 / 2
            P[c, vote[best[c]]] = 0.95
        return P


class GaussTCIP:
    def __init__(self, m, mu, s=1.0):
        self.m, self.mu, self.Lam = m, mu, np.linalg.inv(s * m.Sigma_e)

    def predict(self, r, oc, oy):
        z, H = self.m.posterior(self.mu[r], self.Lam, oc, oy)
        return self.m.predictive(z, H)


class MixTCIP:
    def __init__(self, m, sp: Split, mu, **kw):
        self.mp, self.sp, self.mu = tcip.MixturePosterior(m, **kw), sp, mu

    def state(self, r, oc, oy):
        return self.mp.update(self.mp.components(self.sp.S_ev_fit[r], self.mu[r]), oc, oy)

    def predict(self, r, oc, oy):
        zs, Hs, w = self.state(r, oc, oy)
        return self.mp.predictive(zs, w, Hs)


class FlatTCIP(GaussTCIP):
    """Ablation: no text at all - prior = empirical distribution of historical positions."""

    def __init__(self, m, R):
        Z = m.Z_train
        self.m = m
        self.mu = np.repeat(Z.mean(0)[None], R, 0)
        self.Lam = np.linalg.inv(np.cov(Z.T) + 1e-3 * np.eye(Z.shape[1]))


# ---------------------------------------------------------------------------------- few-shot eval
def observed(M, r, panel):
    oc = np.array([c for c in panel if M[r, c] >= 0], dtype=int)
    return oc, (M[r, oc] if len(oc) else np.array([], int))


def eval_path_static(pred, sp, paths, ks, targ):
    """paths: list (per roll call) or a single list shared by all roll calls."""
    R, C = sp.Mev.shape
    mask = np.zeros((R, C), bool); mask[:, targ] = True
    out = {}
    for k in ks:
        P = np.zeros((R, C, 3))
        for r in range(R):
            path = paths[r] if isinstance(paths[0], (list, np.ndarray)) else paths
            oc, oy = observed(sp.Mev, r, path[:k])
            P[r] = pred.predict(r, oc, oy)
        out[k] = (metrics.evaluate(P, sp.Mev, mask), P)
    return out


def eval_adaptive(mix: MixTCIP, sp, cand, ks, targ, seed=0):
    """Sequential BALD polling: at each step query the candidate country with maximal mutual
    information between its vote and the roll call's latent position. Absent countries consume
    the query (no information), as with static panels."""
    rng = np.random.default_rng(seed)
    R, C = sp.Mev.shape
    kmax = max(ks)
    mask = np.zeros((R, C), bool); mask[:, targ] = True
    Ps = {k: np.zeros((R, C, 3)) for k in ks}
    chosen_log = []
    for r in range(R):
        queried, oc, oy = [], [], []
        for step in range(kmax + 1):
            oc_a = np.array(oc, int); oya = np.array(oy, int)
            zs, Hs, w = mix.state(r, oc_a, oya)
            if step in Ps:
                Ps[step][r] = mix.mp.predictive(zs, w, Hs)
            if step == kmax:
                break
            rem = np.array([c for c in cand if c not in queried])
            sc = BW.bald_scores(mix.mp, zs, Hs, w, rem, rng=rng)
            c = int(rem[sc.argmax()])
            queried.append(c)
            if sp.Mev[r, c] >= 0:
                oc.append(c); oy.append(int(sp.Mev[r, c]))
        chosen_log.append(queried)
    return {k: (metrics.evaluate(Ps[k], sp.Mev, mask), Ps[k]) for k in ks}, chosen_log


# ---------------------------------------------------------------------------------- main
def main(fast=False):
    t0 = time.time()
    d = D.load()
    names = d.country_names
    summary = {"data": {
        "n_rollcalls": {s: int((d.rolls.split == s).sum()) for s in ["train", "val", "test"]},
        "n_votes": {s: int((d.votes.split == s).sum()) for s in ["train", "val", "test"]},
        "n_countries": len(d.countries),
        "class_share": d.votes.groupby("split")["y"].value_counts(normalize=True).unstack().round(4).to_dict("index"),
    }}
    maxiter = 300 if fast else 1200

    # ============================== Stage 1: tuning on validation
    log("Stage 1: tuning (fit=train, eval=val)")
    sv = Split(d, ["train"], "val")
    tune = {}
    best = None
    rng = np.random.default_rng(0)
    cand_v, targ_v = pools(sv.C, 0, force=[sv.cidx[c] for c in D.P5])
    vmask = np.zeros_like(sv.Mev, bool); vmask[:, targ_v] = True
    rand_paths_v = [list(rng.permutation(cand_v)[:5]) for _ in range(len(sv.ev))]

    def fewshot_val(pred, k=5):
        P = np.zeros(sv.Mev.shape + (3,))
        for r in range(len(sv.ev)):
            oc, oy = observed(sv.Mev, r, rand_paths_v[r][:k])
            P[r] = pred.predict(r, oc, oy)
        return metrics.evaluate(P, sv.Mev, vmask)

    for dim in ([4, 8] if fast else [2, 4, 8, 12]):
        m = sv.fit_tcip(d=dim, maxiter=maxiter)
        mu = m.prior_mean(sv.Xev)
        r0 = metrics.evaluate(m.predict_proba(sv.Xev), sv.Mev)
        r5 = fewshot_val(MixTCIP(m, sv, mu))
        tune[f"tcip_d{dim}"] = {"k0_gauss": r0, "k5_mix": r5}
        log(f"  d={dim}: k0 macroF1={r0['macro_f1']:.4f}  k5(mix) macroF1={r5['macro_f1']:.4f} nll={r5['nll']:.4f}")
        if best is None or r5["nll"] < best[1]["nll"]:
            best = (dim, r5, m)
    dim, _, m_v = best
    mu_v = m_v.prior_mean(sv.Xev)
    mix_grid = []
    for K in [5, 10, 20]:
        for p in [2, 4]:
            for wt in [0.05, 0.2]:
                for s1 in [0.1, 0.3, 1.0]:
                    if fast and (s1 != 0.3 or wt != 0.05):
                        continue
                    r5 = fewshot_val(MixTCIP(m_v, sv, mu_v, K=K, p=p, w_text=wt, s1=s1))
                    mix_grid.append(((K, p, wt, s1), r5["nll"], r5["macro_f1"]))
    mix_grid.sort(key=lambda t: t[1])
    K_, p_, wt_, s1_ = mix_grid[0][0]
    mix_kw = dict(K=K_, p=p_, w_text=wt_, s1=s1_)
    tune["mixture_grid"] = [{"K": a[0], "p": a[1], "w_text": a[2], "s1": a[3], "nll": b, "macro_f1": c}
                            for a, b, c in mix_grid]
    log("  best mixture:", mix_kw)
    gs_best = min(((s, fewshot_val(GaussTCIP(m_v, mu_v, s))["nll"]) for s in [0.3, 1.0, 3.0]), key=lambda t: t[1])[0]
    knn_best = max(((k, metrics.evaluate(B.text_knn(sv.S_ev_fit, sv.Mfit, k=k), sv.Mev)["macro_f1"])
                    for k in [5, 10, 20]), key=lambda t: t[1])[0]
    pk_best = min(((b, fewshot_val(PanelKNN(sv, K=knn_best, beta=b))["nll"]) for b in [0.3, 1.0, 3.0]),
                  key=lambda t: t[1])[0]
    lr_best = max(((c, metrics.evaluate(B.per_country_logreg(sv.Xfit, sv.Mfit, sv.Xev, C_reg=c), sv.Mev)["macro_f1"])
                   for c in ([1.0] if fast else [0.3, 1.0, 3.0, 10.0])), key=lambda t: t[1])[0]
    chosen = {"d": dim, "mixture": mix_kw, "gauss_prior_scale": gs_best, "knn_K": knn_best,
              "panel_knn_beta": pk_best, "logreg_C": lr_best}
    tune["chosen"] = chosen
    log("  chosen:", chosen)
    json.dump(tune, open(os.path.join(RES, "tuning.json"), "w"), indent=1, default=float)

    # ============================== Stage 2: final evaluation on test
    log("Stage 2: final (fit=train+val, eval=test)")
    st = Split(d, ["train", "val"], "test")
    m = st.fit_tcip(d=dim, maxiter=maxiter, verbose=True)
    pickle.dump({"model": m, "featurizer": st.fz, "fit_rolls": st.fit[["rcid", "session", "year", "short", "text"]],
                 "countries": d.countries, "names": names, "chosen": chosen, "Mfit": st.Mfit},
                open(os.path.join(RES, "tcip_final.pkl"), "wb"))
    mu = m.prior_mean(st.Xev)
    R, C = st.Mev.shape

    # ---- k = 0 (pure cold start), all countries
    log("  k=0 baselines")
    P0 = {}
    P0["Majority class"] = B.majority(R, C, st.Mfit)
    P0["Country prior"] = B.country_prior(R, st.Mfit)
    P0["Country x issue prior"] = B.country_issue_prior(st.fit, st.ev, st.Mfit)
    P0["Text kNN"] = B.text_knn(st.S_ev_fit, st.Mfit, k=knn_best)
    P0["Per-country logistic reg."] = B.per_country_logreg(st.Xfit, st.Mfit, st.Xev, C_reg=lr_best)
    log("  GBM")
    P0["Gradient boosting (stacked)"] = B.GBMStack().fit_predict(st.fit, st.ev, st.Mfit, st.Tfit, st.Tev,
                                                                st.S_fit_fit, st.S_ev_fit, m.U)
    gauss = GaussTCIP(m, mu, gs_best)
    mix = MixTCIP(m, st, mu, **mix_kw)
    P0["TCIP-Gauss (ours)"] = np.stack([gauss.predict(r, np.array([], int), np.array([], int)) for r in range(R)])
    P0["TCIP-Mix (ours)"] = np.stack([mix.predict(r, np.array([], int), np.array([], int)) for r in range(R)])
    k0 = {n: metrics.evaluate(P, st.Mev) for n, P in P0.items()}
    for n, r in k0.items():
        log(f"    {n:32s} acc={r['acc']:.4f} mF1={r['macro_f1']:.4f} nll={r['nll']:.4f}")

    # breakdowns at k=0: novelty tertiles, issues, sessions
    nov_q = np.quantile(st.novelty, [1 / 3, 2 / 3])
    nov_bin = np.digitize(st.novelty, nov_q)              # 0 = most familiar, 2 = most novel
    breakdown = {"novelty_cuts": nov_q.tolist(), "novelty": {}, "issue": {}, "session": {}}
    for n, P in P0.items():
        for b in range(3):
            mk = np.zeros((R, C), bool); mk[nov_bin == b] = True
            breakdown["novelty"].setdefault(n, {})[b] = metrics.evaluate(P, st.Mev, mk)
        for ic in ["issue_co", "issue_di", "issue_ec", "issue_hr", "issue_me", "issue_nu", "issue_none"]:
            mk = np.zeros((R, C), bool); mk[st.ev[ic].values == 1] = True
            breakdown["issue"].setdefault(n, {})[ic] = metrics.evaluate(P, st.Mev, mk)
        for s in sorted(st.ev.session.unique()):
            mk = np.zeros((R, C), bool); mk[st.ev.session.values == s] = True
            breakdown["session"].setdefault(n, {})[int(s)] = metrics.evaluate(P, st.Mev, mk)

    # ---- few-shot: predictors x selectors over 5 pool splits
    n_seeds = 2 if fast else 5
    n_rand = 2 if fast else 4
    ks = K_GRID
    fs_rows = []
    sel_log = {}
    P5_idx = [st.cidx[c] for c in D.P5]
    pk = PanelKNN(st, K=knn_best, beta=pk_best)
    va_pred = VoteAlike(st, pk)
    flat = FlatTCIP(m, R)
    mix_notext = MixTCIP(m, st, mu, **{**mix_kw, "w_text": 1e-6})
    k5_store = {}
    presence = (st.Mfit >= 0).mean(0)          # historical participation rate per country
    for seed in range(n_seeds):
        cand, targ = pools(C, seed, force=P5_idx)
        rng = np.random.default_rng(seed)
        log(f"  few-shot seed {seed}: |cand|={len(cand)} |targ|={len(targ)}")
        # (a) predictors under random panels (per-roll-call random draws)
        for rep in range(n_rand):
            paths = [list(rng.permutation(cand)[: max(ks)]) for _ in range(R)]
            for pname, pred in [("Panel kNN", pk), ("Vote-alike", va_pred), ("TCIP flat prior (no text)", flat),
                                ("TCIP-Gauss (ours)", gauss), ("TCIP-Mix w/o text regression", mix_notext),
                                ("TCIP-Mix (ours)", mix)]:
                res = eval_path_static(pred, st, paths, ks, targ)
                for k, (r, P) in res.items():
                    fs_rows.append({"seed": seed, "rep": rep, "selector": "Random", "predictor": pname, "k": k, **r})
                    if k == 5 and seed == 0 and rep == 0:
                        k5_store[pname] = P
        log("    random done")
        # (b) selectors with TCIP-Mix predictor
        sels = {
            "Consensus (heuristic)": BW.consensus_path(cand, st.Mfit, max(ks)),
            "Max-entropy (heuristic)": BW.entropy_path(cand, st.Mfit, max(ks)),
            "D-optimal static (ours)": BW.dopt_static_path(cand, m, max(ks), seed=seed, presence=presence)[0],
        }
        for sname, path in sels.items():
            sel_log.setdefault(sname, []).append([d.countries[c] for c in path])
            res = eval_path_static(mix, st, path, ks, targ)
            for k, (r, P) in res.items():
                fs_rows.append({"seed": seed, "rep": 0, "selector": sname, "predictor": "TCIP-Mix (ours)", "k": k, **r})
            # same panel, Panel-kNN predictor (selection is predictor-agnostic)
            res = eval_path_static(pk, st, path, ks, targ)
            for k, (r, P) in res.items():
                fs_rows.append({"seed": seed, "rep": 0, "selector": sname, "predictor": "Panel kNN", "k": k, **r})
        # P5 panel (k = 5 only)
        for pname, pred in [("TCIP-Mix (ours)", mix), ("Panel kNN", pk)]:
            r, _ = eval_path_static(pred, st, P5_idx, [5], targ)[5]
            fs_rows.append({"seed": seed, "rep": 0, "selector": "P5 (US,RU,CN,GB,FR)", "predictor": pname, "k": 5, **r})
        log("    static selectors done")
        res, chosen_log = eval_adaptive(mix, st, cand, ks, targ, seed=seed)
        for k, (r, P) in res.items():
            fs_rows.append({"seed": seed, "rep": 0, "selector": "Adaptive BALD (ours)", "predictor": "TCIP-Mix (ours)", "k": k, **r})
            if k == 5 and seed == 0:
                k5_store["TCIP-Mix + adaptive BALD"] = P
        first = pd.Series([d.countries[q[0]] for q in chosen_log]).value_counts().head(10).to_dict()
        sel_log.setdefault("Adaptive BALD first pick (counts)", []).append(first)
        log("    adaptive done")
        pd.DataFrame(fs_rows).to_csv(os.path.join(RES, "fewshot_raw.csv"), index=False)

    fs = pd.DataFrame(fs_rows)
    fs.to_csv(os.path.join(RES, "fewshot_raw.csv"), index=False)

    # global D-optimal ranking (all countries eligible) for interpretation
    glob_path, glob_gain = BW.dopt_static_path(list(range(C)), m, 15, seed=0, presence=presence)
    sel_log["D-optimal global top-15"] = [(d.countries[c], names.get(d.countries[c], ""), g)
                                          for c, g in zip(glob_path, glob_gain)]

    # novelty breakdown at k=5 (seed 0, random panel)
    cand0, targ0 = pools(C, 0, force=P5_idx)
    nov5 = {}
    for n, P in k5_store.items():
        for b in range(3):
            mk = np.zeros((R, C), bool); mk[nov_bin == b] = True; mk[:, :] &= np.isin(np.arange(C), targ0)[None]
            nov5.setdefault(n, {})[b] = metrics.evaluate(P, st.Mev, mk)
    breakdown["novelty_k5"] = nov5

    summary.update({"chosen": chosen, "k0": k0, "breakdown": breakdown, "selections": sel_log,
                    "runtime_min": (time.time() - t0) / 60,
                    "test_novelty_mean": float(st.novelty.mean())})
    json.dump(summary, open(os.path.join(RES, "summary.json"), "w"), indent=1, default=float)
    np.savez_compressed(os.path.join(RES, "country_space.npz"), U=m.U, a=m.a,
                        codes=np.array(d.countries), Z_train=m.Z_train, th=np.array([m.th0, m.th1]))
    log("done in %.1f min" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="smoke-test settings")
    ap.add_argument("--train", type=int, nargs=2, default=list(D.TRAIN_SESSIONS), help="first/last training session")
    ap.add_argument("--val", type=int, nargs=2, default=list(D.VAL_SESSIONS), help="first/last validation session")
    ap.add_argument("--test", type=int, nargs=2, default=list(D.TEST_SESSIONS), help="first/last test session")
    ap.add_argument("--out", default="results", help="output folder (relative to project root)")
    ap.add_argument("--extra-csv", default=None, help="UN Digital Library voting CSV to append sessions after 2019")
    a = ap.parse_args()
    # alternative temporal windows (robustness): override the default split before loading
    D.TRAIN_SESSIONS, D.VAL_SESSIONS, D.TEST_SESSIONS = tuple(a.train), tuple(a.val), tuple(a.test)
    D.EXTRA_CSV = a.extra_csv
    RES = os.path.join(ROOT, a.out)
    os.makedirs(RES, exist_ok=True)
    main(fast=a.fast)
