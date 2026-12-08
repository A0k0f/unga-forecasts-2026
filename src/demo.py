"""Interactive demo: forecast every UN member's vote on a new draft resolution.

Examples
  python src/demo.py --text "Treaty on the Prohibition of Nuclear Weapons" --issue nu
  python src/demo.py --text "Situation of human rights in the Syrian Arab Republic" --issue hr \
                     --observe "US=yes,RU=no,CN=no" --suggest 3
  python src/demo.py --interactive        # poll countries one at a time, watch the forecast update
Requires results/tcip_final.pkl (produced by run_experiments.py).
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bellwether as BW
import data as D
import tcip

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ISSUES = {"co": "Colonialism", "di": "Arms control", "ec": "Economic development", "hr": "Human rights",
          "me": "Palestinian conflict", "nu": "Nuclear weapons"}


class Forecaster:
    def __init__(self, path=os.path.join(ROOT, "results", "tcip_final.pkl")):
        b = pickle.load(open(path, "rb"))
        self.m, self.fz, self.codes, self.names = b["model"], b["featurizer"], b["countries"], b["names"]
        self.names = {**self.names, "YU": "Serbia (coded YU)"}
        self.fit_rolls = b["fit_rolls"]
        self.T_fit = self.fz.vec.transform(self.fit_rolls["text"].values)
        self.mp = tcip.MixturePosterior(self.m, **b["chosen"]["mixture"])
        self.cidx = {c: i for i, c in enumerate(self.codes)}
        recent = (self.fit_rolls["session"].values >= self.fit_rolls["session"].max() - 2)
        self.active = (b["Mfit"][recent] >= 0).any(0)       # current members (drops e.g. Yugoslavia)

    def _x(self, text, issue=None, important=0, amend=0, para=0):
        row = {"text": D.clean_text(text), "importantvote": important, "amend": amend, "para": para}
        for k in ["co", "di", "ec", "hr", "me", "nu"]:
            row["issue_" + k] = int(issue == k)
        row["issue_none"] = int(issue is None)
        df = pd.DataFrame([row])
        return self.fz.transform(df), self.fz.tfidf(df)

    def forecast(self, text, issue=None, observed=None):
        X, T = self._x(text, issue)
        sim = (T @ self.T_fit.T).toarray()[0]
        mu = self.m.prior_mean(X)[0]
        observed = observed or {}
        oc = np.array([self.cidx[c] for c in observed], int)
        oy = np.array([D.VOTE_CODE[v] for v in observed.values()], int)
        zs, Hs, w = self.mp.update(self.mp.components(sim, mu), oc, oy)
        P = self.mp.predictive(zs, w, Hs)
        nn = np.argsort(-sim)[:3]
        analogues = [(self.fit_rolls.iloc[j]["year"], (self.fit_rolls.iloc[j]["short"] or self.fit_rolls.iloc[j]["text"])[:70].rstrip(" :"), sim[j]) for j in nn]
        return P, (zs, Hs, w), analogues

    def suggest(self, state, exclude, n=3):
        zs, Hs, w = state
        cand = np.array([i for i, c in enumerate(self.codes) if c not in exclude and self.active[i]])
        sc = BW.bald_scores(self.mp, zs, Hs, w, cand)
        top = np.argsort(-sc)[:n]
        return [(self.codes[cand[i]], float(sc[i])) for i in top]

    def report(self, P, observed, show=12):
        P = P[self.active]
        codes = [c for c, a in zip(self.codes, self.active) if a]
        pred = P.argmax(1)
        tally = np.bincount(pred, minlength=3)
        print(f"\nForecast tally (argmax):  YES {tally[2]}   ABSTAIN {tally[1]}   NO {tally[0]}"
              f"   (expected: yes {P[:,2].sum():.0f} / abst {P[:,1].sum():.0f} / no {P[:,0].sum():.0f})")
        df = pd.DataFrame({"code": codes, "country": [self.names.get(c, c) for c in codes],
                           "P(no)": P[:, 0], "P(abstain)": P[:, 1], "P(yes)": P[:, 2],
                           "forecast": [D.VOTE_NAMES[k] for k in pred]})
        df["observed"] = df["code"].map(observed).fillna("")
        df["uncertainty"] = -(P * np.log(P)).sum(1)
        print(f"\nMost likely NO votes:")
        print(df.sort_values("P(no)", ascending=False).head(show)[["code", "country", "P(no)", "P(abstain)", "P(yes)", "observed"]]
              .to_string(index=False, float_format="%.2f"))
        print(f"\nMost uncertain countries:")
        print(df.sort_values("uncertainty", ascending=False).head(6)[["code", "country", "P(no)", "P(abstain)", "P(yes)"]]
              .to_string(index=False, float_format="%.2f"))
        return df


def parse_obs(s):
    out = {}
    for part in (s or "").split(","):
        if "=" in part:
            c, v = part.split("="); out[c.strip().upper()] = v.strip().lower()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default="Treaty on the Prohibition of Nuclear Weapons")
    ap.add_argument("--issue", choices=list(ISSUES), default=None)
    ap.add_argument("--observe", default="", help='e.g. "US=no,RU=yes"')
    ap.add_argument("--suggest", type=int, default=3, help="suggest N countries to poll next (BALD)")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--csv", default="", help="optional path to save the full forecast table")
    a = ap.parse_args()
    f = Forecaster()
    obs = parse_obs(a.observe)
    while True:
        P, state, analogues = f.forecast(a.text, a.issue, obs)
        print("=" * 78)
        print("Resolution:", a.text, f"[{ISSUES.get(a.issue, 'untagged')}]")
        print("Observed votes:", obs or "none")
        print("Closest historical analogues:")
        for y, s, sim in analogues:
            print(f"   {int(y)}  sim={sim:.2f}  {s}")
        df = f.report(P, obs)
        sug = f.suggest(state, set(obs), a.suggest)
        print("\nMost informative countries to poll next (BALD, nats):",
              ", ".join(f"{c} ({f.names.get(c, c)}) {s:.3f}" for c, s in sug))
        if a.csv:
            df.to_csv(a.csv, index=False)
        if not a.interactive:
            break
        ans = input("\nEnter an observed vote as CODE=yes|no|abstain (blank to quit): ").strip()
        if not ans:
            break
        obs.update(parse_obs(ans))


if __name__ == "__main__":
    main()
