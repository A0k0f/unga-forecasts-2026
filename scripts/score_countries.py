"""Country-by-country scoring of the sealed forecasts against official voting records.

Input: a UN Digital Library voting export (columns ms_name, ms_vote, resolution, title, ...), the same
format as the file used to train the model. Each sealed item is matched to a resolution by its symbol
(--map ITEM=A/RES/81/xx, repeatable) or, if no symbol is given, by its title.

  python scripts/score_countries.py undl_export.csv --map GOLAN=A/RES/81/12 [--sealed-dir DIR]

Countries absent or not voting are left out. Reports accuracy and macro-F1 over voting countries,
the per-class F1 for "no" and "abstain", and every country the model called wrong.
Writes results/country_scores.csv and results/country_misses.csv.
"""
import argparse, os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from data import UNDL_NAME_FIX  # noqa: E402  (official UN names -> country codes)

VOTE = {"Y": "yes", "N": "no", "A": "abstain"}


def find_sealed(d):
    for cand in [d, ROOT, os.path.join(ROOT, "results_live"), os.path.join(ROOT, "UNGA_Dec2026_sealed_forecasts")]:
        if cand and os.path.exists(os.path.join(cand, "sealed_forecasts_country.csv")):
            return cand
    raise SystemExit("sealed_forecasts_country.csv not found; pass --sealed-dir")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("undl_csv")
    ap.add_argument("--map", action="append", default=[], help="ITEM=resolution symbol")
    ap.add_argument("--sealed-dir", default=None)
    a = ap.parse_args()
    sd = find_sealed(a.sealed_dir)
    fc = pd.read_csv(os.path.join(sd, "sealed_forecasts_country.csv"), keep_default_na=False)  # keep "NA" (Namibia)
    import json
    meta = json.load(open(os.path.join(sd, "sealed_forecasts_meta.json")))
    titles = {it["id"]: it["title"] for it in meta["items"]}
    sym = dict(m.split("=", 1) for m in a.map)
    u = pd.read_csv(a.undl_csv, low_memory=False, keep_default_na=False)
    by_name = {n.upper(): c for c, n in zip(fc.country, fc.name)}
    by_name.update({k: v for k, v in UNDL_NAME_FIX.items()})
    u["country"] = u["ms_name"].str.upper().map(by_name)
    unmatched = sorted(u.loc[u.country.isna(), "ms_name"].unique())
    if unmatched:
        print("Note: unmatched country names (ignored):", unmatched)
    scores, misses = [], []
    for item, title in titles.items():
        if item in sym:
            v = u[u["resolution"] == sym[item]]
        else:
            v = u[u["title"].fillna("").str.lower().str.startswith(title.lower())]
            if v["resolution"].nunique() > 1:
                print(f"{item}: several resolutions match the title {sorted(v.resolution.unique())}; use --map")
                continue
        if v.empty:
            print(f"{item}: no vote found (not yet voted, or pass --map)")
            continue
        v = v[v.ms_vote.isin(VOTE)].assign(actual=lambda x: x.ms_vote.map(VOTE))
        m = fc[fc.item == item].merge(v[["country", "actual"]], on="country")
        labs = ["no", "abstain", "yes"]
        f1 = f1_score(m.actual, m.forecast, labels=labs, average=None, zero_division=0)
        scores.append({"item": item, "resolution": v.resolution.iloc[0], "countries_scored": len(m),
                       "accuracy": round(accuracy_score(m.actual, m.forecast), 3),
                       "macro_f1": round(float(np.mean(f1)), 3), "f1_no": round(f1[0], 3), "f1_abstain": round(f1[1], 3)})
        wrong = m[m.actual != m.forecast]
        misses += [{"item": item, "country": r.country, "name": r["name"], "forecast": r.forecast, "actual": r.actual,
                    "p_no": r.p_no, "p_abstain": r.p_abstain, "p_yes": r.p_yes} for _, r in wrong.iterrows()]
    if not scores:
        return
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    pd.DataFrame(scores).to_csv(os.path.join(ROOT, "results", "country_scores.csv"), index=False)
    pd.DataFrame(misses).to_csv(os.path.join(ROOT, "results", "country_misses.csv"), index=False)
    print(pd.DataFrame(scores).to_string(index=False))
    print(f"\n{len(misses)} country calls wrong in total; details in results/country_misses.csv")


if __name__ == "__main__":
    main()
