"""Score the sealed tallies against official results.

Reads the sealed forecasts (sealed_forecasts_summary.json) and the official yes-no-abstain counts
in results/actual_tallies.csv, then prints and saves a scorecard (results/scorecard.csv).

  python scripts/score_tallies.py [--sealed-dir DIR]

"Votes off" = |yes_f - yes_a| + |no_f - no_a| + |abstain_f - abstain_a|, using the
attendance-adjusted tallies (att_adj_*) that were sealed on 24 November 2026.
"""
import argparse, json, os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABEL = {"TCIP-Mix": "My model", "Text kNN": "Copy similar past votes", "Persistence": "Copy last time"}


def find_sealed(d):
    for cand in [d, ROOT, os.path.join(ROOT, "results_live"), os.path.join(ROOT, "UNGA_Dec2026_sealed_forecasts")]:
        if cand and os.path.exists(os.path.join(cand, "sealed_forecasts_summary.json")):
            return cand
    raise SystemExit("sealed_forecasts_summary.json not found; pass --sealed-dir")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sealed-dir", default=None)
    ap.add_argument("--actual", default=os.path.join(ROOT, "results", "actual_tallies.csv"))
    a = ap.parse_args()
    sealed = pd.DataFrame(json.load(open(os.path.join(find_sealed(a.sealed_dir), "sealed_forecasts_summary.json"))))
    act = pd.read_csv(a.actual)
    rows = []
    for _, r in act.iterrows():
        for _, f in sealed[sealed.item == r["item"]].iterrows():
            off = abs(f.att_adj_yes - r.yes) + abs(f.att_adj_no - r.no) + abs(f.att_adj_abstain - r.abstain)
            rows.append({"item": r["item"], "vote_date": r["vote_date"], "actual": f"{r.yes}-{r.no}-{r.abstain}",
                         "method": LABEL.get(f.model, f.model),
                         "forecast": f"{f.att_adj_yes}-{f.att_adj_no}-{f.att_adj_abstain}", "votes_off": int(off)})
    sc = pd.DataFrame(rows)
    out = os.path.join(ROOT, "results", "scorecard.csv")
    sc.to_csv(out, index=False)
    print(sc.pivot(index=["item", "actual"], columns="method", values="votes_off").to_string())
    print("\nTotal votes off across", sc["item"].nunique(), "scored item(s):")
    print(sc.groupby("method").votes_off.sum().sort_values().to_string())
    print("\nSaved", os.path.relpath(out, ROOT))


if __name__ == "__main__":
    main()
