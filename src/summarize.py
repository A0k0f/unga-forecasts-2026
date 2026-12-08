"""Aggregate raw results into tables (CSV/LaTeX) and a flat nums.json used by the report and slides."""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
S = json.load(open(os.path.join(RES, "summary.json")))
fs = pd.read_csv(os.path.join(RES, "fewshot_raw.csv"))

# per-seed mean (averaging random reps), then mean/sd across seeds
per_seed = fs.groupby(["selector", "predictor", "k", "seed"])[["macro_f1", "acc", "bal_acc", "nll", "brier", "f1_no", "f1_abstain"]].mean()
agg = per_seed.groupby(["selector", "predictor", "k"]).agg(["mean", "std"])
agg.to_csv(os.path.join(RES, "fewshot_table.csv"))

k0 = pd.DataFrame(S["k0"]).T[["acc", "macro_f1", "bal_acc", "f1_no", "f1_abstain", "nll", "brier"]]
k0.to_csv(os.path.join(RES, "k0_table.csv"))

def g(sel, pred, k, met="macro_f1", stat="mean"):
    try:
        return float(agg.loc[(sel, pred, k), (met, stat)])
    except KeyError:
        return float("nan")

nums = {"k0": S["k0"], "data": S["data"], "chosen": S["chosen"]}
fsd = {}
for (sel, pred, k), row in agg.iterrows():
    fsd.setdefault(sel, {}).setdefault(pred, {})[int(k)] = {m: float(row[(m, "mean")]) for m in ["macro_f1", "acc", "nll", "bal_acc", "f1_no", "f1_abstain"]} | \
        {m + "_sd": float(row[(m, "std")]) if not np.isnan(row[(m, "std")]) else 0.0 for m in ["macro_f1", "nll"]}
nums["fewshot"] = fsd
nums["selections"] = S["selections"]
nums["breakdown"] = S["breakdown"]
json.dump(nums, open(os.path.join(RES, "nums.json"), "w"), indent=1)

# quick console view
for met in ["macro_f1", "nll"]:
    print("\n==", met)
    print(agg[(met, "mean")].unstack("k").round(3).to_string())
print(k0.round(4).to_string())
