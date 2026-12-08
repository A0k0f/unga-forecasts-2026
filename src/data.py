"""Data loading, cleaning and temporal splitting for UN General Assembly roll-call votes.

Source: the `unvotes` R package (Robinson; data from Voeten, Harvard Dataverse),
read directly from its .rda files with `pyreadr`.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyreadr

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
RAW_URL = "https://raw.githubusercontent.com/dgrtwo/unvotes/master/data/{}.rda"

# Ordinal coding: no < abstain < yes
VOTE_CODE = {"no": 0, "abstain": 1, "yes": 2}
VOTE_NAMES = ["no", "abstain", "yes"]

# Default temporal split (UNGA sessions). Session 46 starts Sept 1991 (post-Cold War).
TRAIN_SESSIONS = (46, 66)   # 1991-2011
VAL_SESSIONS = (67, 69)     # 2012-2014
TEST_SESSIONS = (70, 74)    # 2015-2019

P5 = ["US", "RU", "CN", "GB", "FR"]


def _ensure_files():
    for f in ["un_votes", "un_roll_calls", "un_roll_call_issues"]:
        path = os.path.join(DATA_DIR, f + ".rda")
        if not os.path.exists(path):
            import urllib.request
            os.makedirs(DATA_DIR, exist_ok=True)
            urllib.request.urlretrieve(RAW_URL.format(f), path)


_BOILER = [
    r":\s*resolution\s*/\s*adopted by the general assembly",
    r":\s*draft resolution.*$",
    r"\bA/\d+/[A-Z0-9./\-]+\b", r"\bA/RES/\S+", r"\bA/C\.\d/\S+",
    r"\b\d{2}-\d{5}\b", r"\bPV\.\d+\b", r"\b\d+[a-z]*(\[\d+\])?\s+-",
    r"the (acting )?president:", r"we shall now take a recorded vote on", r"recorded vote",
]


def clean_text(s: str) -> str:
    s = (s or "").lower()
    for pat in _BOILER:
        s = re.sub(pat, " ", s, flags=re.IGNORECASE)
    s = re.sub(r"[^a-z\s\-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


@dataclass
class UNData:
    votes: pd.DataFrame        # rcid, country_code, country, y (0/1/2), session
    rolls: pd.DataFrame        # one row per roll call with text + metadata + split
    countries: list            # sorted list of country codes
    country_names: dict        # code -> name


# UN Digital Library member-state names -> unvotes ISO2 codes (only names that differ)
UNDL_NAME_FIX = {
    "ANTIGUA AND BARBUDA": "AG", "BOLIVIA (PLURINATIONAL STATE OF)": "BO", "BOSNIA AND HERZEGOVINA": "BA",
    "BRUNEI DARUSSALAM": "BN", "CABO VERDE": "CV", "CAPE VERDE": "CV", "CONGO": "CG", "COTE D'IVOIRE": "CI",
    "C\u00d4TE D'IVOIRE": "CI", "CZECH REPUBLIC": "CZ", "DEMOCRATIC PEOPLE'S REPUBLIC OF KOREA": "KP",
    "DEMOCRATIC REPUBLIC OF THE CONGO": "CD", "IRAN (ISLAMIC REPUBLIC OF)": "IR",
    "LAO PEOPLE'S DEMOCRATIC REPUBLIC": "LA", "LIBYAN ARAB JAMAHIRIYA": "LY", "MYANMAR": "MM",
    "NETHERLANDS (KINGDOM OF THE)": "NL", "REPUBLIC OF KOREA": "KR", "REPUBLIC OF MOLDOVA": "MD",
    "RUSSIAN FEDERATION": "RU", "SAINT KITTS AND NEVIS": "KN", "SAINT LUCIA": "LC",
    "SAINT VINCENT AND THE GRENADINES": "VC", "SAO TOME AND PRINCIPE": "ST", "SERBIA": "YU",
    "SWAZILAND": "SZ", "SYRIAN ARAB REPUBLIC": "SY", "THE FORMER YUGOSLAV REPUBLIC OF MACEDONIA": "MK",
    "TRINIDAD AND TOBAGO": "TT", "T\u00dcRK\u00ddYE": "TR", "T\u00dcRK\u0130YE": "TR",
    "UNITED REPUBLIC OF TANZANIA": "TZ", "VENEZUELA (BOLIVARIAN REPUBLIC OF)": "VE", "VIET NAM": "VN",
}
EXTRA_CSV = None   # set to a UN Digital Library voting CSV to append sessions after 2019


def _impute_issues(rc_labeled, texts):
    """Issue codes are missing in UN Digital Library exports; predict them from text with a
    one-vs-rest logistic model trained on the hand-coded unvotes roll calls."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    icols = ["issue_co", "issue_di", "issue_ec", "issue_hr", "issue_me", "issue_nu"]
    lab = rc_labeled[rc_labeled["session"] >= 46]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english")
    Xl = vec.fit_transform(lab["text"]); Xn = vec.transform(texts)
    out = {}
    for c in icols:
        y = lab[c].values
        clf = LogisticRegression(C=5.0, max_iter=2000, class_weight="balanced").fit(Xl, y)
        out[c] = (clf.predict_proba(Xn)[:, 1] >= 0.5).astype(int)
    return pd.DataFrame(out)


def _load_undl(path, rc_unvotes, codes_by_upper, first_session):
    """Read a UN Digital Library voting CSV (ms_name, ms_vote, date, resolution, title, ...) and return
    (rolls, votes) for sessions >= first_session, in the same schema as the unvotes tables."""
    df = pd.read_csv(path, low_memory=False)
    dt = pd.to_datetime(df["date"])
    # session from the date (also places emergency special session votes, e.g. ES-11, in the regular session)
    df["session"] = (dt.dt.year - 1945 - (dt.dt.month < 9).astype(int)).astype(int)
    df = df[df["session"] >= first_session].copy()
    df["date"] = dt[df.index].dt.strftime("%Y-%m-%d")
    df["country_code"] = df["ms_name"].map(lambda n: UNDL_NAME_FIX.get(n, codes_by_upper.get(n)))
    df = df.dropna(subset=["country_code"])
    df = df[df["ms_vote"].isin(["Y", "A", "N"])]                    # X = absent / non-voting
    keys = df[["resolution", "date", "title", "session"]].drop_duplicates(["resolution", "date"]).reset_index(drop=True)
    keys["rcid"] = 900000 + np.arange(len(keys))
    rolls = pd.DataFrame({"rcid": keys["rcid"], "session": keys["session"], "date": keys["date"],
                          "unres": keys["resolution"], "short": keys["title"].fillna("").astype(str), "descr": ""})
    rolls["year"] = pd.to_datetime(rolls["date"]).dt.year
    rolls["importantvote"] = 0; rolls["amend"] = 0; rolls["para"] = 0
    rolls["text"] = (rolls["short"] + " . ").map(clean_text)
    rolls["title"] = rolls["short"].map(clean_text)
    iss = _impute_issues(rc_unvotes, rolls["text"])
    for c in iss.columns:
        rolls[c] = iss[c].values
    rolls["issue_none"] = (iss.sum(axis=1) == 0).astype(int).values
    df = df.merge(keys[["resolution", "date", "rcid"]], on=["resolution", "date"])
    votes = pd.DataFrame({"rcid": df["rcid"], "country_code": df["country_code"],
                          "country": df["ms_name"].str.title(), "vote": df["ms_vote"].map({"Y": "yes", "A": "abstain", "N": "no"})})
    return rolls, votes


def load(min_session: int = 46) -> UNData:
    _ensure_files()
    v = pyreadr.read_r(os.path.join(DATA_DIR, "un_votes.rda"))["un_votes"]
    rc = pyreadr.read_r(os.path.join(DATA_DIR, "un_roll_calls.rda"))["un_roll_calls"]
    iss = pyreadr.read_r(os.path.join(DATA_DIR, "un_roll_call_issues.rda"))["un_roll_call_issues"]

    rc = rc.copy()
    rc["rcid"] = rc["rcid"].astype(int)
    rc["session"] = rc["session"].astype(int)
    rc["year"] = pd.to_datetime(rc["date"]).dt.year
    for col in ["importantvote", "amend", "para"]:
        rc[col] = pd.to_numeric(rc[col], errors="coerce").fillna(0).astype(int)
    rc["short"] = rc["short"].fillna("").astype(str)
    rc["descr"] = rc["descr"].fillna("").astype(str)
    rc["text"] = (rc["short"] + " . " + rc["descr"]).map(clean_text)
    rc["title"] = rc["short"].map(clean_text)

    # Issue codes (multi-label, 6 categories)
    iss = iss.copy()
    iss["rcid"] = iss["rcid"].astype(int)
    issue_dummies = pd.crosstab(iss["rcid"], iss["short_name"]).clip(upper=1)
    issue_dummies.columns = ["issue_" + c for c in issue_dummies.columns]
    rc = rc.merge(issue_dummies, left_on="rcid", right_index=True, how="left")
    icols = [c for c in rc.columns if c.startswith("issue_")]
    rc[icols] = rc[icols].fillna(0).astype(int)
    rc["issue_none"] = (rc[icols].sum(axis=1) == 0).astype(int)

    if EXTRA_CSV:
        codes_by_upper = {str(n).upper(): c for n, c in
                          v.dropna(subset=["country_code"]).drop_duplicates("country_code")[["country", "country_code"]].values}
        ext_rc, ext_v = _load_undl(EXTRA_CSV, rc, codes_by_upper, first_session=int(rc["session"].max()) + 1)
        rc = pd.concat([rc, ext_rc], ignore_index=True)
        v = pd.concat([v.assign(vote=v["vote"].astype(str)), ext_v], ignore_index=True)
        icols_all = [c for c in rc.columns if c.startswith("issue_")]
        rc[icols_all] = rc[icols_all].fillna(0).astype(int)

    rc = rc[rc["session"] >= min_session].copy()

    def split_of(s):
        if TRAIN_SESSIONS[0] <= s <= TRAIN_SESSIONS[1]:
            return "train"
        if VAL_SESSIONS[0] <= s <= VAL_SESSIONS[1]:
            return "val"
        if TEST_SESSIONS[0] <= s <= TEST_SESSIONS[1]:
            return "test"
        return "other"

    rc["split"] = rc["session"].map(split_of)

    v = v.copy()
    v["rcid"] = v["rcid"].astype(int)
    v = v.dropna(subset=["country_code"])
    v["country_code"] = v["country_code"].astype(str)
    v["y"] = v["vote"].astype(str).map(VOTE_CODE).astype(int)
    v = v.merge(rc[["rcid", "session", "split"]], on="rcid", how="inner")
    v = v[["rcid", "country_code", "country", "y", "session", "split"]]

    # Keep roll calls with at least 30 recorded votes (drops procedural noise)
    cnt = v.groupby("rcid").size()
    keep = cnt[cnt >= 30].index
    v = v[v["rcid"].isin(keep)]
    rc = rc[rc["rcid"].isin(keep)].reset_index(drop=True)

    # Recurring-title flag: did the same cleaned title appear in an earlier split?
    train_titles = set(rc.loc[rc["split"] == "train", "title"]) - {""}
    rc["seen_title"] = rc["title"].isin(train_titles).astype(int)

    names = v.drop_duplicates("country_code").set_index("country_code")["country"].astype(str).to_dict()
    countries = sorted(v["country_code"].unique())
    return UNData(votes=v.reset_index(drop=True), rolls=rc, countries=countries, country_names=names)


if __name__ == "__main__":
    d = load()
    print(d.rolls["split"].value_counts())
    print(d.votes.groupby("split")["y"].value_counts(normalize=True).unstack())
    print("countries", len(d.countries))
    print("test seen-title share", d.rolls.loc[d.rolls.split == "test", "seen_title"].mean())
    print(d.rolls.loc[d.rolls.split == "test", ["title", "text"]].sample(5, random_state=0).to_string())
