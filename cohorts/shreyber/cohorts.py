"""Anna's cohort and cold-start analysis on Shavrina's final FKN architecture.

Frozen pieces (not refit): the three incumbent LightGBM checkpoints, the candidate and feature
code in src/ and hw3/rerank3.py, and the reserved 500-user roster. The only code change is the
extra_users option in src/features.py, which appends cold users after the warm rows.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("FKN_ROOT", Path(__file__).resolve().parents[1])).resolve()
for p in [ROOT / "src", ROOT / "hw3", ROOT / "final_project"]:
    sys.path.insert(0, str(p))

import rerank3 as r  # noqa: E402
import fkn_run as F  # noqa: E402
from data import make_split, ndcg10  # noqa: E402
from features import Signals, candidates, feature_frame  # noqa: E402
from history import approved_profiles  # noqa: E402

COLD_MASK = ["u_risk", "u_cap", "u_type", "u_risk_pred", "risk_gap", "pop_seg"]
MISSING = {"", "nan", "Not_Available"}
RESERVED = (ROOT / "final_project/local/release/FAR_Trans_FKN_Final/users.txt").read_text().split()


def set_cache():
    r.CACHE = F.OUT / "checkpoints"


def universe(d, date, end, reserved=RESERVED):
    split = make_split(d, date, end)
    buys = split.past[split.past.transactionType == "Buy"]
    buyers = set(buys.customerID)
    known = set(d["customers"].loc[d["customers"].ts < date, "customerID"])
    res = set(reserved)
    warm = sorted((buyers & known) - res)
    cold = sorted((known - buyers) - res)
    return split, buys, warm, cold


def build(d, date, end, users, extra_users):
    monthly = dict(d, customers=approved_profiles(d["customers"], date))
    split = make_split(monthly, date, end)
    sg = Signals(split, customers=monthly["customers"], extra_users=extra_users)
    bknn = sg.userknn(sg.Xd365, users, k=50)
    df = feature_frame(sg, users, candidates(sg, users, bknn, n=50), {"uknn": bknn})
    pair, user = r.rebuy_features(split, sg)
    r.add_rebuy(df, sg, pair, user)
    r.add_asset_sim(df, sg, r.asset_vectors(split, "tfidf"), "a_tfidf")
    r.add_asset_sim(df, sg, r.asset_vectors(split, "llm"), "a_llm")
    df["inv_llm"] = np.nan
    df["inv_llm_rank"] = np.nan
    df["label"] = [int(i in split.truth.get(u, ())) for u, i in zip(df.user, df.item)]
    r.add_extra(df, split.items, *r.extra_features(d["tx"], date))
    return split, df


def top_lists(df, pred):
    return df.assign(pred=pred).sort_values("pred", ascending=False, kind="stable").groupby(
        "user", sort=False).head(10).groupby("user").item.agg(list)


def score_ndcg(split, lists, users):
    out = {}
    for u in users:
        rel = split.truth.get(u, set())
        out[u] = ndcg10(lists.get(u, []), rel) if rel else 0.0
    return pd.Series(out)


def popularity_list(split, buys):
    counts = buys.groupby("ISIN").customerID.nunique()
    counts = counts.reindex(split.items, fill_value=0)
    order = np.lexsort((np.arange(len(counts)), -counts.values))
    return list(order[:10])


def history_group(n):
    return "cold" if n == 0 else "sparse_1-4" if n <= 4 else "medium_5-9" if n <= 9 else "heavy_10+"


def diversity_group(split, buys, u):
    isins = set(buys.loc[buys.customerID == u, "ISIN"])
    if not isins:
        return "n/a"
    sectors = split.assets.reindex(list(isins))["sector"].fillna("").astype(str).str.strip()
    k = len({s for s in sectors if s not in MISSING})
    return "div_no_sector" if k == 0 else "div_1" if k == 1 else "div_2-3" if k <= 3 else "div_4+"


def run_dev(d, date="2021-06-01", end="2021-07-31", baseline=None):
    """Score warm and cold universes with the frozen incumbent ensemble on the dev window."""
    set_cache()
    split, buys, warm, cold = universe(d, date, end)
    users = warm + cold
    split, df = build(d, date, end, users, extra_users=cold)
    warm_rows = df.user.isin(set(warm))
    cold_rows = df.user.isin(set(cold))

    raw_rank = F.incumbent_rank(df)
    raw_lists = top_lists(df, raw_rank)

    masked = df.copy()
    masked.loc[cold_rows, COLD_MASK] = np.nan
    masked_rank = F.incumbent_rank(masked)
    masked_lists = top_lists(masked, masked_rank)

    pop = popularity_list(split, buys)
    pop_lists = {u: pop for u in users}

    per = pd.DataFrame(index=pd.Index(users, name="user_id"))
    per["is_cold"] = per.index.isin(set(cold))
    per["nonempty"] = [bool(split.truth.get(u)) for u in per.index]
    per["ndcg_model"] = score_ndcg(split, masked_lists, users)
    per["ndcg_model_warm"] = score_ndcg(split, raw_lists, warm).reindex(per.index)
    per["ndcg_model_cold_unmasked"] = score_ndcg(split, raw_lists, cold).reindex(per.index)
    per["ndcg_popularity"] = score_ndcg(split, pop_lists, users)
    hist = buys.groupby("customerID").ISIN.nunique()
    per["history_n"] = hist.reindex(per.index).fillna(0).astype(int)
    per["history"] = per.history_n.map(history_group)
    per["diversity"] = [diversity_group(split, buys, u) if u in set(warm) else "n/a" for u in per.index]

    per.attrs["warm_roster_mean"] = float(per.loc[warm, "ndcg_model_warm"].mean())
    per.attrs["recorded_baseline"] = baseline
    return per, split
