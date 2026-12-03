"""Combined model on the 2021-06-01 window (60 days): Shavrina's ensemble for warm users, Anna's cold model
for cold users. Every method is scored per user and split by cohort.

Methods (per user): combined, nastya_warm_only (Shavrina's ensemble, cold users masked),
nastya_unmasked (ensemble on cold rows as built), cold_model (cold users only), popularity.
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cohorts as C  # noqa: E402
import fkn_run as F  # noqa: E402
import rerank3 as r  # noqa: E402
from history import as_of  # noqa: E402

DATE, END = "2021-06-01", "2021-07-31"
OUT = HERE / "outputs"
COLD_MODEL = HERE / "cache" / "cold_lambdarank_2021-06-01.txt"


def main():
    d = as_of(r.load_raw(F.DATA), F.FINAL, "starter")
    C.set_cache()
    split, buys, warm, cold = C.universe(d, DATE, END)
    users = warm + cold
    split, df = C.build(d, DATE, END, users, extra_users=cold)
    cold_rows = df.user.isin(set(cold)).values

    nastya = F.incumbent_rank(df).values
    cold_model = lgb.Booster(model_file=str(COLD_MODEL))
    cold_raw = cold_model.predict(df[cold_model.feature_name()], num_threads=4)
    combined = np.where(cold_rows, cold_raw, nastya)

    masked = df.copy()
    masked.loc[cold_rows, C.COLD_MASK] = np.nan
    masked_rank = F.incumbent_rank(masked).values

    pop = C.popularity_list(split, buys)
    pop_lists = {u: pop for u in users}
    methods = {
        "combined": C.top_lists(df, combined),
        "nastya_warm_only": C.top_lists(df, masked_rank),
        "nastya_unmasked": C.top_lists(df, nastya),
        "cold_model": C.top_lists(df.loc[cold_rows], cold_raw[cold_rows]),
        "popularity": pop_lists,
    }

    per = pd.DataFrame(index=pd.Index(users, name="user_id"))
    per["is_cold"] = per.index.isin(set(cold))
    per["nonempty"] = [bool(split.truth.get(u)) for u in per.index]
    past = buys.groupby("customerID").ISIN.agg(set)
    per["history_n"] = past.reindex(per.index).map(lambda s: len(s) if isinstance(s, set) else 0)
    per["history"] = per.history_n.map(C.history_group)
    per["diversity"] = [C.diversity_group(split, buys, u) if u not in set(cold) else "n/a" for u in per.index]

    seen = {u: {split.item_ix[i] for i in past.get(u, set()) if i in split.item_ix} for u in per.index}

    def repeat_kind(u):
        rel = split.truth.get(u, set())
        if not rel:
            return "no purchase"
        s = seen[u]
        return "repeat_only" if rel <= s else "all_new" if rel.isdisjoint(s) else "mixed"

    per["repeat_kind"] = [repeat_kind(u) for u in per.index]
    for name, lists in methods.items():
        if name == "cold_model":
            per[f"ndcg_{name}"] = C.score_ndcg(split, lists, cold).reindex(per.index)
        else:
            per[f"ndcg_{name}"] = C.score_ndcg(split, lists, users)
    per.to_csv(OUT / "combined_per_user_60d_2021-06-01.csv")

    groups = {"all": per.index, "warm": per.index[~per.is_cold], "cold": per.index[per.is_cold],
              "sparse_1-4": per.index[per.history == "sparse_1-4"],
              "medium_5-9": per.index[per.history == "medium_5-9"],
              "heavy_10+": per.index[per.history == "heavy_10+"],
              "div_1": per.index[per.diversity == "div_1"], "div_2-3": per.index[per.diversity == "div_2-3"],
              "div_4+": per.index[per.diversity == "div_4+"],
              "div_no_sector": per.index[per.diversity == "div_no_sector"],
              "repeat_only": per.index[per.repeat_kind == "repeat_only"],
              "all_new": per.index[per.repeat_kind == "all_new"],
              "mixed": per.index[per.repeat_kind == "mixed"]}
    rows = []
    cols = [c for c in per.columns if c.startswith("ndcg_")]
    for g, idx in groups.items():
        sub = per.loc[idx]
        ne = sub.nonempty
        for c in cols:
            vals = sub[c].dropna()
            if vals.empty:
                continue
            rows.append(dict(cohort=g, users=len(sub), nonempty=int(ne.sum()), method=c.replace("ndcg_", ""),
                             mean_all=float(vals.mean()),
                             mean_nonempty=float(sub.loc[ne, c].mean()) if ne.any() else np.nan))
    table = pd.DataFrame(rows)
    table.round(5).to_csv(OUT / "combined_cohort_table_60d_2021-06-01.csv", index=False)

    rng = np.random.default_rng(42)

    def ci(a, b, subset):
        x = (per.loc[subset, a] - per.loc[subset, b]).values
        m = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
        return dict(mean=float(x.mean()), ci_low=float(np.quantile(m, 0.025)), ci_high=float(np.quantile(m, 0.975)))

    everyone = per.index
    summary = {
        "users": len(per), "nonempty": int(per.nonempty.sum()),
        "combined_vs_popularity_all": ci("ndcg_combined", "ndcg_popularity", everyone),
        "combined_vs_nastya_warm_only_all": ci("ndcg_combined", "ndcg_nastya_warm_only", everyone),
        "combined_vs_popularity_cold_nonempty": ci("ndcg_combined", "ndcg_popularity",
                                                   per.index[per.is_cold & per.nonempty]),
        "combined_vs_nastya_warm_only_cold_nonempty": ci("ndcg_combined", "ndcg_nastya_warm_only",
                                                         per.index[per.is_cold & per.nonempty]),
        "warm_nastya_unchanged_by_cold_patch": bool(np.allclose(
            per.loc[~per.is_cold, "ndcg_nastya_unmasked"], per.loc[~per.is_cold, "ndcg_nastya_warm_only"])),
    }
    (OUT / "combined_summary_60d_2021-06-01.json").write_text(json.dumps(summary, indent=2))
    print(table[table.cohort == "all"].round(4).to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
