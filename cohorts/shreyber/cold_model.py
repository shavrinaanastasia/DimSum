"""Anna's cold-start model: LightGBM LambdaRank trained only on cold users (no pre-cutoff buys).

Usage: python shreyber/cold_model.py [TEST_CUTOFF]   (default 2021-06-01)

Training cut-offs are the monthly dates 2 to 5 months before the test cut-off, each with a 60-day
label, so every label ends before the test cut-off. Hyper-parameters are Shavrina's manifest values.
Only features a cold user can have are used. Shavrina's masked model is compared only when the
test cut-off is 2021-06-01 or later, because her incumbent checkpoints were trained on windows that
end 2021-05-31.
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

TEST_DATE = sys.argv[1] if len(sys.argv) > 1 else "2021-06-01"
TEST = (TEST_DATE, str((pd.Timestamp(TEST_DATE) + pd.Timedelta(days=60)).date()))
def _train_cutoffs(test, n=4):
    out = []
    for k in range(2, 12):
        c = pd.Timestamp(test) - pd.DateOffset(months=k)
        if c + pd.Timedelta(days=60) <= pd.Timestamp(test):
            out.append(str(c.date()))
        if len(out) == n:
            break
    return sorted(out)


TRAIN_CUTOFFS = _train_cutoffs(TEST_DATE)
NASTYA_PER_USER = HERE / "outputs" / "dev_per_user_60d_2021-06-01.csv"
CACHE = HERE / "cache"
OUT = HERE / "outputs"
COLD_FEATS = ["pop7", "pop14", "pop30", "pop90", "pop180", "pop_all", "trend", "ret30", "ret90", "ret365",
              "vol90", "item_age", "i_rebuy30", "i_multi_share", "i_risk", "u_risk", "u_cap", "u_type",
              "u_risk_pred", "risk_gap", "pop_seg", "code_assetCategory", "code_assetSubCategory",
              "code_sector", "a_tfidf_max", "a_llm_max"]
PARAMS = json.loads((F.ROOT / "hw3/outputs/D0_full/run_manifest.json").read_text())["runtime"]["params"]
ROUNDS = 250


def cold_frame(d, date, end):
    """All cold users of the window as query users; label from the window's buys."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"cold_{date}_{end}.pkl"
    if f.exists():
        return pd.read_pickle(f)
    _, _, _, cold = C.universe(d, date, end)
    _, df = C.build(d, date, end, cold, extra_users=cold)
    df["cutoff"] = date
    df.to_pickle(f)
    return df


def train(frames):
    keep = [c for c in COLD_FEATS if all(c in f.columns for f in frames)]
    table = pd.concat([f.sort_values("user", kind="stable") for f in frames], ignore_index=True)
    group = table.groupby(["cutoff", "user"], sort=False).size().values
    ds = lgb.Dataset(table[keep], table.label, group=group)
    model = lgb.train(dict(PARAMS, objective="lambdarank", metric="None", seed=42, num_threads=4), ds, ROUNDS)
    return model, keep


def top10_ndcg(df, scores, truth, users):
    frame = df.assign(pred=scores).sort_values("pred", ascending=False, kind="stable")
    lists = frame.groupby("user", sort=False).head(10).groupby("user").item.agg(list)
    return pd.Series({u: (C.ndcg10(lists.get(u, []), truth[u]) if truth.get(u) else 0.0) for u in users})


def popularity_ndcg(split, buys, users):
    counts = buys.groupby("ISIN").customerID.nunique().reindex(split.items, fill_value=0)
    pop = list(np.lexsort((np.arange(len(counts)), -counts.values))[:10])
    return pd.Series({u: (C.ndcg10(pop, split.truth[u]) if split.truth.get(u) else 0.0) for u in users})


def main():
    data = as_of(r.load_raw(F.DATA), F.FINAL, "starter")
    C.set_cache()
    frames = [cold_frame(data, c, str((pd.Timestamp(c) + pd.Timedelta(days=60)).date())) for c in TRAIN_CUTOFFS]
    pos = [int(f.label.sum()) for f in frames]
    print("train cut-offs", TRAIN_CUTOFFS, "positives", pos, flush=True)
    model, keep = train(frames)
    model.save_model(str(CACHE / f"cold_lambdarank_{TEST_DATE}.txt"))

    test = cold_frame(data, TEST[0], TEST[1])
    split, buys, _, cold = C.universe(data, TEST[0], TEST[1])
    res = pd.DataFrame(index=pd.Index(cold, name="user_id"))
    res["nonempty"] = [bool(split.truth.get(u)) for u in res.index]
    res["ndcg_cold_model"] = top10_ndcg(test, model.predict(test[keep], num_threads=4), split.truth, cold)
    res["ndcg_popularity"] = popularity_ndcg(split, buys, cold)
    compare = ["ndcg_cold_model", "ndcg_popularity"]
    if TEST_DATE == "2021-06-01":
        per = pd.read_csv(NASTYA_PER_USER, index_col=0)
        res["ndcg_nastya_masked"] = per.reindex(res.index)["ndcg_model"].values
        compare.append("ndcg_nastya_masked")
    res.to_csv(OUT / f"cold_model_per_user_60d_{TEST_DATE}.csv")
    ne = res[res.nonempty]
    print("users", len(res), "nonempty", len(ne), flush=True)
    print("mean all:", res[compare].mean().round(5).to_dict())
    print("mean nonempty:", ne[compare].mean().round(4).to_dict())
    rng = np.random.default_rng(0)

    def ci(a, b):
        d = (ne[a] - ne[b]).values
        m = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
        return [round(float(d.mean()), 4), round(float(np.quantile(m, 0.025)), 4), round(float(np.quantile(m, 0.975)), 4)]

    comp = {f"cold_model - {b.replace('ndcg_', '')}": ci("ndcg_cold_model", b) for b in compare[1:]}
    print("paired difference on nonempty cold users (mean, 2.5%, 97.5%):", comp)
    (OUT / f"cold_model_comparison_60d_{TEST_DATE}.json").write_text(json.dumps(
        {"test": TEST_DATE, "train_cutoffs": TRAIN_CUTOFFS, "train_positives": pos, "features": keep,
         "users": len(res), "nonempty": len(ne), "comparison": comp}, indent=2))


if __name__ == "__main__":
    main()
