"""Matched ablation (Shavrina's fkn_ablation.py logic) with per-user results saved, so every method can be split by
cohort. Same windows, candidates, features, seeds, trees and objective; only the asset text similarity changes
(Qwen PromptEOL vs character TF-IDF). Writes to shreyber/outputs; Shavrina's matched_control.json is untouched.
"""
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cohorts  # noqa: E402,F401  (sets sys.path for final_project, src and hw3)
import fkn_run as f  # noqa: E402
from data import ndcg10  # noqa: E402

OUT = HERE / "outputs"


def main():
    cohorts.set_cache()
    t0 = time.perf_counter()
    _, reserved = f.read_protocol()
    d = f.as_of(f.r.load_raw(f.DATA), f.FINAL, "starter")
    parts, cols = [], None
    for c, end in f.r.windows("2021-06-01", 12):
        df = f.frame(d, c)
        sp = f.r.make_split(d, c, end)
        df = df[df.user.isin(sp.warm)].copy().sort_values("user", kind="stable")
        df["label"] = [int(i in sp.truth[u]) for u, i in zip(df.user, df.item)]
        if cols is None:
            cols = f.r.feats_for(f.r.CONFIGS["rebuy_assetllm"], [c for c in df if c not in ("asset_id", "nrel")])
        parts.append(df[cols + f.r.ASSET_TFIDF + ["label", "user"]])
    train = pd.concat(parts, ignore_index=True).sort_values("user", kind="stable")
    del parts
    prep = time.perf_counter() - t0
    group = train.groupby("user", sort=False).size()
    cfg = json.loads((f.ROOT / "hw3/outputs/D0_full/run_manifest.json").read_text())["runtime"]
    held = f.frame(d, "2021-06-01")
    sp = f.r.make_split(d, "2021-06-01", "2021-07-31")
    roster = sorted((set(sp.past.query("transactionType=='Buy'").customerID)
                     & set(d["customers"].loc[d["customers"].ts < "2021-06-01", "customerID"])) - set(reserved))
    held = held[held.user.isin(roster)]
    per = pd.DataFrame(index=pd.Index(roster, name="user_id"))
    times = {}
    for kind in ("qwen", "tfidf"):
        features = [s.replace("a_llm_", "a_tfidf_") if kind == "tfidf" else s for s in cols]
        scores = np.zeros(len(held))
        ds = lgb.Dataset(train[features], train.label, group=group, free_raw_data=False)
        t = time.perf_counter()
        for seed in range(3):
            m = lgb.train(dict(cfg["params"], seed=seed, num_threads=4), ds, 357)
            scores += m.predict(held[features], num_threads=4)
            print(kind, seed, flush=True)
        times[kind] = time.perf_counter() - t
        ranked = f.rank(held, scores).groupby("user").item.agg(list)
        per[f"ndcg_{kind}"] = [ndcg10(ranked[u], sp.truth[u]) if u in ranked and sp.truth.get(u) else 0.0
                               for u in roster]
    per["nonempty"] = [bool(sp.truth.get(u)) for u in roster]
    per.to_csv(OUT / "matched_ablation_per_user_2021-06-01.csv")
    delta = (per.ndcg_qwen - per.ndcg_tfidf).values
    rng = np.random.default_rng(42)
    ci = np.quantile([rng.choice(delta, len(delta)).mean() for _ in range(10000)], [0.025, 0.975])
    active = int(per.nonempty.sum())
    result = dict(users=len(roster), active=active,
                  all={"qwen": float(per.ndcg_qwen.mean()), "tfidf": float(per.ndcg_tfidf.mean())},
                  nonempty={"qwen": float(per.loc[per.nonempty, "ndcg_qwen"].mean()),
                            "tfidf": float(per.loc[per.nonempty, "ndcg_tfidf"].mean())},
                  delta_all=float(delta.mean()), ci=ci.tolist(),
                  prep_seconds=prep, fit_and_scoring_seconds=times, rows=len(train),
                  shavrina_recorded=json.loads((f.OUT / "matched_control.json").read_text()))
    (OUT / "matched_ablation_2021-06-01.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
