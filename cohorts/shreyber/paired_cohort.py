"""Paired comparison of Shavrina's official file against latest buy, split by cohort (the 500 official users).

Reads the frozen predictions and the classical file exactly as fkn_paired.py does, computes per-user
nDCG@10 for both, and reports the paired difference overall and by history group. Writes to shreyber/outputs.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cohorts as C  # noqa: E402,F401  (sets sys.path)
from fkn_run import DATA, OUT, RELEASE, ROOT, read_protocol  # noqa: E402

p, users = read_protocol()
lock = json.loads((OUT / "evaluated.json").read_text(encoding="utf-8-sig"))
csv = OUT / "predictions.csv"
assert hashlib.sha256(csv.read_bytes()).hexdigest() == lock["predictions_sha256"]
sys.path.insert(0, str(RELEASE))
from far_trans_starter import starter  # noqa: E402

assets, _, history, truth, _, _ = starter.load_data(DATA, p["cutoff"], p["horizon_days"])
classic = ROOT / "final_project/local/fkn_classical/predictions.csv"
cols = {}
for file, name in [(csv, "DimSum"), (classic, "latest_buy")]:
    table = pd.read_csv(file)
    order = table[table.method.eq(name)].sort_values("rank").groupby("user_id").ISIN.agg(list)
    cols[name] = np.array([starter.ndcg10(order[u], truth.get(u, set())) for u in users])
per = pd.DataFrame({"user_id": users, "ndcg_dimsum": cols["DimSum"], "ndcg_latest_buy": cols["latest_buy"]})
per["delta"] = per.ndcg_dimsum - per.ndcg_latest_buy
per["nonempty"] = [bool(truth.get(u)) for u in users]
per["history_n"] = [len(history.get(u, {})) for u in users]
per["history"] = per.history_n.map(C.history_group)
SHREYBER_OUT = HERE / "outputs"
per.to_csv(SHREYBER_OUT / "paired_cohort_per_user.csv", index=False)

rng = np.random.default_rng(42)


def stats(sub):
    x = sub.delta.values
    if len(x) == 0:
        return dict(users=0)
    m = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
    return dict(users=len(x), nonempty=int(sub.nonempty.sum()), mean_delta=float(x.mean()),
                ci_low=float(np.quantile(m, 0.025)), ci_high=float(np.quantile(m, 0.975)),
                better=int((x > 0).sum()), worse=int((x < 0).sum()), tied=int((x == 0).sum()))


result = {"all": stats(per)}
for g in ["sparse_1-4", "medium_5-9", "heavy_10+", "cold"]:
    result[g] = stats(per[per.history == g])
(SHREYBER_OUT / "paired_cohort_2021-09-01.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
