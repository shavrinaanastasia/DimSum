"""Effect of embedding compression on nDCG@10, split by purchase-history cohort.

Anna's research question: does the effect of compressing LLM investor representations differ between investors
with sparse and extensive transaction histories? The ranker is the representation-based user-kNN of FKN's
features.py (same neighbour count, similarity and purchase weighting), applied to Qwen3.5 investor embeddings
without compression (1024-d) and compressed to 128, 32, 8 and 2 dimensions by PCA or UMAP. Each variant
is scored per warm user with the same nDCG@10 as the rest of the analysis, then paired against the
uncompressed embedding within each history group. The interaction is the sparse effect minus the heavy effect.

Usage: python shreyber/compression_cohorts.py <cutoff> <end>   (e.g. 2021-06-01 2021-07-31)
"""
import io
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import umap
from sklearn.decomposition import PCA

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cohorts as C  # noqa: E402
import fkn_run as F  # noqa: E402
import rerank3 as r  # noqa: E402
from history import as_of, approved_profiles  # noqa: E402
from data import make_split  # noqa: E402
from features import Signals, _l2  # noqa: E402

OUT = HERE / "outputs"
ZIP = Path(os.environ.get("EMB_ZIP", "/Users/annashreyber/Downloads/emb.zip"))
DIMS = [128, 32, 8, 2]
K = 50
SEED = 42
BOOT = 10000
GROUPS = ["sparse_1-4", "medium_5-9", "heavy_10+"]


def load_embeddings(cut):
    with zipfile.ZipFile(ZIP) as z:
        E = np.load(io.BytesIO(z.read(f"emb/qwen35_{cut}.npy"))).astype(np.float32)
        users = z.read(f"emb/qwen35_{cut}.users.txt").decode().split()
    assert len(users) == len(E)
    return E, users


def knn_scores(R, pool_rows, sg, targets):
    """FKN userknn logic: cosine on R over the pool of buyers, top-K neighbours weighted by similarity."""
    pool_users = [sg.users[i] for i in pool_rows]
    Rn = _l2(R)
    X = sg.Xd365[pool_rows]
    pos = {u: j for j, u in enumerate(pool_users)}
    out = {}
    for u in targets:
        j = pos[u]
        sims = Rn @ Rn[j]
        sims[j] = -np.inf
        nn = np.argpartition(-sims, K)[:K]
        out[u] = sims[nn] @ X[nn]
    return out


def main(cut, end):
    tag = f"{cut}_{end}"
    d = as_of(r.load_raw(F.DATA), F.FINAL, "starter")
    C.set_cache()
    _, buys, warm, cold = C.universe(d, cut, end)
    monthly = dict(d, customers=approved_profiles(d["customers"], cut))
    split = make_split(monthly, cut, end)
    sg = Signals(split, customers=monthly["customers"])
    E, emb_users = load_embeddings(cut)
    emb_row = {u: i for i, u in enumerate(emb_users)}
    pool_rows = np.array([i for i, u in enumerate(sg.users) if u in emb_row])
    pool_E = E[[emb_row[sg.users[i]] for i in pool_rows]]
    targets = [u for u in warm if u in emb_row and u in sg.uix]
    print(f"window {cut}..{end}: warm {len(warm)}, warm with embedding {len(targets)}, pool {len(pool_rows)}", flush=True)

    reps = {"uncompressed": pool_E}
    for dim in DIMS:
        reps[f"pca_{dim}"] = PCA(n_components=dim, random_state=SEED).fit(E).transform(pool_E)
        print("pca", dim, flush=True)
    for dim in DIMS:
        um = umap.UMAP(n_components=dim, n_neighbors=30, min_dist=0.1, metric="cosine",
                       random_state=SEED, n_jobs=1).fit(E)
        reps[f"umap_{dim}"] = um.transform(pool_E)
        print("umap", dim, flush=True)

    per = pd.DataFrame(index=pd.Index(targets, name="user_id"))
    per["nonempty"] = [bool(split.truth.get(u)) for u in per.index]
    hist = buys.groupby("customerID").ISIN.nunique()
    per["history_n"] = hist.reindex(per.index).fillna(0).astype(int)
    per["history"] = per.history_n.map(C.history_group)
    for name, R in reps.items():
        lists = {}
        scores = knn_scores(R, pool_rows, sg, targets)
        for u in targets:
            s = scores[u]
            top = np.argsort(-s, kind="stable")[:10]
            lists[u] = [int(i) for i in top]
        per[f"ndcg_{name}"] = C.score_ndcg(split, lists, targets)
        print(name, round(float(per[f"ndcg_{name}"].mean()), 5), flush=True)
    per.to_csv(OUT / f"compression_per_user_{tag}.csv")

    rng = np.random.default_rng(SEED)

    def boot(x):
        m = x[rng.integers(0, len(x), (BOOT, len(x)))].mean(1)
        return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))

    rows = []
    variants = [c for c in reps if c != "uncompressed"]
    for g in ["all"] + GROUPS:
        sub = per if g == "all" else per[per.history == g]
        for v in ["uncompressed"] + variants:
            col = f"ndcg_{v}"
            base = sub[f"ndcg_uncompressed"]
            diff = sub[col] - base
            lo, hi = boot(diff.values) if v != "uncompressed" else (np.nan, np.nan)
            rows.append(dict(group=g, users=len(sub), nonempty=int(sub.nonempty.sum()), variant=v,
                             ndcg_all=float(sub[col].mean()),
                             ndcg_nonempty=float(sub.loc[sub.nonempty, col].mean()) if sub.nonempty.any() else np.nan,
                             diff_vs_uncompressed=float(diff.mean()), ci_low=lo, ci_high=hi))
    table = pd.DataFrame(rows)
    table.round(5).to_csv(OUT / f"compression_by_cohort_{tag}.csv", index=False)

    inter = []
    for v in variants:
        sp = per[per.history == "sparse_1-4"]
        hv = per[per.history == "heavy_10+"]
        ds = (sp[f"ndcg_{v}"] - sp["ndcg_uncompressed"]).values
        dh = (hv[f"ndcg_{v}"] - hv["ndcg_uncompressed"]).values
        ms = ds[rng.integers(0, len(ds), (BOOT, len(ds)))].mean(1)
        mh = dh[rng.integers(0, len(dh), (BOOT, len(dh)))].mean(1)
        mi = ms - mh
        inter.append(dict(variant=v, sparse_minus_uncompressed=float(ds.mean()),
                          heavy_minus_uncompressed=float(dh.mean()),
                          sparse_minus_heavy=float(ds.mean() - dh.mean()),
                          ci_low=float(np.quantile(mi, 0.025)), ci_high=float(np.quantile(mi, 0.975))))
    inter = pd.DataFrame(inter)
    inter.round(5).to_csv(OUT / f"compression_interaction_{tag}.csv", index=False)
    summary = dict(window=[cut, end], warm_users=len(warm), targets=len(targets),
                   pool=int(len(pool_rows)), neighbours=K, seed=SEED,
                   umap=dict(n_neighbors=30, min_dist=0.1, metric="cosine"),
                   table=table.round(5).to_dict("records"), interaction=inter.round(5).to_dict("records"))
    (OUT / f"compression_summary_{tag}.json").write_text(json.dumps(summary, indent=2))
    print(table.round(4).to_string(index=False))
    print(inter.round(4).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
