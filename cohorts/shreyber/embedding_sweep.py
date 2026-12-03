"""Sweep of PCA dimensions and UMAP settings on Shavrina's investor embeddings (qwen35, 2021-06-01).

For each configuration: how well the map separates warm from cold users and the purchase-history groups
(silhouette on cosine distance, on a fixed random sample). PCA also reports explained variance.
Analytical only, as in embedding_maps.py.
"""
import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import umap

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs" / "embedding_maps"
OUT.mkdir(parents=True, exist_ok=True)
ZIP = Path(os.environ.get("EMB_ZIP", "/Users/annashreyber/Downloads/emb.zip"))
CUT = "2021-06-01"
SEED = 42
SAMPLE = 6000


def load_embeddings():
    with zipfile.ZipFile(ZIP) as z:
        E = np.load(io.BytesIO(z.read(f"emb/qwen35_{CUT}.npy"))).astype(np.float32)
        users = z.read(f"emb/qwen35_{CUT}.users.txt").decode().split()
    return E, users


def labels(users):
    per = pd.read_csv(HERE / "outputs" / "dev_per_user_60d_2021-06-01.csv", index_col=0)
    df = pd.DataFrame(index=pd.Index(users, name="user_id"))
    df["in_june"] = df.index.isin(per.index)
    per = per.reindex(df.index)
    df["warm_cold"] = np.where(~df.in_june, "none", np.where(per.is_cold.fillna(False).astype(bool), "cold", "warm"))
    df["history"] = per.history.fillna("none")
    return df


def scores(X, lab, sample):
    out = {}
    cold = (lab.warm_cold.values[sample] == "cold").astype(int)
    keep = lab.in_june.values[sample]
    s = sample[keep]
    out["silhouette_warm_cold"] = float(silhouette_score(X[s], (lab.warm_cold.values[s] == "cold").astype(int),
                                                         metric="cosine"))
    h = lab.history.values[s]
    m = np.isin(h, ["sparse_1-4", "medium_5-9", "heavy_10+"])
    out["silhouette_history"] = float(silhouette_score(X[s][m], h[m], metric="cosine"))
    return out


def main():
    E, users = load_embeddings()
    lab = labels(users)
    rng = np.random.default_rng(SEED)
    sample = rng.choice(len(E), size=min(SAMPLE, len(E)), replace=False)
    rows = []

    for k in [2, 3, 5, 10, 32]:
        pca = PCA(n_components=k, random_state=SEED)
        X = pca.fit_transform(E)
        row = dict(method="PCA", components=k, n_neighbors=None, min_dist=None,
                   explained_variance=float(pca.explained_variance_ratio_.sum()))
        row.update(scores(X, lab, sample))
        rows.append(row)
        print(row, flush=True)

    umap_cfgs = [(2, 15, 0.1), (2, 30, 0.1), (2, 50, 0.1), (2, 30, 0.0), (2, 30, 0.5), (32, 30, 0.1)]
    for dim, nn, md in umap_cfgs:
        X = umap.UMAP(n_components=dim, n_neighbors=nn, min_dist=md, metric="cosine",
                      random_state=SEED, n_jobs=1).fit_transform(E)
        row = dict(method="UMAP", components=dim, n_neighbors=nn, min_dist=md, explained_variance=None)
        row.update(scores(X, lab, sample))
        rows.append(row)
        print(row, flush=True)

    table = pd.DataFrame(rows)
    table.round(4).to_csv(OUT / "embedding_sweep_2021-06-01.csv", index=False)
    (OUT / "embedding_sweep_2021-06-01.json").write_text(json.dumps(rows, indent=2))
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
