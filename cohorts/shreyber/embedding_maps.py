"""PCA and UMAP maps of Shavrina's investor embeddings (qwen35, cut-off 2021-06-01), coloured by cohort.

Analytical only: the final FKN ranker does not use investor embeddings. Users without a June row
in shreyber/outputs/dev_per_user_60d_2021-06-01.csv are shown as 'not in June universe'.
"""
import io
import json
import os
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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


def load_embeddings():
    with zipfile.ZipFile(ZIP) as z:
        E = np.load(io.BytesIO(z.read(f"emb/qwen35_{CUT}.npy"))).astype(np.float32)
        users = z.read(f"emb/qwen35_{CUT}.users.txt").decode().split()
    assert len(users) == len(E)
    return E, users


def labels(users):
    per = pd.read_csv(HERE / "outputs" / "dev_per_user_60d_2021-06-01.csv", index_col=0)
    df = pd.DataFrame(index=pd.Index(users, name="user_id"))
    df["in_june"] = df.index.isin(per.index)
    per = per.reindex(df.index)
    df["group_warm_cold"] = np.where(~df.in_june, "not in June universe",
                                     np.where(per.is_cold.fillna(False).astype(bool), "cold", "warm"))
    df["history"] = per.history.fillna("not in June universe")
    df["diversity"] = per.diversity.fillna("not in June universe")
    df["bought_in_window"] = np.where(~df.in_june, "not in June universe",
                                      np.where(per.nonempty.fillna(False).astype(bool), "bought", "no purchase"))
    df["ndcg_model"] = per.ndcg_model
    return df


def sample_idx(n, k, rng):
    return rng.choice(n, size=min(k, n), replace=False)


def within_cos(rows, rng, k=1500):
    """Mean cosine between distinct users of one group (diagonal excluded)."""
    s = sample_idx(len(rows), k, rng)
    x = rows[s]
    sim = x @ x.T
    n = len(s)
    return float((sim.sum() - n) / (n * (n - 1))) if n > 1 else 1.0


def main():
    E, users = load_embeddings()
    lab = labels(users)
    rng = np.random.default_rng(SEED)
    pca = PCA(n_components=2, random_state=SEED)
    P = pca.fit_transform(E)
    reducer = umap.UMAP(n_components=2, n_neighbors=30, min_dist=0.1, metric="cosine",
                        random_state=SEED, n_jobs=1)
    U = reducer.fit_transform(E)
    coords = lab.copy()
    coords["pca1"], coords["pca2"] = P[:, 0], P[:, 1]
    coords["umap1"], coords["umap2"] = U[:, 0], U[:, 1]
    coords.to_csv(OUT / "coords_2021-06-01.csv")

    panels = [("group_warm_cold", "Warm vs cold"), ("history", "Purchase history"),
              ("diversity", "Sector diversity (warm)"), ("bought_in_window", "Bought in June window")]
    for name, xy in [("pca", (P[:, 0], P[:, 1])), ("umap", (U[:, 0], U[:, 1]))]:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        for ax, (col, title) in zip(axes.ravel(), panels):
            for val in sorted(lab[col].unique()):
                m = (lab[col] == val).values
                ax.scatter(xy[0][m], xy[1][m], s=2 if val != "not in June universe" else 1,
                           alpha=0.4 if val != "not in June universe" else 0.08, label=f"{val} ({m.sum()})")
            ax.set_title(f"{name.upper()}: {title}")
            ax.legend(markerscale=5, fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / f"{name}_by_cohort_2021-06-01.png", dpi=130)
        plt.close(fig)

    stats = {"cut_off": CUT, "users_in_embedding": len(users),
             "pca_explained_variance_2d": pca.explained_variance_ratio_.round(4).tolist(),
             "pca_explained_variance_2d_total": round(float(pca.explained_variance_ratio_.sum()), 4),
             "umap": {"metric": "cosine", "n_neighbors": 30, "min_dist": 0.1, "seed": SEED}}
    counts = lab.group_warm_cold.value_counts().to_dict()
    stats["group_counts"] = counts

    unit = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    cen = {}
    for col in ["group_warm_cold", "history", "diversity", "bought_in_window"]:
        for val in sorted(lab[col].unique()):
            if val == "not in June universe":
                continue
            m = (lab[col] == val).values
            c = unit[m].mean(0)
            c /= np.linalg.norm(c) + 1e-9
            cen[f"{col}={val}"] = dict(users=int(m.sum()),
                                       cos_to_global=round(float(c @ unit.mean(0) / (np.linalg.norm(unit.mean(0)) + 1e-9)), 4),
                                       mean_cos_within=round(within_cos(unit[m], rng), 4))
    stats["centroids"] = cen

    june = lab.in_june.values
    wc = lab.group_warm_cold.values
    idx = np.flatnonzero(june)
    sel = rng.choice(idx, size=min(6000, len(idx)), replace=False)
    stats["silhouette_warm_vs_cold_embedding_cosine"] = round(float(silhouette_score(
        unit[sel], (wc[sel] == "cold").astype(int), metric="cosine")), 4)
    hist_sel = sel[np.isin(lab.history.values[sel], ["sparse_1-4", "medium_5-9", "heavy_10+"])]
    stats["silhouette_history_embedding_cosine"] = round(float(silhouette_score(
        unit[hist_sel], lab.history.values[hist_sel], metric="cosine")), 4)
    stats["silhouette_warm_vs_cold_umap"] = round(float(silhouette_score(
        U[sel], (wc[sel] == "cold").astype(int))), 4)
    (OUT / "embedding_maps_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(json.dumps(stats, indent=2, ensure_ascii=False)[:3000])


if __name__ == "__main__":
    main()
