# Cohorts and cold-start users on the final FKN architecture

Individual analysis by Anna Shreyber, built on the final FKN architecture by Anastasia Shavrina (`final_project/fkn` in the shared project). This folder contains only Anna's work. The FKN code and the team pipeline live in the shared repository (DimSum).

Warm checkpoint results reuse the fitted FKN trees. The cold-only model and matched text ablation use separate development fits. The compression experiment scores nearest neighbours directly.

## Individual research question

Anna's question in the shared README: *does the effect of compression differ between investors with sparse and extensive transaction histories?*

This folder answers it directly:

- **Does the effect of compression on nDCG@10 differ between sparse and heavy histories?** Yes, and the direction depends on the reducer. PCA-2 hurts sparse investors (interaction −0.014, 95% CI [−0.022; −0.007]) while the heavy-group estimate is +0.001 with an interval spanning zero. UMAP-8 and UMAP-2 hurt heavy investors more than sparse ones (interaction +0.013 [+0.005; +0.020] and +0.011 [+0.002; +0.020]). Replicated on the 2021-03-01 window. Details below.
- Does FKN's advantage over popularity depend on purchase history (sparse, medium, heavy) and on sector diversity? Yes: the gap grows with history.
- How do cold users (no purchase history before the cut-off) fare, and can a separate model serve them? A separate cold-start model beats masked FKN on cold users, and is not significantly different from popularity.
- Do PCA and UMAP of investor embeddings separate these cohorts? PCA-2 and PCA-3 do; UMAP-2 does not.

The compression experiment scores purchases from neighbours in the Qwen3.5 investor embedding space. Its estimates apply to that standalone method and its legacy inputs. Measuring the effect in a full reranker requires a matched reranker experiment and cutoff-approved investor vectors. Running the historical compression experiment from scratch requires the separate investor embedding archive described below.

## Pipeline

The analysis runs on the same final FKN pipeline as the official submission, with these additions.

1. **Cohorts.** Warm users (at least one purchase before the cut-off) and cold users. Warm users are grouped by purchase history (sparse 1–4, medium 5–9, heavy 10+), sector diversity (1 sector, 2–3, 4+), and whether they bought in the window (repeat only, all new, mixed).
2. **Patch for cold users** (`patch/extra_users.patch`). Adds an `extra_users` parameter to FKN's `src/features.py`, so cold users can be scored with the same code path. Warm-user features and scores do not change: the warm mean is identical with and without cold users (0.091414).
3. **Cold-start model.** LightGBM LambdaRank, trained only on cold users in four monthly windows (2020-10 to 2021-04 cut-offs), with the test window always later than the training labels. Features are only what a cold user has: popularity over several horizons, asset attributes, the investor profile at the cut-off. Hyperparameters come from FKN's `run_manifest.json`.
4. **Combined model.** Warm users get FKN's ranking, cold users get the cold-start model. Evaluated on all users of the 2021-06-01 window.
5. **Ablation** Qwen vs TF-IDF for asset text, with per-user results saved, so it can be split by cohort.
6. **Paired comparison** with latest buy on the 500 official users, by history group.
7. **PCA and UMAP** of investor embeddings, coloured by cohort, with a parameter sweep.
8. **Compression and nDCG@10 by history.** User-kNN on Qwen3.5 investor embeddings, uncompressed and compressed to 128, 32, 8 and 2 dimensions by PCA or UMAP. Each variant is paired against the uncompressed one within sparse, medium and heavy histories, with the sparse-minus-heavy interaction (`shreyber/compression_cohorts.py`). Runs on windows 2021-06-01 and 2021-03-01.

## Best result

Window 2021-06-01, 60 days, 23,124 users (1,759 with a purchase).

| Method | All users | With a purchase |
|---|---|---|
| Combined (FKN warm, cold-start cold) | 0.0398 | 0.5233 |
| FKN with cold features masked | 0.0395 | 0.5196 |
| Popularity | 0.0225 | 0.2956 |
| Cold-start model (cold users only) | 0.0007 | 0.1551 |

- Combined vs popularity, all users: +0.0173 [+0.0159; +0.0188].
- Combined vs FKN with masking, all users: +0.00029 [+0.00016; +0.00043]. Small but significant; it comes from the cold users.
- Cold users with a purchase (62): cold-start model 0.155 vs masked FKN 0.049, difference +0.107 [+0.065; +0.152]. Against popularity (0.148), +0.007 [−0.049; +0.063], not significant.

## Findings

- FKN beats popularity in every warm-user group, and the gap grows with purchase history: heavy 10+ investors score 0.299 against 0.156 for popularity.
- Among investors with a purchase, the score falls as diversification rises: 1 sector 0.642, 4+ sectors 0.455.
- Masked FKN is worse than popularity for cold users with a purchase. A separate cold-start model fixes most of that gap but does not beat popularity with statistical confidence (pooled across four windows: +0.026 [−0.001; +0.053]).
- The matched Qwen-minus-TF-IDF difference was +0.00012 with a 95% interval of [−0.00036, +0.00062]. An advantage for either representation remains unresolved.
- Against latest buy on the 500 official users, FKN gains +0.0091 [+0.0015; +0.0178]. The medium and heavy groups each had a point estimate near +0.020. Only the medium group’s nominal interval excluded zero. The analysis did not test a between-group difference.
- For cohort segmentation, PCA with 2–3 components separates warm from cold users and history groups better (silhouette 0.17–0.19) than UMAP-2 (near zero, negative by history). Cold users sit almost exactly at the global mean of the embedding space, so neighbour-based signals cannot separate them.
- **Compression and nDCG@10 by history (window 2021-06-01, 9,965 warm users, user-kNN on Qwen3.5 embeddings):**
  - Compression lowers nDCG overall, most at low dimensions. Uncompressed 0.0696; PCA-2 0.0552; UMAP-2 0.0613.
  - PCA-2 reduced the sparse score by 0.013, compared with a change of +0.001 for heavy investors. The medium group had the largest absolute loss (0.030).
  - UMAP-8 and UMAP-2 are worst for heavy investors: −0.015 [−0.023; −0.007] and −0.018 [−0.027; −0.009], against −0.002 and −0.007 for sparse investors.
  - The interaction (sparse minus heavy) is significant for PCA-2 (−0.014) and for UMAP-8 (+0.013) and UMAP-2 (+0.011). It is not significant for PCA-128, PCA-32, PCA-8 and UMAP-128.
  - Replicated on window 2021-03-01 (7,937 warm users): PCA-2 −0.013, UMAP-8 +0.017, UMAP-2 +0.011, all significant in the same direction.
  - Full table and intervals: `shreyber/REPORT_cohorts_cold.md`, section 11.

Full tables, intervals, and limitations: `shreyber/REPORT_cohorts_cold.md`.

## Status and plan

| Item | Status |
|---|---|
| Cohort analysis on FKN, 2021-06-01 | Done |
| Cold-start model, four windows | Done |
| Combined model, all methods by cohort | Done |
| Ablation Qwen vs TF-IDF by cohort | Done |
| Paired comparison with latest buy | Done |
| PCA/UMAP maps and sweep | Done |
| Compression effect on nDCG@10 by history cohort (research question) | Done on windows 2021-06-01 and 2021-03-01 |
| Replay check of the official file | Done; differs from the recorded file (likely BLAS), not resolved |
| 30-day HW3 window | Not done; needs the HW3 starter files at commit `2f5d110` |

## Data

- FAR-Trans dataset (CC-BY 4.0). Not stored in this repository. Download `FAR-Trans.zip` from https://researchdata.gla.ac.uk/1658/ (DOI 10.5525/gla.researchdata.1658) and extract it to `data/FAR-Trans/` at the project root.
- Investor embeddings `emb.zip` (about 414 MB). Not stored in this repository: it exceeds GitHub's 100 MB file limit. It is used by the embedding-map cells and the compression cells. Set `EMB_ZIP` to its path to rerun them. The saved outputs are in `shreyber/outputs/` (`embedding_maps/`, `compression_*`), so the results can be checked without the archive.

## Shared-repository dependencies

The analysis imports code and data from the project root. Run it from a checkout of the shared repository where these exist:

- `final_project/`: FKN pipeline (`fkn_run.py`, `history.py`, `fkn/checkpoints/`, `fkn/development.json`, and the `local/` protocol and reference files). Added by Anastasia Shavrina; the analysis does not run until it is there.
- `src/`: `data.py` and `features.py`, the original before the patch.
- `hw2/far-trans/starter.py` and `hw2/far-trans-llm/data_adapter.py`.
- `hw3/rerank3.py` and `hw3/outputs/D0_full/run_manifest.json`.

## How to run

With this folder at `cohorts/` inside the project root:

```bash
cd cohorts
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export FKN_ROOT="$(cd .. && pwd)"          # project root with final_project/, src/, hw2/, hw3/, data/
export EMB_ZIP=/path/to/emb.zip            # only for the embedding-map and compression cells
# macOS: LightGBM needs libomp, which ships with scikit-learn
export DYLD_FALLBACK_LIBRARY_PATH="$(pwd)/.venv/lib/python3.11/site-packages/sklearn/.dylibs"
jupyter nbconvert --to notebook --execute --inplace shreyber_run_final.ipynb
```

`FKN_ROOT` is read by the notebook and by `shreyber/cohorts.py`. The notebook applies `patch/extra_users.patch` to `src/features.py` once, keeping the original as `src/features.py.orig`. A second run detects the patch and skips it.

To apply the patch by hand, run `patch -p1 < patch/extra_users.patch` from the project root on an unpatched `src/features.py`.

Each analysis script can also be run on its own, for example `python shreyber/cold_model.py 2021-06-01`, or `python shreyber/compression_cohorts.py 2021-06-01 2021-07-31` (needs `EMB_ZIP`).

## Citation

- FAR-Trans: J. Sanz-Cruzado, N. Droukas, and R. McCreadie, "FAR-Trans: An investment dataset for financial asset recommendation," IJCAI-2024 Workshop on Recommender Systems in Finance (Fin-RecSys), 2024. https://arxiv.org/abs/2407.08692
