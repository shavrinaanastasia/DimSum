# DimSum · final FKN submission

This directory accompanies the single team prediction file. The release fixes 500 warm users, 785 eligible assets and a repeat-allowed 60-day purchase window beginning 1 September 2021. The prediction program verifies the release roster and four source CSVs against their SHA-256 values. The evaluator comes from the instructor's ZIP. No credentials or model download are needed for the checkpoint replay.

## Generate and validate

From the repository root, use Python 3.11.9 and the versions in `final_project/fkn/requirements.txt`. Extract the instructor's ZIP under `final_project/local/release/` so that `FAR_Trans_FKN_Final/protocol.json` is present. Extract the four FAR-Trans source CSVs under `data/FAR-Trans/`. A different release or data location can be supplied with `--release` and `--data-dir`.

```powershell
python -m pip install -r final_project/fkn/requirements.txt
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='4'
$env:PYTHONHASHSEED='0'
python final_project/fkn_run.py predict
python final_project/local/release/FAR_Trans_FKN_Final/fkn_final_evaluate.py --data-dir data/FAR-Trans --predictions final_project/local/fkn/replay_predictions.csv
```

The frozen CSV submitted for the team is `final_project/fkn/predictions.csv`. The replay writes a separate file so that comparison is possible. `evaluated.json` records the official evaluator's unrounded metrics and prediction SHA-256. All users receive their ten highest-ranked distinct eligible candidates, with ties resolved in stable ascending asset-index order. The minimum candidate count and invalid/fallback counts are in `runtime.json`. The selected method does not call a generative model per user.

## Training and selection

```powershell
python final_project/fkn_run.py dev
python final_project/fkn_run.py lock
python final_project/fkn_run.py final
```

Use a clean run directory when rebuilding features. Cached historical frames under `final_project/local/fkn/` can be reused across the development and final fits on the checked dataset. The program holds only source records before 1 September for modelling. At each earlier snapshot every feature is computed from earlier records; all training label windows end at or before the prediction cutoff. The official list is used to reserve IDs from model selection and to set the final prediction order and coverage. Training can use their lawful pre-cutoff histories.

The historical ensemble uses three seeds, 357 trees per seed and 12 prior 30-day query windows through June. To reproduce that historical fit see `final_project/fit.py`, using `--reference hw3/outputs/D0_full/run_manifest.json --history starter --grouping legacy --out final_project/local/filtered`. The incumbent checkpoint names correspond to seeds 0, 1 and 2. The final-horizon experiment uses eight monthly snapshots with complete 60-day label windows, 250 boosting rounds, seed 42, four LightGBM threads, 31 leaves, learning rate 0.03, feature fraction 0.5, row fraction 0.8 and minimum leaf size 50. We test investor-window LambdaRank against binary classification with each row weighted by inverse ideal DCG for its investor-window. The two scoring functions can also be combined through equal weights on reciprocal within-candidate ranks. A second development comparison evaluates the 60-day candidate, the earlier fitted ensemble and their equal reciprocal-rank fusion. The larger all-roster June mean determines the choice. `development.json` records the entire grid.

The June validation uses buyers with eligible history and an as-of customer record, excluding the 500 official IDs. Each empty truth contributes zero to the denominator over users. Scores among active users are secondary. The matched text experiment uses the same training windows, candidate rows, initial candidate order, objective, seed, tree budget and input strings. The three Qwen similarity features are replaced with three TF-IDF similarity features. This isolates representation choice within the historical 60-day experiment.

## Data preparation and timing

The asset Encoder is Qwen/Qwen3.5-0.8B, revision `2fc06364715b967f1860aea9cf38778875588b17`. PromptEOL uses the final-token hidden state (CPU float32, 128 tokens maximum). `checkpoints/asset_emb.pkl` contains 702 distinct pre-cutoff asset strings and their independent vectors. Use the pickle supplied with this code revision. A raw embedding rebuild uses `hw3/embed_assets.py` with the pinned revision (the original run used torch 2.15 and transformers 5.22.2). Lookup uses the metadata snapshot at the relevant date. Investor embeddings and online LLM service calls are unnecessary. The lexical control uses within-snapshot character-boundary 3-5-grams with sublinear TF-IDF. The project repository's existing data and feature scripts implement EASE, implicit ALS, purchase neighbours and historical features.

Local timing is on a Ryzen 7 3750H CPU. Generation includes input loading, as-of filtering, candidate and feature construction, scoring, CSV writing and ranking validation, with fitted trees and the asset text vectors cached. File checksum verification and the official evaluator are outside that timer. Historical frame building and model fitting are separate from generation. See `runtime.json` and the timing note below. Previous development compared several historical windows including the broader September 30-day cohort before official IDs were announced. Final selection after the release uses only pre-September outcomes. The published official metrics were used for reporting once the predictions were fixed.

## Supplied comparisons and contribution evidence

Run the instructor's classical command from the release instructions using the exact user file and 60-day horizon. The resulting four metrics were compared against the supplied reference metrics. The Qwen3-1.7B course Encoder, original-text TF-IDF and Ranker comparison numbers come from the two instructor reference JSONs. Those models differ from our cached Qwen3.5 asset encoder. `comparisons.json` contains both sets of aggregate results. The relevant official comparison for this Encoder project is the supplied LLM-Rec-inspired Encoder.

Anastasia Shavrina developed the final asset-encoder experiments, candidate reranker and evaluation. Anna Shreyber contributed the questionnaire-date rule and the investor-compression, subgroup and cold-start analyses in [cohorts](../../cohorts/README.md), commit `4665c17`. Her analysis of the frozen official predictions recovers the team score. Her independent replay produced a different CSV and scored 0.074255. The cause remains unresolved. The official table uses the CSV identified by the checksum in `evaluated.json`.

### Fine-tuning experiment

From the repository root, run `python final_project/fkn_lora_cache.py`, then `python final_project/fkn_lora.py`, then `python final_project/fkn_lora.py --confirm`. The cache builder needs the pinned Qwen snapshot locally, CPU PyTorch 2.15 and Transformers 5.22.2. The rank-8 adapters, fitted for 12 and 24 steps, are in `adapters/`. The June and August results are in `final_project/fkn_lora_dev.json` and `final_project/fkn_lora_august.json`. Both windows exclude official investors. The adapter improved the encoder-only ranking of first-time purchases in both windows. The full ranker's all-user changes were +0.000295 and -0.000016 for the 24-step adapter, respectively. Both paired intervals include zero.

## Measured official run

The June ensemble won pre-final selection. Official generation used the three fitted checkpoints with zero additional model fitting. The timed generation path took 27.58 seconds on the local machine. A separate run from the downloaded team repository plus this change, using the same raw data, produced the identical CSV in 36.30 seconds. Both runs reused precomputed asset vectors. Source-file hashes, system load and filesystem caching can affect elapsed time. These local timings do not determine an official tiebreak. The minimum generated candidate count was 69. No user required fallback or padding.

The evaluator accepted 5,000 predictions and returned unrounded all-user nDCG@10 0.0733682821668129 and nonempty nDCG@10 0.5166780434282598. Prediction SHA-256 is `95e6e0e626a0fd9817a623ba42be0344cc7ce9f924c855a64a61cc89af51e811`. All 58 starter tests and 26 supplied LLM-baseline unit tests passed. The LLM tests use injected generators. The actual team Encoder is the cached Qwen3.5 model described above.

Run `python final_project/fkn_ablation.py` to refit the original three-seed architecture twice for the matched Qwen / lexical comparison. It reconstructs 30-day labels from pre-cutoff transactions for each historical user and the unchanged candidates. Run `python final_project/fkn_diagnostics.py` for the June failure case and repeat / discovery analysis. Both use the default input locations. The June development checkpoint replay, classical metrics and released LLM references are independent of the official team score. See the files `matched_control.json`, `diagnostics.json`, `development.json`, `comparisons.json`, and `evaluated.json`.

The matched 30-day refit used 1,622,685 historical candidate rows. Historical frame preparation took 132.8 seconds in this partially cached run. The three Qwen fits plus development scoring took 269.5 seconds; the three TF-IDF fits plus development scoring took 260.7 seconds. These are separate from official recommendation generation. The refit with four training threads and reused historical feature frames scored 0.091469 on June, versus 0.091345 for the previously fitted checkpoint. The cause of the small refit difference was not isolated. The official submission uses the saved checkpoint. The matched Qwen-minus-TF-IDF estimate was -0.000114 with a paired 95% interval of [-0.000594, +0.000349]. The evidence supports a strong complete pipeline and leaves the marginal encoder gain unresolved.
