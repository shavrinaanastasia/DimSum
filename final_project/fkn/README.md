# DimSum · final FKN submission

**Archived November feedback package.** For the professor’s final assignment use the [433-user v2 predictions, results and run instructions](../fkn_433/README.md). This directory retains the frozen models, earlier scores and reviewed manuscript.

This directory accompanies the single team prediction file. The release fixes 500 warm users, 785 eligible assets and a repeat-allowed 60-day purchase window beginning 1 September 2021. The prediction program verifies the release roster and four source CSVs against their SHA-256 values. The evaluator comes from the instructor's ZIP. No credentials or model download are needed for the checkpoint replay.

The [author revision](DimSum_FKN_author_revision.pdf) includes the post-review development results on page 6. The [original reviewed paper](DimSum_FKN_paper.pdf) and [follow-up code, commands and results](post_review/README.md) identify when each result was obtained.

### Which course release does this CSV match?

The paper and CSV use the 27 November package. Its `protocol.json` SHA-256 is `350165674ae34fbc8cad25051ee86eeae5930690bd96b4f6c65b6ef0af8e629d`. Its `users.txt` SHA-256 is `22e733966f672916d07dcdf84820c68638419240c9ceab35b8fae146610d9393`. Compare both files from the **final team assignment** with these hashes. The earlier feedback activity announced a sample change. The replay command below checks both hashes before generation. A different roster or evaluation window requires a new prediction file from the frozen method and a new evaluator record for that release.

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

The frozen team file is `final_project/fkn/predictions.csv`. Generation verifies the release protocol itself, roster and raw files. Both replay and refit write to `final_project/local/fkn/replay_predictions.csv` and check its bytes against `evaluated.json`. A valid ranking with a different checksum produces a nonzero exit and leaves the generated rows and timing available for diagnosis. The release CSV uses CRLF line endings. All users receive their ten highest-ranked distinct eligible candidates, with final scoring ties resolved in stable ascending asset-index order. The minimum candidate count and invalid/fallback counts are in `runtime.json`.

The [independent audit](AUDIT.md) covers the score, research comparison, historical exposure and platform-specific replay evidence. To regenerate the four classical comparisons and independently verify the full paper table, run these from the repository root with the default input locations:

```powershell
python final_project/local/release/FAR_Trans_FKN_Final/far_trans_starter/starter.py run --data-dir data/FAR-Trans --output-dir final_project/local/fkn_classical --users-file final_project/local/release/FAR_Trans_FKN_Final/users.txt --cutoff 2021-09-01 --horizon-days 60 --cohort warm --candidate-count 50
python final_project/fkn_verify.py
```

## Training and selection

Use a separate checkout for exploratory training: `dev` and `lock` regenerate the historical development record. For the frozen team submission use the `predict` command above.

```powershell
python final_project/fkn_run.py dev
python final_project/fkn_run.py lock
python final_project/fkn_run.py final
```

Use a clean run directory when rebuilding features. Cached historical frames under `final_project/local/fkn/` can be reused across the development and final fits on the checked dataset. The program holds only source records before 1 September for modelling. At each earlier snapshot every feature is computed from earlier records; all training label windows end at or before the prediction cutoff. The official list is used to reserve IDs from model selection and to set the final prediction order and coverage. Training can use their lawful pre-cutoff histories.

The historical ensemble uses three seeds, 357 trees per seed and 12 prior 30-day query windows through June. To reproduce that historical fit see `final_project/fit.py`, using `--reference hw3/outputs/D0_full/run_manifest.json --history starter --grouping legacy --out final_project/local/filtered`. The incumbent checkpoint names correspond to seeds 0, 1 and 2. The final-horizon experiment uses eight monthly snapshots with complete 60-day label windows, 250 boosting rounds, seed 42, four LightGBM threads, 31 leaves, learning rate 0.03, feature fraction 0.5, row fraction 0.8 and minimum leaf size 50. We test investor-window LambdaRank against binary classification with each row weighted by inverse ideal DCG for its investor-window. The two scoring functions can also be combined through equal weights on reciprocal within-candidate ranks. A second development comparison evaluates the 60-day candidate, the earlier fitted ensemble and their equal reciprocal-rank fusion. The larger all-roster June mean determines the choice. `development.json` records the entire grid.

The June validation uses buyers with eligible history and an as-of customer record, excluding the 500 official IDs. Each empty truth contributes zero to the denominator over users. Scores among active users are secondary. The matched text experiment uses the same training windows, candidate rows, initial candidate order, objective, seed, tree budget and input strings. The three Qwen similarity features are replaced with three TF-IDF similarity features. This isolates representation choice within the historical 60-day experiment.

## Data preparation and timing

The asset Encoder is Qwen/Qwen3.5-0.8B, revision `2fc06364715b967f1860aea9cf38778875588b17`. PromptEOL uses the final-token hidden state (CPU float32, 128 tokens maximum). `checkpoints/asset_emb.pkl` contains 702 distinct pre-cutoff asset strings and their independent vectors. Use the pickle supplied with this code revision. The original encoder script `hw3/embed_assets.py` writes 721 distinct full-dataset texts to its HW3 cache (torch 2.15, transformers 5.22.2). The archived FKN cache has exactly the 702 distinct strings in asset metadata dated before 1 September 2021. Replaying the submitted predictions uses this archived cache. Lookup uses the metadata snapshot at the relevant date. Investor embeddings and online LLM service calls are unnecessary. The lexical control uses within-snapshot character-boundary 3-5-grams with sublinear TF-IDF. The project repository's existing data and feature scripts implement EASE, implicit ALS, purchase neighbours and historical features.

Local timing is on a Ryzen 7 3750H CPU. Generation includes input loading, as-of filtering, candidate and feature construction, scoring, CSV writing and ranking validation, with fitted trees and the asset text vectors cached. File checksum verification and the official evaluator are outside that timer. Historical training-frame preparation and checkpoint-tree fitting are separate from generation. See `runtime.json` and the timing note below. Previous development compared several historical windows including the broader September 30-day cohort before official IDs were announced. Final selection after the release uses only pre-September outcomes. The published official metrics were used for reporting once the predictions were fixed.

## Supplied comparisons and contribution evidence

The paper's exploratory June scoring comparison uses 9,965 warm investors, the same shortlists and initial order for every method, and a 60-day purchase target. The original model had already been frozen. Run `python final_project/fkn_compare_signals.py` from the repository root with the thread settings above. Compare its output in `final_project/local/fkn/june_signals_replay.json` with [the nine recorded scores](june_signals.json). The script evaluates buyers' rankings and includes every empty-truth user as zero in the primary mean.

The [public course Encoder](https://github.com/dryjins/RecSys-LLMs/blob/86df0e8e84b1f37eb092a47295014d717fe41f50/project/far-trans-llm/encoder.py) generates paraphrases and uses TF-IDF. The [instructor’s news-RAG example and runnable code](https://github.com/dryjins/RecSys-LLMs/tree/97a6d453ef4de83f18ee2587e2e39b72f3663539/project/far-trans-news-rag) adds retrieved context to the Ranker. It compares no news, recent news, and query-matched news on the same candidates, with matched excerpt budgets for the two news conditions. A financial-news pilot would need checks on publication time, issuer linkage, and agreement between headlines and article text. Our experiments use asset descriptions as their text source.

Run the instructor's classical command from the release instructions using the exact user file and 60-day horizon. The resulting four metrics were compared against the supplied reference metrics. The Qwen3-1.7B course Encoder, original-text TF-IDF and Ranker comparison numbers come from the two instructor reference JSONs. Those models differ from our cached Qwen3.5 asset encoder. `comparisons.json` contains both sets of aggregate results. The relevant official comparison for this Encoder project is the supplied LLM-Rec-inspired Encoder.

Anastasia Shavrina developed the final asset-encoder experiments, candidate reranker and evaluation. Anna Shreyber contributed the questionnaire-date rule and the investor-compression, subgroup and cold-start analyses in [cohorts](../../cohorts/README.md), commit `4665c17`. Her analysis of the frozen official predictions recovers the team score. Her independent replay produced a different CSV and scored 0.074255. The cause remains unresolved. The official table uses the CSV identified by the checksum in `evaluated.json`.

### Fine-tuning experiment

From the repository root, run `python final_project/fkn_lora_cache.py`, then `python final_project/fkn_lora.py`, then `python final_project/fkn_lora.py --confirm`. The cache builder needs the pinned Qwen snapshot locally, CPU PyTorch 2.15 and Transformers 5.22.2. The rank-8 adapters, fitted for 12 and 24 steps, are in `adapters/`. The June and August results are in `final_project/fkn_lora_dev.json` and `final_project/fkn_lora_august.json`. Both windows exclude official investors. The adapter improved the encoder-only ranking of first-time purchases in both windows. The full ranker's all-user changes were +0.000295 and -0.000016 for the 24-step adapter, respectively. Both paired intervals include zero.

## Measured official run

The June ensemble won pre-final selection. Official generation used the three fitted checkpoints without refitting the checkpoint trees. Generation constructs the snapshot EASE and iALS signals. The incremental cost of using Qwen in place of lexical features and the cost of refreshing the embedding cache were not separately measured. The timed generation path took 27.58 seconds on the local machine. A separate run from the downloaded team repository plus this change, using the same raw data, produced the identical CSV in 36.30 seconds. Both runs reused precomputed asset vectors. Source-file hashes, system load and filesystem caching can affect elapsed time. These local timings do not determine an official tiebreak. The minimum generated candidate count was 69. No user required fallback or padding.

The evaluator accepted 5,000 predictions and returned unrounded all-user nDCG@10 0.0733682821668129 and nonempty nDCG@10 0.5166780434282598. Prediction SHA-256 is `95e6e0e626a0fd9817a623ba42be0344cc7ce9f924c855a64a61cc89af51e811`. All 58 starter tests and 26 supplied LLM-baseline unit tests passed. The LLM tests use injected generators. The actual team Encoder is the cached Qwen3.5 model described above.

Run `python final_project/fkn_ablation.py` to refit the original three-seed architecture twice for the matched Qwen / lexical comparison. It reconstructs 30-day labels from pre-cutoff transactions for each historical user and the unchanged candidates. Run `python final_project/fkn_diagnostics.py` for the June failure case and repeat / discovery analysis. Both use the default input locations. The June development checkpoint replay, classical metrics and released LLM references are independent of the official team score. See the files `matched_control.json`, `diagnostics.json`, `development.json`, `comparisons.json`, and `evaluated.json`.

The final historical fit and ablation use `final_project/fkn/checkpoints/asset_emb.pkl`. Missing or nonfinite Qwen features stop these runs. After preparing the LoRA activations, `--confirm` loads the published 24-step adapter by default. To check a new fit, pass `--confirm --adapter final_project/local/fkn_lora/adapter_24.npz`. The confirmation records its actual adapter digest and step count under `final_project/local/fkn_lora/`.

Run `python final_project/fkn_ablation.py --check-windows` to compare each historical candidate count and ordered user/ISIN digest with `matched_windows.json` before training. The digest covers the tab-separated user ID and ISIN followed by LF for each row, ordered by investor with the original candidate order preserved. Anna's recorded May 2021 frame already differs before fitting: the full 60-day frame has 201,082 rows in her build and 198,537 here. The matched 30-day subset uses fewer rows. This locates an upstream difference while leaving its numerical cause open.

The matched 30-day refit used 1,622,685 historical candidate rows. Historical frame preparation took 132.8 seconds in this partially cached run. The three Qwen fits plus development scoring took 269.5 seconds; the three TF-IDF fits plus development scoring took 260.7 seconds. These are separate from official recommendation generation. The refit with four training threads and reused historical feature frames scored 0.091469 on June, versus 0.091345 for the previously fitted checkpoint. The cause of the small refit difference was not isolated. The official submission uses the saved checkpoint. The matched Qwen-minus-TF-IDF estimate was -0.000114 with a paired 95% interval of [-0.000594, +0.000349]. The evidence supports a strong complete pipeline and leaves the marginal encoder gain unresolved.
