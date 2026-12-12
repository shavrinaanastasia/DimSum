# Final benchmark development

The [433-investor FKN submission](fkn_433/README.md) contains the selected model, official results and reproduction commands. The sections below document earlier development experiments. Their protocols and scores are historical.

Run these commands from the repository root. The current adapter accepts the starter's shared eligible universe, explicit roster, and repeat-allowed Top-10 contract.

## Replay the June 2021 full-feature reference on the teaching sample

```powershell
python final_project/fit.py --reference hw3/outputs/D0_full/run_manifest.json --grouping legacy --out final_project/local/legacy
python final_project/predict.py --protocol hw3/outputs/T100_full/starter_protocol.json --models final_project/local/legacy --out final_project/local/t100.csv
```

The fitting command takes the historical training windows, number of boosting rounds and seeds from a recorded development run. Prediction uses the roster, eligible assets and cutoff. It discards all rows dated on or after the cutoff before creating features, ranks every requested user, uses historical popularity for users with no eligible prior buy, and validates output before replacing the destination. The reference uses cached HW3 features and the matching embedding files.

## Compare query grouping and a new-asset signal

```powershell
python final_project/grouping_pilot.py
python final_project/grouping_pilot.py --full-validation
```

The diagnostic uses the existing May 2021 validation window and all 1,695 users in its training-style evaluation frame. Its binary nDCG denominator includes all relevant assets for each user. A deterministic hash selects approximately one quarter of historical training users. All three variants use the same features and candidates except for the single added transition column in the last variant. All use 100 boosting rounds and the same seed. The paired bootstrap resamples validation users. This diagnostic population differs from the starter's all-user cohort.

The transition model estimates which previously unseen asset is bought after an investor's last trading-day anchor. The lowest asset index on each day provides a deterministic anchor in the absence of intraday ordering. Smoothing uses the historical frequency of first purchases. This experimental feature was developed independently of Anna's implementation.

The full-validation command compares the two grouping choices using all training users, a common seed and 357 rounds, the previously selected reference budget.

The quarter-sample pilot gave 0.5897 for the legacy grouping, 0.5968 for investor-by-window grouping, and 0.5926 after adding the transition feature. The paired increments were +0.0071 [0.0020, 0.0119] for grouping and −0.0042 [−0.0077, −0.0005] for the added feature.

With all training users, the reference used 4,571 training queries and scored 0.6061 on the same 1,695 validation users. Grouping by investor and month gave 15,793 training queries and scored 0.6042. The paired difference was −0.0019 [−0.0072, +0.0034]. Together, training sample size and boosting budget changed between these two experiments. Keep the existing reference for the next comparison. The transition feature has only the pilot estimate.

## Transaction policy

The HW3 raw loader retained reconstructed initial positions when building model features. The teaching starter excludes negative transaction IDs and exact duplicates. Legacy mode reproduces the historical comparison. The optional fitting mode `--history starter` filters these rows throughout feature construction, rebuilds training frames and uses only the asset LLM feature group alongside behavioural and repeat-purchase features. The original investor snapshots used legacy histories. A matched comparison of history policies requires equivalent feature sets. The official release determines which history rules and ranking format to use.

Starter mode also uses the as-of questionnaire rule from Anna's published HW2 notebook. At each feature cutoff it filters both the row timestamp and last questionnaire date, excludes the placeholder 2000-01-01 and sorts by questionnaire date then timestamp. This yields 13,773 eligible profile records at D0 among 23,571 customers with timestamped rows. Users with missing profiles remain in the prediction roster. The raw data contain 37,491 reconstructed position records among 246,144 rows before D0.

To evaluate filtered history, fit the three seeds with the reference budget of 357 boosting rounds, generate the full D0 roster once, and evaluate the resulting rankings on D0 and its T100 subset.

```powershell
$env:PYTHONHASHSEED='0'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='4'
python final_project/fit.py --reference hw3/outputs/D0_full/run_manifest.json --history starter --grouping legacy --out final_project/local/filtered
python final_project/predict.py --protocol hw3/outputs/D0_full/starter_protocol.json --models final_project/local/filtered --out final_project/local/filtered_d0.csv
python final_project/score_filtered.py
```

The scorer reads evaluation labels after predictions have been written, validates the roster and Top-10, and cross-checks its nDCG calculation against the saved per-user HW3 scores. It writes point estimates and paired bootstrap intervals to `final_project/local/filtered_scores.json`. The saved `rebuy_assetllm` comparison has the same feature groups and its own earlier stopping iteration. All-user means count each empty truth as zero.

## Final-project development runs, 26 November

The production entry point is `combined_predict.py`. It routes users with an eligible historical purchase to the filtered three-seed LambdaRank ensemble. For all other users, each eligible asset receives its historical share of distinct buyers, plus 0.15 times a recency weight if that investor sold it before the cutoff. The weight halves every 120 days. Using the most recent eligible sale matters because a user can have sales despite having no observed purchases. Users without qualifying sales receive popularity rankings. All routes return ten distinct eligible assets and validate the complete roster.

The scoring target is binary nDCG@10 over every requested user. Development uses 30-day windows, permits repeats, excludes reconstructed initial positions and uses only customers with a profile record before the cutoff. Warm and cold status use the cutoff-specific eligible universe. The official roster and protocol are still needed for submission. The new implementation and experiments are AI-assisted final-project work. The earlier questionnaire filter is credited separately above.

### Model selection and evidence

Two LightGBM binary classifiers learned the repeat and first-purchase tasks on twelve monthly windows before June 2021. The first-purchase classifier scored the entire eligible catalogue. It trained on all positives and a deterministic 6% sample of negatives with inverse sampling weights. The repeat model used every previously purchased candidate. Training used warm future buyers, as ranking matters for nDCG only when a purchase occurs. We tested reciprocal-rank fusion across the full universe, and separately tested filling only existing discovery slots. June selected a zero specialist weight for both. Full specialist replacement lowered June warm nDCG from 0.054250 to 0.049251. Giving the discovery model all first-purchase slots scored 0.053473. A warm last-sale adjustment also selected zero. The strict fixed-amount recurrence rule triggered for zero evaluated warm investors on these dates.

For cold users we compared seven methods including first-purchase popularity, profile-conditioned alternatives, recent distinct buyers, and historical popularity with prior sales. The selection statistic was pooled all-cold-user nDCG on February–May 2021 (233 future-buyer user-months). Popularity plus sales scored 0.0012964 versus 0.0012472 for popularity. The comparison set was expanded after early development results. June also served for warm model selection, and September had been used in earlier project experiments. These are development estimates. December provided an additional comparison with the same selected configuration. The September and December warm predictions use the frozen June ensemble and features updated at each cutoff.

| 2021 cutoff | Known users | Future buyers | Warm reranker + popularity | Warm reranker + cold sales rule | nDCG among future buyers |
|---|---:|---:|---:|---:|---:|
| June 1 | 23,571 | 1,208 | 0.02416639 | 0.02416639 | 0.471545 |
| September 1 | 25,107 | 1,358 | 0.02705351 | 0.02710033 | 0.501037 |
| December 1 | 26,557 | 996 | 0.01947444 | 0.01951308 | 0.520290 |

Paired user-bootstrap 95% intervals for the all-user difference were [−0.000002, +0.000151] in September and [−0.000055, +0.000163] in December. Only 30, 42 and 30 cold users respectively had a future purchase. In a warm-only evaluation, the cold rule has no effect. February through May were used for policy selection. September was already familiar from earlier warm runs and the exploratory profile-first cold comparison.

### Reproduction

Use the filtered ensemble and the June predictions built above, and generate September and December warm rankings with the same ensemble.

```powershell
python final_project/predict.py --allow-older-model --protocol hw3/outputs/baseline_full_2021-09-01/protocol.json --models final_project/local/filtered --out final_project/local/frozen_sept.csv
python final_project/predict.py --allow-older-model --protocol hw3/outputs/baseline_full_2021-12-01/protocol.json --models final_project/local/filtered --out final_project/local/frozen_dec.csv
python final_project/specialists.py train
python final_project/specialists.py dev
python final_project/discovery_slots.py
python final_project/warm_sales.py
python final_project/recurring.py
python final_project/combined_dev.py
python final_project/audit_combined.py
python final_project/combined_predict.py --protocol final_project/local/combined_september_protocol.json --out final_project/local/uncached_sept.csv
```

The last command generates both branches from the raw tables and fitted warm ensemble. It prints elapsed recommendation-generation time. Earlier training is separate. For a development replay, the optional `--warm-baseline` accepts a previously generated warm-only CSV and reports that it was reused. For a new compatible cutoff, the filtered fit command accepts `--cutoff YYYY-MM-DD` to regenerate the twelve preceding training windows. Use a new model directory and pass it with `--models`. Inspect the released contract before using this adapter for the official benchmark.
The end-to-end September replay took 349.1 seconds with the fitted warm ensemble and precomputed asset embeddings. It generated 251,070 rows, byte-identical to the evaluated CSV (SHA-256 42686a39dcebe6ad66d05f9a84a9ca7876fe1c9d5b46f587c2ee11f8b7fe0828). This is a local development timing.
