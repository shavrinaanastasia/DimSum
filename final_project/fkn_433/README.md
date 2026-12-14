# Encoder Substitution and Adaptation in Hybrid Financial Recommendation

**[Final paper](DimSum_FKN_final_433.pdf) · 12 pages · 14 December 2026**

Anastasiia Shavrina and Anna Shreyber, Team DimSum

**[Read the full PaperReview.ai assessment](PAPERREVIEW.md)** · [Six questions for the authors](PAPERREVIEW.md#questions-for-authors) · [Overall assessment](PAPERREVIEW.md#overall-assessment)

The review covers the 12-page paper, including Anna Shreyber’s cohort analysis in Section VI-D. We submitted it on 14 December 2026 with no target venue selected. The public transcript contains the review text. The HSE Smart LMS report links to the original on pages 1 and 12.

[Predictions](predictions.csv) · [Run record](run.json) · [Evaluator and paired results](results.json) · [Replay instructions](#generate-and-verify-the-one-submission) · [Revision history](STANFORD_RESPONSE.md) · [IEEE source](paper/main.tex) · [Supplement](supplement/README.md) · [Archived defence materials](defence/)

**Official nDCG@10 = 0.5492708710366201.** The instructor's `FAR_Trans_GSB_FKN_Final_433_v2.zip` defines 433 investors, 785 eligible assets, the cutoff of 1 September 2021 and a 60-day window ending before 31 October 2021. Every investor has at least three eligible targets. The same investor may buy assets held previously. The all-user and nonempty means coincide.

## How sensitive is a hybrid purchase-history ranker to the way it represents asset text?

In [separately refitted LambdaRank models](audit/training.json), the mean difference from replacing character TF-IDF with frozen Qwen was -0.000152 in June and -0.00000030 in August. Both paired 95% intervals include zero. These development contrasts keep the same asset descriptions, candidate rows, within-investor order, behavioural features, tree budget and seeds. The official evaluation measures the complete system. Its advantage over Latest Buy cannot be attributed to Qwen.

The exploratory [first-purchase experiments](audit/diagnostics.json) compare standalone and hybrid rankings of exactly the same unseen assets. They test what a fixed tree ensemble can use from an adapted encoder. [The calibration diagnostic](audit/calibration.py) also replays the earlier study and maps adapted absolute similarity values to their frozen distributions using historical investor–asset pairs without evaluation-period labels.

## What changed in the final paper?

The [12-page revision](STANFORD_RESPONSE.md#twelve-page-cohort-revision) expands Section VI-D on page 9. Anna Shreyber analysed investors by purchase history and sector diversity, compared a cold-start ranker with popularity and two hybrid variants, and tested PCA and UMAP on investor embeddings in a separate nearest-neighbour model. These historical analyses left the primary comparison and official predictions unchanged.

For example, 7.5% of investors with purchases in one recorded sector bought again, compared with 51.4% of those with purchases in four or more sectors. Across all investors, the earlier hybrid’s mean nDCG@10 rose from 0.0480 to 0.2337 between those groups. Among buyers alone it fell from 0.6418 to 0.4551. The higher purchase rate explains the reversal because investors with no eligible purchases score zero.

See [Anna’s cohort code and results](../../cohorts/README.md) and the [verification script](supplement/cohort_check.py). To reproduce the cohort tables from the archived scores, run the following command at the repository root.

```bash
python -B final_project/fkn_433/supplement/cohort_check.py .
```

### Earlier reviews and follow-up experiments

The [10-page draft](paper/reviewed.pdf) received five questions. The [follow-up experiments](supplement/response/README.md) covered date-specific validation, a compact sentence encoder, top-ten crossings and a five-month chronological refit. The final paper includes those results. The workshop recommendation recorded in the [review history](STANFORD_RESPONSE.md) applied to the 10 December draft.

| Additional analysis | Evidence |
|---|---|
| Similar top-ten sets and different individual outcomes | [Table III and Figure 1](supplement/overlap.json) |
| Refit with just the 62 shared features | [Table IV](supplement/ablation.json) |
| Ten extra candidates per policy, scored by the fixed ranker | [Table VIII](supplement/retrieval.json) |
| Group by investor and date | [Table V](supplement/review2/grouping.json) |
| Refit on May labels after adaptation | [Table VII](supplement/review2/refit.json) |
| Recovered targets and rank-ten deficits | [Table IX](supplement/review2/margins.json) |
| Frequent June buyers and a timed refresh | [Five checks and reproduction commands](supplement/review2/README.md) |

The five-signal retrieval policy recovered 87 additional June targets and 45 August targets. None reached a buyer's top ten under the existing trees. The [defence addendum](defence/Defence_update.md) accompanies an earlier slide deck. The IEEE source in paper/ replaces the historical make_paper.py layout.

The [experiment commit](https://github.com/shavrinaanastasia/DimSum/tree/003f86c0d687ef5a7b0a7c7a37f8d6092f7ca9b5/final_project/fkn_433) pins the benchmark code and predictions. The new development analyses ship with this revision. To check the aggregate files without raw data, run the following commands from the repository root.

    python -B final_project/fkn_433/supplement/check_results.py
    python -B final_project/fkn_433/supplement/review2/check_followup.py
    python -B final_project/fkn_433/supplement/response/check_response.py

## Generate and verify the one submission

Use the full team repository for these commands. The pinned experiment commit also supports the official replay. The current commands below supersede the archived `predict_433.py` and `verify_433.py` entry points. Run from the repository root with Python 3.11.9 on CPU. Extract the four source CSVs from [FAR-Trans](https://researchdata.gla.ac.uk/1658/) under `data/FAR-Trans/`. Extract the instructor archive so that `final_project/local/release/FAR_Trans_GSB_FKN_Final_433_v2/protocol.json` exists. The following PowerShell commands require no LLM inference or model download.

```powershell
python -m pip install -r final_project/fkn/requirements.txt
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='4'
$env:PYTHONHASHSEED='0'
python -B final_project/fkn_433/audit/predict.py --out final_project/local/replay_corrected
python -B final_project/fkn_433/audit/verify.py --out final_project/local/replay_corrected
```

The two programs also accept `--release` and `--data-dir`. Use a fresh replay directory. The generator reads the three archived Qwen ranker checkpoints in `audit/` unless that output directory contains a newly fitted `training.json`. The verifier compares both generated checksums with the published record, runs the v2 evaluator, rebuilds ground truth independently, checks the six supplied references and compares the aggregates to [results.json](results.json). It stops on drift. Submit only `predictions.csv`. The separate `candidate_order.csv` is the diagnostic top ten in ascending asset-index order on exactly the same rows.

* CSV SHA-256 `bdd5ec6b244adcc50150e58be743955def2600ecbb27ed1907c75bfa687d62aa`
* One method, 4,330 data rows, minimum shortlist 68, zero invalid lists and zero fallbacks. Nonfinite Qwen features or scores and invalid rankings halt the run. LightGBM handles missing other inputs. 33,246 of 37,105 candidate rows had at least one missing feature.
* Generation took 34.05 seconds on an AMD Ryzen 7 3750H. The timer includes source loading, filtering, EASE/iALS, all candidate features, loading and scoring the three models, CSV construction and validation. Source hash checks, control creation, evaluation, prior checkpoint training and original embedding computation are separate. The model uses 702 precomputed, normalized-at-scoring-time asset text vectors. No official generation-time fine-tuning or fallback model is used. This local runtime does not establish a common-condition tie break.

## Chronology and correction

[The fixed correction rules](audit/PROTOCOL.md) document what was changed and when. We had already seen earlier benchmark results. We replaced the historical configuration for provenance reasons irrespective of the new score. This rerun cannot restore an untouched test set.

1. The old iALS setting followed a historical two-window search that included later outcomes through January 2022. The inherited setting won the overlapping window and the mean of both windows. We use only [the earlier 24-way grid](audit/earlier_grid.csv), transcribed from the 12 November session output for 23 August 2020 through 22 February 2021. The metric was nDCG@10 on previously unbought assets, with earlier purchases masked. The top setting scored 0.3940. It uses 64 factors, regularization 100, decayed confidence multiplier 1 and ten iterations. The legacy script at `scripts/tune_ials.py` includes the later period. It is not part of this pipeline.
2. The earlier 357-round setting came from HW3 validation, where 162 of 1,695 May users had a profile with a questionnaire dated on or after the final cutoff. [As-of filtering](../history.py) now checks the record and questionnaire date at every snapshot. Twelve training frames and both development frames were rebuilt. A behavioural-only May validation run selected 304 rounds for both arms. We restored the original 0.8 feature fraction. No older fitting frames or investor embeddings enter the corrected submission.
3. The earlier 500-person roster is excluded at development scoring only. The development roster requires any earlier customer record and a prior eligible purchase. Prior course work covered the same September period and all 433 eventual investors. Twenty also appeared in the old 60-day benchmark. The June roster shares 401 investors with the official roster. Results are retrospective and conditional on the supplied buyer selection.

## Refit the main experiment

The default archive provides inference without retraining. For an independent training replay use a separate empty directory with the environment above.

```powershell
python -B final_project/fkn_433/audit/frames.py --out final_project/local/refit_corrected
python -B final_project/fkn_433/audit/train.py --out final_project/local/refit_corrected
python -B final_project/fkn_433/audit/predict.py --out final_project/local/refit_corrected
python -B final_project/fkn_433/audit/verify.py --out final_project/local/refit_corrected
```

The Qwen/Qwen3.5-0.8B model and tokenizer revision is `2fc06364715b967f1860aea9cf38778875588b17`. The team asset cache at `final_project/fkn/checkpoints/asset_emb.pkl` is hash-checked. The embedding uses a three-line PromptEOL template with name, category, subcategory, sector and industry where available, FP32 left padding, a 128-token cap and the last non-padding hidden state. Character TF-IDF uses lowercased word-boundary character 3–5-grams, sublinear term frequency, smoothed IDF, minimum document frequency one and L2-normalized rows. Each catalogue uses only pre-cutoff rows.

Every monthly window uses the union of past buys and the top 50 from user neighbours, item neighbours, EASE, iALS and 90-day popularity. The three text features are profile cosine with a 365-day half-life, its rank and maximum similarity to a different historical asset. In either arm 62 shared inputs remain fixed. Investors are grouped across months. The score is a sum over three deterministic, column-wise LightGBM fits with seeds 0, 1, 2. See [training](audit/training.json) for all parameters, separate fit times and single-seed means. The [frame manifest](audit/frames.json) records ordered candidate hashes. Serialized cache checksums protect each local run. Across machines use the ordered-candidate hashes to compare inputs. For development we only score rows with a future target and count every other roster member as zero. For official predictions all 433 lists are generated without loading future targets into the ranking frame.

## Reproduce the exploratory diagnostics

Use the CPU versions of torch 2.15.0 and transformers 5.22.2 as well as the packages above. The Qwen snapshot must already be in the local Hugging Face cache. The activation builder works offline. The diagnostics command follows the training replay, since it reads both arms' models and historical frames. The last command independently replays the superseded calibration study with its own archived checkpoints. Its frame-cache directory must be separate.

```powershell
python -B final_project/fkn_lora_cache.py
python -B final_project/fkn_433/audit/diagnostics.py --out final_project/local/refit_corrected
python -B final_project/fkn_433/audit/calibration.py --frame-cache final_project/local/legacy_calibration --out final_project/local/legacy_calibration.json
```

The original corrected fixed-tree LoRA experiment uses one seed, 24 steps, rank 8 and eight negatives per positive. It updates the final decoder MLP down projection. For each of the two absolute similarities, the map pairs 1,001 equally spaced adapted quantiles with frozen quantiles over all unseen investor–asset pairs as of 31 May 2021. Interpolation is monotone and clipped to the endpoint values. The relative rank stays unchanged. All five contrasts in each of two windows share a familywise Bonferroni correction. These follow-ups use previously inspected windows, one adaptation seed and fixed trees. The separate [chronological refit](supplement/review2/refit.json) tests three adapter seeds with a downstream model fitted on May alone. Its seed 42 vector hash differs from the four-thread run. The two standalone gains agree within 1e-12 on both dates. No cause for the different vector hashes is assumed.

The pre-correction reports and commands remain available at [the historical revision](https://github.com/shavrinaanastasia/DimSum/tree/b511b299fd54ffa01546df4531542a0d819aee64/final_project/fkn_433). Their training settings and scores belong to that revision. The private course PDF includes the PaperReview.ai link and version note. Tokens and student contact details are excluded from the public artifacts.
