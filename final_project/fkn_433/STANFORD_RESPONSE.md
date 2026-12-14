# Responses to the manuscript reviews

**Team DimSum · Anastasiia Shavrina and Anna Shreyber · 14 December 2026**

The Stanford Agentic Reviewer recommended workshop acceptance for [the paper submitted on 10 December](https://github.com/shavrinaanastasia/DimSum/blob/b06b3205960f360fef461892e1bd162dd5f4bca2/final_project/fkn_433/DimSum_FKN_final_433.pdf). That recommendation applies to the December 10 paper. A later eight-page IEEE manuscript received a scientific assessment on 14 December. The subsequent ten-page paper addresses its six questions below. The private LMS copy identifies exactly which version its review link covers.

[Final paper](DimSum_FKN_final_433.pdf) · [Prediction and reproduction instructions](README.md) · [Additional code and results](supplement/README.md)

## Twelve-page cohort revision

The only change to the eleven-page scientific text is the expansion of Section VI-D on page 9. Shreyber’s archived experiments document cold-only ranking versus popularity and both hybrid variants, the sector breakdown for warm investors, and standalone PCA and UMAP comparisons by history size. [Data and original code](../../cohorts/README.md) and [the verification script](supplement/cohort_check.py) accompany the tables. These older development runs do not alter the corrected refits or the official predictions. The responses below concern earlier assessments.

## Five questions on the ten-page manuscript

Stanford described the study as credible and recommended independent replication and a targeted study of transfer for a top-tier venue. It did not issue a numerical course grade. The [ten-page manuscript](paper/reviewed.pdf) is the exact public PDF it assessed. The new tests below followed that review. The [response folder](supplement/response/README.md) contains the scripts, outputs, design and chronology amendment.

### 1. Which decisions preceded inspection?

| Stage | What was already known | Decision and scope |
|---|---|---|
| Earlier development | Earlier experiments included dates that later overlapped the official horizon. | We inherited the research question, shortlist sources, shared features, June and August comparison and frozen-Qwen system. There is no claim of prospective registration. |
| Corrected replay | Earlier benchmark and development results were known. | [The correction protocol](audit/PROTOCOL.md) fixed the disjoint grid, questionnaire dates, original sampling fraction, text-blind validation procedure, training windows and seeds before the corrected replay. It retained Qwen regardless of the new score. |
| Eight-page article | Corrected estimates were known. | We added a shared-only control, buyer-level analysis and a fixed set of expansion policies. See [the development protocol](supplement/PROTOCOL.md) and [retrieval plan](supplement/RETRIEVAL.md). |
| Ten-page article | The eight-page results and review were known. | We added five exploratory checks under [the follow-up design](supplement/review2/DESIGN.md). |
| Current revision | The ten-page results and review were known. | We added date-specific early stopping, a corrected compact encoder, target movements and a longer refit on the same development periods. We made no new September predictions. |

No independent cohort or untouched time period was available. A new evaluation would require a genuinely new period, locked model choices, equal horizons and a decision rule fixed before inspecting purchases.

### 2. How often do labels differ, and does date-specific early stopping help?

The [query audit](supplement/response/query.json) counts 2,708 of 4,425 investor queries with at least one asset labeled differently across dates. There were 14,622 such investor–asset pairs. A purchase in one window and its absence in another are compatible observations. At serving time the investor has a single date. Date-specific grouping reflects that setting. May validation selected 243 rounds. Neither adjusted interval for the encoder contrast excludes zero. The audit does not establish a general predictive advantage of one grouping scheme.

### 3. Do relevant assets cross the top-ten boundary?

We reconstructed both frozen controls and the adapted rankings before [counting movements](supplement/response/positions.json). Of the 719 retrieved June targets that improved in cosine rank, 345 began outside the original ensemble’s top ten. The raw and mapped swaps moved 14 and 15 across the boundary. The refit moved 26 of 347 across relative to its own May-only control. Entrants alone omit exits. Counts condition on the observed similarity improvement and do not estimate the causal effect of a specific split or feature.

### 4. Is this specific to the encoder or to the May refit?

The [MiniLM experiment](supplement/response/compact.json) changes only the three representation inputs under the corrected twelve-window procedure. The [five-month test](supplement/response/longer.json) compares January–May with May alone under the same earlier adapter, using separate histories for adapter and tree labels. The original October–April adapter cannot support this longer refit without reusing labels. The new experiment separates training duration from adapter choice within its two arms. It still uses one tree seed and does not test a finance-specific encoder.

### 5. What would justify switching?

Use the served investor as the denominator, since inference and monitoring costs apply even to clients who do not buy. A firm would need the number of served lists, incremental operating and integration costs, its own value per aggregate score unit and measured latency constraints. Only under an assumed local linear valuation does the ratio in Section VIII-C define a break-even threshold. The 36-description CPU probe provides timing context. It cannot establish the firm's actual monetary value or a production service level.


## Six questions about the eight-page IEEE manuscript

The primary question, models for the main comparison and 433 official rankings remain fixed. The following experiments used previously examined development data. See [the design](supplement/review2/DESIGN.md) and [the commands](supplement/review2/README.md).

1. **Should a query span months?** Section III-D distinguishes the April labels, May validation and June evaluation. Table V replaces 4,425 investor queries with 16,748 investor-by-date queries and retains every ordered row. The adjusted intervals for both changes in the encoder contrast include zero.
2. **How large a benefit would matter?** Section VIII-C illustrates a gain of 0.001 per investor and the effect of a threshold ten times smaller. In three batches of twelve, resident Qwen took 94.67 seconds and TF-IDF took 0.0436 seconds on this CPU. Both timings exclude disk writes. This small, concurrent-load check cannot establish a monetary benefit or production latency.
3. **Can the downstream ranker adapt?** Table VII uses October through April examples for the adapter and May for the trees, with the same activation cache for both arms. The three adapter seeds gave mean standalone gains of 0.0269 and 0.0233, against −0.0046 and +0.0012 after refitting. Both refit intervals include zero. The adjusted differences between the refit and standalone gains exclude zero. The one-month tree fit limits generalization. Seed 42 has different vector hashes across the two runs, but standalone gains match within 1e-12. The two runs used different thread counts. We did not isolate the cause.
4. **Why did recovered purchases fail?** Section VI-C and Table IX measure oracle limits, score gaps, feature availability and ranks. The five-signal additions placed recovered purchases at median positions 64 and 66. All five retrieval signals were present. Other inputs had missing values in both groups. The observed margins locate the problem without proving a cause.
5. **What about active buyers and independent replication?** Section VI-E compares all three methods for the same 432 frequent June buyers. All adjusted intervals span zero. We did not create rival entries on the 433 official buyers. Section VIII-D explains why the active-buyer slice and August check cannot substitute for a future, unobserved trial.
6. **Are the August estimate and confidence formula consistent?** Tables II and III use one expression for the August contrast. Multiplying the buyer difference by 939/11,217 gives −3.035 × 10⁻⁷ after rounding. Section III-B places the iALS multiplier of one outside the logarithm. The factor four inside scales the decayed count.

## What the workshop reviewer had already seen

The December 10 paper already contained the 433-investor benchmark, the matched Qwen and character TF-IDF refits for June and August, three seeds, general MiniLM, BM25 and pooling comparisons, a ten-slot heuristic retrieval test, adapter training and a purchase-history subgroup analysis. We retained the main question. For investors with prior purchases, how much does changing the representation of asset text affect top-ten accuracy when the ranker already has purchase and collaborative signals?

Within each version, we held the ordered shortlists, labels and training procedure fixed across the two text models. The correction rebuilt the shortlists and models for both arms. Values from different versions therefore cannot isolate the effect of replacing an encoder.

## Corrections we made independently of the review

| Evidence | Reviewed 10 December | Corrected final experiment |
|---|---|---|
| iALS confidence multiplier and iterations | 10 and 12 | 1 and 10 from the earlier historical window |
| Profile dates during validation | Inherited budget used 162 investors with later questionnaire dates | Both profile dates checked at each cutoff |
| Feature sampling and boosting rounds | 0.5 and 357 | 0.8 and 304 after May validation on shared features |
| Matched training rows | 1,622,685 | 1,622,651 |
| June Qwen minus TF-IDF | −0.000114 | −0.000152 |
| August Qwen minus TF-IDF | −0.000052 | −0.00000030 |
| Primary interval, resamples per date | 3,000 | 10,000 |
| Official nDCG@10, same 433 investors | 0.5484578383108775 | **0.5492708710366201** |
| Generation on the recorded CPU runs | 29.53 s | 34.05 s |

The earlier grid search included a window that overlapped the eventual evaluation period. We restricted the replacement setting to the grid ending in February 2021. We rebuilt all 12 training windows and both development frames. We kept frozen Qwen as the entry and committed to replacing the configuration regardless of the new score. Earlier results were already known. The replay is retrospective. The difference between versions reflects multiple changes and gives no estimate of Qwen's individual contribution.

Evidence includes the [earlier result](https://github.com/shavrinaanastasia/DimSum/blob/b06b3205960f360fef461892e1bd162dd5f4bca2/final_project/fkn_433/results.json), [correction protocol](audit/PROTOCOL.md), [earlier grid](audit/earlier_grid.csv), [rebuilt frames](audit/frames.json), [paired training report](audit/training.json), [run record](run.json) and [official evaluator output](results.json).

## Seven questions about the December 10 manuscript

### 1. Which checkpoint and tokenizer were used?

Section III-C gives the complete prompt, the model and AutoTokenizer [revision](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17), FP32 inference, left padding, 128-token cap and last non-padding hidden state. Qwen3.5-0.8B contains 852,985,920 parameters in the loaded model, including 752,393,024 in the text backbone. Only the text backbone encoded descriptions. We have no matched larger-model experiment. The supplied Qwen3-1.7B baseline rewrites text in a different pipeline.

### 2. How did we account for multiple comparisons?

The appendix separates the historical five-way comparison into eight contrasts against cached Qwen and a two-contrast family for mean versus last-token pooling on the same recomputation path. Both used Bonferroni adjustments with 10,000 paired resamples per contrast. The primary June and follow-up August estimates in Table II have separate nominal intervals. The new refit, adaptation with calibration, and retrieval tests have distinct exploratory families of four, ten and eight contrasts respectively, with 20,000 paired resamples. These adjustments cannot remove the effect of earlier inspection of the data. See the [earlier comparisons](matched_text.json) and [adaptation results](audit/diagnostics.json).

### 3. Did a specialist sentence encoder do better?

We tested general-purpose all-MiniLM-L6-v2. The appendix reports its earlier differences from cached Qwen, +0.000009 in June and +0.000277 in August. Both adjusted intervals span zero. A finance-specific sentence encoder, a cross-encoder and a matched larger model remain open tests.

### 4. Can learned retrieval improve coverage and top-ten accuracy?

We added three logistic models trained on April 2021 candidates outside the historical union. Each expansion added ten assets. Table VIII reports the original union, 90-day popularity, a learned five-signal model and versions that add lexical or Qwen similarity. The five-signal model recovered 87 additional June targets and 45 August targets relative to the original union. Compared with popularity, first-time recall rose by 2.10 percentage points in June and 1.20 in August. Only the June interval excludes zero. No additional candidate entered a buyer's top ten under the fixed ranker. Thus coverage improved while the final lists stayed unchanged. We did not retrain the ranker on expanded lists. See [policy and contrasts](supplement/RETRIEVAL.md) and [retrieval results](supplement/retrieval.json).

### 5. How much does the ranker use asset text?

Section VI-A shows that the three text features accounted for 3.64% and 3.74% of total absolute TreeSHAP attribution on sampled first-purchase candidates. Correlated inputs limit a causal interpretation. Table IV supplies a direct test. Refitting with the 62 shared features yielded 0.090903 in June and 0.040735 in August. All four adjusted intervals for adding either text representation span zero. Section V now compares adaptation on the same buyers and first-time candidates, and tests score calibration. The standalone gains were larger than the fixed hybrid gains. Table VII adds the May-only refitting check described above. See [refit](supplement/ablation.json) and [paired diagnostics](audit/diagnostics.json).

### 6. What size of difference could this comparison detect?

Section IV-B reports approximate all-investor detectable effects of 0.000752 and 0.000527 at 80% power and a nominal two-sided 5% level. We use 2.80 times the paired standard error conditional on the fitted ensembles. These are sensitivity calculations. Equivalence remains untested.

### 7. Do empty target sets drive the result?

Table II reports both full-roster and buyer-only means. Removing empty targets changes the Qwen-minus-TF-IDF estimates to −0.000891 in June and −0.000004 in August. Including investors with zero targets scales both methods by the same buyer share. All 433 official investors have eligible purchases by design. Their mean cannot be extrapolated to all investors.

## Further checks and limits

The final paper states the normalization rule before interpreting the results. It separates changes to the candidate set from changes to the ranking, and discusses [retrieval bottlenecks in cold-start recommendation](https://arxiv.org/abs/2606.29947) alongside our returning-investor case. Tables II–IV and Figure 1 show how offsetting changes can lead to little movement in the mean. The [corrected Qwen and lexical refits](supplement/overlap.json) shared 9.36 of the top ten assets in June, but only 47 of 1,697 buyers received the same ordered list.

Only the complete system is compared with Latest Buy on the official cohort. Its advantage of 0.047538 cannot be attributed to Qwen. The matched test of the encoder is Table II, where the intervals include zero on both dates.
