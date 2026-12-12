# DimSum · official FKN final, 433 investors

The FKN assignment designates `FAR_Trans_GSB_FKN_Final_433_v2.zip`. [The team CSV](predictions.csv) scored **0.5484578383108775** on the official evaluator. It contains one method and 4,330 rows. All 433 investors had at least three eligible evaluation purchases, so the all-user and nonempty means coincide. The target covers 1 September through 30 October 2021 inclusive. FKN standings are calculated separately from GSB.

## How sensitive is a hybrid purchase-history ranker to the way it represents asset text?

For investors with prior purchases we vary the encoding of asset descriptions while keeping retrieval, initial order and training conditions fixed. The [matched refits](../fkn/post_review/temporal_check.json) estimate the all-user change in nDCG@10 from character TF-IDF to frozen Qwen at −0.000114 in June and −0.000052 in August. Both paired 95% intervals include zero. Our recommendation for new deployments is to establish a character TF-IDF reference before funding encoder refreshes.

[Team paper](DimSum_FKN_final_433.pdf) · [Defence slides](defence/DimSum_FKN_defence.pptx) · [Speaker notes](defence/DimSum_speaker_notes.pdf) · [Anna’s cohort analysis](../../cohorts/README.md)

### Does a standalone gain carry into a fixed hybrid?

This exploratory follow-up uses previously examined development windows. The [script](transfer.py) scores the same ordered shortlist of previously unbought assets for every condition. A warm investor enters this analysis if they buy at least one asset new to them in the label window. All distinct first-time purchases enter ideal DCG, including those outside the shortlist. We compare frozen Qwen with the archived rank-8, 24-step LoRA adapter trained on four pre-June snapshots. The standalone method uses decayed profile cosine. The hybrid updates all three text features while retaining its fitted trees. The primary experiment above instead refits the ranker for each representation.

| Development window | Buyers | Standalone change | Hybrid change | Hybrid change minus standalone change, adjusted interval |
|---|---:|---:|---:|---:|
| June, 60 days | 844 | +0.0322 | −0.0060 | −0.0382 [−0.0555, −0.0209] |
| August, 31 days | 452 | +0.0218 | −0.0005 | −0.0222 [−0.0411, −0.0040] |

Each window uses 20,000 paired investor resamples of all four scores together. Intervals use Bonferroni correction across both changes and their difference in both months. The [full results](transfer.json) include score levels, intervals, ordered candidate hashes and the adapter digest. The standalone improvement was larger in both months. Both hybrid intervals include zero. The result is conditional on the fitted trees, which may need recalibration after adaptation.

After building the activation cache with `fkn_lora_cache.py` as described below, use the same environment and run this command from the repository root.

```powershell
python -B final_project/fkn_433/transfer.py --data-dir data/FAR-Trans --frame-cache final_project/local/fkn --activations final_project/local/fkn_lora/activations.npz --out final_project/local/transfer_check.json
```

## Reproduce the final run

The [final paper](DimSum_FKN_final_433.pdf) links to the [exact official-run commit](https://github.com/shavrinaanastasia/DimSum/commit/aaee8ea3812c14c5e1303c246f03449a60453091) and [later development checks](https://github.com/shavrinaanastasia/DimSum/commit/8e46e0ae165eeb9bb455238ffda478e128815940). To regenerate the public paper with ReportLab installed, run `python final_project/fkn_433/make_paper.py --experiment-commit aaee8ea3812c14c5e1303c246f03449a60453091 --development-commit 8e46e0ae165eeb9bb455238ffda478e128815940 --out final_project/fkn_433/DimSum_FKN_final_433.pdf`.

From the repository root, extract the instructor archive under `final_project/local/release/` and place the four FAR-Trans source CSVs under `data/FAR-Trans/`. Use Python 3.11.9 and the archived CPU environment.

```powershell
python -m pip install -r final_project/fkn/requirements.txt
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='4'
$env:PYTHONHASHSEED='0'
python -B final_project/predict_433.py
python -B final_project/verify_433.py
Get-FileHash final_project/local/replay_433/predictions.csv -Algorithm SHA256
```

Both programs accept `--release`, `--data-dir` and `--output-dir`. Generation verifies the release, roster and source hashes. The output folder also holds the first ten candidates in their unchanged input order for the course comparison. Only `predictions.csv` is the team submission. Its SHA-256 is `207f80353325d87f59abb35823edd09fed6804ff334d71e45c67582540a4c008`.

The generator reuses the [development-selected three-seed LambdaRank ensemble](../fkn/development.json) and frozen Qwen3.5-0.8B asset embeddings, model revision `2fc06364715b967f1860aea9cf38778875588b17`. All 433 lists are built from pre-cutoff inputs. All users had at least 68 candidates and received ten distinct eligible assets. No fallbacks or invalid outputs occurred. The [run record](run.json) gives model hashes and local generation time (29.53 s on Ryzen 7 3750H). This includes loading and filtering, EASE/iALS construction, feature generation, checkpoint scoring, CSV generation and validation. Input hash checks, control generation and evaluation are separate. No checkpoint refit or new LLM inference was required. Earlier matched three-seed training plus development scoring took 269.5 s for Qwen, 260.7 s for TF-IDF, after feature preparation. The FKN tiebreak uses common-condition timing.

## Evaluation and interpretation

The first Stanford AI review asked for a matched multi-seed reranking comparison. The first two development rows on page 2 of [the exact paper reviewed](https://github.com/shavrinaanastasia/DimSum/blob/fa27f789a5fa579d3167ce1337a94f711a48f4b5/final_project/fkn/DimSum_FKN_paper.pdf) already compare Qwen (0.091469) with character TF-IDF (0.091583) under the same grouping, horizon, candidates, 357-tree budget and three seeds. The paired 95% interval for the difference was −0.000594 to +0.000349. We added the August replication and retrieval checks after the first review. The second Stanford AI review recommended workshop acceptance for the [revised manuscript](https://github.com/shavrinaanastasia/DimSum/blob/b06b3205960f360fef461892e1bd162dd5f4bca2/final_project/fkn_433/DimSum_FKN_final_433.pdf). The course PDF links privately to that earlier assessment and identifies the additional transfer analysis. PaperReview.ai returned a document classification error on the new submission with the venue field blank.

The generator stops if the Qwen features are missing or nonfinite, or if a ranking fails validation. A second run reproduced the team and control files byte for byte.

[Results](results.json) retain the full-precision course output and six bundled reference scores. A second implementation rebuilds the eligible universe and truth from the raw CSVs and checks every aggregate. The primary metric advantage over Latest Buy is +0.046725 (paired 95% user-bootstrap interval +0.033273 to +0.060975, 10,000 resamples). The gain over the supplied Encoder is +0.194761. These are complete-system comparisons. The fixed-shortlist text intervention is tested by the [matched Qwen/lexical development refits](../fkn/matched_control.json).

The union’s original order is ascending asset index. Its first ten scored 0.042704 on the same roster. This control isolates the effect of the complete learned ordering over its input rows. The candidates had no common retrieval-score order. The archived November paper, 500-user predictions, timings and peer-review evidence remain in [the earlier package directory](../fkn/README.md).

**Historical exposure.** The 433-user rerun used the existing development-selected checkpoints and strictly pre-cutoff feature rows. HW3 had previously evaluated all 433 eventual final users in a September 30-day window, including 408 with an eligible target. An earlier iALS parameter grid included outcomes through January 2022. The archive leaves open which historical window determined the inherited settings. The retrospective result therefore cannot establish performance on an untouched future period.

## Additional checks after the workshop review

The [question-by-question author response](STANFORD_RESPONSE.md) links each of the eight reviewer questions to the relevant experiment, original manuscript or remaining limitation.

The [historical text and subgroup checks](review_checks.json) and [adapter sensitivity results](adapter_sensitivity.json) use outcomes ending before 1 September 2021. These analyses followed the original Stanford review and the freeze of the official submission. Each method, history bin and training configuration is reported. The official CSV and checkpoint hashes appear above.

* The first comparison ranks already-shortlisted unseen assets for warm investors who subsequently bought an asset new to them. Binary nDCG includes all their first-time targets in the ideal denominator. A separate retrieval comparison adds ten unseen assets outside each shortlist and counts extra hits. MiniLM uses mask-weighted mean pooling and L2-normalized embeddings; character TF-IDF and Qwen use normalized purchase-profile cosine. BM25 uses word unigrams, positive Robertson IDF, k1=1.2, b=0.75, and historical term-presence queries weighted by purchases with a 365-day half-life. Ties follow ISIN order. Paired user bootstrap intervals use 10,000 resamples with Bonferroni adjustment for two new text contrasts in two windows.
* The June subgroup analysis uses Anna’s independently fitted Qwen and TF-IDF rerankers. It joins her per-user scores to the count of distinct assets previously bought. It includes all users in each of four historical bins, accounts for four comparisons, and reports paired percentile intervals and a two-sided within-user sign-flip sensitivity check (100,000 draws).
* The adapter checks repeat the original four pre-June training snapshots and seed 42. A longer fit (rank 8, 48 steps) and a higher-capacity fit (rank 16, 24 steps) use the same last decoder MLP, fixed scaling factor 1 and frozen downstream ranker. June and August reproduce the archived rank-8, 24-step reference before interpreting the new arms. Paired 95% intervals are nominal, based on 5,000 bootstrap samples of the original roster size.

Use the prediction environment above plus CPU PyTorch 2.15.0 and Transformers 5.22.2. The MiniLM download is public. Reproducing the adapter activation cache also requires the pinned Qwen snapshot in the Hugging Face cache.

```powershell
hf download sentence-transformers/all-MiniLM-L6-v2 config.json tokenizer_config.json tokenizer.json vocab.txt special_tokens_map.json model.safetensors --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 --local-dir final_project/local/minilm
python -B final_project/fkn_433/review_checks.py --data-dir data/FAR-Trans --minilm final_project/local/minilm --out final_project/local/text_check.json
hf download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17
python -B final_project/fkn_lora_cache.py
python -B final_project/fkn_433/adapter_sensitivity.py --data-dir data/FAR-Trans --frame-cache final_project/local/fkn --activations final_project/local/fkn_lora/activations.npz --out final_project/local/adapter_check.json
```

### Matched refits inside the learned reranker

The five arms share 1,622,685 training rows from twelve monthly snapshots, the same candidate order and behavioural features, and the same three seeds at 357 boosting rounds. Each LambdaRank group comprises one investor’s rows across months. Each snapshot’s ordered investor–asset pairs must reproduce its archived SHA-256. Only the three text-feature columns change. The Qwen-last and character-TF-IDF control ensembles must also reproduce both published window scores within 1e-12. For efficient development scoring, feature rows are constructed only for investors with a target. Every other roster member contributes exactly zero to every method. June has 9,965 roster members; August has 11,217.

The mean-pooled Qwen arm uses the original revision, prompt, FP32 settings and final hidden layer, with left padding and an attention mask to exclude padding. The mean includes the instruction tokens. The cache builder checks finite hidden states and compares each asset’s last-token vector with the original cache. A separate numerical control takes last and mean from the same forward pass and passes them through identical feature extraction and fitting. It has two prespecified contrasts (June and August) with its own familywise 95% intervals. MiniLM uses its published mean-pooling operation. BM25 uses the same lexical parameters as the retrieval diagnostic. For BM25, the profile feature is the decay-weighted sum of historical asset-to-candidate BM25 scores. The other features are its within-universe rank and the maximum score from a different historical asset. All three are computed before cutoff.

For the primary Qwen-minus-character-TF-IDF contrast, buyer-only means include every roster member with at least one eligible target, including buyers scoring zero. The approximate minimum detectable all-user difference is `(z_0.975 + z_0.80) × SE`, where SE is the sample standard deviation of paired investor differences divided by the square root of the roster size. This normal approximation uses nominal two-sided alpha 0.05, 80% power, and the fitted three-seed ensembles as fixed. The two secondary bootstrap families use Bonferroni alpha 0.05/8 for the text comparisons and 0.05/2 for the same-forward pooling checks.

The [results](matched_text.json) include per-seed all-user means and paired investor-bootstrap intervals for each alternative minus last-token Qwen, with Bonferroni adjustment across eight contrasts. Intervals describe investor-sampling uncertainty conditional on the three fitted models. The same fits score June and August. For the exploratory 2–4-asset subgroup highlighted by Anna’s refit, a separate check measures Qwen minus character TF-IDF in the primary models. June reuses her discovery roster, and August provides a temporal follow-up; each interval is nominal and the history-size group is held fixed across windows. The commands below use the cached Qwen and MiniLM versions described above and write intermediate arrays locally.

```powershell
python -B final_project/fkn_433/qwen_pooling.py --out final_project/local/qwen_mean.npz
$studyArgs = @('--data-dir','data/FAR-Trans','--frame-cache','final_project/local/fkn','--work','final_project/local/matched_text','--minilm','final_project/local/minilm','--pool','final_project/local/qwen_mean.npz')
python -B final_project/fkn_433/matched_text.py @studyArgs
python -B final_project/fkn_433/matched_text.py @studyArgs --report --out final_project/local/matched_text_check.json
```
