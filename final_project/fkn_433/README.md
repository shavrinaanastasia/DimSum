# DimSum · official FKN final, 433 investors

The FKN assignment designates `FAR_Trans_GSB_FKN_Final_433_v2.zip`. [The team CSV](predictions.csv) scored **0.5484578383108775** on the official evaluator. It contains one method and 4,330 rows. All 433 investors had at least three eligible evaluation purchases, so the all-user and nonempty means coincide. The target covers 1 September through 30 October 2021 inclusive. FKN standings are calculated separately from GSB.

## Reproduce the final run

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

[Results](results.json) retain the full-precision course output and six bundled reference scores. A second implementation rebuilds the eligible universe and truth from the raw CSVs and checks every aggregate. The primary metric advantage over Latest Buy is +0.046725 (paired 95% user-bootstrap interval +0.033273 to +0.060975, 10,000 resamples). The gain over the supplied Encoder is +0.194761. These are complete-system comparisons. The fixed-shortlist text intervention is tested by the [matched Qwen/lexical development refits](../fkn/matched_control.json).

The union’s original order is ascending asset index. Its first ten scored 0.042704 on the same roster. This control isolates the effect of the complete learned ordering over its input rows. The candidates had no common retrieval-score order. The archived November paper, 500-user predictions, timings and peer-review evidence remain in [the earlier package directory](../fkn/README.md).
