# Additional development analyses for DimSum

The benchmark method and the paper's main comparison are frozen at experiment commit 003f86c0d687ef5a7b0a7c7a37f8d6092f7ca9b5. The public release also includes model checkpoints, the entry and the original evaluation scripts.

https://github.com/shavrinaanastasia/DimSum/tree/f3c6e3c672723c272f6707fd46897d54870bbbf7/final_project/fkn_433

We added these exploratory analyses on 14 December after earlier results were known. They do not generate or select official predictions. PROTOCOL.md and RETRIEVAL.md describe the separate comparisons. Use the existing benchmark README for setup, source data, versions and the release path. Run these commands from the repository root with Python 3.11.9. The optional figures use Matplotlib. The first check uses the Python standard library, the archived predictions and the aggregate files. It does not replace the course evaluator.

    python -B final_project/fkn_433/supplement/check_results.py
    python -m pip install -r final_project/fkn_433/supplement/requirements.txt

## Rebuild the historical frames and the two matched fits

    python -B final_project/fkn_433/audit/frames.py --out final_project/local/refit_corrected
    python -B final_project/fkn_433/audit/train.py --out final_project/local/refit_corrected

## Reproduce the exploratory comparisons

    python -B final_project/fkn_433/supplement/ablate.py . final_project/local/refit_corrected final_project/local/extended
    python -B final_project/fkn_433/supplement/overlap.py . final_project/local/refit_corrected final_project/local/extended
    python -B final_project/fkn_433/supplement/retrieve.py . final_project/local/refit_corrected data/FAR-Trans final_project/local/extended

The first command refits the 62 shared features on the same historical rows. The second reconstructs the original lists, seed contrasts and asset-type contributions. The third fits the extra retrieval policies and evaluates expanded shortlists on the two development windows. It checks every score using a separate ordering and discount calculation. The comparisons use pairing within dates. Always read the four contrasts for retrieval recall together with the four contrasts for final nDCG.

For the additional figures, use Matplotlib and the diagnostic summary shipped with the repository.

    python -B final_project/fkn_433/supplement/figures.py final_project/local/extended final_project/fkn_433/audit/diagnostics.json final_project/local/extended

The reference JSON files in this directory contain aggregate results, with no investor-level records. The additional experiments are outside the earlier code release. Elapsed times and byte digests of retrained models can depend on the machine and library versions. Use the same input ordering and environment as the benchmark README.


## Further checks

The [new experiment instructions](review2/README.md) cover date-specific grouping, the three-seed LoRA refit, recovery margins, frequent buyers and the cost of refreshing the asset cache. Use the same frozen audit files and data.


The [additional response analyses](response/README.md) require the previous follow-up. They cover the questions on the ten-page manuscript.


## Shreyber's cohort comparisons

The additional three panels in Section VI-D of the twelve-page paper use the historical runs in [the cohort folder](../../../cohorts/README.md). To check them without retraining, first install the pinned NumPy and pandas versions. Run the following from the repository root.

    python -B final_project/fkn_433/supplement/cohort_check.py .

This script checks the archived per-investor scores, the user counts, the paired cold-start comparisons and all sixteen sparse-minus-heavy compression contrasts over June and March. It consumes only the CSV and JSON files in cohorts/shreyber/outputs. Fitting the historical neighbour models from scratch requires the separate investor embedding archive. The benchmark entry and the corrected matched experiment are unchanged.
