# Five development checks for the December revision

All five analyses leave the 433 official lists unchanged. The fixed choices and limits of each comparison are in [DESIGN.md](DESIGN.md). These are retrospective experiments. The benchmark comparison of two complete systems cannot identify an encoder effect.

## Check the archived numbers

From the repository root, using the final supplement alongside the pinned audit files, run

    python -B final_project/fkn_433/supplement/check_results.py
    python -B final_project/fkn_433/supplement/review2/check_followup.py

These two checks use Python's standard library. The second matches the original fits, group counts, adapter examples, recovered targets and paired contrasts to the supplied aggregates. The predictions are evaluated separately by audit/verify.py.

## Reproduce the experiments

Follow [the supplement instructions](../README.md) to build the historical frames and fit both matched arms. Follow [the benchmark instructions](../../README.md) for the offline Qwen snapshot, activation cache and diagnostics. The refit command reads diagnostics.json under final_project/local/refit_corrected. Use the same input files and package versions. Use a fresh output directory to avoid reusing fitted trees. In PowerShell from the repository root, run

    $env:OPENBLAS_NUM_THREADS='1'
    $env:OMP_NUM_THREADS='4'
    $env:PYTHONHASHSEED='0'
    $env:PYTHONIOENCODING='utf8'
    $src='final_project/fkn_433/supplement/review2'
    $frames='final_project/local/refit_corrected'
    $out='final_project/local/december_experiments'
    python -B final_project/fkn_lora_cache.py
    python -B final_project/fkn_433/audit/diagnostics.py --out $frames
    python -B "$src/grouping.py" . $frames "$out/groups"
    python -B "$src/refit.py" . $frames data/FAR-Trans final_project/local/fkn_lora/activations.npz "$out/trees"
    python -B "$src/margins.py" . $frames data/FAR-Trans final_project/fkn_433/supplement/retrieval.json "$out/retrieval"
    python -B "$src/active.py" . $frames "$out/buyers" final_project/fkn_433/supplement/ablation.json
    python -B "$src/refresh.py" . data/FAR-Trans "$out/cost"

Compare the resulting aggregate JSON files with the five files here. Timings depend on hardware and concurrent work. Exact model hashes can vary across software versions. Keep local model files and investor data outside the public directory.

| File | Question | Paper |
|---|---|---|
| [grouping.json](grouping.json) | Do date-specific training groups change the encoder contrast? | Table V |
| [refit.json](refit.json) | Can trees trained after adaptation recover the standalone gain? | Table VII |
| [margins.json](margins.json) | How far are recovered assets from the top ten? | Tables VIII and IX |
| [active.json](active.json) | What happens among 432 frequent June buyers? | Section VI-E |
| [refresh.json](refresh.json) | How long did 36 descriptions take to encode on CPU? | Section VIII-C |

The May-only experiment separates adapter and downstream labels. It shares the previously chosen training budget and fixes the tree seed. The three seeds vary the adapter. The time comparison includes in-memory serialization after a warm-up. It excludes disk writes and downstream updates.
