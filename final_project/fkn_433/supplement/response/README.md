# Response analyses after the ten-page manuscript

These exploratory checks follow the review of the ten-page IEEE manuscript. They use no September benchmark labels. See [the plan and timing amendment](PLAN.md) and [the response](../../STANFORD_RESPONSE.md).

## Reproduction

The archived summaries can be checked without private data from the repository root.

    python -B final_project/fkn_433/supplement/response/check_response.py

To refit, first run the [previous follow-up](../review2/README.md) to create the training frames, checkpoints, adapter activations, the May-only refit and the date-specific grouping models. Use the same software versions. For the compact sentence encoder, put the local [MiniLM-L6-v2 snapshot](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) under final_project/local/minilm. The code checks the SHA-256 digest of model.safetensors. The following commands run offline.

    $env:OPENBLAS_NUM_THREADS='1'
    $env:OMP_NUM_THREADS='4'
    $env:PYTHONHASHSEED='0'
    $env:PYTHONIOENCODING='utf8'
    $src='final_project/fkn_433/supplement/response'
    $frames='final_project/local/refit_corrected'
    $prev='final_project/local/december_experiments'
    $out='final_project/local/review_response'
    python -B "$src/query.py" . $frames "$prev/groups" "$out/groups"
    python -B "$src/compact.py" . $frames data/FAR-Trans final_project/local/minilm "$out/compact"
    python -B "$src/positions.py" . $frames data/FAR-Trans final_project/local/fkn_lora/activations.npz "$prev/trees" "$out/positions"

Use fresh output paths. The original seed-42 checkpoint is under the historical frames folder. The May refit uses its own seed-42 checkpoint under the previous trees folder. Reproduction checks include hashes and reconstruction of ranking metrics. For a different machine, rely on the same thread settings and exact versions before interpreting any numerical drift.

## Files

* [query.json](query.json) counts conflicting dates for the same investor and ISIN. Validation uses the same May labels and shared features as the original procedure. Its 243 rounds are a prefix of each date-specific ensemble, so a second full training pass is unnecessary.
* [compact.json](compact.json) gives the corrected three-seed MiniLM run and paired differences against the two main arms.
* [positions.json](positions.json) tracks retrieved first-time targets that moved up under adapted cosine. Entrants, exits and movements are counts of investor–asset pairs. A raw swap and a monotone map use the original frozen trees. The May refit has its own May-only control.
* [longer.json](longer.json) compares January–May learning with May alone under the same earlier adapter. Using only October and December snapshots for this adapter ensures all its labels precede January.
    
The reported percentile intervals use seed 42 and 20,000 paired investor samples per window. Multiplicity adjustments cover two grouped comparisons, four MiniLM comparisons and ten training-duration contrasts in three separate families. None of these intervals measures uncertainty across new market periods.
