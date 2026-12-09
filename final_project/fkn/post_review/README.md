# Reproduce the post-review development checks


The official Stanford review covers the original paper at the revision below.
These two analyses followed that review. The official predictions and models
were not changed. Neither test uses outcomes from the September official window.

The original study is pinned to the following revision of the shared repository
fa27f789a5fa579d3167ce1337a94f711a48f4b5:
https://github.com/shavrinaanastasia/DimSum/tree/fa27f789a5fa579d3167ce1337a94f711a48f4b5

From the repository version containing this directory, supply the original dataset and
course release as described in final_project/fkn/README.md. Install its pinned
requirements. For the archived candidate fingerprints, the reference machine
used Windows AMD64, Python 3.11.9 and NumPy's default X86_V3 CPU dispatch.
The August check reproduces the June fingerprints and matched metrics first.
Building the historical frames with an empty cache requires several GB of disk.

Run the following PowerShell commands from the repository root.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='4'
$env:PYTHONHASHSEED='0'
python final_project/fkn/post_review/review_retrieval.py --repo . --data data/FAR-Trans --release final_project/local/release/FAR_Trans_FKN_Final --out final_project/local/review_rerun/retrieval_check.json
python final_project/fkn/post_review/review_temporal.py --repo . --data data/FAR-Trans --release final_project/local/release/FAR_Trans_FKN_Final --cache final_project/local/fkn --out final_project/local/review_rerun/temporal_check.json
```

Compare the two results with the JSON records in this directory.
The retrieval script checks the June base coverage against the archived
diagnostics. Its paired target-weighted recall bootstrap resamples investors
with at least one first-time target separately within each window. The
reranking bootstrap resamples the complete development roster, including
investors with empty future purchase sets.

To regenerate the public paper from its predecessor and both JSON files, install PyMuPDF and run `python final_project/fkn/post_review/build_author_revision.py` from the repository root. The revision identifies the November release, explains prior exposure and replay differences, and separates the measured batch time from the unmeasured incremental encoder cost. The course copy uses the same builder with a review-linked original and a separate output path.
