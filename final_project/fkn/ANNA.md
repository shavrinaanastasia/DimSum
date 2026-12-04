# Anna's contribution and the earlier proposed case check

Anna published her independent cohort, compression and cold-start experiments under [cohorts](../../cohorts/README.md) at commit `4665c17`. Her per-user results reproduce the official team's all-user score on the recorded CSV. Her separate checkpoint replay differed. The steps below preserve the original optional single-user exercise. The paper credits the analyses evidenced in her upload.

Please own one small piece of the original sparse-history analysis. Pick the June development case identified in `anna_case.json`. This investor had only one to four prior eligible assets. The file provides inputs for your check.

1. Compare each of the ten recommendations with the future purchase set. Record the hit ranks. Calculate DCG@10, ideal DCG@10, and their ratio independently.
2. Decide which future purchases were repeats and which were first-time buys. Explain in two or three sentences what the ranking did well or missed for this particular investor.
3. Save your arithmetic, interpretation, name and date in a short note in the team repository. Cite your note in the paper's contribution paragraph once you have verified it.

This case uses only the development window. Your note is independent of the submitted rankings and can also serve as your example during questions. Leave the official prediction CSV as generated.
