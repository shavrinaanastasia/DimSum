# Defence notes

Allow roughly six minutes to present and four minutes for questions within the ten-minute team slot.

1. **Question and data, 60 seconds.** Describe the prediction as an ordered list of ten eligible assets for each warm investor. A repeat can be correct. All 500 users count; only 71 supply positive relevance. Show the official comparison from page two.
2. **Method, 90 seconds.** Use one example to walk from purchase history to candidates to order. Qwen encodes the asset description once. The ranker sees the resulting similarities alongside prior buys, recency and collaborative evidence.
3. **Controlled experiment, 90 seconds.** Explain why replacing the three text features while holding candidates, text, loss and boosting budget fixed tests the representation. Give the June difference and paired interval. The supplied Encoder is the course benchmark for complete systems.
4. **Results, roughly 60 seconds.** Distinguish the chosen development configuration, the official score, the strongest classical comparator, and the relevant supplied LLM comparator. Use the actual figures in the PDF.
5. **Failure and limitations, 60 seconds.** Explain the development miss. Distinguish a missing candidate from a candidate ranked below ten. Mention the 60-day window, small number of future buyers, and prior familiarity with a different September cohort.
6. **Contributions and reproduction, 30 seconds.** Name the experiment commit and frozen prediction checksum. Anna's cohort analysis reproduced the official score from that CSV. Her independent replay produced a different CSV. She also evaluated compression by history size and a cold-start model on development users. Anastasia's LoRA follow-up improved the encoder-only first-purchase ranking in June and August. The full-system intervals included zero.

For the research question, point to the first two June rows on page 2. Qwen and character TF-IDF encoded identical asset fields on the same shortlist. The difference was −0.000114 and the paired interval included zero. The official gain over Latest buy measures the complete system. Both Anna's independent matched refit and ours leave the representation advantage unresolved.

For the evidence check, follow the PDF → `evaluated.json` → `predictions.csv` → frozen experiment commit → prediction command. Cite checks you personally performed as such. The independent program in `final_project/fkn_verify.py` performs the automated checks. The larger September HW3 cohort contained all 500 official investors, and historical iALS tuning used a window ending in 2022. The post-release model choice used June labels. These facts limit claims about prospective generalisation.

For the failure case, the sole distinct future target was in the candidate pool at position 41 of 74. Across June, 300 first-time targets missed retrieval and another 942 reached the shortlist but fell below ten. For the individual contributions, identify Anna's compression results as a legacy investor-vector experiment with reconstructed buys and some later questionnaire dates. The official system uses cutoff-filtered asset text.
