# Response to the selected PaperReview.ai review

The linked review in the private course PDF assessed [the earlier workshop manuscript](https://github.com/shavrinaanastasia/DimSum/blob/b06b3205960f360fef461892e1bd162dd5f4bca2/final_project/fkn_433/DimSum_FKN_final_433.pdf). It did not assess the corrected checkpoints or the new calibration study. These answers follow its seven questions. The first review and its [separate response](https://github.com/shavrinaanastasia/DimSum/blob/b511b299fd54ffa01546df4531542a0d819aee64/final_project/fkn_433/STANFORD_RESPONSE.md) belong to a different stage. No review token is published here.

### 1. Which model and tokenizer did we evaluate, and would a different backbone matter?

Section 3.2 specifies Qwen/Qwen3.5-0.8B, the corresponding AutoTokenizer and the model repository revision, prompt, FP32 inference, 128-token cap and last non-padding hidden state. The supplied Qwen3-1.7B rewrites descriptions in another pipeline. It cannot isolate a model-size effect. We have no matched larger-model estimate.

### 2. How did we control for multiple comparisons?

The declared June matched difference has a nominal paired 95% interval with 10,000 investor draws. August is a temporal follow-up with the same fitted models. We make no joint significance claim from the two nominal intervals. The corrected [adapter and calibration analysis](audit/diagnostics.json) uses 20,000 draws and a ten-contrast Bonferroni family of five paired contrasts in each of two windows. [The earlier mapping check](audit/calibration.json) has its own four-contrast family. The original [representation study](matched_text.json) used eight representation contrasts and a separate two-window pooling family. No adjustment erases the reuse of development data.

### 3. Is there a specialist financial text baseline?

The earlier comparison includes general-purpose MiniLM and BM25. A finance-specific sentence encoder remains an open comparison. The corrected experiment changes only three features and refits the same supervised architecture under each representation.

### 4. Could learned retrieval improve coverage?

The union combines historical purchases and five retrieval sources. The supervised component orders that union. Out of 1,236 missed first purchases in corrected June development, 311 were absent and 925 were in the shortlist. A learned retrieval policy would require a separate coverage and end-to-end ranking test. [Earlier expansion experiments](../fkn/post_review/retrieval_check.json) assessed additional coverage only.

### 5. How much does the fitted ranker use asset text?

The [corrected feature attribution](audit/diagnostics.json) includes a fixed seed-42 sample of 4,096 first-purchase candidate rows per development window. We sum the signed TreeSHAP values across the three models, check the reconstruction of each ensemble prediction and then sum absolute values across rows, excluding the intercept. The three text features contribute 3.64% in June and 3.74% in August by that descriptive measure. Correlations limit causal interpretation. Section 5 also tests the sensitivity of the fitted trees to the scale of these inputs.

### 6. What size of difference could we detect?

The corrected all-user minimum detectable effects are 0.000752 and 0.000527 under a normal approximation with 80% power, two-sided nominal alpha 0.05 and the fitted models fixed. We use 2.80 times the sample standard error of paired differences. These are sensitivity calculations. We did not test equivalence.

### 7. Does the conclusion depend on counting investors without a purchase?

Among all buyers, including those with no hits, the corrected differences were -0.000891 in June and -0.000004 in August. Empty-target investors contribute exactly zero to both arms, so excluding them rescales the difference in a fixed window without changing its sign. All 433 official investors have eligible purchases by design.

### Corrections after the reviewed manuscript

The primary comparison retains the earlier population definition, intervention and outcome. The title now states a sensitivity question. We separately label the paired transfer and calibration analyses as exploratory. The [correction protocol](audit/PROTOCOL.md) explains the revised iALS setting and date-filtered stopping rule. The correction replaced the earlier configuration regardless of benchmark score. Only the corrected CSV is offered as the final submission.

