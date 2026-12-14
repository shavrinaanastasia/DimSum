# Defence addendum for the 14 December paper

The nine existing slides use the corrected predictions. The optional lines below let the speakers cover the additional evidence within the six-minute talk. Reserve the remaining four minutes for questions.

## Slide 3 · Anastasiia

“Qwen and character TF-IDF changed three inputs on the same shortlist. The averages were close, but only 47 of 1,697 June buyers got the same ordered list. Gains and losses cancelled. We also removed all three inputs and refitted the model. Neither text representation showed a clear advantage over the 62 shared features alone.”

Point to Table II for the primary comparison, Table III for the buyer-level changes and Table IV for the new refit.

## Slide 5 · Anna

“We asked whether better retrieval could rescue the missed purchases. Ranking extra candidates with five retrieval signals added 87 first-time targets to the June shortlists and 45 to the August shortlists. The fixed ranker put none of the additions in its top ten. The recovered assets typically ranked 64th and 66th. We would next train on expanded lists.”

Table VIII compares all policies at ten extra slots. The 87 and 45 counts use the original union as reference. The comparison with popularity recovered 32 and 9 additional targets, respectively. These are targets, so they can include more than one purchase per investor.

## Slide 6 · Anastasiia

“The adapter improved standalone similarity, yet the fixed trees kept little of that improvement. We next refitted the trees on May purchases after adapting through April. Three adapter seeds improved June cosine ranking by 0.0269 on average. With new trees the estimate was minus 0.0046 and the interval included zero. Table VII shows why a stronger standalone score need not transfer.”

## Slide 8 · Anastasiia

“Earlier experiments exposed us to outcomes from this period. We corrected the historical setting selection and the questionnaire filters, then rebuilt the comparison. The corrected file contains 4,330 recommendations and the evaluator reproduces 0.5492708710366201. The checks were automated.”

The official score for this talk is 0.549271 rounded to six places. The archived full-system gain over Latest Buy is +0.047538. The measured generation time for the submitted run is 34.05 seconds. Refer to the [run record](../run.json) and [evaluator result](../results.json).

## If asked about the review

“The December 10 recommendation concerned an earlier manuscript. We kept the same question, corrected the historical selection procedure and rebuilt the comparison. The eight-page assessment prompted five more checks. The new review calls the ten-page manuscript a credible contribution. We then added a compact encoder, retested grouping, tracked top-ten crossings and extended downstream training to five months. The LMS report distinguishes those later tests. The professor assigns the grade.”

## If asked about the buyer population

“The 432 buyers in Section VI-E are a June development subset. The 433 investors in Table X are the September benchmark. Our submitted system beats Latest Buy by 0.047538 on that benchmark. The matched test of the encoder is Table II.”

## If asked about cost

“We timed 36 descriptions on the same loaded CPU. Qwen took 94.67 seconds and TF-IDF took 0.0436. This is a cache-refresh example under concurrent load. The official generation took 34.05 seconds using cached vectors.”

## If asked about personal contributions

Anastasiia can explain the candidate shortlist, LambdaRank comparison, asset encoder and adapter. Anna can explain questionnaire timing, the different historical training rows, the UMAP and subgroup analyses and her independent replay. Each speaker should distinguish personal checks from automated checks. The earlier HW3 hand calculation concerns a different run.


## If asked why better similarity could leave scores almost unchanged

“Consider June targets that moved up in the cosine ranking. Of those starting outside the hybrid top ten, 14 of 345 entered under the raw swap. Meanwhile 23 previously inside fell out. These are counts of targets under one adapter seed. They help explain why we measure served rankings directly.”

The grouping audit found 2,708 investors with different labels for the same asset across dates. Date-specific validation selected 243 rounds. Neither adjusted encoder contrast excluded zero. Keep the 304-round figure for the submitted system.
