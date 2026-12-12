"""Render the final manuscript from the 433-user results and historical study records."""
import argparse
import json
import re
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "fkn"
REPO = "https://github.com/shavrinaanastasia/DimSum"
TITLE = "How sensitive is a hybrid purchase-history ranker to the way it represents asset text?"
STUDY = REPO + "/blob/f15f0e0d0151b57d336bce6bb49c78705086a33e/final_project/fkn_433/transfer.json"


def load(path):
    return json.loads(path.read_bytes())


def link(label, url):
    return f'<link href="{escape(url)}" color="#125E66"><u>{label}</u></link>'


def review_url(source):
    if source.suffix.lower() == ".txt":
        url = source.read_text(encoding="utf-8-sig").strip()
        if not re.fullmatch(r"https://paperreview\.ai/review\?token=[A-Za-z0-9_-]+", url):
            raise ValueError("Expected one Stanford review URL in the text file")
        return url
    import pymupdf
    with pymupdf.open(source) as source_pdf:
        links = {a["uri"] for p in source_pdf for a in p.get_links()
                 if a.get("uri", "").startswith("https://paperreview.ai/review?")}
    if len(links) != 1:
        raise ValueError("Expected one distinct PaperReview.ai review link in the source PDF")
    return links.pop()


def build(commit, dev_commit, out, review_source):
    if not all(re.fullmatch(r"[a-f0-9]{40}", sha) for sha in (commit, dev_commit)):
        raise ValueError("Supply the full published experiment commit")
    selected_review = review_url(review_source) if review_source else None
    result, run = load(HERE / "results.json"), load(HERE / "run.json")
    methods = {k: v["ndcg_at_10"] for k, v in result["references"].items()}
    methods.update({k: v["metrics"]["ndcg_at_10"] for k, v in result["evaluator"].items()})
    paired = result["paired_team_minus"]
    june = load(OLD / "matched_control.json")
    temporal = load(OLD / "post_review/temporal_check.json")
    root = REPO + "/blob/" + commit
    teal, ink = colors.HexColor("#175B59"), colors.HexColor("#182631")
    styles = {}
    for name, font, size, leading, before, after in [
            ("title", "Helvetica-Bold", 21, 24, 0, 7), ("h", "Helvetica-Bold", 14, 17, 7, 4),
            ("body", "Helvetica", 10.1, 13.6, 0, 6), ("small", "Helvetica", 9.1, 12, 0, 5),
            ("reference", "Helvetica", 9.1, 11, 0, 2)]:
        styles[name] = ParagraphStyle(name, fontName=font, fontSize=size, leading=leading,
            spaceBefore=before, spaceAfter=after, textColor=teal if name=="h" else ink)
    story = []

    def p(s, style="body"):
        story.append(Paragraph(s, styles[style]))

    def table(headers, rows, widths):
        t = Table([headers, *rows], colWidths=[w * mm for w in widths], repeatRows=1, hAlign="LEFT")
        t.setStyle(TableStyle([
            ("BACKGROUND",(0,0),(-1,0),teal), ("TEXTCOLOR",(0,0),(-1,0),colors.white),
            ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"), ("FONTNAME",(0,1),(-1,-1),"Helvetica"),
            ("FONTSIZE",(0,0),(-1,-1),9.2), ("ALIGN",(1,0),(-1,-1),"RIGHT"),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#EDF3F2"),colors.white]),
            ("TOPPADDING",(0,0),(-1,-1),3),("BOTTOMPADDING",(0,0),(-1,-1),3)]))
        story.extend([t, Spacer(1,5)])

    p(TITLE, "title")
    p("Anastasiia Shavrina and Anna Shreyber &nbsp;|&nbsp; Team DimSum, HSE FKN", "small")
    if selected_review:
        p(link("PaperReview.ai review of the earlier manuscript", selected_review)+" (Recommender Systems Workshop)", "small")
    p("Abstract", "h")
    p("A firm considering an asset encoder needs to know what it adds beyond investors’ trading histories. "
      "We replaced character TF-IDF with frozen Qwen in three features of a LightGBM LambdaRank model. "
      "On identical shortlists for warm FAR-Trans investors, the change in mean nDCG@10 was -0.000114 in June "
      "and -0.000052 in August. Both paired intervals include zero. In a follow-up on first-time purchases, "
      "fine-tuning Qwen improved ranking by text alone. The gains were significantly smaller inside the fixed "
      "hybrid model. On the separate 433-investor benchmark, the complete system scored "
      f"{methods['DimSum']:.6f} against {methods['latest_buy']:.6f} for Latest Buy. That comparison measures the whole pipeline.")
    p("1  Introduction", "h")
    p("A financial recommender can use the similarity between asset descriptions to infer what an investor "
      "might buy. The same signal may already be visible in recent purchases and in the behaviour of similar "
      "investors. This creates a distinction between the quality of an embedding in isolation and the information "
      "it adds to a learned ranking. We study this distinction on FAR-Trans [1].")
    p("<b>Research question.</b> For investors with prior purchases, how much does replacing character TF-IDF "
      "with frozen Qwen change mean nDCG@10 when a hybrid ranker already observes purchase history and "
      "collaborative signals on a fixed shortlist? First-time purchases are of particular interest because the investor "
      "has no direct purchase history for the target asset.")
    p("We isolate the representation in separately fitted rankers. We then decompose errors for assets new to the "
      "investor. In an exploratory extension, we compare the effect of fine-tuning on two rankings of exactly the "
      "same unseen assets. Pairing these effects removes differences in users, target sets and retrieval coverage.")
    p("2  Related work", "h")
    p("LLM-Rec [2] enriches item text through prompting. The supplied FAR-Trans Encoder uses a related strategy, "
      "appending Qwen paraphrases before TF-IDF scoring across the catalogue. Harte et al. [5] initialise BERT4Rec "
      "with language embeddings. CoLLM [6] and LLMEmb [8] combine collaborative and language information. We instead "
      "vary the representation in three text features of a transaction-based ranker whose retrieval stage "
      "is held fixed. This design also lets us measure how much of a standalone improvement reaches the hybrid.")
    p("3  Methods", "h")
    p("We exclude duplicate transactions and reconstructed positions (negative IDs). We use profile rows and "
      "questionnaires dated before cutoff. All 785 official assets have metadata and a prior positive price. Shortlists "
      "combine prior buys with the top 50 each from user and item neighbours, EASE [4], implicit ALS and 90-day popularity.", "small")
    p("We use Qwen/Qwen3.5-0.8B and its AutoTokenizer at revision "
      "2fc06364715b967f1860aea9cf38778875588b17. The three-line PromptEOL [3] template inserts the asset name, "
      "category, subcategory and any available sector and industry at {t}.", "small")
    p('<font name="Courier">This financial asset:<br/>"{t}"<br/>means in one word:"</font>', "small")
    p("We left-pad and truncate to 128 tokens. The FP32 encoder uses the last non-padding token’s final hidden "
      "state. The mean-pooling control averages the same layer over all non-padding tokens, including the prompt. "
      "LightGBM receives cosine to the purchase profile (365-day half-life), its rank among eligible assets and "
      "maximum cosine to a different past asset (zero if none), alongside transaction and collaborative features.", "small")
    story.append(PageBreak())
    p("4  Matched reranking experiments", "title")
    p("For each investor, we sum the three LambdaRank model scores and return the ten highest-ranked distinct "
      "assets. Stable sorting preserves the original item order on ties. The cutoff for each feature precedes "
      "its prediction window. Repeated purchases within a window count once per investor and asset.", "small")
    p("We measure binary nDCG@10 by summing 1/log2(rank + 1) for hits and dividing by the ideal sum for up to "
      "ten distinct targets. Our primary estimate averages the paired difference between Qwen and character TF-IDF "
      "over investors with a prior buy and a known profile. Empty targets score zero.")
    p("4.1  Asset representation ablation", "h")
    p("We held candidate IDs and order, non-text inputs and the training procedure fixed. Each representation got a separate "
      "fit on twelve 30-day windows, grouping rows by investor across months, with 357 trees per seed (0, 1, 2). "
      "TF-IDF uses lowercase character 3-5-grams within word boundaries, sublinear frequency, smoothed IDF and "
      "minimum document frequency one on each eligible catalogue (13,628 June dimensions). Both use cosine.", "small")
    june_refit, aug_refit = temporal["2021-06-01"], temporal["2021-08-01"]
    windows = load(HERE / "matched_text.json")["windows"]
    contrast_rows = []
    for label, date, refit in [("June (60 days)", "2021-06-01", june_refit),
                               ("Aug. (31 days)", "2021-08-01", aug_refit)]:
        sensitivity = windows[date]["primary_contrast_sensitivity"]
        assert refit["buyers"] == sensitivity["buyers"]
        contrast_rows.append([label, f"{refit['users']:,} / {refit['buyers']:,}",
                              f"{refit['qwen_minus_tfidf']:+.6f}", f"{sensitivity['buyer_qwen_minus_char']:+.6f}",
                              f"{sensitivity['all_user_mde_80pct_two_sided_05']:.6f}"])
    p("Development excludes the earlier 500-user roster. We scored warm investors from 1 June to 30 July 2021 "
      "and reused the fits for 1-31 August. The August window also served in earlier adapter tests. Differences favour Qwen when "
      "positive. Each buyer mean includes buyers with zero hits.", "small")
    table(["Window", "Investors / buyers", "All-user diff.", "Buyer diff.", "80% MDE"],
          contrast_rows, [32,40,31,29,28])
    p(f"The paired 95% all-user intervals were [{june_refit['ci'][0]:+.6f}, {june_refit['ci'][1]:+.6f}] in June and "
      f"[{aug_refit['ci'][0]:+.6f}, {aug_refit['ci'][1]:+.6f}] in August (3,000 investor resamples). "
      "At 80% power and nominal two-sided 5% alpha, the approximate minimum detectable effect (MDE) equals "
      "2.80 times the paired all-user standard error, conditional on the fitted ensembles.", "small")
    p("<b>Primary comparison.</b> Across 9,965 June investors, Qwen scored 0.091469 and character TF-IDF "
      "0.091583. Across 11,217 August investors the scores were 0.040799 and 0.040851. Neither comparison "
      "establishes a Qwen advantage. Small effects in either direction remain plausible.", "small")
    p("4.2  Alternative representations and pooling", "h")
    p("Five representations filled the same three feature positions. MiniLM [7] uses the same asset "
      "descriptions. BM25 substitutes lexical relevance for cosine in the profile, rank and maximum.", "small")
    arm_labels = {"qwen":"Qwen last (cached)", "tfidf":"Character TF-IDF", "mean":"Qwen mean",
                  "minilm":"MiniLM", "bm25":"BM25"}
    arms = list(arm_labels)
    rows = []
    for arm, label in arm_labels.items():
        row = [label]
        for day in ("2021-06-01","2021-08-01"):
            record = windows[day]["arms"][arm]
            row.extend([f"{record['all']:.6f}", f"{record['minus_last']:+.6f}" if arm != "qwen" else "reference"])
        rows.append(row)
    table(["Text in LambdaRank","June nDCG","vs cached","Aug. nDCG","vs cached"], rows, [45,28,30,27,30])
    significant = [(day,k) for day,window in windows.items() for k in arms if k != "qwen"
                   and (window["arms"][k]["adjusted_ci"][0] > 0 or window["arms"][k]["adjusted_ci"][1] < 0)]
    if significant:
        months = {"2021-06-01":"June","2021-08-01":"August"}
        details = []
        for day,k in significant:
            row = windows[day]["arms"][k]
            lo,hi = row["adjusted_ci"]
            details.append(f"{arm_labels[k]} in {months[day]} ({row['minus_last']:+.6f}, interval [{lo:+.6f}, {hi:+.6f}])")
        inference = "Adjusted intervals excluded zero for " + ", ".join(details) + "."
    else:
        inference = "All eight adjusted intervals included zero."
    p("Bonferroni-adjusted bootstrap intervals use 10,000 paired investor resamples and familywise alpha 0.05. "
      "Four alternatives versus cached Qwen in two windows give eight contrasts (alpha 0.05/8). "+inference+
      " The pooling-only comparison uses the same forward pass and feature code, with a separate two-window "
      f"family (alpha 0.05/2). Mean minus last was {windows['2021-06-01']['paired_pooling']['mean_minus_last']:+.6f} "
      f"in June and {windows['2021-08-01']['paired_pooling']['mean_minus_last']:+.6f} in August. Both intervals "
      "included zero. Per-seed scores and intervals appear in the "
      +link("development results",REPO+"/blob/"+dev_commit+"/final_project/fkn_433/matched_text.json")+".", "small")
    p("4.3  Alternative behavioural models", "h")
    p("In June, the saved Qwen ensemble (0.091345) beat a 60-day challenger (0.090144) and their rank fusion "
      "(0.090269). Horizon, grouping and tree budget changed together. The matched refits above isolate the "
      "text representation.", "small")
    p("On identical June shortlists, all-user nDCG was 0.0804 for user neighbours, 0.0785 for implicit ALS, "
      "0.0752 for personalised PageRank, 0.0544 for co-purchase rules and 0.0913 for the complete ranker. "
      "We scored 1,697 buyers and counted the other 8,268 investors as zeros.", "small")
    story.append(PageBreak())
    p("5  First-time asset recommendation", "title")
    p("5.1  Failure analysis and candidate coverage", "h")
    p("In June, 2,186 of 2,605 repeat targets reached the top ten, versus 279 of 1,521 first-time targets. "
      "Of the 1,242 missed first-time targets, 942 were present in the shortlist and 300 were absent. One "
      "investor with six prior assets bought GRS088003017 twice, their sole distinct target. It ranked 41st "
      "of 74 candidates and earned zero nDCG@10. Dong et al. [9] found that low retrieval coverage could limit "
      "cold-start recommendation. For these warm investors, 76% of missed first-time targets had already reached the shortlist.", "small")
    p("We added ten unseen assets outside each existing shortlist. The table counts "
      "additional first-time targets reached. An increase in coverage still requires an end-to-end ordering test.", "small")
    ret = load(OLD / "post_review/retrieval_check.json")["windows"]
    table(["Window","Base hits / targets","Popularity","Word TF-IDF","Char TF-IDF","Qwen"],
        [[name, f"{w['base_hits']:,} / {w['new_targets']:,}", *[f"+{w['incremental_hits'][key]}"
          for key in ("popularity","word_tfidf","character_tfidf","qwen")]] for name,w in zip(["March","June"],ret)],
        [25,38,23,27,27,20])
    p("Popularity recovered the most additional first-time targets in both windows. The Qwen-minus-character-TF-IDF "
      "recall difference was -0.51 percentage points in March (95% interval [-0.98, -0.04]) and +0.07 in June "
      "([-0.50, +0.67]), with investors resampled in pairs.", "small")
    p("5.2  Standalone ranking of unseen assets", "h")
    checks = load(HERE / "review_checks.json")
    names = ["qwen", "character_tfidf", "minilm", "bm25", "popularity"]
    table(["Dev buyers","Qwen","Char. TF-IDF","MiniLM","BM25","Pop. 90d"],
          [[label, *[f"{checks['development_windows'][cut]['encoder_only_new_ndcg'][n]:.4f}" for n in names]]
           for cut,label in [("2021-03-01","March (1,291)"),("2021-06-01","June (844)")]], [38,22,32,24,21,23])
    p("We ranked previously unbought candidates for buyers of a first-time asset, including retrieval misses in ideal gain. "
      "MiniLM uses masked mean pooling. BM25 uses purchase-weighted word unigrams (k1=1.2, b=0.75). Qwen trailed "
      "MiniLM by 0.0633 and BM25 by 0.0922 in March. Both adjusted paired intervals excluded zero in March and "
      "included it in June (four contrasts). A component’s performance can depend on the evaluation window.", "small")
    p("5.3  Do standalone gains transfer to a fixed hybrid?", "h")
    p("Only 844 of 9,965 June investors bought a first-time asset. Comparing their standalone scores to the "
      "all-user hybrid mean would confound model choice with target mix and investor activity. We therefore "
      "ran a paired follow-up on previously examined windows.", "small")
    p("We kept warm investors with at least one first-time purchase, removed past purchases from each shortlist "
      "and used every distinct first-time target for ideal gain, including retrieval misses. June had 844 investors, "
      "1,521 targets and 72,374 candidate rows. August had 452, 748 and 36,194. Later outcomes define this "
      "diagnostic sample and labels. All four conditions use the same ordered rows and cutoff-time inputs.", "small")
    p("We trained a rank-8 LoRA adapter on the last decoder MLP’s down projection for 24 steps (seed 42). "
      "Each training example contrasts a first-time purchase with eight negatives in a 60-day window starting in "
      "October or December 2020 or February or April 2021. All labels precede June. Standalone ranking uses profile "
      "cosine. The hybrid updates all three text features in trees trained with frozen embeddings, without refitting.", "small")
    transfer = load(HERE / "transfer.json")["windows"]
    rows = []
    for key, label in [("standalone", "Profile cosine"), ("hybrid", "Fixed LambdaRank")]:
        for month, window in zip(["June", "August"], transfer.values()):
            scores, pair = window["ndcg_at_10"], window["paired"][key]
            lo, hi = pair["adjusted_ci"]
            rows.append([label, month, f"{scores['frozen'][key]:.4f}", f"{scores['adapted'][key]:.4f}",
                         f"{pair['change']:+.4f}", f"[{lo:+.4f}, {hi:+.4f}]"])
    table(["First-time nDCG@10", "Window", "Frozen", "LoRA", "Change", "Adjusted interval"],
          rows, [38,21,19,18,21,43])
    p("<b>Transfer contrast.</b> Let D be each investor’s nDCG@10 with the adapter minus their score with frozen "
      "Qwen. We estimate the mean of D(hybrid) minus D(standalone). A value of zero means that adaptation "
      "changes both ranking methods by the same amount on average. A negative value indicates a smaller effect "
      "in the hybrid. This paired contrast tests the difference directly.", "small")
    story.append(PageBreak())
    p("6  Results and discussion", "title")
    p("6.1  Effect of adaptation in each ranking method", "h")
    p("For each investor we subtracted the standalone change from the hybrid change. We resampled investors "
      "20,000 times per window, keeping their four scores together. Bonferroni intervals cover six contrasts "
      "(the two changes and their difference in each window) at a familywise 95% level.", "small")
    diffs = []
    for month, window in zip(["June", "August"], transfer.values()):
        pair = window["paired"]["hybrid_minus_standalone"]
        lo, hi = pair["adjusted_ci"]
        diffs.append(f"<b>{pair['change']:+.4f}</b> in {month} [{lo:+.4f}, {hi:+.4f}]")
    p("The difference was " + " and ".join(diffs) + ". Fine-tuning helped cosine ranking more in both windows. "
      "Both hybrid intervals include zero. The trees may rely on transaction features or on thresholds specific to "
      "frozen Qwen. Refitting on adapted vectors would test whether calibration matters. " + link("Paired estimates and row hashes", STUDY) + ".")
    p("At 48 steps, standalone June nDCG rose to 0.1912, while August fell to 0.1071. With repeat purchases and "
      "all investors restored, the 24-step hybrid changes were +0.000295 and -0.000016. All six nominal 95% intervals "
      "across rank 8 at 24 or 48 steps and rank 16 at 24 steps in both windows included zero. We used one training seed.", "small")
    p("6.2  Sensitivity to the length of purchase history", "h")
    p("Anna’s independent June refit tested investors with 1, 2-4, 5-9 and 10+ previously bought assets. The "
      "2-4 group had the largest estimated gain (+0.000715). Of 3,433 investors, 34 improved and 25 declined. "
      "Its adjusted bootstrap interval was [+0.000010, +0.001532]. The adjusted sign-flip test gave p=0.0625. "
      "We checked this group in the primary refits. "
      + " ".join(f"{label} gave {windows[day]['history_2_to_4']['qwen_minus_char']:+.6f} "
                 f"(n={windows[day]['history_2_to_4']['users']:,}, paired 95% interval "
                 f"[{windows[day]['history_2_to_4']['paired_ci'][0]:+.6f}, "
                 f"{windows[day]['history_2_to_4']['paired_ci'][1]:+.6f}])."
                 for day,label in [("2021-06-01","June"),("2021-08-01","August")])
      +" June shares the discovery roster. Neither check establishes a benefit that would justify targeting this group.", "small")
    p("6.3  Official evaluation of the complete system", "h")
    p("The v2 benchmark selects 433 investors who bought an eligible asset in June-August 2021 and at least three "
      "distinct assets from 1 September through 30 October 2021. All have targets, so both means coincide. "
      "Repeats count. Binary nDCG@10 divides the sum of 1/log2(rank + 1) for hits by the ideal sum for up to "
      "ten distinct targets. June development fixed the checkpoints. Section 6.4 documents prior exposure.", "small")
    labels = [("Popularity","popularity"),("CBF","cbf"),("Latest Buy","latest_buy"),
        ("Latest Buy or Sell","latest_buy_or_sell"),("Supplied original-text TF-IDF","original_text_cbf"),
        ("Supplied Qwen3-1.7B Encoder","llmrec_encoder"),("DimSum candidate union, unchanged order","candidate_order"),
        ("DimSum, frozen three-seed reranker with Qwen","DimSum")]
    table(["Method","nDCG@10, all 433"], [[name,f"{methods[k]:.6f}"] for name,k in labels], [114,46])
    d = paired["latest_buy"]
    p(f"DimSum beat Latest Buy by {d['difference']:+.6f} (paired 95% user-bootstrap interval "
      f"[{d['ci'][0]:+.6f}, {d['ci'][1]:+.6f}], 10,000 resamples). It improved {d['better']} users, lost on "
      f"{d['worse']} and tied on {d['tied']}. Its advantage over the supplied Encoder was "
      f"{paired['llmrec_encoder']['difference']:+.6f}. The cohort conditions the scale of these scores.", "small")
    p("We rescored the six bundled references. The supplied Qwen3-1.7B model paraphrases asset metadata before "
      "TF-IDF scoring. Original-text TF-IDF omits that rewrite. The last two rows compare the first ten candidates "
      "in ascending asset-index order with learned ordering of the same rows. This difference covers every "
      "ranking feature. Only the matched refits in Section 4 isolate the text representation.", "small")
    p("6.4  Limitations", "h")
    p("The official roster conditions on later purchases. Of 433 investors, 401 appeared in June development. "
      "Earlier coursework evaluated all 433 in September over 30 days, with 408 buyers. An inherited iALS grid "
      "included outcomes through January 2022. Its selection window is undocumented. The final rerun used frozen "
      "checkpoints and strictly pre-cutoff features. Prior exposure limits prospective claims. A fresh test would "
      "freeze the roster and rankers before collecting another 60 days of outcomes.", "small")
    story.append(PageBreak())
    p("7  Conclusions", "title")
    p("Frozen Qwen gave no reliable incremental gain over character TF-IDF in the matched refits. Fine-tuning "
      "improved standalone discovery in both windows. We saw no reliable gain in the fixed hybrid. For a new "
      "warm-user deployment we would first evaluate character TF-IDF and measure the incremental cost and relevance "
      "of refitting with adapted vectors. Purchase relevance alone cannot establish suitability or returns.", "small")
    p("Reproducibility", "h")
    p(f"The final release is FAR_Trans_GSB_FKN_Final_433_v2.zip. Both the course evaluator and an independent "
      f"implementation scored {run['rows']:,} rows at {methods['DimSum']!r}. Each investor received ten distinct "
      f"eligible ISINs. The smallest candidate set contained {run['minimum_candidates']}. Invalid outputs and fallbacks "
      "were both zero. The generator stops on missing or invalid features or lists. A second generation run reproduced both CSVs byte for byte.", "small")
    p(f"The 433-user generation took {run['generation_seconds']:.2f} s on an AMD Ryzen 7 3750H CPU. This includes "
      "input loading, as-of filtering, snapshot EASE/iALS signals, feature construction, scoring, CSV generation "
      "and validation. It reuses three fitted tree ensembles and 702 cached asset-text vectors (about 3 MB). "
      f"Checkpoint training for this run took 0 s. Earlier matched three-seed training plus development scoring took "
      f"{june['fit_and_dev_scoring_seconds']['qwen']:.1f} s for Qwen and {june['fit_and_dev_scoring_seconds']['tfidf']:.1f} s "
      "for TF-IDF after feature preparation. Initial embedding computation, input hash checks, control creation and "
      "evaluation are outside the 433-user timer. Incremental encoder cost was unmeasured.", "small")
    p(link("Experiment code, dependencies and run commands",root+"/final_project/fkn_433/README.md")
      +" &nbsp;|&nbsp; "+link("Evaluator outputs",root+"/final_project/fkn_433/results.json")+
      " &nbsp;|&nbsp; "+link("Frozen CSV",root+"/final_project/fkn_433/predictions.csv")+
      "<br/>Experiment commit &nbsp;<font name='Courier'>"+commit+"</font>", "small")
    p("Team contributions and checks", "h")
    p("Anastasiia developed the candidate reranker, matched asset-encoder ablations, final evaluation and adapter "
      "experiment. In HW2 she studied PCA and UMAP on 1,024-dimensional Qwen investor vectors. In HW3 she "
      "hand-checked hits at ranks 1, 3 and 5 against six targets (nDCG 0.570966). The 433-user verification is automated. "
      +link("Matched ablation",root+"/final_project/fkn_ablation.py")+" and "
      +link("adapter results",root+"/final_project/fkn_lora_dev.json")+".", "small")
    p("Anna Shreyber contributed the questionnaire-date rule, investor compression and subgroup analyses, the "
      "cold-only ranker and an independent replay. In the June standalone historical test, UMAP-8 hurt heavy "
      "histories more than sparse histories. The legacy vectors could contain later questionnaire dates. The "
      "final ranker uses asset embeddings. On 62 June cold buyers, her cold-only model scored 0.1551 versus "
      "0.1483 for popularity, with a paired interval spanning zero. Anna reproduced the archived November CSV "
      "score and documented a different score from rebuilding it from raw inputs. Both checks concern the earlier roster. "
      +link("Anna’s code and evidence",root+"/cohorts/README.md")+".", "small")
    p("AI disclosure", "h")
    p("Claude and Codex assisted with code, verification and drafting. August refits, retrieval and the paired "
      "transfer analysis followed the first manuscript. "
      +link("Development artifacts",REPO+"/tree/"+dev_commit+"/final_project/fkn_433")+" and "
      +link("transfer analysis",STUDY.replace(".json", ".py"))+" document these additions.", "small")
    if selected_review:
        p(link("Earlier PaperReview.ai assessment", selected_review)+" of the "
          +link("reviewed version",REPO+"/blob/b06b3205960f360fef461892e1bd162dd5f4bca2/final_project/fkn_433/DimSum_FKN_final_433.pdf")
          +". We added the paired transfer test in Section 5.3 afterward.", "small")
    p("References", "h")
    for label,url in [
            ("[1] Sanz-Cruzado, Droukas &amp; McCreadie (2024). FAR-Trans: An Investment Dataset for Financial Asset Recommendation.","https://eprints.gla.ac.uk/328250/"),
            ("[2] Lyu et al. (2024). LLM-Rec: Personalized Recommendation via Prompting Large Language Models. Findings of NAACL.","https://aclanthology.org/2024.findings-naacl.39/"),
            ("[3] Jiang et al. (2024). Scaling Sentence Embeddings with Large Language Models. Findings of EMNLP.","https://aclanthology.org/2024.findings-emnlp.181/"),
            ("[4] Steck (2019). Embarrassingly Shallow Autoencoders for Sparse Data. WWW.","https://arxiv.org/abs/1905.03375"),
            ("[5] Harte et al. (2023). Leveraging Large Language Models for Sequential Recommendation. RecSys.","https://arxiv.org/abs/2309.09261"),
            ("[6] Zhang et al. (2025). CoLLM: Integrating Collaborative Embeddings into Large Language Models for Recommendation. IEEE TKDE.","https://arxiv.org/abs/2310.19488"),
            ("[7] Sentence Transformers. all-MiniLM-L6-v2 model card, pinned revision.","https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41"),
            ("[8] Liu et al. (2025). LLMEmb: Large Language Model Can Be a Good Embedding Generator for Sequential Recommendation. AAAI.","https://arxiv.org/abs/2409.19925"),
            ("[9] Dong et al. (2026). Diagnosing and Mitigating Retrieval Bottlenecks in LLM-Based Cold-Start Recommendation. Preprint.","https://arxiv.org/abs/2606.29947")]:
        p(link(label,url),"reference")

    def footer(c, doc):
        c.setStrokeColor(colors.HexColor("#B4C7C6"))
        c.line(22*mm, 15*mm, 188*mm, 15*mm)
        c.setFont("Helvetica",8); c.setFillColor(teal)
        c.drawString(22*mm,10*mm,"DimSum     /     Financial asset recommendation on FAR-Trans")
        c.drawRightString(188*mm,10*mm,str(doc.page))

    doc = SimpleDocTemplate(str(out),pagesize=A4,leftMargin=20*mm,rightMargin=20*mm,
        topMargin=16*mm,bottomMargin=20*mm, title=TITLE,author="Team DimSum")
    doc.build(story,onFirstPage=lambda c,d: None,onLaterPages=footer,
              canvasmaker=lambda *a, **k: canvas.Canvas(*a, **dict(k, invariant=1)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-commit",required=True)
    parser.add_argument("--development-commit",required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--review-source",type=Path,help="Private .txt URL or linked PDF for the review of the revised paper")
    args = parser.parse_args()
    build(args.experiment_commit, args.development_commit, args.out, args.review_source)
