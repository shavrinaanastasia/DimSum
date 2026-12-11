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
ORIGINAL = REPO + "/blob/fa27f789a5fa579d3167ce1337a94f711a48f4b5/final_project/fkn/DimSum_FKN_paper.pdf"
REVISED = REPO + "/blob/b06b3205960f360fef461892e1bd162dd5f4bca2/final_project/fkn_433/DimSum_FKN_final_433.pdf"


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
        raise ValueError("Expected one distinct Stanford workshop review link in the source PDF")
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

    p("Does frozen Qwen improve on character TF-IDF for reranking a purchase-history shortlist?", "title")
    p("Anastasiia Shavrina and Anna Shreyber &nbsp;|&nbsp; Team DimSum, HSE FKN", "small")
    if selected_review:
        p(link("Stanford AI review of the revised paper", selected_review) +
          " &nbsp;|&nbsp; Other - Recommender Systems Workshop", "small")
    p("Abstract", "h")
    p(f"On the official 433-investor FAR-Trans benchmark, DimSum scored {methods['DimSum']:.6f} nDCG@10, "
      f"versus {methods['latest_buy']:.6f} for Latest Buy and {methods['llmrec_encoder']:.6f} for the supplied Encoder. "
      "A development comparison isolates the contribution of the frozen Qwen asset representation. Swapping three "
      "Qwen features for lexical features on identical candidate rows gave a Qwen-minus-lexical difference of "
      "-0.000114 in June. The same fits gave -0.000052 in August. Both paired intervals include zero. "
      "The full system improved on Latest Buy, while these two windows gave no reliable evidence to justify "
      "replacing character TF-IDF with frozen Qwen in the reranker.")
    p("The matched experiment on 9,965 June investors", "h")
    p("On identical candidate rows, last-token Qwen scored <b>0.091469</b> and character TF-IDF scored "
      "<b>0.091583</b> all-user nDCG@10. Only three text features changed. Both fits used twelve 30-day training "
      "windows, grouped rows by investor across months, and trained 357 trees per seed (0, 1 and 2). The paired "
      "95% interval for Qwen minus TF-IDF was [-0.000594, +0.000349]. Investors without an eligible purchase "
      "contributed zero. "+link("The first manuscript reviewed by Stanford",ORIGINAL)+" reported this comparison on page 2 "
      "and the 24-step adapter results in June and August. Pages 2-4 here identify the later experiments. "
      +link("Responses to the first review",REPO+"/blob/"+dev_commit+"/final_project/fkn_433/STANFORD_RESPONSE.md")+".", "small")
    p("Official final evaluation", "h")
    p("The v2 release fixes 433 investors who bought an eligible asset in June-August 2021 and at least three "
      "distinct eligible assets during 1 September-30 October 2021. All 433 have future targets, so the primary "
      "all-user and secondary buyer-only means coincide. Repeats count. Binary nDCG@10 divides the discounted "
      "gain of the top ten by ideal gain. June development fixed the checkpoints before we scored this roster. "
      "Page 3 describes earlier exposure to this historical period.")
    labels = [("Popularity","popularity"),("CBF","cbf"),("Latest Buy","latest_buy"),
        ("Latest Buy or Sell","latest_buy_or_sell"),("Supplied original-text TF-IDF","original_text_cbf"),
        ("Supplied Qwen3-1.7B Encoder","llmrec_encoder"),("DimSum candidate union, unchanged order","candidate_order"),
        ("DimSum, frozen three-seed reranker","DimSum")]
    table(["Method","nDCG@10, all 433"], [[name,f"{methods[k]:.6f}"] for name,k in labels], [114,46])
    d = paired["latest_buy"]
    p(f"DimSum beat Latest Buy by {d['difference']:+.6f} (paired 95% user-bootstrap interval "
      f"[{d['ci'][0]:+.6f}, {d['ci'][1]:+.6f}], 10,000 resamples). It improved {d['better']} users, lost on "
      f"{d['worse']} and tied on {d['tied']}. Its advantage over the supplied Encoder was "
      f"{paired['llmrec_encoder']['difference']:+.6f}. FKN standings depend on other teams’ unrounded scores.")
    p("The first six rows are the bundled references, independently rescored. The supplied Encoder concatenates "
      "original and Qwen-paraphrased metadata using TF-IDF. The original-text row measures performance without the rewrite. "
      "The final two rows use the exact same candidate frame. The union enters in ascending asset-index order. "
      "Its first ten have no learned relevance ordering. That control measures the whole reranker’s effect.", "small")
    story.append(PageBreak())
    p("What the encoder comparison tests", "title")
    p("LLM-Rec [2] enriches item text. Harte et al. [5] initialised BERT4Rec with language-model embeddings. "
      "CoLLM [6] and LLMEmb [8] incorporate collaborative signals into language models or item vectors. "
      "Here the FAR-Trans [1] ranker already has purchase-history features.", "small")
    p("From historical data to a ranking", "h")
    p("We exclude duplicate transactions and reconstructed positions (negative IDs). Profiles meet timestamp and "
      "questionnaire-date rules. The 785 eligible assets have metadata and a positive pre-cutoff price. Shortlists "
      "combine prior buys with the top 50 each from user and item neighbours, EASE [4], implicit ALS and 90-day popularity.", "small")
    p("We use Qwen/Qwen3.5-0.8B and its AutoTokenizer at revision "
      "2fc06364715b967f1860aea9cf38778875588b17. The three-line PromptEOL [3] template inserts the asset name, "
      "category, subcategory and any available sector and industry at {t}.", "small")
    p('<font name="Courier">This financial asset:<br/>"{t}"<br/>means in one word:"</font>', "small")
    p("We left-pad and truncate to 128 tokens. The FP32 encoder uses the last non-padding token’s final hidden "
      "state. The mean-pooling control averages the same layer over all non-padding tokens, including the prompt. "
      "LightGBM receives cosine to the purchase profile (365-day half-life), its rank among eligible assets and "
      "maximum cosine to a different past asset (zero if none), alongside transaction and collaborative features.", "small")
    p("Matched ablation on development data", "h")
    p("Both rankers share ordered candidates, investor groups, twelve 30-day windows, 357 trees per fit and seeds "
      "0, 1 and 2. Only three text features change. TF-IDF fits each cutoff’s eligible descriptions (13,628 June "
      "dimensions) with lowercase word-boundary character 3-5-grams, sublinear term frequency, smoothed IDF and "
      "minimum document frequency one. Both methods use L2-normalised dot products. The June fits score August, "
      "previously used for adapter evaluation.", "small")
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
    p("Qwen minus character TF-IDF in nDCG@10. Investors without targets score zero. Buyer-only means retain "
      "every eligible buyer, including those with no hits.", "small")
    table(["Window", "Investors / buyers", "All-user diff.", "Buyer diff.", "80% MDE"],
          contrast_rows, [32,40,31,29,28])
    p(f"The paired 95% all-user intervals were [{june_refit['ci'][0]:+.6f}, {june_refit['ci'][1]:+.6f}] in June and "
      f"[{aug_refit['ci'][0]:+.6f}, {aug_refit['ci'][1]:+.6f}] in August (3,000 investor resamples). "
      "At 80% power and nominal two-sided 5% alpha, the approximate minimum detectable effect (MDE) equals "
      "2.80 times the paired all-user standard error, conditional on the fitted ensembles.", "small")
    p("Stronger text controls inside the same reranker", "h")
    p("After the first review, five representations filled the same three feature positions. MiniLM uses the same asset "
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
    story.append(PageBreak())
    p("Failures, alternative methods and deployment", "title")
    p("In June, 2,186 of 2,605 repeat targets reached the top ten, versus 279 of 1,521 first-time targets. "
      "Of the 1,242 missed first-time targets, 942 were present in the shortlist and 300 were absent. One "
      "investor with six prior assets bought GRS088003017 twice, their sole distinct target. It ranked 41st "
      "of 74 candidates and earned zero nDCG@10. Dong et al. [9] found that low retrieval coverage could limit "
      "cold-start recommendation. For these warm investors, 76% of missed first-time targets had already reached the shortlist.")
    p("Where else might an LLM help?", "h")
    p("In June, the saved ensemble (0.091345) outscored a 60-day challenger (0.090144) and their rank fusion "
      "(0.090269). Horizon, grouping and tree budget changed together. The matched refits on page 2 isolate the "
      "text representation.", "small")
    p("On identical June shortlists, all-user nDCG was 0.0804 for user neighbours, 0.0785 for implicit ALS, "
      "0.0752 for personalised PageRank, 0.0544 for co-purchase rules and 0.0913 for the complete ranker. "
      "We scored 1,697 buyers and counted the other 8,268 investors as zeros.")
    p("After the first review, we added ten unseen assets outside each existing shortlist. The table counts "
      "additional first-time targets reached. An increase in coverage still requires an end-to-end ordering test.")
    ret = load(OLD / "post_review/retrieval_check.json")["windows"]
    table(["Window","Base hits / targets","Popularity","Word TF-IDF","Char TF-IDF","Qwen"],
        [[name, f"{w['base_hits']:,} / {w['new_targets']:,}", *[f"+{w['incremental_hits'][key]}"
          for key in ("popularity","word_tfidf","character_tfidf","qwen")]] for name,w in zip(["March","June"],ret)],
        [25,38,23,27,27,20])
    p("Popularity recovered the most additional first-time targets in both windows. The Qwen-minus-character-TF-IDF "
      "recall difference was -0.51 percentage points in March (95% interval [-0.98, -0.04]) and +0.07 in June "
      "([-0.50, +0.67]), with investors resampled in pairs.", "small")
    p("A rank-8 LoRA update to the last Qwen MLP used pre-June purchase targets. After 24 steps, encoder-only "
      "ordering of unseen candidates improved from 0.1497 to 0.1819 for 844 June investors who bought at least "
      "one asset new to them. For 452 such investors in August, it rose from 0.1040 to 0.1257. "
      "Full-ranker changes were +0.000295 and -0.000016, both with intervals spanning zero. "
      "The final configuration uses the frozen encoder.")
    p("Recommendation for the investment firm", "h")
    p("Use character TF-IDF as the reference for a new warm-user deployment. For warm investors who opt into "
      "discovery, test TF-IDF, frozen Qwen and the adapter on identical unseen candidates, and include 90-day "
      "popularity for extra retrieval slots. Measure end-to-end relevance, latency and cache refresh cost. "
      "The results measure purchase relevance. They do not measure profitability or suitability.")
    p("Limits on generalisation", "h")
    p("The instructor selected all 433 users using future purchase counts. A random warm-user roster can have many "
      "empty target sets. Its score is on a different scale. Only 20 investor IDs overlap the old 500-user feedback "
      "roster. Of the 433 final investors, 401 also appeared in June development with earlier outcomes. The earlier "
      "30-day course experiment in September included all 433, of whom 408 had an eligible target in that window. "
      "The inherited iALS grid evaluated outcomes through January 2022. The record does "
      "not identify which window determined the inherited parameters. The final rerun used the existing model, "
      "strictly pre-cutoff feature rows and zero new checkpoint fitting. To establish prospective validity, freeze "
      "both rankers and the investor roster before transactions accrue, then evaluate the next complete 60-day window.")
    story.append(PageBreak())
    p("Development tests prompted by the first review", "title")
    checks = load(HERE / "review_checks.json")
    adapters = load(HERE / "adapter_sensitivity.json")["windows"]
    p("Can another text method rank first-time purchases?", "h")
    p("For investors who later bought an asset new to them, we ranked previously unseen assets on the identical "
      "historical shortlist. The ideal nDCG denominator includes every first-time target, including retrieval misses. "
      "Later purchases define the diagnostic cohort and targets only. Each ranking uses cutoff-time inputs. "
      "MiniLM [7] uses attention-mask mean pooling and normalised profile cosine. BM25 uses word unigrams, "
      "k1=1.2 and b=0.75, with historical query terms weighted by decayed purchases.")
    names = ["qwen", "character_tfidf", "minilm", "bm25", "popularity"]
    table(["Dev buyers","Qwen","Char. TF-IDF","MiniLM","BM25","Pop. 90d"],
          [[label, *[f"{checks['development_windows'][cut]['encoder_only_new_ndcg'][n]:.4f}" for n in names]]
           for cut,label in [("2021-03-01","March (1,291)"),("2021-06-01","June (844)")]], [38,22,32,24,21,23])
    p("In March, Qwen minus MiniLM was -0.0633 (adjusted interval -0.0810 to -0.0461), and Qwen minus BM25 "
      "was -0.0922 (-0.1127 to -0.0721). Both June intervals spanned zero. Intervals use a paired investor "
      "bootstrap and account for four contrasts. In the separate ten-slot retrieval test, MiniLM added 11 and 3 "
      "first-time targets in March and June. BM25 added 23 and 15, and popularity added 65 and 44. These standalone "
      "scores diagnose asset discovery. Page 2 shows what happened when each signal entered the trained reranker.")
    p("Does more adapter training change the recommendation?", "h")
    p("We trained on four pre-June snapshots, fixed seed 42, and varied either training duration or rank. "
      "The adapted layer was the final MLP in every run. The two left score columns show encoder-only nDCG for "
      "844 June and 452 August investors with a first-time purchase. The right columns show the complete reranker’s "
      "change versus frozen over all 9,965 June and 11,217 August investors, including zero scores for empty targets.")
    settings = [("rank8_steps0","Frozen"),("rank8_steps24","Rank 8 / 24 steps"),
                ("rank8_steps48","Rank 8 / 48 steps"),("rank16_steps24","Rank 16 / 24 steps")]
    table(["Adapter","June","August","June change","Aug. change"],
          [[label, *[f"{adapters[cut][key]['encoder_only_new_ndcg']:.4f}" for cut in adapters],
            *[f"{adapters[cut][key]['versus_frozen']['delta']:+.6f}" for cut in adapters]]
           for key,label in settings], [49,23,23,33,32])
    p("Longer training raised standalone June nDCG to 0.1912, while August fell to 0.1071 from 0.1257 at 24 steps. "
      "All six nominal 95% paired intervals for the complete reranker included zero. This single-seed check leaves "
      "other decoder layers and prospective performance open.", "small")
    p("Which warm investors might benefit?", "h")
    p("Anna’s independent June refit tested investors with 1, 2-4, 5-9 and 10+ previously bought assets. The "
      "2-4 group had the largest estimated gain (+0.000715). Of 3,433 investors, 34 improved and 25 declined. "
      "Its adjusted bootstrap interval was [+0.000010, +0.001532]. The adjusted sign-flip test gave p=0.0625. "
      "We checked this group in the primary refits. "
      + " ".join(f"{label} gave {windows[day]['history_2_to_4']['qwen_minus_char']:+.6f} "
                 f"(n={windows[day]['history_2_to_4']['users']:,}, paired 95% interval "
                 f"[{windows[day]['history_2_to_4']['paired_ci'][0]:+.6f}, "
                 f"{windows[day]['history_2_to_4']['paired_ci'][1]:+.6f}])."
                 for day,label in [("2021-06-01","June"),("2021-08-01","August")])
      +" June shares the discovery roster. Neither check establishes a benefit that would justify targeting this group.")
    p(link("Development code, model revision, per-method results and intervals",
           REPO+"/tree/"+dev_commit+"/final_project/fkn_433"),"small")
    story.append(PageBreak())
    p("Reproduction, contributions and review", "title")
    p(f"The final release is FAR_Trans_GSB_FKN_Final_433_v2.zip. Both the course evaluator and an independent "
      f"implementation scored {run['rows']:,} rows at {methods['DimSum']!r}. Each investor received ten distinct "
      f"eligible ISINs; the smallest candidate set contained {run['minimum_candidates']}. Invalid outputs and fallbacks "
      "were both zero. A second generation run reproduced the submission and control CSVs byte for byte.")
    p(f"The 433-user generation took {run['generation_seconds']:.2f} s on an AMD Ryzen 7 3750H CPU. This includes "
      "input loading, as-of filtering, snapshot EASE/iALS signals, feature construction, scoring, CSV generation "
      "and validation. It reuses three fitted tree ensembles and 702 cached asset-text vectors (about 3 MB). "
      f"Checkpoint training for this run took 0 s. Earlier matched three-seed training plus development scoring took "
      f"{june['fit_and_dev_scoring_seconds']['qwen']:.1f} s for Qwen and {june['fit_and_dev_scoring_seconds']['tfidf']:.1f} s "
      "for TF-IDF after feature preparation. Initial embedding computation, input hash checks, control creation and "
      "evaluation are outside the 433-user timer. Incremental encoder cost was unmeasured.")
    p(link("Experiment code, dependencies and run commands",root+"/final_project/fkn_433/README.md")
      +" &nbsp;|&nbsp; "+link("Evaluator outputs",root+"/final_project/fkn_433/results.json")+
      " &nbsp;|&nbsp; "+link("Frozen CSV",root+"/final_project/fkn_433/predictions.csv")+
      "<br/>Experiment commit &nbsp;<font name='Courier'>"+commit+"</font>", "small")
    p("Team contributions and checks", "h")
    p("Anastasiia developed the candidate reranker, matched asset-encoder ablations, final evaluation and adapter "
      "experiment. In HW2 she studied PCA and UMAP on 1,024-dimensional Qwen investor vectors. In HW3 she "
      "hand-checked hits at ranks 1, 3 and 5 against six targets (nDCG 0.570966). The 433-user verification is automated. "
      +link("Matched ablation",root+"/final_project/fkn_ablation.py")+" and "
      +link("adapter results",root+"/final_project/fkn_lora_dev.json")+".")
    p("Anna Shreyber contributed the questionnaire-date rule, investor compression and subgroup analyses, the "
      "cold-only ranker and an independent replay. In the June standalone historical test, UMAP-8 hurt heavy "
      "histories more than sparse histories. The legacy vectors could contain later questionnaire dates. The "
      "final ranker uses asset embeddings. On 62 June cold buyers, her cold-only model scored 0.1551 versus "
      "0.1483 for popularity, with a paired interval spanning zero. Anna reproduced the archived November CSV "
      "score and documented a different score from rebuilding it from raw inputs. Both checks concern the earlier roster. "
      +link("Anna’s code and evidence",root+"/cohorts/README.md")+".")
    p("Review and AI disclosure", "h")
    p("Claude and Codex assisted with implementation, verification and drafting. Codex ran the later development "
      "checks and a separate agent audited their design. After the first review, we added the August matched "
      "comparison, retrieval checks and 433-user evaluation. The Stanford AI reviewer recommended workshop "
      "acceptance for the "+link("revised manuscript", REVISED)+". This final version clarifies tokenization "
      "and multiple comparisons and reports buyer-only estimates and minimum detectable effects.", "small")
    if selected_review:
        p(link("Open the Stanford AI review of the revised paper", selected_review)+
          " &nbsp;|&nbsp; Target venue: Other - Recommender Systems Workshop", "small")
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
        c.drawString(22*mm,10*mm,"DimSum   /   FAR-Trans   /   Official FKN final, 433 investors")
        c.drawRightString(188*mm,10*mm,str(doc.page))

    doc = SimpleDocTemplate(str(out),pagesize=A4,leftMargin=20*mm,rightMargin=20*mm,
        topMargin=16*mm,bottomMargin=20*mm, title="Does frozen Qwen improve on character TF-IDF?",author="Team DimSum")
    doc.build(story,onFirstPage=footer,onLaterPages=footer,
              canvasmaker=lambda *a, **k: canvas.Canvas(*a, **dict(k, invariant=1)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-commit",required=True)
    parser.add_argument("--development-commit",required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--review-source",type=Path,help="Private .txt URL or linked PDF for the review of the revised paper")
    args = parser.parse_args()
    build(args.experiment_commit, args.development_commit, args.out, args.review_source)
