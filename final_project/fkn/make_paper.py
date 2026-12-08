"""Render the short paper from the frozen development and official result files."""
import csv
import json
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak

D = Path(__file__).resolve().parent
read = lambda f: json.loads((D/f).read_text(encoding="utf-8-sig"))
cohort_dir = D.parents[1] / "cohorts/shreyber/outputs"


def cohort_csv(name):
    with (cohort_dir / name).open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


dev = read("development.json")
runtime = read("runtime.json")
metrics = read("evaluated.json")["metrics"]
refs = read("comparisons.json")
ab = read("matched_control.json")
diag = read("diagnostics.json")
signals = read("june_signals.json")["metrics"]
commit = sys.argv[1]
w = dev["binary_weight"]
old = dev["use_incumbent"]
branch = "the frozen three-seed June LambdaRank ensemble" if old else (
    "the weighted binary classifier" if w == 1 else "LambdaRank" if w == 0 else "equal reciprocal-rank fusion of LambdaRank and the weighted binary classifier")
if dev["horizon_weight"] == .5:
    branch = "equal reciprocal-rank fusion of the June ensemble and the 60-day model"
q = dev["means"][f"qwen_{w}"]
t = dev["means"][f"tfidf_{w}"]
s = []
ink="#182631"
teal="#175B59"
def style(name, size, leading, **kwargs):
    return ParagraphStyle(name,fontName="Helvetica",fontSize=size,leading=leading,textColor=colors.HexColor(ink),**kwargs)
styles={
    "title":style("title",23,26,spaceAfter=9),
    "section":style("section",15,19,spaceBefore=9,spaceAfter=4),
    "body":style("body",10.5,14.6,spaceAfter=7),
    "tiny":style("tiny",8.7,12,spaceAfter=4),
    "by":style("by",10,14,spaceAfter=8),
}
def p(text, sty="body"):
    s.append(Paragraph(text,styles[sty]))
def h(text):
    p("<b>"+text+"</b>","section")
def table(rows, widths):
    t=Table(rows,colWidths=[i*mm for i in widths],hAlign="LEFT")
    t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor(teal)),
        ("TEXTCOLOR",(0,0),(-1,0),colors.white),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
        ("FONTSIZE",(0,0),(-1,-1),9.6),("ALIGN",(1,0),(-1,-1),"RIGHT"),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F0F4F3")]),
        ("LEFTPADDING",(0,0),(-1,-1),8),("RIGHTPADDING",(0,0),(-1,-1),8),
        ("TOPPADDING",(0,0),(-1,-1),3),("BOTTOMPADDING",(0,0),(-1,-1),3)]))
    s.extend([t,Spacer(1,6)])

title = "Does frozen Qwen improve on character TF-IDF for reranking a purchase-history shortlist?"
p(f"<b>{title}</b>","title")
p("Anastasiia Shavrina and Anna Shreyber &nbsp; | &nbsp; Team DimSum, HSE FKN","by")
h("Abstract")
p(f"We study a practical choice in financial recommendation. Once an investor's transactions have identified plausible assets, does a frozen language encoder improve their order over a lexical encoding of the same descriptions? We compare Qwen and character TF-IDF on identical historical candidates. Matched refits gave a Qwen-minus-TF-IDF development difference of {ab['delta']:+.6f}, with uncertainty spanning zero. The full pipeline scored <b>{metrics['ndcg_at_10']:.6f}</b> across 500 official investors and {metrics['ndcg_at_10_nonempty']:.6f} among the 71 future buyers. Latest buy scored 0.064225 across all users.")
h("Research question and closest work")
p("FAR-Trans records transactions, prices, asset descriptions and investor profiles [1]. LLM-Rec improved text-based recommendation by prompting an LLM to enrich item descriptions [2]. The course Encoder combines lexical representations of original and paraphrased descriptions. We encode the original description with a frozen decoder and its last prompt token [3]. HW3 tested this asset representation on a 30-day purchase target. Here we evaluate it over 60 days with a fixed shortlist.")
h("Qwen and UMAP for investor histories")
p(f"In <link href='https://github.com/shavrinaanastasia/DimSum/blob/{commit}/hw2/Shavrina_hw2_report.pdf' color='{teal}'>HW2 (Table 2)</link>, Anastasia encoded each investor's profile and purchase history as a 1,024-dimensional Qwen vector. She tested UMAP at 128, 32, 8 and 2 dimensions, with PCA as a comparison. Purchases by the 50 nearest investors supplied a feature for the LightGBM reranker. Over 30 days from 1 June 2021, UMAP-32 scored 0.0543 across 10,404 warm investors and 0.4798 among the 1,178 buyers. The same reranker without the investor-vector feature scored 0.0541 and 0.4782. These scores describe the earlier investor-data rules discussed in the compression experiment. HW3 carried UMAP-32 forward as an investor feature. The official model uses Qwen vectors of asset descriptions at their original dimension.")
h("From history to ten assets")
p("At each cutoff we remove exact duplicate transactions and reconstructed initial positions. We intersect assets with pre-cutoff metadata and a positive pre-cutoff closing price. The candidate set combines past purchases with the top 50 each from purchase-vector user neighbours, item neighbours, EASE [4], implicit ALS and 90-day popularity. We keep one row per investor and candidate. Recent repeats therefore remain eligible, alongside discoveries selected by collaborative signals.")
p("The LightGBM LambdaRank model receives purchase frequency, time since last buy, decayed counts, sales, repeat intervals, historical popularity, prices and collaborative scores. Valid questionnaire rows must predate the cutoff in both timestamp and questionnaire date. For each asset we encode its name, category, subcategory, sector and industry with Qwen3.5-0.8B, using the last token of a one-word summary prompt. Three features measure similarity to the investor's decayed purchase profile, similarity to the closest other past asset, and profile-similarity rank. Encoder inference is cached by exact text.")
s.append(PageBreak())
h("Historical comparison under the final horizon")
p("At 1 June 2021 we evaluated 60 days of eligible purchases, ending before 31 July. We excluded the official IDs from this development roster. Empty purchase sets score zero. The existing LambdaRank model used twelve 30-day training windows, 357 trees and three seeds, grouping rows by investor across windows. Its challenger used eight complete 60-day training windows, 250 trees and one seed. All training labels predate the development cutoff.")
p("Both text encoders receive the same fields. We replace three Qwen features with their character 3-5-gram TF-IDF counterparts, holding candidates, initial order, behavioural features, seeds and tree budgets fixed within each pair. The challenger blends LambdaRank and binary classification (weighted by inverse ideal DCG per investor-window) using reciprocal ranks.")
rows=[["Development condition","All users","Future buyers"],["30-day refit, Qwen",f"{ab['all']['qwen']:.6f}",f"{ab['nonempty']['qwen']:.6f}"],["30-day refit, TF-IDF",f"{ab['all']['tfidf']:.6f}",f"{ab['nonempty']['tfidf']:.6f}"],["60-day training, Qwen",f"{q:.6f}",f"{dev['selected_nonempty']:.6f}"],["60-day training, TF-IDF",f"{t:.6f}",f"{dev['tfidf_nonempty']:.6f}"]]
table(rows,[85,36,39])
p(f"All rows use {dev['users']:,} warm investors, including {dev['active']:,} buyers. The paired user-bootstrap 95% intervals for Qwen minus TF-IDF were [{ab['ci'][0]:+.6f}, {ab['ci'][1]:+.6f}] for the incumbent refits and [{dev['paired_ci'][0]:+.6f}, {dev['paired_ci'][1]:+.6f}] for the challenger. The saved incumbent scored {dev['baseline_30day']:.6f}, versus {dev['model_blend']['0.5']:.6f} for equal fusion of both models. We selected {branch}.")
p(f"The first two rows answer the research question. The challenger rows share the Qwen-selected fusion weight. The TF-IDF challenger scored {dev['means']['tfidf_1.0']:.6f} with the binary classifier alone. Comparing the incumbent with the challenger changes the query grouping and fitting budget as well as the training horizon.","tiny")
h("Official FKN benchmark")
p("Inputs and training labels predate 1 September 2021. Evaluation runs from that date through 30 October inclusive. All 500 listed users are warm and repeat purchases count. The package fixes 785 eligible assets. Binary nDCG@10 discounts each hit at rank r by 1/log2(r+1) and divides by ideal gain. Of the 500 users, 429 contribute zero to every method.")
rows=[["Method","All 500","Future buyers (71)"]]
for key,name in [("popularity","Popularity"),("cbf","Content-based filtering"),("latest_buy","Latest buy"),("latest_buy_or_sell","Latest buy or sell"),("original_text_cbf","Supplied original-text TF-IDF"),("llmrec_encoder","Supplied LLM Encoder"),("llmrank","Supplied LLM Ranker"),("team","DimSum")]:
    item=metrics if key=="team" else refs[key]
    rows.append([name,f"{item['ndcg_at_10']:.6f}",f"{item['ndcg_at_10_nonempty']:.6f}"])
table(rows,[82,30,48])
p(f"DimSum's all-user differences were {metrics['ndcg_at_10']-refs['latest_buy']['ndcg_at_10']:+.6f} against Latest buy and {metrics['ndcg_at_10']-refs['llmrec_encoder']['ndcg_at_10']:+.6f} against the supplied Encoder. Against Latest buy, 27 users improved, 13 declined and 460 tied. A 10,000-resample paired user bootstrap gave a 95% difference interval of [+0.001462, +0.017776]. The benchmark uses the point estimate. These comparisons concern the complete pipeline.","tiny")
s.append(PageBreak())
h("Failure analysis and limitations")
f=diag['failure']
p(f"In June the top ten captured 2,186 of 2,605 repeat targets and 279 of 1,521 first-time targets. Of the latter, {diag['retrieved']['new']:,} reached the shortlist, leaving 300 retrieval misses and 942 retrieved targets below rank ten. Mean nDCG was 0.7605 for 853 repeat-only buyers and 0.1502 for 443 all-new buyers. One investor with {f['prior']} prior assets first bought {f['target']}. It ranked {f['rank']} of {f['candidates']}. They bought that same asset twice. It was their sole distinct target, so nDCG@10 was zero.")
p("Only 71 official investors bought an eligible asset. A one-point change for one buyer moves the primary mean by 0.002. Before the final roster was released, HW3 evaluated all 500 eventual official investors in a September 30-day window, including 49 buyers. The earlier iALS tuning grid also evaluated purchases through January 2022. The final model inherits its iALS settings. Which historical window determined those settings is undocumented. June had also been used during HW3 development. After release, final model selection used June outcomes. The official result measures a frozen file on a historically familiar period. An untouched future period would be needed to establish prospective generalisation.")
h("Follow-up experiments on development data")
p("Anastasia trained a rank-8 LoRA adapter on first-time purchases, updating the last text layer of Qwen while keeping the fitted ranker and candidate lists fixed. The last training label window ended on 31 May 2021 (exclusive). With 24 training steps, the all-user nDCG change was +0.000295 in June (60 days) and -0.000016 in August (31 days). Both paired 95% intervals included zero. Among investors buying a new asset, ranking unseen candidates by encoder similarity alone improved from 0.1497 to 0.1819 in June and from 0.1040 to 0.1257 in August. The official CSV uses the frozen encoder.")
p("The primary metric measures purchase relevance. Returns and suitability require separate evaluation.")
h("Official paired results by history")
paired = json.loads((cohort_dir / "paired_cohort_2021-09-01.json").read_text())
rows = [["Distinct prior assets","Users / buyers","FKN − Latest buy [paired 95% CI]"]]
for label, key in [("1-4", "sparse_1-4"), ("5-9", "medium_5-9"), ("10+", "heavy_10+")]:
    r = paired[key]
    rows.append([label, f"{r['users']} / {r['nonempty']}",
                 f"{r['mean_delta']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]"])
table(rows,[50,35,81])
p("Differences use all official users in each group. The nominal interval excludes zero for 5-9 assets only. The groups have different buyer rates and sample sizes.","tiny")
h("What should an investment firm pilot?")
p(f"After freezing the official model, we scored the same June shortlists for the 9,965-investor development cohort. All-user nDCG@10 was {signals['uknn']['all']:.4f} for user neighbours, {signals['mf']['all']:.4f} for implicit matrix factorization, {signals['pagerank']['all']:.4f} for personalized PageRank on co-purchases and {signals['association']['all']:.4f} for co-purchase rules. The full reranker scored {signals['incumbent']['all']:.4f}. These exploratory rows compare complete scoring rules. The matched refits on page 2 isolate the text representation.")
p("Harte et al. improved nDCG on two other datasets using LLM item embeddings [5]. We would keep the main ranker and test frozen Qwen, the 24-step adapter and TF-IDF on an opt-in discovery screen with identical unseen candidates. The experiment would measure relevance and incremental serving cost. The 500-user run took 27.58 s on CPU with 702 cached vectors (about 3 MB). Timing excludes initial embedding computation. The run made zero per-user LLM calls.")
s.append(PageBreak())
h("How does the final ranker perform across investor cohorts?")
p("The 60-day June development cohort contains 9,965 warm users scored with the three frozen checkpoints and 13,159 cold users evaluated under alternative routes. Within each training or scoring snapshot, profile rows must have both timestamps and questionnaire dates before the cutoff, with placeholder dates excluded. The official roster contains 500 warm users. All cold results below are development results.","tiny")
cohort = {(r["cohort"], r["method"]): r for r in cohort_csv("combined_cohort_table_60d_2021-06-01.csv")}


def cohort_scores(group, method):
    row = cohort[group, method]
    return f"{float(row['mean_all']):.5f} / {float(row['mean_nonempty']):.5f}"


rows = [["June cohort or route","Users/buyers","Model nDCG@10","Pop. nDCG@10"]]
for group, label in [
    ("all", "All, combined route"), ("warm", "Warm, frozen FKN"),
    ("sparse_1-4", "1-4 distinct prior assets"), ("medium_5-9", "5-9 distinct prior assets"),
    ("heavy_10+", "10+ distinct prior assets"), ("div_1", "1 sector"),
    ("div_2-3", "2-3 sectors"), ("div_4+", "4+ sectors"),
    ("div_no_sector", "No recorded sector"),
]:
    row = cohort[group, "combined"]
    rows.append([label, f"{int(row['users']):,} / {row['nonempty']}",
                 cohort_scores(group, "combined"), cohort_scores(group, "popularity")])
for method, label in [("nastya_warm_only", "Cold, masked FKN"),
                      ("nastya_unmasked", "Cold, unmasked FKN"),
                      ("cold_model", "Cold, cold-only LambdaRank")]:
    rows.append([label, "13,159 / 62", cohort_scores("cold", method), cohort_scores("cold", "popularity")])
table(rows,[63,30,37,36])
p("The table reports nDCG@10 across all users and among buyers, with empty truth scored as zero. Frozen FKN beats popularity across every warm group. Its all-user gain rises from +0.0233 for 1-4 distinct prior assets to +0.1432 for 10+, alongside a much higher buyer rate. Among buyers, FKN scores fall from 0.6250 to 0.4533 as history grows and from 0.6418 to 0.4551 across the 1-sector to 4+ sector groups. These groups overlap, so the results do not isolate an independent diversity effect.","tiny")
p("In Anna's matched June refit, Qwen minus TF-IDF was +0.00021 (sparse), −0.00019 (medium) and −0.00019 (heavy). The overall difference was +0.00012 with a paired 95% interval [−0.00036, +0.00062]. Anna’s refit used 1,643,300 historical candidate rows, versus 1,622,685 in the primary matched refit. Both all-user intervals include zero.","tiny")
h("Cold-start model across four historical windows")
p("Anna trained a 250-tree cold-only LambdaRank model on four earlier snapshots per test date using popularity, asset and as-of profile features. The combined route uses FKN for warm users and this model for cold users. In June, cold-only scores 0.1065 above masked FKN among buyers (paired 95% CI [0.0648, 0.1516]). Popularity uses fewer inputs, so its comparison measures the complete route.","tiny")
rows = [["60-day start","Buyers","Cold-only","Pop.","Difference [paired 95% CI]"]]
for r in cohort_csv("cold_model_by_window.csv"):
    rows.append([r["window"], r["nonempty"], r["cold_model"], r["popularity"],
                 f"{float(r['diff']):+.4f} [{float(r['ci_low']):+.4f}, {float(r['ci_high']):+.4f}]"])
table(rows,[33,18,23,20,72])
p(f"Evidence: <link href='https://github.com/shavrinaanastasia/DimSum/blob/{commit}/cohorts/shreyber_run_final.ipynb' color='{teal}'>executed notebook</link>, <link href='https://github.com/shavrinaanastasia/DimSum/blob/{commit}/cohorts/shreyber/outputs/combined_cohort_table_60d_2021-06-01.csv' color='{teal}'>cohort scores</link> and <link href='https://github.com/shavrinaanastasia/DimSum/blob/{commit}/cohorts/shreyber/outputs/cold_model_by_window.csv' color='{teal}'>cold windows</link>.","tiny")
p("Buyer-only nDCG@10. Pooled difference over 286 buyer-window observations is +0.0259 [−0.0011, +0.0530]. This interval is approximate because investors can recur in multiple windows. July has a positive nominal interval. The pooled interval includes zero.","tiny")
s.append(PageBreak())
h("Does compression affect sparse and heavy histories differently?")
p("Anna held the neighbour scoring rule fixed (cosine, 50 neighbours, similarity-weighted buys) and varied the dimension of 1,024-d Qwen3.5 investor vectors. This standalone kNN experiment uses the earlier investor snapshots, whose exporter retained reconstructed buys and could include questionnaire dates after the snapshot. Its estimates apply to that historical input policy. The final reranker uses Qwen vectors of asset text.","tiny")
compression = {(r["group"], r["variant"]): r for r in cohort_csv("compression_by_cohort_2021-06-01_2021-07-31.csv")}
interactions = {
    month: {r["variant"]: r for r in cohort_csv(f"compression_interaction_2021-{month}.csv")}
    for month in ("06-01_2021-07-31", "03-01_2021-04-30")
}
groups = ["all", "sparse_1-4", "medium_5-9", "heavy_10+"]
rows = [["June variant","All","Sparse","Medium","Heavy","Sparse − heavy [95% CI]"]]
rows.append(["Uncompressed", *[compression[g, "uncompressed"]["ndcg_all"] for g in groups], ""])
for variant, r in interactions["06-01_2021-07-31"].items():
    rows.append([variant.upper().replace("_", " "),
                 *[f"{float(compression[g, variant]['diff_vs_uncompressed']):+.5f}" for g in groups],
                 f"{float(r['sparse_minus_heavy']):+.4f} [{float(r['ci_low']):+.4f}, {float(r['ci_high']):+.4f}]"])
table(rows,[29,20,22,22,21,52])
p("The uncompressed row gives absolute all-user nDCG@10. Each compressed row gives its paired change. June covers 9,965 warm investors (7,735 sparse, 1,418 medium, 812 heavy). PCA-2 imposes its largest absolute loss on medium histories and hurts sparse more than heavy histories. UMAP-8 and UMAP-2 hurt heavy more than sparse histories. The table gives nominal bootstrap intervals. Compression effects by sector diversity or cold status were outside the scoring experiment.","tiny")
rows = [["March replication","Sparse change","Heavy change","Sparse − heavy [95% CI]"]]
for variant in ("pca_2", "umap_8", "umap_2"):
    r = interactions["03-01_2021-04-30"][variant]
    rows.append([variant.upper().replace("_", " "), r["sparse_minus_uncompressed"], r["heavy_minus_uncompressed"],
                 f"{float(r['sparse_minus_heavy']):+.4f} [{float(r['ci_low']):+.4f}, {float(r['ci_high']):+.4f}]"])
table(rows,[45,28,28,65])
p(f"<link href='https://github.com/shavrinaanastasia/DimSum/blob/{commit}/cohorts/shreyber/outputs/compression_by_cohort_2021-06-01_2021-07-31.csv' color='{teal}'>June compression scores</link> and <link href='https://github.com/shavrinaanastasia/DimSum/blob/{commit}/cohorts/shreyber/outputs/compression_interaction_2021-03-01_2021-04-30.csv' color='{teal}'>March interaction estimates</link>. In March (7,937 warm investors), the three focal interactions retain their directions. A claim about compression in the submitted model would require re-exporting investor vectors with cutoff-approved inputs and testing them in a matched full reranker.","tiny")
h("Reproduction and contributions")
p(f"The <link href='https://github.com/shavrinaanastasia/DimSum/tree/32f35deed470c096d97fddb0d1ef212f6ed3c91e/final_project/fkn' color='{teal}'>frozen experiment</link> is at <font name='Courier' size='8'>32f35deed470c096d97fddb0d1ef212f6ed3c91e</font>. The <link href='https://github.com/shavrinaanastasia/DimSum/tree/8b960f4f170159dda4223ed95af7f8842e62322b/final_project/fkn' color='{teal}'>audited replay</link> reproduced its CSV. The <link href='https://github.com/shavrinaanastasia/DimSum/blob/{commit}/final_project/fkn_compare_signals.py' color='{teal}'>June comparison code</link> and <link href='https://github.com/shavrinaanastasia/DimSum/blob/{commit}/final_project/fkn/june_signals.json' color='{teal}'>all nine scores</link> are at <font name='Courier' size='8'>{commit}</font>. The README gives commands and dependencies. The <link href='https://github.com/shavrinaanastasia/DimSum/blob/32f35deed470c096d97fddb0d1ef212f6ed3c91e/final_project/fkn/evaluated.json' color='{teal}'>official evaluator record and CSV checksum</link> cover 5,000 accepted rows, with {runtime['invalid']} invalid outputs and {runtime['fallbacks']} fallbacks.","tiny")
p(f"The three-seed Qwen refit and development scoring took {ab['fit_and_dev_scoring_seconds']['qwen']:.1f} s after feature preparation. The local official generation run took {runtime['generation_seconds_including_loading']:.1f} s including input loading, feature construction, ranking and CSV validation. It reused fitted trees and independently cached asset text vectors. The README records preprocessing and cache policy. Common-condition leaderboard timing is determined by the course.","tiny")
p("Anna independently recovered the official score from the frozen CSV. A separate raw-input replay generated a different file. The official benchmark table uses the evaluator output for the frozen CSV. Ordered candidate fingerprints locate a difference upstream of fitting. See the repository audit for the replay and diagnosis.","tiny")
p("Anastasiia Shavrina developed and integrated the final ranker, evaluated the frozen asset encoder against its text control, and ran the LoRA experiment. See hw3/ and final_project/. Anna Shreyber contributed the questionnaire-date rule, investor-compression and cohort analyses, cold-start model, and independent replay. Her code, notebook and per-user results are in cohorts/ at commit 4665c17.","tiny")
p("Run <font name='Courier'>python final_project/fkn_run.py predict</font> for replay and <font name='Courier'>python final_project/fkn_verify.py</font> to verify the official score.","tiny")
s.append(PageBreak())
h("References")
p("AI assistance was used for implementation, experimental runs, checks and drafting.","tiny")
for item,url in [("[1] J. Sanz-Cruzado, N. Droukas and R. McCreadie. FAR-Trans: An Investment Dataset for Financial Asset Recommendation. 2024.","https://eprints.gla.ac.uk/328250/"),
                 ("[2] H. Lyu et al. LLM-Rec: Personalized Recommendation via Prompting Large Language Models. Findings of NAACL, 2024.","https://aclanthology.org/2024.findings-naacl.39/"),
                 ("[3] T. Jiang et al. Scaling Sentence Embeddings with Large Language Models. Findings of EMNLP, 2024.","https://aclanthology.org/2024.findings-emnlp.181/"),
                 ("[4] H. Steck. Embarrassingly Shallow Autoencoders for Sparse Data. WWW, 2019.","https://arxiv.org/abs/1905.03375"),
                 ("[5] J. Harte et al. Leveraging Large Language Models for Sequential Recommendation. RecSys, 2023.","https://arxiv.org/abs/2309.09261")]:
    p(f"<link href='{url}' color='{teal}'>{item}</link>","tiny")
def page(canvas,doc):
    canvas.setStrokeColor(colors.HexColor("#B9C9C6"))
    canvas.line(22*mm,16*mm,188*mm,16*mm)
    canvas.setFillColor(colors.HexColor(teal));canvas.setFont("Helvetica",8)
    canvas.drawString(22*mm,11*mm,"DimSum  /  FAR-Trans  /  FKN 2026")
    canvas.drawRightString(188*mm,11*mm,str(doc.page))
doc=SimpleDocTemplate(str(D/"DimSum_FKN_paper.pdf"),pagesize=A4,leftMargin=22*mm,rightMargin=22*mm,
    topMargin=18*mm,bottomMargin=21*mm,title=title,author="Team DimSum")
doc.build(s,onFirstPage=page,onLaterPages=page)





