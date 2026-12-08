"""Render the short paper from the frozen development and official result files."""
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
p("Anastasia Shavrina and Anna Shreyber &nbsp; | &nbsp; Team DimSum, HSE FKN","by")
h("Abstract")
p(f"We study a practical choice in financial recommendation. Once an investor's transactions have identified plausible assets, does a frozen language encoder improve their order over a lexical encoding of the same descriptions? We compare Qwen and character TF-IDF on identical historical candidates. Matched refits gave a Qwen-minus-TF-IDF development difference of {ab['delta']:+.6f}, with uncertainty spanning zero. The full pipeline scored <b>{metrics['ndcg_at_10']:.6f}</b> across 500 official investors and {metrics['ndcg_at_10_nonempty']:.6f} among the 71 future buyers. Latest buy scored 0.064225 across all users.")
h("Research question and closest work")
p("FAR-Trans records transactions, prices, asset descriptions and investor profiles [1]. LLM-Rec improved text-based recommendation by prompting an LLM to enrich item descriptions [2]. The course Encoder combines lexical representations of original and paraphrased descriptions. We encode the original description with a frozen decoder and its last prompt token [3]. HW3 tested this asset representation on a 30-day purchase target. Here we evaluate it over 60 days with a fixed shortlist.")
h("Qwen and UMAP for investor histories")
p(f"In <link href='https://github.com/shavrinaanastasia/DimSum/blob/{commit}/hw2/Shavrina_hw2_report.pdf' color='{teal}'>HW2 (Table 2)</link>, Anastasia encoded each investor's profile and purchase history as a 1,024-dimensional Qwen vector. She tested UMAP at 128, 32, 8 and 2 dimensions, with PCA as a comparison. Purchases by the 50 nearest investors supplied a feature for the LightGBM reranker. Over 30 days from 1 June 2021, UMAP-32 scored 0.0543 across 10,404 warm investors and 0.4798 among the 1,178 buyers. The same reranker without the investor-vector feature scored 0.0541 and 0.4782. These scores describe the earlier investor-data rules discussed on page 3. HW3 carried UMAP-32 forward as an investor feature. The official model uses Qwen vectors of asset descriptions at their original dimension.")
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
p("Anna's separate investor-neighbour study used legacy embeddings. Their exporter retained reconstructed buys and could include questionnaire dates after the snapshot. The observed June sparse-minus-heavy compression effects (PCA-2: -0.0141; UMAP-8: +0.0125) describe that historical input policy. In the official system, Qwen encodes only asset text. Anna also evaluated a cold-start route on a broader June cohort. All official users have purchase history. The primary metric measures purchase relevance, with no evidence about investment returns or suitability.")
h("What should an investment firm pilot?")
p(f"After freezing the official model, we scored the same June shortlists for the 9,965-investor development cohort. All-user nDCG@10 was {signals['uknn']['all']:.4f} for user neighbours, {signals['mf']['all']:.4f} for implicit matrix factorization, {signals['pagerank']['all']:.4f} for personalized PageRank on co-purchases and {signals['association']['all']:.4f} for co-purchase rules. The full reranker scored {signals['incumbent']['all']:.4f}. These exploratory rows compare complete scoring rules. The matched refits on page 2 isolate the text representation.")
p("Harte et al. improved nDCG on two other datasets by initializing a sequential recommender with LLM item embeddings [5]. We would retain the submitted LightGBM model with frozen Qwen asset features for the main list. On an opt-in discovery screen, we would randomize investors to frozen Qwen, the 24-step LoRA adapter or character TF-IDF. Each would order the same unseen assets. Opt-in identifies interest before ranking. Our historical discovery metric identified buyers from later purchases. The cached main list took 27.6 seconds for 500 users on our CPU, with zero per-user LLM calls. The pilot would measure incremental serving and asset-cache refresh costs.")
s.append(PageBreak())
h("Reproduction and contributions")
p(f"The <link href='https://github.com/shavrinaanastasia/DimSum/tree/32f35deed470c096d97fddb0d1ef212f6ed3c91e/final_project/fkn' color='{teal}'>frozen experiment</link> is at <font name='Courier' size='8'>32f35deed470c096d97fddb0d1ef212f6ed3c91e</font>. The <link href='https://github.com/shavrinaanastasia/DimSum/tree/8b960f4f170159dda4223ed95af7f8842e62322b/final_project/fkn' color='{teal}'>audited replay</link> reproduced its CSV. The <link href='https://github.com/shavrinaanastasia/DimSum/blob/{commit}/final_project/fkn_compare_signals.py' color='{teal}'>June comparison code</link> and <link href='https://github.com/shavrinaanastasia/DimSum/blob/{commit}/final_project/fkn/june_signals.json' color='{teal}'>all nine scores</link> are at <font name='Courier' size='8'>{commit}</font>. The README gives commands and dependencies. The official evaluator accepted 5,000 rows, with {runtime['invalid']} invalid outputs and {runtime['fallbacks']} fallbacks.")
p(f"The three-seed Qwen refit and development scoring took {ab['fit_and_dev_scoring_seconds']['qwen']:.1f} s after feature preparation. The local official generation run took {runtime['generation_seconds_including_loading']:.1f} s including input loading, feature construction, ranking and CSV validation. It reused fitted trees and independently cached asset text vectors. The README records preprocessing and cache policy. Common-condition leaderboard timing is determined by the course.")
p("A clean Windows replay from raw inputs and the published checkpoints reproduced the frozen CSV byte for byte. Anna's macOS replay differed and scored 0.074255. Her matched June refit used 1,643,300 rows versus our 1,622,685 and gave Qwen minus TF-IDF +0.000118 (95% interval -0.000359 to +0.000616). Both matched intervals include zero. The source of the cross-environment differences is unresolved. Anna independently scored the frozen CSV and recovered the official table value.")
p("Anastasia Shavrina developed and integrated the final ranker, evaluated the frozen asset encoder against its text control, and ran the LoRA experiment. See hw3/ and final_project/. Anna Shreyber contributed the questionnaire-date rule, investor-compression and cohort analyses, cold-start model, and independent replay. Her code, notebook and per-user results are in cohorts/ at commit 4665c17.")
p("AI assistance was used for implementation, experimental runs, checks and drafting. Repository artifacts and evaluator output provide the evidence for the numerical claims.","tiny")
h("References")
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





