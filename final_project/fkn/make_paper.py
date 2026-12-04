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

p("<b>Can asset descriptions improve a purchase-history reranker?</b>","title")
p("Anastasia Shavrina and Anna Shreyber &nbsp; | &nbsp; Team DimSum, HSE FKN","by")
h("Abstract")
p(f"We study a practical choice in financial recommendation. Once an investor's transactions have identified plausible assets, does a frozen language encoder improve their order over a lexical encoding of the same descriptions? We compare Qwen and character TF-IDF on identical historical candidates. Matched refits gave a Qwen-minus-TF-IDF development difference of {ab['delta']:+.6f}, with uncertainty spanning zero. The full pipeline scored <b>{metrics['ndcg_at_10']:.6f}</b> across 500 official investors and {metrics['ndcg_at_10_nonempty']:.6f} among the 71 future buyers. Latest buy scored 0.064225 across all users.")
h("Research question and closest work")
p("FAR-Trans contains timestamped transactions, prices, asset descriptions and investor records from a financial institution [1]. LLM-Rec studies prompted augmentation of item descriptions [2]. The course adaptation combines lexical representations of original and paraphrased descriptions. We instead use a frozen decoder to encode each observed description directly, following the end-of-prompt representation idea [3]. Our comparison asks whether this representation adds ranking value after behavioural retrieval and alongside transaction features.")
h("From history to ten assets")
p("At each cutoff we remove exact duplicate transactions and reconstructed initial positions. We intersect assets with pre-cutoff metadata and a positive pre-cutoff closing price. The candidate set combines past purchases with the top 50 each from purchase-vector user neighbours, item neighbours, EASE [4], implicit ALS and 90-day popularity. We keep one row per investor and candidate. Recent repeats therefore remain eligible, alongside discoveries selected by collaborative signals.")
p("The ranker receives purchase frequency, time since last trade, decayed counts, sales, repeat intervals, historical popularity, prices and collaborative scores. Valid questionnaire rows must predate the cutoff in both timestamp and questionnaire date. For each asset we encode its name, category, subcategory, sector and industry with Qwen3.5-0.8B, using the last token of a one-word summary prompt. Three features measure similarity to the investor's decayed purchase profile, similarity to the closest other past asset, and profile-similarity rank. Encoder inference is cached by exact text.")
s.append(PageBreak())
h("Historical comparison under the final horizon")
p("At 1 June 2021 we evaluated 60 days of eligible purchases, ending before 31 July. We excluded the official IDs from this development roster. Empty purchase sets score zero. The existing LambdaRank model used twelve 30-day training windows, 357 trees and three seeds, grouping rows by investor across windows. Its challenger used eight complete 60-day training windows, 250 trees and one seed. All training labels predate the development cutoff.")
p("With fixed candidate membership and initial order, we substituted character 3-5-gram TF-IDF for Qwen on the same text fields. We retrained with the same behavioural features, boosting budget and seed. We compared LambdaRank, a binary purchase classifier weighted by inverse ideal discounted gain for each investor-window, and equal reciprocal-rank fusion. For the 60-day challenger the Qwen condition selected equal rank fusion on development nDCG. For the 30-day model we refit the original three-seed architecture with each representation.")
rows=[["Development condition","All users","Future buyers"],["30-day refit, Qwen",f"{ab['all']['qwen']:.6f}",f"{ab['nonempty']['qwen']:.6f}"],["30-day refit, TF-IDF",f"{ab['all']['tfidf']:.6f}",f"{ab['nonempty']['tfidf']:.6f}"],["60-day training, Qwen",f"{q:.6f}",f"{dev['selected_nonempty']:.6f}"],["60-day training, TF-IDF",f"{t:.6f}",f"{dev['tfidf_nonempty']:.6f}"]]
table(rows,[85,36,39])
p(f"All rows use the same {dev['users']:,} warm investors and {dev['active']:,} future buyers. The saved Qwen checkpoint scored {dev['baseline_30day']:.6f}. In matched refits of its training recipe, the paired user-bootstrap 95% interval for Qwen minus TF-IDF was [{ab['ci'][0]:+.6f}, {ab['ci'][1]:+.6f}]. Under 60-day training it was [{dev['paired_ci'][0]:+.6f}, {dev['paired_ci'][1]:+.6f}]. Equal fusion of the two horizons scored {dev['model_blend']['0.5']:.6f}. Development selected {branch} for the official run.")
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
p(f"The June development rankings recovered 2,186 of 2,605 repeat purchases (83.9%) and 279 of 1,521 first-time purchases (18.3%). Mean nDCG was 0.7605 for the 853 repeat-only buyers and 0.1502 for the 443 all-new buyers. One investor with {f['prior']} prior assets bought {f['target']} for the first time. The pipeline retrieved it but ranked it {f['rank']} of {f['candidates']}, yielding zero at ten. For this case, adding more candidates alone would leave the main ordering error unresolved.")
p("The final cohort has only 71 future buyers. Changing a single buyer's score by one point moves the primary mean by 0.002. The official cutoff overlaps a 30-day September window explored on a larger cohort before the roster was released. We report this historical familiarity explicitly. After release we used June labels for model selection, then scored one frozen file. The experiment measures purchase relevance. It supplies no estimate of returns or suitability. Cold-start performance lies outside this final cohort.")
h("Follow-up experiments on development data")
p("Anastasia trained a rank-8 LoRA adapter on first-time purchases, updating the last text layer of Qwen while keeping the fitted ranker and candidate lists fixed. With 24 training steps, the all-user nDCG change was +0.000295 in June (60 days) and -0.000016 in August (31 days). Both paired 95% intervals included zero. Among investors buying a new asset, ranking unseen candidates by encoder similarity alone improved from 0.1497 to 0.1819 in June and from 0.1040 to 0.1257 in August. The official CSV uses the frozen encoder.")
p("Anna tested compression of investor embeddings in a separate user-neighbour recommender. In June, compressing to two PCA dimensions reduced nDCG more for sparse histories (1-4 prior assets) than heavy histories (10+). The sparse-minus-heavy difference in the compression effect was -0.0141, with a paired-bootstrap 95% interval of [-0.0215, -0.0069]. UMAP-8 showed the opposite pattern (+0.0125). Both directions recurred in March. Her cold-start route raised June all-user nDCG from 0.03952 to 0.03981 on a broader cohort of 23,124 investors. The official cohort contains only warm investors.")
s.append(PageBreak())
h("Reproduction and contributions")
p(f"Repository: <link href='https://github.com/shavrinaanastasia/DimSum' color='{teal}'>github.com/shavrinaanastasia/DimSum</link>. Experiment commit <font name='Courier' size='8'>{commit}</font>. See <font name='Courier'>final_project/fkn/README.md</font> for the release checksums, dependencies, commands, model revision and cache policy. The official evaluator accepted exactly 5,000 rows. Invalid outputs: {runtime['invalid']}. Popularity fallbacks: {runtime['fallbacks']}.")
p(f"The three-seed Qwen refit and development scoring took {ab['fit_and_dev_scoring_seconds']['qwen']:.1f} s after feature preparation. The local official generation run took {runtime['generation_seconds_including_loading']:.1f} s including input loading, feature construction, ranking and CSV validation. It reused fitted trees and independently cached asset text vectors. The README records preprocessing and cache policy. Common-condition leaderboard timing is determined by the course.")
p("Anna's independent replay generated a different CSV and scored 0.074255. Its cause remains unresolved. Her separate analysis of the frozen team CSV reproduced our reported score and the paired gain against Latest buy. The prediction checksum in evaluated.json identifies the file used for the benchmark table.")
p("Anastasia Shavrina developed and integrated the final ranker, evaluated the frozen asset encoder against its text control, and ran the LoRA experiment. See hw3/ and final_project/. Anna Shreyber contributed the questionnaire-date rule, investor-compression and cohort analyses, cold-start model, and independent replay. Her code, notebook and per-user results are in cohorts/ at commit 4665c17.")
p("AI assistance was used for implementation, experimental runs, checks and drafting. Repository artifacts and evaluator output provide the evidence for the numerical claims.","tiny")
h("References")
for item in ["[1] J. Sanz-Cruzado, N. Droukas and R. McCreadie. FAR-Trans: An Investment Dataset for Financial Asset Recommendation. Fin-RecSys, 2024. arXiv:2407.08692.",
             "[2] H. Lyu et al. LLM-Rec: Personalized Recommendation via Prompting Large Language Models. Findings of NAACL, 2024. arXiv:2307.15780.",
             "[3] T. Jiang et al. Scaling Sentence Embeddings with Large Language Models. 2023. arXiv:2307.16645.",
             "[4] H. Steck. Embarrassingly Shallow Autoencoders for Sparse Data. WWW, 2019. Course baselines and evaluation follow the 2026 FKN final release."]:
    p(item,"tiny")
def page(canvas,doc):
    canvas.setStrokeColor(colors.HexColor("#B9C9C6"))
    canvas.line(22*mm,16*mm,188*mm,16*mm)
    canvas.setFillColor(colors.HexColor(teal));canvas.setFont("Helvetica",8)
    canvas.drawString(22*mm,11*mm,"DimSum  /  FAR-Trans  /  FKN 2026")
    canvas.drawRightString(188*mm,11*mm,str(doc.page))
doc=SimpleDocTemplate(str(D/"DimSum_FKN_paper.pdf"),pagesize=A4,leftMargin=22*mm,rightMargin=22*mm,
    topMargin=18*mm,bottomMargin=21*mm,title="Can asset descriptions improve a purchase-history reranker?",author="Team DimSum")
doc.build(s,onFirstPage=page,onLaterPages=page)





