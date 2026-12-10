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


def load(path):
    return json.loads(path.read_bytes())


def link(label, url):
    return f'<link href="{escape(url)}" color="#125E66"><u>{label}</u></link>'


def review_url(source):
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
            ("body", "Helvetica", 10.1, 13.6, 0, 6), ("small", "Helvetica", 9.1, 12, 0, 5)]:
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
    if review_source:
        p(link("Stanford AI review",review_url(review_source)) +
          " &nbsp;|&nbsp; Other - Recommender Systems Workshop &nbsp;|&nbsp; Review of the earlier manuscript", "small")
    p("Abstract", "h")
    p(f"On the official 433-investor FAR-Trans benchmark, DimSum scored {methods['DimSum']:.6f} nDCG@10, "
      f"versus {methods['latest_buy']:.6f} for Latest Buy and {methods['llmrec_encoder']:.6f} for the supplied Encoder. "
      "A development comparison isolates the contribution of the frozen Qwen asset representation. Swapping three "
      "Qwen features for lexical features on identical candidate rows gave a Qwen-minus-lexical difference of "
      "-0.000114 in June. Its paired interval includes zero. We find a complete-system advantage and no "
      "demonstrated incremental benefit of frozen Qwen for this reranking task.")
    p("Stanford review clarification on the original experiment", "h")
    p("The Stanford review recognises the matched refits. Its Questions for Authors also asks for a fully "
      "matched reranking comparison across seeds. <b>The paper Stanford reviewed already reported that experiment.</b> "
      "On "+link("page 2 of the reviewed paper",ORIGINAL)+", the first two development rows use the same candidates, "
      "twelve 30-day training windows, investor grouping, 357 trees per fit and three seeds. Only the three text "
      "features change. Qwen scored 0.091469 and character TF-IDF 0.091583 across 9,965 investors. The paired "
      "95% interval for Qwen minus TF-IDF was [-0.000594, +0.000349]. We ask that this comparison receive "
      "credit as evidence present at review. The reviewed paper also contained the June and August rank-8/24-step "
      "adapter test. The August matched Qwen/TF-IDF comparison, retrieval checks and further tests on pages 2-4 "
      "followed the single official review.", "small")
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
      "original and Qwen-paraphrased metadata using TF-IDF; original-text TF-IDF is its no-rewrite control. "
      "The final two rows use the exact same candidate frame. The union enters in ascending asset-index order. "
      "Its first ten have no learned relevance ordering. That control measures the whole reranker’s effect.", "small")
    story.append(PageBreak())
    p("What the encoder comparison tests", "title")
    p("LLM-Rec [2] used generated text to enrich item descriptions. Harte et al. [5] improved BERT4Rec by "
      "initialising it with language-model item embeddings on two datasets. We ask whether frozen asset-text "
      "embeddings help once a purchase-history pipeline has already produced a shortlist. FAR-Trans [1] lets us "
      "hold the investor, available text and candidate rows fixed while replacing the representations. CoLLM [6] "
      "maps collaborative representations into an LLM; our frozen encoder sees only asset metadata.")
    p("From historical data to a ranking", "h")
    p("We remove exact transaction duplicates and reconstructed positions (negative IDs). Assets need metadata and "
      "a positive price before cutoff. Profiles satisfy both timestamp and questionnaire-date rules. The 785-asset "
      "universe is shared. Each investor’s candidates combine previous buys and the top 50 each from purchase-vector "
      "user and item neighbours, EASE [4], implicit ALS and 90-day popularity.")
    p("Qwen3.5-0.8B encodes asset name, category, subcategory, sector and industry using PromptEOL [3], the final "
      "token of a one-word prompt. The model revision is 2fc06364715b967f1860aea9cf38778875588b17. We use "
      "cosine similarity to the investor’s 365-day-half-life purchase profile, its rank across eligible assets, and "
      "maximum cosine to a different historical asset. LightGBM LambdaRank combines these with purchases, sales, "
      "recency, repeat intervals, prices, popularity and collaborative scores.")
    p("Matched ablation on development data", "h")
    p("Qwen and character-boundary 3-5-gram TF-IDF receive identical input strings. Both models use the same "
      "candidate order, behavioural features, labels, twelve historical 30-day windows, investor grouping, "
      "357 trees per fit and seeds 0, 1 and 2. Only three text features change. The lexical model uses sublinear "
      "term frequency, smoothed IDF and L2 normalisation. Lowercase character 3-5-grams are fitted on each "
      "cutoff’s eligible asset descriptions (minimum document frequency 1; June vocabulary 13,628). "
      "Both encoders use cosine: a dot product of L2-normalised vectors. The same June fits score August without retraining.")
    rows = []
    for date,label in [("2021-06-01","June, 60 days"),("2021-08-01","August, 31 days")]:
        r = temporal[date]
        rows.append([label,f"{r['users']:,} / {r['buyers']:,}",f"{r['all_qwen']:.6f}",
            f"{r['all_tfidf']:.6f}",f"{r['qwen_minus_tfidf']:+.6f}"])
    table(["Window","Users / buyers","Qwen","TF-IDF","Difference"], rows, [39,38,27,27,29])
    p("The paired 95% intervals were [-0.000594, +0.000349] in June and [-0.000386, +0.000302] in August "
      "(3,000 user resamples after combining the three seeds). They measure investor-sampling uncertainty at fixed fits. "
      "Both span zero. August had a shorter horizon and was previously used for adapter "
      "evaluation. No equivalence margin or prospective holdout was tested.")
    p("The separate June selection compared the saved historical ensemble (0.091345) with a 60-day challenger "
      "and their equal reciprocal-rank fusion (0.090269). The archived ensemble won. The matched Qwen refit "
      "above differs slightly from the archived checkpoint. We used the archived checkpoints for all 433 users. "
      "The June cohort excluded the old feedback roster; it was evaluated using historical June-July outcomes.")
    story.append(PageBreak())
    p("Failures, alternative methods and deployment", "title")
    p("In June, 2,186 of 2,605 repeat targets reached the top ten, versus 279 of 1,521 first-time targets. "
      "Of the 1,242 missed first-time targets, 942 were present in the shortlist and 300 were absent. One "
      "investor with six prior assets bought GRS088003017 twice, their sole distinct target. It ranked 41st "
      "of 74 candidates. Its presence rules out a retrieval miss. Its rank explains the zero nDCG@10.")
    p("Where else might an LLM help?", "h")
    p("On identical June shortlists, all-user nDCG was 0.0804 for user neighbours, 0.0785 for implicit ALS, "
      "0.0752 for personalised PageRank, 0.0544 for co-purchase rules and 0.0913 for the complete ranker. "
      "We scored 1,697 buyers and counted the other 8,268 as zeros. Two-tower retrieval would change candidate "
      "selection. The course news-RAG example varies the evidence available to a ranker.")
    p("Our post-review retrieval check added ten unseen assets outside each existing shortlist. The table counts "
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
      "ordering of unseen candidates improved for warm investors who bought at least one asset new to them: "
      "from 0.1497 to 0.1819 in June (844 investors) and from 0.1040 to 0.1257 in August (452 investors). "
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
      "HW3 September 30-day evaluation included all 433, of whom 408 had an eligible target in that window. "
      "The inherited iALS grid evaluated outcomes through January 2022. The record does "
      "not identify which window determined the inherited parameters. The final rerun used the existing model, "
      "strictly pre-cutoff feature rows and zero new checkpoint fitting. This result is retrospective.")
    story.append(PageBreak())
    p("Development tests prompted by the workshop review", "title")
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
      "first-time targets in March and June; BM25 added 23 and 15. Popularity added 65 and 44. MiniLM changes "
      "both model and pooling. Their separate effects and the impact of BM25 or MiniLM inside LambdaRank remain open.")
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
    p("Anna’s independent June matched refit gave Qwen-minus-character-TF-IDF changes of -0.000199, +0.000715, "
      "-0.000187 and -0.000192 for investors with 1, 2-4, 5-9 and 10+ previously bought assets. In the 2-4 group, "
      "only 59 of 3,433 scores changed (34 improved, 25 declined). Its four-group adjusted bootstrap interval was "
      "[+0.000010, +0.001532]; an adjusted paired sign-flip test gave p=0.0625. This exploratory result suggests "
      "a group to retest in a fresh period. The analysis uses Anna’s own fits on the same June roster.")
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
      "0.1483 for popularity; the paired interval included zero. Anna reproduced the archived November CSV "
      "score; her raw-input replay differed. Both concern the earlier roster. "+link("Anna’s code and evidence",root+"/cohorts/README.md")+".")
    p("Review and AI disclosure", "h")
    p("Claude and Codex assisted with implementation, execution, verification and drafting. The single Stanford "
      "workshop review covers the "+link("earlier manuscript",ORIGINAL)+
      ". The June multi-seed ablation and the rank-8/24-step adapter in June and August were present at review. "
      "The August matched Qwen/TF-IDF comparison, retrieval tests, 433-user evaluation and additional sensitivity "
      "analyses followed it.", "small")
    if review_source:
        p(link("Open the original Stanford review",review_url(review_source))+
          " &nbsp;|&nbsp; Target venue: Other - Recommender Systems Workshop", "small")
    p("References", "h")
    for label,url in [
            ("[1] Sanz-Cruzado, Droukas &amp; McCreadie (2024). FAR-Trans: An Investment Dataset for Financial Asset Recommendation.","https://eprints.gla.ac.uk/328250/"),
            ("[2] Lyu et al. (2024). LLM-Rec: Personalized Recommendation via Prompting Large Language Models. Findings of NAACL.","https://aclanthology.org/2024.findings-naacl.39/"),
            ("[3] Jiang et al. (2024). Scaling Sentence Embeddings with Large Language Models. Findings of EMNLP.","https://aclanthology.org/2024.findings-emnlp.181/"),
            ("[4] Steck (2019). Embarrassingly Shallow Autoencoders for Sparse Data. WWW.","https://arxiv.org/abs/1905.03375"),
            ("[5] Harte et al. (2023). Leveraging Large Language Models for Sequential Recommendation. RecSys.","https://arxiv.org/abs/2309.09261"),
            ("[6] Zhang et al. (2025). CoLLM: Integrating Collaborative Embeddings into Large Language Models for Recommendation. IEEE TKDE.","https://arxiv.org/abs/2310.19488"),
            ("[7] Sentence Transformers. all-MiniLM-L6-v2 model card, pinned revision.","https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41")]:
        p(link(label,url),"small")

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
    parser.add_argument("--review-source",type=Path,help="Review-linked PDF for the private course copy")
    args = parser.parse_args()
    build(args.experiment_commit, args.development_commit, args.out, args.review_source)
