"""Render the paper from verified aggregate results. The review link belongs only in the private copy."""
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
from reportlab.pdfbase.pdfmetrics import stringWidth

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent
REPO='https://github.com/shavrinaanastasia/DimSum'
TITLE='How sensitive is a hybrid purchase-history ranker to the way it represents asset text?'
def load(name):
    return json.loads((HERE/name).read_bytes())
def interval(v,k=6):
    return f'[{v[0]:+.{k}f}, {v[1]:+.{k}f}]'
def link(label,url):
    return f'<link href="{escape(url)}" color="#125B63"><u>{label}</u></link>'

def build(commit,out,private=None):
    if not re.fullmatch('[a-f0-9]{40}',commit):
        raise ValueError('Specify the experiment commit')
    url=private.read_text(encoding='utf-8-sig').strip() if private else None
    if url and not re.fullmatch(r'https://paperreview\.ai/review\?token=[A-Za-z0-9_-]+',url):
        raise ValueError('Expected the private workshop review URL')
    root=REPO+'/blob/'+commit
    run,res=load('run.json'),load('results.json')
    fit,diag,prior=[load('audit/'+n+'.json') for n in ('training','diagnostics','calibration')]
    j,a=fit['windows'].values()
    d,e=diag['windows'].values()
    old1,old2=prior['windows'].values()
    models={n:r['ndcg_at_10'] for n,r in res['references'].items()}
    models.update({n:r['metrics']['ndcg_at_10'] for n,r in res['evaluator'].items()})
    score=models['DimSum']
    paired=res['paired_team_minus']['latest_buy']
    official=score-models['latest_buy']
    assert abs(paired['difference']-official)<1e-10
    dates=['June','August']
    teal=colors.HexColor('#145957')
    ink=colors.HexColor('#172933')
    story=[]
    styles={}
    for name,font,size,lead,before,after in [
        ('title','Helvetica-Bold',21,24,0,8),('section','Helvetica-Bold',16,19,0,7),
        ('h','Helvetica-Bold',12.4,15,6,4),('body','Helvetica',10.4,14.4,0,6),
        ('small','Helvetica',9.4,12.35,0,4.6),('ref','Helvetica',8.55,10.3,0,1.9)]:
        styles[name]=ParagraphStyle(name,fontName=font,fontSize=size,leading=lead,
            spaceBefore=before,spaceAfter=after,textColor=teal if name in ('h','section') else ink)
    def p(s,style='body'):
        story.append(Paragraph(s,styles[style]))
    def h(s):
        p(s,'h')
    def page(s):
        story.append(PageBreak())
        p(s,'section')
    def table(labels,rows,widths):
        assert sum(widths)<=165
        cells=[labels]+rows
        font=9.0
        for ri,row in enumerate(cells):
            for v,w in zip(row,widths):
                if stringWidth(v,'Helvetica' if ri else 'Helvetica-Bold',font)>w*mm-9:
                    raise ValueError(f'Table cell overflow {v!r} in {w} mm')
        t=Table(cells,colWidths=[mm*w for w in widths],repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),teal),('TEXTCOLOR',(0,0),(-1,0),colors.white),
          ('TEXTCOLOR',(0,1),(-1,-1),ink),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#EDF3F2'),colors.white]),
          ('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('FONTNAME',(0,1),(-1,-1),'Helvetica'),
          ('FONTSIZE',(0,0),(-1,-1),font),('ALIGN',(1,0),(-1,-1),'RIGHT'),
          ('LEFTPADDING',(0,0),(-1,-1),4),('RIGHTPADDING',(0,0),(-1,-1),4),
          ('TOPPADDING',(0,0),(-1,-1),3),('BOTTOMPADDING',(0,0),(-1,-1),3)]))
        story.extend([t,Spacer(1,6)])
    def evidence(label,filename):
        return link(label,root+'/final_project/fkn_433/'+filename)
    def support(x):
        return x[0]<=0<=x[1]
    primary_null=all(support(w['interval']) for w in [j,a])
    assert primary_null, 'Re-evaluate the primary conclusion'
    p(TITLE,'title')
    p('Anastasiia Shavrina and Anna Shreyber &nbsp; / &nbsp; Team DimSum &nbsp; / &nbsp; HSE University, FKN','small')
    if url:
        p(link('PaperReview.ai workshop review of the earlier manuscript',url)+' &nbsp; / &nbsp; Version history on page 5','small')
    h('Abstract')
    p('A financial recommender can use an asset description to identify alternatives to past purchases. How much does the encoding of that text matter once the ranker also sees trading history? We replaced character TF-IDF with frozen Qwen in three features and refitted LightGBM on identical candidate rows. '
      f'The change in mean nDCG@10 was {j["delta"]:+.6f} in June and {a["delta"]:+.8f} in August. Both paired intervals include zero. '
      'For first-time purchases, adapting Qwen improved cosine ranking more than it improved the same investors’ rankings under fixed trees. '
      f'On a separate benchmark of 433 selected buyers the complete system scored {score:.6f}, compared with {models["latest_buy"]:.6f} for Latest Buy. That comparison measures the full system.')
    h('1   Introduction')
    p('An investor who buys the same asset again leaves a strong signal in their own history. An asset they have never purchased poses a different problem. Similar products may have related names, share a sector or attract the same investors. A language model and a collaborative recommender can therefore provide overlapping evidence.')
    p('<b>Research question.</b> For investors with prior purchases, how much does replacing character TF-IDF with frozen Qwen change mean nDCG@10 when a hybrid ranker already observes purchase history and collaborative signals on a fixed shortlist?')
    p('For a firm choosing between encoders, the downstream effect determines whether richer text is worth evaluating further. A firm might benefit from better text similarity in isolation yet see little change to a list ordered by a learned ranker. We first measure the effect of replacing the representation and refitting. In a separate exploratory analysis, we hold the fitted trees fixed and test whether a change in text similarity transfers to first-time purchases.')
    h('2   Related work and contribution')
    p('FAR-Trans [1] records investments, profiles, asset information and prices. LLM-Rec [2] improved text-based recommendation by prompting a language model to enrich item descriptions. The course Encoder follows this approach with Qwen paraphrases and lexical scoring across the catalogue. Harte et al. [3] improved sequential ranking by initializing BERT4Rec with language embeddings.')
    p('EasyRec [4] compared language models inside text-enhanced graph recommenders on Steam and found gains over ID-only methods. On FAR-Trans, FLARKO [5] combines graphs of investor and market behaviour with preference optimization. These studies leave open the incremental value of changing the same three similarity features after behavioural retrieval.')
    p('We separate representation from retrieval by keeping the candidate identities and order fixed. We also compare two uses of the same adapted encoder on the same previously unbought assets. A direct paired comparison measures how much the effect differs between standalone cosine ranking and a fixed hybrid model.')
    page('3   Data, ranker and matched experiment')
    h('3.1   What the system observes')
    p('At each cutoff we retain earlier transactions, eliminate exact duplicates and remove reconstructed positions with negative transaction IDs. Each asset must have earlier metadata and a prior positive closing price. Both the customer record and a valid questionnaire date must precede the cutoff for risk features. A prior customer record alone is sufficient for development roster membership. Missing risk information is allowed.')
    p('We take the union of past buys and the top 50 from each of user neighbours, item neighbours, EASE [6], implicit ALS and 90-day popularity. Every representation starts with the same candidates sorted by asset index. We sum three LightGBM LambdaRank [7] scores, preserving this order on ties. The top ten distinct eligible assets form the recommendation.')
    h('3.2   The intervention')
    p('Both encoders see name, category, subcategory and available sector and industry. TF-IDF uses lowercase character 3- to 5-grams within word boundaries, sublinear term frequency, smoothed IDF, minimum document frequency one and L2 normalization on the eligible catalogue. The other arm uses frozen Qwen/Qwen3.5-0.8B as an encoder with its AutoTokenizer. We pin both to revision 2fc06364715b967f1860aea9cf38778875588b17.','small')
    p('We use PromptEOL [8] with the following template. The token sequence is left-padded and truncated at 128 tokens. We extract the final hidden state at the last non-padding token in FP32.','small')
    p('<font name="Courier">This financial asset:<br/>"{t}"<br/>means in one word:"</font>','small')
    p('Three of 65 inputs change. They are cosine similarity to a purchase-weighted profile with a 365-day half-life, its rank over the catalogue, and maximum similarity to a different past asset (zero if there is none). The other 62 features, including trading frequency and collaborative scores, stay fixed.','small')
    h('3.3   Training and evaluation')
    p(f'We train on prior buyers who make an eligible purchase in the label window. We use twelve 30-day label windows at monthly cutoffs from June 2020 through May 2021. An investor’s rows across months form one training group. With 31 leaves, learning rate 0.03 and feature fraction 0.8, early stopping on May without text selected {fit["rounds"]} rounds. We then refit each representation on all {fit["training_rows"]:,} rows with three seeds (0, 1, 2). We reuse these fits in August. Section 7 explains why we rebuilt the historical inputs.','small')
    p('Development includes investors with a prior eligible purchase and customer record, excluding the previous 500-person evaluation roster at scoring time. June covers 1 June to 30 July 2021 and August covers 1–31 August. Binary nDCG@10 sums 1/log2(rank + 1) over hits and divides by the ideal sum for up to ten distinct purchases. Repeat purchases are valid. In development we score buyers and assign zero to every investor without a target.','small')
    h('4   Effect of the representation in separately fitted rankers')
    table(['Window','Users / buyers','Qwen','TF-IDF','Difference','95% paired interval'],
      [[n,f'{w["users"]:,} / {w["buyers"]:,}',f'{w["qwen"]:.6f}',f'{w["tfidf"]:.6f}',f'{w["delta"]:+.8f}',interval(w['interval'])] for n,w in zip(dates,[j,a])],[18,29,20,20,23,55])
    p(f'Qwen minus TF-IDF among buyers was {j["buyer_delta"]:+.6f} in June and {a["buyer_delta"]:+.6f} in August. All-user intervals use 10,000 paired investor resamples conditional on the fitted models. The approximate minimum detectable changes (2.80 standard errors, 80% power, two-sided 5% level) were {j["mde"]:.6f} and {a["mde"]:.6f}. Qwen improved 263 June scores and lowered 270. Neither estimate establishes an advantage or equivalence. '+evidence('Refit results','audit/training.json')+'.','small')
    page('5   Does an improvement in similarity transfer?')
    p('A first-time asset is new to the investor, even if other investors have bought it before. Comparing standalone ranking on buyers of first-time assets with an all-investor mean would mix the effect of the model with the effect of the sample. We therefore paired each investor’s outcomes across all conditions.')
    h('5.1   Adaptation on historical purchases')
    p(f'Using LoRA [9], we updated the last decoder MLP’s down projection for 24 steps with rank 8 and seed 42. We used {sum(diag["training_counts"].values()):,} examples from the October and December 2020 and February and April 2021 training windows. Each example contrasts a first purchase with eight negative asset texts. The loss directly optimizes profile cosine. All training labels precede May 2021.','small')
    p('Here both frozen and adapted vectors come from the same cached Qwen activations. Section 4 instead uses the original frozen embedding cache. The standalone method orders by profile cosine. The hybrid replaces all three similarity features in the trees trained on frozen Qwen. No tree is refitted in this test. Each condition ranks the same previously unbought candidates for investors with at least one first-time purchase. Ideal gain includes first purchases absent from the shortlist. The sample uses later outcomes only for evaluation.','small')
    eff=lambda w,k:w['effects'][k]
    table(['First-time nDCG@10','Buyers','Frozen','LoRA','Change','Adjusted interval'],
        [[n+' / '+name,str(w['users']),f'{w["scores"]["frozen"][k]:.4f}',f'{w["scores"]["adapted"][k]:.4f}',f'{eff(w,k)["delta"]:+.4f}',interval(eff(w,k)['adjusted_ci'],4)] for n,w in zip(dates,[d,e]) for k,name in [('standalone','cosine'),('hybrid','fixed trees')]],
        [43,17,18,17,20,50])
    p('For each investor, we subtract the standalone change from the hybrid change. The mean paired difference was '
      +f'{eff(d,"transfer")["delta"]:+.4f} in June {interval(eff(d,"transfer")["adjusted_ci"],4)} and {eff(e,"transfer")["delta"]:+.4f} in August {interval(eff(e,"transfer")["adjusted_ci"],4)}. '
      +'Both intervals lie below zero. Adaptation helped cosine ranking more than it helped the fixed trees. We jointly resample each investor’s scores 20,000 times. Our 95% familywise Bonferroni intervals cover both adaptation effects, their difference and two calibration contrasts in each window.','small')
    h('5.2   Does the change in scale explain the result?')
    p(f'The {diag["n_thresholds"]} tree splits on profile similarity have a minimum threshold of {diag["min_threshold"]:.4f}. Two values below that threshold cannot be separated by any split on this feature. Rank and other features can still distinguish those assets.','small')
    p('To test the role of scale, we mapped adapted cosine and maximum similarity separately to their frozen distributions using 1,001 empirical quantiles and monotone interpolation. We estimated the maps on 31 May from 7,976,399 previously unbought investor–asset pairs without outcome labels. The rank feature stayed fixed. The table counts candidate rows (72,516 in June and 36,059 in August).','small')
    table(['Below lowest split','Frozen','LoRA','Mapped','Mapped nDCG','vs LoRA','vs frozen'],
        [[n]+[f'{100*w["scores"][k]["below_share"]:.2f}%' for k in ('frozen','adapted','calibrated')]+[f'{w["scores"]["calibrated"]["hybrid"]:.4f}',f'{eff(w,"calibrated_vs_adapted")["delta"]:+.4f}',f'{eff(w,"calibrated_vs_frozen")["delta"]:+.4f}'] for n,w in zip(dates,[d,e])],
        [34,19,18,19,29,21,23])
    p('Mapping reduced the share below the first split from over 97% to under 0.2% in each window. Mean nDCG fell slightly against both alternatives. All four adjusted intervals include zero. Restoring the marginal scale alone gave no clear benefit. '+evidence('All adjusted intervals and ordered candidate hashes','audit/diagnostics.json')+'.','small')
    h('5.3   Earlier experiment and scope')
    p('The original 60-day adapter experiment prompted this follow-up. In that earlier system, mapping changed hybrid nDCG by +0.0039 in June and -0.0044 in August versus uncalibrated LoRA. Both adjusted intervals included zero. Here we retrained on the corrected 30-day frames. Both analyses are exploratory, reuse previously examined periods and cover one adapter seed. A ranker refitted on adapted vectors remains untested. '+evidence('Earlier model results','audit/calibration.json')+'.','small')
    page('6   Error analysis and official evaluation')
    h('6.1   Where first purchases were lost')
    rep,first=[d['counts_target_retrieved_hit'][k] for k in ('repeat','first')]
    case=d['example']
    p(f'In the full June Qwen ranking, {rep[2]:,} of {rep[0]:,} repeat targets reached the top ten, versus {first[2]:,} of {first[0]:,} first-time targets. Of {first[0]-first[2]:,} missed first-time targets, {first[1]-first[2]:,} were retrieved and ranked below ten. The other {first[0]-first[1]:,} were absent. An investor with six past assets bought just one distinct asset, {case["asset"]}. It ranked {case["rank"]} of {case["candidates"]}, giving zero nDCG@10. This identifies the stage of failure without assigning a cause to any feature.')
    p(f'For a random sample of 4,096 June candidate rows in the first-purchase task, the three text features accounted for {100*d["attribution"]["text_fraction"]:.2f}% of the ensemble’s summed absolute TreeSHAP contributions [10], excluding the intercept. Correlated inputs limit causal interpretation.','small')
    h('6.2   History length and broader comparisons')
    p('Anna’s historical refit suggested a benefit for investors with two to four previous assets. Her training frame had 1,643,300 rows versus 1,622,685 in the original comparison. The input difference preceded fitting. The two June comparisons use the same evaluation sample. In our corrected comparison the same subgroup yielded Qwen minus TF-IDF of '
      +f'{d["short_history"]["mean"]:+.6f} in June (n={d["short_history"]["n"]:,}) and {e["short_history"]["mean"]:+.6f} in August (n={e["short_history"]["n"]:,}). '+'Both paired 95% intervals include zero. The initial result provides little basis for targeting this group.','small')
    p('Earlier June experiments on common shortlists compared user neighbours (0.0804), implicit ALS (0.0785), PageRank (0.0752) and co-purchase rules (0.0544). BM25, MiniLM and mean pooling did not reliably outperform cached Qwen in matched historical refits. In the earlier August comparison, recomputing Qwen reversed the small difference against TF-IDF. These earlier experiments motivated the corrected comparison. '+evidence('Historical text controls','matched_text.json')+'.','small')
    h('6.3   Complete system on the 433-investor benchmark')
    p('The 433 v2 cohort required a purchase in June–August 2021 and at least three distinct eligible purchases from 1 September through 30 October 2021. The 60-day window starts on the prediction cutoff. All 433 have targets, so the all-user and buyer-only means coincide. We generated one ranking for each investor from the 785 eligible assets.','small')
    table(['Method','Official nDCG@10'],[[n,f'{models[k]:.6f}'] for n,k in [
      ('Popularity','popularity'),('Content-based filtering','cbf'),('Latest Buy','latest_buy'),('Latest Buy or Sell','latest_buy_or_sell'),
      ('Supplied original-text TF-IDF','original_text_cbf'),('Supplied Qwen3-1.7B rewrite plus TF-IDF','llmrec_encoder'),
      ('DimSum shortlist in its initial asset-index order','candidate_order'),('DimSum with frozen Qwen and fitted LambdaRank','DimSum')]], [116,48])
    p(f'DimSum changed nDCG@10 by {official:+.6f} versus Latest Buy (95% paired interval {interval(paired["ci"])}, 10,000 resamples). It improved {paired["better"]} rankings, lost on {paired["worse"]} and tied on {paired["tied"]}. The final two rows use identical candidates. Their difference includes every ranking feature. The supplied Qwen rewrite beat original-text TF-IDF by {models["llmrec_encoder"]-models["original_text_cbf"]:.4f}. It scores the entire catalogue. We rerank a shortlist. Only Section 4 isolates the effect of replacing our three representation features.','small')
    page('7   Interpretation and reproducibility')
    h('7.1   Temporal limitations and correction')
    p('Earlier coursework evaluated all 433 investors during the first 30 days of September, including 408 buyers. Twenty appeared in a previous benchmark with the same 60-day outcome window and 401 in June development. The cohort was selected using later purchase counts. We cannot claim a prospective estimate for ordinary investors.','small')
    p('Before the roster was released we inherited iALS settings from a search that included outcomes through January 2022. The old 357-round budget came from May validation in which 162 investors had questionnaire dates on or after 1 September. We replaced both choices. We used only the earlier grid window ending in February 2021 (64 factors, regularization 100, confidence multiplier 1, ten iterations), enforced both profile dates and selected the tree budget on filtered May histories without text. We rebuilt every training frame and retained Qwen for the official method before scoring this revision. Earlier results were already known. '+evidence('Correction protocol','audit/PROTOCOL.md')+'.','small')
    h('7.2   Conclusion')
    p('The matched refits show no clear advantage for frozen Qwen over character TF-IDF. Standalone gains from adapting Qwen did not carry over in full to fixed trees. For a new warm-investor deployment we would first establish a lexical reference, measure encoder refresh costs and test refitted trees on a new period. Observed purchases do not establish financial suitability or return.','small')
    h('7.3   Reproduction')
    p(f'The v2 evaluator and an independent implementation scored 4,330 predictions at {score}. The smallest shortlist held {run["minimum_candidates"]} assets. Missing or nonfinite Qwen features and invalid rankings stop generation. LightGBM handles missing values in other inputs (33,246 of 37,105 rows). Invalid rankings and fallbacks were both zero.','small')
    p(f'Generation took {run["generation_seconds"]:.2f} s on an AMD Ryzen 7 3750H CPU including loading, filtering, candidate construction, scoring, CSV writing and validation. We reused 702 vectors and three fitted models. Input hash checks, original embedding computation and evaluation are excluded. After feature preparation Qwen and lexical tree fitting took {fit["fits"]["qwen"]["fit_seconds"]:.1f} and {fit["fits"]["tfidf"]["fit_seconds"]:.1f} s respectively. Incremental encoder cost was not measured.','small')
    p(evidence('Code and run commands','README.md')+' &nbsp; / &nbsp; '+evidence('Evaluator output','results.json')+' &nbsp; / &nbsp; '+evidence('Predictions','predictions.csv')+' &nbsp; / &nbsp; Experiment '+commit,'ref')
    p('<font name="Courier">python -B final_project/fkn_433/audit/predict.py --out final_project/local/replay_corrected<br/>python -B final_project/fkn_433/audit/verify.py --out final_project/local/replay_corrected</font>','ref')
    h('Contributions and AI disclosure')
    p('Anastasiia Shavrina developed the ranker, asset-encoder comparisons, LoRA experiments, calibration and evaluation. She hand-checked HW3 nDCG@10 of 0.570966. The official checks were automated. Anna Shreyber contributed questionnaire filtering, UMAP history analysis, cold-user ranking, subgroup tests and independent replay. '+link('Anna’s evidence',root+'/cohorts/README.md')+' and '+evidence('matched experiments','audit/diagnostics.py')+'.','small')
    p('Claude and Codex assisted with programming, verification and writing. The temporal rebuild and paired calibration analysis followed the workshop review.'+(' '+link('Private assessment',url)+' of the '+link('earlier version',REPO+'/blob/b06b3205960f360fef461892e1bd162dd5f4bca2/final_project/fkn_433/DimSum_FKN_final_433.pdf')+'.' if url else ''),'small')
    h('References')
    for title,dest in [
        ('[1] Sanz-Cruzado, Droukas &amp; McCreadie (2024). FAR-Trans: An Investment Dataset for Financial Asset Recommendation.','https://arxiv.org/abs/2407.08692'),
        ('[2] Lyu et al. (2024). LLM-Rec: Personalized Recommendation via Prompting Large Language Models. NAACL Findings.','https://aclanthology.org/2024.findings-naacl.39/'),
        ('[3] Harte et al. (2023). Leveraging Large Language Models for Sequential Recommendation. RecSys.','https://arxiv.org/abs/2309.09261'),
        ('[4] Ren &amp; Huang (2025). EasyRec: Simple yet Effective Language Models for Recommendation. EMNLP.','https://aclanthology.org/2025.emnlp-main.894/'),
        ('[5] Spadea &amp; Seneviratne (2025). Aligning Language Models with Investor and Market Behavior for Financial Recommendations.','https://arxiv.org/abs/2510.15993'),
        ('[6] Steck (2019). Embarrassingly Shallow Autoencoders for Sparse Data. WWW.','https://arxiv.org/abs/1905.03375'),
        ('[7] Burges (2010). From RankNet to LambdaRank to LambdaMART: An Overview. Microsoft Research.','https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/'),
        ('[8] Jiang et al. (2024). Scaling Sentence Embeddings with Large Language Models. EMNLP Findings.','https://aclanthology.org/2024.findings-emnlp.181/'),
        ('[9] Hu et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models. ICLR.','https://arxiv.org/abs/2106.09685'),
        ('[10] Lundberg &amp; Lee (2017). A Unified Approach to Interpreting Model Predictions. NeurIPS.','https://arxiv.org/abs/1705.07874')]:
        p(link(title,dest),'ref')
    def footer(canvas,doc):
        canvas.setStrokeColor(colors.HexColor('#AAC2C1'))
        canvas.line(22*mm,15*mm,188*mm,15*mm)
        canvas.setFont('Helvetica',8)
        canvas.setFillColor(teal)
        canvas.drawString(22*mm,10*mm,'DimSum     /     Financial asset recommendation on FAR-Trans')
        canvas.drawRightString(188*mm,10*mm,str(doc.page))
    doc=SimpleDocTemplate(str(out),pagesize=A4,leftMargin=20*mm,rightMargin=20*mm,topMargin=16*mm,
        bottomMargin=20*mm,title=TITLE,author='Anastasiia Shavrina and Anna Shreyber')
    doc.build(story,onFirstPage=footer,onLaterPages=footer,
              canvasmaker=lambda *a,**k:canvas.Canvas(*a,**dict(k,invariant=1)))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--experiment-commit',required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--review-source',type=Path)
    opt=ap.parse_args()
    build(opt.experiment_commit,opt.out,opt.review_source)

