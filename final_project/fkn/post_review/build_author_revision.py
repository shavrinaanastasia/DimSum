"""Build the author revision from the reviewed paper and its recorded development results."""
import argparse
import json
from pathlib import Path

import pymupdf as pdf


HERE = Path(__file__).resolve().parent
REPO = "https://github.com/shavrinaanastasia/DimSum"
REF = "fa27f789a5fa579d3167ce1337a94f711a48f4b5"
CSS = """
* {font-family: sans-serif; color: #182631}
body {font-size: 9.5pt; line-height: 1.18}
h2 {font-size: 14pt; color: #175b59; margin: 0 0 3pt}
h3 {font-size: 10.8pt; margin: 6pt 0 2pt}
p {margin: 0 0 4pt}
table {border-collapse: collapse; width: 100%; margin: 2pt 0 3pt; font-size: 8.8pt}
th {background-color: #175b59; color: white; font-weight: bold; text-align: left}
td, th {padding: 3pt 4pt}
td {background-color: #f0f4f3}
a {color: #175b59}
"""


def place(page, rect, html, size=9.4, bold=False):
    family = "Helvetica, sans-serif"
    style = f"* {{font-family:{family};color:#182631}} body {{font-size:{size}pt;line-height:1.14;margin:0}}"
    if bold:
        style += "body {font-weight:bold;color:#175b59}"
    space, _ = page.insert_htmlbox(rect, html, css=style, scale_low=.94)
    if space < 0:
        raise ValueError(f"Text does not fit on page {page.number + 1}")


def revise_paragraph(page, prefix, html, size=10, *, bold=False, bottom=None):
    matches = [b for b in page.get_text("blocks") if b[4].startswith(prefix)]
    if len(matches) != 1:
        raise ValueError(f"Expected one paragraph starting with {prefix!r}")
    block = pdf.Rect(matches[0][:4])
    page.add_redact_annot(block, fill=False)
    page.apply_redactions(images=pdf.PDF_REDACT_IMAGE_NONE, graphics=pdf.PDF_REDACT_LINE_ART_NONE)
    place(page, pdf.Rect(68.4, block.y0, 528, bottom or block.y1 + 1), html, size, bold)


def label_release(page, old, new, *, skip=()):
    # Keep a short inline correction on its original baseline, including mixed-font paragraphs.
    spans = [s for b in page.get_text("dict")["blocks"] for l in b.get("lines", []) for s in l["spans"]]
    patches = []
    for rect in page.search_for(old):
        span = next((s for s in spans if pdf.Rect(s["bbox"]).contains(rect.tl + pdf.Point(.1, .2))
                     and old.casefold() in s["text"].casefold()), None)
        if not span or any(label in span["text"] for label in skip):
            continue
        font = "hebo" if "Bold" in span["font"] else "helv"
        origin = pdf.Point(rect.x0, span["origin"][1])
        word = new.capitalize() if old.capitalize() in span["text"] else new
        scale = min(1., rect.width / pdf.get_text_length(word, fontname=font, fontsize=span["size"]))
        patches.append((origin, word, font, span["size"], pdf.sRGB_to_pdf(span["color"]), scale))
        page.add_redact_annot(rect, fill=False)
    if patches:
        page.apply_redactions(images=pdf.PDF_REDACT_IMAGE_NONE, graphics=pdf.PDF_REDACT_LINE_ART_NONE)
    for origin, word, font, size, color, scale in patches:
        page.insert_text(origin, word, fontname=font, fontsize=size, color=color,
                         morph=(origin, pdf.Matrix(scale, 1)))


def main(original, out):
    temporal = json.loads((HERE / "temporal_check.json").read_bytes())
    windows = json.loads((HERE / "retrieval_check.json").read_bytes())["windows"]
    rerank_rows = ""
    for label, date in (("June, 60 days", "2021-06-01"), ("August, 31 days", "2021-08-01")):
        r = temporal[date]
        rerank_rows += (f"<tr><td>{label}</td><td>{r['users']:,} / {r['buyers']:,}</td>"
                        f"<td>{r['all_qwen']:.6f}</td><td>{r['all_tfidf']:.6f}</td>"
                        f"<td>{r['qwen_minus_tfidf']:+.6f} [{r['ci'][0]:+.6f}, {r['ci'][1]:+.6f}]</td></tr>")
    retrieval_rows = ""
    for label, w in zip(("March", "June"), windows):
        hits = w["incremental_hits"]
        retrieval_rows += (f"<tr><td>{label}</td><td>{w['base_hits']:,} / {w['new_targets']:,}</td>"
                           f"<td>+{hits['popularity']}</td><td>+{hits['word_tfidf']}</td>"
                           f"<td>+{hits['character_tfidf']}</td><td>+{hits['qwen']}</td></tr>")
    a = temporal["2021-08-01"]
    if a["ci"][0] > 0:
        august = "August favors Qwen under this recipe."
    elif a["ci"][1] < 0:
        august = "August favors character TF-IDF under this recipe."
    else:
        august = "The August interval also spans zero."
    march, june = windows
    contrasts = "; ".join(
        f"{label} {w['qwen_minus_char_recall']*100:+.2f} [{w['paired_95_ci'][0]*100:+.2f}, {w['paired_95_ci'][1]*100:+.2f}]"
        for label, w in (("March", march), ("June", june)))
    content = f"""
    <h2>Author response after the Stanford review</h2>
    <p>The Stanford workshop review covers the <a href="{REPO}/blob/{REF}/final_project/fkn/DimSum_FKN_paper.pdf">original paper</a>.
    Both follow-up checks exclude the 500 package investors from evaluation and use outcomes before September 2021.
    <a href="{REPO}/tree/6d18e16d91d3dc2cd105e61075078d31d315284f/final_project/fkn/post_review">Code and recorded results</a>.</p>
    <h3>Does the matched reranking result carry into August?</h3>
    <p>Each model used the same twelve historical 30-day windows, investor grouping, candidate order,
    357 trees per fit and seeds 0, 1 and 2. Only three text features changed.
    June reproduces the published refit. We applied those same fits to August without further training.
    The outcome is mean nDCG@10 across the full roster, with paired 95% user-bootstrap intervals (3,000 draws).</p>
    <table><tr><th>2021 window</th><th>Users / buyers</th><th>Qwen</th><th>Char. TF-IDF</th><th>Qwen minus lexical [95% CI]</th></tr>
    {rerank_rows}</table>
    <p>{august} August has a shorter horizon and was previously used for the adapter experiment.
    These historical comparisons leave performance on an untouched future period open.</p>
    <p><b>Text features.</b> At each cutoff we fit lowercased, word-boundary character 3–5-grams
    (minimum document frequency 1, sublinear term frequency, smoothed IDF, L2 normalization).
    June has {june['character_vocabulary']:,} terms. Both encoders yield cosine similarity to the 365-day-half-life purchase
    profile, its rank over eligible assets and maximum cosine to a different prior asset (zero if none).
    The frozen last-token prompt follows [3]. Alternative pooling and collaborative alignment, such as
    <a href="https://arxiv.org/abs/2310.19488">CoLLM</a>, are distinct hypotheses.</p>
    <h3>Which assets can an extra retrieval step recover?</h3>
    <p>For each investor with a first-time target, we added ten unseen assets outside the same behavioural shortlist
    in each 60-day development window.
    The three text methods used profile cosine on identical metadata. The extra controls used word 1–2-grams
    and 90-day purchase popularity. The table counts distinct investor–asset first purchases reached before ranking.</p>
    <table><tr><th>Window</th><th>Base hits / targets</th><th>Popularity</th><th>Word TF-IDF</th><th>Char. TF-IDF</th><th>Qwen</th></tr>
    {retrieval_rows}</table>
    <p>Qwen minus character TF-IDF in recall percentage points (paired investor bootstrap, 10,000 draws):
    {contrasts}. Popularity recovered the most additional targets in both windows.
    In June, 942 of the 1,242 first-time top-ten misses (76%) were already shortlisted. The other 300 never entered.
    A larger pool would need an end-to-end ranking test to establish a gain in nDCG.</p>
    """
    doc = pdf.open(original)
    revise_paragraph(doc[0], "We study a practical choice",
        "Can a frozen language encoder improve the order of plausible financial assets beyond a lexical encoding of "
        "the same descriptions? On identical June shortlists, the Qwen-minus-TF-IDF difference was −0.000114 "
        "(95% interval spanning zero). On the 500-user FKN package attached to the November feedback activity, "
        "the full pipeline scored 0.073368, versus 0.064225 for Latest buy, and 0.516678 among 71 buyers. "
        "Earlier experiments overlapped this period. Page 3 documents the exposure.", 10.3)
    revise_paragraph(doc[1], "Official FKN benchmark", "FKN benchmark on the 27 November package", 14.3, bold=True)
    place(doc[1], pdf.Rect(68.4, 754, 528, 788),
          "We reran the four classical methods. The release supplies the Encoder, its lexical control and the Ranker "
          "reference scores. A replacement defence roster requires its own evaluation.", 8.7)
    revise_paragraph(doc[2], "After freezing the official model",
          "After the model was frozen, we scored identical June shortlists for the 1,697 buyers. The other 8,268 investors "
          "contributed zero to the 9,965-user mean. All-user nDCG@10 was 0.0804 for user neighbours, 0.0785 for implicit "
          "matrix factorisation, 0.0752 for personalised PageRank, 0.0544 for co-purchase rules and 0.0913 for the "
          "full reranker. The first two June rows on page 2 isolate the text representation.", 10.1)
    revise_paragraph(doc[2], "Harte et al. improved",
        "Harte et al. improved BERT4Rec by initialising it with LLM item embeddings on two datasets [5]. "
        "Our matched result supports character TF-IDF as the reference for a new warm-user deployment. "
        "For warm investors who opt into discovery, test the 24-step adapter against TF-IDF and frozen Qwen on "
        "identical unseen candidates. Include 90-day popularity for any extra retrieval slots (p. 6). "
        "Measure purchase relevance and incremental serving cost before expanding the pilot.", 10.1)
    place(doc[2], pdf.Rect(68.4, 764, 528, 789),
          "Two-tower retrieval would change the shortlist. The course news-RAG example changes the evidence supplied "
          "to a ranker. Both answer different questions from our fixed-shortlist encoder test.", 8.6)
    place(doc[3], pdf.Rect(68.4, 708, 528, 785),
          "<b>Which June score should be reproduced?</b> The 0.09141 warm score here comes from Anna’s independent "
          "feature build. The archived June checkpoint scored 0.091345 on Anastasiia’s build (p. 2). The page 2 "
          "matched refits compare text representations within one build. The history bins on page 3 compare the "
          "complete pipeline with Latest buy. Only the 5–9 group has a nominal interval above zero; differences "
          "between bins or a Qwen-specific subgroup benefit would require separate tests.", 9)
    revise_paragraph(doc[4], "Anna independently recovered",
          "Anna rescored the archived CSV at 0.073368. Her raw-input replay generated a different CSV (0.074255). "
          "Candidate fingerprints differ before fitting. The exact numerical cause remains unresolved. The result on "
          "page 2 belongs to the archived CSV.", 8.7)
    place(doc[4], pdf.Rect(68.4, 768, 528, 793),
          "The 27.58 s includes EASE and iALS construction, with fitted trees and 702 cached vectors (about 3 MB). "
          "There were zero per-user LLM calls. Incremental encoder cost and cache refresh time were unmeasured.", 8.7)
    revise_paragraph(doc[5], "AI assistance was used",
          "Claude and Codex assisted with implementation, runs, automated checks and drafting.", 8.4)
    for index, replacement in enumerate(("frozen", "package", "package", "package", "package")):
        label_release(doc[index], "official", replacement, skip=("official evaluator",))
    label_release(doc[2], "final roster", "Nov. roster")
    place(doc[5], pdf.Rect(68.4, 198, 528, 223),
          "Anastasiia hand-checked HW3 T100 nDCG (hits at 1, 3, 5; six targets; 0.570966). "
          "For this package, Anna independently rescored the frozen CSV, and the verifier automated the per-user arithmetic.", 8.6)
    page = doc[-1]
    space, scale = page.insert_htmlbox(pdf.Rect(66.4, 296, 529, 785), content, css=CSS, scale_low=.9)
    if space < 0:
        raise ValueError("Author response does not fit the free space on the reference page.")
    for index in (0, 1):
        page = doc[index]
        label = "Author revision  |  Post-review evidence on p. 6" if index == 0 else "Matched refit details and August check on p. 6"
        width = pdf.get_text_length(label, fontname="helv", fontsize=8)
        x = 527 - width
        page.insert_text((x, 36), label, fontname="helv", fontsize=8, color=(.09, .36, .35))
        page.insert_link({"kind": pdf.LINK_GOTO, "from": pdf.Rect(x-1, 26, 529, 39),
                          "page": 5, "to": pdf.Point(65, 295)})
    doc.save(out, garbage=4, deflate=True)
    print(out, "response scale", round(scale, 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=HERE.parent / "DimSum_FKN_paper.pdf")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.original.resolve() != (HERE.parent / "DimSum_FKN_paper.pdf").resolve() and args.out is None:
        parser.error("Supply --out for an alternate input PDF.")
    main(args.original, args.out or HERE.parent / "DimSum_FKN_author_revision.pdf")
