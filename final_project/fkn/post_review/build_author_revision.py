"""Append the team's post-review development evidence in free space on the references page."""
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


def main():
    original = HERE.parent / "DimSum_FKN_paper.pdf"
    out = HERE.parent / "DimSum_FKN_author_revision.pdf"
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
    Both follow-up checks exclude the 500 official investors from evaluation and use outcomes before September 2021.</p>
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
    main()
