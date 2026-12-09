"""Post-review development probe. Run with the frozen checkout and the original release.

python final_project/review_retrieval.py --repo final_project/local/github-main --data data/FAR-Trans --release final_project/local/release/FAR_Trans_FKN_Final --out final_project/local/stanford_review/retrieval_check.json

The two historical cutoffs, 60-day horizon, ten incremental assets, controls,
and Qwen-minus-character-TF-IDF recall contrast are fixed in this file.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def paired_interval(differences, targets):
    rng = np.random.default_rng(42)
    sample_ratios = []
    for _ in range(100):
        indices = rng.integers(len(targets), size=(100, len(targets)))
        sample_ratios.extend(differences[indices].sum(axis=1) / targets[indices].sum(axis=1))
    return np.quantile(sample_ratios, [0.025, 0.975]).tolist()


def profile_scores(weights, vectors):
    profiles = weights @ vectors
    profiles /= np.maximum(np.linalg.norm(profiles, axis=1, keepdims=True), 1e-9)
    return profiles @ vectors.T


def probe(f, data, cutoff, end, reserved):
    split = f.r.make_split(data, cutoff, end)
    known = set(data["customers"].loc[data["customers"].ts < cutoff, "customerID"])
    signals = f.r.Signals(split, customers=f.approved_profiles(data["customers"], cutoff))
    roster = (set(signals.users) & known) - reserved
    # Users without new targets add zero to both sums in target-weighted recall.
    users, targets = [], []
    for user in sorted(roster.intersection(split.truth)):
        seen = np.flatnonzero(signals.B[signals.uix[user]])
        new = split.truth[user].difference(seen)
        if new:
            users.append(user)
            targets.append(new)
    neighbors = signals.userknn(signals.Xd365, users, k=50)
    base = f.r.candidates(signals, users, neighbors, n=50)
    weights = signals.Xd365[[signals.uix[u] for u in users]]
    texts = [f.r.asset_text(row) for _, row in split.assets.iterrows()]
    char = f.r.asset_vectors(split, "tfidf")
    word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    word_vectors = word.fit_transform(texts).toarray().astype(np.float32)
    scores = {
        "popularity": np.broadcast_to(signals.pop[90], weights.shape),
        "character_tfidf": profile_scores(weights, char),
        "word_tfidf": profile_scores(weights, word_vectors),
        "qwen": profile_scores(weights, f.r.asset_vectors(split, "llm")),
    }
    counts = np.array([len(items) for items in targets])
    start = np.array([len(target.intersection(base[u])) for u, target in zip(users, targets)])
    added = {}
    for name, matrix in scores.items():
        hits = []
        for i, user in enumerate(users):
            eligible = (weights[i] == 0)
            eligible[base[user]] = False
            rest = np.flatnonzero(eligible)
            assert len(rest) >= 10 and np.isfinite(matrix[i, rest]).all()
            # split.items is sorted by ISIN; stable sorting breaks ties by ISIN.
            chosen = rest[np.argsort(-matrix[i, rest], kind="stable")[:10]]
            hits.append(len(targets[i].intersection(chosen)))
        added[name] = np.array(hits)
    delta = added["qwen"] - added["character_tfidf"]
    return {
        "cutoff": cutoff, "end_exclusive": end, "roster": len(roster),
        "buyers_with_new_targets": len(users), "eligible_assets": len(split.items),
        "character_vocabulary": char.shape[1], "word_vocabulary": len(word.vocabulary_),
        "new_targets": int(counts.sum()), "base_hits": int(start.sum()),
        "incremental_hits": {name: int(hits.sum()) for name, hits in added.items()},
        "qwen_minus_char_recall": float(delta.sum() / counts.sum()),
        "paired_95_ci": paired_interval(delta, counts),
    }


def main(args):
    sys.path.insert(0, str(args.repo.resolve() / "final_project"))
    import fkn_run as f

    f.DATA, f.RELEASE = args.data, args.release
    _, roster = f.read_protocol()
    data = f.as_of(f.r.load_raw(f.DATA), "2021-07-31", "starter")
    windows = [("2021-03-01", "2021-04-30"), ("2021-06-01", "2021-07-31")]
    results = [probe(f, data, cut, end, set(roster)) for cut, end in windows]
    archived = json.loads((f.OUT / "diagnostics.json").read_bytes())
    assert results[1]["base_hits"] == archived["retrieved"]["new"]
    assert results[1]["new_targets"] == archived["target_hits"]["new"][0]
    record = {"windows": results, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "data", "release", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    main(parser.parse_args())
