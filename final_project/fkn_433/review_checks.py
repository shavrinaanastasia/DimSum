"""Historical sensitivity checks for the workshop review. No official-window outcomes."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import CountVectorizer
from transformers import AutoModel, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import fkn_run as frozen
from data import ndcg10

sys.path.insert(0, str(HERE.parent / "fkn" / "post_review"))
from review_retrieval import profile_scores

REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
WEIGHTS_SHA256 = "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"
WINDOWS = [("2021-03-01", "2021-04-30"), ("2021-06-01", "2021-07-31")]


def mean_interval(delta, alpha=.05):
    rng = np.random.default_rng(42)
    means = [delta[rng.integers(len(delta), size=(100, len(delta)))].mean(axis=1)
             for _ in range(100)]
    return np.quantile(np.concatenate(means), [alpha/2, 1-alpha/2]).tolist()


def subgroup_check():
    folder = frozen.ROOT / "cohorts/shreyber/outputs"
    matched = pd.read_csv(folder / "matched_ablation_per_user_2021-06-01.csv", dtype={"user_id": str})
    history = pd.read_csv(folder / "dev_per_user_60d_2021-06-01.csv", dtype={"user_id": str})
    data = matched.merge(history[["user_id", "history_n"]], on="user_id", how="left", validate="one_to_one")
    assert len(data) == 9965 and data.history_n.notna().all() and (data.history_n > 0).all()
    data["bin"] = pd.cut(data.history_n, [0, 1, 4, 9, np.inf], labels=["1", "2-4", "5-9", "10+"])
    data["diff"] = data.ndcg_qwen - data.ndcg_tfidf
    expected = json.loads((folder / "matched_ablation_2021-06-01.json").read_bytes())
    assert abs(data["diff"].mean() - expected["delta_all"]) < 1e-12
    results = {}
    for key, group in data.groupby("bin", observed=True):
        diff = group["diff"].to_numpy()
        changed = diff[np.abs(diff) > 1e-14]
        rng = np.random.default_rng(42)
        exceed = 0
        for _ in range(100):
            signs = 2*rng.integers(0, 2, (1000, len(changed)), dtype="int8") - 1
            exceed += np.count_nonzero(np.abs(signs @ changed) >= abs(changed.sum()) - 1e-14)
        results[str(key)] = {"users": len(group), "buyers": int(group.nonempty.sum()),
                             "qwen_minus_char": diff.mean(), "changed": len(changed),
                             "improved": int((changed > 0).sum()),
                             "simultaneous_95_ci": mean_interval(diff, .05/4),
                             "bonferroni_p_sign_flip": min(1., 4*(1+int(exceed))/100001)}
    return results


def sentence_vectors(texts, tokenizer, model, cache):
    missing = sorted(set(texts) - cache.keys())
    with torch.inference_mode():
        for offset in range(0, len(missing), 32):
            batch = missing[offset:offset+32]
            encoded = tokenizer(batch, padding=True, truncation=True, max_length=256, return_tensors="pt")
            states = model(**encoded).last_hidden_state
            mask = encoded.attention_mask.unsqueeze(-1)
            pooled = (states * mask).sum(dim=1) / mask.sum(dim=1)
            vectors = torch.nn.functional.normalize(pooled, dim=1).numpy()
            cache.update(zip(batch, vectors))
    return np.stack([cache[text] for text in texts])


def bm25_scores(texts, weights):
    counts = CountVectorizer().fit_transform(texts).toarray()
    present = counts > 0
    df = present.sum(axis=0)
    idf = np.log1p((len(texts) - df + .5)/(df + .5))
    lengths = counts.sum(axis=1)
    norm = 1.2 * (1 - .75 + .75 * lengths / lengths.mean())
    document_scores = idf * counts * 2.2 / (counts + norm[:, None])
    return (weights @ present) @ document_scores.T


def probe(data, cutoff, end, excluded, tokenizer, model, cache, archived):
    split = frozen.r.make_split(data, cutoff, end)
    signals = frozen.r.Signals(split, customers=frozen.approved_profiles(data["customers"], cutoff))
    known = set(data["customers"].loc[data["customers"].ts < cutoff, "customerID"])
    roster = (set(signals.users) & known) - excluded
    users, targets = [], []
    for user in sorted(roster.intersection(split.truth)):
        new = split.truth[user].difference(np.flatnonzero(signals.B[signals.uix[user]]))
        if new:
            users.append(user)
            targets.append(new)
    weights = signals.Xd365[[signals.uix[u] for u in users]]
    neighbors = signals.userknn(signals.Xd365, users, k=50)
    base = frozen.r.candidates(signals, users, neighbors, n=50)
    texts = [frozen.r.asset_text(row) for _, row in split.assets.iterrows()]
    matrices = {"qwen": profile_scores(weights, frozen.r.asset_vectors(split, "llm")),
                "character_tfidf": profile_scores(weights, frozen.r.asset_vectors(split, "tfidf")),
                "minilm": profile_scores(weights, sentence_vectors(texts, tokenizer, model, cache)),
                "bm25": bm25_scores(texts, weights),
                "popularity": np.broadcast_to(signals.pop[90], weights.shape)}
    assert len(users) == archived["buyers_with_new_targets"]
    assert sum(map(len, targets)) == archived["new_targets"]
    assert sum(len(t.intersection(base[u])) for u, t in zip(users, targets)) == archived["base_hits"]
    values, extra = {}, {}
    for name, matrix in matrices.items():
        assert np.isfinite(matrix).all()
        dcg = []
        added = 0
        for i, (user, relevant) in enumerate(zip(users, targets)):
            unseen = weights[i] == 0
            in_pool = np.zeros(len(texts), dtype=bool)
            in_pool[base[user]] = True
            inside = np.flatnonzero(unseen & in_pool)
            outside = np.flatnonzero(unseen & ~in_pool)
            top = inside[np.argsort(-matrix[i, inside], kind="stable")[:10]]
            addition = outside[np.argsort(-matrix[i, outside], kind="stable")[:10]]
            dcg.append(ndcg10(top.tolist(), relevant))
            added += len(relevant.intersection(addition))
        values[name] = np.asarray(dcg)
        extra[name] = added
        if name in archived["incremental_hits"]:
            assert added == archived["incremental_hits"][name], (cutoff, name, added)
    return {"users_with_new_targets": len(users), "distinct_user_targets": sum(map(len, targets)),
            "encoder_only_new_ndcg": {m: v.mean() for m, v in values.items()},
            "extra_first_time_hits": extra,
            "qwen_minus_other_ndcg": {m: {"delta": (values["qwen"]-values[m]).mean(),
                "simultaneous_95_ci": mean_interval(values["qwen"]-values[m], .05/4)}
                for m in ("bm25", "minilm")}}


def main(args):
    torch.set_num_threads(4)
    weights_hash = hashlib.sha256((args.minilm / "model.safetensors").read_bytes()).hexdigest()
    if weights_hash != WEIGHTS_SHA256:
        raise ValueError("Expected the pinned all-MiniLM-L6-v2 weights")
    tokenizer = AutoTokenizer.from_pretrained(args.minilm, local_files_only=True)
    model = AutoModel.from_pretrained(args.minilm, local_files_only=True).eval()
    source = frozen.OUT / "post_review/retrieval_check.json"
    archive = {x["cutoff"]: x for x in json.loads(source.read_bytes())["windows"]}
    excluded = set(pd.read_csv(frozen.OUT / "predictions.csv", usecols=["user_id"], dtype=str).user_id)
    assert len(excluded) == 500
    data = frozen.as_of(frozen.r.load_raw(args.data_dir), WINDOWS[-1][1], "starter")
    result = {"minilm_revision": REVISION, "minilm_weights_sha256": weights_hash,
              "matched_refit_history_subgroups": subgroup_check(), "development_windows": {}}
    cache = {}
    for cutoff, end in WINDOWS:
        result["development_windows"][cutoff] = probe(data, cutoff, end, excluded, tokenizer, model, cache, archive[cutoff])
        print("Verified development window", cutoff, flush=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("Saved", args.out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--minilm", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE / "review_checks.json")
    main(parser.parse_args())
