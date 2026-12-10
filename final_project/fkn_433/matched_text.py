"""Replay the three-seed development ablation with alternate text features inside LambdaRank."""
import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path
from statistics import NormalDist

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

from review_checks import HERE, WEIGHTS_SHA256, bm25_scores, frozen, mean_interval, sentence_vectors
from fkn_ablation import candidate_digest
from data import ndcg10
from review_temporal import heldout
from fkn_lora_cache import REVISION

WINDOWS = [("2021-06-01", "2021-07-31"), ("2021-08-01", "2021-09-01")]
ARMS = ("qwen", "tfidf", "minilm", "bm25", "mean")
REPLAY = "last_replay"


def extra_columns(frame, split, kind, representation):
    """Derive three matched profile, self-excluded maximum, and profile-rank features."""
    users = frame.user.unique()
    uix = {u: i for i, u in enumerate(users)}
    buys = split.past.loc[split.past.transactionType.eq("Buy") & split.past.customerID.isin(uix)]
    age = (split.cutoff - buys.ts).dt.days.to_numpy(dtype=np.float32)
    weights = np.zeros((len(users), len(split.items)), dtype=np.float32)
    np.add.at(weights, (buys.customerID.map(uix), buys.ISIN.map(split.item_ix)), .5 ** (age / 365))
    profiles = weights @ representation
    if kind == "bm25":
        pairwise = representation
    else:
        profiles /= np.maximum(np.linalg.norm(profiles, axis=1, keepdims=True), 1e-9)
        profiles = profiles @ representation.T
        pairwise = representation @ representation.T
    columns = {name: np.empty(len(frame), np.float32) for name in frozen.r.ASSET_LLM}
    for user, rows in frame.groupby("user", sort=False).indices.items():
        idx = uix[user]
        items = frame.item.to_numpy()[rows]
        past = np.flatnonzero(weights[idx])
        sim = pairwise[np.ix_(past, items)].copy()
        sim[past[:, None] == items[None, :]] = -np.inf
        maximum = sim.max(axis=0) if len(past) else np.full(len(items), -np.inf)
        columns["a_llm_prof"][rows] = profiles[idx, items]
        columns["a_llm_max"][rows] = np.where(np.isfinite(maximum), maximum, 0)
        columns["a_llm_prof_rank"][rows] = (-profiles[idx]).argsort().argsort()[items]
    return columns


def materialize(frame, split, columns, arm, tokenizer, model, vectors):
    result = frame[columns].copy()
    if arm == "tfidf":
        for name in frozen.r.ASSET_LLM:
            result[name] = frame[name.replace("a_llm_", "a_tfidf_")].to_numpy()
    elif arm != "qwen":
        texts = [frozen.r.asset_text(row) for _, row in split.assets.iterrows()]
        if arm == "minilm":
            matrix = sentence_vectors(texts, tokenizer, model, vectors)
        elif arm in ("mean", REPLAY):
            matrix = np.stack([vectors[t] for t in texts])
        else:
            matrix = bm25_scores(texts, np.eye(len(texts), dtype=np.float32))
        for name, values in extra_columns(frame, split, arm, matrix).items():
            result[name] = values
    return result


def evaluate(frame, scores, roster, truth):
    ranked = frozen.rank(frame, scores).groupby("user").item.agg(list)
    return np.array([ndcg10(ranked[u], truth[u]) if u in ranked else 0. for u in roster])


def fit_arm(args, data, held, arm):
    tokenizer, model, vectors = None, None, {}
    if arm == "minilm":
        if hashlib.sha256((args.minilm / "model.safetensors").read_bytes()).hexdigest() != WEIGHTS_SHA256:
            raise ValueError("Unexpected MiniLM checkpoint")
        tokenizer = AutoTokenizer.from_pretrained(args.minilm, local_files_only=True)
        model = AutoModel.from_pretrained(args.minilm, local_files_only=True).eval()
    elif arm in ("mean", REPLAY):
        with np.load(args.pool) as a:
            assert str(a["revision"]) == REVISION and float(a["min_last_token_cosine"]) > .999
            array = a["last" if arm == REPLAY else "vectors"]
            if not np.isfinite(array).all():
                raise ValueError(f"Nonfinite token pooling features for {arm}")
            vectors = dict(zip(a["texts"], array))
    expected = json.loads((frozen.OUT / "matched_windows.json").read_bytes())
    parts = []
    for date, end in frozen.r.windows("2021-06-01", 12):
        split = frozen.r.make_split(data, date, end)
        frame = frozen.frame(data, date)
        frame = frame[frame.user.isin(split.warm)].sort_values("user", kind="stable")
        assert end <= "2021-06-01" and expected[date] == {
            "end": end, "rows": len(frame), "candidate_sha256": candidate_digest(frame)}
        cols = frozen.r.feats_for(frozen.r.CONFIGS["rebuy_assetllm"], [c for c in frame if c not in ("asset_id","nrel")])
        features = materialize(frame, split, cols, arm, tokenizer, model, vectors)
        features["user"] = frame.user
        features["label"] = [int(i in split.truth[u]) for u, i in zip(frame.user, frame.item)]
        parts.append(features)
    train = pd.concat(parts, ignore_index=True).sort_values("user", kind="stable")
    del parts, features, frame
    gc.collect()
    assert len(train) == 1622685
    evaluation = {}
    for cutoff, end in WINDOWS:
        split = frozen.r.make_split(data, cutoff, end)
        evaluation[cutoff] = materialize(held[cutoff][0], split, cols, arm, tokenizer, model, vectors)
    ds = lgb.Dataset(train[cols], train.label, group=train.groupby("user", sort=False).size())
    scores = {c: np.zeros(len(x)) for c,x in evaluation.items()}
    seed_means = {c: [] for c in held}
    params = json.loads((frozen.ROOT / "hw3/outputs/D0_full/run_manifest.json").read_bytes())["runtime"]["params"]
    for seed in range(3):
        booster = lgb.train(dict(params, seed=seed, num_threads=4), ds, 357)
        for c, (frame, roster, truth) in held.items():
            single = booster.predict(evaluation[c], num_threads=4)
            scores[c] += single
            seed_means[c].append(evaluate(frame, single, roster, truth).mean())
        print(arm, "finished seed", seed, flush=True)
    for c, (frame, roster, truth) in held.items():
        values = evaluate(frame, scores[c], roster, truth)
        if arm in ("qwen","tfidf"):
            archive = json.loads((frozen.OUT / "post_review/temporal_check.json").read_bytes())
            np.testing.assert_allclose(values.mean(), archive[c]["all_"+arm], rtol=0, atol=1e-12)
        np.savez(args.work / f"{arm}_{c}.npz", roster=roster, scores=values, seed_means=seed_means[c])


def report(args):
    result = {}
    history = frozen.as_of(frozen.r.load_raw(args.data_dir), "2021-09-01", "starter")
    for date, end in WINDOWS:
        with np.load(args.work / f"qwen_{date}.npz") as source:
            roster, base = source["roster"], source["scores"]
        rows = {}
        for arm in ARMS:
            with np.load(args.work / f"{arm}_{date}.npz") as source:
                np.testing.assert_array_equal(source["roster"], roster)
                score = source["scores"]
                diff = score - base
                rows[arm] = {"all": score.mean(), "single_seed_means": source["seed_means"].tolist(),
                             "minus_last": diff.mean(), "adjusted_ci": mean_interval(diff, .05/8)}
        with np.load(args.work / f"{REPLAY}_{date}.npz") as last, np.load(args.work / f"mean_{date}.npz") as pooled:
            np.testing.assert_array_equal(last["roster"], roster)
            np.testing.assert_array_equal(pooled["roster"], roster)
            delta = pooled["scores"] - last["scores"]
            same_path = {"last": last["scores"].mean(), "mean": pooled["scores"].mean(),
                         "last_single_seed_means": last["seed_means"].tolist(),
                         "last_minus_archived": (last["scores"] - base).mean(),
                         "mean_minus_last": delta.mean(), "adjusted_ci": mean_interval(delta, .05/2)}
        split = frozen.r.make_split(history, date, end)
        distinct = split.past.loc[split.past.transactionType.eq("Buy")].groupby("customerID").ISIN.nunique()
        history_sizes = distinct.reindex(roster)
        if history_sizes.isna().any():
            raise ValueError("Unexpected missing history for a warm development investor")
        in_group = history_sizes.between(2, 4).to_numpy()
        has_target = np.array([bool(split.truth.get(user)) for user in roster])
        with np.load(args.work / f"tfidf_{date}.npz") as lexical:
            delta = base - lexical["scores"]
            if np.any(base[~has_target]) or np.any(lexical["scores"][~has_target]):
                raise ValueError("An investor without a target received a nonzero score")
        benefit = delta[in_group]
        standard_error = delta.std(ddof=1) / np.sqrt(len(delta))
        normal = NormalDist()
        sensitivity = {
            "buyers": int(has_target.sum()),
            "buyer_qwen_minus_char": delta[has_target].mean(),
            "all_user_paired_se": standard_error,
            "all_user_mde_80pct_two_sided_05": (normal.inv_cdf(.975) + normal.inv_cdf(.8)) * standard_error,
        }
        subgroup = {"users": len(benefit), "better": int((benefit > 0).sum()),
                    "worse": int((benefit < 0).sum()), "qwen_minus_char": benefit.mean(),
                    "paired_ci": mean_interval(benefit)}
        result[date] = {"users": len(roster), "end_exclusive": end, "arms": rows,
                        "paired_pooling": same_path, "history_2_to_4": subgroup,
                        "primary_contrast_sensitivity": sensitivity}
    with np.load(args.pool) as pool:
        cosine = float(pool["min_last_token_cosine"])
    record = {"windows": result, "training_rows": 1622685, "monthly_training_windows": 12,
              "rounds": 357, "seeds": [0, 1, 2], "min_last_token_replay_cosine": cosine,
              "paired_resamples": 10000, "familywise_alpha": .05, "contrast_count": 8}
    args.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir","frame-cache","work","minilm","pool"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=(*ARMS, REPLAY), default=(*ARMS, REPLAY))
    parser.add_argument("--report", action="store_true", help="Summarise the five completed arms")
    parser.add_argument("--out", type=Path, default=HERE / "matched_text.json")
    args = parser.parse_args()
    args.work.mkdir(exist_ok=True, parents=True)
    if args.report:
        report(args)
        sys.exit(0)
    torch.set_num_threads(4)
    frozen.LOCAL = args.frame_cache
    data = frozen.as_of(frozen.r.load_raw(args.data_dir), "2021-09-01", "starter")
    excluded = set(pd.read_csv(frozen.OUT / "predictions.csv", usecols=["user_id"], dtype=str).user_id)
    assert len(excluded) == 500
    held = {c: heldout(frozen, data, c, e, excluded) for c,e in WINDOWS}
    for arm in args.arms:
        fit_arm(args, data, held, arm)
        gc.collect()
