"""Fit the published June matched pair once, verify June, then score August before the official cutoff."""
import argparse
import gc
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


def training(f, digest, data):
    expected = json.loads((f.OUT / "matched_windows.json").read_bytes())
    parts = []
    for cutoff, end in f.r.windows("2021-06-01", 12):
        frame = f.frame(data, cutoff)
        split = f.r.make_split(data, cutoff, end)
        frame = frame[frame.user.isin(split.warm)].copy().sort_values("user", kind="stable")
        assert end <= "2021-06-01"
        assert expected[cutoff] == {"end": end, "rows": len(frame), "candidate_sha256": digest(frame)}
        frame["label"] = [int(i in split.truth[u]) for u, i in zip(frame.user, frame.item)]
        columns = f.r.feats_for(f.r.CONFIGS["rebuy_assetllm"], [c for c in frame if c not in ("asset_id", "nrel")])
        parts.append(frame[columns + f.r.ASSET_TFIDF + ["label", "user"]])
    return pd.concat(parts, ignore_index=True).sort_values("user", kind="stable"), columns


def heldout(f, data, cutoff, end, reserved):
    split = f.r.make_split(data, cutoff, end)
    known = set(data["customers"].loc[data["customers"].ts < cutoff, "customerID"])
    buyers = set(split.past.loc[split.past.transactionType.eq("Buy"), "customerID"])
    roster = sorted((known & buyers) - reserved)
    active = sorted(set(roster) & set(split.truth))
    if cutoff == "2021-06-01":
        frame = f.frame(data, cutoff)
        frame = frame[frame.user.isin(roster)].copy()
    else:
        # This branch of frame() builds as-of features for the supplied users without labels.
        frame, _ = f.frame(data, cutoff, official=active)
    assert set(frame.user) == set(active)
    return frame, roster, split.truth


def main(args):
    sys.path.insert(0, str(args.repo.resolve() / "final_project"))
    import fkn_run as f
    from fkn_ablation import candidate_digest
    from data import ndcg10

    f.DATA, f.RELEASE, f.LOCAL = args.data, args.release, args.cache
    _, official = f.read_protocol()
    data = f.as_of(f.r.load_raw(f.DATA), "2021-09-01", "starter")
    windows = [("2021-06-01", "2021-07-31"), ("2021-08-01", "2021-09-01")]
    held = {cut: heldout(f, data, cut, end, set(official)) for cut, end in windows}
    train, columns = training(f, candidate_digest, data)
    gc.collect()
    groups = train.groupby("user", sort=False).size()
    cfg = json.loads((f.ROOT / "hw3/outputs/D0_full/run_manifest.json").read_text())["runtime"]["params"]
    values = {cut: {} for cut in held}
    for kind in ("qwen", "tfidf"):
        features = [s.replace("a_llm_", "a_tfidf_") if kind == "tfidf" else s for s in columns]
        ds = lgb.Dataset(train[features], train.label, group=groups)
        scores = {cut: np.zeros(len(frame)) for cut, (frame, _, _) in held.items()}
        for seed in range(3):
            model = lgb.train(dict(cfg, seed=seed, num_threads=4), ds, 357)
            for cut, (frame, _, _) in held.items():
                scores[cut] += model.predict(frame[features], num_threads=4)
            print(kind, "seed", seed, flush=True)
        for cut, (frame, roster, truth) in held.items():
            ranked = f.rank(frame, scores[cut]).groupby("user").item.agg(list)
            values[cut][kind] = np.array([ndcg10(ranked[u], truth[u]) if u in ranked else 0. for u in roster])
        del ds, model
    result = {}
    for cut, end in windows:
        frame, roster, truth = held[cut]
        a, b = values[cut]["qwen"], values[cut]["tfidf"]
        differences = a - b
        rng = np.random.default_rng(42)
        ci = np.quantile([rng.choice(differences, len(differences)).mean() for _ in range(3000)], [.025, .975])
        result[cut] = {"end_exclusive": end, "users": len(roster), "buyers": len(set(roster) & set(truth)),
                       "candidate_rows": len(frame), "all_qwen": float(a.mean()), "all_tfidf": float(b.mean()),
                       "qwen_minus_tfidf": float(differences.mean()), "ci": ci.tolist()}
    june = result["2021-06-01"]
    archived = json.loads((f.OUT / "matched_control.json").read_bytes())
    assert len(train) == archived["rows"]
    np.testing.assert_allclose([june["all_qwen"], june["all_tfidf"], *june["ci"]],
                               [archived["all"]["qwen"], archived["all"]["tfidf"], *archived["ci"]],
                               atol=1e-12, rtol=0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("repo", "data", "release", "cache", "out"):
        parser.add_argument("--" + arg, required=True, type=Path)
    main(parser.parse_args())
