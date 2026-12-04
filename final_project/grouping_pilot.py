"""Development pilot: change only the LambdaRank query definition."""
import argparse
import hashlib
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from fit import r
from new_asset import transition_feature


def export_scores(scores, users, full_validation):
    directory = r.ROOT / "final_project/local"
    directory.mkdir(parents=True, exist_ok=True)
    sample = "full" if full_validation else "pilot"
    pd.DataFrame(scores, index=pd.Index(users, name="user")).to_csv(directory / f"grouping_{sample}.csv")


def sample(uid):
    return hashlib.sha256(uid.encode()).digest()[0] < 64


def main(full_validation=False):
    cutoff = "2021-06-01"
    reference = r.ROOT / "hw3/outputs/D0_full/run_manifest.json"
    params = json.loads(reference.read_text())["runtime"]["params"]
    frames = []
    raw = r.load_raw(r.ROOT / "data/FAR-Trans")
    for c, e in r.windows(cutoff, 12):
        snapshot = r.inv_for(c, cutoff) or "noinv"
        frame = pd.read_pickle(r.CACHE / "frames" / f"v1_{c}_{e}_{snapshot}.pkl")
        if not frames:
            features = r.feats_for(r.CONFIGS["main"], frame.columns)
        elif not full_validation:
            roster = [uid for uid in frame.user.unique() if sample(uid)]
            frame = frame.loc[frame.user.isin(roster)]
        short = frame[features + ["label", "user"]].assign(window=c)
        if not full_validation:
            short["new_transition"] = transition_feature(raw, r.make_split(raw, c, e), frame)
        frames.append(short)
    valid, train = frames[0], pd.concat(frames[1:], ignore_index=True)
    discounts = 1 / np.log2(np.arange(2, 12))
    split = r.make_split(raw, "2021-05-01", "2021-05-31")
    scores = {}
    variants = [("legacy", ["user"]), ("user-window", ["window", "user"])]
    if not full_validation:
        variants.append(("user-window+transition", ["window", "user"]))
    for name, keys in variants:
        columns = features + (["new_transition"] if name.endswith("+transition") else [])
        ordered = train.sort_values(keys, kind="stable")
        groups = ordered.groupby(keys, sort=False).size()
        model = lgb.train(dict(params, num_threads=4), lgb.Dataset(
            ordered[columns], ordered.label, group=groups), 357 if full_validation else 100)
        pred = valid.assign(score=model.predict(valid[columns]))
        values = []
        for uid, rows in pred.groupby("user", sort=True):
            rel = rows.sort_values("score", ascending=False, kind="stable").label.values[:10]
            values.append(float(rel @ discounts[:len(rel)] / discounts[:len(split.truth[uid])].sum()))
        scores[name] = np.array(values)
        print(name, "queries", len(groups), "users", len(values), "mean", np.mean(values), flush=True)
    export_scores(scores, sorted(valid.user.unique()), full_validation)
    diff = scores["user-window"] - scores["legacy"]
    rng = np.random.default_rng(42)
    ci = np.quantile([rng.choice(diff, len(diff)).mean() for _ in range(5000)], [.025,.975])
    print("paired difference", diff.mean(), "95% interval", ci)
    if full_validation:
        return
    delta = scores["user-window+transition"] - scores["user-window"]
    ci = np.quantile([rng.choice(delta, len(delta)).mean() for _ in range(5000)], [.025,.975])
    print("transition increment", delta.mean(), "95% interval", ci)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-validation", action="store_true")
    main(parser.parse_args().full_validation)
