"""Matched historical pilot of binary relevance with inverse-IDCG query weights."""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from fit import r
from grouping_pilot import sample
from data import ndcg10

DISC = 1 / np.log2(np.arange(2, 12))


def frame_at(c, end):
    snapshot = r.inv_for(c, max(c, "2021-06-01")) or "noinv"
    return pd.read_pickle(r.CACHE / "frames" / f"v1_{c}_{end}_{snapshot}.pkl")


def main():
    raw = r.load_raw(r.ROOT / "data/FAR-Trans")
    reference = r.ROOT / "hw3/outputs/D0_full/run_manifest.json"
    params = json.loads(reference.read_text())["runtime"]["params"]
    params.update(num_threads=4, seed=0)
    train = []
    for c, end in r.windows("2021-05-01", 12):
        frame = frame_at(c, end)
        features = r.feats_for(r.CONFIGS["rebuy_assetllm"], frame.columns)
        roster = [uid for uid in frame.user.unique() if sample(uid)]
        part = frame.loc[frame.user.isin(roster), features + ["user", "label"]].copy()
        truth = r.make_split(raw,c,end).truth
        part["weight"] = part.user.map({uid:1/DISC[:len(truth[uid])].sum() for uid in roster})
        train.append(part)
    train = pd.concat(train, ignore_index=True).sort_values("user",kind="stable")
    groups = train.groupby("user",sort=False).size()
    models = {}
    for name in ("lambdarank", "weighted_binary"):
        binary = name == "weighted_binary"
        data = lgb.Dataset(train[features], train.label, group=None if binary else groups,
                           weight=train.weight if binary else None)
        models[name] = lgb.train(dict(params, objective="binary" if binary else "lambdarank",
                                      metric="None"), data, 150)
    result = {}
    for c,end in [("2021-05-01","2021-05-31"),("2021-06-01","2021-07-01"),
                  ("2021-09-01","2021-10-01"),("2021-12-01","2021-12-31")]:
        frame = frame_at(c,end)
        truth = r.make_split(raw,c,end).truth
        ranks = {}
        for name, model in models.items():
            scores = model.predict(frame[features],num_threads=4)
            ranks[name] = pd.Series(scores,index=frame.index).groupby(frame.user).rank(ascending=False,method="first")
        weights = [0,.25,.5,1] if not result else sorted({0,chosen,1})
        outcomes = {}
        for weight in weights:
            rr = (1-weight)/ranks["lambdarank"] + weight/ranks["weighted_binary"]
            top = frame.assign(rr=rr).sort_values("rr",ascending=False,kind="stable").groupby("user").head(10)
            outcomes[weight] = top.groupby("user")[["item"]].apply(
                lambda g:ndcg10(g.item.tolist(), truth[g.name])).sort_index().to_numpy()
        if not result:
            chosen = max(weights,key=lambda w:outcomes[w].mean())
        delta = outcomes[chosen] - outcomes[0]
        rng = np.random.default_rng(42)
        ci = np.quantile([rng.choice(delta,len(delta)).mean() for _ in range(3000)], [.025,.975])
        result[c] = dict(users=len(delta), means={str(w):v.mean() for w,v in outcomes.items()},
                         selected=chosen,delta=delta.mean(),ci=ci.tolist())
        print(c,result[c],flush=True)
    (r.ROOT/"final_project/local/objective_pilot.json").write_text(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()



