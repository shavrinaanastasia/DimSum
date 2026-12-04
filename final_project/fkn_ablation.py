"""Reproduce the selected three-seed June fit and its matched developmental text ablation."""
import argparse
import hashlib
import json
import time
import lightgbm as lgb
import numpy as np
import pandas as pd

import fkn_run as f
from data import ndcg10


def candidate_digest(df):
    pairs = df.sort_values("user", kind="stable")[["user", "asset_id"]]
    h = hashlib.sha256()
    for user, asset in pairs.itertuples(index=False, name=None):
        h.update(f"{user}\t{asset}\n".encode("utf-8"))
    return h.hexdigest()


def main(check_windows=False):
    t0=time.perf_counter()
    _,reserved=f.read_protocol()
    d=f.as_of(f.r.load_raw(f.DATA),f.FINAL,"starter")
    parts=[]
    cols=None
    expected = json.loads((f.OUT/"matched_windows.json").read_text())
    for c,end in f.r.windows("2021-06-01",12):
        df=f.frame(d,c)
        sp=f.r.make_split(d,c,end)
        df=df[df.user.isin(sp.warm)].copy().sort_values("user",kind="stable")
        observed = {"end": end, "rows": len(df), "candidate_sha256": candidate_digest(df)}
        if observed != expected[c]:
            raise ValueError(f"Historical candidates differ at {c}. Expected {expected[c]}, observed {observed}")
        if check_windows:
            print(c, observed, flush=True)
            continue
        df["label"]=[int(i in sp.truth[u]) for u,i in zip(df.user,df.item)]
        if cols is None:
            cols=f.r.feats_for(f.r.CONFIGS["rebuy_assetllm"],[c for c in df if c not in ("asset_id","nrel")])
        parts.append(df[cols+f.r.ASSET_TFIDF+["label","user"]])
    if check_windows:
        return
    train=pd.concat(parts,ignore_index=True).sort_values("user",kind="stable")
    del parts
    prep=time.perf_counter()-t0
    group=train.groupby("user",sort=False).size()
    cfg=json.loads((f.ROOT/"hw3/outputs/D0_full/run_manifest.json").read_text())["runtime"]
    held=f.frame(d,"2021-06-01")
    sp=f.r.make_split(d,"2021-06-01","2021-07-31")
    roster=sorted((set(sp.past.query("transactionType=='Buy'").customerID)&set(d['customers'].loc[d['customers'].ts<'2021-06-01','customerID']))-set(reserved))
    held=held[held.user.isin(roster)]
    vals={}
    times={}
    for kind in ("qwen","tfidf"):
        features=[s.replace("a_llm_","a_tfidf_") if kind=="tfidf" else s for s in cols]
        scores=np.zeros(len(held))
        ds=lgb.Dataset(train[features],train.label,group=group,free_raw_data=False)
        t=time.perf_counter()
        for seed in range(3):
            m=lgb.train(dict(cfg["params"],seed=seed,num_threads=4),ds,357)
            scores+=m.predict(held[features],num_threads=4)
            print(kind,seed,flush=True)
        times[kind]=time.perf_counter()-t
        rank=f.rank(held,scores).groupby("user").item.agg(list)
        vals[kind]=np.array([ndcg10(rank[u],sp.truth[u]) if u in rank else 0. for u in roster])
    delta=vals["qwen"]-vals["tfidf"]
    rng=np.random.default_rng(42)
    ci=np.quantile([rng.choice(delta,len(delta)).mean() for _ in range(3000)],[.025,.975])
    active=sum(u in sp.truth for u in roster)
    result=dict(users=len(roster),active=active,all={k:v.mean() for k,v in vals.items()},
                nonempty={k:v.sum()/active for k,v in vals.items()},delta=delta.mean(),ci=ci.tolist(),
                prep_seconds=prep,fit_and_dev_scoring_seconds=times,rows=len(train))
    (f.OUT/"matched_control.json").write_text(json.dumps(result,indent=2))
    print(result,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-windows", action="store_true", help="Check all historical candidate fingerprints without fitting")
    main(parser.parse_args().check_windows)
