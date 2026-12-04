"""Walk-forward update of the warm ranker, evaluated before the official cutoff."""
import json
import argparse
import time
import numpy as np
import pandas as pd
import lightgbm as lgb

import fkn_run as f
from data import ndcg10
from discovery_demand import paired


def fit_latest(data, cutoff, cols, seeds):
    parts = []
    for c,end in f.r.windows(cutoff,12):
        assert end <= cutoff
        past = f.frame(data,c)
        split = f.r.make_split(data,c,end)
        rows = past.loc[past.user.isin(split.warm),cols+["user","item"]].copy()
        rows["label"] = [int(i in split.truth[u]) for u,i in zip(rows.user,rows.item)]
        parts.append(rows)
    train = pd.concat(parts,ignore_index=True).sort_values("user",kind="stable")
    del parts
    groups = train.groupby("user",sort=False).size().to_numpy()
    params = json.loads((f.ROOT/"hw3/outputs/D0_full/run_manifest.json").read_text())["runtime"]["params"]
    models=[]
    for seed in seeds:
        dataset=lgb.Dataset(train[cols],train.label,group=groups)
        models.append(lgb.train(dict(params,seed=seed,num_threads=4),dataset,357))
        output=f.ROOT/"final_project/local/rolling"/cutoff
        output.mkdir(parents=True,exist_ok=True)
        models[-1].save_model(str(output/f"model-{seed}.txt"))
        print("Fitted",cutoff,"seed",seed,flush=True)
    return models


def main(full,reuse):
    _,reserved = f.read_protocol()
    data = f.as_of(f.r.load_raw(f.DATA),f.FINAL,"starter")
    model = lgb.Booster(model_file=str(f.OUT/"checkpoints/incumbent-0.txt"))
    cols = model.feature_name()
    report = {}
    for cutoff,ends in [("2021-07-01",["2021-07-31","2021-08-30"]),("2021-08-01",["2021-08-31"])]:
        start = time.perf_counter()
        seeds=range(3) if full else [0]
        paths=[f.ROOT/"final_project/local/rolling"/cutoff/f"model-{i}.txt" for i in seeds]
        if reuse and all(path.is_file() for path in paths):
            fresh=[lgb.Booster(model_file=str(path)) for path in paths]
        else:
            fresh=fit_latest(data,cutoff,cols,seeds)
        if cutoff=="2021-07-01":
            candidates = f.frame(data,cutoff)
        else:
            inputs = dict(data,customers=f.approved_profiles(data["customers"],cutoff))
            _,_,candidates = f.r.build_frame(inputs,cutoff,ends[-1],lambda sp,sg:sp.warm)
        for end in ends:
            sp = f.r.make_split(data,cutoff,end)
            known = set(data["customers"].loc[data["customers"].ts<cutoff,"customerID"])
            roster = sorted((known & set(sp.past.loc[sp.past.transactionType.eq("Buy"),"customerID"]))-set(reserved))
            active = set(roster)&sp.truth.keys()
            df = candidates[candidates.user.isin(active)]
            assert set(df.user)==active
            old_rank = f.incumbent_rank(df)
            def rr(m):
                raw = pd.Series(m.predict(df[cols],num_threads=4),index=df.index)
                return 1/raw.groupby(df.user).rank(method="first",ascending=False)
            recent_rank = rr(fresh[0])
            values = {}
            variants = dict(incumbent=old_rank,old_seed0=rr(model),rolling_seed0=recent_rank,
                            equal_blend=.5*(recent_rank+old_rank))
            if full:
                variants["rolling_three_seeds"] = sum(m.predict(df[cols],num_threads=4) for m in fresh)
            for label,scores in variants.items():
                ordered = f.rank(df,scores).groupby("user").item.agg(list)
                values[label] = np.array([ndcg10(ordered[u],sp.truth[u]) if u in active else 0. for u in roster])
            row = dict(users=len(roster),active=len(active),all_user={k:v.mean() for k,v in values.items()},
                       blend_vs_incumbent=paired(values["equal_blend"],values["incumbent"]),
                       rolling_vs_old_seed0=paired(values["rolling_seed0"],values["old_seed0"]))
            if full:
                row["rolling_vs_incumbent"] = paired(values["rolling_three_seeds"],values["incumbent"])
            report[f"{cutoff} to {end}"] = row
            print(cutoff,end,row,flush=True)
        print("Elapsed seconds",time.perf_counter()-start,flush=True)
        name = "rolling_ensemble" if full else "rolling_update"
        (f.ROOT/"final_project/local"/(name+".json")).write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full",action="store_true",help="Match the incumbent's three random seeds")
    parser.add_argument("--reuse",action="store_true",help="Read previously fitted monthly checkpoint sets")
    args=parser.parse_args()
    main(args.full,args.reuse)
