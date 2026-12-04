"""Fit and select on pre-September histories; generate one official prediction file."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from fit import r, check_asset_features
from history import as_of, approved_profiles
from data import ndcg10
from check_rankings import validate

ROOT = r.ROOT
DATA = ROOT / "data/FAR-Trans"
OUT = ROOT / "final_project/fkn"
r.CACHE = OUT / "checkpoints"
LOCAL = ROOT / "final_project/local/fkn"
RELEASE = ROOT / "final_project/local/release/FAR_Trans_FKN_Final"
FINAL = "2021-09-01"
DISC = 1 / np.log2(np.arange(2, 12))
WEIGHTS = [0., .5, 1.]
ROUNDS = 250


def read_protocol():
    protocol_file = RELEASE / "protocol.json"
    frozen = json.loads((OUT / "evaluated.json").read_text(encoding="utf-8-sig"))
    if hashlib.sha256(protocol_file.read_bytes()).hexdigest() != frozen["protocol_sha256"]:
        raise ValueError("The protocol differs from the frozen FKN release")
    p = json.loads(protocol_file.read_text())
    roster = RELEASE/"users.txt"
    for path, digest in [(DATA/k,v) for k,v in p["source_sha256"].items()] + [(roster,p["users_sha256"])]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Hash mismatch for {path.name}")
    users = roster.read_text().splitlines()
    assert len(set(users)) == len(users) == p["users"] == 500 and p["cutoff"] == FINAL
    assert p["horizon_days"] == 60 and p["repeat_allowed"] and p["k"] == 10
    return p, users


def frame(data, date, official=None):
    end = date if official is not None else str((pd.Timestamp(date)+pd.Timedelta(days=60)).date())
    if end > FINAL:
        raise ValueError(f"Window ending {end} crosses the final cutoff")
    # Reuse deterministic monthly training features across the two fits.
    cache = LOCAL/f"train_{date}.pkl"
    if official is None and cache.exists():
        df = pd.read_pickle(cache)
        check_asset_features(df)
        return df
    monthly = dict(data, customers=approved_profiles(data["customers"], date))
    split, sg, df = r.build_frame(monthly, date, end,
        lambda sp, sg: sp.warm if official is None else official)
    check_asset_features(df)
    if official is not None:
        return df, split
    df["nrel"] = df.user.map({u:len(v) for u,v in split.truth.items()})
    df["asset_id"] = np.asarray(split.items)[df.item]

    # Empty-truth users contribute zero; keep their count in evaluation separately.
    tmp = cache.with_suffix(".tmp.pkl")
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(tmp)
    tmp.replace(cache)
    print("Built",date,len(df),flush=True)
    return df


def fit_models(data, cutoff, mode, specs):
    # Last complete two-month label window, followed by seven earlier monthly starts.
    dates = [(pd.Timestamp(cutoff)-pd.DateOffset(months=k)).strftime("%Y-%m-%d") for k in range(2,10)]
    parts = []
    cols = None
    for c in dates:
        f = frame(data,c)
        if cols is None:
            cols = r.feats_for(r.CONFIGS["rebuy_assetllm"],[x for x in f if x not in ("nrel","asset_id")])
        parts.append(f[cols+r.ASSET_TFIDF+["label","user","nrel"]].sort_values("user", kind="stable"))
    group = np.concatenate([part.groupby("user",sort=False).size().values for part in parts])
    table = pd.concat(parts,ignore_index=True)
    del parts
    params = json.loads((ROOT/"hw3/outputs/D0_full/run_manifest.json").read_text())["runtime"]["params"]
    for spec in specs:
        text, loss = spec.split("_")
        features = [c.replace("a_llm_", "a_tfidf_") if text=="tfidf" else c for c in cols]
        is_bin = loss == "binary"
        idcg = np.r_[0,DISC.cumsum()][np.minimum(table.nrel.values,10)]
        ds = lgb.Dataset(table[features], table.label, weight=1/idcg if is_bin else None,
                         group=None if is_bin else group, free_raw_data=True)
        model = lgb.train(dict(params,objective="binary" if is_bin else "lambdarank",
                               seed=42,num_threads=4,metric="None"),ds,ROUNDS)
        model.save_model(str(LOCAL/f"{mode}_{spec}.txt"))
        print("Fitted",mode,spec,flush=True)


def score(df,mode,spec):
    source = OUT/"checkpoints"/f"final_{spec}.txt" if mode=="saved" else LOCAL/f"{mode}_{spec}.txt"
    model = lgb.Booster(model_file=str(source))
    raw = model.predict(df[model.feature_name()],num_threads=4)
    return 1/pd.Series(raw,index=df.index).groupby(df.user).rank(method="first",ascending=False)


def rank(frame,scores):
    return frame.assign(pred=scores).sort_values("pred",ascending=False,kind="stable").groupby(
        "user",sort=False).head(10)


def incumbent_rank(df):
    models=[lgb.Booster(model_file=str(OUT/"checkpoints"/f"incumbent-{i}.txt")) for i in range(3)]
    raw=sum(m.predict(df[m.feature_name()],num_threads=4) for m in models)
    return 1/pd.Series(raw,index=df.index).groupby(df.user).rank(method="first",ascending=False)


def lock(data,reserved):
    cfg=json.loads((OUT/"development.json").read_text())
    w=cfg["binary_weight"]
    date=cfg["cutoff"]
    sp=r.make_split(data,date,cfg["end"])
    past=sp.past.query("transactionType=='Buy'").groupby("customerID").ISIN.agg(set)
    roster=set(past.index).intersection(data["customers"].loc[data["customers"].ts<date,"customerID"])-set(reserved)
    df=frame(data,date)
    df=df[df.user.isin(roster)]
    old=incumbent_rank(df)
    new=(1-w)*score(df,"dev","qwen_rank")+w*score(df,"dev","qwen_binary")
    new=1/new.groupby(df.user).rank(method="first",ascending=False)
    tested={}
    for f in WEIGHTS:
        recs=rank(df,(1-f)*old+f*new).groupby("user").item.agg(list)
        tested[f]=sum(ndcg10(items,sp.truth[u]) for u,items in recs.items())/len(roster)
    if abs(tested[0]-cfg["baseline_30day"])>1e-7 or abs(tested[1]-cfg["means"][f"qwen_{w}"])>1e-7:
        raise ValueError(f"Component replay differs from development scores: {tested}")
    mix=max(WEIGHTS,key=lambda f:tested[f])
    recs=rank(df,(1-mix)*old+mix*new).groupby("user").item.agg(list)
    uid=next(u for u in sorted(recs.index) if 1<=len(past[u])<=4)
    case=dict(user=uid,cutoff=date,end_exclusive=cfg["end"],prior_eligible_assets=sorted(past[uid]),
              future_buys=sorted(sp.items[i] for i in sp.truth[uid]),top_ten=[sp.items[i] for i in recs[uid]])
    (OUT/"anna_case.json").write_text(json.dumps(case,indent=2))
    cfg.update(model_blend={str(k):v for k,v in tested.items()},horizon_weight=mix,use_incumbent=(mix==0))
    (OUT/"development.json").write_text(json.dumps(cfg,indent=2))
    print("Locked development blend",tested,mix,flush=True)


def dev(data, reserved):
    date = "2021-06-01"
    split = r.make_split(data,date,"2021-07-31")
    tx = split.past.query("transactionType=='Buy'")
    roster = sorted((set(tx.customerID) & set(data["customers"].loc[data["customers"].ts < date,"customerID"]))-set(reserved))
    df = frame(data,date)
    df = df[df.user.isin(roster)].copy()
    specs = ["qwen_rank","qwen_binary","tfidf_rank","tfidf_binary"]
    fit_models(data,date,"dev",specs)
    model_scores = {s:score(df,"dev",s) for s in specs}
    outcomes = {}
    for text in ["qwen","tfidf"]:
        for w in WEIGHTS:
            top = rank(df,(1-w)*model_scores[text+"_rank"]+w*model_scores[text+"_binary"])
            by_user = top.groupby("user").item.agg(list)
            vals = pd.Series([ndcg10(by_user.get(u,[]),split.truth[u]) if u in split.truth else 0. for u in roster], index=roster)
            outcomes[(text,w)] = vals
    w = max(WEIGHTS,key=lambda w:outcomes[("qwen",w)].mean())
    vals = outcomes[("qwen",w)]
    ctrl = outcomes[("tfidf",w)]
    delta = (vals-ctrl).to_numpy()
    rng = np.random.default_rng(42)
    ci = np.quantile([rng.choice(delta,len(delta)).mean() for _ in range(3000)],[.025,.975])
    active = [u for u in roster if split.truth.get(u)]
    tops = rank(df,(1-w)*model_scores["qwen_rank"]+w*model_scores["qwen_binary"]).groupby("user").item.agg(list)
    fail = next((u for u in active if vals[u]==0 and u in tops),None)
    past = tx.groupby("customerID").ISIN.agg(set)
    diag = {}
    if fail:
        future = {split.items[i] for i in split.truth[fail]}
        cand = set(df.loc[df.user.eq(fail),"asset_id"])
        diag = dict(user=fail,prior=len(past[fail]),future=len(future),new=len(future-past[fail]),
                    retrieved=len(cand&future),hits=0)
    # Compare to the actual current pipeline, scored on exactly the same 60-day labels.
    old_file = ROOT/"final_project/local/filtered_d0.csv"
    old = None
    if old_file.exists():
        recs = pd.read_csv(old_file).sort_values("rank").groupby("user_id").ISIN.agg(list).to_dict()
        assert set(roster) <= recs.keys()
        old = np.mean([ndcg10([split.item_ix[i] for i in recs[u]],split.truth[u]) if u in split.truth else 0. for u in roster])
    else:
        ensemble = [lgb.Booster(model_file=str(OUT/"checkpoints"/f"incumbent-{i}.txt")) for i in range(3)]
        old_scores = sum(m.predict(df[m.feature_name()],num_threads=4) for m in ensemble)
        old_top = rank(df,old_scores).groupby("user").item.agg(list)
        old = np.mean([ndcg10(old_top.get(u,[]),split.truth[u]) if u in split.truth else 0. for u in roster])
    result = dict(cutoff=date,end="2021-07-31",users=len(roster),active=len(active),binary_weight=w,
                  means={f"{k[0]}_{k[1]}":v.mean() for k,v in outcomes.items()},baseline_30day=old,
                  selected_nonempty=vals[active].mean(),tfidf_nonempty=ctrl[active].mean(),
                  paired_ci=ci.tolist(),failure=diag, use_incumbent=old is not None and old>vals.mean())
    (OUT/"development.json").write_text(json.dumps(result,indent=2,default=lambda x:x.item()))
    print(result,flush=True)


def final(data,p,users,train=True,load_seconds=0):
    cfg=json.loads((OUT/"development.json").read_text())
    w=cfg["binary_weight"]
    specs=[s for s,use in [("qwen_rank",w<1),("qwen_binary",w>0)] if use]
    start=time.perf_counter()
    if train and not cfg["use_incumbent"]:
        fit_models(data,FINAL,"final",specs)
    train_seconds=time.perf_counter()-start
    t=time.perf_counter()
    df,sp=frame(data,FINAL,users)
    assert len(sp.items)==p["eligible_assets"]
    f=cfg["horizon_weight"]
    pred=(1-f)*incumbent_rank(df) if f<1 else 0
    if f>0:
        new=sum((w if s.endswith("binary") else 1-w)*score(df,"final" if train else "saved",s) for s in specs)
        pred=pred+f/new.groupby(df.user).rank(method="first",ascending=False)
    top=rank(df,pred).copy()
    top["ISIN"]=np.asarray(sp.items)[top.item]
    top["rank"]=top.groupby("user").cumcount()+1
    top["method"]="DimSum"
    csv=top.rename(columns={"user":"user_id"})[["method","user_id","rank","ISIN"]].sort_values(["user_id","rank"])
    tmp=LOCAL/"candidate_final.csv"
    csv.to_csv(tmp,index=False,lineterminator="\r\n")
    validate(tmp,dict(users=users,eligible_assets=sp.items,k=10),"DimSum")
    destination = LOCAL/"replay_predictions.csv"
    tmp.replace(destination)
    result=dict(new_training_seconds=train_seconds if train and not cfg["use_incumbent"] else 0.0,
                reused_fitted_ensemble=bool(cfg["use_incumbent"] or not train),
                generation_seconds_including_loading=load_seconds+time.perf_counter()-t,
                data_load_seconds=load_seconds,feature_and_scoring_seconds=time.perf_counter()-t,
                candidates_min=int(df.groupby("user").size().min()),fallbacks=0,invalid=0,
                official_file_sha256=hashlib.sha256(destination.read_bytes()).hexdigest())
    (LOCAL/"replay_runtime.json").write_text(json.dumps(result,indent=2))
    expected = json.loads((OUT/"evaluated.json").read_text(encoding="utf-8-sig"))["predictions_sha256"]
    if result["official_file_sha256"] != expected:
        raise ValueError(f"Valid rankings differ from the frozen predictions. Inspect {destination}. "
                         f"Expected {expected}, generated {result['official_file_sha256']}.")
    print(result,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["dev","lock","final","both","predict"])
    parser.add_argument("--release",type=Path,default=RELEASE)
    parser.add_argument("--data-dir",type=Path,default=DATA)
    args=parser.parse_args()
    RELEASE,DATA=args.release,args.data_dir
    LOCAL.mkdir(parents=True,exist_ok=True)
    p,users=read_protocol()
    t=time.perf_counter()
    data=as_of(r.load_raw(DATA),FINAL,"starter")
    load_seconds=time.perf_counter()-t
    print("Data load and pre-cutoff filtering seconds",load_seconds,flush=True)
    if args.phase in ("both","dev"):
        dev(data,users)
    if args.phase in ("both","lock"):
        lock(data,users)
    if args.phase in ("both","final","predict"):
        final(data,p,users,train=args.phase!="predict",load_seconds=load_seconds)

