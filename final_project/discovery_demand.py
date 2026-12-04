"""Development-only purchase-discovery comparison. No official predictions or labels."""
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

import fkn_run as f
from data import ndcg10


def last_before(events, context):
    """One strict-prior context per event; transaction ID resolves within-day ties."""
    right = context.sort_values(["ts", "transactionID"]).drop_duplicates(["customerID", "ts"], keep="last")
    right = right.rename(columns={"ts":"previous_date", "ISIN":"anchor", "channel":"previous_channel"})
    return pd.merge_asof(events.sort_values("ts"), right[["customerID","previous_date","anchor","previous_channel"]],
                         by="customerID", left_on="ts", right_on="previous_date", allow_exact_matches=False)


def pair_values(frame, source, column, user_groups):
    pair = pd.MultiIndex.from_arrays([frame.user.map(user_groups),frame.asset_id])
    return source[column].reindex(pair).fillna(0).to_numpy()


def demand_features(split, frame):
    trades = split.past.sort_values(["ts","transactionID"])
    buy = trades[trades.transactionType.eq("Buy")]
    first = buy.drop_duplicates(["customerID","ISIN"]).copy()
    first["age"] = (split.cutoff-first.ts).dt.days
    first["mass"] = np.exp2(-first.age/90)
    extra = pd.DataFrame(index=frame.index)
    for days in [14,60,180]:
        counts = first[first.age <= days].groupby("ISIN").size()
        extra[f"first_buyers_{days}"] = frame.asset_id.map(counts).fillna(0)
    extra["discovery_share"] = extra.first_buyers_180 / (frame.pop180 + 1)
    median = first.groupby("ISIN").totalValue.median().clip(lower=0)
    spend = buy.groupby("customerID").totalValue.median().clip(lower=0)
    extra["ticket_gap"] = abs(np.log1p(frame.user.map(spend))-np.log1p(frame.asset_id.map(median)))
    for kind in ("Buy","Sell"):
        context = trades[trades.transactionType.eq(kind)]
        mapped = last_before(first,context)
        mapped = mapped[mapped.anchor.notna() & (mapped.anchor != mapped.ISIN)].copy()
        elapsed = (mapped.ts-mapped.previous_date).dt.days
        mapped["mass"] *= np.exp2(-elapsed/30)
        last = context.drop_duplicates("customerID",keep="last").set_index("customerID")
        extra[kind+"_age"] = (split.cutoff-frame.user.map(last.ts)).dt.days
        for group, column in [("anchor","ISIN"),("previous_channel","channel")]:
            counts = mapped.groupby([group,"ISIN"]).mass.sum().to_frame()
            total = counts.mass.groupby(level=0).sum()
            observed = pair_values(frame, counts, "mass", last[column])
            expected = frame.asset_id.map(mapped.groupby("ISIN").mass.sum()).fillna(0) / max(mapped.mass.sum(), 1.)
            exposure = frame.user.map(last[column]).map(total).fillna(0)
            extra[kind+"_"+group+"_prob"] = (observed + 20*expected)/(exposure+20)
    return extra.astype("float32")


def predict_slots(frame, baseline, specialist, weight):
    """Assign discovery scores only to slots occupied by previously unseen assets."""
    ordered = frame.assign(original=baseline).sort_values("original",ascending=False,kind="stable")
    new = frame[frame.n_buy.eq(0)]
    base_rank = baseline.loc[new.index].groupby(new.user).rank(method="first",ascending=False)
    learned_rank = pd.Series(specialist,index=new.index).groupby(new.user).rank(method="first",ascending=False)
    mix = (1-weight)/base_rank + weight/learned_rank
    discoveries = new.assign(score=mix).sort_values("score",ascending=False,kind="stable").groupby("user").item.agg(list)
    result = {}
    for uid, g in ordered.groupby("user",sort=False):
        top = g.iloc[:10]
        old = top.item.to_numpy(copy=True)
        slots = top.n_buy.eq(0).to_numpy()
        if slots.any():
            old[slots] = discoveries[uid][:slots.sum()]
        assert len(set(old))==10
        result[uid] = old
    return result


def paired(a,b):
    delta = a-b
    rng = np.random.default_rng(42)
    ci = np.quantile([rng.choice(delta,len(delta)).mean() for _ in range(3000)],[.025,.975])
    return {"difference":float(delta.mean()),"interval":ci.tolist()}


def main():
    start = time.perf_counter()
    _, reserved = f.read_protocol()
    data = f.as_of(f.r.load_raw(f.DATA), f.FINAL, "starter")
    frames = []
    for date in pd.date_range("2020-09-01","2021-04-01",freq="MS"):
        c = str(date.date())
        end = str((date+pd.Timedelta(days=60)).date())
        assert end <= "2021-06-01"
        sp = f.r.make_split(data,c,end)
        df = f.frame(data,c)
        new = df[df.n_buy.eq(0) & ~df.user.isin(reserved)].copy()
        cols = f.r.feats_for(f.r.CONFIGS["rebuy_assetllm"],[x for x in df if x not in ("nrel","asset_id")])
        extra = demand_features(sp,new)
        features = cols+extra.columns.tolist()
        x = pd.concat([new[cols+["label","nrel"]],extra],axis=1)
        frames.append(x)
    train = pd.concat(frames,ignore_index=True)
    del frames
    y = train.label
    idcg = np.r_[0,f.DISC.cumsum()][np.minimum(train.nrel.to_numpy(),10)]
    params = dict(objective="binary", learning_rate=.04,num_leaves=23,min_data_in_leaf=75,
                  feature_fraction=.8,verbosity=-1,num_threads=4,seed=42)
    models = {}
    for name, cols_used in [("base",cols),("demand",features)]:
        models[name] = lgb.train(params,lgb.Dataset(train[cols_used],y,weight=1/idcg),160)
    del train
    result = {}
    for c,end in [("2021-06-01","2021-07-01"),("2021-07-01","2021-08-30")]:
        sp = f.r.make_split(data,c,end)
        df = f.frame(data,c)
        known = set(data["customers"].loc[data["customers"].ts<c,"customerID"])
        seen = sp.past.query("transactionType=='Buy'").groupby("customerID").ISIN.agg(set)
        roster = sorted(known & set(seen.index)-set(reserved))
        active = sorted(set(roster)&sp.truth.keys())
        df = df[df.user.isin(active)].copy()
        assert set(active)==set(df.user)
        incumbent = f.incumbent_rank(df)
        new = df[df.n_buy.eq(0)]
        enriched = pd.concat([new,demand_features(sp,new)],axis=1)
        hold = c=="2021-07-01"
        scores = {}
        all_new = np.array([u in sp.truth and seen[u].isdisjoint(sp.items[i] for i in sp.truth[u]) for u in roster])
        cnt = np.zeros(len(roster))
        incumbent_lists = f.rank(df,incumbent).groupby("user").item.agg(list)
        for j,uid in enumerate(roster):
            if uid in sp.truth:
                cnt[j] = ndcg10(incumbent_lists[uid],sp.truth[uid])
        scores["incumbent"] = cnt
        weights = [chosen_weight] if hold else [.25,.5,.75,1.]
        for name,model in models.items():
            preds = model.predict(enriched[model.feature_name()],num_threads=4)
            for w in weights:
                ranked = predict_slots(df,incumbent,preds,w)
                scores[f"{name}_{w}"] = np.array([ndcg10(ranked[u],sp.truth[u]) if u in sp.truth else 0. for u in roster])
        if not hold:
            chosen_weight = max(weights,key=lambda w:scores[f"demand_{w}"].mean())
        chosen = scores[f"demand_{chosen_weight}"]
        base = scores[f"base_{chosen_weight}"]
        result[c] = {"end_exclusive":end,"roster":len(roster),"active":len(active),"all_new":int(all_new.sum()),
                     "weight":chosen_weight,"all_user_ndcg":{k:v.mean() for k,v in scores.items()},
                     "paired_incumbent":paired(chosen,cnt),"paired_base":paired(chosen,base),
                     "all_new_means":{"incumbent":cnt[all_new].mean(),"demand":chosen[all_new].mean()}}
        print(c,result[c],flush=True)
    result["seconds"]=time.perf_counter()-start
    (f.ROOT/"final_project/local/discovery_demand.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
