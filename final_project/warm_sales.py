"""Re-rank warm assets using a sale more recent than the user's last buy."""
import json
import numpy as np
import pandas as pd

from cold_policy import load_sales
from specialists import ROOT, LOCAL, evaluate, labels, load, summary


def scores_for_sales(buys, sales, protocol):
    cutoff = protocol["cutoff"]
    keys = ["customerID", "ISIN"]
    sales = sales[sales.timestamp.lt(cutoff) & sales.ISIN.isin(protocol["eligible_assets"])]
    sold = sales.groupby(keys).timestamp.max()
    bought = buys[buys.ts.lt(cutoff)].groupby(keys).timestamp.max().reindex(sold.index)
    last = sold[bought.isna() | sold.gt(bought)]
    values = np.exp2(-(pd.Timestamp(cutoff)-pd.to_datetime(last)).dt.days/90)
    return {uid:group.droplevel(0).to_dict() for uid, group in values.groupby(level=0)}


def adjust(base, signals, weight):
    if weight == 0:
        return base
    result = {}
    for uid, old in base.items():
        signal = signals.get(uid)
        if not signal:
            result[uid] = old
            continue
        scores = {item:1/rank for rank,item in enumerate(old,1)}
        for item,value in signal.items():
            scores[item] = scores.get(item, 0.) + weight*value
        result[uid] = sorted(scores, key=lambda i:-scores[i])[:10]
    return result


def main():
    buys, _, _ = load()
    sales = load_sales()
    result = {}
    for name, path, file in [
        ("june","D0_full/starter_protocol.json","filtered_d0.csv"),
        ("september","baseline_full_2021-09-01/protocol.json","frozen_sept.csv"),
        ("december","baseline_full_2021-12-01/protocol.json","frozen_dec.csv")]:
        p = json.loads((ROOT/"hw3/outputs"/path).read_text())
        truth = labels(buys, p["eligible_assets"],p["cutoff"],p["end_exclusive"])
        base = pd.read_csv(LOCAL/file).sort_values("rank").groupby("user_id").ISIN.agg(list).to_dict()
        signals = scores_for_sales(buys,sales,p)
        weights = [0,.1,-.1,.2,-.2,.4,-.4] if name=="june" else {0,best}
        scores = {w:evaluate(adjust(base,signals,w),p["users"],truth) for w in weights}
        if name=="june":
            best = max(weights,key=lambda w:scores[w].mean())
        result[name] = dict(weight=best,grid={str(w):v.mean() for w,v in scores.items()},
                            metrics=summary(scores[0],scores[best],np.array([u in truth for u in p["users"]])))
        print(name,result[name],flush=True)
        (LOCAL/"sales_results.json").write_text(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
