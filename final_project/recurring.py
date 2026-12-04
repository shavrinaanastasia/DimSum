"""Test scheduled, fixed-amount buying as a warm-user signal on top of LambdaRank."""
import json
import numpy as np
import pandas as pd

from specialists import ROOT, LOCAL, evaluate, labels, load, summary
from warm_sales import adjust


def recurring(buys, protocol):
    cutoff = pd.Timestamp(protocol["cutoff"])
    recent = buys[buys.ts.lt(cutoff) & buys.ts.ge(cutoff-pd.Timedelta(days=545))
                  & buys.ISIN.isin(protocol["eligible_assets"])]
    keys = ["customerID", "ISIN"]
    # Daily sums handle purchases entered as several transactions on the same day.
    days = recent.groupby(keys+["ts"], as_index=False).totalValue.sum().sort_values("ts")
    tail = days.groupby(keys).tail(5).copy()
    tail["gap"] = tail.groupby(keys).ts.diff().dt.days
    info = tail.groupby(keys).agg(n=("ts","size"), last=("ts","max"), gap=("gap","median"),
                                  min_gap=("gap","min"), max_gap=("gap","max"),
                                  low=("totalValue","min"), high=("totalValue","max"))
    age = (cutoff-info["last"]).dt.days
    stable = ((info.n >= 3) & (info.gap.between(5,95)) &
              ((info.max_gap-info.min_gap) <= np.maximum(5,.25*info.gap)) &
              (info.low.gt(0)) & (info.high <= 1.08*info.low) &
              (age <= info.gap+5) & (info.gap-age < 30))
    confidence = (info.loc[stable,"n"]-1)/4
    return {u:g.droplevel(0).to_dict() for u,g in confidence.groupby(level=0)}


def main():
    buys,_,_ = load()
    results = {}
    for name, path, file in [
        ("june","D0_full/starter_protocol.json","filtered_d0.csv"),
        ("september","baseline_full_2021-09-01/protocol.json","frozen_sept.csv"),
        ("december","baseline_full_2021-12-01/protocol.json","frozen_dec.csv")]:
        p = json.loads((ROOT/"hw3/outputs"/path).read_text())
        truth = labels(buys,p["eligible_assets"],p["cutoff"],p["end_exclusive"])
        base = pd.read_csv(LOCAL/file).sort_values("rank").groupby("user_id").ISIN.agg(list).to_dict()
        signal = recurring(buys,p)
        weights = [0,.1,.25,.5,1.] if name=="june" else {0,best}
        scores = {w:evaluate(adjust(base, signal,w), p["users"],truth) for w in weights}
        if name=="june":
            best = max(weights,key=lambda w:scores[w].mean())
        results[name] = dict(weight=best, flagged=len(set(p["users"]) & signal.keys()),
                             grid={str(w):v.mean() for w,v in scores.items()},
                             metrics=summary(scores[0],scores[best],np.array([u in truth for u in p["users"]])))
        print(name,results[name],flush=True)
    (LOCAL/"recurring_results.json").write_text(json.dumps(results,indent=2))


if __name__ == "__main__":
    main()
