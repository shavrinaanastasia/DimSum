"""Fill the incumbent's discovery slots from the entire eligible catalogue."""
import json
import lightgbm as lgb
import numpy as np
import pandas as pd

from specialists import BLOCK, ROOT, LOCAL, evaluate, labels, load, prepare, summary


def fill(snap, base, weights, models):
    new_model = lgb.Booster(model_file=str(models/"specialist-0.txt"))
    ranks = {w:{} for w in weights}
    ids = list(base)
    for pos in range(0,len(ids),BLOCK):
        block = ids[pos:pos+BLOCK]
        x, seen = snap.features(block)
        unseen = ~seen
        scores = np.full(seen.shape,-np.inf)
        if unseen.any():
            scores[unseen] = new_model.predict(x[unseen],num_threads=4)
        for j, uid in enumerate(block):
            old = snap.items.get_indexer(base[uid])
            slots = np.flatnonzero(unseen[j,old])
            candidates = np.flatnonzero(unseen[j])
            order = candidates[np.argsort(-scores[j,candidates],kind="stable")]
            prior = np.zeros(len(snap.items))
            prior[old[slots]] = 1/np.arange(1,len(slots)+1)
            specialist = np.zeros_like(prior)
            specialist[order] = 1/np.arange(1,len(order)+1)
            for w in weights:
                revised = old.copy()
                ranking = (1-w)*prior[candidates]+w*specialist[candidates]
                revised[slots] = candidates[np.argsort(-ranking,kind="stable")[:len(slots)]]
                ranks[w][uid] = snap.items[revised].tolist()
    return ranks


def main():
    data = load()
    results = {}
    for name,path,file in [
        ("june","D0_full/starter_protocol.json","filtered_d0.csv"),
        ("september","baseline_full_2021-09-01/protocol.json","frozen_sept.csv"),
        ("december","baseline_full_2021-12-01/protocol.json","frozen_dec.csv")]:
        p = json.loads((ROOT/"hw3/outputs"/path).read_text())
        snap = prepare(data,p)
        truth = labels(data[0],snap.items,p["cutoff"],p["end_exclusive"])
        base = pd.read_csv(LOCAL/file).sort_values("rank").groupby("user_id").ISIN.agg(list).to_dict()
        users = p["users"]
        active = [u for u in users if u in truth]
        mask = np.array([u in truth for u in users])
        grid = [0,.15,.35,.5,.75,1.] if name=="june" else sorted({0,best})
        ranked = fill(snap,{u:base[u] for u in active},grid,LOCAL/"specialists")
        scores = {}
        for w in grid:
            scores[w] = np.zeros(len(users))
            scores[w][mask] = evaluate(ranked[w],active,truth)
        if name=="june":
            best = max(grid,key=lambda w:scores[w].mean())
        results[name] = dict(weight=best,grid={str(w):v.mean() for w,v in scores.items()},
                             metrics=summary(scores[0],scores[best],mask))
        print(name,results[name],flush=True)
    (LOCAL/"discovery_results.json").write_text(json.dumps(results,indent=2))


if __name__ == "__main__":
    main()
