"""June development diagnostics for the frozen submission, with official IDs omitted."""
import json
import numpy as np
import pandas as pd

import fkn_run as f
from data import ndcg10


def main():
    cfg=json.loads((f.OUT/"development.json").read_text())
    assert cfg["use_incumbent"]
    _,reserved=f.read_protocol()
    data=f.as_of(f.r.load_raw(f.DATA),f.FINAL,"starter")
    sp=f.r.make_split(data,cfg["cutoff"],cfg["end"])
    past=sp.past.query("transactionType=='Buy'").groupby("customerID").ISIN.agg(set)
    known=set(data["customers"].loc[data["customers"].ts<cfg["cutoff"],"customerID"])
    roster=known.intersection(past.index)-set(reserved)
    df=f.frame(data,cfg["cutoff"])
    df=df[df.user.isin(roster)]
    by=df.assign(score=f.incumbent_rank(df)).sort_values("score",ascending=False,kind="stable").groupby("user")
    groups={}
    miss=None
    hit_counts=np.zeros((2,2),dtype=int)
    retrieved=np.zeros(2,dtype=int)
    for uid,g in by:
        order=g.item.tolist()
        rel=sp.truth[uid]
        seen={sp.item_ix[i] for i in past[uid]}
        kind="repeat_only" if rel<=seen else "all_new" if rel.isdisjoint(seen) else "mixed"
        val=ndcg10(order[:10],rel)
        groups.setdefault(kind,[]).append(val)
        for j,targets in enumerate((rel&seen,rel-seen)):
            hit_counts[j]+=[len(targets),len(targets&set(order[:10]))]
            retrieved[j]+=len(targets.intersection(order))
        if miss is None and val==0 and len(rel)==1 and rel<=set(order):
            i=next(iter(rel))
            miss=dict(user=uid,prior=len(seen),target=sp.items[i],new=i not in seen,
                      rank=order.index(i)+1,candidates=len(order),hits=0)
    results=dict(groups={k:dict(users=len(v),ndcg=np.mean(v)) for k,v in groups.items()},
                 target_hits=dict(repeat=hit_counts[0].tolist(),new=hit_counts[1].tolist()),
                 retrieved=dict(repeat=int(retrieved[0]),new=int(retrieved[1])),failure=miss)
    print(results)
    (f.OUT/"diagnostics.json").write_text(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
