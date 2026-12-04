"""Score-level averaging of frozen and rolling ensembles on pre-final dates."""
import json
import lightgbm as lgb
import numpy as np

import fkn_run as f
from data import ndcg10
from discovery_demand import paired


def main():
    _,reserved=f.read_protocol()
    d=f.as_of(f.r.load_raw(f.DATA),f.FINAL,"starter")
    out={}
    for c,end in [("2021-07-01","2021-08-30"),("2021-08-01","2021-08-31")]:
        split=f.r.make_split(d,c,end)
        roster=sorted((set(split.past.loc[split.past.transactionType.eq("Buy"),"customerID"]) &
                       set(d["customers"].loc[d["customers"].ts<c,"customerID"]))-set(reserved))
        active=set(split.truth)&set(roster)
        if c=="2021-07-01":
            frame=f.frame(d,c)
            frame=frame[frame.user.isin(active)]
        else:
            inputs=dict(d,customers=f.approved_profiles(d["customers"],c))
            _,_,frame=f.r.build_frame(inputs,c,end,lambda sp,sg:sorted(active))
        scores=[]
        for paths in [[f.OUT/"checkpoints"/f"incumbent-{i}.txt" for i in range(3)],
                      [f.ROOT/"final_project/local/rolling"/c/f"model-{i}.txt" for i in range(3)]]:
            total=np.zeros(len(frame))
            for path in paths:
                m=lgb.Booster(model_file=str(path))
                total+=m.predict(frame[m.feature_name()],num_threads=4)
            scores.append(total)
        values=[]
        for raw in [scores[0],scores[1],(scores[0]+scores[1])/2]:
            order=f.rank(frame,raw).groupby("user").item.agg(list)
            assert set(order.index)==active
            values.append(np.array([ndcg10(order[u],split.truth[u]) if u in active else 0. for u in roster]))
        out[c]=dict(users=len(roster),active=len(active),incumbent=values[0].mean(),rolling=values[1].mean(),
                    blend=values[2].mean(),blend_vs_incumbent=paired(values[2],values[0]))
        print(c,out[c],flush=True)
    (f.ROOT/"final_project/local/score_blend.json").write_text(json.dumps(out,indent=2))


if __name__=="__main__":
    main()
