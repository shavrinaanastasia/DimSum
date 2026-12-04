"""Estimate paired uncertainty against Latest buy after freezing the official CSV."""
import hashlib
import json
import sys
import numpy as np
import pandas as pd

from fkn_run import DATA, OUT, RELEASE, ROOT, read_protocol

p,users=read_protocol()
lock=json.loads((OUT/"evaluated.json").read_text(encoding="utf-8-sig"))
csv=OUT/"predictions.csv"
assert hashlib.sha256(csv.read_bytes()).hexdigest()==lock["predictions_sha256"]
sys.path.insert(0,str(RELEASE))
from far_trans_starter import starter
assets,_,_,truth,_,_=starter.load_data(DATA,p["cutoff"],p["horizon_days"])
classic=ROOT/"final_project/local/fkn_classical/predictions.csv"
scores=[]
for file,name in [(csv,"DimSum"),(classic,"latest_buy")]:
    table=pd.read_csv(file)
    order=table[table.method.eq(name)].sort_values("rank").groupby("user_id").ISIN.agg(list)
    scores.append(np.array([starter.ndcg10(order[u],truth.get(u,set())) for u in users]))
ref=json.loads((OUT/"comparisons.json").read_text())["latest_buy"]["ndcg_at_10"]
assert abs(scores[0].mean()-lock["metrics"]["ndcg_at_10"])<1e-12 and abs(scores[1].mean()-ref)<1e-12
delta=scores[0]-scores[1]
rng=np.random.default_rng(42)
ci=np.quantile([rng.choice(delta,len(delta)).mean() for _ in range(10000)], [.025,.975])
result=dict(difference=float(delta.mean()),ci=ci.tolist(),better=int((delta>0).sum()),
            worse=int((delta<0).sum()),tied=int((delta==0).sum()))
print(result)
(OUT/"paired_latest.json").write_text(json.dumps(result,indent=2))
