"""Additional development-only refit. Run after the two-arm audit replay in the repository README."""
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import gc,sys,json,time,hashlib
args=sys.argv[1:]
repo=Path(args[0]).resolve()
data=Path(args[1]).resolve()
out=Path(args[2]).resolve()
out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(repo/'final_project/fkn_433/audit'))
from train import PARAMS,TRAIN,DEV,group,read,evaluate,digest
meta=json.loads((data/'frames.json').read_bytes())
original=json.loads((data/'training.json').read_bytes())
assert original['rounds']==304 and original['params']==PARAMS and original['seeds']==[0,1,2]
cols=meta['features'][:-3]
assert len(cols)==62 and all('llm' not in k and 'tfidf' not in k for k in cols)
frames=[read(data,meta,c,e)[['user','label']+cols] for c,e in TRAIN]
train=pd.concat(frames,ignore_index=True).sort_values('user',kind='stable')
del frames
gc.collect()
assert len(train)==original['training_rows']
ds=lgb.Dataset(train[cols],train.label,group=group(train))
hold={c:read(data,meta,c,e) for c,e in DEV}
info={c:json.loads((data/(c+'.json')).read_bytes()) for c in hold}
pred={c:np.zeros(len(x)) for c,x in hold.items()}
record=dict(columns=cols,rounds=304,rows=len(train),seeds=[],windows={})
print('Fitting 62 shared columns',train.shape,flush=True)
for seed in original['seeds']:
    t0=time.perf_counter()
    model=lgb.train(dict(PARAMS,seed=seed),ds,304)
    elapsed=time.perf_counter()-t0
    assert model.feature_name()==cols and model.num_trees()==304
    row=dict(seed=seed,seconds=elapsed,model_digest=hashlib.sha256(model.model_to_string().encode()).hexdigest(),means={})
    for c,df in hold.items():
        scores=model.predict(df[cols],num_threads=4)
        pred[c]+=scores
        row['means'][c]=evaluate(df,scores,info[c]).mean()
    record['seeds'].append(row)
    print(row,flush=True)
del train,ds,model
gc.collect()
for c,df in hold.items():
    base=evaluate(df,pred[c],info[c])
    w=record['windows'][c]=dict(n=len(base),base=base.mean(),arms={})
    for arm in ['qwen','tfidf']:
        ps=np.zeros(len(df))
        for filename,checksum in original['fits'][arm]['model_sha256'].items():
            f=data/filename
            assert digest(f)==checksum
            m=lgb.Booster(model_file=str(f))
            assert m.feature_name()[:-3]==cols
            ps+=m.predict(df[m.feature_name()],num_threads=4)
        y=evaluate(df,ps,info[c])
        assert abs(y.mean()-original['windows'][c][arm])<1e-12
        diff=y-base
        rng=np.random.default_rng(42)
        samples=np.concatenate([diff[rng.integers(len(diff),size=(50,len(diff)))].mean(axis=1) for _ in range(400)])
        tail=.05/8
        w['arms'][arm]=dict(mean=y.mean(),change=diff.mean(),adjusted_ci=np.quantile(samples,[tail,1-tail]).tolist())
    print(c,w,flush=True)
(out/'ablation.json').write_text(json.dumps(record,indent=2)+'\n')
