"""Fixed June active-buyer slice. Arguments: repo, frames, output, archived ablation.json."""
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import gc,sys,json,time,hashlib
args=sys.argv[1:]
repo=Path(args[0]).resolve()
archive=Path(args[3]).resolve()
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
    model.save_model(str(out/f'base_{seed}.txt'))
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
source=json.loads(archive.read_bytes())
record.pop('columns')
for c,df in hold.items():
    estim={'base':evaluate(df,pred[c],info[c])}
    assert abs(source['windows'][c]['base']-estim['base'].mean())<1e-12
    if c!='2021-06-01':continue
    for arm in ['qwen','tfidf']:
        ps=np.zeros(len(df))
        for filename,checksum in original['fits'][arm]['model_sha256'].items():
            f=data/filename
            assert digest(f)==checksum
            m=lgb.Booster(model_file=str(f))
            ps+=m.predict(df[m.feature_name()],num_threads=4)
        estim[arm]=evaluate(df,ps,info[c])
        assert abs(estim[arm].mean()-original['windows'][c][arm])<1e-12
    # The original candidate union contains every previously bought eligible asset.
    cutoff=pd.Timestamp(c)
    span=(cutoff-pd.Timestamp('2021-03-01')).days
    assert span==92 and meta['frames'][c]['end_exclusive']=='2021-07-31'
    active=set(df.loc[(df.n_buy>0)&df.days_last.between(1,span),'user'])
    eligible=np.asarray([u in active and len(info[c]['targets'].get(u,[]))>=3 for u in info[c]['roster']])
    n=int(eligible.sum())
    record['n']=n
    record['scores']={k:x[eligible].mean() for k,x in estim.items()}
    for x,y in [('qwen','tfidf'),('qwen','base'),('tfidf','base')]:
        diff=(estim[x]-estim[y])[eligible]
        rng=np.random.default_rng(42)
        samples=np.concatenate([diff[rng.integers(n,size=(100,n))].mean(axis=1) for _ in range(200)])
        record['windows'][x+'_minus_'+y]=dict(change=diff.mean(),adjusted_ci=np.quantile(samples,[.05/6,1-.05/6]).tolist())
print(record['scores'],record['n'],record['windows'],flush=True)
(out/'active.json').write_text(json.dumps(record,indent=2)+'\n')
