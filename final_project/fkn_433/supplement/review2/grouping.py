"""Run from the registered repository. Arguments: repo, corrected refit directory, fresh output directory."""
import sys,json,time,gc,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
repo,data,out=[Path(x).resolve() for x in sys.argv[1:]]
out.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(repo/'final_project/fkn_433/audit'))
from train import PARAMS,read,TRAIN,DEV,r,evaluate,digest
meta=json.loads((data/'frames.json').read_bytes())
prior=json.loads((data/'training.json').read_bytes())
assert prior['rounds']==304 and prior['params']==PARAMS
parts=[]
for n,(c,e) in enumerate(TRAIN):
    assert e<='2021-06-01'
    f=read(data,meta,c,e).drop(columns=['asset_id','item'])
    f['window']=n
    parts.append(f)
tab=pd.concat(parts,ignore_index=True).sort_values('user',kind='stable')
del parts,f
gc.collect()
assert len(tab)==prior['training_rows']
groups=tab.groupby(['user','window'],sort=False).size().to_numpy()
assert np.array_equal(np.flatnonzero(tab.user.ne(tab.user.shift())|tab.window.ne(tab.window.shift())),np.r_[0,np.cumsum(groups)[:-1]])
dev={c:read(data,meta,c,e) for c,e in DEV}
truth={c:json.loads((data/(c+'.json')).read_bytes()) for c in dev}
log={'rows':len(tab),'users':tab.user.nunique(),'groups':len(groups),'rounds':304,'seeds':[0,1,2],'runs':{},'windows':{}}
print('Rows / old groups / new groups',len(tab),log['users'],len(groups),flush=True)
series={}
for arm,suffix in [('qwen',r.ASSET_LLM),('tfidf',r.ASSET_TFIDF)]:
    features=meta['features'][:-3]+suffix
    assert len(features)==65
    ds=lgb.Dataset(tab[features],tab.label,group=groups)
    recs=log['runs'][arm]=[]
    scores={c:np.zeros(len(f)) for c,f in dev.items()}
    for seed in log['seeds']:
        cached=out/('date_'+arm+str(seed)+'.txt')
        start=time.perf_counter()
        if cached.exists():
            model=lgb.Booster(model_file=str(cached))
        else:
            model=lgb.train(dict(PARAMS,seed=seed),ds,304)
            model.save_model(str(cached))
        assert model.num_trees()==304 and model.feature_name()==features
        rec=dict(seed=seed,sha256=digest(cached),means={})
        for c,frame in dev.items():
            s=model.predict(frame[features],num_threads=4)
            scores[c]+=s
            rec['means'][c]=float(evaluate(frame,s,truth[c]).mean())
        recs.append(rec)
        print(arm,seed,rec['means'],round(time.perf_counter()-start,1),flush=True)
        (out/'grouping.partial').write_text(json.dumps(log,indent=2))
    del ds,model
    gc.collect()
    series[arm]={c:evaluate(dev[c],s,truth[c]) for c,s in scores.items()}
    orig={c:np.zeros(len(f)) for c,f in dev.items()}
    for filename,h in prior['fits'][arm]['model_sha256'].items():
        assert digest(data/filename)==h
        old=lgb.Booster(model_file=str(data/filename))
        for c,frame in dev.items():orig[c]+=old.predict(frame[features],num_threads=4)
    series[arm+'_old']={c:evaluate(dev[c],s,truth[c]) for c,s in orig.items()}
for c,frame in dev.items():
    u=truth[c]
    buyers=np.array([v in u['targets'] for v in u['roster']])
    x,y,a,b=[series[k][c] for k in ['qwen','tfidf','qwen_old','tfidf_old']]
    assert abs(a.mean()-prior['windows'][c]['qwen'])<1e-12 and abs(b.mean()-prior['windows'][c]['tfidf'])<1e-12
    v=log['windows'][c]=dict(n=len(x),buyers=int(buyers.sum()),qwen=x.mean(),tfidf=y.mean(),buyer_change=(x-y)[buyers].mean(),old_delta=(a-b).mean())
    for name,q in [('contrast',x-y),('interaction',(x-y)-(a-b))]:
        rng=np.random.default_rng(42)
        sims=np.concatenate([q[rng.integers(len(q),size=(50,len(q)))].mean(axis=1) for _ in range(400)])
        v[name]=dict(delta=q.mean(),ci=np.quantile(sims,[.05/8,1-.05/8]).tolist())
    print(c,v,flush=True)
(out/'grouping.json').write_text(json.dumps(log,indent=2)+'\n')
