"""Chronological May-only downstream refit. One fixed tree seed, three adapter seeds.
Arguments: repository, historical frame folder, data folder, activation cache, output folder.
"""
import sys,time,json,hashlib,gc
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
repo,folder,raw,acts,out=[Path(x).resolve() for x in sys.argv[1:]]
sys.path.insert(0,str(repo/'final_project/fkn_433/audit'))
from diagnostics import exp,examples,signals,as_of,r,read,TRAIN,DEV,candidate_digest,test
from train import PARAMS,group
torch.set_num_threads(2)
out.mkdir(parents=True,exist_ok=True)
t=time.perf_counter()
d=as_of(r.load_raw(raw),'2021-09-01','starter')
meta=json.loads((folder/'frames.json').read_bytes())
prior=json.loads((folder/'diagnostics.json').read_bytes())
assert TRAIN[0]==('2021-05-01','2021-05-31')
assert all(dict(TRAIN)[x]<='2021-05-01' for x in exp.TRAIN_DATES)
with np.load(acts,allow_pickle=False) as archive:cache=dict(archive)
assert str(cache['revision'])==exp.REVISION and float(cache['min_cosine'])>=.999
index={t:i for i,t in enumerate(cache['texts'])}
hx,hy,counts=examples(d,folder,meta,index)
assert sum(counts.values())==3659
cols=meta['features']
windows={}
for date,end in [TRAIN[0],*DEV]:
    sp=r.make_split(d,date,end)
    df=read(folder,meta,date,end)
    sg,ids=signals(sp,df,index)
    if date!=TRAIN[0][0]:
        relevant={}
        for u in sorted(df.user.unique()):
            y=sp.truth[u]-set(np.flatnonzero(sg.B[sg.uix[u]]))
            if y:relevant[u]=y
        df=df.loc[df.user.isin(relevant)&df.n_buy.eq(0)].copy()
        assert candidate_digest(df)==prior['windows'][date]['ordered_candidates']
    else:
        relevant=None
        assert df.user.is_monotonic_increasing
    windows[date]=(df,sg,ids,relevant)
    del sp
del d
gc.collect()
print('Prepared cache, same four training dates and first-time buyers',counts,round(time.perf_counter()-t),flush=True)
met=dict(examples=counts,ranker_date=TRAIN[0],ranker_seed=0,rounds=304,adapter_seeds=[42,43,44],training_rows=len(windows[TRAIN[0][0]][0]),models={},windows={},family=8,draws=20000)
outputs={c:{} for c,_ in DEV}
for seed in [None,42,43,44]:
    tag='frozen' if seed is None else str(seed)
    tt=time.perf_counter()
    if seed is None:
        with torch.no_grad():vec=exp.FinalProjectionLoRA(cache)().numpy()
    else:
        exp.SEED=seed
        exp.LOCAL=out/('adapter_'+tag)
        exp.LOCAL.mkdir(exist_ok=True,parents=True)
        vec,loss=exp.fit(cache,hx,hy,24)
    rec=met['models'][tag]=dict(seconds_vector_update=time.perf_counter()-tt,sha=hashlib.sha256(vec.tobytes()).hexdigest())
    for date,(df,sg,ids,relevant) in windows.items():
        r.add_asset_sim(df,sg,vec[ids],'a_llm')
        if relevant is None:
            ds=lgb.Dataset(df[cols],df.label,group=group(df))
            tt=time.perf_counter()
            model=lgb.train(dict(PARAMS,seed=0,num_threads=2),ds,304)
            rec['tree_fit_seconds']=time.perf_counter()-tt
            if seed is None:base=model
            assert model.num_trees()==304
            continue
        def pred(m):return test.score(df,m.predict(df[cols],num_threads=2),relevant)
        alone=test.score(df,df.a_llm_prof,relevant)
        if seed is None:
            assert abs(alone.mean()-prior['windows'][date]['scores']['frozen']['standalone'])<1e-10
        outputs[date][tag]=np.column_stack([alone,pred(base),pred(model)])
        print(tag,date,outputs[date][tag].mean(0),round(time.perf_counter()-t),flush=True)
assert len({u['sha'] for u in met['models'].values()})==4
for c,w in outputs.items():
    ref=w['frozen']
    effects=np.stack([w[str(i)]-ref for i in [42,43,44]])
    changes=effects.mean(axis=0)
    arr=np.column_stack([changes[:,0],changes[:,2],changes[:,2]-changes[:,1],changes[:,2]-changes[:,0]])
    rng=np.random.default_rng(42)
    boot=np.vstack([arr[rng.integers(len(arr),size=(100,len(arr)))].mean(axis=1) for _ in range(200)])
    ci=np.quantile(boot,[.05/16,1-.05/16],axis=0)
    met['windows'][c]=dict(n=len(ref),order=['cosine','swapped','refit'],frozen=ref.mean(0).tolist(),
        seed_delta=effects.mean(axis=1).tolist(),mean_delta=changes.mean(0).tolist(),
        tests={n:dict(delta=arr[:,j].mean(),adjusted_ci=ci[:,j].tolist()) for j,n in enumerate(['cosine','refit','refit_minus_swap','refit_minus_cosine'])})
    print(c,met['windows'][c]['tests'],flush=True)
(out/'refit.json').write_text(json.dumps(met,indent=2)+'\n')
