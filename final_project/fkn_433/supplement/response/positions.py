"""Boundary counts for the archived fixed ranker and the May refit. Training uses no development labels."""
import sys,json,time,gc,hashlib
from pathlib import Path
import numpy as np,pandas as pd,lightgbm as lgb,torch
repo,folder,raw,acts,refits,out=[Path(x).resolve() for x in sys.argv[1:]]
sys.path.insert(0,str(repo/'final_project/fkn_433/audit'))
from diagnostics import exp,examples,signals,as_of,r,read,TRAIN,DEV,candidate_digest,test,maps,predict
from train import PARAMS,group,digest
out.mkdir(exist_ok=True,parents=True)
t=time.perf_counter()
d=as_of(r.load_raw(raw),'2021-09-01','starter')
load=lambda f:json.loads(f.read_bytes())
meta=load(folder/'frames.json')
prior=load(folder/'diagnostics.json')
train=load(folder/'training.json')
may=load(refits/'refit.json')
models=[]
for filename,h in train['fits']['qwen']['model_sha256'].items():
    assert digest(folder/filename)==h
    models.append(lgb.Booster(model_file=str(folder/filename)))
with np.load(acts,allow_pickle=False) as archive:cache=dict(archive)
index={t:i for i,t in enumerate(cache['texts'])}
def vectors(n,saved=None):
    torch.set_num_threads(n)
    with torch.no_grad():
        proj=exp.FinalProjectionLoRA(cache)
        if saved:
            with np.load(saved,allow_pickle=False) as v:
                assert v['steps']==24 and str(v['revision'])==exp.REVISION
                proj.A.copy_(torch.from_numpy(v['A']))
                proj.B.copy_(torch.from_numpy(v['B']))
        return proj().numpy()
sha=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
original=vectors(4)
adapt=vectors(4,folder/'adapter_24.npz')
assert sha(adapt)==prior['vector_digest']
transform,_=maps(d,{'frozen':original,'adapted':adapt},index)
before=vectors(2)
after=vectors(2,refits/'adapter_42/adapter_24.npz')
assert sha(before)==may['models']['frozen']['sha'] and sha(after)==may['models']['42']['sha']
print('Confirmed both vector hashes',flush=True)
cols=meta['features']
def build(inp,dates,key):
    path=out/(key+'.txt')
    if path.exists():return lgb.Booster(model_file=str(path))
    parts=[]
    for date,end in dates:
        assert end<='2021-06-01'
        frame=read(folder,meta,date,end)
        sg,ids=signals(r.make_split(d,date,end),frame,index)
        r.add_asset_sim(frame,sg,inp[ids],'a_llm')
        parts.append(frame[['user','label']+cols])
    tab=pd.concat(parts,ignore_index=True).sort_values('user',kind='stable')
    del parts,frame
    ds=lgb.Dataset(tab[cols],tab.label,group=group(tab))
    fit=lgb.train(dict(PARAMS,seed=0,num_threads=2),ds,304)
    assert fit.feature_name()==cols and fit.num_trees()==304
    fit.save_model(str(path))
    print(key,len(tab),round(time.perf_counter()-t),flush=True)
    return fit
def prepare(date,end):
    sp=r.make_split(d,date,end)
    df=read(folder,meta,date,end)
    sg,ids=signals(sp,df,index)
    relevant={}
    for u in sorted(df.user.unique()):
        y=sp.truth[u]-set(np.flatnonzero(sg.B[sg.uix[u]]))
        if y:relevant[u]=y
    df=df.loc[df.user.isin(relevant)&df.n_buy.eq(0)].copy()
    assert candidate_digest(df)==prior['windows'][date]['ordered_candidates']
    return df,sg,ids,relevant
def new_score(frame,sg,ids,inp,trees,mapped=False):
    r.add_asset_sim(frame,sg,inp[ids],'a_llm')
    cos=frame.a_llm_prof.to_numpy(copy=True)
    if mapped:
        for c,(x,y) in transform.items():frame[c]=np.interp(frame[c],x,y).astype('float32')
    sc=sum(tree.predict(frame[cols],num_threads=2) for tree in trees)
    return cos,sc
def count_events(frame,targets,base,proposal):
    def ranks(v):
        return pd.Series(v,index=frame.index).groupby(frame.user).rank(method='first',ascending=False).to_numpy()
    c0,h0=map(ranks,base)
    c1,h1=map(ranks,proposal)
    pos=frame.label.eq(1).to_numpy()
    assert np.array_equal(pos,np.asarray([x in targets[u] for u,x in zip(frame.user,frame.item)]))
    better=(c1<c0)&pos
    near=better&(h0>10)&(h0<=20)
    outside=better&(h0>10)
    def cnt(m):return int(m.sum())
    return dict(retrieved=cnt(pos),improved_cosine=cnt(better),initially_outside=cnt(outside),
        closer=cnt(outside&(h1<h0)),entered=cnt(outside&(h1<=10)),
        exited=cnt(better&(h0<=10)&(h1>10)),near=cnt(near),near_entered=cnt(near&(h1<=10)),near_closer=cnt(near&(h1<h0)))
def run_boundary():
    baseline=build(before,TRAIN[:1],'may_base')
    refit=build(after,TRAIN[:1],'may_adapt')
    result={'windows':{},'seed':42}
    for date,end in DEV:
        frame,sg,ids,targets=prepare(date,end)
        control=new_score(frame,sg,ids,original,models)
        raw_swap=new_score(frame,sg,ids,adapt,models)
        mapped=new_score(frame,sg,ids,adapt,models,True)
        mc=new_score(frame,sg,ids,before,[baseline])
        ma=new_score(frame,sg,ids,after,[refit])
        def metric(score):return test.score(frame,score,targets).mean()
        z=prior['windows'][date]
        for k,a in [('frozen',control),('adapted',raw_swap),('calibrated',mapped)]:
            assert abs(metric(a[1])-z['scores'][k]['hybrid'])<1e-12
            if k!='calibrated':assert abs(metric(a[0])-z['scores'][k]['standalone'])<1e-12
        q=may['windows'][date]
        assert abs(metric(mc[1])-q['frozen'][2])<1e-12
        assert abs(metric(ma[1])-metric(mc[1])-q['seed_delta'][0][2])<1e-12
        counts=result['windows'][date]={k:count_events(frame,targets,u,v) for k,u,v in [('swap',control,raw_swap),('mapped',control,mapped),('refit',mc,ma)]}
        assert all(g['retrieved']==z['counts_target_retrieved_hit']['first'][1] for g in counts.values())
        print(date,counts,flush=True)
    (out/'positions.json').write_text(json.dumps(result,indent=2)+'\n')
def longer():
    exp.TRAIN_DATES=[c for c in exp.TRAIN_DATES if dict(TRAIN)[c]<='2021-01-01']
    assert len(exp.TRAIN_DATES)==2
    hx,hy,counts=examples(d,folder,meta,index)
    exp.SEED=42;exp.LOCAL=out
    newvec,loss=exp.fit(cache,hx,hy,24)
    dates=TRAIN[:5]
    assert dates[-1][0]=='2021-01-01'
    result=dict(adapter_dates=counts,adapter_seed=42,tree_seed=0,rounds=304,dates=dates,windows={},vector_sha=sha(newvec))
    print('Earlier adapter',counts,flush=True)
    arms={}
    for kind,inp in [('frozen',before),('short',newvec)]:
        for tag,span in [('may',dates[:1]),('long',dates)]:
            key=kind+'_'+tag
            arms[key]=build(inp,span,('may_base' if key=='frozen_may' else key))
            gc.collect()
    for c,e in DEV:
        frame,sg,ids,targets=prepare(c,e)
        scores={}
        for name,model in arms.items():
            inp=before if name.startswith('frozen') else newvec
            cos,model_score=new_score(frame,sg,ids,inp,[model])
            scores[name]=test.score(frame,model_score,targets)
            scores[name.split('_')[0]+'_cos']=test.score(frame,cos,targets)
        assert abs(scores['frozen_may'].mean()-may['windows'][c]['frozen'][2])<1e-12
        a,m,l=[scores['short_'+k]-scores['frozen_'+k] for k in ['cos','may','long']]
        vals=np.column_stack([a,m,l,l-m,l-a])
        rng=np.random.default_rng(42)
        sims=np.vstack([vals[rng.integers(len(vals),size=(100,len(vals)))].mean(axis=1) for i in range(200)])
        intervals=np.quantile(sims,[.05/20,1-.05/20],axis=0)
        v=result['windows'][c]=dict(n=len(a),means={k:v.mean() for k,v in scores.items()},effects={k:dict(delta=vals[:,j].mean(),adjusted=intervals[:,j].tolist()) for j,k in enumerate(['cos','may','long','long_minus_may','long_minus_cos'])})
        print(c,v['effects'],flush=True)
    (out/'longer.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
    run_boundary()
    gc.collect()
    longer()
