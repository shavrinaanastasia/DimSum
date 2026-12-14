"""Development follow-up. Arguments: repo, rebuilt frames, raw data directory, output directory."""
import sys,json,time,gc,os
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
repo,cache,raw,dest=[Path(t).resolve() for t in sys.argv[1:]]
sys.path.insert(0,str(repo/'final_project/fkn_433/audit'))
from train import read,evaluate,digest
from frames import r,MF,as_of,approved_profiles,DEV
from train import TRAIN
dest.mkdir(parents=True,exist_ok=True)
t=time.perf_counter()
load=lambda f:json.loads((cache/f).read_bytes())
meta=load('frames.json')
prior=load('training.json')
cols=meta['features']
def window(all_data,c,e,fit,models=None):
    f=read(cache,meta,c,e)
    users=sorted(f.user.unique())
    sp=r.make_split(all_data,c,e)
    sg=r.Signals(sp,customers=approved_profiles(all_data['customers'],c),**MF)
    assert sp.past.ts.lt(c).all()
    knn=sg.userknn(sg.Xd365,users,k=50)
    union=r.candidates(sg,users,knn,n=50)
    hist=f.groupby('user',sort=False).item.agg(list)
    assert all(np.array_equal(union[u],hist[u]) for u in users),'catalogue order mismatch'
    idx=[sg.uix[u] for u in users]
    w=sg.Xd365[idx]
    def sim(name):
        mat=r.asset_vectors(sp,name)
        prof=w@mat
        prof/=np.maximum(np.linalg.norm(prof,axis=1,keepdims=True),1e-9)
        return prof@mat.T
    vectors=[np.stack([knn[u] for u in users]),sg.B[idx]@sg.S_item,sg.B[idx]@sg.W_ease,
        sg.mf[idx],np.broadcast_to(sg.pop[90],w.shape),sim('tfidf'),sim('llm')]
    x=np.stack([rankdata(v,axis=1,method='average')/len(sp.items) for v in vectors],axis=-1).astype('float32')
    assert np.isfinite(x).all()
    del vectors
    allowed=np.ones(w.shape,bool)
    for i,u in enumerate(users):allowed[i,union[u]]=False
    assert np.all((w==0)|(~allowed))
    features={'fusion':[0,1,2,3,4], 'tfidf':[0,1,2,3,4,5],'qwen':[0,1,2,3,4,6]}
    print(c,'exact candidate matches',len(users),'elapsed',round(time.perf_counter()-t),flush=True)
    if fit:
        assert e<='2021-06-01'
        y=np.zeros(w.shape,dtype=bool)
        for i,u in enumerate(users):y[i,list(sp.truth[u])]=True
        a=x[allowed].astype(np.float64);b=y[allowed]
        models={};parameters={}
        for name,ids in features.items():
            reg=LogisticRegression(solver='lbfgs',max_iter=400,tol=1e-10,C=1.).fit(a[:,ids],b)
            assert reg.n_iter_[0]<400
            models[name]=reg
            parameters[name]=[reg.intercept_[0],*reg.coef_[0]]
        print('train',a.shape,'n positive',int(b.sum()),flush=True)
        return models,dict(date=c,end=e,rows=len(a),buyers=len(users),positives=int(b.sum()),coefficients=parameters)
    additions={}
    for name in ['pop90']+list(features):
        if name=='pop90':s=x[:,:,4].copy()
        else:
            reg=models[name]
            s=x[:,:,features[name]]@reg.coef_[0]+reg.intercept_[0]
        s[~allowed]=-np.inf
        pick=np.argsort(-s,axis=1,kind='stable')[:,:10]
        assert allowed[np.arange(len(users))[:,None],pick].all()
        additions[name]={u:v for u,v in zip(users,pick)}
    joint={u:np.array(sorted(set().union(*(m[u] for m in additions.values()))),int) for u in users}
    extra=r.feature_frame(sg,users,joint,{'uknn':knn})
    r.add_rebuy(extra,sg,*r.rebuy_features(sp,sg))
    r.add_asset_sim(extra,sg,r.asset_vectors(sp,'llm'),'a_llm')
    assert np.isfinite(extra[cols[-3:]].values).all()
    truth=load(c+'.json')
    roster=truth['roster']
    assert set(users)==set(truth['targets'])
    assert all(set(truth['targets'][u])==sp.truth[u] for u in users)
    frame=pd.concat([f[['user','item']+cols],extra[['user','item']+cols]],ignore_index=True)
    assert not frame.duplicated(['user','item']).any()
    scores=np.zeros(len(frame))
    for file,h in prior['fits']['qwen']['model_sha256'].items():
        assert digest(cache/file)==h
        model=lgb.Booster(model_file=str(cache/file))
        assert model.feature_name()==cols
        scores+=model.predict(frame[cols],num_threads=4)
    frame['raw']=scores
    keys=pd.MultiIndex.from_frame(frame[['user','item']])
    original=np.arange(len(frame))<len(f)
    newset={u:sp.truth[u].difference(np.flatnonzero(sg.B[sg.uix[u]])) for u in users}
    totals=np.array([len(newset.get(u,())) for u in roster])
    res=dict(n=len(roster),targets=int(totals.sum()),methods={},contrasts={})
    hit={};ndcg={}
    original_lists={}
    discount=1/np.log2(2+np.arange(10))
    for name,extra_items in [('base',None),*additions.items()]:
        if extra_items is None:
            use=original
        else:
            ids=pd.MultiIndex.from_tuples([(u,int(i)) for u in users for i in extra_items[u]])
            use=original|keys.isin(ids)
            assert sum(use)==len(f)+10*len(users)
        z=frame.loc[use,['user','item','raw']].sort_values(['user','item'],kind='stable')
        per=evaluate(z,z.raw.values,truth)
        ndcg[name]=per
        # Reconstruct each list and DCG independently of the team's evaluate().
        output={}
        changed=entrants=added_hits=0
        for u,sub in z.groupby("user",sort=False):
            ii=sub["item"].to_numpy()
            ss=sub["raw"].to_numpy()
            assert np.isfinite(ss).all() and len(ii)==len(union[u])+(10 if extra_items else 0)
            top=ii[np.lexsort((ii,-ss))[:10]].tolist()
            if name=='base':
                original_lists[u]=top
            else:
                assert set(ii)==(set(union[u])|set(extra_items[u]))
                added=set(top)&set(extra_items[u])
                entrants+=len(added)
                added_hits+=len(added&sp.truth[u])
                changed+=int(top!=original_lists[u])
            output[u]=sum(w for j,w in zip(top,discount) if j in sp.truth[u])/sum(discount[:len(sp.truth[u])])
        assert np.allclose(per,[output.get(u,0.) for u in roster],rtol=0,atol=1e-14)
        gets={}
        for u in users:
            pool=set(union[u])
            if extra_items is not None:pool.update(extra_items[u])
            gets[u]=len(newset[u].intersection(pool))
        hit[name]=np.array([gets.get(u,0) for u in roster])
        res['methods'][name]=dict(found=int(hit[name].sum()),ndcg=float(per.mean()),delta=float((per-ndcg['base']).mean()),
            changed_lists=changed,entrants=entrants,added_hits=added_hits,changed_scores=int(np.sum(per!=ndcg['base'])))
    assert abs(ndcg['base'].mean()-prior['windows'][c]['qwen'])<1e-12
    assert [res['targets'],res['methods']['base']['found']]==([1521,1210] if c=='2021-06-01' else [748,574])
    for name,control in [('fusion','pop90'),('qwen','tfidf')]:
        h=hit[name]-hit[control]
        a=ndcg[name]-ndcg[control]
        rng=np.random.default_rng(42)
        rr=[];nn=[]
        for i in range(400):
            j=rng.integers(len(roster),size=(50,len(roster)))
            rr.append(h[j].sum(1)/totals[j].sum(1))
            nn.append(a[j].mean(1))
        ci=lambda arr:np.quantile(np.concatenate(arr),[.05/16,1-.05/16]).tolist()
        res['contrasts'][name+'-'+control]=dict(recall=h.sum()/totals.sum(),recall_ci=ci(rr),ndcg=a.mean(),ndcg_ci=ci(nn))
    print(c,res,flush=True)
    return res
with threadpool_limits(limits=4,user_api='blas'):
    data=as_of(r.load_raw(raw),'2021-09-01','starter')
    c,e=next(q for q in TRAIN if q[0]=='2021-04-01')
    models,record=window(data,c,e,True)
    result={'training':record,'windows':{}}
    for c,e in DEV:
        gc.collect()
        result['windows'][c]=window(data,c,e,False,models)
        (dest/'retrieval.json').write_text(json.dumps(result,indent=2)+'\n')
    print('complete',time.perf_counter()-t,flush=True)
