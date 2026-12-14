"""Replay learned retrieval using saved weights. Arguments: repo, refit directory, raw data, archived retrieval.json, output directory."""
import sys,json,time,gc,os
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
import pandas as pd
import lightgbm as lgb

from threadpoolctl import threadpool_limits
repo,cache,raw,archive,dest=[Path(t).resolve() for t in sys.argv[1:]]
saved=json.loads(archive.read_bytes())
params=saved['training']['coefficients']
assert saved['training']['end']=='2021-05-01'
sys.path.insert(0,str(repo/'final_project/fkn_433/audit'))
from train import read,evaluate,digest
from frames import r,MF,as_of,approved_profiles,DEV

dest.mkdir(parents=True,exist_ok=True)
t=time.perf_counter()
load=lambda f:json.loads((cache/f).read_bytes())
meta=load('frames.json')
prior=load('training.json')
cols=meta['features']
def window(all_data,c,e):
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
    additions={}
    for name in ['pop90']+list(features):
        if name=='pop90':s=x[:,:,4].copy()
        else:
            reg=np.asarray(params[name])
            s=x[:,:,features[name]]@reg[1:]+reg[0]
        s[~allowed]=-np.inf
        pick=np.argsort(-s,axis=1,kind='stable')[:,:10]
        assert allowed[np.arange(len(users))[:,None],pick].all()
        additions[name]={u:v for u,v in zip(users,pick)}
    joint={u:np.array(sorted(set().union(*(m[u] for m in additions.values()))),int) for u in users}
    # Rebuild one original candidate per investor alongside the new candidates.
    probes={u:np.r_[union[u][0],joint[u]] for u in users}
    extra=r.feature_frame(sg,users,probes,{'uknn':knn})
    r.add_rebuy(extra,sg,*r.rebuy_features(sp,sg))
    r.add_asset_sim(extra,sg,r.asset_vectors(sp,'llm'),'a_llm')
    assert np.isfinite(extra[cols[-3:]].values).all()
    probe=extra.groupby('user',sort=False).head(1)
    orig=f.groupby('user',sort=False).head(1)
    assert np.array_equal(probe.item,orig.item) and np.array_equal(probe.user,orig.user)
    np.testing.assert_allclose(probe[cols].values,orig[cols].values,equal_nan=True,rtol=1e-5,atol=1e-5)
    extra=extra.drop(probe.index)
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
    signal_cols=['uknn','itemknn','ease','mf','pop90']
    assert np.isfinite(frame[signal_cols].to_numpy()).all()
    frame['miss']=frame[cols].isna().any(axis=1)
    frame['miss_source']=frame[signal_cols].isna().any(axis=1)
    disc=np.r_[0,np.cumsum(1/np.log2(np.arange(2,12)))]
    methods=['base',*additions]
    data={name:dict(headroom=0.,gap=[],missing=0,source_missing=0,ranks=[],found=0,entrants=0) for name in methods}
    for u,sub in frame.groupby('user',sort=False):
        items=sub.item.to_numpy()
        score=sub.raw.to_numpy()
        miss=sub['miss'].to_numpy()
        src=sub.miss_source.to_numpy()
        k=len(union[u])
        assert np.array_equal(items[:k],union[u])
        actual=sp.truth[u]
        new=actual-set(np.flatnonzero(sg.B[sg.uix[u]]))
        base=np.arange(k)
        top=base[np.lexsort((items[:k],-score[:k]))[:10]]
        threshold=score[top[-1]]
        ideal=disc[min(len(actual),10)]
        for name in methods:
            a=data[name]
            sel=base if name=='base' else np.flatnonzero((np.arange(len(sub))<k)|np.isin(items,additions[name][u]))
            assert len(sel)==k+(0 if name=='base' else 10)
            order=sel[np.lexsort((items[sel],-score[sel]))]
            a['entrants']+=int((order[:10]>=k).sum())
            in_pool=actual.intersection(items[sel])
            a['headroom']+=disc[min(10,len(in_pool))]/ideal/len(roster)
            a['found']+=len(new.intersection(in_pool))
            for rank,j in enumerate(order,1):
                if rank<=10 or items[j] not in new or (name!='base' and j<k):continue
                a['gap'].append(float(threshold-score[j]))
                a['missing']+=int(miss[j]);a['source_missing']+=int(src[j])
                a['ranks'].append(rank)
    for name,q in data.items():
        historical=saved['windows'][c]['methods'][name]
        assert q['found']==historical['found'] and q['entrants']==0
        if name!='base':assert len(q['ranks'])==q['found']-data['base']['found']
        else:assert len(q['ranks'])==(925 if c=='2021-06-01' else 487)
        q['targets']=len(q['ranks'])
        q['rank_min_median_max']=np.quantile(q.pop('ranks'),[0,.5,1]).tolist()
        q['score_gap_min_q25_median_q75_max']=np.quantile(q.pop('gap'),[0,.25,.5,.75,1]).tolist()
    assert abs(evaluate(frame.iloc[:len(f)],scores[:len(f)],truth).mean()-prior['windows'][c]['qwen'])<1e-12
    return dict(n=len(roster),matched_probes=len(users),scored_rows=len(frame),policies=data)
with threadpool_limits(limits=1,user_api='blas'):
    d=as_of(r.load_raw(raw),'2021-09-01','starter')
    result={}
    for c,e in DEV:
        result[c]=window(d,c,e)
        print(c,result[c]['policies']['fusion'],flush=True)
        (dest/'margins.json').write_text(json.dumps(result,indent=2)+'\n')
        gc.collect()
