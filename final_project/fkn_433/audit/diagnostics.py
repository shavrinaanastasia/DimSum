"""Paired first-purchase analyses of the corrected fits. No official outcomes."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import hashlib
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
import torch

from frames import base, r, TRAIN, DEV, as_of, candidate_digest, digest
from train import read, interval, evaluate
from calibration import test, exp, maps

def signals(sp,df,index):
    users=sorted(df.user.unique())
    uix={u:i for i,u in enumerate(users)}
    hist=sp.past.query("transactionType=='Buy'")
    hist=hist[hist.customerID.isin(uix)]
    w=np.zeros((len(users),len(sp.items)),np.float32)
    age=(sp.cutoff-hist.ts).dt.days.to_numpy(np.float32)
    np.add.at(w,(hist.customerID.map(uix),hist.ISIN.map(sp.item_ix)),.5**(age/365))
    ids=np.array([index[r.asset_text(row)] for _,row in sp.assets.iterrows()])
    assert np.array_equal(np.asarray(sp.items)[df.item],df.asset_id)
    return SimpleNamespace(uix=uix,Xd365=w,B=w>0),ids

def examples(d,folder,meta,index):
    rng=np.random.default_rng(42)
    profiles,choices,counts=[],[],{}
    for date in exp.TRAIN_DATES:
        end=dict(TRAIN)[date]
        assert end<='2021-05-01'
        sp=r.make_split(d,date,end)
        df=read(folder,meta,date,end)
        sg,ids=signals(sp,df,index)
        before=len(choices)
        for u,g in df.loc[df.n_buy.eq(0)].groupby('user',sort=True):
            positive=np.unique(ids[g.loc[g.label.eq(1),'item'].to_numpy()])
            negative=np.setdiff1d(ids[g.loc[g.label.eq(0),'item'].to_numpy()],ids[list(sp.truth[u])])
            if not len(positive) or len(negative)<8:
                continue
            weights=np.bincount(ids,weights=sg.Xd365[sg.uix[u]],minlength=len(index)).astype('float32')
            for pos in positive:
                profiles.append(weights)
                choices.append(np.r_[pos,rng.choice(negative,8,replace=False)])
        counts[date]=len(choices)-before
    return torch.from_numpy(np.stack(profiles)),torch.from_numpy(np.stack(choices)),counts

def paired(changes):
    arr=np.column_stack(list(changes.values()))
    rng=np.random.default_rng(42)
    draws=np.vstack([arr[rng.integers(len(arr),size=(100,len(arr)))].mean(axis=1) for _ in range(200)])
    tail=.05/(2*10)
    bounds=np.quantile(draws,[tail,1-tail],axis=0)
    return {key:dict(delta=arr[:,i].mean(),adjusted_ci=bounds[:,i].tolist()) for i,key in enumerate(changes)}

def predict(df,models):
    return sum(m.predict(df[m.feature_name()],num_threads=4) for m in models)

def main(args):
    folder=args.out
    exp.LOCAL=folder
    torch.set_num_threads(4)
    d=as_of(r.load_raw(args.data_dir),base.FINAL,'starter')
    meta=json.loads((folder/'frames.json').read_bytes())
    summary=json.loads((folder/'training.json').read_bytes())
    with np.load(args.activations,allow_pickle=False) as archive:
        cache=dict(archive)
    assert str(cache['revision'])==exp.REVISION and float(cache['min_cosine'])>=.999
    idx={t:i for i,t in enumerate(cache['texts'])}
    examples_x,examples_y,counts=examples(d,folder,meta,idx)
    with torch.no_grad():
        before=exp.FinalProjectionLoRA(cache)().numpy()
    t0=time.perf_counter()
    after,loss=exp.fit(cache,examples_x,examples_y,24)
    fit_seconds=time.perf_counter()-t0
    vectors={'frozen':before,'adapted':after}
    transform,cal=maps(d,vectors,idx)
    report=dict(calibration=cal,training_counts=counts,adapter_fit_seconds=fit_seconds,
        training_steps=24,seed=42,rank=8,vector_digest=hashlib.sha256(after.tobytes()).hexdigest(),
        draws=20000,bonferroni_contrasts=10,windows={})
    models={}
    for arm in ('qwen','tfidf'):
        models[arm]=[]
        for name,sha in summary['fits'][arm]['model_sha256'].items():
            assert digest(folder/name)==sha
            models[arm].append(lgb.Booster(model_file=str(folder/name)))
    trees=pd.concat([m.trees_to_dataframe() for m in models['qwen']])
    edges=np.sort(trees.loc[trees.split_feature.eq('a_llm_prof'),'threshold'].astype(float))
    report.update(n_thresholds=len(edges),min_threshold=edges[0])
    for date,end in DEV:
        sp=r.make_split(d,date,end)
        df=read(folder,meta,date,end)
        sg,ids=signals(sp,df,idx)
        labels=json.loads((folder/(date+'.json')).read_bytes())
        out=report['windows'][date]={}
        estimates={}
        for arm in models:
            score=predict(df,models[arm])
            estimates[arm]=evaluate(df,score,labels)
            np.testing.assert_allclose(estimates[arm].mean(),summary['windows'][date][arm],rtol=0,atol=1e-12)
            if arm=='qwen':
                df['position']=df.assign(score=score).groupby('user').score.rank(ascending=False,method='first')
        hist=sp.past.query("transactionType=='Buy'").groupby('customerID').ISIN.nunique()
        sub=hist.reindex(labels['roster']).between(2,4).to_numpy()
        gap=(estimates['qwen']-estimates['tfidf'])[sub]
        out['short_history']=dict(n=len(gap),mean=gap.mean(),interval=interval(gap))
        new={}
        hits=np.zeros((2,3),int)
        cases=[]
        for u,group in df.groupby('user',sort=True):
            truth=sp.truth[u]
            seen=sg.B[sg.uix[u]]
            ranks=dict(zip(group.item,group.position.astype(int)))
            for item in truth:
                row=int(not seen[item])
                rank=ranks.get(item)
                hits[row]+=np.array([1,int(rank is not None),int(rank is not None and rank<=10)])
                if row and len(truth)==1 and rank is not None and rank>10 and int(seen.sum())==6:
                    cases.append(dict(asset=sp.items[item],rank=rank,candidates=len(group),history=6,targets=1))
            fresh=truth-set(np.flatnonzero(seen))
            if fresh:
                new[u]=fresh
        out['counts_target_retrieved_hit']={'repeat':hits[0].tolist(),'first':hits[1].tolist()}
        out['example']=next((x for x in cases if x['asset']=='GRS088003017'),cases[0] if cases else None)
        rows=df[df.n_buy.eq(0) & df.user.isin(new)].copy()
        signature=candidate_digest(rows)
        out.update(users=len(new),rows=len(rows),ordered_candidates=signature)
        # Fixed row sample of original Qwen features, before any adapter intervention.
        sample=rows.sample(n=min(4096,len(rows)),random_state=42)
        cols=models['qwen'][0].feature_name()
        contrib=sum(m.predict(sample[cols],pred_contrib=True,num_threads=4) for m in models['qwen'])
        np.testing.assert_allclose(contrib.sum(axis=1),predict(sample,models['qwen']),atol=1e-7,rtol=1e-7)
        totals=np.abs(contrib[:,:-1]).sum(axis=0)
        out['attribution']=dict(rows=len(sample),sample_hash=candidate_digest(sample),
             text_fraction=totals[-3:].sum()/totals.sum(),mf_fraction=totals[cols.index('mf')]/totals.sum())
        out['scores']={}
        arrays={}
        for name in ('frozen','adapted','calibrated'):
            if name!='calibrated':
                r.add_asset_sim(rows,sg,vectors[name][ids],'a_llm')
                keep_rank=rows.a_llm_prof_rank.copy()
                arrays[name+'_cos']=test.score(rows,rows.a_llm_prof,new)
            else:
                for c,(x,y) in transform.items():
                    rows[c]=np.interp(rows[c],x,y).astype('float32')
                assert rows.a_llm_prof_rank.equals(keep_rank)
            assert candidate_digest(rows)==signature
            arrays[name]=test.score(rows,predict(rows,models['qwen']),new)
            bins=pd.Series(np.searchsorted(edges,rows.a_llm_prof,side='left'),index=rows.index)
            out['scores'][name]=dict(hybrid=arrays[name].mean(),below_share=rows.a_llm_prof.lt(edges[0]).mean(),
                same_bin=int(bins.groupby(rows.user).nunique().eq(1).sum()))
            if name!='calibrated':
                out['scores'][name]['standalone']=arrays[name+'_cos'].mean()
        s=arrays['adapted_cos']-arrays['frozen_cos']
        h=arrays['adapted']-arrays['frozen']
        out['effects']=paired(dict(standalone=s,hybrid=h,transfer=h-s,
            calibrated_vs_adapted=arrays['calibrated']-arrays['adapted'],
            calibrated_vs_frozen=arrays['calibrated']-arrays['frozen']))
        print(date,out,flush=True)
    (folder/'diagnostics.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir',type=Path,default=base.DATA)
    ap.add_argument('--activations',type=Path,default=exp.LOCAL/'activations.npz')
    ap.add_argument('--out',type=Path,default=base.ROOT/'final_project/local/corrected')
    main(ap.parse_args())

