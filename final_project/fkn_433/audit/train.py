"""One text-blind validation run, then matched refits on exactly the same ordered rows."""
import gc
import json
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from frames import TRAIN, DEV, arguments, r, digest, candidate_digest, MF
from data import ndcg10

PARAMS = dict(objective='lambdarank', metric='ndcg', eval_at=[10], learning_rate=.03,
              num_leaves=31, min_data_in_leaf=50, feature_fraction=.8, bagging_fraction=.8,
              bagging_freq=1, lambdarank_truncation_level=20, verbose=-1, seed=0,
              num_threads=4, force_col_wise=True, deterministic=True)

def read(folder,meta,date,end):
    info=meta['frames'][date]
    file=folder/(date+'.pkl')
    if digest(file)!=info['file_sha256'] or info['end_exclusive']!=end or meta['mf']!=MF:
        raise ValueError('Historical frame signature mismatch')
    frame=pd.read_pickle(file)
    assert candidate_digest(frame)==info['ordered_candidates']
    return frame

def group(rows):
    assert rows.user.is_monotonic_increasing
    return rows.groupby('user',sort=False).size().to_numpy()

def interval(x):
    rng=np.random.default_rng(42)
    means=np.concatenate([x[rng.integers(len(x),size=(50,len(x)))].mean(axis=1) for _ in range(200)])
    return np.quantile(means,[.025,.975]).tolist()

def evaluate(frame,scores,labels):
    slots=frame.assign(score=scores).sort_values('score',ascending=False,kind='stable')
    rec=slots.groupby('user',sort=False).head(10).groupby('user').item.agg(list)
    truth=labels['targets']
    return np.asarray([ndcg10(rec[u],set(truth[u])) if u in truth else 0. for u in labels['roster']])

def main(folder):
    start=time.perf_counter()
    meta=json.loads((folder/'frames.json').read_bytes())
    columns=meta['features']
    common=columns[:-3]
    assert len(common)==62 and all(c not in common for c in r.ASSET_LLM + r.ASSET_TFIDF)
    parts=[read(folder,meta,c,e).drop(columns=['asset_id','item']) for c,e in TRAIN]
    val=parts[0]
    past=pd.concat(parts[1:],ignore_index=True).sort_values('user',kind='stable')
    ds=lgb.Dataset(past[common],past.label,group=group(past))
    holdout=lgb.Dataset(val[common],val.label,group=group(val))
    print('Behavioural early stopping',len(past),len(val),flush=True)
    t0=time.perf_counter()
    validation=lgb.train(PARAMS,ds,1500,valid_sets=[holdout],callbacks=[
        lgb.early_stopping(150,verbose=False),lgb.log_evaluation(100)])
    rounds=validation.best_iteration
    result=dict(params=PARAMS,rounds=rounds,validation_candidate_ndcg=validation.best_score['valid_0']['ndcg@10'],
                early_stop_seconds=time.perf_counter()-t0,validation_rows=len(val),seeds=[0,1,2],windows={},fits={})
    print('Shared budget',rounds,flush=True)
    del ds,holdout,validation,past,val
    gc.collect()
    table=pd.concat(parts,ignore_index=True).sort_values('user',kind='stable')
    del parts
    gc.collect()
    groups=group(table)
    result['training_rows']=len(table)
    hold={c:read(folder,meta,c,e) for c,e in DEV}
    labels={c:json.loads((folder/(c+'.json')).read_bytes()) for c in hold}
    arrays={}
    for arm,text in [('qwen',r.ASSET_LLM),('tfidf',r.ASSET_TFIDF)]:
        before=time.perf_counter()
        cols=common+text
        ds=lgb.Dataset(table[cols],table.label,group=groups)
        scores={c:np.zeros(len(df)) for c,df in hold.items()}
        record={'model_sha256':{},'seed_means':[], 'fit_seconds':0.0}
        for seed in result['seeds']:
            t0=time.perf_counter()
            model=lgb.train(dict(PARAMS,seed=seed),ds,rounds)
            record['fit_seconds']+=time.perf_counter()-t0
            name=f'{arm}-{seed}.txt'
            path=folder/name
            model.save_model(str(path))
            record['model_sha256'][name]=digest(path)
            means={}
            for date,df in hold.items():
                points=model.predict(df[cols],num_threads=4)
                scores[date]+=points
                means[date]=evaluate(df,points,labels[date]).mean()
            record['seed_means'].append(means)
            print(arm,seed,means,round(time.perf_counter()-before,1),flush=True)
        del ds,model
        gc.collect()
        arrays[arm]={c:evaluate(df,scores[c],labels[c]) for c,df in hold.items()}
        record['total_seconds']=time.perf_counter()-before
        result['fits'][arm]=record
    for date,df in hold.items():
        x,y=arrays['qwen'][date],arrays['tfidf'][date]
        info=labels[date]
        buyers=np.array([u in info['targets'] for u in info['roster']])
        diff=x-y
        result['windows'][date]=dict(users=len(x),buyers=int(buyers.sum()),qwen=x.mean(),tfidf=y.mean(),
            delta=diff.mean(),interval=interval(diff),buyer_delta=diff[buyers].mean(),qwen_buyers=x[buyers].mean(),
            tfidf_buyers=y[buyers].mean(),mde=2.80*diff.std(ddof=1)/np.sqrt(len(diff)),
            wins=int((diff>0).sum()),losses=int((diff<0).sum()),ties=int((diff==0).sum()))
    result['total_seconds']=time.perf_counter()-start
    (folder/'training.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['windows'],flush=True)

if __name__=='__main__':
    main(arguments().out)

