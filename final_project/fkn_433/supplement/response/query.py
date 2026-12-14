"""Date-specific budget chosen on May and cross-date label counts."""
from pathlib import Path
import numpy as np,pandas as pd,lightgbm as lgb,sys,json,time,gc
repo,folder,groupdir,out=[Path(x).resolve() for x in sys.argv[1:]]
out.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(repo/'final_project/fkn_433/audit'))
from train import PARAMS,TRAIN,DEV,group,read,evaluate,digest
meta=json.loads((folder/'frames.json').read_bytes())
prior=json.loads((folder/'training.json').read_bytes())
records=json.loads((groupdir/'grouping.json').read_bytes())
cols=meta['features'][:-3]
parts=[]
for n,(c,e) in enumerate(TRAIN):
    f=read(folder,meta,c,e)[['user','asset_id','label']+cols].copy()
    f['date_group']=n
    parts.append(f)
pairs=pd.concat([x[['user','asset_id','label','date_group']] for x in parts],ignore_index=True)
assert len(pairs)==1622651 and not pairs.duplicated(['user','asset_id','date_group']).any()
counts=pairs.groupby(['user','asset_id'],sort=False).label.agg(['min','max','size'])
repeated=counts['size']>1
conflict=counts['min']!=counts['max']
def people(m):return counts[m].index.get_level_values(0).nunique()
report=dict(rows=len(pairs),users=pairs.user.nunique(),repeated_users=people(repeated),opposing_users=people(conflict),repeated_pairs=int(repeated.sum()),opposing_pairs=int(conflict.sum()),opposing_rows=int(counts[conflict]['size'].sum()))
print(report,flush=True)
(out/'labels.json').write_text(json.dumps(report,indent=2)+'\n')
del counts,pairs
past=pd.concat(parts[1:],ignore_index=True).sort_values('user',kind='stable')
val=parts[0]
del parts,f
gc.collect()
gr=past.groupby(['user','date_group'],sort=False).size().to_numpy()
assert len(gr)+len(group(val))==16748
assert np.array_equal(np.flatnonzero(past.user.ne(past.user.shift())|past.date_group.ne(past.date_group.shift())),np.r_[0,np.cumsum(gr)[:-1]])
report['training_groups']=len(gr)
ds=lgb.Dataset(past[cols],past.label,group=gr)
valid=lgb.Dataset(val[cols],val.label,group=group(val))
train=lgb.train(dict(PARAMS,num_threads=2),ds,1500,valid_sets=[valid],callbacks=[lgb.early_stopping(150,verbose=False),lgb.log_evaluation(100)])
k=report['rounds']=train.best_iteration
report['validation']=train.best_score['valid_0']['ndcg@10']
print('chosen',k,report['validation'],flush=True)
(out/'query.json').write_text(json.dumps(report,indent=2)+'\n')
del ds,valid,past,val,train
gc.collect()
if k>304:sys.exit(0)
report['windows']={}
for c,e in DEV:
    df=read(folder,meta,c,e)
    info=json.loads((folder/(c+'.json')).read_bytes())
    all_scores={}
    for arm in ['qwen','tfidf']:
        ps=np.zeros(len(df));full=np.zeros(len(df))
        for rec in records['runs'][arm]:
            path=groupdir/('date_'+arm+str(rec['seed'])+'.txt')
            assert digest(path)==rec['sha256']
            m=lgb.Booster(model_file=str(path))
            ps+=m.predict(df[m.feature_name()],num_iteration=k,num_threads=2)
            full+=m.predict(df[m.feature_name()],num_threads=2)
        assert abs(evaluate(df,full,info).mean()-records['windows'][c][arm])<1e-12
        all_scores[arm]=evaluate(df,ps,info)
    d=all_scores['qwen']-all_scores['tfidf'];rng=np.random.default_rng(42)
    samples=np.concatenate([d[rng.integers(len(d),size=(50,len(d)))].mean(axis=1) for _ in range(400)])
    report['windows'][c]=dict(qwen=all_scores['qwen'].mean(),tfidf=all_scores['tfidf'].mean(),change=d.mean(),adjusted=np.quantile(samples,[.05/4,1-.05/4]).tolist())
print(report,flush=True)
(out/'query.json').write_text(json.dumps(report,indent=2)+'\n')
