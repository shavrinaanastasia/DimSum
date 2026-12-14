"""Paired changes on development lists only. All data stay local."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from pathlib import Path
import json,sys,hashlib
repo,folder,out=[Path(x).resolve() for x in sys.argv[1:4]]
out.mkdir(exist_ok=True,parents=True)
meta=json.loads((folder/'frames.json').read_bytes())
prior=json.loads((folder/'training.json').read_bytes())
report={}
disc=1./np.log2(2+np.arange(10))
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
for c in ['2021-06-01','2021-08-01']:
    path=folder/(c+'.pkl')
    assert digest(path)==meta['frames'][c]['file_sha256']
    df=pd.read_pickle(path)
    truth=json.loads((folder/(c+'.json')).read_bytes())
    summary=prior['windows'][c]
    assert set(df.user)==set(truth['targets'])
    n=len(truth['roster'])
    assert n==summary['users']
    ranks={}
    seedmeans={}
    for arm in ['qwen','tfidf']:
        ps=np.zeros(len(df))
        seedmeans[arm]=[]
        for name,sha in prior['fits'][arm]['model_sha256'].items():
            f=folder/name
            assert digest(f)==sha
            model=lgb.Booster(model_file=str(f))
            assert model.num_trees()==304
            assert model.feature_name()[:62]==meta['features'][:62]
            y=model.predict(df[model.feature_name()],num_threads=4)
            assert np.isfinite(y).all()
            ps+=y
            ordered=df.assign(z=y).sort_values('z',ascending=False,kind='stable')
            top=ordered.groupby('user',sort=False).head(10)
            seedmeans[arm].append(float(sum(np.dot(g.label.to_numpy(),disc)/disc[:len(truth['targets'][u])].sum() for u,g in top.groupby('user',sort=True))/n))
        expected=[seed[c] for seed in prior['fits'][arm]['seed_means']]
        np.testing.assert_allclose(seedmeans[arm],expected,atol=1e-12,rtol=0)
        ranks[arm]=ps
    q=[];t=[];common=[];one=[];exact=[]
    for u,ids in df.groupby('user',sort=True).indices.items():
        g=df.iloc[ids]
        assert g.item.is_monotonic_increasing and g.item.is_unique and len(g)>=10
        rel=set(truth['targets'][u])
        assert all(g.label.to_numpy()==g.item.isin(rel).to_numpy())
        denom=disc[:len(rel)].sum()
        lists=[]
        for arm,container in [('qwen',q),('tfidf',t)]:
            order=np.argsort(-ranks[arm][ids],kind='stable')[:10]
            items=g.item.to_numpy()[order]
            lists.append(items)
            seen=g.n_buy.to_numpy()[order]>0
            gain=np.array([disc[i]*(j in rel)/denom for i,j in enumerate(items)])
            container.append([gain[seen].sum(),gain[~seen].sum()])
        x,y=lists
        common.append(len(set(x)&set(y)))
        one.append(int(x[0]==y[0]))
        exact.append(int(np.array_equal(x,y)))
    q=np.array(q);t=np.array(t)
    gap=(q-t).sum(1)
    np.testing.assert_allclose([q.sum()/n,t.sum()/n,gap.sum()/n],[summary['qwen'],summary['tfidf'],summary['delta']],atol=1e-12,rtol=0)
    w=report[c]=dict(buyers=len(q),roster=n,same_first=sum(one),same_set=common.count(10),
          same_order=sum(exact),shared_count=np.bincount(common,minlength=11).tolist(),
          same_first_rate=float(np.mean(one)),shared_mean=float(np.mean(common)),
          unchanged_ndcg=len(q)-summary['wins']-summary['losses'],
          avg_abs_gap_buyers=float(np.abs(gap).mean()),average_signed_buyers=float(gap.mean()),
          gains=float(gap[gap>0].sum()/len(q)),losses=float(gap[gap<0].sum()/len(q)),
          qwen_component=(q.sum(0)/n).tolist(),tfidf_component=(t.sum(0)/n).tolist(),
          delta_component=((q-t).sum(0)/n).tolist(),
          seed_contrasts=(np.array(seedmeans['qwen'])-np.array(seedmeans['tfidf'])).tolist())
    print(c,w,flush=True)
(out/'overlap.json').write_text(json.dumps(report,indent=2)+'\n')
