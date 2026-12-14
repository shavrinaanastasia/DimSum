"""Rebuild Shreyber's paper panels from the per-investor scores, without changing models."""
from pathlib import Path
import numpy as np,pandas as pd,sys,json
root=Path(sys.argv[1])/'cohorts/shreyber/outputs'
def read(p):return pd.read_csv(root/p,dtype={'user_id':str})
def people(p):
    t=read(p).set_index('user_id')
    assert t.index.is_unique
    assert t.nonempty.dtype==bool
    assert (t.loc[~t.nonempty,[k for k in t if k.startswith('ndcg')]].fillna(0)==0).all().all()
    return t
def rounded(x,n=5):return f'{x:.{n}f}'
def check(x,y,tol=5.0001e-6):assert abs(x-y)<tol,(x,y)
def limits(x):return np.quantile(x,[.025,.975])
def draws(d,rng):
    v=np.asarray(d);n=len(v)
    return np.concatenate([v[rng.integers(0,n,(100,n))].mean(1) for _ in range(100)])
def emit(s):print(s,flush=True)
d=people('dev_per_user_60d_2021-06-01.csv')
cold=people('cold_model_per_user_60d_2021-06-01.csv')
cm=json.loads((root/'cold_model_comparison_60d_2021-06-01.json').read_text())
warm=d[~d.is_cold]
assert len(cold)==13159 and len(warm)==9965 and len(d)==23124
assert set(d[d.is_cold].index)==set(cold.index)
np.testing.assert_allclose(d.loc[cold.index].ndcg_model,cold.ndcg_nastya_masked)
np.testing.assert_allclose(d.loc[cold.index].ndcg_popularity,cold.ndcg_popularity)
cold['ndcg_unmasked']=d.loc[cold.index].ndcg_model_cold_unmasked
ne=cold[cold.nonempty]
assert len(ne)==62 and not cold.isna().any().any()
rng=np.random.default_rng(0)
for k in ['cold_model','popularity','nastya_masked','unmasked']:
    col='ndcg_'+k
    emit([k,rounded(cold[col].mean(),6),rounded(ne[col].mean(),5)])
    if k in ['popularity','nastya_masked']:
        z=ne.ndcg_cold_model-ne[col]
        vals=[z.mean(),*limits(draws(z,rng))]
        for v,y in zip(vals,cm['comparison']['cold_model - '+k]):check(v,y,.00005001)
        emit([rounded(i,4) for i in vals])
sg=read('cohort_summary_60d_2021-06-01.csv')
for k in ['div_1','div_2-3','div_4+','div_no_sector']:
    w=warm[warm.diversity==k]
    vals=[len(w),int(w.nonempty.sum())]
    for key in ['ndcg_model','ndcg_popularity']:
        y=sg[(sg.cohort==k)&(sg.method==key)].iloc[0]
        assert vals[:2]==[y.users,y.nonempty]
        for x,m in zip([w[key].mean(),w.loc[w.nonempty,key].mean()],[y.mean_all,y.mean_nonempty]):
            check(x,m);vals.append(rounded(x,4))
    emit([k,*vals])
for tag in ['2021-06-01_2021-07-31','2021-03-01_2021-04-30']:
    p=people('compression_per_user_'+tag+'.csv')
    if '06-01' in tag:
        assert set(p.index)==set(warm.index)
        for k in ['nonempty','history_n','history']:assert p[k].equals(warm.loc[p.index,k])
        pe=p[p.nonempty]
        diff=pe.ndcg_umap_8-pe.ndcg_uncompressed
        x=diff[pe.history=='sparse_1-4'];y=diff[pe.history=='heavy_10+']
        assert len(x)==668 and len(y)==535
        check(x.mean()-y.mean(),-.00353)
        rng=np.random.default_rng(42)
        lo,hi=limits(draws(x,rng)-draws(y,rng))
        check(lo,-.02032);check(hi,.01352)
        pca=pe.ndcg_pca_2-pe.ndcg_uncompressed
        check(pca[pe.history=='sparse_1-4'].mean()-pca[pe.history=='heavy_10+'].mean(),-.15426)
        emit(['UMAP-8 buyers',x.mean()-y.mean(),lo,hi])
    else:assert set(p.index)<=set(warm.index) and len(p)==7937
    stat=read('compression_by_cohort_'+tag+'.csv')
    inter=read('compression_interaction_'+tag+'.csv')
    rng=np.random.default_rng(42)
    for group in ['all','sparse_1-4','medium_5-9','heavy_10+']:
        y=p if group=='all' else p[p.history==group]
        emit([group,len(y),int(y.nonempty.sum()),rounded(y.ndcg_uncompressed.mean())])
        for _,q in stat[stat.group==group].iterrows():
            z=y['ndcg_'+q.variant]
            check(z.mean(),q.ndcg_all)
            check(z[y.nonempty].mean(),q.ndcg_nonempty)
            if q.variant!='uncompressed':
                diff=z-y.ndcg_uncompressed
                check(diff.mean(),q.diff_vs_uncompressed)
                # Reproduce the original generator's consumption without materializing unused intervals.
                for _ in range(100):rng.integers(0,len(y),(100,len(y)))
    for _,q in inter.iterrows():
        diff=p['ndcg_'+q.variant]-p.ndcg_uncompressed
        x=diff[p.history=='sparse_1-4'];y=diff[p.history=='heavy_10+']
        vals=[x.mean(),y.mean(),x.mean()-y.mean(),*limits(draws(x,rng)-draws(y,rng))]
        for v,m in zip(vals,q.tolist()[1:]):check(v,m)
        emit([q.variant]+[f'{x:+.5f}' for x in vals])
emit('Passed. Participant counts, means, paired cold contrasts and all 16 bootstrap interactions agree.')
