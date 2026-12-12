"""Post-hoc calibration diagnostic for the ORIGINAL, fixed Qwen trees, without any official labels."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import lightgbm as lgb

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import transfer as test
exp = test.experiment
f = exp.f
CALIBRATION = '2021-05-31'
COLUMNS = ['a_llm_prof','a_llm_max']

def maps(history, vectors, index):
    # Every past buyer, every eligible asset not bought by that investor, no later labels.
    split=f.r.make_split(history,CALIBRATION,CALIBRATION)
    assert not split.truth and split.past.ts.lt(CALIBRATION).all()
    buys=split.past.loc[split.past.transactionType.eq('Buy')]
    ids=np.array([index[f.r.asset_text(row)] for _,row in split.assets.iterrows()])
    people, users=pd.factorize(buys.customerID,sort=True)
    assets=buys.ISIN.map(split.item_ix).to_numpy()
    age=(split.cutoff-buys.ts).dt.days.to_numpy(np.float32)
    weights=np.zeros((len(users),len(ids)),np.float32)
    np.add.at(weights,(people,assets),.5**(age/365))
    seen=weights>0
    q=np.linspace(0,1,1001)
    knots={}
    for arm,matrix in vectors.items():
        m=matrix[ids]
        prof=weights@m
        prof/=np.linalg.norm(prof,axis=1,keepdims=True)+1e-9
        cosine=prof@m.T
        pair=m@m.T
        maximum=np.stack([pair[had].max(axis=0) for had in seen])
        knots[arm]=[np.quantile(x[~seen],q) for x in (cosine,maximum)]
    transforms={}
    for i,c in enumerate(COLUMNS):
        x,pos=np.unique(knots['adapted'][i],return_index=True)
        y=knots['frozen'][i][pos]
        assert np.all(np.diff(y)>=0)
        transforms[c]=(x,y)
    return transforms,dict(as_of=CALIBRATION,users=len(users),unseen_rows=int((~seen).sum()),quantiles=len(q))

def contrast(a,b):
    diff=a-b
    rng=np.random.default_rng(42)
    means=np.concatenate([diff[rng.integers(len(diff),size=(200,len(diff)))].mean(axis=1) for _ in range(100)])
    tail=.05/8
    return dict(delta=diff.mean(),adjusted_ci=np.quantile(means,[tail,1-tail]).tolist())

def diagnostic(history,date,end,excluded,index,vectors,transform,edges,baseline):
    split, frame, roster, signals, ids=exp.snapshot(history,date,end,excluded,index)
    targets={u:{i for i in split.truth.get(u,()) if not signals.B[signals.uix[u],i]} for u in roster}
    targets={u:items for u,items in targets.items() if items}
    rows=frame.loc[frame.n_buy.eq(0) & frame.user.isin(targets)].copy()
    signature=test.candidate_digest(rows)
    assert signature==baseline['ordered_candidate_sha256']
    stats={}
    scores={}
    for name in ('frozen','adapted','calibrated'):
        if name!='calibrated':
            f.r.add_asset_sim(rows,signals,vectors[name][ids],'a_llm')
            original_rank=rows.a_llm_prof_rank.copy()
        else:
            for c,(x,y) in transform.items():
                rows[c]=np.interp(rows[c],x,y).astype(np.float32)
            assert original_rank.equals(rows.a_llm_prof_rank)
        assert test.candidate_digest(rows)==signature
        scores[name]=test.score(rows,f.incumbent_rank(rows),targets)
        if name!='calibrated':
            np.testing.assert_allclose(scores[name].mean(),baseline['ndcg_at_10'][name]['hybrid'],rtol=0,atol=1e-10)
            cos=test.score(rows,rows.a_llm_prof,targets)
            np.testing.assert_allclose(cos.mean(),baseline['ndcg_at_10'][name]['standalone'],rtol=0,atol=1e-10)
        values=rows.a_llm_prof
        bins=pd.Series(np.searchsorted(edges,values,side='left'),index=rows.index)
        stats[name]=dict(ndcg=scores[name].mean(),median=float(values.median()),
            below_all=int(values.lt(edges[0]).sum()),below_all_share=float(values.lt(edges[0]).mean()),
            users_same_bin=int(bins.groupby(rows.user).nunique().eq(1).sum()))
    return dict(candidates=signature,rows=len(rows),users=len(targets),stats=stats,
        vs_adapted=contrast(scores['calibrated'],scores['adapted']),
        vs_frozen=contrast(scores['calibrated'],scores['frozen']))

def run(args):
    torch.set_num_threads(4)
    f.LOCAL=args.frame_cache
    with np.load(args.activations,allow_pickle=False) as archive:
        cache=dict(archive)
    assert str(cache['revision'])==exp.REVISION and float(cache['min_cosine'])>=.999
    idx={t:i for i,t in enumerate(cache['texts'])}
    original=json.loads((HERE.parent/'transfer.json').read_bytes())
    a,b,steps,sha=exp.load_adapter(f.OUT/'adapters/adapter_24.npz')
    assert steps==24 and sha==original['adapter_sha256']
    with torch.no_grad():
        model=exp.FinalProjectionLoRA(cache)
        vectors={'frozen':model().numpy()}
        model.A.copy_(a)
        model.B.copy_(b)
        vectors['adapted']=model().numpy()
    history=f.as_of(f.r.load_raw(args.data_dir),f.FINAL,'starter')
    transforms,report=maps(history,vectors,idx)
    print('Calibration',report,flush=True)
    thresholds=[]
    for seed in range(3):
        model=lgb.Booster(model_file=str(f.OUT/f'checkpoints/incumbent-{seed}.txt'))
        trees=model.trees_to_dataframe()
        thresholds.extend(trees.loc[trees.split_feature.eq('a_llm_prof'),'threshold'].astype(float))
    report.update(profile_splits=len(thresholds),minimum=min(thresholds),paired_draws=20000,
                  contrasts=4,alpha=.05,windows={})
    excluded=set(pd.read_csv(f.OUT/'predictions.csv',dtype=str).user_id)
    for date,end in test.WINDOWS:
        row=diagnostic(history,date,end,excluded,idx,vectors,transforms,np.sort(thresholds),original['windows'][date])
        report['windows'][date]=row
        print(date,row,flush=True)
    args.out.write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=f.DATA)
    parser.add_argument('--frame-cache',type=Path,default=f.LOCAL)
    parser.add_argument('--activations',type=Path,default=exp.LOCAL/'activations.npz')
    parser.add_argument('--out',type=Path,required=True)
    run(parser.parse_args())

