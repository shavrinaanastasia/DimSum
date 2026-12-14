"""Corrected MiniLM comparison. Run from repository root with the archived local MiniLM snapshot."""
from pathlib import Path
import numpy as np,pandas as pd,lightgbm as lgb,sys,json,hashlib,time,gc,torch
repo,folder,raw,mini,out=map(lambda x:Path(x).resolve(),sys.argv[1:])
out.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(repo/'final_project/fkn_433/audit'))
from diagnostics import r,signals,as_of,TRAIN,DEV,read,predict
from train import PARAMS,group,evaluate,digest
from review_checks import sentence_vectors,WEIGHTS_SHA256,REVISION
from transformers import AutoModel,AutoTokenizer
torch.set_num_threads(3)
assert digest(mini/'model.safetensors')==WEIGHTS_SHA256
tok=AutoTokenizer.from_pretrained(mini,local_files_only=True)
model=AutoModel.from_pretrained(mini,local_files_only=True).eval()
d=as_of(r.load_raw(raw),'2021-09-01','starter')
meta=json.loads((folder/'frames.json').read_bytes())
prior=json.loads((folder/'training.json').read_bytes())
cols=meta['features']
assert len(cols)==65 and prior['rounds']==304 and prior['params']==PARAMS
cache={}
dev={};parts=[]
t=time.time()
for c,e in TRAIN+DEV:
    frame=read(folder,meta,c,e)
    sp=r.make_split(d,c,e)
    texts=[r.asset_text(row) for _,row in sp.assets.iterrows()]
    vec=sentence_vectors(texts,tok,model,cache)
    assert vec.shape==(len(texts),384)
    sg,_=signals(sp,frame,{s:i for i,s in enumerate(texts)})
    if (c,e) in DEV:dev[c]=[frame.copy()]
    r.add_asset_sim(frame,sg,vec,'a_llm')
    if (c,e) in DEV:dev[c].append(frame)
    else:parts.append(frame[['user','label']+cols])
    print(c,len(cache),round(time.time()-t),flush=True)
del frame,sp,sg,model,d
tab=pd.concat(parts,ignore_index=True).sort_values('user',kind='stable')
del parts
gc.collect()
assert len(tab)==1622651
ds=lgb.Dataset(tab[cols],tab.label,group=group(tab))
results=dict(checkpoint=REVISION,weights=WEIGHTS_SHA256,rows=len(tab),rounds=304,seeds=[],windows={})
pred={c:np.zeros(len(f)) for c,(o,f) in dev.items()}
info={c:json.loads((folder/(c+'.json')).read_bytes()) for c in pred}
for seed in range(3):
    f=out/f'mini_{seed}.txt'
    if f.exists():tree=lgb.Booster(model_file=str(f))
    else:
        tree=lgb.train(dict(PARAMS,seed=seed),ds,304)
        tree.save_model(str(f))
    assert tree.feature_name()==cols and tree.num_trees()==304
    a=dict(seed=seed,hash=digest(f),means={})
    for c,(orig,frame) in dev.items():
        prob=tree.predict(frame[cols],num_threads=4)
        pred[c]+=prob
        a['means'][c]=float(evaluate(frame,prob,info[c]).mean())
    results['seeds'].append(a)
    print(a,round(time.time()-t),flush=True)
del tab,ds,tree
for c,(orig,frame) in dev.items():
    m=evaluate(frame,pred[c],info[c])
    w=results['windows'][c]=dict(n=len(m),mean=m.mean())
    for arm in ['qwen','tfidf']:
        ps=np.zeros(len(orig))
        for filename,checksum in prior['fits'][arm]['model_sha256'].items():
            f=folder/filename
            assert digest(f)==checksum
            tree=lgb.Booster(model_file=str(f))
            ps+=tree.predict(orig[tree.feature_name()],num_threads=4)
        y=evaluate(orig,ps,info[c]);assert abs(y.mean()-prior['windows'][c][arm])<1e-12
        diff=m-y;rng=np.random.default_rng(42)
        samples=np.concatenate([diff[rng.integers(len(y),size=(50,len(y)))].mean(axis=1) for _ in range(400)])
        w[arm]=dict(mean=y.mean(),change=diff.mean(),adjusted=np.quantile(samples,[.05/8,1-.05/8]).tolist())
    print(w,flush=True)
(out/'compact.json').write_text(json.dumps(results,indent=2)+'\n')
