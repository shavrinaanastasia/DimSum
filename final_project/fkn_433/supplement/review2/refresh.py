"""CPU refresh probe. Use the Qwen snapshot cached locally; needs no account or network.
Call with repo, data directory and output directory. No investor text or outcomes are encoded.
"""
from pathlib import Path
import numpy as np
import sys,time,json,hashlib,io,gc,os,pickle
repo,raw,out=[Path(x).resolve() for x in sys.argv[1:]]
out.mkdir(exist_ok=True,parents=True)
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
sys.path.insert(0,str(repo/'final_project/fkn_433/audit'))
from frames import r,as_of,base
from sklearn.feature_extraction.text import TfidfVectorizer
def clock():return time.perf_counter()
d=as_of(r.load_raw(raw),'2021-06-01','starter')
sp=r.make_split(d,'2021-06-01','2021-06-01')
texts=[r.asset_text(v) for _,v in sp.assets.iterrows()]
unique=sorted(set(texts))
sample=[unique[i] for i in np.random.default_rng(42).choice(len(unique),36,replace=False)]
assert not sp.truth and len(set(sample))==36
ref=pickle.loads((base.OUT/'checkpoints/asset_emb.pkl').read_bytes())
reference=np.stack([ref[t] for t in sample])
del sp,d,ref
gc.collect()
from fkn_lora_cache import MODEL,REVISION,PROMPT
import torch
from transformers import AutoTokenizer,AutoModel
torch.set_num_threads(2)
t=clock()
tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,local_files_only=True)
tok.padding_side='left'
model=AutoModel.from_pretrained(MODEL,revision=REVISION,dtype=torch.float32,local_files_only=True).eval()
setup=clock()-t
print('setup seconds',setup,flush=True)
def serial(matrix):
    buffer=io.BytesIO()
    np.save(buffer,matrix,allow_pickle=False)
    return buffer.tell()
v=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),sublinear_tf=True,min_df=1)
start=clock()
v.fit(texts)
fit=clock()-start
ts=[];qs=[];nq=[];nt=[]
with torch.inference_mode():
    def encode(chunk):
        batch=tok([PROMPT.format(t=t) for t in chunk],padding=True,truncation=True,max_length=128,return_tensors='pt')
        states=model(**batch,use_cache=False).last_hidden_state[:,-1]
        return torch.nn.functional.normalize(states,dim=1).contiguous().numpy()
    encode(texts[:2])
    v.transform(texts[:2])
    matrices=[]
    for i in range(0,len(sample),12):
        chunk=sample[i:i+12]
        start=clock()
        lexical=v.transform(chunk).astype(np.float32).toarray()
        nt.append(serial(lexical))
        ts.append(clock()-start)
        start=clock()
        vec=encode(chunk)
        nq.append(serial(vec))
        qs.append(clock()-start)
        matrices.append(vec)
        print(i,ts[-1],qs[-1],flush=True)
    reference=reference/np.linalg.norm(reference,axis=1,keepdims=True)
    similarity=(np.vstack(matrices)*reference).sum(axis=1)
    assert similarity.min()>.999
record=dict(revision=REVISION,threads=2,seed=42,assets=len(texts),distinct=len(unique),sample=len(sample),batch=12,
            digest=hashlib.sha256(json.dumps(sample,ensure_ascii=False).encode()).hexdigest(),
            model_setup=setup,tfidf_fit=fit,lexical_seconds=ts,qwen_seconds=qs,min_cosine=float(similarity.min()),
            lexical_dense_serialized_bytes=sum(nt),qwen_dense_serialized_bytes=sum(nq))
print(record,flush=True)
(out/'refresh.json').write_text(json.dumps(record,indent=2)+'\n')
