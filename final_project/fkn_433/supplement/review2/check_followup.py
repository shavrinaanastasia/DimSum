"""Offline consistency checks of the review follow-up. No raw investor files needed."""
from pathlib import Path
import math,json
root=Path(__file__).parent
team=root.parent.parent
def load(name):return json.loads((root/name).read_bytes())
def match(a,b):assert abs(a-b)<1e-11,(a,b)
group=load('grouping.json')
active=load('active.json')
refit=load('refit.json')
margins=load('margins.json')
cost=load('refresh.json')
base=load('../../audit/training.json')
archive=load('../ablation.json')
coverage=load('../retrieval.json')
diag=load('../../audit/diagnostics.json')
assert group['rounds']==active['rounds']==refit['rounds']==base['rounds']==304
assert group['groups']==16748 and group['users']==4425
assert group['rows']==active['rows']==base['training_rows']
assert group['seeds']==base['seeds']==[0,1,2]
assert [(i['seed'],i['model_digest']) for i in active['seeds']]==[(i['seed'],i['model_digest']) for i in archive['seeds']]
assert refit['ranker_date']==['2021-05-01','2021-05-31'] and refit['training_rows']==base['validation_rows']
assert len(set(i['sha'] for i in refit['models'].values()))==4
assert refit['adapter_seeds']==[42,43,44] and max(refit['examples'])=='2021-04-01'
assert refit['examples']==diag['training_counts']
assert refit['models']['42']['sha']!=diag['vector_digest']
assert cost['sample']==36 and cost['min_cosine']>.99999 and len(cost['qwen_seconds'])==len(cost['lexical_seconds'])==3
for date,w in base['windows'].items():
    match(w['delta'],w['qwen']-w['tfidf'])
    match(w['delta'],w['buyer_delta']*w['buyers']/w['users'])
    g=group['windows'][date]
    assert g['n']==w['users'] and g['buyers']==w['buyers']
    match(g['contrast']['delta'],g['qwen']-g['tfidf'])
    match(g['interaction']['delta'],g['contrast']['delta']-w['delta'])
    x=refit['windows'][date]
    assert abs(x['seed_delta'][0][0]-diag['windows'][date]['effects']['standalone']['delta'])<1e-12
    assert x['n']==diag['windows'][date]['users']
    for i in range(3):match(x['mean_delta'][i],sum(z[i] for z in x['seed_delta'])/3)
    c,s,r=x['mean_delta']
    for k,v in zip(['cosine','refit','refit_minus_swap','refit_minus_cosine'],[c,r,r-s,r-c]):
        match(x['tests'][k]['delta'],v)
    m=margins[date]
    assert m['matched_probes']==w['buyers']
    for name,p in m['policies'].items():
        assert p['found']==coverage['windows'][date]['methods'][name]['found']
        assert p['entrants']==0 and p['source_missing']==0
        assert p['headroom']>=m['policies']['base']['headroom']>=w['qwen']
        assert p['rank_min_median_max'][0]>10
        assert p['missing']==p['targets']
        if name!='base':assert p['targets']==p['found']-m['policies']['base']['found']
    print(date,'date-grouped change',g['contrast']['delta'],'refit change',r,'recovered',m['policies']['fusion']['targets'])
for k,v in active['windows'].items():
    u,w=k.split('_minus_')
    match(active['scores'][u]-active['scores'][w],v['change'])
assert 0<active['n']<=base['windows']['2021-06-01']['buyers']
print('Follow-up checks passed. There are no additional official predictions.')
