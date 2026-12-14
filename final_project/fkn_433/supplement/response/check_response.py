"""Independent arithmetic and consistency checks for the response tables."""
from pathlib import Path
import json
folder=Path(__file__).parent
def read(k):return json.loads((folder/(k+'.json')).read_bytes())
def agree(x,y):
    assert abs(x-y)<1e-11,(x,y)
def interval(v):
    assert v['adjusted'][0]<=v.get('change',v.get('delta'))<=v['adjusted'][1]
audit=read('../../audit/training')
first=read('../../audit/diagnostics')
groups=read('../review2/grouping')
q=read('query')
m=read('compact')
p=read('positions')
l=read('longer')
assert q['rows']==groups['rows']==m['rows']==audit['training_rows']
assert 0<q['opposing_users']<=q['repeated_users']<=groups['users']
assert 2*q['opposing_pairs']<=q['opposing_rows']<=q['rows']
assert q['opposing_pairs']<=q['repeated_pairs']
assert q['rounds']==243 and q['rounds']<=groups['rounds']
assert len(m['seeds'])==3 and m['rounds']==304 and p['seed']==42
assert l['rounds']==304 and l['adapter_seed']==42 and l['tree_seed']==0
assert len(l['dates'])==5 and l['dates'][-1][0]=='2021-01-01'
assert l['adapter_dates']=={k:v for k,v in first['training_counts'].items() if k<'2021-01-01'}
assert set(l['adapter_dates'])=={'2020-10-01','2020-12-01'} and sum(l['adapter_dates'].values())==1876
assert max(b for a,b in l['dates'])<='2021-06-01'
for c,v in audit['windows'].items():
    g=q['windows'][c]
    agree(g['qwen']-g['tfidf'],g['change']);interval(g)
    a=m['windows'][c]
    assert a['n']==v['users']
    for k in ('qwen','tfidf'):
        agree(a[k]['mean'],v[k]);agree(a['mean']-v[k],a[k]['change']);interval(a[k])
    h=p['windows'][c]
    assert len(set(z['improved_cosine'] for z in h.values()))==1
    assert h['swap']['initially_outside']==h['mapped']['initially_outside']
    for z in h.values():
        assert z['retrieved']==first['windows'][c]['counts_target_retrieved_hit']['first'][1]
        assert z['near_entered']<=z['near_closer']<=z['near']<=z['initially_outside']<=z['improved_cosine']<=z['retrieved']
        assert z['near_entered']<=z['entered']<=z['closer']<=z['initially_outside']
        assert z['exited']<=z['improved_cosine']-z['initially_outside']
    z=l['windows'][c]
    assert z['n']==first['windows'][c]['users']
    dif={k:z['means']['short_'+k]-z['means']['frozen_'+k] for k in ['cos','may','long']}
    dif.update(long_minus_may=dif['long']-dif['may'],long_minus_cos=dif['long']-dif['cos'])
    for k,x in dif.items():agree(x,z['effects'][k]['delta']);interval(z['effects'][k])
    print(c,'MiniLM',round(a['mean'],6),'five-month refit effect',round(dif['long'],6))
print('Passed all response consistency checks.')
